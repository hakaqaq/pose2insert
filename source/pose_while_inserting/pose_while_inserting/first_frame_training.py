"""First-perception-frame supervised training and blind Top-8 selection for 00015."""
from dataclasses import asdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F
from isaaclab.utils.math import matrix_from_quat

from .contact_masks import compare_masks
from .first_frame_pose import Config, Encoder, PoseDecoder
from .inhand_library import pose_errors
from .sdf_00015 import FixtureSDF


def as_tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def encode(encoder, data, i, device):
    rgb = torch.as_tensor(data['rgb'][i],device=device)
    low = np.r_[data['arm_q'][i],data['tcp_in_fixture'][i],data['opening_m'][i],data['previous_action'][i]]
    valid = torch.as_tensor(data['history_valid'][i:i+1],device=device)
    reset = torch.zeros_like(valid)
    reset[:,-1] = bool(data['reset'][i])
    # Only the current slot is ever read on reset, so storage for padding can be shared.
    return encoder(rgb.expand(1,valid.size(1),*rgb.shape), as_tensor(low,device).expand(1,valid.size(1),21),
                   valid,reset)


def render_masks(renderer, poses, data, i):
    predictions = [renderer.render_contact(p, data['joint_position_m'][i], data['reference_m'][i],
                                            data['valid'][i]) for p in poses]
    return np.stack([p['contact'] for p in predictions]), np.array([p['candidate_valid'] for p in predictions])


def comparison(data,i,masks,flags):
    valid = data['valid'][i]
    return compare_masks(data['observed'][i],masks,valid,valid.any(axis=(1,2)),flags)


def two_passes(renderer,decoder,memory,data,i,pose,masks):
    """Detach only at the CAD boundary. Keep pose and full memory attached at both decoder calls."""
    k = len(pose)
    opening = pose.new_full((k,),float(data['opening_m'][i]))
    flags = np.ones(k,bool)
    scores = comparison(data,i,masks,flags)
    trajectory = [pose]
    legal_after_first = None
    for turn in range(2):
        pose = decoder(memory.expand(k,-1,-1), as_tensor(scores['channels'],pose.device),pose,opening)
        trajectory.append(pose)
        masks, legal = render_masks(renderer,pose.detach().cpu().double().numpy(),data,i)
        flags &= legal
        if turn == 0:
            legal_after_first = flags.copy()
        scores = comparison(data,i,masks,flags)
    return trajectory,scores,legal_after_first


def terms(sdf,data,i,pose,c):
    gt = as_tensor(data['label_pose'][i],pose.device).detach().expand_as(pose)
    loss_p = F.huber_loss((pose[:,:3]-gt[:,:3])/c.s_p,torch.zeros_like(gt[:,:3]))
    dot = (F.normalize(pose[:,3:].double()) * F.normalize(gt[:,3:].double())).sum(-1)
    loss_r = (1-dot.square()).mean().float()
    T = torch.eye(4,device=pose.device).repeat(len(pose),1,1)
    T[:,:3,3] = pose[:,:3]
    T[:,:3,:3] = matrix_from_quat(pose[:,3:])
    fixture = as_tensor(data['label_T_F_TCP'][i],pose.device).detach()
    labels = as_tensor(data['label_sdf_m'][i],pose.device).detach().expand(len(pose),-1)
    loss_sdf,_ = sdf.pose_loss(fixture,T,labels)
    return torch.stack((loss_p,loss_r,loss_sdf))


def train_starts(renderer,data,i,rng,c):
    target = data['label_pose'][i].astype(float)
    coarse = data['initial_pose'][i]
    d,r = pose_errors(coarse,target)
    eligible = np.flatnonzero((d<=c.local_m) & (np.rad2deg(r)<=c.local_deg))
    selected = rng.choice(eligible,min(len(eligible),c.coarse_per_frame),replace=False)
    starts = list(coarse[selected])
    masks = list(data['initial_mask'][i,selected])
    # Local training augmentation is in TCP axes about the CAD origin.
    orientation = Rotation.from_quat(np.roll(target[3:],-1))
    for _ in range(48):
        pos = target[:3] + rng.uniform(-1,1,3)*c.perturb_translation_m
        delta = Rotation.from_rotvec(np.deg2rad(rng.uniform(-c.perturb_rotation_deg,c.perturb_rotation_deg,3)))
        pose = np.r_[pos,np.roll((delta*orientation).as_quat(),1)]
        mask,ok = render_masks(renderer,[pose],data,i)
        if ok[0] and mask[0].any(axis=(1,2)).all():
            starts.append(pose)
            masks.append(mask[0])
        if len(starts) == len(selected)+c.perturbed_per_frame:
            break
    if len(starts) < len(selected)+c.perturbed_per_frame:
        raise RuntimeError(f'No usable local perturbation for episode {i}')
    return np.stack(starts), np.stack(masks),len(selected)


def snapshots(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()]).clone()


def train(renderer,data,cache,device):
    c = Config()
    torch.manual_seed(c.seed)
    rng = np.random.default_rng(c.seed)
    enc,dec = Encoder(c).to(device),PoseDecoder(c).to(device)
    weights = as_tensor([c.translation_weight,c.rotation_weight,c.sdf_weight],device)
    initial = [snapshots(m) for m in (enc,dec)]
    sdf = FixtureSDF().to(device)
    params = [*enc.parameters(), *dec.parameters()]
    opt = torch.optim.AdamW(params,lr=c.lr,weight_decay=c.weight_decay)
    train_ids = np.flatnonzero(data['split']=='train')
    history = []
    nstep = 0
    for epoch in range(c.epochs):
        totals = np.zeros(3)
        count = ncoarse = nlocal = invalid = 0
        for i in rng.permutation(train_ids):
            p,masks,n = train_starts(renderer,data,i,rng,c)
            opt.zero_grad(set_to_none=True)
            memory,z = encode(enc,data,i,device)
            path,scores,valid = two_passes(renderer,dec,memory,data,i,as_tensor(p,device),masks)
            if not valid.any():
                raise RuntimeError('All intermediate poses invalid')
            keep = torch.as_tensor(valid,device=device)
            losses = terms(sdf,data,i,path[-1][keep],c)
            if not nstep:
                # Direct probe on SDF alone, before the combined loss backward.
                grads = torch.autograd.grad(losses[2],(path[1],memory,enc.image.cnn[0].weight,dec.head[-1].weight),
                                            retain_graph=True)
                norms = torch.stack([g.norm() for g in grads])
                assert torch.isfinite(norms).all() and (norms>0).all()
                print('SDF_GRAD_p1_M_encoderCNN_decoderHead',norms.tolist(), 'M_z_shapes',memory.shape,z.shape,flush=True)
            (losses @ weights).backward()
            torch.nn.utils.clip_grad_norm_(params,c.clip_grad,error_if_nonfinite=True)
            opt.step()
            totals += losses.detach().cpu().numpy()*valid.sum()
            count += valid.sum()
            invalid += (~scores['candidate_valid']).sum()
            ncoarse += n
            nlocal += len(p)-n
            nstep += 1
        history.append(totals/count)
        print('EPOCH',epoch+1,'raw_p_r_sdf',history[-1], 'coarse_local_finalInvalid',ncoarse,nlocal,invalid, flush=True)
    for name,m,start in zip(('encoder','decoder'),(enc,dec),initial):
        change = (snapshots(m)-start).norm()
        assert change.isfinite() and change > 0
        print('PARAMS',name,len(start),'delta_L2',float(change),'relative',float(change/start.norm()))
    checkpoint = dict(config=asdict(c),encoder=enc.state_dict(),decoder=dec.state_dict(),
                      train_loss=np.stack(history).tolist(),steps=nstep)
    torch.save(checkpoint,cache/'model.tmp.pt')
    (cache/'model.tmp.pt').replace(cache/'model.pt')


def preview(rows,path):
    from PIL import Image, ImageDraw
    h,w = rows[0][1].shape[1:]
    canvas = Image.new('RGB',(5*(2*w+12)+10,len(rows)*(h+53)+28),'white')
    draw = ImageDraw.Draw(canvas)
    for j,title in enumerate(('RGB (left | right)','Observed mask','Selected ID / initial mask','Selected ID / final mask','Obs minus final (+orange, -blue)')):
        draw.text((8+j*(2*w+12),5),title,fill='black')
    for k,(rgb,obs,initial,final,caption) in enumerate(rows):
        y=28+k*(h+53)
        draw.text((8,y),caption,fill='black')
        diff=np.zeros((*obs.shape,3),np.uint8)
        diff[obs & ~final]=(234,99,44)
        diff[final & ~obs]=(62,157,232)
        images=(rgb,obs.astype(np.uint8)*255,initial.astype(np.uint8)*255,final.astype(np.uint8)*255,diff)
        for j,pair in enumerate(images):
            canvas.paste(Image.fromarray(np.concatenate(pair,axis=1)),(8+j*(2*w+12),y+22))
    canvas.save(path)



def check_history(encoder, rgb, device):
    """Synthetic layout/episode-boundary probe only; these frames never enter training."""
    horizon = encoder.cfg.history
    pair = torch.as_tensor(rgb,device=device)
    images = pair.expand(1,horizon,*pair.shape)
    low = torch.zeros(1,horizon,21,device=device)
    valid = torch.ones(1,horizon,device=device,dtype=torch.bool)
    reset = ~valid
    sizes = []
    hook = encoder.temporal[0].register_forward_pre_hook(lambda _, inputs: sizes.append(inputs[1].shape[1]))
    try:
        full,_ = encoder(images,low,valid,reset)
        reset[:,-1] = True
        low[:,:-1] = float('nan')
        isolated,z = encoder(images,low,valid,reset)
        valid[:,:-1] = False
        masked,_ = encoder(images,low,valid,reset)
        torch.testing.assert_close(masked,isolated)
        torch.testing.assert_close(z,isolated[:,-1])
        assert full.shape == (1,397,128) and torch.isfinite(full).all() and sizes == [11910,397,397]
        print('HISTORY_LAYOUT full/reset/padded_kv',sizes,'M',full.shape,'z',z.shape,flush=True)
    finally:
        hook.remove()


@torch.no_grad()
def evaluate(renderer,data,cache,device):
    ck = torch.load(cache/'model.pt',map_location=device,weights_only=True)
    c = Config(**ck['config'])
    enc,dec = Encoder(c).to(device).eval(),PoseDecoder(c).to(device).eval()
    enc.load_state_dict(ck['encoder'])
    dec.load_state_dict(ck['decoder'])
    check_history(enc,data['rgb'][0],device)
    sdf = FixtureSDF().to(device)
    all_pairs,rows,all_terms = [],[],[]
    abc = []
    for i in np.flatnonzero(data['split']=='holdout'):
        memory,z = encode(enc,data,i,device)
        ids = data['library_index'][i]
        p = as_tensor(data['initial_pose'][i],device)
        trajectory,scores,first_ok = two_passes(renderer,dec,memory,data,i,p,data['initial_mask'][i])
        valid = np.flatnonzero(np.isfinite(scores['cost']))
        j = valid[np.argmin(scores['cost'][valid])] if len(valid) else None
        # Only now read ground truth. Selection and the two refinements are complete.
        truth = data['label_pose'][i]
        pairs = []
        loss = []
        for pose in trajectory:
            d,r = pose_errors(pose.cpu().double().numpy(),truth.astype(float))
            pairs.append(np.column_stack((1000*d,np.rad2deg(r))))
            loss.append(terms(sdf,data,i,pose,c).cpu().numpy())
        pairs = np.stack(pairs,axis=1)
        all_pairs.append(pairs)
        all_terms.append(loss)
        for k,idx in enumerate(ids):
            print('CAND',i,int(idx),'mm_deg_init_1_2',pairs[k].round(4).tolist(),'valid_1_2',
                  bool(first_ok[k]),bool(scores['candidate_valid'][k]),'J_init_final',
                  round(data['initial_cost'][i,k],5),round(scores['cost'][k],5))
        print('SELECT',i,'initial_top1',ids[0],pairs[0,0],'final',None if j is None else int(ids[j]),
              'same_id_before_after',None if j is None else pairs[j,[0,2]].round(4).tolist(),flush=True)
        selected = pairs[j,2] if j is not None else (np.nan,np.nan)
        abc.append([i, ids[0], *pairs[0,0], *pairs[0,2], ids[j] if j is not None else -1, *selected])
        if j is not None:
            cap=(f"Episode {i}   ID {ids[j]}   initial rank {j+1}   "
                 f"{pairs[j,0,0]:.3f} mm / {pairs[j,0,1]:.3f} deg  ->  {pairs[j,2,0]:.3f} mm / {pairs[j,2,1]:.3f} deg")
            rows.append((data['rgb'][i],data['observed'][i],data['initial_mask'][i,j],
                         scores['channels'][j,:,1].astype(bool),cap))
    print('ALL_CANDIDATES_mean_mm_deg_0_1_2',np.concatenate(all_pairs).mean(0).tolist(),
          'loss_p_r_sdf_0_1_2',np.mean(all_terms,axis=0).tolist())
    np.savetxt(cache/'holdout_abc.csv', abc, delimiter=',', comments='',
               fmt=['%d','%d','%.4f','%.4f','%.4f','%.4f','%d','%.4f','%.4f'],
               header='episode,id_A_B,A_mm,A_deg,B_mm,B_deg,id_C,C_mm,C_deg')
    if rows:
        preview(rows,cache/'holdout.png')
