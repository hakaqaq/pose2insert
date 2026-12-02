"""Fixed-candidate, paired diagnostics for the first-frame pose model."""
from dataclasses import asdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .first_frame_training import (
    Config, Encoder, PoseDecoder, FixtureSDF, as_tensor, encode, pose_errors, render_masks, terms, train_starts, two_passes,
)


def baseline(cache, device):
    saved = torch.load(cache/'model.pt',map_location=device,weights_only=True)
    c = Config(**saved['config'])
    encoder, decoder = Encoder(c).to(device), PoseDecoder(c).to(device)
    encoder.load_state_dict(saved['encoder'])
    decoder.load_state_dict(saved['decoder'])
    return c, encoder, decoder


def training_examples(renderer, data, c, episodes):
    # Replay the original first epoch, including its permutation and RNG consumption.
    rng = np.random.default_rng(c.seed)
    groups = {}
    for i in rng.permutation(episodes):
        poses, masks, n = train_starts(renderer,data,i,rng,c)
        ranks = [np.flatnonzero(np.all(data['initial_pose'][i]==p,axis=1)).item() for p in poses[:n]]
        ids = np.r_[data['library_index'][i,ranks], -np.arange(1,len(poses)-n+1)]
        groups[i] = (poses,masks,ids)
    return groups


@torch.no_grad()
def measurements(renderer,data,groups,encoder,decoder,sdf,c,device):
    encoder.eval()
    decoder.eval()
    weights = np.array([c.translation_weight,c.rotation_weight,c.sdf_weight])
    episodes,ids,trajectories,metrics,validity = [],[],[],[],[]
    for i,(starts,masks,labels) in sorted(groups.items()):
        memory,_ = encode(encoder,data,i,device)
        path,score,first_ok = two_passes(renderer,decoder,memory,data,i,as_tensor(starts,device),masks)
        series = []
        for pose in path:
            d,angle = pose_errors(pose.cpu().double().numpy(), data['label_pose'][i].astype(float))
            # The training helper averages over its candidate axis. Query each row to preserve medians.
            loss = np.stack([terms(sdf,data,i,p[None],c).cpu().numpy() for p in pose])
            series.append(np.column_stack((1000*d,np.rad2deg(angle),loss[:,2],loss@weights)))
        episodes.extend([int(i)]*len(starts))
        ids.extend(labels)
        trajectories.extend(torch.stack(path,dim=1).cpu().numpy())
        metrics.extend(np.stack(series,axis=1))
        validity.extend(np.stack((first_ok,score['candidate_valid']),axis=1))
    return dict(episode=np.array(episodes), candidate_id=np.array(ids),pose=np.array(trajectories),
                metrics=np.array(metrics), valid=np.array(validity),
                columns=['translation_mm','rotation_deg','sdf_huber','weighted_joint'])


def summary(label,records):
    a=records['metrics']
    print(label,'N',len(a),'stage_mean',a.mean(0).round(6).tolist(),
          'stage_median',np.median(a,axis=0).round(6).tolist(),'invalid',(~records['valid']).sum(0).tolist(),
          'paired_improved',(a[:,2]<a[:,0]).sum(0).tolist(),flush=True)


def evaluate_train(renderer,data,cache,device):
    c,enc,dec=baseline(cache,device)
    sdf=FixtureSDF().to(device)
    episodes=np.flatnonzero(data['split']=='train')
    top={i:(data['initial_pose'][i],data['initial_mask'][i],data['library_index'][i]) for i in episodes}
    groups=training_examples(renderer,data,c,episodes)
    for name,group in [('train_top8',top),('train_epoch1',groups)]:
        records=measurements(renderer,data,group,enc,dec,sdf,c,device)
        summary(name,records)
        np.savez_compressed(cache/(name+'.npz'),**records)


def residual_directions(records,data):
    # Both increments and required corrections are in TCP, about the CAD origin.
    truth=data['label_pose'][records['episode']].astype(float)
    goal=Rotation.from_quat(np.roll(truth[:,3:],-1,axis=-1))
    pose=records['pose'].astype(float)
    output=[]
    for j in range(2):
        old,new=pose[:,j],pose[:,j+1]
        rot=Rotation.from_quat(np.roll(old[:,3:],-1,axis=-1))
        after=Rotation.from_quat(np.roll(new[:,3:],-1,axis=-1))
        required=(1000*(truth[:,:3]-old[:,:3]), np.rad2deg((goal*rot.inv()).as_rotvec()))
        actual=(1000*(new[:,:3]-old[:,:3]), np.rad2deg((after*rot.inv()).as_rotvec()))
        for name,want,step in zip(('mm','deg'),required,actual):
            needed=np.linalg.norm(want,axis=1)
            size=np.linalg.norm(step,axis=1)
            cosine=(step*want).sum(1)/np.maximum(size*needed,1e-12)
            e=records['episode']
            # RMS variation between candidates of the same episode.
            spread=lambda v: np.sqrt(np.mean(np.concatenate([
                ((v[e==i]-v[e==i].mean(0))**2).sum(1) for i in np.unique(e)])))
            output.append([j+1,name,np.median(size),np.median(needed),np.median(cosine),
                           (cosine>0).sum(),spread(step),spread(want)])
    print('DIRECTIONS iteration unit median_step/required/cos positive within_episode_rms_step/required',output)


def fit_four(renderer,data,cache,device):
    c,enc,dec=baseline(cache,device)
    torch.manual_seed(c.seed)
    episodes=np.flatnonzero(data['split']=='train')[:4]
    rng=np.random.default_rng(c.seed)
    groups={}
    local_corrections=[]
    for i in episodes:
        starts,masks,n=train_starts(renderer,data,i,rng,c)
        indices=[np.flatnonzero(np.all(data['initial_pose'][i]==p,axis=1)).item() for p in starts[:n]]
        labels=np.r_[data['library_index'][i,indices],-np.arange(1,len(starts)-n+1)]
        # Cached retrieval starts and newly sampled local starts must both be legal at this aperture.
        rendered,legal=render_masks(renderer,starts,data,i)
        if not legal.all() or not np.array_equal(rendered,masks):
            raise RuntimeError('Invalid pose or stale cached candidate mask')
        groups[i]=(starts,masks,labels)
        gt=data['label_pose'][i].astype(float)
        local=starts[n:]
        angle=Rotation.from_quat(np.roll(gt[3:],-1))*Rotation.from_quat(np.roll(local[:,3:],-1,axis=1)).inv()
        local_corrections.extend(np.column_stack([1000*(gt[:3]-local[:,:3]),np.rad2deg(angle.as_rotvec())]))
    local_corrections=np.stack(local_corrections)
    print('LOCAL_TARGET_TCP_mm_deg_min_max',local_corrections.min(0),local_corrections.max(0),flush=True)
    if not ((local_corrections.min(0)<0)&(local_corrections.max(0)>0)).all():
        raise ValueError('The fixed local examples must request both signs on each axis')
    sdf=FixtureSDF().to(device)
    weights=as_tensor([c.translation_weight,c.rotation_weight,c.sdf_weight],device)
    params=[*enc.parameters(),*dec.parameters()]
    opt=torch.optim.AdamW(params,lr=c.lr,weight_decay=c.weight_decay)
    start=measurements(renderer,data,groups,enc,dec,sdf,c,device)
    summary('FIT_START',start)
    residual_directions(start,data)
    np.savez_compressed(cache/'four_start.npz',**start)
    consecutive=0
    for step in range(1,513):
        if (step-1)%len(episodes)==0:
            order=rng.permutation(episodes)
        i=order[(step-1)%len(episodes)]
        starts,masks,_=groups[i]
        enc.train()
        dec.train()
        opt.zero_grad(set_to_none=True)
        memory,_=encode(enc,data,i,device)
        path,_,legal=two_passes(renderer,dec,memory,data,i,as_tensor(starts,device),masks)
        if not legal.any():
            raise RuntimeError(f'No valid first-pass pose at step {step}, episode {i}')
        loss=terms(sdf,data,i,path[-1][torch.as_tensor(legal,device=device)],c) @ weights
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,c.clip_grad,error_if_nonfinite=True)
        opt.step()
        if step%32:
            continue
        result=measurements(renderer,data,groups,enc,dec,sdf,c,device)
        summary(f'FIT_{step}',result)
        a=result['metrics'][:,:,[0,1]]
        good=all(np.all(fn(a[:,2],axis=0)<0.65*fn(a[:,0],axis=0)) for fn in (np.mean,np.median))
        better=sum(np.all(a[result['episode']==i,2].mean(0)<a[result['episode']==i,0].mean(0)) for i in episodes)
        consecutive=consecutive+1 if good and better>=3 and result['valid'].all() else 0
        if consecutive==2:
            break
    residual_directions(result,data)
    np.savez_compressed(cache/'four_final.npz',**result)
    torch.save(dict(config=asdict(c),encoder=enc.state_dict(),decoder=dec.state_dict(),extra_steps=step,
                    episodes=episodes.tolist()),cache/'four_diagnostic.tmp.pt')
    (cache/'four_diagnostic.tmp.pt').replace(cache/'four_diagnostic.pt')
    print('FIT_DONE',step,'early_stop',consecutive==2,flush=True)
