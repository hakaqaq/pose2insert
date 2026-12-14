"""Causal, single-hypothesis tracking on complete, independent physical resets."""
import csv
import math
from dataclasses import asdict
from time import perf_counter

from .infra_timing import region

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .contact_masks import RGBSupport, compare_masks
from .expanded_pose import load_model
from .first_frame_training import as_tensor, render_masks, terms, two_passes
from .inhand_library import pose_errors, retrieve_top8
from .grasp_00015 import GRIP_Z
from .sequence_capture import DIRECTORY, SPLITS
from .sdf_00015 import FixtureSDF

BPTT = 8
MISS_D_MM = 20.  # fixed before validation; a missing time cannot improve a track by truncation
SEED = 2802


def episode_data(ep, renderer, library, device):
    with np.load(DIRECTORY/f'episode_{ep:02d}.npz') as f:
        assert f['split'].item()==SPLITS[ep] and f['episode']==ep
        keys = ('physics_step','time_s','rgb','valid','available','reference_m','joint_position_m',
                'arm_q','tcp_in_fixture','opening_m','previous_action','reset','phase','lip_peak_N',
                'label_pose','label_T_F_TCP','label_sdf_m')
        d = {k:f[k] for k in keys}
    n=len(d['rgb'])
    assert n>=90 and np.flatnonzero(d['reset']).tolist()==[0] and not d['previous_action'][0].any()
    np.testing.assert_array_equal(d['available'],d['valid'].any(axis=(2,3)))
    np.testing.assert_allclose(d['opening_m'],d['joint_position_m'].sum(1))
    d['reference_m']=np.broadcast_to(d['reference_m'], (n,*d['valid'].shape[1:]))
    # Only immutable observations and reset retrieval can survive an optimizer step.
    cache=DIRECTORY/f'initial_{ep:02d}.npz'
    if not cache.exists():
        with np.load(DIRECTORY.parent/'ws-rgb/no_contact.npz') as f:
            background=f['rgb']
        extractor=RGBSupport()
        observed=np.stack([extractor.extract(im,background,v,a) for im,v,a in zip(d['rgb'],d['valid'],d['available'])])
        r=retrieve_top8(renderer,library,observed[0],d['joint_position_m'][0],d['reference_m'][0],
                        d['valid'][0],d['available'][0])
        temp=cache.with_suffix('.tmp.npz')
        np.savez_compressed(temp,observed=observed,ids=r['index'],initial_mask=r['candidate_mask'])
        temp.replace(cache)
    with np.load(cache) as f:
        d.update(initial_ids=f['ids'],observed=f['observed'],initial_pose=library[f['ids']],initial_mask=f['initial_mask'])
    low=np.column_stack((d['arm_q'],d['tcp_in_fixture'],d['opening_m'],d['previous_action']))
    d['low']=as_tensor(low,device)
    d['images']=torch.from_numpy(d.pop('rgb'))
    print('SEQUENCE_READY',ep,n,len(d['initial_pose']),flush=True)
    return d


def memory_at(encoder,d,t,history,features):
    # This cache is local to a single rollout under one parameter version. At the
    # BPTT boundary, rebuild all active history tokens with gradients enabled.
    first=max(0,t-history+1)
    missing=[j for j in range(first,t+1) if j not in features and d['available'][j].all()]
    for offset in range(0,len(missing),4):
        js=missing[offset:offset+4]
        rgb=d['images'][js].to(d['low'].device)
        low=d['low'][js]
        if torch.is_grad_enabled() and not getattr(encoder, "external_checkpoint", False):
            tokens=checkpoint(encoder.frame_tokens,rgb,low,use_reentrant=False)
        else:
            tokens=encoder.frame_tokens(rgb,low)
        features.update(zip(js,tokens.unbind()))
    for j in list(features):
        if j<first:
            del features[j]
    keys=sorted(features)
    frames=torch.stack([features[j] for j in keys])[None]
    lag=torch.tensor([t-j for j in keys],device=frames.device)
    if torch.is_grad_enabled() and not getattr(encoder, "external_checkpoint", False):
        memory,_=checkpoint(encoder.history_memory,frames,lag,use_reentrant=False)
    else:
        memory,_=encoder.history_memory(frames,lag)
    return memory


def advance(renderer,encoder,decoder,d,t,pose,features,history,*,details=None,hold=False,fixed=False):
    if not d['available'][t].all():
        return None,'missing_image'
    if t==0 and not fixed and (not len(d['initial_pose']) or not d['observed'][0].any()):
        return None,'initial_no_evidence'
    with region("encoder"):
        memory=memory_at(encoder,d,t,history,features)
    if details is not None:
        details['memory']=memory
    dev=memory.device
    if t==0 and not fixed:
        with region("two_refinements"):
            path,s,_=two_passes(renderer,decoder,memory,d,0,as_tensor(d['initial_pose'],dev),d['initial_mask'])
        if details is not None:
            details['decoder_calls']=2
        usable=np.flatnonzero(np.isfinite(s['cost']))
        if not len(usable):
            return None,'initial_illegal'
        j=usable[np.argmin(s['cost'][usable])]
        if details is not None:
            details['id']=int(d['initial_ids'][j])
        return path[-1][j:j+1],'ok'
    masks,ok=render_masks(renderer,pose.detach().cpu().double().numpy(),d,t)
    if not ok[0]:
        return None,'illegal_prior'
    if hold or fixed:
        # The same causal Memory and current-frame prior check have already run.
        return pose,'ok'
    # Same signed full-field mask channels as initialization. No ranking for a single prior.
    valid=d['valid'][t]
    obs=d['observed'][t] & valid
    pred=masks[0] & valid
    pair=np.stack((obs,pred),axis=1).astype(np.float32)
    channels=np.concatenate((pair,(pair[:,0]-pair[:,1])[:,None]),axis=1)
    with region("decoder"):
        output=decoder(memory,as_tensor(channels[None],dev),pose,as_tensor(d['opening_m'][t:t+1],dev))
    if details is not None:
        details['decoder_calls']=1
    _,legal=render_masks(renderer,output.detach().cpu().double().numpy(),d,t)
    return output, 'ok' if legal[0] else 'illegal_update'


def train_segment(renderer,enc,dec,d,start,sdf,c,auxiliary=None):
    pose=None
    features={}
    # Preserve only this prefix's detached priors, to train up to a failure if
    # it precedes the scheduled segment. No recovery or teacher-forced restart.
    priors=[None]
    with torch.no_grad():
        for t in range(start):
            pose,status=advance(renderer,enc,dec,d,t,pose,features,c.history)
            if status!='ok':
                start=max(0,t-BPTT+1)
                break
            priors.append(pose)
    pose=priors[start]
    features.clear()
    values=[]
    times=[]
    branch_losses=[]
    for t in range(start,min(start+BPTT,len(d['reset']))):
        info={} if auxiliary is not None and not branch_losses else None
        pose,status=advance(renderer,enc,dec,d,t,pose,features,c.history,details=info)
        if info is not None and pose is not None:
            branch_losses=auxiliary(renderer,dec,d,t,info['memory'],sdf,c)
        if pose is not None:
            values.append(terms(sdf,d,t,pose,c))
            times.append(t)
        if status!='ok':
            break
    return (torch.stack(values+branch_losses).mean(0) if values else None),times


@torch.no_grad()
def stream(renderer,enc,dec,d,history):
    pose=None
    features={}
    records=[]
    status='ok'
    for t in range(len(d['reset'])):
        tic=perf_counter()
        if status=='ok':
            pose,status=advance(renderer,enc,dec,d,t,pose,features,history)
        if status=='ok':
            dt,angle=pose_errors(pose.cpu().double().numpy(),d['label_pose'][t].astype(float))
            err=(1000*dt.item(),math.degrees(angle.item()),1000*math.hypot(dt.item(),GRIP_Z*angle.item()))
        else:
            err=(np.nan,)*3
        records.append((t,d['time_s'][t]-d['time_s'][0],d['phase'][t],d['lip_peak_N'][t],status,
                        *err,(perf_counter()-tic)*1000))
        if status!='ok':
            status='lost'
    return records


def evaluate(renderer,enc,dec,episodes,history):
    enc.eval()
    dec.eval()
    rows=[]
    scores=[]
    for ep,d in episodes.items():
        track=stream(renderer,enc,dec,d,history)
        e=np.asarray([r[5:8] for r in track])
        ok=np.isfinite(e[:,2])
        scores.append([np.where(ok,e[:,2],MISS_D_MM).mean(),ok.mean()])
        rows.extend((ep,history,*r) for r in track)
    return np.mean([s[0] for s in scores]),np.mean([s[1] for s in scores]),rows


def write_csv(name,header,rows):
    with (DIRECTORY/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def run_temporal(renderer,library,device,evaluate_only=False,budget=1000,*,stabilize=False):
    auxiliary=None
    interval=100
    prefix=''
    if stabilize:
        from .pose_stability import local_supervision
        c,enc,dec=load_model(DIRECTORY,'temporal_best.pt',device)
        branch_rng=np.random.default_rng(SEED+1)
        def auxiliary(*args):
            return local_supervision(*args,rng=branch_rng)
        interval=50
        prefix='stability_'
    else:
        c,enc,dec=load_model(DIRECTORY.parent/'first-pose','expanded_best.pt',device)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    def load(split):
        return {i:episode_data(i,renderer,library,device) for i,s in enumerate(SPLITS) if s==split}
    best_path=DIRECTORY/(prefix+'temporal_best.pt')
    header='episode history t time_s phase lip_peak_N status mm deg D_mm elapsed_ms'
    if not evaluate_only:
        train=load('train')
        validation=load('validation')
        sdf=FixtureSDF().to(device)
        params=[*enc.parameters(),*dec.parameters()]
        opt=torch.optim.AdamW(params,lr=c.lr,weight_decay=c.weight_decay)
        phases=('hold','probe','retract','settle')
        step=0
        best=np.inf
        stale=0
        curve=[]
        updates=[]
        order=[]
        consecutive_empty=0
        visits={ep:0 for ep in train}
        while step<budget:
            if not order:
                order=list(rng.permutation(list(train)))
            ep=order.pop()
            d=train[ep]
            phase=phases[visits[ep]%4]
            visits[ep]+=1
            ts=np.flatnonzero(d['phase']==phase)
            # Four stages balanced within each episode, including startup.
            start=int(rng.choice(ts))
            enc.train()
            dec.train()
            opt.zero_grad(set_to_none=True)
            losses,times=train_segment(renderer,enc,dec,d,start,sdf,c,auxiliary)
            if losses is None:
                consecutive_empty+=1
                print("NO_TRAINABLE_PREDICTION",ep,start,flush=True)
                if consecutive_empty>=2*len(train):
                    raise RuntimeError('No trainable prediction at any visited initialization')
                continue
            consecutive_empty=0
            w=losses.new_tensor([c.translation_weight,c.rotation_weight,c.sdf_weight])
            (losses*w).sum().backward()
            torch.nn.utils.clip_grad_norm_(params,c.clip_grad,error_if_nonfinite=True)
            opt.step()
            step+=1
            updates.append([step,ep,start,times[0],times[-1],len(times),*losses.detach().tolist()])
            if step%25==0:
                print('TRAIN',step,updates[-1],flush=True)
            if step%interval==0:
                metric,coverage,rows=evaluate(renderer,enc,dec,validation,c.history)
                accepted=[r for r in rows if r[6]=='ok']
                per_ep=[np.mean([r[7:9] for r in accepted if r[0]==ep],axis=0)
                        for ep in validation if any(r[0]==ep for r in accepted)]
                components=np.mean(per_ep,axis=0) if per_ep else [np.nan,np.nan]
                curve.append([step,metric,coverage,*components])
                print('VALIDATION',*curve[-1],flush=True)
                if metric<best:
                    best=metric
                    stale=0
                    torch.save(dict(encoder=enc.state_dict(),decoder=dec.state_dict(),config=asdict(c),
                                    step=step,validation_D=float(best)),best_path)
                    write_csv(prefix+'validation.csv',header,rows)
                else:
                    stale+=1
                write_csv(prefix+'curve.csv','step penalized_D_mm coverage valid_mm valid_deg',curve)
                write_csv(prefix+'updates.csv','step episode scheduled_start first last count Lp LR Lsdf',updates)
                if stale>=5:
                    break
        return
    weights=torch.load(best_path,map_location=device,weights_only=True)
    enc.load_state_dict(weights['encoder'])
    dec.load_state_dict(weights['decoder'])
    # Test data are opened only after selection. Both branches start from actual retrieval.
    for split in ('validation','test'):
        episodes=load(split)
        all_rows=[]
        for h in (c.history,1):
            metric,coverage,rows=evaluate(renderer,enc,dec,episodes,h)
            all_rows.extend(rows)
            print('FINAL',split,h,metric,coverage,flush=True)
        write_csv(split+'_history.csv',header,all_rows)
        if split=='test':
            plot_test(all_rows)


def plot_test(all_rows):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.6))
    first=min(r[0] for r in all_rows)
    for h in (30,1):
        rows=[r for r in all_rows if r[0]==first and r[1]==h]
        ax.plot([r[3] for r in rows],[r[9] for r in rows],ls='-' if h==30 else '--',label=f'{h}-frame history')
    for phase,color in (('probe','gold'),('retract','lightblue')):
        x=[r[3] for r in rows if r[4]==phase]
        ax.axvspan(min(x),max(x),color=color,alpha=.25,label=phase)
    for r in rows:
        if r[5]>=.5:
            ax.axvline(r[3],color='black',ls=':',label='rim trigger')
            break
    lost=[r[3] for r in rows if r[6]!='ok']
    if lost:
        ax.axvspan(lost[0],rows[-1][3],color='lightgray',label='no valid output')
    ax.set(xlabel='Simulation time since reset (s)',ylabel='Pose error D (mm)',title=f'Test episode {first}')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIRECTORY/'test_history.png',dpi=160)
    plt.close(fig)
