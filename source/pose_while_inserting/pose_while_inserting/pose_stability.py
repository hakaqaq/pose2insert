"""Paired frozen-start / free-recursion comparisons on the archived stage-B resets."""
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .sequence_pose import (DIRECTORY, SPLITS, MISS_D_MM, GRIP_Z, advance, episode_data, load_model,
                            pose_errors, write_csv)


def error(p, gt):
    if p is None:
        return (np.nan,)*3
    dt, dr = pose_errors(np.asarray(p,dtype=float).reshape(1,7),gt.astype(float))
    return 1000*dt.item(), math.degrees(dr.item()), 1000*math.hypot(dt.item(),GRIP_Z*dr.item())


def array(pose):
    return pose.detach().cpu().double().numpy()[0]


def contact_render(renderer, d, t, p):
    return renderer.render_contact(p,d['joint_position_m'][t],d['reference_m'][t],d['valid'][t])


def phase_at(d,t):
    # The pair sum is the peak over the five substeps preceding this image.
    return 'contact' if d['lip_peak_N'][t]>1e-4 else d['phase'][t]


@torch.no_grad()
def compare(renderer,enc,dec,d,ep,common=None):
    history=enc.cfg.history
    track=held=None
    features={}
    detail={}
    track_state=hold_state='ok'
    rows=[]
    init_pose=None
    for t,gt in enumerate(d['label_pose']):
        prior=track
        if track_state=='ok':
            if t==0 and common is not None:
                init_id,init=common
                detail['id']=init_id
                track=torch.as_tensor(init,dtype=torch.float32,device=d['low'].device)[None]
                if not d['available'][0].all() or not contact_render(renderer,d,0,init)['candidate_valid']:
                    raise ValueError('Archived common initialization unavailable')
            else:
                track,track_state=advance(renderer,enc,dec,d,t,track,features,history,details=detail)
            if track_state.startswith('illegal_'):
                failed=prior if track_state=='illegal_prior' else track
                reason=contact_render(renderer,d,t,array(failed))['reason']
                track_state+=': '+reason
        if t==0:
            init_pose=array(track) if track_state=='ok' else None
            held=init_pose
            hold_state=track_state
        elif hold_state=='ok':
            if not d['available'][t].all():
                hold_state='missing_image'
            else:
                check=contact_render(renderer,d,t,held)
                if not check['candidate_valid']:
                    hold_state='illegal_prior: '+check['reason']
        pred=array(track) if track_state=='ok' else None
        rows.append([ep,SPLITS[ep],t,d['time_s'][t]-d['time_s'][0],phase_at(d,t),detail.get('id',-1),
                     *error(gt,d['label_pose'][0]),hold_state,*error(held if hold_state=='ok' else None,gt),
                     track_state,*error(pred,gt)])
        if prior is not None and pred is not None:
            rows[-1].extend(error(pred,array(prior))[:2])
        else:
            rows[-1].extend([np.nan,np.nan])
        if track_state!='ok':
            track_state='lost'
        if hold_state!='ok':
            hold_state='lost'
    return rows,init_pose


HEADER='episode split t time_s phase id gt_mm gt_deg gt_D hold_status hold_mm hold_deg hold_D track_status track_mm track_deg track_D step_mm step_deg'


def comparison_file(renderer,enc,dec,episodes,name,common=None):
    rows=[]
    initial={}
    enc.eval()
    dec.eval()
    for ep,d in episodes.items():
        seq,p=compare(renderer,enc,dec,d,ep,None if common is None else common[ep])
        if p is not None:
            initial[ep]=(seq[0][5],p)
        rows.extend(seq)
        for j in (12,16):
            e=np.array([r[j] for r in seq])
            print(name,ep,'hold' if j==12 else 'track','mean_D_penalized',np.where(np.isfinite(e),e,MISS_D_MM).mean(),
                  'valid',np.isfinite(e).sum(),len(e),'init',seq[0][5],seq[0][16],flush=True)
    write_csv(name+'.csv',HEADER,rows)
    return initial


@torch.no_grad()
def probe(renderer,enc,dec,episodes,name):
    enc.eval()
    dec.eval()
    rows=[]
    for ep,d in episodes.items():
        phases=np.array([phase_at(d,t) for t in range(len(d['phase']))])
        for phase in ('hold','contact','retract'):
            times=np.flatnonzero(phases==phase)
            if not len(times):
                continue
            t=int(times[len(times)//2])
            gt=d['label_pose'][t].astype(float)
            prior=torch.as_tensor(gt,dtype=torch.float32,device=d['low'].device)[None]
            p,status=advance(renderer,enc,dec,d,t,prior,{},enc.cfg.history)
            if p is None:
                raise RuntimeError(f'GT probe {ep}/{t}: {status}')
            result=array(p)
            rot=Rotation.from_quat(np.roll(result[3:],-1))*Rotation.from_quat(np.roll(gt[3:],-1)).inv()
            rows.append([ep,t,phase,status,*(1000*(result[:3]-gt[:3])),*np.rad2deg(rot.as_rotvec()),*error(result,gt)])
    write_csv(name+'.csv','episode t phase status dx_mm dy_mm dz_mm rx_deg ry_deg rz_deg mm deg D',rows)


def run(mode,renderer,library,device):
    def load(indices):
        return {ep:episode_data(ep,renderer,library,device) for ep in indices}
    if mode=='stability-train':
        from .sequence_pose import run_temporal
        run_temporal(renderer,library,device,budget=200,stabilize=True)
        return
    name='stability_temporal_best.pt' if mode=='stability-evaluate' else 'temporal_best.pt'
    _,enc,dec=load_model(DIRECTORY,name,device)
    if mode=='stability-baseline':
        # Test replay is a known regression. It is kept separate from development episodes.
        for split in ('train','validation','test'):
            ds=load([ep for ep,s in enumerate(SPLITS) if s==split])
            initial=comparison_file(renderer,enc,dec,ds,'stability_old_'+split)
            np.savez(DIRECTORY/f'stability_start_{split}.npz',episodes=list(initial),
                     ids=[x[0] for x in initial.values()],poses=[x[1] for x in initial.values()])
        return
    if mode=='stability-probe':
        probe(renderer,enc,dec,load(range(12,16)),'stability_old_probe')
        return
    if mode=='stability-evaluate':
        for split in ('train','validation','test'):
            ds=load([ep for ep,s in enumerate(SPLITS) if s==split])
            comparison_file(renderer,enc,dec,ds,'stability_new_'+split)
            if split in ('validation','test'):
                with np.load(DIRECTORY/f'stability_start_{split}.npz') as f:
                    old={int(ep):(int(j),p) for ep,j,p in zip(f['episodes'],f['ids'],f['poses'])}
                comparison_file(renderer,enc,dec,ds,'stability_common_'+split,old)
            if split=='validation':
                probe(renderer,enc,dec,ds,'stability_new_probe')
        summarize_comparisons()
        plot_comparison()
        return
    raise ValueError(mode)


def local_supervision(renderer,decoder,d,t,memory,sdf,c,*,rng):
    """Three detached training inputs at one visited observation. Never feed them into recursion."""
    from .first_frame_training import as_tensor, render_masks, terms
    from .contact_masks import compare_masks
    gt=d['label_pose'][t].astype(float)
    rot=Rotation.from_quat(np.roll(gt[3:],-1))
    for _ in range(16):
        # TCP-frame displacement of the CAD origin. Keep transverse steps small
        # across the opposed pads; the two nonzero inputs have opposite increments.
        dp=rng.uniform(-1,1,3)*[.00035,.000025,.00035]
        dr=np.deg2rad(rng.uniform(-1,1,3)*[.12,.4,.12])
        poses=np.stack([gt,*[np.r_[gt[:3]+sign*dp,
                                   np.roll((Rotation.from_rotvec(sign*dr)*rot).as_quat(),1)]
                              for sign in (-1,1)]])
        masks,valid=render_masks(renderer,poses,d,t)
        if valid.all():
            break
    else:
        raise RuntimeError(f'Could not form legal opposite training pair at {t}')
    channels=compare_masks(d['observed'][t],masks,d['valid'][t],d['available'][t],valid)['channels']
    batch=as_tensor(poses,memory.device)
    prediction=decoder(memory.expand(3,-1,-1),as_tensor(channels,memory.device),batch,
                       batch.new_full((3,),float(d['opening_m'][t])))
    return [terms(sdf,d,t,prediction[i:i+1],c) for i in range(3)]


def plot_comparison():
    import matplotlib.pyplot as plt
    fig,(motion,ax)=plt.subplots(2,1,sharex=True,figsize=(8,5),height_ratios=[1,3],layout='constrained')
    for model,color in [('old','tab:blue'),('new','tab:orange')]:
        table=np.genfromtxt(DIRECTORY/f'stability_{model}_validation.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        d=table[table['episode']==12]
        for kind,ls in [('hold','--'),('track','-')]:
            ax.plot(d['time_s'],d[kind+'_D'],color=color,ls=ls,label=f'{model} {kind} (ID {d["id"][0]})')
    motion.plot(d['time_s'],d['gt_D']*1000,color='black')
    motion.set(ylabel='True motion D (µm)',title='Validation episode 12')
    ax.set(ylabel='Pose error D (mm)',xlabel='Simulation time (s)')
    for axis in (motion,ax):
        times=d['time_s'][d['phase']=='contact']
        for time in times:
            axis.axvspan(time-1/96,time+1/96,color='purple',alpha=.18)
    ax.legend(ncol=2,fontsize=8,title='Shaded interval: rim contact',title_fontsize=8)
    fig.savefig(DIRECTORY/'stability_validation.png',dpi=160)
    plt.close(fig)


def summarize_comparisons():
    """Within-episode means first. Distinguish valid predictions, paired errors and lost time."""
    metrics=('gt_mm','gt_deg','gt_D','hold_mm','hold_deg','hold_D','track_mm','track_deg','track_D')
    def finite_mean(x):
        finite=x[np.isfinite(x)]
        return finite.mean() if len(finite) else np.nan
    summary=[]
    for model in ('old','new','common'):
        splits=('validation','test') if model=='common' else ('train','validation','test')
        for split in splits:
            rows=np.genfromtxt(DIRECTORY/f'stability_{model}_{split}.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
            for phase in ('all','hold','probe','contact','retract','settle'):
                per_episode=[]
                for ep in np.unique(rows['episode']):
                    part=rows[rows['episode']==ep]
                    r=part if phase=='all' else part[part['phase']==phase]
                    if not len(r):
                        continue
                    hold,track=r['hold_D'],r['track_D']
                    penalized=lambda a: np.where(np.isfinite(a),a,MISS_D_MM).mean()
                    values=[*(finite_mean(r[k]) for k in metrics),finite_mean(track-hold),
                            penalized(hold),penalized(track),np.isfinite(hold).mean(),np.isfinite(track).mean()]
                    per_episode.append(values)
                    if phase=='all':
                        fail=[row for row in r if row['track_status'] not in ('ok','lost')]
                        summary.append([model,split,ep,phase,len(r),r['id'][0],r['track_mm'][0],
                                        r['track_deg'][0],r['track_D'][0],
                                        fail[0]['t'] if fail else '',fail[0]['track_status'] if fail else '',*values])
                if per_episode:
                    values=np.array(per_episode)
                    count=len(rows) if phase=='all' else (rows['phase']==phase).sum()
                    summary.append([model,split,'mean',phase,count,'','','','','','',
                                    *(finite_mean(column) for column in values.T)])
    write_csv('stability_summary.csv','model split episode phase frames initial_id init_mm init_deg init_D failed_t failure '+' '.join(metrics)+
              ' paired_delta_D penalized_hold_D penalized_track_D hold_coverage track_coverage',summary)
