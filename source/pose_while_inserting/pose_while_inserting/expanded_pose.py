"""Balanced reset-episode training and validation-selected evaluation on 00015."""
from dataclasses import asdict
import csv

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .contact_masks import RGBSupport
from .first_frame_training import (
    Config, Encoder, PoseDecoder, FixtureSDF, as_tensor, encode, pose_errors, render_masks, terms, two_passes,
)
from .grasp_00015 import GRIP_Z, PLUG_QUAT_TCP
from .inhand_library import retrieve_top8


def raw_data(cache, original, test):
    with np.load(cache/'expanded_raw.npz') as new:
        assert new['sides'].tolist() == ['left','right']
        assert np.array_equal(new['episode'],np.arange(16,68))
        assert np.array_equal(new['split'],['train']*36+['validation']*8+['test']*8)
        take = (new['split']=='test') if test else (new['split']!='test')
        data = {k:new[k][take] for k in new.files if k!='sides'}
    if not test:
        old=original['split']=='train'
        assert np.array_equal(original['episode'][old], np.arange(12))
        data={k:np.concatenate((original[k][old],v)) for k,v in data.items()}
    assert data['reset'].all() and not data['previous_action'].any()
    assert data['history_valid'][:,-1].all() and not data['history_valid'][:,:-1].any()
    np.testing.assert_allclose(data['opening_m'],data['joint_position_m'].sum(1))
    assert data['label_sdf_m'].shape == (len(data['episode']),64)
    return data


def prepare_retrieval(renderer,data,library,original,cache):
    n=len(data['episode'])
    shape=data['valid'].shape[1:]
    result=dict(episode=data['episode'],observed=np.zeros((n,*shape),bool),
                library_index=np.full((n,8),-1,int),initial_cost=np.full((n,8),np.inf),
                initial_mask=np.zeros((n,8,*shape),bool),initial_pose=np.zeros((n,8,7)),
                evidence=np.zeros((n,2),bool))
    extractor=RGBSupport()
    with np.load(cache.parent/'ws-rgb/no_contact.npz') as bg:
        background=bg['rgb']
    for i,ep in enumerate(data['episode']):
        if ep<12:
            j=np.flatnonzero(original['episode']==ep).item()
            for k in ('observed','library_index','initial_cost','initial_mask','initial_pose'):
                result[k][i]=original[k][j]
            result['evidence'][i]=result['observed'][i].any(axis=(1,2))
        else:
            valid=data['valid'][i]
            available=valid.any(axis=(1,2))
            obs=extractor.extract(data['rgb'][i],background,valid,available)
            r=retrieve_top8(renderer,library,obs,data['joint_position_m'][i],data['reference_m'][i],valid,available)
            result['observed'][i]=obs
            result['evidence'][i]=r['contact_evidence']
            for field,key in [('library_index','index'),('initial_cost','cost'),('initial_mask','candidate_mask'),('initial_pose','pose')]:
                result[field][i,:r['count']]=r[key]
            print('PREPARED',ep,'K',r['count'],'evidence',r['contact_evidence'],flush=True)
    return result


def describe_training_coverage(data):
    old=data['episode']<12
    train=data['split']=='train'
    nominal=Rotation.from_quat(np.roll(PLUG_QUAT_TCP,-1))
    for name,subset in [('old12',old),('new36',train & ~old),('all48',train)]:
        p=data['label_pose'][subset].astype(float)
        rot=Rotation.from_quat(np.roll(p[:,3:],-1,axis=1))
        xyz=p[:,:3]*1000
        rv=np.rad2deg((nominal.inv()*rot).as_rotvec())
        print('COVERAGE',name,'xyz_mm',xyz.min(0).round(4),xyz.max(0).round(4),
              'local_rotvec_deg',rv.min(0).round(4),rv.max(0).round(4))
    nearest=[]
    for p in data['label_pose'][train & ~old]:
        t,r=pose_errors(data['label_pose'][old].astype(float),p.astype(float))
        nearest.append(1000*np.hypot(t,GRIP_Z*r).min())
    tcp=data['tcp_in_fixture'][train].astype(float)
    t,r=pose_errors(tcp,tcp[0])
    print('COVERAGE nearest_old_D_mm_min_median_max',np.percentile(nearest,[0,50,100]),
          'tcp_from_first_max_mm_deg',1000*t.max(),np.rad2deg(r.max()),
          'opening_range_mm',np.percentile(data['opening_m'][train],[0,100])*1000,flush=True)


def prepare_expanded(renderer,original,cache,library):
    data=raw_data(cache,original,False)
    describe_training_coverage(data)
    fields=prepare_retrieval(renderer,data,library,original,cache)
    data.update(fields)
    train=np.flatnonzero(data['split']=='train')
    rng=np.random.default_rng(1482)
    c=Config()
    eligible=np.zeros((len(train),8),bool)
    local_poses,local_masks=[],[]
    for i in train:
        available=data['library_index'][i]>=0
        gt=data['label_pose'][i].astype(float)
        distance,angle=pose_errors(data['initial_pose'][i,available],gt)
        eligible[i,available]=(distance<=c.local_m)&(np.rad2deg(angle)<=c.local_deg)
        # Four opposite pairs about the CAD origin use the existing TCP perturbation ranges.
        # Accept a pair only if BOTH poses are legal with bilateral support at the measured opening.
        q=Rotation.from_quat(np.roll(gt[3:],-1))
        poses,masks=[],[]
        for _ in range(192):
            dp=rng.uniform(-1,1,3)*c.perturb_translation_m
            dr=np.deg2rad(rng.uniform(-c.perturb_rotation_deg,c.perturb_rotation_deg,3))
            pair=[np.r_[gt[:3]+s*dp,np.roll((Rotation.from_rotvec(s*dr)*q).as_quat(),1)] for s in (1,-1)]
            mask,ok=render_masks(renderer,pair,data,i)
            if ok.all() and mask.any(axis=(2,3)).all():
                poses.extend(pair)
                masks.extend(mask)
            if len(poses)==8:
                break
        if len(poses)!=8:
            raise RuntimeError(f"Cannot form four legal perturbation pairs for episode {data['episode'][i]}")
        local_poses.append(poses)
        local_masks.append(masks)
    fields.update(eligible=eligible,local_pose=np.stack(local_poses),local_mask=np.stack(local_masks))
    np.savez_compressed(cache/'expanded_pool.tmp.npz',**fields)
    (cache/'expanded_pool.tmp.npz').replace(cache/'expanded_pool.npz')
    print('POOL eligible/local',int(eligible.sum()),len(train)*8,'retrieved per training episode',eligible.sum(1).tolist())


def load_model(cache,name,device):
    weights=torch.load(cache/name,map_location=device,weights_only=True)
    c=Config(**weights['config'])
    enc,dec=Encoder(c).to(device),PoseDecoder(c).to(device)
    enc.load_state_dict(weights['encoder'])
    dec.load_state_dict(weights['decoder'])
    return c,enc,dec


@torch.no_grad()
def evaluate_split(renderer,data,episodes,enc,dec,device,*,measure_variation=False):
    """Select C using scores only. All finite pose outputs count in the episode's error statistic."""
    enc.eval()
    dec.eval()
    records=[]
    for i in episodes:
        ids=data['library_index'][i]
        take=ids>=0
        ids=ids[take]
        n=len(ids)
        row=dict(episode=int(data['episode'][i]),count=n,evidence=data['evidence'][i].copy(),ids=ids)
        if n:
            m,_=encode(enc,data,i,device)
            path,score,ok1=two_passes(renderer,dec,m,data,i,as_tensor(data['initial_pose'][i,take],device),
                                      data['initial_mask'][i,take])
            usable=np.flatnonzero(np.isfinite(score['cost']) & data['evidence'][i].any())
            winner=int(usable[np.argmin(score['cost'][usable])]) if len(usable) else -1
            pairs=[]
            # Truth is read only after all masks have been re-scored and the output index is fixed.
            for pose in path:
                dt,dr=pose_errors(pose.cpu().double().numpy(),data['label_pose'][i].astype(float))
                pairs.append(np.column_stack((1000*dt,np.rad2deg(dr),1000*np.hypot(dt,GRIP_Z*dr))))
            errors=np.stack(pairs,axis=1)
            row.update(errors=errors,ok1=ok1,ok2=score['candidate_valid'],winner=winner,cost=score['cost'])
            if measure_variation:
                p0,p2=[path[k].cpu().double().numpy() for k in (0,2)]
                gt=data['label_pose'][i].astype(float)
                q0=Rotation.from_quat(np.roll(p0[:,3:],-1,axis=1))
                q2=Rotation.from_quat(np.roll(p2[:,3:],-1,axis=1))
                qgt=Rotation.from_quat(np.roll(gt[3:],-1))
                predicted=(1000*(p2[:,:3]-p0[:,:3]),np.rad2deg((q2*q0.inv()).as_rotvec()))
                required=(1000*(gt[:3]-p0[:,:3]),np.rad2deg((qgt*q0.inv()).as_rotvec()))
                variation=[]
                for x,y in zip(predicted,required):
                    x=x-x.mean(0)
                    y=y-y.mean(0)
                    denom=np.linalg.norm(x)*np.linalg.norm(y)
                    variation.extend((np.linalg.norm(x)/np.sqrt(n),np.linalg.norm(y)/np.sqrt(n),
                                      np.sum(x*y)/denom if denom>0 else np.nan))
                row['variation']=variation
        else:
            row.update(errors=np.empty((0,3,3)),ok1=np.zeros(0,bool),ok2=np.zeros(0,bool),winner=-1,cost=[])
        records.append(row)
    # An episode with no pose has undefined component means and infinite selection distance.
    stage=np.mean([r['errors'].mean(0) if r['count'] else np.tile([np.nan,np.nan,np.inf],(3,1))
                   for r in records],axis=0)
    return records,stage


def failures(rows):
    return [sum(r['count']==0 for r in rows),sum(8-r['count'] for r in rows),
            sum((~r['ok1']).sum() for r in rows),sum((~r['ok2']).sum() for r in rows),
            sum(r['winner']<0 for r in rows)]


def plot_curve(cache,curve):
    from matplotlib.figure import Figure
    curve=np.asarray(curve)
    steps=curve[:,0]
    best_idx=np.argmin(curve[:,3])
    fig=Figure(figsize=(8.5,5.5),layout='constrained')
    val,loss=fig.subplots(2,1,sharex=True)
    val.plot(steps,curve[:,3],'o-',label='Validation D (mm)')
    val.scatter(steps[best_idx],curve[best_idx,3],s=80,facecolor='white',edgecolor='black',
                label=f'Selected step {int(steps[best_idx])}',zorder=4)
    val.set_ylabel('Episode-mean D (mm)')
    val.legend()
    for k,factor,name in [(4,1,'Translation'),(5,2000,'Rotation × 2000'),(6,0.5,'SDF × 0.5')]:
        loss.plot(steps[1:],curve[1:,k]*factor,label=name)
    loss.set_ylabel('Weighted training terms')
    loss.set_xlabel('Optimizer updates')
    loss.legend(ncol=3)
    for ax in (val,loss):
        ax.grid(alpha=.2)
    fig.savefig(cache/'expanded_curve.png',dpi=150)


def train_expanded(renderer,original,cache,device):
    c,enc,dec=load_model(cache,'four_diagnostic.pt',device)
    torch.manual_seed(c.seed)
    rng=np.random.default_rng(1483)
    data=raw_data(cache,original,False)
    with np.load(cache/'expanded_pool.npz') as f:
        np.testing.assert_array_equal(data['episode'],f['episode'])
        pool=dict(f)
    data.update(pool)
    train=np.flatnonzero(data['split']=='train')
    val=np.flatnonzero(data['split']=='validation')
    sdf=FixtureSDF().to(device)
    weights=as_tensor([c.translation_weight,c.rotation_weight,c.sdf_weight],device)
    params=[*enc.parameters(),*dec.parameters()]
    opt=torch.optim.AdamW(params,lr=c.lr,weight_decay=c.weight_decay)
    starts=np.concatenate((data['initial_pose'][train],pool['local_pose']),axis=1)
    masks=np.concatenate((data['initial_mask'][train],pool['local_mask']),axis=1)
    eligible=np.concatenate((pool['eligible'],np.ones_like(pool['eligible'])),axis=1)
    queues=[[] for _ in train]
    usage=np.zeros(eligible.shape,int)
    supervised=np.zeros_like(usage)
    visits=np.zeros(len(train),int)
    best=np.inf
    stale=0
    loss_sum=np.zeros(3)
    supervised_count=0
    curve=[]
    for step in range(2001):
        if step:
            if (step-1)%len(train)==0:
                order=rng.permutation(train)
            i=order[(step-1)%len(train)]
            if not len(queues[i]):
                queues[i]=rng.permutation(np.flatnonzero(eligible[i]))
            picks,queues[i]=queues[i][:4],queues[i][4:]
            usage[i,picks]+=1
            visits[i]+=1
            enc.train()
            dec.train()
            opt.zero_grad(set_to_none=True)
            m,_=encode(enc,data,i,device)
            path,_,ok=two_passes(renderer,dec,m,data,i,as_tensor(starts[i,picks],device),masks[i,picks])
            if not ok.any():
                raise RuntimeError(f"All intermediates invalid at step {step}, episode {data['episode'][i]}")
            supervised[i,picks[ok]]+=1
            loss=terms(sdf,data,i,path[-1][torch.as_tensor(ok,device=device)],c)
            (loss@weights).backward()
            torch.nn.utils.clip_grad_norm_(params,c.clip_grad,error_if_nonfinite=True)
            opt.step()
            loss_sum+=loss.detach().cpu().numpy()*ok.sum()
            supervised_count+=ok.sum()
        if step%100:
            continue
        records,stage=evaluate_split(renderer,data,val,enc,dec,device)
        d=stage[-1,2]
        losses=loss_sum/supervised_count if supervised_count else np.full(3,np.nan)
        if step==0 or d<best:
            best=d
            stale=0
            torch.save(dict(config=asdict(c),encoder=enc.state_dict(),decoder=dec.state_dict(),step=step,
                            validation_D_mm=float(d)),cache/'expanded_best.tmp.pt')
            (cache/'expanded_best.tmp.pt').replace(cache/'expanded_best.pt')
        else:
            stale+=1
        curve.append([step,*stage[-1],*losses,*failures(records),int(usage.sum()),int(supervised.sum())])
        print('VALID',step,'mm_deg_D',stage[-1].round(5),'best',round(best,5),'stale',stale,
              'failures',failures(records),'processed',usage.sum(),flush=True)
        loss_sum.fill(0)
        supervised_count=0
        if stale==5:
            break
    np.savetxt(cache/'expanded_curve.csv',curve,delimiter=',',fmt='%.9g',comments='',
               header='step,val_mm,val_deg,val_D_mm,train_Lp,train_LR,train_Lsdf,empty_retrieval,missing_slots,invalid1,invalid_through2,no_output,candidates_seen,candidates_supervised')
    plot_curve(cache,curve)
    np.savez_compressed(cache/'expanded_usage.npz',episode=data['episode'][train],visits=visits,eligible=eligible,
                        presented=usage,supervised=supervised)
    print('TRAIN_DONE',step,'eligible/seen/supervised by source',
          [(int(eligible[:,s].sum()),int(usage[:,s].sum()),int(supervised[:,s].sum())) for s in (slice(8),slice(8,None))],
          'unused',int((eligible&(usage==0)).sum()),'not_supervised',int((eligible&(supervised==0)).sum()),
          'visits range',visits.min(),visits.max(),flush=True)


def test_expanded(renderer,original,cache,library,device):
    # Resolve the selected checkpoint before preparing any new test candidate.
    _,enc,dec=load_model(cache,'expanded_best.pt',device)
    data=raw_data(cache,original,True)
    data.update(prepare_retrieval(renderer,data,library,original,cache))
    rows,stage=evaluate_split(renderer,data,range(len(data['episode'])),enc,dec,device,measure_variation=True)
    abc=[]
    with (cache/'expanded_test_candidates.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['episode','initial_rank','library_id','valid1','valid_through2','initial_cost','final_cost',
                         *[f'{key}_{t}' for t in range(3) for key in ('mm','deg','D_mm')]])
        for i,row in enumerate(rows):
            e=row['errors']
            for j,idx in enumerate(row['ids']):
                writer.writerow([row['episode'],j+1,idx,int(row['ok1'][j]),int(row['ok2'][j]),
                                 data['initial_cost'][i,j],row['cost'][j],*e[j].ravel()])
            a,b,candidate=[np.full(3,np.nan) for _ in range(3)]
            first=selected=-1
            if len(e) and row['evidence'].any():
                first=row['ids'][0]
                a,b=e[0,0],e[0,2]
            win=row['winner']
            if win>=0:
                selected=row['ids'][win]
                candidate=e[win,2]
            abc.append([row['episode'],row['count'],*row['evidence'],int((~row['ok1']).sum()),
                        int((~row['ok2']).sum()),first,selected,*a,*b,*candidate,*row.get('variation',[np.nan]*6)])
    np.savetxt(cache/'expanded_test_abc.csv',abc,fmt='%.9g',delimiter=',',comments='',
               header='episode,count,left_evidence,right_evidence,invalid1,invalid_through2,id_AB,id_C,A_mm,A_deg,A_D_mm,B_mm,B_deg,B_D_mm,C_mm,C_deg,C_D_mm,center_pred_rms_mm,center_need_rms_mm,center_cos_t,center_pred_rms_deg,center_need_rms_deg,center_cos_r')
    print('TEST episode_mean stages mm_deg_D',stage.tolist(),'ABC',np.mean(np.array(abc)[:,8:17],0).reshape(3,3).tolist(),
          'failures empty/missing_slots/invalid1/invalid_through2/no_output',failures(rows),flush=True)
