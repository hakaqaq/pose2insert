"""Frozen, paired rescoring of the same validation candidates; truth is only used offline."""
import csv

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .contact_masks import RGBSupport, compare_masks
from .expanded_pose import raw_data, load_model
from .first_frame_training import as_tensor, encode, pose_errors, render_masks, two_passes
from .grasp_00015 import GRIP_Z
from .inhand_library import select_distinct


def errors(poses, gt):
    dt, dr = pose_errors(poses.astype(float), gt.astype(float))
    return np.column_stack((dt*1000, np.rad2deg(dr), 1000*np.hypot(dt,GRIP_Z*dr)))


def winner(score):
    # Same stable order as evaluate_split: the incoming list is the original retrieval order.
    valid = np.flatnonzero(np.isfinite(score['cost']) & score['contact_evidence'].any())
    return int(valid[np.argmin(score['cost'][valid])]) if len(valid) else -1


def physical_control(renderer, cache):
    # Independent RTX labels in a different recording. These are not labels for the reset episodes.
    with np.load(cache.parent/'ws-mask/holdout.npz') as clip:
        for phase in ('close_3','stable','open_4'):
            i = clip['phase'].tolist().index(phase)
            T = clip['label_T_TCP_P'][i]
            p = np.r_[T[:3,3], np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(),1)]
            valid=clip['valid'][i]
            pred=renderer.render_contact(p,clip['joint_position_m'][i],clip['reference_m'],valid)
            s=compare_masks(clip['label_mask'][i],pred['contact'],valid,clip['available'][i],pred['candidate_valid'])
            print('INDEPENDENT_CLIP',phase,'Dice',s['dice'],'boundary_px',s['boundary_px'])


def preview(cache, row):
    from PIL import Image, ImageDraw, ImageFont
    ep, rgb, obs, ideal, masks, ids, C, rgb_score, ideal_score, err = row
    width,height = obs.shape[2]*2,obs.shape[1]*2
    canvas=Image.new('RGB',(4*width+50,4*height+199),'white')
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('DejaVuSans.ttf',15)
    def paste(col,y,arr):
        canvas.paste(Image.fromarray(arr).resize((width,height),Image.Resampling.NEAREST),(12+(width+8)*col,y))
    draw.text((12,8),f'Validation reset {ep}   |   Fixed final poses   |   Left sensor above right sensor',fill='black',font=font)
    for col,title in enumerate(('Recorded RGB','Frozen RGB mask','Ideal CAD reference','RGB vs ideal')):
        draw.text((12+(width+8)*col,36),title,fill='black',font=font)
    def overlay(a,b):
        img=np.zeros((*a.shape,3),np.uint8)
        img[a&b]=[205,205,205]
        img[a&~b]=[240,117,63]
        img[b&~a]=[56,173,227]
        return img
    for side in range(2):
        for j,a in enumerate((rgb[side],obs[side]*np.uint8(255),ideal[side]*np.uint8(255),overlay(obs[side],ideal[side]))):
            paste(j,59+side*(height+2),a)
    y=72+2*height
    for k,j in enumerate((0,C)):
        col=2*k
        draw.text((12+(width+8)*col,y),f"{'B' if k==0 else 'C'}   ID {ids[j]}   |   {err[j,0]:.3f} mm, {err[j,1]:.3f} deg, D {err[j,2]:.3f} mm",fill='black',font=font)
        for c,(target,s,name) in enumerate(((obs,rgb_score,'RGB'),(ideal,ideal_score,'ideal'))):
            draw.text((12+(width+8)*(col+c),y+26),f"{name} vs CAD     J={s['cost'][j]:.5f}",fill='black',font=font)
            for side in range(2):
                paste(col+c,y+51+side*(height+2),overlay(target[side],masks[j,side]))
    draw.text((12,canvas.height-52),'Gray: both masks     Orange: reference only     Blue: prediction only.   Top-right: orange RGB-only, blue ideal-only.',fill='black',font=font)
    draw.text((12,canvas.height-28),'Ideal reference uses logged in-hand pose and CAD. This validation frame has no saved independent height label.',fill='black',font=font)
    canvas.save(cache/'score_validation.png')


@torch.no_grad()
def diagnose(renderer,original,cache,library,device):
    _,enc,dec=load_model(cache,'expanded_best.pt',device)
    enc.eval(); dec.eval()
    data=raw_data(cache,original,False)
    with np.load(cache/'expanded_pool.npz') as f:
        np.testing.assert_array_equal(f['episode'],data['episode'])
        data.update({k:f[k] for k in ('observed','initial_mask','initial_pose','initial_cost','library_index')})
    with np.load(cache.parent/'ws-rgb/no_contact.npz') as f:
        bg=f['rgb']
    extractor=RGBSupport()
    physical_control(renderer,cache)
    # Reuse the eight recorded IDs for the known test regression. Never rescan or extend the library.
    test=raw_data(cache,original,True)
    t=np.flatnonzero(test['episode']==61).item()
    old=np.genfromtxt(cache/'expanded_test_candidates.csv',names=True,delimiter=',')
    old=np.sort(old[old['episode']==61],order='initial_rank')
    test_ids=old['library_id'].astype(int)
    test['observed']=np.zeros_like(test['valid'])
    test['observed'][t]=extractor.extract(test['rgb'][t],bg,test['valid'][t],test['valid'][t].any((1,2)))
    frames=[(data,i,'validation') for i in np.flatnonzero(data['split']=='validation')]
    frames.append((test,t,'known61'))
    candidates=[]; summary=[]; example=None; worst=-np.inf
    for data,i,split in frames:
        ep=int(data['episode'][i]); valid=data['valid'][i]; available=valid.any((1,2)); gt=data['label_pose'][i]
        obs=extractor.extract(data['rgb'][i],bg,valid,available)
        np.testing.assert_array_equal(obs,data['observed'][i])
        if split=='validation':
            active=data['library_index'][i]>=0
            ids=data['library_index'][i,active]
            p=data['initial_pose'][i,active]
            np.testing.assert_array_equal(p,library[ids])
            cached=data['initial_cost'][i,active]
        else:
            ids=test_ids
            p=library[ids]
            cached=old['initial_cost']
        m0,ok0=render_masks(renderer,p,data,i)
        if split=='validation':
            np.testing.assert_array_equal(m0,data['initial_mask'][i,active])
        s0=compare_masks(obs,m0,valid,available,ok0)
        np.testing.assert_allclose(cached,s0['cost'],atol=1e-10,rtol=0)
        assert np.lexsort((ids,s0['cost'])).tolist()==list(range(len(ids)))
        fp32,k32=render_masks(renderer,p.astype(np.float32),data,i)
        s32=compare_masks(obs,fp32,valid,available,k32)
        memory,_=encode(enc,data,i,device)
        path,s,first_ok=two_passes(renderer,dec,memory,data,i,as_tensor(p,device),m0)
        final=path[-1].cpu().double().numpy()
        masks,ok2=render_masks(renderer,final,data,i)
        flags=ok2 & first_ok
        repeated=compare_masks(obs,masks,valid,available,flags)
        for key in ('cost','dice','boundary_norm'):
            np.testing.assert_allclose(s[key],repeated[key],atol=1e-10,rtol=0)
        C=winner(s)
        assert C>=0 and flags[0]
        # Individually check the B/C CAD projection and side-specific score, including row identity.
        for j in set((0,C)):
            single=renderer.render_contact(final[j],data['joint_position_m'][i],data['reference_m'][i],valid)
            np.testing.assert_array_equal(single['contact'],masks[j])
            one=compare_masks(obs,single['contact'],valid,available,first_ok[j] and single['candidate_valid'])
            for key in ('cost','dice','boundary_px','boundary_norm'):
                np.testing.assert_allclose(one[key],s[key][j],atol=1e-10,rtol=0)
        ref=renderer.render(gt.astype(float),data['joint_position_m'][i],data['reference_m'][i],valid)
        ideal,ok=render_masks(renderer,gt[None].astype(float),data,i)
        assert ok.item()
        ideal=ideal[0]
        np.testing.assert_array_equal(ref['contact'][valid],ideal[valid])
        si=compare_masks(ideal,masks,valid,available,flags)
        agreement=compare_masks(obs,ideal,valid,available,True)
        rgb_mae=np.abs(ref['rgb'].astype(float)-data['rgb'][i])[valid].mean()
        I=winner(si); assert I>=0
        e0=errors(p,gt); err=errors(final,gt); best=int(np.argmin(err[:,2]))
        if split=='known61':
            np.testing.assert_allclose(s['cost'],old['final_cost'],rtol=0,atol=1e-8)
            np.testing.assert_allclose(err[:,2],old['D_mm_2'],rtol=0,atol=1e-5)
        # Use the existing retrieval pose radii after refinement, solely to measure distinct rivals.
        keep=select_distinct(final,s['cost'])
        ideal_keep=select_distinct(final,si['cost'])
        def distinct_gap(ranking,score):
            return score['cost'][ranking[1]]-score['cost'][ranking[0]] if len(ranking)>1 else np.nan
        reconstructed=extractor.extract(ref['rgb'],bg,valid,available)
        reconstructed_dice=compare_masks(obs,reconstructed,valid,available,True)['dice']
        summary.append([split,ep,ids[0],*e0[0],*err[0],ids[C],*err[C],ids[I],*err[I],ids[best],*err[best],
                        *agreement['dice'],*obs.sum((1,2)),*ideal.sum((1,2)),rgb_mae,int(flags.sum()),
                        np.max(np.abs(cached-s0['cost'])),np.max(np.abs(cached-s32['cost'])),(fp32!=m0).sum(),
                        len(keep),ids[keep[1]] if len(keep)>1 else -1,distinct_gap(keep,s),
                        len(ideal_keep),distinct_gap(ideal_keep,si),*reconstructed_dice,
                        s['cost'][0],s['cost'][C],s['cost'][0]-s['cost'][C],
                        *available,*s['contact_evidence']])
        for j,id_ in enumerate(ids):
            candidates.append([split,ep,j+1,id_,*final[j],*err[j],int(flags[j]),cached[j],s0['cost'][j],
                               *s['dice'][j],*s['boundary_px'][j],*s['boundary_norm'][j],s['cost'][j],
                               *si['dice'][j],*si['boundary_px'][j],*si['boundary_norm'][j],si['cost'][j]])
        print(split,ep,'id_B_C_ideal_minD',ids[[0,C,I,best]],'D_A_B_C_ideal_min',e0[0,2],err[[0,C,I,best],2],
              'Jrgb_B_C',s['cost'][[0,C]],'Jideal_B_C',si['cost'][[0,C]],'DiceRGBvsIdeal',agreement['dice'],
              'rgb_MAE',rgb_mae,flush=True)
        if split=='validation' and C!=0 and err[C,2]-err[0,2]>worst:
            worst=err[C,2]-err[0,2]
            example=ep,data['rgb'][i],obs,ideal,masks,ids,C,s,si,err
    for name,header,values in [
        ('frames','episode id_AB A_mm A_deg A_D B_mm B_deg B_D id_C C_mm C_deg C_D id_ideal ideal_mm ideal_deg ideal_D id_nearest nearest_mm nearest_deg nearest_D rgb_ideal_dice_L rgb_ideal_dice_R rgb_area_L rgb_area_R ideal_area_L ideal_area_R rgb_MAE valid_count cache_diff fp32_diff fp32_px distinct_count runner_id distinct_gap ideal_distinct_count ideal_distinct_gap extracted_reconstructed_dice_L extracted_reconstructed_dice_R J_B J_C J_B_minus_C usable_L usable_R evidence_L evidence_R',summary),
        ('candidates','episode initial_rank id x y z qw qx qy qz final_mm final_deg final_D valid J_cached J_recast dice_L dice_R boundary_px_L boundary_px_R boundary_norm_L boundary_norm_R J_rgb ideal_dice_L ideal_dice_R ideal_boundary_px_L ideal_boundary_px_R ideal_boundary_norm_L ideal_boundary_norm_R J_ideal',candidates)]:
        for split in ('validation','known61'):
            with (cache/f'score_{split}_{name}.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(header.split())
                w.writerows(row[1:] for row in values if row[0]==split)
    if example:
        preview(cache,example)


def rgb_preview(path, episode, observed, valid, winners):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(14, 4.3), layout='constrained')
    for side, side_name in enumerate(('Left', 'Right')):
        ax = axes[side, 0]
        ax.imshow(observed[side], interpolation='nearest')
        ax.set_title(f'{side_name} observation')
        for j, (name, row, image, difference) in enumerate(winners):
            ax = axes[side, 1 + 2*j]
            ax.imshow(image[side], interpolation='nearest')
            ax.set_title(f"{name}  ID {row['id']}\n{row['final_mm']:.3f} mm   {row['final_deg']:.3f}°")
            ax = axes[side, 2 + 2*j]
            error = np.ma.array(difference[side].mean(axis=-1), mask=~valid[side])
            heat = ax.imshow(error, cmap='inferno', vmin=0, vmax=15, interpolation='nearest')
            ax.set_title(f"Absolute RGB error\nMAE {error.mean():.3f} DN")
        for ax in axes[side]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(heat, ax=axes[:, -1], label='Channel-mean error (DN)', extend='max', shrink=.8)
    fig.suptitle(f'Validation reset {episode}   |   C: mask winner     R: RGB winner')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare_final_rgb(renderer, cache):
    """Rank archived validation poses at measured apertures. No learned forward pass is needed."""
    from .candidate_00015 import rgb_error

    candidates = np.genfromtxt(cache/'score_validation_candidates.csv', names=True, delimiter=',', dtype=None)
    frames = np.genfromtxt(cache/'score_validation_frames.csv', names=True, delimiter=',', dtype=None)
    candidate_rows, frame_rows = [], []
    example = None
    with np.load(cache/'expanded_raw.npz') as raw:
        np.testing.assert_array_equal(raw['sides'], ['left', 'right'])
        indices = np.flatnonzero(raw['split'] == 'validation')
        np.testing.assert_array_equal(raw['episode'][indices], frames['episode'])
        # Load the validation slices once from the compressed episode archive.
        data = {k: raw[k][indices] for k in ('rgb', 'valid', 'reference_m', 'joint_position_m', 'label_pose')}
    for i, frame in enumerate(frames):
        ep = frame['episode']
        rows = np.sort(candidates[candidates['episode'] == ep], order='initial_rank')
        np.testing.assert_array_equal(rows['initial_rank'], np.arange(1, 9))
        assert len(np.unique(rows['id'])) == len(rows)
        valid = data['valid'][i]
        observed = data['rgb'][i]
        observed_float = observed.astype(np.float64)
        assert valid.any(axis=(1, 2)).all() and frame['evidence_L'] and frame['evidence_R']
        def render_score(pose):
            rgb = renderer.render(pose, data['joint_position_m'][i], data['reference_m'][i], valid)['rgb']
            diff, _ = rgb_error(rgb, observed_float, valid)
            side_mae = np.array([d[v].mean() for d, v in zip(diff, valid)])
            return rgb, diff, side_mae

        images = {}
        costs = np.full(len(rows), np.inf)
        for j, row in enumerate(rows):
            mae = [np.nan, np.nan]
            if row['valid'] and np.isfinite(row['J_rgb']):
                pose = np.array([row[k] for k in ('x','y','z','qw','qx','qy','qz')])
                rgb, diff, mae = render_score(pose)
                images[j] = rgb, diff
                costs[j] = np.mean(mae)
                assert np.isfinite(costs[j])
            candidate_rows.append([ep, row['initial_rank'], row['id'], row['valid'], row['J_rgb'],
                                   *mae, costs[j], row['final_mm'], row['final_deg'], row['final_D']])
        # Stable input order is the initial retrieval rank. Only cached eligible candidates compete.
        eligible = np.flatnonzero(np.isfinite(costs))
        assert len(eligible) == frame['valid_count'] and len(eligible) > 0
        b = 0
        c = eligible[np.argmin(rows['J_rgb'][eligible])]
        r = eligible[np.argmin(costs[eligible])]
        assert rows['id'][b] == frame['id_AB'] and rows['id'][c] == frame['id_C']
        # Truth and pose errors are used only after the two winners have been selected.
        nearest = eligible[np.argmin(rows['final_D'][eligible])]
        _, _, gt_mae = render_score(data['label_pose'][i])
        fields = [rows[k][field] for k in (b, c, r, nearest)
                  for field in ('id', 'final_mm', 'final_deg', 'final_D')]
        frame_rows.append([ep, *fields, costs[c], costs[r], *gt_mae, gt_mae.mean(), len(eligible)])
        # Show the first disagreement in episode order, or the first episode if all winners agree.
        if example is None or (c != r and not example[0]):
            winners = [(name, rows[k], *images[k]) for name, k in (('C', c), ('R', r))]
            example = c != r, ep, observed, valid, winners

    frame_header = [f'{name}_{field}' for name in ('B','C','R','nearest') for field in ('id','mm','deg','D')]
    for suffix, header, values in (
        ('frames', ['episode', *frame_header, 'C_MAE', 'R_MAE', 'GT_MAE_L', 'GT_MAE_R', 'GT_MAE', 'count'], frame_rows),
        ('candidates', 'episode rank id valid mask_cost MAE_L MAE_R MAE final_mm final_deg final_D'.split(), candidate_rows),
    ):
        with (cache/f'score_rgb_{suffix}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(values)
    rgb_preview(cache/'score_rgb_validation.png', *example[1:])
