"""Prepare cached reset-frame proposals, train perception, or evaluate a frozen checkpoint."""
import argparse
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher

CACHE = Path.home()/'.cache/pose_while_inserting/first-pose'


def prepare(renderer, frames, poses):
    from pose_while_inserting.contact_masks import RGBSupport
    from pose_while_inserting.inhand_library import retrieve_top8, pose_errors

    extractor = RGBSupport()
    with np.load(CACHE.parent/'ws-rgb/no_contact.npz') as bg:
        background = bg['rgb']
    masks, indices, candidates, scores = [], [], [], []
    for i, rgb in enumerate(frames['rgb']):
        valid = frames['valid'][i]
        available = valid.any(axis=(1,2))
        observed = extractor.extract(rgb, background, valid, available)
        r = retrieve_top8(renderer, poses, observed, frames['joint_position_m'][i], frames['reference_m'][i],
                          valid, available)
        if r['count'] != 8 or not r['contact_evidence'].all():
            raise ValueError(f'Episode {i} lacks bilateral support or eight initial candidates')
        masks.append(observed)
        indices.append(r['index'])
        candidates.append(r['candidate_mask'])
        scores.append(r['cost'])
        print('PREPARED', i, r['index'], flush=True)
    frames.update(observed=np.stack(masks), library_index=np.stack(indices), initial_mask=np.stack(candidates),
                  initial_pose=poses[np.stack(indices)], initial_cost=np.stack(scores))
    temp = CACHE/'prepared.tmp.npz'
    np.savez_compressed(temp, **frames)
    temp.replace(CACHE/'frames.npz')
    errs = [pose_errors(frames['initial_pose'][i],frames['label_pose'][i])
            for i in np.flatnonzero(frames['split']=='train')]
    d,r = np.stack(errs).transpose(1,0,2)
    print('TRAIN_TOP8_MEDIAN_P90_mm_deg', np.percentile(d*1000,[50,90]), np.percentile(np.rad2deg(r),[50,90]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare','train','evaluate','evaluate-train','fit-four','score-path','score-rgb','sequence-train','sequence-evaluate','stability-baseline','stability-probe','stability-train','stability-evaluate'])
    parser.add_argument('--expanded', action='store_true', help='Use the 48/8/8 reset study (prepare/train/evaluate/score-path/score-rgb).')
    parser.add_argument('--updates',type=int,choices=range(100,1001,100),default=1000,metavar='100..1000')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.expanded and args.mode not in ('prepare','train','evaluate','score-path','score-rgb'):
        parser.error('--expanded supports prepare, train, evaluate, score-path and score-rgb')
    app = AppLauncher(args,fast_shutdown=False).app
    try:
        from pose_while_inserting.candidate_00015 import CandidateRenderer
        if args.mode == 'score-rgb':
            from pose_while_inserting.score_path import compare_final_rgb
            compare_final_rgb(CandidateRenderer(args.device), CACHE)
            return
        from retrieve_00015 import RESOURCE
        if args.mode.startswith('stability-'):
            from pose_while_inserting.pose_stability import run
            with np.load(RESOURCE) as f:
                run(args.mode, CandidateRenderer(args.device), f['poses'], args.device)
            return
        if args.mode in ('sequence-train','sequence-evaluate'):
            from pose_while_inserting.sequence_pose import run_temporal
            with np.load(RESOURCE) as f:
                run_temporal(CandidateRenderer(args.device),f['poses'],args.device,
                             evaluate_only=args.mode=='sequence-evaluate',budget=args.updates)
            return
        with np.load(CACHE/'frames.npz') as data:
            frames = dict(data)
        assert frames['sides'].tolist() == ['left','right']
        assert len(np.unique(frames['episode'])) == len(frames['episode'])
        assert frames['reset'].all() and not frames['previous_action'].any()
        assert frames['history_valid'][:,-1].all() and not frames['history_valid'][:,:-1].any()
        np.testing.assert_allclose(frames['opening_m'], frames['joint_position_m'].sum(1))
        renderer = CandidateRenderer(args.device)
        if args.mode == 'score-path':
            from pose_while_inserting.score_path import diagnose
            with np.load(RESOURCE) as library:
                diagnose(renderer,frames,CACHE,library['poses'],args.device)
        elif args.expanded:
            from pose_while_inserting.expanded_pose import prepare_expanded, train_expanded, test_expanded
            if args.mode == 'train':
                train_expanded(renderer,frames,CACHE,args.device)
            else:
                with np.load(RESOURCE) as library:
                    if args.mode == 'prepare':
                        prepare_expanded(renderer,frames,CACHE,library['poses'])
                    else:
                        test_expanded(renderer,frames,CACHE,library['poses'],args.device)
        elif args.mode == 'prepare':
            with np.load(RESOURCE) as library:
                prepare(renderer, frames, library['poses'])
        elif args.mode == 'evaluate-train':
            from pose_while_inserting.pose_diagnostic import evaluate_train
            evaluate_train(renderer, frames, CACHE, args.device)
        elif args.mode == 'fit-four':
            from pose_while_inserting.pose_diagnostic import fit_four
            fit_four(renderer, frames, CACHE, args.device)
        else:
            from pose_while_inserting.first_frame_training import train, evaluate
            (train if args.mode == 'train' else evaluate)(renderer, frames, CACHE, args.device)
    finally:
        app.close()


if __name__ == '__main__':
    main()
