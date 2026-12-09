"""Evaluate the two selected Decoders on symmetric X starts in the original splits."""

from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_training import OUT as CHECKPOINTS
from decoder_matched_training import RGBComparison
from decoder_signed_response import DEVICE
from decoder_supervised import context, passes, raw_pool
from pose_stage_diagnostic import perturb

OUT = CHECKPOINTS / "frozen-x-fit"
OFFSETS_UM = (-150, 0, 150)


def summarize(pairs):
    rows = []
    for profile, split, turn in sorted({(p["profile"], p["split"], p["turn"]) for p in pairs}):
        group = [p for p in pairs if (p["profile"], p["split"], p["turn"]) == (profile, split, turn)]
        valid = [p for p in group if p["valid"]]
        exact = [p["exact_um"] for p in group if p["exact_valid"]]
        outputs = [p[k] for p in valid for k in ("left_um", "right_um")]
        rows.append(dict(
            profile=profile, split=split, turn=turn, pairs=len(group), valid=len(valid),
            positive=sum(u > 1 for u in outputs), negative=sum(u < -1 for u in outputs),
            both_correct=sum(p["both_correct"] for p in valid),
            both_shrink=sum(p["both_shrink"] for p in valid),
            median_gain=np.median([p["gain"] for p in valid]),
            median_bias_um=np.median([p["bias_um"] for p in valid]),
            median_exact_um=np.median(exact), median_abs_exact_um=np.median(np.abs(exact)),
            exact_valid=len(exact),
        ))
    return rows


@torch.inference_mode()
def run():
    from pose_while_inserting.first_frame_training import encode, render_masks

    _, enc, dec, renderer, extractor, bg, _ = context(DEVICE)
    enc.eval().requires_grad_(False)
    dec.eval().requires_grad_(False)
    _, data = raw_pool()
    splits, counts = np.unique(data["split"], return_counts=True)
    assert dict(zip(splits, counts)) == {"train": 48, "validation": 8}
    assert len(np.unique(data["episode"])) == 56
    memories = [encode(enc, data, i, DEVICE)[0] for i in range(56)]
    states, pairs = [], []
    for profile, r in (("legacy", renderer), ("rgb_matched", RGBComparison(renderer, extractor, bg))):
        ck = torch.load(CHECKPOINTS / f"{profile}_best.pt", weights_only=True, map_location="cpu")
        assert ck["profile"] == profile
        dec.load_state_dict(ck["decoder"])
        for i, ep in enumerate(data["episode"]):
            gt = data["label_pose"][i].astype(float)
            start = np.stack([perturb(gt, [u / 1000, 0, 0], np.zeros(3)) for u in OFFSETS_UM])
            masks, ok = render_masks(r, start, data, i)
            rows = {}
            ids = np.flatnonzero(ok)
            if len(ids):
                paths, valid = passes(r, dec, memories[i], data, i, start[ids], masks[ids])
                for turn, tensor in enumerate(paths):
                    for k, j in enumerate(ids):
                        rows[turn, j] = (tensor[k, 0].item(), bool(valid[turn, k]))
            meta = dict(profile=profile, checkpoint_step=ck["step"], split=data["split"][i], episode=int(ep))
            for turn in (0, 1, 2):
                u, legal = [], []
                for j, offset in enumerate(OFFSETS_UM):
                    x, alive = rows.get((turn, j), (np.nan, False))
                    displacement = 1e6 * (x - start[j, 0])
                    u.append(displacement)
                    legal.append(alive)
                    states.append(dict(**meta, turn=turn, offset_um=offset, legal=int(alive),
                                       x_gt_m=gt[0], x_candidate_m=start[j, 0], x_current_m=x,
                                       update_um=displacement, remaining_um=1e6 * (x - gt[0])))
                if turn:
                    left, exact, right = u
                    ok_pair = legal[0] and legal[2]
                    pairs.append(dict(**meta, turn=turn, valid=int(ok_pair), exact_valid=int(legal[1]),
                                      left_um=left, right_um=right, exact_um=exact,
                                      gain=(left-right)/300, bias_um=(left+right)/2,
                                      both_correct=int(ok_pair and left > 1 and right < -1),
                                      both_shrink=int(ok_pair and abs(left-150) < 150 and abs(right+150) < 150)))
    OUT.mkdir(exist_ok=True)
    write(OUT / "states.csv", states)
    write(OUT / "pairs.csv", pairs)
    write(OUT / "summary.csv", summarize(pairs))
    print(f"{len(states)} stage records, {len(pairs)} pair records in {OUT}", flush=True)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device=DEVICE, kit_args="--/persistent/isaac/asset_root/cloud="
                      + str(Path.home() / ".cache/pose_while_inserting/official")).app
    run()
    app.close()
