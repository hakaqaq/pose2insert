"""Single-rollout diagnostic archive; segment ends carry actual handoff/bootstrap state."""

from dataclasses import asdict
import json

import numpy as np
import torch


def save_batch(out, segments, source, rng, cfg):
    arrays = {}

    def add(k, values):
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        arrays.setdefault(k, []).append(np.asarray(values))

    for e in segments:
        s, end = e.update_start, len(e.transitions)
        for k in ("low", "label_pose", "label_T_F_TCP", "label_sdf_m", "arm_dq", "physics_step"):
            add(k, e.d[k][s:end])
            if k in ("label_pose", "label_T_F_TCP"):
                add("next_" + k, e.d[k][s + 1 : end + 1])
        for k in e.transitions[s]:
            values = [r[k] for r in e.transitions[s:end]]
            add(k, torch.stack(values) if torch.is_tensor(values[0]) else values)
        for k, v in dict(seed=e.seed, slot=e.slot, source_type=e.difficulty).items():
            add(k, np.repeat(v, end - s))
        add("index", np.arange(s, end))
        add("segment_end", np.arange(s, end) == end - 1)
        add(
            "boundary",
            np.where(
                np.arange(s, end) == end - 1,
                "batch_cut"
                if e.transitions[-1]["truncated"]
                and not e.transitions[-1]["terminated"]
                and e.reason not in ("horizon", "timeout")
                else e.reason,
                "",
            ),
        )
    fields = {k: np.concatenate(v) for k, v in arrays.items()}
    fields["meta"] = json.dumps(dict(source=str(source), rng=rng.bit_generator.state, config=asdict(cfg)))
    tmp = out / "batch.partial.npz"
    np.savez_compressed(tmp, **fields)
    tmp.replace(out / "batch.npz")
