"""Paired endpoint and stage metrics for the X nuisance-candidate ablation."""

import ast
import csv
from pathlib import Path

import numpy as np

ROOT = (
    Path.home() / ".cache/pose_while_inserting/joint-ppo/"
    "oracle-bridge-task-relative18-v1"
)
PAIR = ROOT / "signed-x-paired-nuisance-v1"
HIST = ROOT / "signed-x-amplitude-v1"
CONTROL = ROOT / "joint-signed-x-replacement-v1/delta_signed"


def read(folder, name):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (PAIR / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def stages(rows, t, u, v):
    # Positive progress is a decrease in absolute X error. A tiny same-sign
    # update does not qualify as directional evidence.
    return dict(
        n=len(rows),
        nonzero=int(np.count_nonzero(t)),
        initial_mae_um=np.mean(abs(t)),
        first_mae_um=np.mean(abs(t - u)),
        first_correct=int(sum(np.sign(t) * u > 1)),
        first_wrong=int(sum(np.sign(t) * u < -1)),
        first_neutral=int(sum((t != 0) & (abs(u) <= 1))),
        total_correct=int(sum(np.sign(t) * v > 1)),
        first_correct_total_wrong=int(
            sum((np.sign(t) * u > 1) & (np.sign(t) * v < -1))
        ),
        first_correct_total_correct=int(
            sum((np.sign(t) * u > 1) & (np.sign(t) * v > 1))
        ),
        first_improved=int(sum(abs(t - u) < abs(t))),
        second_improved=int(sum(abs(t - v) < abs(t - u))),
        remaining_mae_um=np.mean(abs(t - v)),
    )


def main():
    a, b = [read(k, "training.csv") for k in (CONTROL, PAIR)]
    assert len(a) == len(b) == 192
    assert [v["exposures"] for v in a] == [v["exposures"] for v in b]
    assert sum(len(ix) for r in b for _, ix in ast.literal_eval(r["exposures"])) == 1536
    for k in ("pose", "signed", "grad"):
        np.testing.assert_allclose(col(a[:24], k), col(b[:24], k), rtol=1e-6, atol=1e-7)
    stats = []
    pairs = []
    training = []
    ids = {}
    for arm, folder in (("control", HIST / "original"), ("paired", PAIR)):
        top = read(folder, "top8_192.csv")
        local = read(folder, "local_x_192.csv")
        cross = read(HIST if arm == "control" else PAIR, "coarse_counterfactual.csv")
        for ds in ("validation", "test", "bridge_predicted"):
            full = [r for r in top if r["split"] == ds]
            for ep in ["all", *sorted(set(r["episode"] for r in full))]:
                q = [r for r in full if ep == "all" or r["episode"] == ep]
                winners = [r for r in q if int(r["winner"])]
                if arm == "control":
                    ids.update({(ds, r["episode"]): r["candidate"] for r in winners})
                fixed = [r for r in q if r["candidate"] == ids[ds, r["episode"]]]
                ok = [r for r in q if int(r["legal"])]
                hold = [
                    r
                    for r in cross
                    if r["split"] == ds
                    and (r["episode"] == ep or ep == "all")
                    and r["condition"] == "others_only"
                    and int(r["legal"])
                ]
                l = [
                    r
                    for r in local
                    if r["split"] == ds
                    and (r["episode"] == ep or ep == "all")
                    and int(r["legal"])
                ]
                z = [r for r in l if int(r["offset"]) == 0]
                by_ep = {}
                for r in l:
                    by_ep.setdefault(r["episode"], {})[int(r["offset"])] = float(
                        r["x2_um"]
                    )
                lr = np.array(
                    [
                        [v[-150], v[150]]
                        for v in by_ep.values()
                        if -150 in v and 150 in v
                    ]
                )
                s = stages(
                    ok, col(ok, "target_um"), col(ok, "first_um"), col(ok, "total_um")
                )
                stats.append(
                    dict(
                        arm=arm,
                        split=ds,
                        episode=ep,
                        total_candidates=len(q),
                        **s,
                        nuisance_abs_median_um=np.median(abs(col(hold, "first_um")))
                        if hold
                        else "",
                        exact_drift_median_um=np.median(abs(col(z, "x2_um"))),
                        local_both=int(sum((lr[:, 0] > 1) & (lr[:, 1] < -1))),
                        local_gain=np.median((lr[:, 0] - lr[:, 1]) / 300),
                        D_selected=np.mean(col(winners, "D_mm")),
                        D_control_ids=np.mean(col(fixed, "D_mm")),
                        changed_winners=sum(
                            ids[ds, r["episode"]] != r["candidate"] for r in winners
                        ),
                        strict=int(sum(col(winners, "strict"))),
                        any_strict_candidates=int(sum(col(ok, "strict"))),
                    )
                )
        fixed = read(folder, "pairs_192.csv")
        first = read(HIST, "fixed_first.csv") if arm == "control" else fixed
        for cond in ("native", "swapped"):
            key = lambda r: (int(r["group"]), float(r["cmd"]))
            q = sorted([r for r in fixed if r["condition"] == cond], key=key)
            fr = sorted([r for r in first if r["condition"] == cond], key=key)
            assert [key(r) for r in fr] == [key(r) for r in q] and col(q, "legal").all()
            t = col(q, "target_um").reshape(-1, 2)
            for stage, output in (
                (
                    "first",
                    col(fr, "unscaled_first_um" if arm == "control" else "first_um"),
                ),
                ("total", col(q, "u_um")),
            ):
                u = output.reshape(-1, 2)
                pairs.append(
                    dict(
                        arm=arm,
                        condition=cond,
                        stage=stage,
                        both=int((u * np.sign(t) > 1).all(1).sum()),
                        gain=np.median(np.diff(u) / np.diff(t)),
                        error_um=np.median(np.mean(abs(t - u), axis=1)),
                    )
                )
        tr = read(
            folder if arm == "control" else PAIR / "replay_0192",
            "train_candidates.csv"
            if arm == "control"
            else "original_train_candidates.csv",
        )
        for fam in ("library", "midpoint", "local", "exact"):
            q = [r for r in tr if r["family"] == fam and int(r["legal"])]
            training.append(
                dict(
                    arm=arm,
                    family=fam,
                    **stages(
                        q, col(q, "target_um"), col(q, "first_um"), col(q, "total_um")
                    ),
                )
            )
    save("grasp_metrics.csv", stats)
    save("fixed_pair_metrics.csv", pairs)
    save("train_metrics.csv", training)


if __name__ == "__main__":
    main()
