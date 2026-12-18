"""Matched comparisons. Each result uses offsets within seed, then paired repeats and equal seed weights."""

import numpy as np
from precise_insertion import OUT, TOL, groups, read, save

MATCH = {
    "O": ["B-A", "C-B", "D-C"],
    "A": ["C-B", "D-A", "E-A", "C-A"],
    "M": ["joint-stop", "joint-initial"],
    "T": ["J-S", "J-F", "S-F", "J-I", "S-I", "F-I"],
    "L": ["J1L-S1L", "J1H-S1H", "J1L-J1H", "S1L-S1H", "S1L-I", "J1L-I", "J1H-I", "S1H-I"],
}
METRICS = """success P1_final P2_final P3_final P1_ever P1_hold24 first_xy first_z first_pos first_angle final_xy final_z final_pos final_angle final_abs_rx final_abs_ry final_abs_rz final_depth final_score all_net all_Ns all_slip all_turn common_net common_slip common_turn tail25_jit tail25_jit_rot all_reward pose_ADD_um""".split()


def numeric(rows, keys):
    return np.array([[float(r[k] or "nan") for k in keys] for r in rows])


def avg(x):
    n = np.isfinite(x).sum(0)
    return np.nansum(x, axis=0) / np.where(n, n, np.nan)


def aggregate(rows, name, by, skip):
    keys = [k for k in rows[0] if k not in skip.split()]

    def get(grouping, data):
        return [
            dict(zip(grouping.split(), key)) | dict(zip(keys, avg(numeric(v, keys))))
            for key, v in groups(data, grouping).items()
        ]

    seeds = get(by + " seed", rows)
    save(name + "_seed", seeds)
    save(name + "_mean", get(by, seeds))


def rates(rows):
    results = []
    for sel in ("study", "study model"):
        for key, v in groups(rows, sel).items():
            for denom in ("attempt", "legal"):
                sub = [r for r in v if denom == "attempt" or int(r["legal"])]
                for tier in TOL:
                    counts = {}
                    for metric in ["success"] + [
                        tier + "_" + s
                        for s in ("final", "ever", "exit", "lost", "hold24", "success24", "longest_s")
                    ]:
                        a = numeric(sub, [metric]).ravel()
                        a = a[np.isfinite(a)]
                        if metric.endswith("longest_s"):
                            counts["longest_s"] = a.max() if len(a) else None
                        else:
                            counts[metric.split("_")[-1]] = int(a.sum()) if len(a) else None
                    counts["exit_given_entry"] = counts["exit"] / counts["ever"] if counts["ever"] else None
                    for metric in ["success", "final", "success24"]:
                        if counts[metric] is not None:
                            counts[metric + "_rate"] = counts[metric] / len(sub)
                    for metric in ("ever", "lost", "hold24"):
                        if counts[metric] is not None:
                            counts[metric + "_per_legal"] = counts[metric] / sum(int(r["legal"]) for r in v)
                    results.append(
                        dict(
                            study=key[0],
                            model=key[1] if len(key) > 1 else "all",
                            denom=denom,
                            N=len(sub),
                            tier=tier,
                            **counts
                        )
                    )
    save("counts", results)


def paired(rows):
    raw = []
    for (study, seed, offset), v in groups(rows, "study seed offset").items():
        vals = {r["model"]: numeric([r], METRICS)[0] for r in v}
        for label in MATCH[study]:
            for rep in ("2", "3") if study == "T" else ("single",):
                a, b = [m + rep if study == "T" and m != "I" else m for m in label.split("-")]
                raw.append(
                    dict(
                        study=study,
                        seed=seed,
                        offset=offset,
                        rep=rep,
                        contrast=label,
                        **dict(zip(METRICS, vals[a] - vals[b]))
                    )
                )
    save("paired_offsets", raw)
    by = "study contrast rep seed"
    per = [
        dict(zip(by.split(), k)) | dict(zip(METRICS, avg(numeric(v, METRICS))))
        for k, v in groups(raw, by).items()
    ]
    for key, v in groups([r for r in per if r["study"] == "T"], "contrast seed").items():
        assert len(v) == 2
        per.append(
            dict(
                study="T",
                contrast=key[0],
                seed=key[1],
                rep="2+3",
                **dict(zip(METRICS, numeric(v, METRICS).mean(0)))
            )
        )
    save("paired_seed", per)
    out = []
    for (study, c, rep), v in groups(per, "study contrast rep").items():
        for k, x in zip(METRICS, numeric(v, METRICS).T):
            a = x[np.isfinite(x)]
            if not len(a):
                continue
            lo = hi = np.nan
            if len(a) > 1:
                rng = np.random.default_rng(240)
                lo, hi = np.quantile(rng.choice(a, (20000, len(a))).mean(1), [0.025, 0.975])
            out.append(
                dict(
                    study=study,
                    contrast=c,
                    rep=rep,
                    metric=k,
                    n=len(a),
                    delta=a.mean(),
                    median=np.median(a),
                    negative=sum(a < 0),
                    positive=sum(a > 0),
                    lo=lo,
                    hi=hi,
                )
            )
    save("paired", out)


if __name__ == "__main__":
    rows = read(OUT / "episodes.csv")
    rates(rows)
    paired(rows)
    aggregate(
        rows,
        "episodes",
        "study model",
        "study seed model offset id reason reset_error file resolution sha256_gt_tcp finger_rule_time P1_limiter P2_limiter P3_limiter",
    )
    for name, extra in (("stages", "phase"), ("axis", "phase axis")):
        aggregate(
            read(OUT / (name + ".csv")), name, "study model " + extra, "study seed model offset id " + extra
        )
