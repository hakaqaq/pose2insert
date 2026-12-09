"""Summarize the verified replay using matched sample identities."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = (
    Path.home()
    / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1"
)
OUT = ROOT / "signed-x-update-audit-v1"
SRC = ROOT / "signed-x-paired-nuisance-v1"
TOL = 0.001  # µm, only used to count numerically resolved changes


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def main():
    folders = [OUT / "verified" / f"half_{n}" for n in (1, 2)]
    assert read(OUT / "trace/training.csv") == read(SRC / "training.csv")
    for folder in folders:
        [check] = read(folder / "checkpoint_check.csv")
        assert all(float(check[k]) < 1e-7 for k in ("encoder", "x_head", "optimizer"))
    batch = [r for f in folders for r in read(f / "batches.csv")]
    sample = [r for f in folders for r in read(f / "samples.csv")]
    assert len(batch) == 192 and len(sample) == 384
    final = {
        (r["episode"], r["library_slot"]): r
        for r in read(SRC / "replay_0192/seen_zero_x.csv")
        if r["arm"] == "paired"
    }
    mixed = [r for r in sample if r["condition"] == "crossed"]
    assert Counter((r["episode"], r["slot"]) for r in mixed) == Counter(final.keys())
    drift = []
    for r in mixed:
        s = final[r["episode"], r["slot"]]
        drift.append(
            dict(
                step=r["step"],
                episode=r["episode"],
                slot=r["slot"],
                abs_before=abs(float(r["before_um"])),
                abs_after=abs(float(r["after_um"])),
                abs_final=abs(float(s["first_um"])),
                abs_final_two=abs(float(s["total_um"])),
            )
        )
    save("exposure_drift.csv", drift)
    outcomes = []
    components = []
    for group in ("crossed", "original"):
        b = [r for r in batch if r["condition"] == group]
        q = [r for r in sample if r["condition"] == group]
        for epoch in ("all", *sorted(set(r["epoch"] for r in b), key=int)):
            z = [r for r in b if epoch == "all" or r["epoch"] == epoch]
            ss = [r for r in q if epoch == "all" or r["epoch"] == epoch]
            before, after = col(ss, "before_um"), col(ss, "after_um")
            changes = dict(
                first=abs(after) - abs(before),
                two=abs(col(ss, "total_after_um")) - abs(col(ss, "total_before_um")),
                head_only=abs(before + col(ss, "head_um")) - abs(before),
            )
            if group == "crossed":
                xx = [r for r in drift if int(r["step"]) in {int(b["step"]) for b in z}]
                changes["later_first"] = col(xx, "abs_final") - col(xx, "abs_after")
            for key, v in changes.items():
                outcomes.append(
                    dict(
                        condition=group,
                        epoch=epoch,
                        metric=key,
                        n=len(v),
                        mean_um=v.mean(),
                        median_um=np.median(v),
                        reduced=int(sum(v < -TOL)),
                        increased=int(sum(v > TOL)),
                        unresolved=int(sum(abs(v) <= TOL)),
                    )
                )
            for key in (
                "zero",
                "nonzero",
                "translation",
                "rotation",
                "sdf",
                "momentum",
                "decay",
                "unattributed",
                "head_um",
                "encoder_um",
                "interaction_um",
            ):
                eff = col(ss, key)
                signed = np.sign(before) * eff
                norms = [float(r[key + "_norm"]) for r in z if key + "_norm" in r]
                cos = [
                    float(r["cos_zero_" + key]) for r in z if r.get("cos_zero_" + key)
                ]
                components.append(
                    dict(
                        condition=group,
                        epoch=epoch,
                        component=key,
                        n_batch=len(z),
                        median_norm=np.median(norms) if norms else "",
                        median_cos_zero=np.median(cos) if cos else "",
                        negative_cos=int(sum(v < 0 for v in cos)),
                        defined_cos=len(cos),
                        mean_outward_um=signed.mean(),
                        mean_abs_um=abs(eff).mean(),
                        outward=int(sum(signed > TOL)),
                        inward=int(sum(signed < -TOL)),
                    )
                )
    save("outcomes.csv", outcomes)
    save("components.csv", components)


if __name__ == "__main__":
    main()
