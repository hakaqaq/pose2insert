"""Visualize archived B/C/D results without loading checkpoints or Isaac."""

import csv
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAME = "near-hole-online-pose-ablation-v1"
ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo" / NAME
ASSET = Path(__file__).resolve().parents[1] / "assets" / NAME
BLUE, GREEN, RED = "#245999", "#007969", "#ba5028"
COLORS = [BLUE, GREEN, RED]
ARMS = ["B", "C", "D"]
PAIRS = ["C-B", "D-B", "D-C"]
OFFSETS = ["zero", "minus", "plus"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ced7df",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "font.size": 10,
        "text.color": "#192f48",
        "ytick.color": "#3c4d66",
        "xtick.color": "#3c4d66",
        "axes.axisbelow": True,
    }
)


def read(table):
    with (ROOT / (table + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def export(fig, name, title, detail):
    fig.subplots_adjust(left=0.065, right=0.98, top=0.853, bottom=0.065, hspace=0.53, wspace=0.32)
    fig.text(0.038, 0.95, title, fontsize=17, weight="bold")
    fig.text(0.038, 0.91, detail, fontsize=10.5)
    fig.savefig(ASSET / name, dpi=155, facecolor="white")
    plt.close(fig)
    shutil.copy2(ASSET / name, ROOT / "figures" / name)


def outcomes(data):
    v = [data["all", k] for k in ARMS]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    a = axes.flat[0]
    x = np.arange(3)
    for key, shift, col, label in [("attempts", -0.2, BLUE, "All"), ("legal", 0.2, GREEN, "Legal")]:
        bars = a.bar(x + shift, [100 * int(r["wins"]) / int(r[key]) for r in v], 0.36, color=col, label=label)
        a.bar_label(bars, [f"{r['wins']}/{r[key]}" for r in v], fontsize=8, padding=2)
    a.set(ylim=(0, 126), xticks=x, xticklabels=ARMS, yticks=[0, 50, 100])
    a.set_title("Inserted at action 255 (%)")
    a.legend(loc="lower center", ncol=2, framealpha=0.98, fontsize=8)
    for ax, (key, label) in zip(
        list(axes.flat)[1:],
        [
            ("first_s", "First inserted (s)"),
            ("xy", "Final lateral error (mm)"),
            ("z", "Signed axial error (mm)"),
            ("angle", "Final SO(3) error (°)"),
            ("peak", "Peak force (N)"),
            ("integral", "Force magnitude integral (N s)"),
            ("slip", "Peak grip displacement (mm)"),
            ("turn", "Peak in-hand rotation (°)"),
        ],
    ):
        values = [float(r[key]) for r in v]
        bars = ax.bar(x, values, color=COLORS, width=0.58)
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
        ax.set_xticks(x, ARMS)
        ax.axhline(0, lw=0.75, color="#93a6bd")
        ax.margins(y=0.27)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    export(
        fig,
        "outcomes.png",
        "Near-hole insertion  |  Physical outcomes",
        "B   initial pose held       C   single-frame updates       D   30-frame updates      •      Counts or equal-seed means over available episodes",
    )


def contrasts():
    rows = read("seed_all")
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, (key, label) in zip(
        axes.flat,
        [
            ("add", "Pose ADD (µm)"),
            ("dynamic_add", "Dynamic ADD (µm)"),
            ("tip", "Tip prediction error (µm)"),
            ("xy", "Final lateral error (mm)"),
            ("abs_z", "Final absolute axial error (mm)"),
            ("angle", "Final SO(3) error (°)"),
            ("prefix_integral", "Force magnitude integral (N s)"),
            ("prefix_slip", "Peak grip displacement (mm)"),
            ("prefix_turn", "Peak in-hand rotation (°)"),
        ],
    ):
        ax.set_title(label)
        ax.axhline(0, ls="--", lw=1, color="#7a8590")
        ax.set_xticks(range(3), PAIRS)
        ax.set_xlim(-0.52, 2.52)
        ax.grid(axis="y", alpha=0.22)
        for i, k in enumerate(PAIRS):
            y = [float(r[key]) for r in rows if r["contrast"] == k and r[key]]
            ax.scatter(i + np.linspace(-0.13, 0.13, len(y)), y, color=COLORS[i], s=34, alpha=0.8)
            if y:
                ax.hlines(np.mean(y), i - 0.29, i + 0.29, color="#142d43", lw=2.5)
        ax.margins(y=0.14)
    export(
        fig,
        "contrasts.png",
        "Matched changes  |  Lower values favor the first method",
        "Dot   one base seed, common offsets      •      Bar   seed mean      •      Contact measures use equal observed time within a pair",
    )


def phases(data):
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.4))
    for j, (metric, title) in enumerate(
        [("add", "Absolute CAD ADD"), ("dynamic_add", "Dynamic CAD ADD"), ("tip", "Tip prediction error")]
    ):
        for i, labels in enumerate(
            [["Before contact", "To insertion", "After insertion"], ["0 mm", "−1 mm", "+1 mm"]]
        ):
            ax = axes[i, j]
            vals = np.array(
                [
                    [float(data["all", k][phase + "_" + metric]) for k in ARMS]
                    for phase in ("pre", "contact", "after")
                ]
                if not i
                else [[float(data[g, k][metric]) for k in ARMS] for g in OFFSETS]
            )
            ax.imshow(vals, aspect="auto", cmap="Blues", vmin=0, vmax=vals.max() * 1.12)
            ax.set_xticks(range(3), ARMS)
            ax.set_yticks(range(3), labels)
            ax.set_title(title + " (µm)")
            for (p, q), v in np.ndenumerate(vals):
                ax.text(
                    q,
                    p,
                    f"{v:.1f}",
                    va="center",
                    ha="center",
                    color="white" if v > 0.68 * vals.max() else "#0f2e4a",
                    weight="bold",
                )
    export(
        fig,
        "pose.png",
        "Pose estimation  |  Stages and grasp offsets",
        "Pre-action observations, averaged within episodes and then seeds      •      Color scaled separately in each panel",
    )


if __name__ == "__main__":
    ASSET.mkdir(parents=True, exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    summary = {(r["group"], r["arm"]): r for r in read("summary")}
    outcomes(summary)
    contrasts()
    phases(summary)
