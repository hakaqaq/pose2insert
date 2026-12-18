"""Plots of locked OOF probes. No image synthesis or new forward passes."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from tactile_domain import OUT, LEVELS, COND

C = ["#295888", "#008274", "#be5822", "#7d549c", "#b39028", "#548197"]
LABELS = ["Registration", "Gain", "Brightness", "Noise", "Blur", "Delay"]
UNIT = ["px", "%", "DN", "DN", "px", "cycles"]
SHORT = ["Reg.", "Gain", "Bright.", "Noise", "Blur", "Lag"]
OUTDIR = OUT / "figures"


def rows(name):
    with (OUT / (name + ".csv")).open() as f:
        for v in csv.DictReader(f):
            if v["arm"] == "L" and v.get("stage", "all") == "all":
                yield v


def setup():
    global data, intervals
    OUTDIR.mkdir(exist_ok=True)
    data = {(r["condition"], r["model"]): r for r in rows("summary")}
    intervals = {
        (r["focal"], r["comparator"], r["condition"], r["metric"]): r
        for r in rows("paired")
        if r["metric"] in ("absolute", "dynamic")
    }
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
        }
    )


def finish(fig, name, title, sub):
    fig.suptitle(title, x=0.04, y=0.985, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.04, 0.925, sub, ha="left", color="#384658")
    fig.tight_layout(rect=(0.02, 0.02, 0.995, 0.9), h_pad=2.4, w_pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(OUTDIR / (name + "." + ext), dpi=175)
    plt.close(fig)


def key(k, view="obs"):
    return k + "_" + view + "_full"


def heat(ax, a, y, x, label):
    a = np.asarray(a)
    im = ax.imshow(a, aspect="auto", cmap="viridis", norm=LogNorm(vmin=a.min(), vmax=a.max()))
    ax.set_xticks(range(len(x)), x)
    ax.set_yticks(range(len(y)), y)
    ax.set_title(label, pad=10)
    for (i, j), v in np.ndenumerate(a):
        text = f"{v:.2g}" if v < 1 else f"{v:.0f}"
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if im.norm(v) < 0.56 else "#101820",
        )


def plots():
    setup()
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    models = ["A", "B", "C", "D", "E", "F", "71E", "72E", "73E"]
    labels = ["RGB", "CNN", "Spatial", "Single", "History", "z", "Rand 71", "Rand 72", "Rand 73"]
    cols = [k + " " + s for k in SHORT for s in ("L", "H")]
    for ax, metric in zip(axes, ("absolute", "dynamic")):
        heat(
            ax,
            [[float(data[q, key(k)][metric]) for q in COND] for k in models],
            labels,
            ["Clean"] + cols,
            metric.title() + " equivalent error · µm",
        )
    finish(
        fig,
        "01_shift",
        "Absolute performance under each isolated shift",
        "L trajectories, observed features, native width. Log color scale per panel. L and H denote low and high severity.",
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, (ax, (g, levels)) in enumerate(zip(axes.flat, LEVELS.items())):
        for j, (m, v, label) in enumerate(
            [
                ("A", "obs", "RGB"),
                ("D", "obs", "Single"),
                ("E", "obs", "History"),
                ("E", "diff", "History − CAD"),
            ]
        ):
            ax.plot(
                [0, 1, 2],
                [float(data[q, key(m, v)]["absolute"]) for q in ["clean", g + "1", g + "2"]],
                marker="o",
                lw=2,
                color=C[j],
                label=label,
            )
        ax.set_xticks([0, 1, 2], ["0"] + [f"{a*(100 if i==1 else 1):g}" for a in levels])
        ax.set_xlabel(UNIT[i])
        ax.set_title(LABELS[i])
        ax.grid(axis="y", alpha=0.22)
        if i % 3 == 0:
            ax.set_ylabel("Equivalent error (µm)")
    axes.flat[0].legend(frameon=False, fontsize=8)
    finish(
        fig,
        "02_severity",
        "Absolute six-axis error by perturbation strength",
        "L source, original width. Positions are discrete levels. Only the measured RGB stream changes.",
    )
    for name, title, pairs in [
        (
            "03_trained",
            "Trained versus random history",
            [(key("E"), key(str(i) + "E"), str(i)) for i in [71, 72, 73]],
        ),
        (
            "04_history",
            "History versus a single frame",
            [(key("E", v), key("D", v), v) for v in ("obs", "diff")],
        ),
        (
            "05_cad",
            "CAD difference versus observation only",
            [(key(t, "diff"), key(t), lbl) for t, lbl in [("A", "RGB"), ("D", "Single"), ("E", "History")]],
        ),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 7.4))
        for ax, metric in zip(axes, ["absolute", "dynamic"]):
            for j, (a, b, n) in enumerate(pairs):
                arr = np.array(
                    [[float(intervals[a, b, q, metric][k]) for q in COND[1:]] for k in ["gain", "lo", "hi"]]
                )
                y = np.arange(12) + 0.21 * (j - (len(pairs) - 1) / 2)
                ax.hlines(y, arr[1], arr[2], colors=C[j], linewidth=1.5)
                ax.scatter(arr[0], y, s=21, label=n, color=C[j])
            ax.axvline(0, color="#505761", lw=0.9)
            ax.set_yticks(range(12), cols)
            ax.invert_yaxis()
            ax.set_title(metric.capitalize() + " · smaller degradation to the right")
            ax.set_xlabel("Difference in degradation (µm, symmetric log axis)")
            ax.set_xscale("symlog", linthresh=0.1)
            ax.grid(axis="x", alpha=0.23)
        axes[0].legend(ncol=len(pairs), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11))
        finish(
            fig,
            name,
            title,
            "L source, native width. Points are means over 30 paired seeds with 95% bootstrap intervals. L and H denote low and high severity.",
        )
    feat = {(v["condition"], v["tag"]): float(v["relative"]) for v in rows("features")}
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    for ax, v in zip(axes, ("obs", "diff")):
        heat(
            ax,
            [[feat[q, k + "_" + v] for q in COND[1:]] for k in "ABCDEF"],
            labels[:6],
            cols,
            "Observed RGB branch" if v == "obs" else "Observed minus CAD",
        )
    finish(
        fig,
        "06_layers",
        "Relative feature displacement by layer",
        "Frobenius norm of the shift divided by the nominal feature norm. Separate logarithmic color scales. Feature sensitivity alone does not measure accuracy.",
    )


if __name__ == "__main__":
    plots()
