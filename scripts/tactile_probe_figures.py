"""Research figures for the out-of-fold linear probes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tactile_probe_results import OUT, ENC, read, model

COLORS = ["#0b746c", "#3c5883", "#c47432", "#8d5484"]
METRICS = [
    ("absolute", "Absolute pose · µm"),
    ("dynamic", "From first frame · µm"),
    ("contact_auc", "Contact AUROC"),
    ("load", "Force MAE · N"),
    ("next5", "Future 5 steps · µm"),
    ("next10", "Future 10 steps · µm"),
]


def setup():
    global lookup
    lookup = {(r["name"], r["stage"], r["test"], r["arm"]): r for r in read("summary")}
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#dbe4e9",
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
        }
    )


def score(tag, key, test="real", stage="all", source="L"):
    return float(lookup[tag, stage, test, source][key] or "nan")


def page(stem, title, note):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.7))
    fig.suptitle(title, x=0.035, y=0.971, ha="left", fontsize=16, fontweight="bold", color="#182d43")
    fig.text(0.035, 0.02, note, fontsize=9, color="#405267")
    for a, (_, caption) in zip(axes.flat, METRICS):
        a.set_title(caption)
    return fig, axes


def finish(stem, fig, axes):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, ncol=len(handles), frameon=False, bbox_to_anchor=(0.025, 0.919), loc="upper left"
        )
    fig.tight_layout(rect=(0.02, 0.05, 0.99, 0.87), h_pad=2.3, w_pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / (stem + "." + ext), dpi=175)
    plt.close(fig)


def bars(stem, title, note, labels, mapping):
    fig, axes = page(stem, title, note)
    for a, (k, _) in zip(axes.flat, METRICS):
        for i, (legend, fn) in enumerate(mapping.items()):
            width = 0.84 / len(mapping)
            ids = np.arange(len(labels)) + (i - (len(mapping) - 1) / 2) * width
            values = [fn(x, k) for x in labels]
            a.bar(ids, values, width * 0.94, label=legend, color=COLORS[i])
        a.set_xticks(np.arange(len(labels)), labels)
        if k == "contact_auc":
            a.axhline(0.5, color="#7d8791", ls="--", lw=0.9)
    finish(stem, fig, axes)


def representation(x, k, view, width):
    source = "base" if x == "A" else "current"
    if x in ("E", "F"):
        width = "full"
    return score(model(source, x, view, width), k)


def plot():
    (OUT / "figures").mkdir(exist_ok=True)
    setup()
    bars(
        "01_layers",
        "Geometric and contact information across representations",
        "A RGB    B CNN    C Spatial    D spatial Memory    E robot token    F mean pool. L source, held-out seeds. Pose errors in equivalent distance.",
        "ABCDEF",
        {
            "Observed": lambda x, k: representation(x, k, "obs", "full"),
            "CAD difference": lambda x, k: representation(x, k, "diff", "full"),
            "128D observed": lambda x, k: representation(x, k, "obs", "p128"),
            "128D difference": lambda x, k: representation(x, k, "diff", "p128"),
        },
    )
    bars(
        "02_encoder",
        "Trained and randomly initialized encoders",
        "Same training folds. Native-width CAD differences. A suffix of 1 limits the Encoder to a single frame. Higher AUROC is better.",
        ["B", "C", "D1", "D", "E", "F"],
        {e: lambda x, k, e=e: score(model(e, x), k) for e in ENC},
    )
    bars(
        "03_history",
        "Sensitivity to observed tactile content",
        "Same trained probes, original proprioception and CAD branch. Repeat keeps current RGB. First fixes all observed RGB to episode start.",
        ["D", "E", "F"],
        {
            name: lambda x, k, t=t: score(model("current", x), k, test=t)
            for name, t in [("Real history", "real"), ("Repeat current", "repeat"), ("First RGB", "rgb0")]
        },
    )
    names = {"Time": "H", "Low": "G", "18": "I18", "18+z": "I18E", "18+G": "I18G", "18+G+z": "I18GE"}

    def feature(x, k, view):
        layer = names[x]
        return score(model("current", layer, view) if layer.endswith("E") else model("base", layer, "obs"), k)

    bars(
        "04_actor",
        "Additional information given the recorded 18D policy input",
        "G is the normalized 21D low input. Only the z block changes across bars. Offline readout errors do not measure closed-loop performance.",
        list(names),
        {
            "Observed z": lambda x, k: feature(x, k, "obs"),
            "CAD difference z": lambda x, k: feature(x, k, "diff"),
        },
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, phase in zip(axes, ["all", "contact", "inserted"]):
        ax.set_title(
            dict(all="Full episode", contact="Contact to insertion", inserted="After first insertion")[phase]
        )
        for i, (name, tag) in enumerate(
            [
                ("Zero", "zero"),
                ("Velocity", "velocity"),
                ("D Δ", model("current", "D")),
                ("18 + z", model("current", "I18E", "obs")),
            ]
        ):
            ax.plot(
                [1, 5, 10],
                [score(tag, f"next{h}", stage=phase) for h in [1, 5, 10]],
                lw=2,
                marker="o",
                label=name,
                color=COLORS[i],
            )
        ax.set_xticks([1, 5, 10])
        ax.set_xlabel("Future actions")
    axes[0].set_ylabel("Equivalent error (µm)")
    fig.suptitle(
        "Motion prediction without future actions", x=0.042, ha="left", fontweight="bold", fontsize=16
    )
    finish("05_prediction", fig, axes)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    fig.suptitle(
        "What remains after controlling for history length and task phase?",
        x=0.04,
        ha="left",
        fontweight="bold",
        fontsize=16,
    )
    tags = [
        model("current", "D", "obs"),
        model("current", "D", "obs", "p128"),
        model("current", "E", "obs"),
        model("current", "F", "obs"),
    ]
    for j, k in enumerate(("absolute", "dynamic")):
        ax = axes[j]
        vals = [score(t, k, stage="warm") for t in tags]
        bars0 = ax.bar(["D", "D PCA", "z", "Pool"], vals, color=COLORS, width=0.7)
        ax.bar_label(bars0, fmt="%.1f", padding=3)
        ax.set_ylim(0, 1.2 * max(vals))
        ax.set_title(["Absolute pose · µm", "From first frame · µm"][j])
    tags = [model("base", k, "obs") for k in ("H", "G", "I18", "I18G")] + [
        model("current", k, "obs") for k in ("I18E", "I18GE")
    ]
    ax = axes[2]
    vals = [score(t, "contact_auc", stage="contact") for t in tags]
    ax.scatter(vals, np.arange(len(vals)), s=48, color=[COLORS[1]] * 4 + [COLORS[0]] * 2)
    for i, x in enumerate(vals):
        ax.text(x + 0.009, i, f"{x:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(vals)), ["Time", "G", "18", "18 + G", "18 + z", "18 + G + z"])
    ax.set_xlim(0.5, 0.81)
    ax.set_ylim(-0.5, len(vals) - 0.5)
    ax.set_title("Contact AUROC · before insertion")
    fig.text(
        0.041,
        0.03,
        "L trajectories. Left and middle use full 30-frame windows. Right uses contact to first insertion, with both classes present. Observed features only.",
        fontsize=10,
    )
    finish("06_controls", fig, axes)


if __name__ == "__main__":
    plot()
