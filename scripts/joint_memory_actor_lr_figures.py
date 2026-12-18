"""Render the locked factorial comparisons from the archived episode tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joint_memory_actor_lr_results import CELLS, OUT, read, prev

PALETTE = dict(I="#525b69", SH="#94702c", JH="#c14333", SL="#107994", JL="#514aa6")
DISPLAY = {k: k if k == "I" else k[0] + "-" + k[1] for k in PALETTE}
FIG = OUT / "figures"


def setup():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#e1e7eb",
            "axes.axisbelow": True,
            "axes.titlepad": 12,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "text.color": "#182b36",
            "axes.labelcolor": "#425865",
            "pdf.fonttype": 42,
        }
    )


def export(fig, key, head, note):
    fig.suptitle(head, x=0.045, y=0.968, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.045, 0.025, note, fontsize=9, color="#435965")
    fig.tight_layout(rect=(0.03, 0.07, 0.99, 0.91), w_pad=2, h_pad=2.2)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG / f"{key}.{suffix}", dpi=185)
    plt.close(fig)


def only(rows, **conditions):
    return [v for v in rows if all(v[k] == q for k, q in conditions.items())]


def panel(ax, rows, metric, title, cells=None):
    cells = list(PALETTE) if cells is None else cells
    ax.set_title(title)
    for i, k in enumerate(cells):
        z = [v[metric] for v in only(rows, cell=k) if v[metric] is not None]
        if not z:
            continue
        ax.bar(i, np.mean(z), width=0.64, color=PALETTE[k], alpha=0.78)
        ax.scatter(
            i + np.linspace(-0.16, 0.16, len(z)) if len(z) > 1 else i,
            z,
            c=PALETTE[k],
            edgecolor="white",
            linewidth=0.75,
            s=31,
            zorder=3,
        )
    ax.set_xticks(range(len(cells)), [DISPLAY[s] for s in cells])


def drift():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.3))
    pars = read("parameters")
    dr = read("drift_mean")
    for ax, (metric, title, stage, role) in zip(
        axes.flat,
        [
            ("actor_total", "Actor change from I · L2", None, None),
            ("kl", "KL(I || policy)", "all", "both"),
            ("tcp_translation", "TCP shift · µm", "all", "both"),
            ("tcp_translation", "Actor only · µm", "early", "actor"),
            ("tcp_translation", "Perception only · µm", "early", "perception"),
            ("plug_axial", "Axial advance change · µm", "early", "both"),
        ],
    ):
        for k in CELLS:
            sample = only(dr, cell=k, stage=stage, swap=role) if stage else only(pars, cell=k)
            y = [0] + [prev.mean(only(sample, batch=b), metric) for b in range(1, 5)]
            ax.plot(
                range(5),
                y,
                color=PALETTE[k],
                lw=1.9,
                ls="--" if k[0] == "S" else "-",
                marker="o",
                ms=4,
                label=DISPLAY[k],
            )
        ax.set_xticks(range(5), ["I", "1", "2", "3", "4"])
        ax.set_title(title)
    axes[0, 0].legend(ncol=2, fontsize=8, frameon=False)
    export(
        fig,
        "01_drift",
        "Actor updates and same-observation command drift",
        "Top row uses all actions. Bottom row uses actions 30–70. Fixed histories from I. Positive advance points along Fixture −Z.",
    )


def outcomes():
    rows = [v for v in read("outcomes_seed") if v["rep"] == "avg"]
    for key, title, fields in [
        (
            "02_task",
            "Frozen control and pose accuracy",
            [
                ("attempt_success", "Success / attempt"),
                ("all_tip", "Pre-insertion tip · µm"),
                ("first_inserted", "First inserted · action"),
                ("first_add", "Initial ADD · µm"),
                ("dynamic_add", "Dynamic ADD · µm"),
                ("angle_deg", "Final assembly rotation · °"),
            ],
        ),
        (
            "03_contact",
            "Contact load and in-hand motion",
            [
                ("full_load", "Force integral · N s"),
                ("net_N", "Peak force · N"),
                ("p95", "Force P95 · N"),
                ("grip_max", "Peak grip travel · mm"),
                ("rot_max", "Peak rotation · °"),
                ("actual_ry", "Mean absolute Ry motion · °"),
            ],
        ),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.3))
        for ax, (metric, caption) in zip(axes.flat, fields):
            panel(ax, rows, metric, caption)
        export(
            fig,
            key,
            title,
            "One training repeat. Four evaluation seeds. Shared pre-insertion prefix across all models. Force integral uses complete horizons.",
        )


def fixed():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    data = read("fixed_rep")
    initial = only(data, cell="I", stage="all")
    rows = initial + only(data, batch=4, stage="all")
    panel(axes[0], rows, "add", "Same I observations · ADD (µm)")
    panel(axes[1], read("outcomes_rep"), "add", "Closed loop · ADD (µm)")
    eff = only(read("effects_mean"), outcome="add", stage="all")
    ax = axes[2]
    ax.axhline(0, lw=0.8, color="#77838d")
    for i, (k, color) in enumerate(
        zip(("perception", "trajectory", "interaction"), ("#177e89", "#51549e", "#cb6139"))
    ):
        ax.bar(
            np.arange(2) + 0.24 * (i - 1),
            [prev.mean(only(eff, lr=a), k) for a in ("H", "L")],
            0.22,
            color=color,
            label=k.title(),
        )
    ax.set_xticks([0, 1], ["JH − SH", "JL − SL"])
    ax.set_title("J − S components (µm)")
    ax.legend(loc="best", fontsize=8, frameon=False)
    export(
        fig,
        "04_fixed",
        "Perception on fixed observations and on visited trajectories",
        "Right panel uses Stop as reference. The trajectory term includes any change in visited physical states.",
    )


if __name__ == "__main__":
    setup()
    drift()
    outcomes()
    fixed()
