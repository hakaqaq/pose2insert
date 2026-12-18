"""Figures for the existing controlled PPO observations, with matched repeats only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joint_memory_controlled_analysis import (
    OUT,
    PAIRS,
    EVENT,
    WINDOW,
    here,
    read,
    model,
    avg,
    load,
    folder,
    norm,
    SCALE,
)

GROUPS = "IFSJ"
COLORS = dict(zip(GROUPS, ["#505d70", "#376bc1", "#dc7528", "#008878"]))
NAMES = dict(zip(GROUPS, ["Initial", "Frozen", "Stop", "Joint"]))
NEG = "#246ca5"
POS = "#c76232"
FIG = OUT / "figures"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": "#3a4957",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "font.size": 10,
        "axes.axisbelow": True,
        "text.color": "#192f40",
        "xtick.color": "#465664",
        "ytick.color": "#465664",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": "#dce4ea",
        "grid.linewidth": 0.65,
    }
)


def chart(title, nr=1, nc=2, width=11, height=4.7):
    fig, axes = plt.subplots(nr, nc, figsize=(width, height), layout="constrained")
    fig.suptitle(title, x=0.02, ha="left", fontsize=15, weight="bold")
    for ax in axes.flat:
        ax.grid(axis="y")
    return fig, axes


def finish(fig, name, note):
    fig.supxlabel(note, fontsize=9, ha="left", x=0.02, color="#506272")
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def matrix():
    data = read("matrix")
    fig, axes = chart("01    Source trajectory versus perception weights", width=11, height=5.4)
    for ax, k, title in zip(axes, ["add", "dynamic"], ["Full ADD (µm)", "Dynamic ADD (µm)"]):

        def cell(t, p):
            return next(v[k] for v in data if v["rep"] == 0 and v["source"] == t and v["p"] == p)

        z = np.array([[cell(t, p) for p in GROUPS] for t in GROUPS])
        ax.grid(False)
        img = ax.imshow(z, cmap="Blues", vmin=z.min() - np.ptp(z) * 0.2)
        ax.set(
            xticks=range(4),
            yticks=range(4),
            xticklabels=list(NAMES.values()),
            yticklabels=list(NAMES.values()),
            xlabel="Perception replay",
            ylabel="Trajectory",
        )
        ax.set_title(title)
        for i, j in np.ndindex(z.shape):
            ax.text(
                j,
                i,
                f"{z[i,j]:.3f}",
                ha="center",
                va="center",
                weight="bold" if i == j else "normal",
                color="white" if img.norm(z[i, j]) > 0.6 else "#112e45",
            )
    finish(
        fig,
        "01_matrix",
        "Diagonal values reproduce online estimates. Each cell averages repeats 2 and 3, six evaluation seeds and three offsets.",
    )


def attribution():
    rows = read("effects_stats")
    fig, axes = chart("02    Where does the full ADD difference come from?", width=12)
    labels = ["trajectory", "perception", "interaction"]
    for ax, terms, title in zip(
        axes,
        [["total", "trajectory"], labels[1:]],
        ["Full difference and trajectory term (µm)", "Perception and interaction (µm)"],
    ):
        ax.axvline(0, color="gray", lw=0.9)
        ax.set_title(title)
        ax.grid(False)
        ax.grid(axis="x")
        for j, k in enumerate(terms):
            for i, pair in enumerate(PAIRS):
                v = next(
                    v
                    for v in rows
                    if v["rep"] == 0
                    and v["stage"] == "all"
                    and v["quantity"] == "add"
                    and v["batch"] == 4
                    and v["pair"] == pair
                    and v["metric"] == k
                )
                ax.errorbar(
                    v["mean"],
                    i + (j - 0.5) * 0.32,
                    xerr=[[v["mean"] - v["low"]], [v["high"] - v["mean"]]],
                    fmt="o",
                    capsize=3,
                    color=[NEG, POS][j],
                    label=k.capitalize() if not i else None,
                )
        ax.set_yticks(range(len(PAIRS)), [p[0] + " − " + p[1] for p in PAIRS])
        ax.set_ylim(len(PAIRS) - 0.55, -0.65)
        ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.05))
    finish(
        fig,
        "02_attribution",
        "Reference = right-hand model and trajectory. Separate x scales. Intervals resample six evaluation seeds with both training repeats held fixed.",
    )


def phases():
    fig, axes = chart("03    Timing of the Joint minus Stop difference", 2, 2, width=12, height=7.2)
    frame = np.arange(1, 256)
    delta = []
    for mode in GROUPS:
        tr = np.array([[here(model(rep, mode), i)["add"] for i in range(18)] for rep in (2, 3)])
        axes[0, 0].plot(frame, tr.mean((0, 1)), color=COLORS[mode], label=NAMES[mode])
        if mode in "JS":
            delta.append(tr.mean(1))
    axes[0, 0].legend(frameon=False, ncols=2)
    axes[0, 0].set_title("Mean ADD at each action input (µm)")
    ax = axes[0, 1]
    diff = (delta[1] - delta[0]).cumsum(1) / 255
    for row, tag, col in zip([*diff, diff.mean(0)], ["Repeat 2", "Repeat 3", "Mean"], [NEG, POS, "#1d3146"]):
        ax.plot(frame, row, label=tag, color=col, lw=2.4 if tag == "Mean" else 1.3)
    ax.axhline(0, color="gray", lw=0.8)
    ax.legend(frameon=False)
    ax.set_title("Cumulative contribution to full ADD (µm)")
    for ax in axes[0]:
        ax.axvspan(30, 70, color="#f1c982", alpha=0.22)
        ax.set_xlabel("Action index")
    rows = read("physical_stats")
    for ax, stages, xtitle, title in zip(
        axes[1],
        [EVENT, WINDOW],
        [["Pre-contact", "Contact", "After insertion"], ["1–29", "30–70", "71–150", "151–255"]],
        ["Each trajectory’s events", "Common action windows"],
    ):
        vals = [
            next(
                v["mean"]
                for v in rows
                if v["stage"] == k and v["pair"] == "JS" and v["rep"] == 0 and v["metric"] == "weight"
            )
            for k in stages
        ]
        bars = ax.bar(xtitle, vals, color=[POS if x > 0 else NEG for x in vals], width=0.55)
        ax.bar_label(bars, fmt="%+.2f", padding=3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(title + " · contribution (µm)")
        ax.set_ylim(-10.2, 3.4)
    finish(
        fig,
        "03_stages",
        "Negative values favor Joint. Each lower panel partitions all 255 actions. First inserted marks an event, not the final success check.",
    )


def command_curves():
    fig, axes = chart("04    Same observations, different commands", 2, 2, width=12, height=7.2)
    t = np.arange(1, 256)
    for mode in GROUPS:
        turns = []
        for rep in (2, 3):
            name = model(rep, mode)
            rows = []
            for i in range(18):
                d = folder("I", i)
                v = load(d / f"P{name}A{name}.npz")
                b = load(d / "PIAI.npz")
                x = v["plug"] * SCALE
                rows.append(
                    [-x[:, 2], norm(x[:, :2]), norm(x[:, 3:]), norm((v["tcp"] - b["tcp"])[:, :3]) * 800]
                )
            turns.append(np.mean(rows, 0))
        for ax, x in zip(axes.flat, np.mean(turns, 0)):
            ax.plot(t, x, label=NAMES[mode], color=COLORS[mode], lw=1.8)
    axes[0, 0].legend(frameon=False, ncols=2)
    for ax, title in zip(
        axes.flat,
        [
            "Plug axial advance (µm)",
            "Plug lateral magnitude (µm)",
            "Plug rotation magnitude (°)",
            "TCP translation change from initial (µm)",
        ],
    ):
        ax.set_title(title)
        ax.axvspan(30, 70, color="#f1c982", alpha=0.22)
        ax.set_xlabel("Action index")
    finish(
        fig,
        "04_commands",
        "Matched final checkpoints on the 18 initial trajectories. The original executed commands remain in history. No alternative command was executed.",
    )


def load_motion():
    fig, axes = chart("05    Contact load, in-hand motion and tracking error", 1, 3, width=13, height=4.9)
    rr = [v for v in read("physical") if v["stage"] == "all" and v["src"] != "J1"]
    for mode in GROUPS:
        rows = avg([v for v in rr if v["src"][0] == mode], ["seed"], ["load", "rotation", "grip", "dynamic"])
        for ax, x, y, xlabel, ylabel in zip(
            axes,
            ["load", "rotation", "grip"],
            ["rotation", "dynamic", "dynamic"],
            ["Integral of force magnitude (N s)", "Mean in-hand angle (°)", "Mean grip shift (µm)"],
            ["Mean in-hand angle (°)", "Dynamic ADD (µm)", "Dynamic ADD (µm)"],
        ):
            ax.scatter(
                [v[x] for v in rows],
                [v[y] for v in rows],
                label=NAMES[mode],
                s=53,
                edgecolor="white",
                color=COLORS[mode],
            )
            ax.set(xlabel=xlabel, ylabel=ylabel)
    axes[0].legend(frameon=False, loc="upper left")
    finish(
        fig,
        "05_motion",
        "Each dot represents one evaluation seed, averaged over offsets and available matched repeats. Associations do not isolate a causal effect.",
    )


def drift():
    fig, axes = chart("06    PPO updates and policy drift on fixed inputs", 2, 2, width=11, height=7)
    data = read("drift_mean")
    updates = read("optimization")
    for group in "FSJ":
        for ax, key in zip(axes.flat, ["total", "tcp_translation", "kl_i", "add"]):
            lines = []
            for rep in (2, 3):
                run = model(rep, group)
                vals = [0.0]
                if key == "add":
                    vals[0] = next(v[key] for v in data if v["run"] == "I" and v["stage"] == "all")
                series = sorted(
                    (v["batch"], v[key])
                    for v in (updates if key == "total" else data)
                    if v.get("run", v.get("name")) == run and v.get("stage", "all") == "all"
                )
                assert [b for b, _ in series] == [1, 2, 3, 4]
                vals.extend(y for _, y in series)
                ax.plot(range(5), vals, color=COLORS[group], alpha=0.38, ls="--" if rep == 2 else ":", lw=1.4)
                lines.append(vals)
            ax.plot(
                range(5), np.mean(lines, 0), color=COLORS[group], lw=2, marker="o", ms=4, label=NAMES[group]
            )
    axes[1, 1].legend(frameon=False)
    for ax, title in zip(
        axes.flat,
        [
            "Cumulative policy optimizer steps",
            "TCP translation change (µm)",
            "KL from initial policy",
            "Fixed-observation full ADD (µm)",
        ],
    ):
        ax.set_title(title)
        ax.set(xticks=range(5), xlabel="Completed batches")
    finish(
        fig,
        "06_drift",
        "Solid lines average repeats 2 and 3. Dashed and dotted lines show them separately. Only initial trajectories are used for replay.",
    )


def reward():
    fig, axes = chart("07    Return components and final assembly quality", 1, 3, width=13, height=5)
    rows = [v for v in read("physical") if v["stage"] == "all" and v["src"] != "J1"]
    keys = list(prior_rewards()) + ["reward", "end_xy", "end_angle", "load"]
    data = {s: avg([v for v in rows if v["src"][0] == s], ["seed"], keys) for s in GROUPS}
    ax = axes[0]
    for i, s in enumerate("FSJ"):
        diff = [np.mean([v[k] for v in data[s]]) - np.mean([v[k] for v in data["I"]]) for k in keys[:5]]
        ax.bar(np.arange(5) + (i - 1) * 0.24, diff, color=COLORS[s], width=0.22, label=NAMES[s])
    ax.set_xticks(range(5), ["SDF", "Axial", "XY", "Angle", "Total"])
    ax.set_title("Return vs. initial")
    ax.legend(frameon=False)
    for ax, key, label in zip(axes[1:], ["end_angle", "load"], ["Final angle (°)", "Force integral (N s)"]):
        for s in GROUPS:
            ax.scatter(
                [v[key] for v in data[s]],
                [v["reward"] for v in data[s]],
                s=52,
                edgecolor="white",
                color=COLORS[s],
                label=NAMES[s],
            )
        ax.set(xlabel=label, ylabel="Episode return")
    axes[2].legend(frameon=False, fontsize=8)
    finish(
        fig,
        "07_reward",
        "All endpoints succeeded. Capture, alignment and terminal bonuses were identical. Scatter points are six paired seed means per group.",
    )


def prior_rewards():
    return ("progress_reward", "pose_axial_reward", "pose_lateral_reward", "pose_rotation_reward")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for fn in (matrix, attribution, phases, command_curves, load_motion, drift, reward):
        fn()
