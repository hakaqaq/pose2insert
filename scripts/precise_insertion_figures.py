"""Generate the seven figures from the offline tables and raw GT extracts."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from precise_insertion import read, OUT, AXES
from precise_insertion_stats import numeric

BLUE = "#1166a0"
ORANGE = "#ce5b21"
GREEN = "#13846e"
INK = "#192f47"
COLORS = [BLUE, ORANGE, GREEN, "#844897", "#be405c"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bac7d2",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.prop_cycle": plt.cycler(color=COLORS),
    }
)
DEST = Path(__file__).resolve().parents[1] / "assets" / OUT.name


def finish(fig, name, title, foot):
    fig.suptitle(title, x=0.06, ha="left", fontsize=16, fontweight="bold")
    for a in fig.axes:
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=0.2)
    fig.text(0.06, 0.02, foot, fontsize=9, color="#385369")
    fig.tight_layout(rect=(0.015, 0.06, 0.99, 0.95), pad=1.2)
    fig.savefig(DEST / (name + ".png"), dpi=160)
    plt.close(fig)


def col(rows, key):
    return numeric(rows, [key])[:, 0]


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    e = read(OUT / "episodes.csv")
    rows = [r for r in e if r["study"] == "T"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, legal in zip(axs, [False, True]):
        for j, metric in enumerate(["success", "P1_final", "P2_final", "P3_final"]):
            vals = []
            for study in "OMATL":
                v = [r for r in e if r["study"] == study and (not legal or r["legal"] == "1")]
                vals.append(100 * col(v, metric).mean())
            bars = ax.bar(
                np.arange(5) + 0.19 * (j - 1.5), vals, width=0.18, label=["Inserted", "P1", "P2", "P3"][j]
            )
            if j < 2:
                ax.bar_label(bars, labels=[f"{x:.1f}" if x else "0" for x in vals], padding=2, fontsize=8)
        ax.set(
            xticks=range(5),
            xticklabels=["Init 12", "2-batch 9", "Cross 60", "Ctrl 144", "LR 35" if legal else "LR 60"],
            ylim=(0, 130),
            ylabel="Success (%)",
        )
        ax.set_title("Legal handoffs" if legal else "All attempts")
    axs[0].legend(ncol=4, loc="upper center", fontsize=8, frameon=False)
    finish(
        fig,
        "success",
        "Ordinary insertion and terminal precision",
        "Separate protocols. P2 and P3 are zero throughout. LR has 25 failed handoffs. Counts are attempts, not independent seeds.",
    )

    frames = []
    for r in rows:
        with np.load(OUT / "frames" / (r["id"] + ".npz")) as d:
            frames.append(
                np.c_[
                    d["err"][1:],
                    d["geo"],
                    d["net_N"],
                    d["slip"],
                    -d["plug"][:, 2],
                    -d["actual"][:, 2],
                    d["turn"],
                ]
            )
    frames = np.stack(frames)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for j, ax in enumerate(axs.flat):
        x = np.arange(1, 256)
        y = frames[:, :, j]
        ax.fill_between(x, *np.percentile(y, [10, 90], axis=0), alpha=0.14, color=BLUE)
        ax.plot(x, y.mean(0), lw=2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(AXES[j].upper() + ("  (mm)" if j < 3 else "  (deg)"))
        if j >= 3:
            ax.set_xlabel("Action")
    finish(
        fig,
        "axes",
        "Actual Plug error in the Fixture frame",
        "Controlled evaluation, 144 episodes. Signed post-action means and 10th–90th percentiles. Rotation is the SO(3) log vector.",
    )
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4))
    for ax, j, label in zip(
        axs.flat,
        [6, 7, 8, 9, 10, 11],
        [
            "Lateral (mm)",
            "Axial (mm)",
            "Rotation (deg)",
            "Peak force per action (N)",
            "Grip displacement (mm)",
            "Axial advance (mm / action)",
        ],
    ):
        for k in ([11, 12] if j == 11 else [j]):
            xx = np.arange(-50, 61)
            data = np.array([f[int(r["first"]) - 1 + xx, k] for f, r in zip(frames, rows)])
            ax.plot(xx, data.mean(0), label="Measured" if k == 12 else "Command")
            ax.axvline(0, ls=":", color=INK, lw=1)
        ax.set_title(label)
        ax.set_xlabel("Actions from first inserted")
        if j == 11:
            ax.legend()
    finish(
        fig,
        "event",
        "Axial progress continues as lateral and angular errors grow",
        "Controlled evaluation. Mean over the same 144 trajectories. Action zero ends at the first inserted observation.",
    )

    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.4))
    for ax, key, title in zip(
        axs[:2], ["final_xy", "final_angle"], ["Final lateral (mm)", "Final rotation (deg)"]
    ):
        for i, group in enumerate(["I", "F", "S", "J", "J1"]):
            v = col(
                [
                    r
                    for r in rows
                    if r["model"] in [group + "2", group + "3"]
                    or (group in ("J1", "I") and r["model"] == group)
                ],
                key,
            )
            ax.scatter(i + np.linspace(-0.14, 0.14, len(v)), np.sort(v), s=11, color=COLORS[i], alpha=0.65)
            ax.plot([i - 0.2, i + 0.2], [v.mean()] * 2, lw=2, color=INK)
        ax.set(xticks=range(5), xticklabels=["I", "F", "S", "J", "J1"], ylim=(0, None))
        ax.axhline(0.5 if key == "final_xy" else 2, ls="--", color=ORANGE)
        ax.set_title(title)
    for k in ("best", "end_score"):
        x = np.linspace(0.5, 2.6, 250)
        axs[2].plot(
            x,
            100 * (col(rows, "P1_" + k)[:, None] < x).mean(0),
            label="Best tick" if k == "best" else "Terminal",
        )
    axs[2].axvline(1, ls=":", color=INK)
    axs[2].set(xlabel="Multiplier on all P1 bounds", ylabel="Passing (%)")
    axs[2].set_title("Same-tick joint tolerance")
    axs[2].legend()
    finish(
        fig,
        "tolerance",
        "Terminal distributions and tolerance sensitivity",
        "Controlled evaluation. F, S, J use repeats 2 and 3. J1 shown separately. Dashes mark P1. The right panel includes all 144 episodes.",
    )

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    data = [r for r in read(OUT / "axis.csv") if r["study"] == "T" and r["phase"] == "after"]
    for j, key in enumerate(["toward", "actual_toward"]):
        vals = [100 * np.mean(col([r for r in data if r["axis"] == k], key)) for k in AXES]
        axs[0].bar(np.arange(6) + 0.34 * (j - 0.5), vals, 0.34, label=["Plug command", "Actual motion"][j])
    axs[0].set(xticks=range(6), xticklabels=AXES, ylabel="Toward target (%)", ylim=(0, 108))
    axs[0].legend(fontsize=9)
    axs[0].set_title("After first inserted")
    for j in [11, 12]:
        axs[1].plot(
            np.arange(151, 256), 1000 * frames[:, 150:, j].mean(0), label="Command" if j == 11 else "Measured"
        )
    axs[1].set(xlabel="Action", ylabel="Axial advance (µm / action)")
    axs[1].set_title("Deceleration near the horizon")
    axs[1].legend()
    finish(
        fig,
        "response",
        "Command direction and measured motion can diverge",
        "Controlled evaluation. Direction uses pre-action GT and Fixture-frame increments. Positive axial advance points down the insertion axis.",
    )

    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.8))
    for ax, x, y, xl, yl in zip(
        axs,
        ["all_Ns", "all_slip", "all_turn"],
        ["all_slip", "final_xy", "final_angle"],
        ["Force magnitude integral (N s)", "Peak grip displacement (mm)", "Peak in-hand rotation (deg)"],
        ["Peak grip displacement (mm)", "Final lateral (mm)", "Final rotation (deg)"],
    ):
        for g in ["I", "F", "S", "J", "J1"]:
            v = [r for r in rows if r["model"].rstrip("23") == g]
            ax.scatter(col(v, x), col(v, y), label=g, s=16, alpha=0.7)
        ax.set(xlabel=xl, ylabel=yl)
    axs[0].legend(fontsize=8, ncol=2)
    finish(
        fig,
        "contact",
        "Contact load, in-hand motion and assembly accuracy",
        "Controlled evaluation. One point per trajectory. Force is integrated at 240 Hz. The associations do not isolate contact dynamics.",
    )

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7))
    keys = "progress_reward pose_axial_reward pose_lateral_reward pose_rotation_reward first_capture_reward first_joint_alignment_reward success_reward".split()
    st = [r for r in read(OUT / "stages.csv") if r["study"] == "T"]
    for i, k in enumerate(["pre_contact", "contact", "after"]):
        y = numeric([r for r in st if r["phase"] == k], keys).mean(0)
        axs[0].barh(
            np.arange(7) + 0.25 * (i - 1), y, 0.24, label=["Pre-contact", "To first inserted", "After"][i]
        )
    axs[0].set(
        yticks=range(7),
        yticklabels=["SDF", "Axial", "Lateral", "Rotation", "Capture", "Alignment", "Success"],
        xlabel="Mean reward contribution",
    )
    axs[0].legend(fontsize=8)
    axs[0].set_title("Reward by phase")
    dots = axs[1].scatter(
        col(rows, "final_angle"), col(rows, "all_reward"), c=col(rows, "final_xy"), s=22, cmap="viridis"
    )
    axs[1].set(xlabel="Final rotation (deg)", ylabel="Episode return")
    axs[1].set_title("Assembly quality and return")
    fig.colorbar(dots, ax=axs[1], label="Final lateral (mm)")
    finish(
        fig,
        "reward",
        "Axial progress and the terminal bonus dominate return",
        "Controlled evaluation. The contact phase includes the first inserted action. The alignment bonus never fired.",
    )


if __name__ == "__main__":
    main()
