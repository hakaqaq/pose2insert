"""Figures from the locked reintegration archive. No Kit, model or environment creation."""

from pathlib import Path
import csv
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo/joint-pose-insertion-reintegration-v1"
INK = "#152c45"
MUTED = "#425c70"
GREEN = "#08766b"
RED = "#b84331"
BLUE = "#235497"
COLORS = ["#6c8297", BLUE, GREEN, "#b95030"]
LABELS = ["A   H5", "B   Initial", "C   Single", "D   History"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd4de",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
    }
)


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def finish(fig, name):
    for fmt in ("pdf", "png"):
        fig.savefig(ROOT / f"{name}.{fmt}", dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def header(fig, title, desc):
    fig.text(0.03, 0.983, title, fontsize=17, weight="bold", va="top")
    fig.text(0.03, 0.923, desc, fontsize=10, color=MUTED, va="top")


def architecture():
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.85)
    header(
        fig,
        "Pose and policy integration   /   D",
        "Frozen closed loop and differentiable replay share the same pose model. Only the replay diagnostic computes gradients.",
    )
    ax.set(xlim=(0, 14), ylim=(0, 7))
    ax.axis("off")

    def box(x, y, w, h, title, detail, bg="#edf3f9", color=INK):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.09", fc=bg, ec="none")
        )
        ax.text(
            x + w / 2, y + h * 0.69, title, ha="center", va="center", color=color, weight="bold", fontsize=10
        )
        ax.text(
            x + w / 2,
            y + h * 0.33,
            detail,
            ha="center",
            va="center",
            fontsize=9,
            linespacing=1.4,
            color=MUTED,
        )

    def path(points, grad=False):
        color = RED if grad else BLUE
        if len(points) > 2:
            ax.plot(*zip(*points[:-1]), color=color, ls="--" if grad else "-", lw=1.5)
        ax.annotate(
            "",
            points[-1],
            points[-2],
            arrowprops=dict(
                arrowstyle="-|>", shrinkA=0, shrinkB=1, color=color, lw=1.5, linestyle="--" if grad else "-"
            ),
        )

    box(0.1, 5.22, 2.35, 1.2, "Observed stream", "Two tactile RGB views\n21D robot input")
    box(0.1, 3.56, 2.35, 1.2, "Rendered stream", "Fixed grasp + Plug CAD\nCurrent sensors, same low")
    box(
        2.96,
        3.56,
        2.23,
        2.86,
        "Shared Encoder",
        "Tactile CNN\nSpatial Transformer\nTemporal cross-attention\nSeparate 30-frame caches",
    )
    box(5.71, 3.56, 1.88, 2.86, "Spatial difference", "Z = Mobs − Mref\n396 × 128\nNo robot token")
    box(8.06, 5.22, 2.05, 1.2, "Initial head", "B applied to Z₀\nΔg₀ and ω₀", "#e2f3ef", GREEN)
    box(8.06, 3.56, 2.05, 1.2, "Dynamic head", "D applied to Zₜ − Z₀\nΔgₜ and ωₜ", "#e2f3ef", GREEN)
    box(
        10.75,
        3.56,
        2.95,
        2.86,
        "Explicit 6D pose",
        "TCP left rotation\n39.5 mm grip arm\nExact CAD origin\nRelative to first frame",
        "#e2f3ef",
        GREEN,
    )
    for y in (5.82, 4.16):
        for a, b in [(2.45, 2.96), (5.19, 5.71), (7.59, 8.06), (10.11, 10.75)]:
            path([(a, y), (b, y)])
        for a, b in [(10.75, 10.11), (8.06, 7.59), (5.71, 5.19)]:
            path([(a, y - 0.32), (b, y - 0.32)], True)
    box(10.75, 1.52, 2.95, 1.34, "18D Actor", "Pose error + reference error\n+ previous TCP command")
    box(7.96, 1.52, 2.18, 1.34, "Plug → TCP", "Same pose for lever\nBounded reference")
    box(5.33, 1.52, 2.12, 1.34, "OSC + Isaac Sim", "5 substeps per action\nSensor feedback")
    box(2.86, 1.52, 1.99, 1.34, "Critic", "Privileged state\n64 true distances", "#f0eef7")
    box(0.1, 1.52, 2.28, 1.34, "Pose + SDF losses", "GT supervision only\nNo GT control", "#fff0eb", RED)
    box(10.75, 0.04, 2.95, 1.03, "Policy loss", "Pre-tanh Plug sample", "#fff0eb", RED)
    path([(12.10, 3.56), (12.10, 2.86)])
    path([(10.75, 2.19), (10.14, 2.19)])
    path([(7.96, 2.19), (7.45, 2.19)])
    path([(5.33, 2.19), (4.85, 2.19)])
    path([(11.3, 3.56), (11.3, 3.31), (9.04, 3.31), (9.04, 2.86)])
    path([(12.4, 1.07), (12.4, 1.52)], True)
    path([(12.44, 2.86), (12.44, 3.56)], True)
    path([(1.22, 2.86), (1.22, 3.1), (10.91, 3.1), (10.91, 3.56)], True)
    path([(0.16, 0.72), (0.83, 0.72)])
    ax.text(0.95, 0.72, "Forward", va="center", color=BLUE)
    path([(2.30, 0.72), (2.97, 0.72)], True)
    ax.text(3.08, 0.72, "Replay gradient", va="center", color=RED)
    ax.text(
        0.16,
        0.16,
        "No gradient through static rendering, physical transitions or sampled commands. Critic optimization is separate.",
        fontsize=9,
        color=MUTED,
    )
    finish(fig, "architecture")


def gradients():
    rows = [r for r in read("gradients") if r["mode"] == "joint"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    fig.subplots_adjust(left=0.08, right=0.96, top=0.73, bottom=0.15, wspace=0.43)
    header(
        fig,
        "Gradient paths in joint replay",
        "Five held-out histories  ·  unit diagnostic advantage  ·  mean norm and mean cosine  ·  undefined directions left blank",
    )
    groups = ["encoder", "initial", "dynamic", "actor", "critic"]
    stages = ["first", "short", "full", "contact", "inserted"]
    for i, ax in enumerate(axes):
        if i == 0:
            labels = ["policy", "pose", "sdf", "value"]
            data = np.array(
                [[np.mean([float(r[k]) for r in rows if r["module"] == g]) for k in labels] for g in groups]
            )
            ax.imshow(np.log10(np.maximum(data, 1e-6)), aspect="auto", cmap="Blues", vmin=-5, vmax=4)
            ax.set_yticks(range(5), ["Encoder", "Initial", "Dynamic", "Actor", "Critic"])
            ax.set_xticks(range(4), ["PPO", "Pose", "SDF", "Value"])
            ax.set_title("Gradient L2 norm", pad=12)
        else:
            key = "cos_pose" if i == 1 else "cos_sdf"
            data = np.full((5, 3), np.nan)
            for j, s in enumerate(stages):
                for h, g in enumerate(groups[:3]):
                    vals = [float(r[key]) for r in rows if r["stage"] == s and r["module"] == g and r[key]]
                    if vals:
                        data[j, h] = np.mean(vals)
            ax.imshow(data, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(3), ["Encoder", "Initial", "Dynamic"])
            ax.set_yticks(range(5), ["First", "Short", "Full", "Contact", "Inserted"])
            ax.set_title("PPO × " + ("Pose" if i == 1 else "SDF") + "   /   cosine", pad=12)
        for (y, x), v in np.ndenumerate(data):
            if np.isfinite(v):
                ax.text(
                    x,
                    y,
                    f"{v:.2g}" if not i else f"{v:+.2f}",
                    ha="center",
                    va="center",
                    color="white" if (not i and v >= 2) or (i and abs(v) > 0.55) else INK,
                )
        ax.tick_params(length=0, pad=7)
    fig.text(
        0.08,
        0.025,
        "Red indicates opposing gradients. No optimizer step or on-policy return estimate was used.",
        color=MUTED,
        fontsize=9,
    )
    finish(fig, "gradients")


def number(r, k):
    return float(r[k]) if r.get(k) else np.nan


def comparison(rows, ep, groups):
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    fig.subplots_adjust(left=0.085, bottom=0.23, top=0.75, right=0.98, wspace=0.16)
    header(
        fig,
        "Pose accuracy and insertion outcomes",
        "One base seed  ·  fixed Actor  ·  three grasp offsets per method  ·  no population intervals",
    )
    for j, (key, title) in enumerate(
        [("first_add", "Initial ADD"), ("add", "Absolute ADD"), ("dynamic_add", "Dynamic ADD")]
    ):
        ax = axes[j]
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.24)
        for y, r in enumerate(rows):
            v = number(r, key)
            vals = [number(ep[g, r["arm"]], key) for g in groups]
            if np.isfinite(v):
                ax.barh(y, v, color=COLORS[y], alpha=0.21, height=0.58)
                ax.scatter(v, y, color=COLORS[y], s=55, zorder=4)
                ax.text(v, y - 0.35, f"{v:.1f}", ha="center", fontsize=9, weight="bold")
                for u, a in enumerate(vals):
                    ax.scatter(
                        a,
                        y + 0.17,
                        marker=["s", "^", "D"][u],
                        facecolor="white",
                        edgecolor=COLORS[y],
                        s=28,
                        zorder=5,
                    )
        ax.set_ylim(3.5, -0.7)
        ax.set_xlim(left=0, right=max(ax.get_xlim()[1] * 1.1, 1))
        ax.set_yticks(range(4), LABELS if not j else [""] * 4)
        ax.tick_params(length=0)
        ax.set_xlabel("µm")
        ax.set_title(title, pad=14)
    ax = axes[-1]
    ax.set_title("Inserted at horizon", pad=14)
    ax.set_xlim(-0.5, 3.55)
    ax.set_ylim(3.5, -0.7)
    for i, r in enumerate(rows):
        for j, g in enumerate(groups):
            row = ep[g, r["arm"]]
            ok = row["success"] == "True"
            legal = row["legal"] == "True"
            ax.text(
                j,
                i,
                "Yes" if ok else "No" if legal else "Reset",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=.45", fc="#dbf2ec" if ok else "#fae4de", ec="none"),
                color=GREEN if ok else RED,
            )
        ax.text(3, i, f'{r["wins"]}/{r["attempts"]}', ha="center", va="center", weight="bold")
    ax.set_yticks([])
    ax.set_xticks(range(4), ["0", "−1", "+1", "All"])
    ax.set_xlabel("Grasp offset (mm)")
    ax.spines["left"].set_visible(False)
    fig.text(
        0.085,
        0.064,
        "Filled circle   mean over available trajectories       Open square   0 mm       Triangle   −1 mm       Diamond   +1 mm",
        color=MUTED,
    )
    finish(fig, "comparison")


def trajectory(rows, ep, groups):
    fig, axes = plt.subplots(6, 3, figsize=(13, 11), sharex=True)
    fig.subplots_adjust(left=0.088, right=0.98, top=0.847, bottom=0.071, hspace=0.24, wspace=0.18)
    header(
        fig,
        "D   /   Six-axis estimates during insertion",
        "Solid orange   prediction      ·      Dashed blue   simulator GT      ·      Vertical rules   first contact and first insertion",
    )
    for col, g in enumerate(groups):
        row = ep[g, "D"]
        axes[0, col].set_title(["0 mm", "−1 mm", "+1 mm"][col], pad=10)
        for j, ax in enumerate(axes[:, col]):
            ax.grid(alpha=0.19)
            if col == 0:
                ax.set_ylabel(["Grip X (µm)", "Grip Y (µm)", "Grip Z (µm)", "Rx (°)", "Ry (°)", "Rz (°)"][j])
            if j and col:
                ax.sharey(axes[j, 0])
                ax.tick_params(labelleft=False)
            if j == 5:
                ax.set_xlabel("Pre-action index")
            if not int(row["steps"]):
                ax.text(0.5, 0.5, "No actions", ha="center", transform=ax.transAxes)
                continue
            with np.load(ROOT / "curves" / f'{g}_D_{row["seed"]}.npz') as z:
                for key, c in [("contact", MUTED), ("first_inserted", GREEN)]:
                    if row.get(key):
                        ax.axvline(int(row[key]), color=c, alpha=0.6, lw=1)
                ax.plot(z["t"], z["pred"][:, j], color=RED, lw=1.45)
                ax.plot(z["t"], z["gt"][:, j], color=BLUE, lw=1.25, ls="--")
        axes[-1, col].set_xlim(0, 254)
    fig.text(
        0.088,
        0.012,
        "Grip displacement and TCP left rotation vector relative to the fixed prior. Each column uses its own observations and ground truth.",
        color=MUTED,
    )
    finish(fig, "trajectory")


def cost(rows):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(top=0.73, bottom=0.2, left=0.085, right=0.97, wspace=0.31)
    header(
        fig,
        "Online timing   /   single environment",
        "RTX 4090 D  ·  synchronized timings in simulation  ·  equal trajectory weights",
    )
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="x", alpha=0.18)
        a.tick_params(length=0)
        a.set_xlabel("ms per observation")
    ax.set_title("Observation and policy path", pad=14)
    bx.set_title("Memory pose only, excluding initialization", pad=14)
    ax.set_yticks(range(4), LABELS)
    bx.set_yticks(range(3), LABELS[1:])
    ax.set_ylim(3.5, -0.5)
    bx.set_ylim(2.5, -0.5)
    for j, r in enumerate(rows):
        x = number(r, "forward_ms")
        y = number(r, "sense_ms")
        if np.isfinite(x):
            ax.barh(j, y, height=0.5, color="#a9c3dc", label="Sensing" if j == 0 else None)
            ax.barh(j, x - y, left=y, height=0.5, color=BLUE, label="Forward" if j == 0 else None)
            ax.text(x + 1, j, f"{x:.1f}", va="center")
        if not j:
            continue
        start = 0
        for key, label, c in [
            ("render", "CAD", BLUE),
            ("encoder", "Encoder", GREEN),
            ("read", "Head", RED),
            ("valid", "Check", "#efbc65"),
        ]:
            val = number(r, key + "_ms")
            if np.isfinite(val):
                bx.barh(j - 1, val, left=start, height=0.48, color=c, label=label if j == 1 else None)
                start += val
        if start:
            bx.text(start + 0.6, j - 1, f"{start:.1f}", va="center")
    for a in (ax, bx):
        a.set_xlim(left=0, right=a.get_xlim()[1] * 1.1)
        a.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, fontsize=9)
    finish(fig, "cost")


if __name__ == "__main__":
    rows = read("summary")
    ep = {(r["group"], r["arm"]): r for r in read("episodes")}
    groups = list(json.loads((ROOT / "manifest.json").read_text())["offsets"])
    architecture()
    gradients()
    comparison(rows, ep, groups)
    trajectory(rows, ep, groups)
    cost(rows)
