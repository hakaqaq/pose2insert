"""Resume the bounded batched64-v1 experiment and evaluate its fixed checkpoints."""
import argparse
import csv
import fcntl
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path.home() / ".cache/pose_while_inserting"
RUN = ROOT / "joint-ppo/fast-reset-parallel-v1/batched64-v1"
VALIDATION = tuple(range(21001, 21017))
TEST = tuple(range(22001, 22033))
ROUNDS = (7, 27, 47, 67, 87, 107)


def rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run(args):
    cmd = [sys.executable, "-u", "scripts/run_00015.py", "--headless", "--enable_cameras",
           f"--kit_args=--/persistent/isaac/asset_root/cloud={ROOT}/official", *map(str, args)]
    print("START", time.strftime("%F %T"), *cmd, flush=True)
    start = time.monotonic()
    subprocess.run(cmd, check=True)
    print("FINISHED", time.strftime("%F %T"), "wall_s", time.monotonic()-start, flush=True)


def evaluate(split, number, seeds, *, controls=False):
    directory = RUN / split / f"{number:02d}"
    checkpoint = RUN / f"round_{number:02d}.pt"
    def complete(table):
        return ([int(row["seed"]) for row in table] == list(seeds)
                and all(int(row["round"]) == number and row["checkpoint"] == str(checkpoint)
                        and (directory / f"eval_{row['seed']}.npz").is_file() for row in table)
                and (not controls or (directory/"pose_controls.csv").exists()
                     or all(row["handoff"] == "False" for row in table)))
    table = rows(directory/"evaluation.csv")
    if not complete(table):
        args = ["--joint-ppo", "near-hole-parallel-evaluate", "--checkpoint", checkpoint,
                "--result-dir", directory, "--eval-seeds", *seeds]
        if controls:
            args.extend(["--pose-reference", RUN/"round_07.pt"])
        run(args)
        table = rows(directory/"evaluation.csv")
        if not complete(table):
            raise RuntimeError(f"Incomplete evaluation: {directory}")
    successes = sum(int(row["first_success_step"]) >= 0 for row in table)
    print(split, number, "precise", successes, "/", len(table), flush=True)
    return successes



def summarize(best):
    """Save the learning curves and print end-to-end results from completed physical runs."""
    from collections import Counter
    from statistics import mean
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    updates = rows(RUN/"updates.csv")
    episodes = rows(RUN/"episodes.csv")
    x = [int(r["cumulative_actions"]) for r in updates]
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout="constrained")
    def plot(ax, values, label):
        ax.plot(x, values, label=label)
        ax.legend(fontsize=8)
    def avg(table, name):
        values = [float(r[name]) for r in table if r.get(name) not in ("", None)]
        return mean(values) if values else float("nan")
    per_round = [[e for e in episodes if e["round"] == u["round"]] for u in updates]
    for key, label in (("capture","Capture"), ("precise_success","Precision success")):
        plot(axes[0,0], [float(u[key]) if u.get(key) else float("nan") for u in updates], label)
    for key, ax in (("post_capture_max_advance_mm", axes[0,1]), ("min_axial_abs_mm", axes[1,0]),
                    ("axial_mm", axes[1,0]), ("lateral_mm", axes[1,0]), ("angle_deg", axes[1,1])):
        plot(ax, [avg(e, key) for e in per_round], key)
    reasons = Counter(e["reason"] for e in episodes)
    for reason in reasons:
        plot(axes[2,0], [sum(e["reason"]==reason for e in group) for group in per_round], reason)
    plot(axes[2,1], [float(u["online_pose_D_mm"]) if u.get("online_pose_D_mm") else float("nan") for u in updates], "Online pose D (mm)")
    for ax in axes[-1]:
        ax.set_xlabel("Cumulative policy actions in batched64-v1")
    fig.savefig(RUN/"learning_curve.png", dpi=150)
    plt.close(fig)
    for split, numbers in (("validation", ROUNDS), ("test", sorted({7,best}))):
        for n in numbers:
            table = rows(RUN/split/f"{n:02d}"/"evaluation.csv")
            print("RESULT", split, n, "N", len(table), "handoffs", sum(r["handoff"]=="True" for r in table),
                  "captures", sum(float(r["first_capture_reward"])>0 for r in table),
                  "successes", sum(float(r["success_reward"])>0 for r in table),
                  "ends", dict(Counter(r["reason"] for r in table)),
                  {k:avg(table,k) for k in ("post_capture_max_advance_mm","min_axial_abs_mm","axial_mm",
                                            "lateral_mm","angle_deg","lip_N","wall_s")}, flush=True)
    controls = rows(RUN/"test"/f"{best:02d}"/"pose_controls.csv")
    for name in ("held","pre","joint"):
        branch = [r for r in controls if r["branch"]==name]
        valid = [r for r in branch if r["status"]=="ok"]
        print("POSE", name, "valid/all observed frames",len(valid),len(branch),
              "outcomes",dict(Counter(r["status"] for r in branch)),
              {k:avg(valid,k) for k in ("mm","deg","D")}, "observed GT movement D(mm)", avg(branch,"gt_D"))
    first = next((r for r in updates if r.get("precise_success") and float(r["precise_success"])>0), None)
    print("FIRST_SUCCESS_ROUND", first and first["round"], "end_of_round_actions", first and first["cumulative_actions"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-pid", type=int, help="Wait for an already running baseline before taking over")
    args = parser.parse_args()
    with (RUN/".long-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.baseline_pid:
            while Path(f"/proc/{args.baseline_pid}/cmdline").exists():
                cmdline = Path(f"/proc/{args.baseline_pid}/cmdline")
                try:
                    if b"baseline00015" not in cmdline.read_bytes():
                        break
                except FileNotFoundError:
                    break
                time.sleep(3)
        evaluate("validation", 7, VALIDATION)
        if (RUN/"joint.pt").resolve().name != "round_107.pt":
            run(["--joint-ppo", "near-hole-parallel-train", "--num-envs", 64, "--online-batch", 8,
                 "--fragment-batch", 4, "--rollouts", 102, "--rollout-actions", 4096, "--resume"])
        if (RUN/"joint.pt").resolve().name != "round_107.pt":
            print("Stopped at completed update boundary", flush=True)
            return
        results = [(evaluate("validation", r, VALIDATION), r) for r in ROUNDS]
        best = max(results)[1]
        if best != 7:
            evaluate("test", 7, TEST)
        evaluate("test", best, TEST, controls=True)
        summarize(best)
        print("COMPLETE", "selection", best, "validation", results, flush=True)


if __name__ == "__main__":
    main()
