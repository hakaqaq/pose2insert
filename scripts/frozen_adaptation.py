"""Paired frozen-perception continuation from the original-hole GT policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CACHE = Path.home()/".cache/pose_while_inserting/joint-ppo"
ROOT = CACHE/"tactile-near-hole-frozen-perception-v1"
SOURCE = CACHE/"oracle-near-hole-inserted-from-zero-v1/round_30.pt"
MODES = ("gt", "predicted")
COMMON = ["--reset-distribution","original","--action-profile","plug-centric",
          "--execution-mode","bounded-reference","--success-terminal","--progress-reward",
          "--reward-profile","inserted-at-horizon"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock():
    import torch
    from pose_while_inserting.task_checkpoint import validate_round
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    validate_round(state, 30)
    assert state["reset_distribution"] == "original" and state["privileged_actor"]
    assert state["reward_config"]["profile"] == "inserted-at-horizon"
    with (SOURCE.parent/"after/evaluation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows] == list(range(21001,21005))
    assert all(Path(r["checkpoint"]) == SOURCE and r["control_pose_source"] == "gt"
               and r["reason"] == "success" and r["steps"] == "255" and r["inserted_final"] == "True"
               and r["reward_profile"] == "inserted-at-horizon" for r in rows)
    setup = {k:state[k] for k in ("config","controller_profile","reward_config","update_schedule",
             "actor_observation_profile","action_profile","target_kl","reset_distribution","execution",
             "num_envs","success_terminal","log_force_only","critic_state_dim","cumulative_actions")}
    manifest = dict(source=str(SOURCE), source_sha256=digest(SOURCE), source_setup=setup,
                    regression=list(range(21001,21005)), test=list(range(1971430,1971446)),
                    seeds=[2400001,4400001], first=31,last=40, controls=MODES,
                    perception_trainable=False, action_saturation=.99, common=COMMON)
    ROOT.mkdir(exist_ok=False)
    path = ROOT/"manifest.json"
    path.write_text(json.dumps(manifest, indent=2)+"\n")
    (ROOT/"manifest.sha256").write_text(digest(path)+"\n")


def load_manifest():
    path = ROOT/"manifest.json"
    assert digest(path) == (ROOT/"manifest.sha256").read_text().strip()
    m = json.loads(path.read_text())
    assert digest(SOURCE) == m["source_sha256"] and COMMON == m["common"]
    return m


def run(out, name, args):
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable,"-u","scripts/run_00015.py","--headless","--enable_cameras",
           "--kit_args=--/persistent/isaac/asset_root/cloud="+str(CACHE.parent/"official"), *COMMON, *args]
    with (out/(name+".log")).open("a") as log:
        print(json.dumps(cmd),file=log,flush=True)
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


def evaluate(path, out, mode, seeds, control):
    if not (out/"complete").exists():
        run(out,"evaluation", [*mode,"--control-pose-source",control,"--joint-ppo","near-hole-parallel-evaluate",
                               "--checkpoint",str(path),"--result-dir",str(out),"--eval-seeds",*map(str,seeds)])
        with (out/"evaluation.csv").open() as f:
            records = list(csv.DictReader(f))
        assert [int(r["seed"]) for r in records] == seeds
        assert all(Path(r["checkpoint"]) == path and r["control_pose_source"] == control
                   and r["reward_profile"] == "inserted-at-horizon" for r in records)
        (out/"complete").touch()


def regression(m):
    for control in MODES:
        evaluate(SOURCE,ROOT/"regression"/control,["--privileged-actor"],m["regression"],control)


def branch(seed, control):
    return ROOT/str(seed)/control


def prepare(m):
    import numpy as np
    import torch
    from pose_while_inserting.task_checkpoint import perception_digest, save_round, validate_round, verify_equal

    source = torch.load(SOURCE, map_location="cpu", weights_only=True)
    validate_round(source, 30)
    for seed in m["seeds"]:
        torch.manual_seed(seed)
        state = dict(source, source=str(SOURCE), privileged_actor=False, joint_tactile=False,
                     config=dict(source["config"], seed=seed, rounds=40),
                     perception_trainable=False, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(), numpy_rng=np.random.default_rng(seed).bit_generator.state,
                     next_seeds={i:seed+i for i in range(64)},
                     action_rng=[torch.Generator(device="cuda").manual_seed(seed+i).get_state() for i in range(64)],
                     adaptation=dict(seed=seed, source_sha256=m["source_sha256"], rounds=0, actions=0,
                                     perception_sha256=perception_digest(source),
                                     manifest_sha256=digest(ROOT/"manifest.json")))
        for control in MODES:
            out = branch(seed,control)
            out.mkdir(exist_ok=True, parents=True)
            state.update(experiment=out.name, control_pose_source=control)
            initial = out/"round_30.pt"
            if not initial.exists():
                save_round(initial, state)
            loaded = torch.load(initial,map_location="cpu",weights_only=True)
            validate_round(loaded,30)
            for k in ("actor","critic","encoder","decoder","config","control_pose_source","adaptation",
                      "update_schedule","joint_optimizer","value_optimizer","next_seeds","action_rng",
                      "torch_rng","cuda_rng","numpy_rng"):
                verify_equal(state[k],loaded[k])
            print("VERIFIED", seed, control, loaded["cumulative_actions"], flush=True)


def train(m, seed, control):
    out = branch(seed,control)
    if not all((ROOT/"regression"/c/"complete").exists() for c in MODES):
        raise RuntimeError("Source regression incomplete")
    if (out/"joint.pt").resolve() != out/"round_40.pt":
        run(out,"train", ["--frozen-control",control,"--joint-ppo","near-hole-parallel-train",
                          "--resume","--train-dir",str(out),"--rollouts","40","--rollout-actions","4096",
                          "--num-envs","64","--online-batch","8","--fragment-batch","4"])
    if not all((out/f"round_{n}.pt").is_file() for n in range(30,41)):
        raise RuntimeError(f"Incomplete run {out}")


def test(m):
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(SOURCE,ROOT/"test"/("source_"+c),["--privileged-actor"],m["test"],c) for c in MODES]
    for seed in m["seeds"]:
        for c in MODES:
            out = branch(seed,c)
            assert (out/"joint.pt").resolve(strict=True) == out/"round_40.pt"
            jobs.append((out/"round_40.pt",ROOT/"test"/f"{seed}_{c}",["--frozen-control",c],m["test"],"predicted"))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda args:evaluate(*args),jobs))


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["init","prepare","regression","train","test","all"])
    parser.add_argument("--seed",type=int)
    parser.add_argument("--control",choices=MODES)
    args = parser.parse_args()
    if args.stage == "init":
        lock()
        sys.exit()
    m = load_manifest()
    if args.stage == "prepare":
        prepare(m)
    if args.stage == "regression":
        regression(m)
    if args.stage in ("train","all"):
        if args.seed and args.seed not in m["seeds"]:
            parser.error("Unknown seed")
        with ThreadPoolExecutor(2) as pool:
            for seed in ([args.seed] if args.seed else m["seeds"]):
                jobs = [pool.submit(train,m,seed,c) for c in MODES if args.control in (None,c)]
                for job in jobs:
                    job.result()
    if args.stage in ("test","all"):
        test(m)
