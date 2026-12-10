#!/usr/bin/env bash
# Run from the repository root in the pose2insert environment.
set -euo pipefail
cache="$HOME/.cache/pose_while_inserting/joint-ppo"
src="$cache/oracle-bridge-task-relative18-budget50-v1/round_30.pt"
out="$cache/tactile-near-hole-inserted-joint30-v1"
first=30
last=60
mode=(--joint-tactile)
eval_pose=()
if [[ ${1:-} == --gt-from-zero ]]; then
  out="$cache/oracle-near-hole-inserted-from-zero-v1"
  first=00
  last=28
  mode=(--privileged-actor)
  eval_pose=(--control-pose-source gt)
  if [[ ! -e "$out/joint.pt" ]]; then python -u scripts/initialize_inserted_oracle.py; fi
elif [[ $# != 0 ]]; then
  exit 2
fi
mkdir -p "$out"
if [[ ! -e "$out/joint.pt" ]]; then
  python - "$src" "$out" <<'PY'
import sys
from pathlib import Path
import torch
from pose_while_inserting.task_checkpoint import save_round, validate_round
source, out = map(Path, sys.argv[1:])
state = torch.load(source, map_location="cpu", weights_only=True)
validate_round(state, 30)
assert state["privileged_actor"] and state["reward_config"]["profile"] == "joint-alignment"
assert state["reset_distribution"] == "bridge" and state["success_terminal"]
state.update(source=str(source), experiment=out.name, privileged_actor=False, joint_tactile=True,
             reset_distribution="original", reward_config={**state["reward_config"], "profile":"inserted-at-horizon"})
save_round(out / "round_30.pt", state)
PY
fi
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --reset-distribution original --action-profile plug-centric --execution-mode bounded-reference
      "${mode[@]}" --success-terminal --progress-reward --reward-profile inserted-at-horizon)
evaluate() {
  python -u scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate \
    "${eval_pose[@]}" --checkpoint "$out/round_$1.pt" --eval-seeds 21001 21002 21003 21004 --result-dir "$out/$2" > "$out/$2.log" 2>&1
  python - "$out/$2/evaluation.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    assert [int(row["seed"]) for row in csv.DictReader(f)] == list(range(21001, 21005))
PY
}
if [[ ! -e "$out/before.complete" ]]; then evaluate "$first" before && touch "$out/before.complete" || exit 1; fi
if [[ ! -e "$out/round_${last}.pt" ]]; then
  python -u scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --resume --train-dir "$out" \
    --rollouts "$last" --rollout-actions 4096 --num-envs 64 --online-batch 8 --fragment-batch 4 >> "$out/train.log" 2>&1
fi
test -e "$out/round_${last}.pt"
evaluate "$last" after
