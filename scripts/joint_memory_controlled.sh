#!/usr/bin/env bash
# After plan, in pose2insert. Only start unconsumed branches. A failure stops the queue for inspection.
set -euo pipefail
cd "$(dirname "$0")/.."
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
case ${1:-controlled} in
    controlled) experiment=controlled-training; driver=controlled ;;
    actor-lr) experiment=actor-lr; driver=actor_lr ;;
    *) exit 2 ;;
esac
root=$HOME/.cache/pose_while_inserting/joint-ppo/joint-memory-ppo-$experiment-v1
if [[ $driver == actor_lr ]]; then
    test -s "$root/preflight.json"
    test -s "$root/scope.json"
fi
exec 9>"$root/queue.lock"
flock -n 9
exec >>"$root/queue.log" 2>&1
trap 'echo "STOP $LINENO $(date -Is)"' ERR
for phase in train eval; do
    manifest=$root/manifest.json
    if [[ $driver == actor_lr ]]; then manifest=$root/scope.json; fi
    names=$(python -c 'import sys,json;print(*json.load(open(sys.argv[1]))["order" if sys.argv[2]=="train" else "evaluators"])' "$manifest" "$phase")
    for name in $names; do
        folder=$root/$name
        if [[ $phase == eval ]]; then
            if [[ $name != I && ( ! -f $folder/done.json || ! -f $folder/round_34.pt || -f $folder/stopped.log ) ]]; then
                echo "NO_FINAL $name"
                continue
            fi
            folder=$root/evaluation/$name
        fi
        log=$root/$phase-$name.log
        if [[ -e $folder || -e $log ]]; then
            echo "ALREADY_STARTED $phase $name"
            continue
        fi
        echo "START $phase $name $(date -Is)"
        python -u "scripts/joint_memory_$driver.py" "$phase" "$name" >"$log" 2>&1 &
        worker=$!
        # Bound only Kit teardown after the two successful end markers, never an active run.
        expired=0
        while kill -0 "$worker" 2>/dev/null; do
            if [[ -f $folder/done.json ]] && grep -q "^RUN_OK $name " "$log" &&
                (( $(date +%s) - $(stat -c %Y "$folder/done.json") > 120 )); then
                echo "TEARDOWN_TIMEOUT $phase $name $worker $(date -Is)"
                expired=1
                kill -TERM "$worker" 2>/dev/null || true
                sleep 5
                kill -KILL "$worker" 2>/dev/null || true
                break
            fi
            sleep 4
        done
        if ! wait "$worker"; then
            [[ $expired == 1 ]]
        fi
        test ! -f "$folder/stopped.log"
        grep "^RUN_OK $name " "$log"
        test -f "$folder/done.json"
        echo "END $phase $name $(date -Is)"
    done
done
echo "PHYSICAL_DONE $(date -Is)"
