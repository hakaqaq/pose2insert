"""Exercise the 18D save, readback and publication path without a simulator."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pose_while_inserting.task_checkpoint import save_round, validate_round


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    args = parser.parse_args()
    state = torch.load(args.initial, map_location="cpu", weights_only=True)
    assert state["round"] == 0
    for opt, model in (("joint_optimizer", "actor"), ("value_optimizer", "critic")):
        adam = state[opt]
        assert not adam["state"]
        for key, param in zip(adam["param_groups"][-1]["params"], state[model].values()):
            adam["state"][key] = dict(step=torch.tensor(1.), exp_avg=torch.zeros_like(param),
                                      exp_avg_sq=torch.zeros_like(param))
    state.update(round=1, added_round=1, cumulative_actions=4096, resets=[], finished=[],
                 summaries=[dict(round=1, actions=4096, cumulative_actions=4096, joint_updates=1, critic_updates=1)],
                 next_seeds={i: 80065+i for i in range(state["num_envs"])})
    with TemporaryDirectory(dir=args.initial.parent) as dirname:
        root = Path(dirname)
        (root / "joint.pt").symlink_to(args.initial.resolve())
        save_round(root / "round_01.pt", state)
        restored = torch.load(root / "joint.pt", map_location="cpu", weights_only=True)
        validate_round(restored, 1)
        for key in ("actor", "encoder", "decoder", "critic"):
            assert all(torch.equal(v, restored[key][k]) for k, v in state[key].items())
        try:
            save_round(root / "round_02.pt", dict(state, round=2, added_round=2))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid progress was published")
        assert (root / "joint.pt").resolve() == root / "round_01.pt"
        assert set(p.name for p in root.iterdir()) == {"joint.pt", "round_01.pt"}
        validate_round(torch.load(root / "joint.pt", map_location="cpu", weights_only=True), 1)
    print("PASS simulated round, four model readbacks, Adam state, RNG, rejected invalid round; previous link intact")


if __name__ == "__main__":
    main()
