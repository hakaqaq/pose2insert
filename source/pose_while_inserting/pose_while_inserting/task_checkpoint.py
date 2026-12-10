"""Publish recoverable task-relative PPO rounds on the local experiment filesystem."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def validate_round(state, number):
    def require(ok, message):
        if not ok:
            raise ValueError(f"Invalid task-relative checkpoint: {message}")

    require(state["round"] == state["added_round"] == number, "progress")
    width = {"task-relative-18": 18, "precision-no-tactile-47": 47}.get(state["actor_observation_profile"])
    require(width is not None
            and state["action_profile"] == "plug-centric"
            and state["reward_config"]["profile"] in ("joint-alignment", "inserted-at-horizon"), "profiles")
    if width == 18:
        require(isinstance(state["actor_init_seed"], int), "initialization seed")
    require(state["actor"]["head.0.weight"].shape == (256, width)
            and state["critic"]["state.0.weight"].shape == (256, 49), "input layers")
    for key in ("actor", "critic", "encoder", "decoder"):
        require(state[key] and all(torch.is_tensor(t) for t in state[key].values()), key)
    summaries = state["summaries"]
    require(len(summaries) == number and (number == 0 or summaries[-1]["round"] == number)
            and sum(row["actions"] for row in summaries) == state["cumulative_actions"]
            == (summaries[-1]["cumulative_actions"] if number else 0), "action count")
    for opt_name, model_name, count in (("joint_optimizer", "actor", "joint_updates"),
                                        ("value_optimizer", "critic", "critic_updates")):
        opt = state[opt_name]
        steps = sum(s[count] for s in summaries)
        if number == 0:
            require(not opt["state"], f"{opt_name} initial moments")
        ids = opt["param_groups"][-1]["params"]
        params = state[model_name].values()
        require(len(ids) == len(state[model_name]), opt_name)
        if steps:
            for index, param in zip(ids, params):
                buffers = opt["state"][index]
                require(int(buffers["step"]) == steps and
                        all(buffers[k].shape == param.shape for k in ("exp_avg", "exp_avg_sq")), opt_name)
    n = state["num_envs"]
    require(len(state["action_rng"]) == n and set(state["next_seeds"]) == set(range(n)), "slot RNG")
    require(all(torch.is_tensor(t) and t.dtype == torch.uint8 and t.numel()
                for t in [state["torch_rng"], state["cuda_rng"], *state["action_rng"]]), "generator states")
    require(all(state[k] for k in ("numpy_rng", "config", "update_schedule", "controller_profile")), "configuration")
    require(all(isinstance(state[k], list) for k in ("resets", "finished")), "episode history")


def save_round(path, state):
    """Read back a complete file before publishing either its round name or latest link."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name)
    link = temp.with_suffix(".link")
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with temp.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        restored = torch.load(temp, map_location="cpu", weights_only=True)
        validate_round(restored, state["round"])
        if restored["cumulative_actions"] != state["cumulative_actions"]:
            raise ValueError("Round-trip action count changed")
        link.symlink_to(path.name)
        os.replace(temp, path)
        os.fsync(directory)
        os.replace(link, path.parent / "joint.pt")
        os.fsync(directory)
    finally:
        temp.unlink(missing_ok=True)
        link.unlink(missing_ok=True)
        os.close(directory)
