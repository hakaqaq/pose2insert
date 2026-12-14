"""Publish recoverable task-relative PPO rounds on the local experiment filesystem."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def verify_equal(left, right):
    """Exact checkpoint comparison, ignoring storage device."""
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            verify_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            verify_equal(a, b)
    elif torch.is_tensor(left):
        assert left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    else:
        assert left == right


def perception_digest(state):
    import hashlib
    h = hashlib.sha256()
    for name in ("encoder", "decoder"):
        for key, tensor in state[name].items():
            h.update(f"{name}.{key}:{tensor.shape}:{tensor.dtype}".encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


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
    if "adaptation" in state:
        meta = state["adaptation"]
        require(state["control_pose_source"] in ("gt", "predicted")
                and not state["privileged_actor"] and not state.get("joint_tactile")
                and state["perception_trainable"] is False and width == 18
                and state["reward_config"]["profile"] == "inserted-at-horizon"
                and state["reset_distribution"] == "original"
                and state["config"]["seed"] == meta["seed"]
                and state["config"]["rounds"] == 40
                and 30 <= number <= 40 and meta["rounds"] == number-30
                and meta["actions"] == sum(r["actions"] for r in state["summaries"][30:]),
                "frozen adaptation")
        opt = state["joint_optimizer"]
        require(all(i not in opt["state"] for i in opt["param_groups"][0]["params"]), "perception Adam")
        require(meta["perception_sha256"] == perception_digest(state), "perception tensors")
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
        if "adaptation" in state:
            for k in ("actor", "critic", "encoder", "decoder", "joint_optimizer", "value_optimizer",
                      "action_rng", "torch_rng", "cuda_rng", "numpy_rng", "next_seeds",
                      "config", "control_pose_source", "adaptation", "update_schedule"):
                verify_equal(restored[k], state[k])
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
