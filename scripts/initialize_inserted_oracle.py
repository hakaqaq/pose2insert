"""Initialize an untrained GT Actor and Critic for original near-hole insertion."""
from pathlib import Path

from isaaclab.app import AppLauncher

root = Path.home() / ".cache/pose_while_inserting/joint-ppo"
out = root / "oracle-near-hole-inserted-from-zero-v1"
template = root / "oracle-bridge-task-relative18-v1/round_00.pt"
app = AppLauncher(headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={root.parent / 'official'}").app
try:
    import numpy as np
    import torch
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.task_checkpoint import save_round

    state = torch.load(template, map_location="cpu", weights_only=True)
    assert state["round"] == state["cumulative_actions"] == 0
    assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
    assert state["actor_observation_profile"] == p.Actor.TASK_PROFILE and state["num_envs"] == 64
    cfg = p.Config(**{**state["config"], "rounds":30})
    seed = cfg.seed
    actor_seed, critic_seed = 180051, 180052
    torch.manual_seed(actor_seed)
    actor = p.Actor(cfg, True, p.Actor.TASK_PROFILE)
    torch.nn.init.orthogonal_(actor.head[-1].weight, gain=.01)
    torch.nn.init.zeros_(actor.head[-1].bias)
    torch.manual_seed(critic_seed)
    critic = p.Critic(cfg, True, True)
    torch.testing.assert_close(actor.log_std.exp(), torch.full((6,), .15))
    # Only the frozen perception tensors and the empty Adam group layouts come from the template.
    torch.manual_seed(seed)
    n = state["num_envs"]
    state.pop("initial_value_check", None)
    state.update(source=str(template), experiment=out.name, actor=actor.state_dict(), critic=critic.state_dict(),
                 actor_init_seed=actor_seed, critic_init_seed=critic_seed, config=vars(cfg),
                 reset_distribution="original", joint_tactile=False, privileged_actor=True,
                 summaries=[], resets=[], finished=[], execution=dict(online=8, fragments=4),
                 next_seeds={i:seed+i for i in range(n)}, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(), numpy_rng=np.random.default_rng(seed).bit_generator.state,
                 action_rng=[torch.Generator(device="cuda").manual_seed(seed+i).get_state() for i in range(n)],
                 reward_config={**state["reward_config"], "profile":"inserted-at-horizon"})
    out.mkdir(parents=True, exist_ok=True)
    save_round(out / "round_00.pt", state)
finally:
    app.close()
