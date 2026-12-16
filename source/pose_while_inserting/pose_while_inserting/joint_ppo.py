"""Single-environment recurrent PPO with an independent privileged value function."""

import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

from .infra_timing import region

import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul
from torch import nn
from torch.nn import functional as F

from .candidate_00015 import CandidateRenderer
from .contact_masks import RGBSupport
from .first_frame_training import as_tensor, terms
from .inhand_library import pose_errors, retrieve_top8
from .ppo_env import CACHE as JOINT_CACHE, RimResetFailure, reference_profile
from .reward_00015 import REWARD_FIELDS
from .sdf_00015 import FixtureSDF
from .sequence_capture import DIRECTORY
from .sequence_pose import BPTT, GRIP_Z, advance, load_model, memory_at


CACHE = JOINT_CACHE


@dataclass(frozen=True)
class Config:
    seed: int = 64101
    rounds: int = 5
    batch: int = 256
    minibatch: int = 64
    gamma: float = 0.99
    gae: float = 0.95
    clip: float = 0.2
    perception_lr: float = 1e-6
    actor_lr: float = 3e-4
    value_lr: float = 3e-4
    initial_log_std: float = -1.0
    pose_weight: float = 1.0
    sdf_weight: float = 0.5
    rot_weight: float = 2000.0
    grad_limit: float = 1.0
    pos_m: float = 0.1
    err_m: float = 0.03
    velocity_rad_s: float = 2.0


@dataclass(frozen=True)
class UpdateSchedule:
    actor_minibatch: int
    actor_epochs: int
    actor_lr: float
    critic_minibatch: int
    critic_epochs: int
    critic_lr: float

    @classmethod
    def from_checkpoint(cls, cfg, saved=None):
        saved = saved or {}
        if "update_schedule" in saved:
            return cls(**saved["update_schedule"])
        # Earlier checkpoints stored one shared minibatch and, for the critic study,
        # a separate critic epoch count. No network/reward profile lookup is required.
        return cls(cfg.minibatch, 1, cfg.actor_lr, cfg.minibatch,
                   saved.get("critic_epochs", 1), cfg.value_lr)

    def __post_init__(self):
        for size in (self.actor_minibatch, self.critic_minibatch):
            if size < BPTT or size % BPTT:
                raise ValueError(f"Minibatch must be a positive multiple of the {BPTT}-step fragment size")
        if min(self.actor_epochs, self.critic_epochs) < 1:
            raise ValueError("Epoch counts must be positive")
        if not all(math.isfinite(v) and v > 0 for v in (self.actor_lr, self.critic_lr)):
            raise ValueError("Learning rates must be finite and positive")


def easy_config(cfg):
    return replace(cfg, actor_lr=3e-5, initial_log_std=math.log(.05))


def optimizers(models, cfg):
    enc, dec, actor, critic = models
    joint = torch.optim.Adam([
        dict(params=[*enc.parameters(), *dec.parameters()], lr=cfg.perception_lr),
        dict(params=actor.parameters(), lr=cfg.actor_lr),
    ])
    return joint, torch.optim.Adam(critic.parameters(), lr=cfg.value_lr)


def mlp(dims, activate_last=False):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2 or activate_last:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def quat(q):
    q = F.normalize(q, dim=-1)
    return torch.where(q[:, :1] < 0, -q, q)


def norm_pose(p, scale):
    return torch.cat((p[:, :3] / scale, quat(p[:, 3:])), dim=-1)


class Actor(nn.Module):
    PLUG_PROFILE = "precision-plug-error"
    TASK_PROFILE = "task-relative-18"
    NO_TACTILE_PROFILE = "precision-no-tactile-47"

    def __init__(self, c, reference_policy=False, observation_profile="legacy"):
        super().__init__()
        self.cfg = c
        self.observation_profile = "legacy"
        self.register_buffer(
            "precision_error_scale",
            torch.tensor([c.err_m / .001] * 3 + [1.] + [1 / math.sin(math.radians(.5))] * 3),
            persistent=False,
        )
        plug_error = observation_profile == self.PLUG_PROFILE
        task_relative = observation_profile == self.TASK_PROFILE
        no_tactile = observation_profile == self.NO_TACTILE_PROFILE
        if (plug_error or task_relative or no_tactile) and not reference_policy:
            raise ValueError("This Actor profile requires bounded-reference observations")
        width = 18 if task_relative else 169 + 6 * reference_policy + 6 * plug_error
        if no_tactile:
            width = 47
        self.head = mlp([width, 256, 256, 128, 6])
        self.set_observation_profile(observation_profile)
        if plug_error or task_relative:
            from .automate_00015 import SceneConfig
            goal = SceneConfig()
            self.register_buffer("assembly_goal", torch.tensor((*goal.target_pos, *goal.target_quat)), persistent=False)
            self.register_buffer("plug_scale", torch.tensor([.00015, .00015, .00020] + [math.radians(.25)] * 3),
                                 persistent=False)
        self.log_std = nn.Parameter(torch.full((6,), c.initial_log_std))

    def set_observation_profile(self, name):
        if name not in ("legacy", "precision", self.PLUG_PROFILE, self.TASK_PROFILE, self.NO_TACTILE_PROFILE):
            raise ValueError(f"Unknown Actor geometry profile {name!r}")
        if ((name == self.PLUG_PROFILE) != (self.head[0].in_features == 181)
                or (name == self.TASK_PROFILE) != (self.head[0].in_features == 18)
                or (name == self.NO_TACTILE_PROFILE) != (self.head[0].in_features == 47)):
            raise ValueError("Actor head width and observation profile disagree")
        self.observation_profile = name

    @torch.no_grad()
    def convert_to_precision(self):
        if self.observation_profile != "legacy":
            raise ValueError("Expected legacy Actor weights")
        # z128, q7, current TCP7, goal TCP7 precede the explicit error.
        self.head[0].weight[:, 149:156].div_(self.precision_error_scale)
        self.set_observation_profile("precision")

    def geometry_input(self, low, pose):
        # 00015 CAD assembly target is identity in F. All geometry precedes normalization.
        qi = quat_conjugate(quat(pose[:, 3:]))
        goal = torch.cat((quat_apply(qi, -pose[:, :3]), qi), dim=1)
        tcp = low[:, 7:14]
        err = torch.cat((goal[:, :3] - tcp[:, :3], quat_mul(qi, quat_conjugate(quat(tcp[:, 3:])))), dim=1)
        c = self.cfg
        explicit_error = norm_pose(err, c.err_m)
        if self.observation_profile in ("precision", self.PLUG_PROFILE, self.NO_TACTILE_PROFILE):
            explicit_error = explicit_error * self.precision_error_scale
        u = torch.cat(
            (
                low[:, :7] / math.pi,
                norm_pose(tcp, c.pos_m),
                norm_pose(goal, c.pos_m),
                explicit_error,
                low[:, 15:],
                norm_pose(pose, c.pos_m),
            ),
            dim=1,
        )
        return u, goal

    def plug_error(self, tcp, pose):
        # T_goal^{-1} T_F_TCP T_TCP_P, evaluated with the pose supplied to the policy.
        tcp_q = quat(tcp[:, 3:])
        plug_p = tcp[:, :3] + quat_apply(tcp_q, pose[:, :3])
        goal_inv_q = quat_conjugate(self.assembly_goal[3:].expand_as(tcp_q).contiguous())
        delta_p = quat_apply(goal_inv_q, plug_p - self.assembly_goal[:3])
        delta_q = quat(quat_mul(goal_inv_q, quat_mul(tcp_q, quat(pose[:, 3:]))))
        v = delta_q[:, 1:]
        half_angle = torch.atan2(v.norm(dim=1, keepdim=True), delta_q[:, :1])
        rotvec = 2 * v / torch.sinc(half_angle / math.pi)
        return torch.cat((delta_p, rotvec), dim=1) / self.plug_scale

    def policy_input(self, z, low, pose, reference_error=None):
        if self.observation_profile == self.TASK_PROFILE:
            return torch.cat((self.plug_error(low[:, 7:14], pose), reference_error, low[:, 15:21]), dim=1)
        u, _ = self.geometry_input(low, pose)
        if self.observation_profile == self.NO_TACTILE_PROFILE:
            return torch.cat((u, reference_error), dim=1)
        inputs = (z, u) if reference_error is None else (z, u, reference_error)
        if self.observation_profile == self.PLUG_PROFILE:
            inputs += (self.plug_error(low[:, 7:14], pose),)
        return torch.cat(inputs, 1)

    def forward(self, z, low, pose, reference_error=None):
        return self.head(self.policy_input(z, low, pose, reference_error))

    def dist(self, mean):
        return torch.distributions.Normal(mean, self.log_std.clamp(-5.0, 1.0).exp())

    def logprob(self, mean, pre):
        jac = 2 * (math.log(2) - pre - F.softplus(-2 * pre))
        return (self.dist(mean).log_prob(pre) - jac).sum(-1)


class Critic(nn.Module):
    def __init__(self, c, reference_policy=False, enhanced=False):
        super().__init__()
        self.cfg = c
        self.enhanced = enhanced
        self.state = mlp([35 + (6 if reference_policy else 0) + (8 if enhanced else 0), 256, 128], True)
        self.geom = mlp([64, 128, 128], True)
        self.value = mlp([256, 256, 128, 1])

    def forward(self, low, dq, gt, sdf, reference_error=None, critic_context=None):
        b = torch.cat(
            (
                low[:, :7] / math.pi,
                dq / self.cfg.velocity_rad_s,
                norm_pose(low[:, 7:14], self.cfg.pos_m),
                low[:, 14:15] / 0.01,
                low[:, 15:],
                norm_pose(gt, self.cfg.pos_m),
            ),
            dim=1,
        )
        if reference_error is not None:
            b = torch.cat((b, reference_error), dim=1)
        if self.enhanced != (critic_context is not None):
            raise ValueError("Critic context/profile mismatch")
        if critic_context is not None:
            b = torch.cat((b, critic_context), dim=1)
        return self.value(
            torch.cat((self.state(b), self.geom(FixtureSDF.critic_input(sdf))), dim=1)
        ).flatten()


class Episode:
    def __init__(self, seed, capacity):
        self.seed = seed
        self.capacity = capacity + 1
        self.d = {}
        self.n = 0
        self.action_profile = "tcp-centric"
        self.transitions = []
        self.update_start = 0
        self.reward_fields = REWARD_FIELDS
        self.status = []
        self.online_pose = []
        self.forward_ms = []
        self.sense_ms = []

    def append(self, obs, extractor, background, device):
        d = self.d
        i = self.n
        with region("mask"):
            observed = extractor.extract(obs["rgb"], background, obs["valid"], obs["available"])
        low = np.r_[obs["arm_q"], obs["tcp_in_fixture"], obs["opening_m"], obs["previous_action"]]
        if i == 0:
            d["images"] = torch.empty((self.capacity, *obs["rgb"].shape), dtype=torch.uint8)
            d["low"] = torch.empty((self.capacity, 21), device=device)
            for k, v in dict(obs, observed=observed).items():
                if k not in ("rgb", "sense_ms"):
                    d[k] = np.empty((self.capacity, *np.shape(v)), np.asarray(v).dtype)
        d["images"][i] = torch.from_numpy(obs["rgb"])
        d["low"][i] = as_tensor(low, device)
        for k, v in dict(obs, observed=observed).items():
            if k in d:
                d[k][i] = v
        self.sense_ms.append(obs["sense_ms"])
        self.n += 1

    @classmethod
    def restore(cls, data, device):
        n = len(data["action"])
        ep = cls(int(data["seed"]), n)
        ep.action_profile = str(data.get("action_profile", "tcp-centric"))
        ep.d = {k: data[k] for k in ("valid", "available", "reference_m", "joint_position_m",
            "label_pose", "label_T_F_TCP", "label_sdf_m", "arm_dq", "opening_m", "observed",
            "initial_ids", "initial_mask", "initial_pose")}
        low = np.column_stack([data[k] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")])
        ep.d.update(images=torch.from_numpy(data["rgb"]), low=as_tensor(low, device))
        keys = ("action", "pre", "logp", "value", "next_value", "terminated", "truncated", "reward")
        if "first_capture_reward" in data:
            keys += ("first_capture_reward", "success_reward")
        if "dense_reward_weighted" in data:
            keys += ("dense_reward_weighted",)
        if "policy_action" in data:
            keys += ("policy_action", "executed_tcp_action", "effective_plug_action", "action_alpha", "command_lever_F")
            np.testing.assert_allclose(np.tanh(data["pre"]), data["policy_action"], atol=2e-7)
            np.testing.assert_array_equal(data["previous_action"][1:], data["executed_tcp_action"])
        arrays = {k: data[k] for k in keys}
        ep.transitions = [{k: v[t] for k, v in arrays.items()} for t in range(n)]
        ep.n = n + 1
        return ep

    def save(self, tag, row=None):
        saved_row = {} if row is None else {"episode_stats": json.dumps(row)}
        if self.n == 0:
            np.savez_compressed(CACHE / f"{tag}_{self.seed}.npz", seed=self.seed, reason=self.reason, action_profile=self.action_profile,
                                reset_error=self.reset_error, **({"control_pose_source": self.control_pose_source} if hasattr(self,"control_pose_source") else {}), **saved_row)
            return
        d = self.d
        fields = {
            k: v[: self.n]
            for k, v in d.items()
            if k not in ("images", "low") and not k.startswith("initial_")
        }
        fields.update({k: v for k, v in d.items() if k.startswith("initial_")})
        tr = self.transitions
        if hasattr(self, "control_pose_source"):
            fields.update(control_pose_source=self.control_pose_source,
                          frame_control_pose_source=np.array([self.control_pose_source if i < len(tr) else "unused"
                                                              for i in range(self.n)]),
                          pose_candidate=np.array(self.pose_candidates),
                          actor_input=np.array([x["actor_input"] for x in tr]).reshape(-1, 18))
        if hasattr(self, "reject_at"):
            rejected = np.arange(self.n) == self.reject_at
            raw = list(self.status)
            if self.reject_at >= 0:
                raw[self.reject_at] = self.rejected_status
            fields.update(proposal_status=raw, prior_recheck=self.prior_recheck[:self.n],
                          rejected=rejected, rejection_count=rejected.cumsum(), reject_at=self.reject_at,
                          reject_near_once=True)
        if hasattr(self, "relocalization"):
            raw = list(self.status)
            if self.relocalization:
                raw[self.relocalization["index"]] = self.relocalization["status"]
            fields.update(proposal_status=raw, relocalization=json.dumps(self.relocalization))
        if hasattr(self, "pose_update_mode"):
            fields.setdefault("proposal_status", self.status)
            fields.update(pose_update_mode=self.pose_update_mode, pose_source=self.pose_source,
                          decoder_calls=self.decoder_calls)
        fields["action_profile"] = self.action_profile
        if tr and "policy_action" in tr[0]:
            for k in ("policy_action","executed_tcp_action","effective_plug_action","command_lever_F","action_alpha","tcp_target_F"):
                fields[k] = np.asarray([row[k] for row in tr])
        if tr and "teacher_z" in tr[0]:
            fields["frozen_z"] = np.stack([x["teacher_z"] for x in tr])
        for k in (
            "action",
            "pre",
            "logp",
            "value",
            "next_value",
            "reward",
            *self.reward_fields,
            "terminated",
            "truncated",
            "lip_N",
            "net_N",
            "hand_N",
            "substeps",
        ):
            fields[k] = np.asarray([x[k] for x in tr])
        fields.update(
            rgb=d["images"][: self.n].numpy(),
            seed=self.seed,
            online_pose=self.online_pose,
            pose_status=self.status,
            forward_ms=self.forward_ms,
            sense_ms=self.sense_ms,
            reason=self.reason,
            init_id=self.init_id,
        )
        if hasattr(self, "reset_boundary"):
            fields["reset_boundary"] = json.dumps(self.reset_boundary)
        fields.update(getattr(self, "terminal_contact", {}))
        np.savez_compressed(CACHE / f"{tag}_{self.seed}.npz", **fields, **saved_row)


def critic_fields(d):
    keys = ("arm_dq", "label_pose", "label_sdf_m")
    return (*keys, *(k for k in ("reference_error", "critic_context") if k in d))


def value_at(critic, d, t):
    dev = d["low"].device
    return critic(
        d["low"][t : t + 1],
        *(as_tensor(d[k][t : t + 1], dev) for k in critic_fields(d)),
    )


def csvout(name, rows):
    if rows:
        dest = CACHE / name
        tmp = dest.with_suffix(".tmp.csv")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(dest)


def alignment_action(tcp, inhand):
    """Bounded diagnostic servo in F; target plug and fixture frames coincide."""
    from isaaclab.utils.math import quat_box_minus, quat_from_angle_axis
    from .sequence_capture import ACTION_M, ACTION_RAD
    tcp_q = quat(tcp[:,3:])
    arm_to_plug = quat_apply(tcp_q, inhand[:,:3])
    plug_p = tcp[:,:3] + arm_to_plug
    plug_q = quat(quat_mul(tcp_q, quat(inhand[:,3:])))
    identity = torch.zeros_like(plug_q)
    identity[:,0] = 1
    rotation_error = quat_box_minus(identity, plug_q)
    def bounded(vector, limit):
        return vector / (vector.norm(dim=1,keepdim=True)/limit).clamp_min(1.)
    rotation = bounded(.35 * rotation_error, math.radians(.12))
    theta = rotation.norm(dim=1)
    dq = quat_from_angle_axis(theta, rotation / theta[:,None].clamp_min(1e-12))
    dp = -.35 * plug_p
    aligned = (plug_p[:,:2].norm(dim=1)<.00015) & (rotation_error.norm(dim=1)<math.radians(.25))
    dp[:,2] = torch.where(aligned, dp[:,2].clamp(-.00008,.00008), 0.)
    dp = bounded(dp,.00010)
    # Rotate about the estimated CAD origin; the real actuator commands the TCP.
    translation = bounded(dp + arm_to_plug - quat_apply(dq,arm_to_plug), ACTION_M)
    return torch.cat((translation/ACTION_M, rotation/ACTION_RAD),dim=1)


def alignment_command(tcp, pose, base_p, base_q):
    """Invert the executed reference update for the diagnostic servo target."""
    from isaaclab.utils.math import quat_box_minus, quat_box_plus
    from .sequence_capture import ACTION_M, ACTION_RAD
    nominal = alignment_action(tcp, pose)
    goal_p = tcp[:, :3] + ACTION_M * nominal[:, :3]
    goal_q = quat_box_plus(tcp[:, 3:], ACTION_RAD * nominal[:, 3:])
    return torch.cat(((goal_p - base_p) / ACTION_M, quat_box_minus(goal_q, base_q) / ACTION_RAD), 1).clamp(-1, 1)


NEAR_FAILURE = "illegal_update: indentation beyond near plane"


def accept_tracking_update(renderer, obs, prior, proposal, status, *, enabled, used):
    """One episode-wide exception, after advance has already consumed the current observation."""
    if (not enabled or used or status != NEAR_FAILURE or prior is None or proposal is None
            or not obs["available"].all() or not torch.isfinite(proposal).all() or not torch.isfinite(prior).all()):
        return proposal, status, "not_checked"
    check = renderer.render_contact(prior[0].cpu().double().numpy(), obs["joint_position_m"],
                                    obs["reference_m"], obs["valid"])
    if not check["candidate_valid"]:
        return proposal, status, check["reason"]
    return prior, "ok", "ok"


def relocalize_once(renderer, library, frame, prior, proposal, status, event, tick, *, t, ended, batched=True):
    """One attempt per episode. No access to GT, first-frame records, Encoder cache or control state."""
    prior_failure = "illegal_prior: indentation beyond near plane"
    if (t <= 0 or ended or event or status not in (prior_failure, NEAR_FAILURE)
            or prior is None or not torch.isfinite(prior).all()
            or (status == NEAR_FAILURE and proposal is None)
            or (proposal is not None and not torch.isfinite(proposal).all())):
        return proposal, status
    valid, available, observed = frame["valid"], frame["available"], frame["observed"]
    joints, ref = frame["joint_position_m"], frame["reference_m"]
    if (not available.all() or not valid.any(axis=(1, 2)).all() or not (observed & valid).any()
            or not np.isfinite(ref[valid]).all() or not np.isfinite(joints).all()
            or not np.isfinite(frame["opening_m"]).all() or not np.isfinite(frame["rgb"]).all()
            or not torch.isfinite(frame["low"]).all()):
        return proposal, status

    event.update(index=t, status=status, physics_before=int(tick()), prior=prior[0].tolist(),
                 proposal=None if proposal is None else proposal[0].tolist(), accepted=False)
    start = perf_counter()
    r = retrieve_top8(renderer, library, observed, joints, ref, valid, available, batched=batched)
    event.update(retrieve_ms=1000 * (perf_counter() - start), library_legal=r["geometry_valid_count"],
                 rankable=r["rankable_count"], ids=r["index"].tolist())
    usable = np.flatnonzero(r["candidate_valid"] & np.isfinite(r["cost"]))
    if not len(usable) or not r["contact_evidence"].any() or not r["available"].all():
        event["failure"] = "no legal scored candidate or insufficient observation"
    else:
        k = usable[np.argmin(r["cost"][usable])]
        selected = as_tensor(r["pose"][k:k+1], prior.device)
        check = renderer.render_contact(selected[0].cpu().double().numpy(), joints, ref, valid)
        event.update(cad_id=int(r["index"][k]), score=float(r["cost"][k]), selected=selected[0].tolist())
        if check["candidate_valid"]:
            event["accepted"] = True
            proposal, status = selected, "ok"
        else:
            event["failure"] = check["reason"]
    event.update(total_ms=1000 * (perf_counter() - start), physics_after=int(tick()))
    assert event["physics_before"] == event["physics_after"] == int(frame["physics_step"])
    return proposal, status


@torch.no_grad()
def collect(env, models, renderer, library, extractor, bg, seed, limit, deterministic, *, initial_only=False, batched_retrieval=True, reserve_action=None, policy_boundary=None, stage=None, pose_ablation=None, control_pose_source=None, frozen_control=None, reject_near_once=False, relocalize_near_once=False, pose_update_mode=None, fixed_prior=None, h5_readout=None, memory_readout=None, memory_rollout=False):
    from .ws_observation import UnloadedReferenceError
    if control_pose_source is not None and not (
            deterministic and pose_ablation in ("privileged_actor", "joint_tactile", "frozen_adaptation") and not policy_boundary
            and not reserve_action and control_pose_source in ("gt", "predicted", "fixed_prior", "gt_initial_hold")):
        raise ValueError("Explicit pose source requires frozen privileged policy evaluation")
    if frozen_control:
        assert policy_boundary and not deterministic and not pose_ablation and control_pose_source is None
        control_pose_source = frozen_control
    if memory_rollout:
        if (deterministic or pose_update_mode != "memory_history" or control_pose_source
                or pose_ablation or reserve_action or reject_near_once
                or (policy_boundary and not hasattr(memory_readout, "rebuild"))
                or not env.inserted_at_horizon or env.oracle_control or not env.success_terminal
                or env.action_profile != "plug-centric" or models[2].observation_profile != Actor.TASK_PROFILE):
            raise ValueError("Expected a stochastic 18D history rollout")
        control_pose_source = "predicted"
    gt_initial = pose_update_mode == "gt_initial_hold"
    if gt_initial != (control_pose_source == "gt_initial_hold"):
        raise ValueError("Expected matching GT initialization mode")
    h5 = pose_update_mode == "h5_initial_hold"
    if h5 != (h5_readout is not None) or (h5 and (control_pose_source != "predicted" or relocalize_near_once or initial_only)):
        raise ValueError("H5 requires a frozen, full predicted evaluation without recovery")
    memory_mode = pose_update_mode in ("memory_hold", "memory_single", "memory_history")
    if memory_mode != (memory_readout is not None) or (memory_mode and (
            control_pose_source != "predicted" or initial_only or relocalize_near_once
            or memory_readout.mode != pose_update_mode)):
        raise ValueError("Memory residuals require explicit frozen predicted evaluation")
    fixed = pose_update_mode == "fixed_prior" or gt_initial or h5
    hold = pose_update_mode in ("hold", "tactile_initial_hold")
    if ((pose_update_mode in ("fixed_prior", "h5_initial_hold")) != (fixed_prior is not None)
            or (fixed_prior is not None) != (control_pose_source == "fixed_prior" or h5)):
        raise ValueError("Fixed evaluation requires a locked pose and explicit source")
    privileged = control_pose_source == 'gt' or (pose_ablation == 'privileged_actor' and not control_pose_source)
    if pose_ablation and not privileged and (not deterministic or policy_boundary or reserve_action):
        raise ValueError("Pose ablation is evaluation-only")
    wall_start = perf_counter()
    enc, dec, actor, critic = models
    enc.eval()
    dec.eval()
    device = env.robot.device
    if stage:
        stage("reset")
    e = Episode(seed, limit)
    if control_pose_source:
        e.control_pose_source = control_pose_source
        e.pose_candidates = []
    if pose_update_mode:
        if (not memory_mode and pose_update_mode not in ("tracking", "hold", "fixed_prior", "tactile_initial_hold", "gt_initial_hold", "h5_initial_hold")
                or (pose_update_mode == "hold" and not relocalize_near_once)
                or (pose_update_mode in ("fixed_prior", "tactile_initial_hold", "gt_initial_hold") and relocalize_near_once)):
            raise ValueError("Incompatible evaluation pose update and recovery modes")
        e.pose_update_mode = pose_update_mode
        e.pose_source, e.decoder_calls = [], []
    if (relocalize_near_once or pose_update_mode) and not memory_rollout:
        if not (deterministic and control_pose_source in ("predicted", "fixed_prior", "gt_initial_hold") and pose_ablation == "privileged_actor"
                and not reject_near_once and env.inserted_at_horizon and not env.oracle_control):
            raise ValueError("Relocalization requires frozen predicted source evaluation")
        if relocalize_near_once:
            e.relocalization = {}
    if reject_near_once:
        if not (deterministic and control_pose_source == "predicted" and pose_ablation == "privileged_actor"
                and not getattr(env, "oracle_control", None)):
            raise ValueError("Single rejection is restricted to frozen predicted evaluation")
        e.reject_at = -1
        e.prior_recheck = ["not_checked"] * e.capacity
    manual_tcp = (deterministic and getattr(env, "oracle_control", None)) or pose_ablation in ("servo_pred", "servo_gt")
    e.action_profile = "tcp-centric" if manual_tcp else env.action_profile
    e.execution_mode = env.execution_mode
    e.success_terminal = env.success_terminal
    e.reward_fields = (*REWARD_FIELDS, *env.reward.extra_fields)
    e.difficulty = "near_hole" if env.near_hole else "rim_contact"
    try:
        with region("reset"):
            obs = env.reset(seed)
    except (RimResetFailure, UnloadedReferenceError) as exc:
        if isinstance(exc, UnloadedReferenceError) and not env.fast_reset:
            raise
        e.reason, e.reset_error = "reset_failed", str(exc)
        e.init_id, e.first_precise_s = -1, None
        e.wall_s = perf_counter() - wall_start
        d, ax, lat, ang = env.distance()
        e.start_distance = e.end_distance = d
        e.final_info = dict(axial_mm=ax * 1000, lateral_mm=lat * 1000, angle_deg=math.degrees(ang))
        print("RESET_FAILED", seed, str(exc), flush=True)
        return e
    if env.near_hole:
        e.difficulty = env.reset_source
        e.reset_boundary = env.boundary
    e.start_distance = env.last_distance
    features = {}
    # Take one copy at legal handoff, never from a later observation.
    if gt_initial:
        pose = as_tensor(obs["label_pose"], device).reshape(1, 7).clone()
    else:
        pose = as_tensor([fixed_prior], device) if fixed else None
    e.init_id = -1
    for t in range(limit + 1):
        if stage:
            stage("init" if t==0 else ("full" if t+1>=enc.cfg.history else "short"))
        tic = perf_counter()
        e.append(obs, extractor, bg, device)
        d = e.d
        if env.success_terminal and t and e.transitions[-1]["terminated"]:
            # Snapshot the terminating substep, including RGB. No subsequent Actor call or bootstrap.
            e.status.append("terminal")
            if pose_update_mode:
                e.pose_source.append("unused")
                e.decoder_calls.append(0)
            e.online_pose.append(np.full(7, np.nan) if control_pose_source else d["label_pose"][t].copy())
            if control_pose_source:
                e.pose_candidates.append(np.full(7, np.nan))
            e.forward_ms.append(e.sense_ms[-1])
            e.transitions[-1]["next_value"] = 0.
            break
        if t == 0 and not memory_mode and not fixed and not privileged and (not control_pose_source or d["available"][t].all()):
            with region("retrieve"):
                r = retrieve_top8(
                    renderer,
                    library,
                    d["observed"][0],
                    obs["joint_position_m"],
                    obs["reference_m"],
                    obs["valid"],
                    obs["available"], batched=batched_retrieval,
                )
            if getattr(env, "grasp_x_offset_mm", None) is not None:
                d["initial_cost"] = r["cost"]
            d.update(
                initial_ids=r["index"], initial_mask=r["candidate_mask"], initial_pose=library[r["index"]]
            )
        detail = {}
        prior = pose
        if privileged:
            pose = as_tensor(d["label_pose"][t:t+1], device)
            status = 'ok' if d['available'][t].all() else 'missing_image'
            if not torch.isfinite(pose).all():
                status = 'invalid_sim_pose'
            if status == 'ok':
                detail['memory'] = memory_at(enc, d, t, enc.cfg.history, features)
        else:
            sensor_data = d
            if control_pose_source in ("predicted", "fixed_prior", "gt_initial_hold"):
                sensor_data = {k: d[k] for k in ("images", "low", "available", "opening_m", "observed", "valid",
                                                   "joint_position_m", "reference_m", "initial_ids", "initial_pose",
                                                   "initial_mask") if k in d}
            if h5 and t == 0 and d["available"][0].all():
                pose, e.h5_um, issue = h5_readout(sensor_data, pose)
            else:
                issue = None
            if memory_mode:
                pose, status = memory_readout(sensor_data, t)
            elif issue:
                status = issue
            else:
                pose, status = advance(renderer, enc, dec, sensor_data, t, pose, features, enc.cfg.history,
                                       details=detail, hold=hold, fixed=fixed)
        if control_pose_source:
            proposal = None if fixed or (hold and t) else pose
            e.pose_candidates.append(proposal[0].cpu().numpy().copy() if proposal is not None else np.full(7, np.nan))
        if pose_update_mode:
            e.decoder_calls.append(detail.get("decoder_calls", 0))
            source = pose_update_mode if fixed or memory_mode else ("initialization" if t == 0 else ("hold" if hold else "decoder_update"))
        if status in ("illegal_prior", "illegal_update"):
            failed = prior if status == "illegal_prior" else pose
            status += (
                ": "
                + renderer.render_contact(
                    failed[0].cpu().double().numpy(),
                    obs["joint_position_m"],
                    obs["reference_m"],
                    obs["valid"],
                )["reason"]
            )
        if relocalize_near_once and status != "ok" and not e.relocalization:
            fields = {k: obs[k] for k in ("available", "valid", "reference_m", "joint_position_m",
                                          "opening_m", "rgb", "physics_step")}
            fields.update(observed=d["observed"][t], low=d["low"][t])
            ended = t >= limit or (t > 0 and (e.transitions[-1]["terminated"] or e.transitions[-1]["truncated"]))
            pose, status = relocalize_once(renderer, library, fields, prior, pose, status, e.relocalization,
                                           lambda: env.ctx.current_time_step_index, t=t, ended=ended,
                                           batched=batched_retrieval)
            if e.relocalization:
                print("TRACKING_RELOCALIZE", seed, json.dumps(e.relocalization), flush=True)
                source = "relocalization"
        if pose_update_mode:
            e.pose_source.append(source if status == "ok" else "unused")
        if reject_near_once:
            # pose_candidates already holds the unmodified output. Only the accepted pose
            # goes to the Actor, lever calculation and the next advance() call.
            proposed_status = status
            fields = {k: obs[k] for k in ("available", "joint_position_m", "reference_m", "valid")}
            pose, status, check = accept_tracking_update(
                renderer, fields, prior, pose, proposed_status, enabled=True, used=e.reject_at >= 0)
            e.prior_recheck[t] = check
            if check == "ok":
                e.reject_at = t
                e.rejected_status = proposed_status
                print("TRACKING_REJECT", seed, t, obs["physics_step"], proposed_status, flush=True)
        e.status.append(status)
        e.online_pose.append(pose[0].cpu().numpy().copy() if status == "ok" else np.full(7, np.nan))
        if t == 0:
            e.init_id = detail.get("id", -1)
        if initial_only:
            return e
        def sample_action():
            low = d["low"][t:t+1]
            control_pose = (as_tensor(d["label_pose"][t:t+1], device)
                            if pose_ablation in ("actor_gt", "servo_gt") else pose)
            if deterministic and getattr(env, "oracle_control", None):
                command = np.zeros(6, np.float32)
                if env.oracle_control == "align":
                    tcp = low[:,7:14]
                    base = env.carried_reference(tcp[:, :3], tcp[:, 3:])
                    command = alignment_command(tcp, control_pose, *base)[0].cpu().numpy()
                elif env.oracle_control in ("axial", "retreat"):
                    command[2] = -.10 if env.oracle_control == "axial" else .10
                return (torch.full_like(control_pose[:,:6], float("nan")), command, float("nan"),
                        {"teacher_z": detail["memory"][0,-1].detach().cpu().numpy().copy()}
                        if env.oracle_control == "align" and privileged else {})
            if pose_ablation in ("servo_pred", "servo_gt"):
                command = alignment_action(low[:,7:14], control_pose)[0].cpu().numpy()
                # A deterministic servo has no Gaussian action or behavior likelihood.
                return torch.full_like(control_pose[:, :6], float("nan")), command, float("nan"), {}
            with region("actor"):
                extra = (as_tensor(d["reference_error"][t:t+1], device),) if "reference_error" in d else ()
                if control_pose_source:
                    inputs = actor.policy_input(None, low, control_pose, *extra)
                    mean = actor.head(inputs)
                else:
                    mean = actor(detail["memory"][:, -1], low, control_pose, *extra)
            if deterministic:
                pre = mean
            elif hasattr(env, "action_rng"):
                noise = torch.randn(mean.shape, device=mean.device, generator=env.action_rng)
                pre = mean + actor.dist(mean).scale * noise
            else:
                pre = actor.dist(mean).sample()
            action = pre.tanh()[0].cpu().numpy()
            logp = actor.logprob(mean, pre).item()
            behavior = {}
            if env.reset_distribution in ('mixed', 'success_neighborhood') or env.success_terminal:
                behavior = dict(old_mean=mean[0].detach().cpu().numpy().copy(),
                                old_log_std=actor.dist(mean).scale[0].log().detach().cpu().numpy().copy())
            if control_pose_source:
                behavior["actor_input"] = inputs[0].cpu().numpy().copy()
            if not deterministic and (frozen_control or not privileged) and actor.observation_profile == Actor.TASK_PROFILE:
                behavior["behavior_pose"] = control_pose[0].detach().cpu().numpy().copy()
            if privileged and not deterministic and not frozen_control:
                behavior['frozen_z'] = detail['memory'][0,-1].detach().clone()
            if env.action_profile == "plug-centric":
                from .plug_action import plug_to_tcp
                _, base_q = env.carried_reference(low[:, 7:10], low[:, 10:14])
                lever = quat_apply(base_q, control_pose[:, :3])[0].cpu().numpy().copy()
                tcp_action, alpha = plug_to_tcp(action, lever)
                behavior.update(policy_action=action, executed_tcp_action=tcp_action,
                                effective_plug_action=alpha*action, action_alpha=alpha, command_lever_F=lever)
                return pre, tcp_action, logp, behavior
            return pre, action, logp, behavior

        if t == 0 and pose_update_mode:
            e.localization_ms = (perf_counter() - tic) * 1000
        if status == "ok" and policy_boundary is None:
            pre, action, logp, behavior = sample_action()
        elapsed = (perf_counter() - tic) * 1000
        e.forward_ms.append(elapsed + e.sense_ms[-1])
        v = value_at(critic, d, t).item()
        if t:
            prev = e.transitions[-1]
            prev["next_value"] = v
            if status != "ok" and not prev["terminated"]:
                prev.update(terminated=True, truncated=False)
                if env.success_terminal:
                    prev["next_value"] = 0.
                e.reason = status
            if prev["terminated"] or prev["truncated"]:
                break
        elif status != "ok":
            e.reason = status
            e.final_info = dict(
                zip(
                    ("axial_mm", "lateral_mm", "angle_deg"),
                    (env.distance()[1] * 1000, env.distance()[2] * 1000, math.degrees(env.distance()[3])),
                )
            )
            break
        if policy_boundary is not None:
            changed = policy_boundary(e, t)
            if memory_rollout and changed == "batch_cut":
                # End the budget before drawing another action. Keep the pre-update bootstrap.
                e.transitions[-1]["truncated"] = True
                e.reason = "batch_cut"
                break
            if changed and memory_rollout:
                pose, status = memory_readout.rebuild(sensor_data, t)
                e.status[t] = status
                e.pose_candidates[t] = pose[0].detach().cpu().numpy().copy()
                if status != "ok":
                    e.reason = status
                    e.online_pose[t] = np.full(7, np.nan)
                    e.pose_source[t] = "unused"
                    break
                e.online_pose[t] = e.pose_candidates[t].copy()
                v = value_at(critic, d, t).item()
            elif changed and (privileged or frozen_control):
                v = value_at(critic, d, t).item()
            elif changed:
                if stage:
                    stage("rebuild")
                # The optimizer changed both encoder and tracker. Rebuild from this
                # physical reset with the recorded actions, including the boundary frame.
                pose, features, detail = None, {}, {}
                for j in range(t + 1):
                    pose, status = advance(
                        renderer,
                        enc,
                        dec,
                        d,
                        j,
                        pose,
                        features,
                        enc.cfg.history,
                        details=detail if j == t else None,
                    )
                    if status != "ok":
                        break
                if status != "ok":
                    e.reason = status
                    e.status[t] = status
                    e.online_pose[t] = np.full(7, np.nan)
                    break
                e.online_pose[t] = pose[0].detach().cpu().numpy().copy()
                v = value_at(critic, d, t).item()
            if stage:
                stage("full" if t+1>=enc.cfg.history else "short")
            pre, action, logp, behavior = sample_action()
        if reserve_action is not None and not reserve_action(t):
            # The next observation and its privileged bootstrap were just computed.
            e.transitions[-1]["truncated"] = True
            e.reason = "batch_cut"
            break
        obs, reward, term, trunc, info = env.step(action)
        if "policy_action" in behavior:
            behavior["tcp_target_F"] = torch.cat(env.desired, 1)[0].cpu().numpy().copy()
            np.testing.assert_array_equal(obs["previous_action"], behavior["executed_tcp_action"])
        trunc = bool(not term and (trunc or t + 1 == limit))
        e.reason = info["reason"] or ("batch_cut" if trunc else "")
        e.final_info = info
        e.transitions.append(
            dict(
                action=action.copy(),
                pre=pre[0].cpu().numpy(),
                logp=logp, **behavior,
                value=v,
                reward=reward,
                terminated=term,
                truncated=trunc,
                **{k: info[k] for k in ("lip_N", "net_N", "hand_N", "substeps", *e.reward_fields)},
            )
        )
    if deterministic and env.stabilized:
        loads, points, _ = env.contacts()
        e.terminal_contact = {
            "terminal_finger_normal_N": np.array(loads),
            "terminal_left_points_m": points[0].cpu().numpy(),
            "terminal_right_points_m": points[1].cpu().numpy(),
        }
    e.first_precise_s = ((env.first_precise_step - env.start_physics_step) * env.ctx.get_physics_dt()
                         if env.first_precise_step is not None else None)
    e.force_stats = dict(env.force_stats) if env.log_force_only else {}
    e.end_distance = env.last_distance
    e.wall_s = perf_counter() - wall_start
    print(
        "EPISODE",
        seed,
        len(e.transitions),
        e.reason,
        "max_N",
        max((x["lip_N"] for x in e.transitions), default=0),
        flush=True,
    )
    return e


def gae(episodes, c):
    raw = []
    differences = []
    hybrid = "first_capture_reward" in episodes[0].transitions[0]
    for e in episodes:
        adv = adv_without_events = alignment_credit = 0.0
        for r in reversed(e.transitions[e.update_start:]):
            boot = not r["terminated"]
            trace = boot and not r["truncated"]
            delta = r["reward"] + c.gamma * boot * r["next_value"] - r["value"]
            adv = delta + c.gamma * c.gae * trace * adv
            r.update(adv=adv, ret=adv + r["value"])
            raw.append(adv)
            if "first_joint_alignment_reward" in r:
                alignment_credit = r["first_joint_alignment_reward"] + c.gamma*c.gae*trace*alignment_credit
                r["alignment_credit"] = alignment_credit
            if hybrid:
                # Same old values, bootstrap and trace masks; this branch is only for logging.
                dense_delta = delta - (r["first_capture_reward"] + r["success_reward"] + r.get("first_joint_alignment_reward", 0.))
                adv_without_events = dense_delta + c.gamma * c.gae * trace * adv_without_events
                differences.append(adv - adv_without_events)
    mean, std = np.mean(raw), np.std(raw)
    for e in episodes:
        for r in e.transitions[e.update_start:]:
            r["adv"] = (r["adv"] - mean) / max(std, 1e-8)
    alignment = {}
    if "first_joint_alignment_reward" in episodes[0].transitions[-1]:
        records = [r for e in episodes for r in e.transitions[e.update_start:]]
        credit = np.array([r["alignment_credit"] for r in records])
        minus = np.array([r["ret"] - r["value"] for r in records]) - credit
        for r, v in zip(records, (minus-minus.mean())/max(minus.std(), 1e-8)):
            r["adv_without_alignment"] = v
        alignment = dict(alignment_events=sum(r["first_joint_alignment_reward"] for r in records),
                         alignment_credit_rms=float(np.sqrt(np.mean(credit**2))),
                         alignment_credit_max=float(credit.max()), alignment_credit_positive=int((credit>0).sum()))
    if hybrid:
        return dict(**alignment, event_adv_rms=float(np.sqrt(np.mean(np.square(differences)))),
                    event_adv_max_abs=float(np.max(np.abs(differences))), raw_adv_mean=float(mean), raw_adv_std=float(std),
                    raw_adv_p05_p50_p95=np.percentile(raw, [5, 50, 95]).tolist())
    return {}


def module_vector(module):
    return torch.cat([p.detach().flatten() for p in module.parameters()])


def ppo_loss(actor, z, low, pose, pre, transition, clip, distribution_stats=None):
    extra = (transition["reference_error"],) if "reference_error" in transition else ()
    # The frozen controller already verified each saved input against behavior_pose.
    mean = actor.head(transition["actor_input"]) if "actor_input" in transition else actor(z, low, pose, *extra)
    old, adv = transition["logp"], transition["adv"]
    ratio = (actor.logprob(mean, pre) - old).exp()
    if distribution_stats is not None:
        with torch.no_grad():
            new = actor.dist(mean.detach())
            old_dist = torch.distributions.Normal(as_tensor(transition['old_mean'], mean.device),
                                                  as_tensor(transition['old_log_std'], mean.device).exp())
            kl = torch.distributions.kl_divergence(old_dist, new).sum(-1)
            distribution_stats.extend(torch.cat((kl[:,None], ratio.reshape(-1,1), new.scale), dim=1).tolist())
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean(), ratio


def grad_norm(loss, module):
    g = torch.autograd.grad(loss, tuple(module.parameters()), retain_graph=True, allow_unused=True)
    return math.sqrt(sum(x.detach().square().sum().item() for x in g if x is not None))


@torch.no_grad()
def value_fit(critic, episodes):
    old_values, targets, new_values = [], [], []
    for e in episodes:
        start = e.update_start
        rows, d = e.transitions[start:], e.d
        old_values.extend(r["value"] for r in rows)
        targets.extend(r["ret"] for r in rows)
        n = len(rows)
        dev = d["low"].device
        values = critic(d["low"][start:start+n], *(as_tensor(d[k][start:start+n], dev) for k in critic_fields(d)))
        new_values.extend(values.cpu().tolist())
    target = np.asarray(targets, dtype=np.float64)
    target_var = target.var()
    fit = dict(old_value_mean=np.mean(old_values), old_value_std=np.std(old_values),
               value_target_mean=target.mean(), value_target_std=target.std())
    for name, values in (("before", old_values), ("after", new_values)):
        fit["value_variance_" + name] = np.var(values)
        fit["target_variance"] = target_var
        residual = target - values
        fit["critic_mse_" + name] = np.mean(residual ** 2)
        fit["critic_ev_" + name] = 1 - residual.var() / target_var if target_var > 1e-12 else None
    return fit


@torch.no_grad()
def prefix_states(group, renderer, enc, dec):
    starts = {}
    for episode, start, _ in group:
        starts.setdefault(episode, set()).add(start)
    states = {}
    for episode, times in starts.items():
        pose, status, features = None, "ok", {}
        last = max(times)
        for t in range(last+1):
            if t in times:
                states[episode,t] = (pose,status)
            if t != last and status == "ok":
                pose,status = advance(renderer,enc,dec,episode.d,t,pose,features,enc.cfg.history)
    return states


@torch.no_grad()
def check_terminal_rollout(episodes, actor, critic, c, first):
    """Replay each new state/action pair before updating, including the cut bootstrap."""
    errors, targets, raw, normalized, ticks, scores = [], [], [], [], [], []
    nterm = ncut = 0
    for e in episodes:
        d, start = e.d, e.update_start
        tr = e.transitions[start:]
        stop = len(e.transitions)
        dev = d["low"].device
        def array(key):
            return as_tensor(np.stack([r[key] for r in tr]), dev)
        def value(a, b):
            return critic(d["low"][a:b], *(as_tensor(d[k][a:b], dev) for k in critic_fields(d)))
        if "behavior_pose" in tr[0]:
            # The 18D Actor only consumes the supplied pose, low and reference state.
            z = None
            pose = array("behavior_pose")
        else:
            z = torch.stack([r["frozen_z"] for r in tr])
            pose = as_tensor(d["label_pose"][start:stop], dev)
        ref = as_tensor(d["reference_error"][start:stop], dev)
        if "actor_input" in tr[0]:
            # Use the same one-state SO(3) kernel as online. Batched float32
            # quaternion cancellation is visible after the 0.25 degree normalization.
            inputs = array("actor_input")
            rebuilt = torch.cat([actor.policy_input(None, d["low"][start+i:start+i+1],
                                 pose[i:i+1], ref[i:i+1]) for i in range(len(tr))])
            torch.testing.assert_close(rebuilt, inputs, atol=0., rtol=0.)
            np.testing.assert_array_equal(pose.cpu().numpy(), np.asarray(e.online_pose[start:stop]))
            mean = actor.head(inputs)
            torch.testing.assert_close(mean, array("old_mean"), atol=2e-5, rtol=1e-5)
        else:
            mean = actor(z, d["low"][start:stop], pose, ref)
        logp = actor.logprob(mean, array("pre"))
        errors.append(float((logp-array("logp")).abs().max()))
        torch.testing.assert_close(array("pre").tanh(), array("policy_action" if "policy_action" in tr[0] else "action"))
        if "executed_tcp_action" in tr[0]:
            torch.testing.assert_close(array("executed_tcp_action"), array("action"), atol=0., rtol=0.)
        np.testing.assert_array_equal(d["previous_action"][start+1:stop+1], array("action").cpu().numpy())
        np.testing.assert_array_equal(np.diff(d["physics_step"][start:stop+1]), [r["substeps"] for r in tr])
        torch.testing.assert_close(value(start,stop), array("value"), rtol=1e-4, atol=2e-5)
        if tr[-1]["terminated"]:
            assert not tr[-1]["truncated"] and tr[-1]["next_value"] == 0
            nterm += 1
        elif tr[-1]["truncated"]:
            torch.testing.assert_close(value(stop,stop+1), array("next_value")[-1:], rtol=1e-4, atol=2e-5)
            ncut += 1
        targets.extend(r["ret"] for r in tr)
        ticks.extend(d["settled_ticks"][start:stop])
        scores.extend(r["previous_score"] for r in tr)
        if first:
            g = tr[-1]["next_value"]
            for r in reversed(tr):
                tail = r["next_value"] if r["truncated"] else g
                g = r["reward"] + (0 if r["terminated"] else c.gamma*((1-c.gae)*r["next_value"] + c.gae*tail))
                np.testing.assert_allclose(g, r["ret"], atol=1e-7)
                raw.append(g-r["value"])
                normalized.append(r["adv"])
    assert max(errors) < .001
    if first:
        a = np.array(raw)
        np.testing.assert_allclose((a-a.mean())/max(a.std(),1e-8), normalized, atol=1e-6)
    ret, score = np.asarray(targets), np.asarray(scores)
    def group_stats(mask):
        return [int(mask.sum()), float(ret[mask].mean()) if mask.any() else None]
    return dict(full_replay_n=len(ret), full_max_logp_error=max(errors), terminals_checked=nterm,
                truncations_checked=ncut, return_by_settled=[group_stats(np.array(ticks)==0), group_stats(np.array(ticks)>0)],
                score_median=float(np.median(score)),
                return_by_score=[group_stats(score<=np.median(score)), group_stats(score>np.median(score))])


def update(episodes, models, opts, renderer, sdf, round_id, c, rng, *, shared_prefix=True, parallel_training=False, gradient_probe=True, prefix_width=1, fragment_width=2, timing=None, target_kl=None, privileged=False, schedule=None, frozen_control=None):
    enc, dec, actor, critic = models
    joint_opt, value_opt = opts
    actor_only = privileged or bool(frozen_control)
    enc.train(not actor_only)
    dec.train(not actor_only)
    advantage_diagnostics = gae(episodes, c)
    joint_tactile = not actor_only and actor.observation_profile == Actor.TASK_PROFILE
    terminal_run = (actor_only or joint_tactile) and getattr(episodes[0], "success_terminal", False)
    if terminal_run:
        advantage_diagnostics.update(check_terminal_rollout(episodes, actor, critic, c, round_id == 1 or ((joint_tactile or frozen_control) and round_id == 31)))
    # Shuffle the real fragments once, as in the single-epoch control. Extra epochs
    # consume no rollout RNG and keep the old policy and value targets fixed.
    if schedule is None:
        schedule = replace(UpdateSchedule.from_checkpoint(c), actor_lr=joint_opt.param_groups[-1]['lr'],
                           critic_lr=value_opt.param_groups[0]['lr'])
    joint_opt.param_groups[-1]["lr"] = schedule.actor_lr
    value_opt.param_groups[0]["lr"] = schedule.critic_lr
    chunks = [
        (e, t, min(t + BPTT, len(e.transitions)))
        for e in episodes
        for t in range(e.update_start, len(e.transitions), BPTT)
    ]
    rng.shuffle(chunks)
    study = None
    if critic.enhanced:
        from .critic_study import CriticBatch, gradient_parts
        study = CriticBatch(episodes, critic, c)
    before = [module_vector(m) for m in models]
    metrics = []
    audit = {} if gradient_probe else None
    from collections import Counter
    replay_excluded = Counter()
    joint_steps = joint_samples = kl_skipped = 0
    kl_stop = None
    distribution_log = []
    actor_width = schedule.actor_minibatch // BPTT
    groups = [chunks[j:j+actor_width] for j in range(0, len(chunks), actor_width)]
    group_sizes = [sum(t-s for _, s, t in group) for group in groups]
    n_actions = sum(group_sizes)
    passes = [0] * schedule.actor_epochs
    visits = [0] * len(groups)
    for visit in range(schedule.actor_epochs * len(groups)):
        epoch, index = divmod(visit, len(groups))
        with region("minibatch"):
            group, size = groups[index], group_sizes[index]
            joint_opt.zero_grad()
            used = 0
            states = {}
            if shared_prefix and not actor_only:
                with region("prefix"):
                    if timing:
                        timing.use("prefix")
                    if prefix_width>1:
                        from .parallel_update import parallel_prefix
                        states = parallel_prefix(group, renderer, enc, dec, prefix_width)
                    else:
                        states = prefix_states(group, renderer, enc, dec)
            stats = [] if target_kl is not None else None
            if actor_only:
                # The 18D adaptation policy reuses the executed pose and never needs z.
                records = [(e, t) for e, start, end in group for t in range(start, end)]
                transitions = [e.transitions[t] for e,t in records]
                low = torch.stack([e.d['low'][t] for e,t in records])
                if frozen_control:
                    z = None
                    pose = as_tensor(np.stack([r['behavior_pose'] for r in transitions]), low.device)
                else:
                    z = torch.stack([r['frozen_z'] for r in transitions])
                    pose = as_tensor(np.stack([e.d['label_pose'][t] for e,t in records]), low.device)
                batch = {k: as_tensor(np.stack([r[k] for r in transitions]), low.device)
                         for k in ('pre','adv','logp','old_mean','old_log_std')}
                if frozen_control:
                    batch["actor_input"] = as_tensor(np.stack([r["actor_input"] for r in transitions]), low.device)
                if "reference_error" in records[0][0].d:
                    batch["reference_error"] = as_tensor(np.stack([e.d["reference_error"][t] for e,t in records]), low.device)
                loss, ratio = ppo_loss(actor, z, low, pose, batch['pre'], batch, c.clip, stats)
                if terminal_run and (round_id == 1 or (frozen_control and round_id == 31)):
                    adv = batch["adv"].detach().cpu().numpy()
                    rat = ratio.detach().cpu().numpy()
                    clipped = np.where(adv >= 0, np.minimum(rat, 1+c.clip), np.maximum(rat, 1-c.clip))
                    np.testing.assert_allclose(loss.item(), -(adv*clipped).mean(), atol=1e-6)
                if study:
                    winning = [e in study.winners for e, _ in records]
                    winning_grad = gradient_parts(actor, ratio, batch, winning, c.clip)
                if "adv_without_alignment" in transitions[0]:
                    minus = as_tensor([r["adv_without_alignment"] for r in transitions], low.device)
                    alt = -torch.minimum(ratio * minus, ratio.clamp(1-c.clip, 1+c.clip)*minus).mean()
                    delta_grads = torch.autograd.grad(loss-alt, tuple(actor.parameters()), retain_graph=True)
                    align_grad = float(torch.stack([g.square().sum() for g in delta_grads]).sum().sqrt())
                loss.backward()
                objective = loss.detach().item()
                metrics.extend((objective, np.nan, np.nan, np.nan, v) for v in ratio.detach().tolist())
                used = len(records)
            elif parallel_training:
                from .parallel_update import backward_group
                used = backward_group(group, states, models, renderer, sdf, c, size, metrics, audit, width=fragment_width, timing=timing, excluded=replay_excluded, distribution_stats=stats, include_critic=False, pose_gradient_audit=advantage_diagnostics if joint_tactile and round_id == 31 and visit == 0 else None)
                if timing:
                    timing.use("optimizer")
            for e, start, end in (() if parallel_training else group):
                d = e.d
                pose = None
                feat = {}
                if shared_prefix:
                    pose, status = states[e, start]
                else:
                    status = "ok"
                    with region("prefix"), torch.no_grad():
                        for i in range(start):
                            pose, status = advance(renderer, enc, dec, d, i, pose, feat, enc.cfg.history)
                            if status != "ok":
                                break
                # A newly illegal replay has no action density under this tracker.
                # Report its count explicitly. Its privileged value target is still trainable.
                reachable = start == 0 or status == "ok"
                feat.clear()
                pi = []
                aux = []
                with region("tbptt"):
                    for t in range(start, end):
                        if not reachable:
                            break
                        detail = {}
                        pose, status = advance(
                            renderer, enc, dec, d, t, pose, feat, enc.cfg.history, details=detail
                        )
                        if status != "ok":
                            break
                        r = e.transitions[t]
                        z = detail["memory"][:, -1]
                        low = d["low"][t : t + 1]
                        pre = as_tensor(r["pre"], z.device)[None]

                        loss, ratio = ppo_loss(actor, z, low, pose, pre, r, c.clip)
                        if round_id == 1 and not audit and c.seed == 32010:
                            direct, _ = ppo_loss(actor, z, low, pose.detach(), pre, r, c.clip)
                            via_pose, _ = ppo_loss(actor, z.detach(), low, pose, pre, r, c.clip)
                            audit = dict(
                                z_to_encoder=grad_norm(direct, enc),
                                pose_to_decoder=grad_norm(via_pose, dec),
                                pose_to_encoder=grad_norm(via_pose, enc),
                                z_only_to_decoder=grad_norm(direct, dec),
                            )
                            print("ACTOR_ONLY_GRAD", audit, flush=True)
                        losses = terms(sdf, d, t, pose, enc.cfg)
                        aux.append(
                            c.pose_weight * (losses[0] + c.rot_weight * losses[1]) + c.sdf_weight * losses[2]
                        )
                        pi.append(loss)
                        metrics.append((loss.item(), *losses.detach().tolist(), ratio.item()))
                    if pi:
                        (torch.stack(pi).sum() / size + torch.stack(aux).sum() / size).backward()
                        used += len(pi)
            if stats:
                data = np.asarray(stats)
                kls, ratios = data[:, 0], data[:, 1]
                if not np.isfinite(data).all():
                    raise FloatingPointError("Nonfinite policy replay")
                row = dict(epoch=epoch+1, epoch_minibatch=index+1, minibatch=len(distribution_log)+1, n=used, kl=float(kls.mean()),
                           clip_fraction=float((abs(ratios-1)>c.clip).mean()),
                           max_abs_logp_delta=float(np.abs(np.log(ratios)).max()),
                           ratio_min=float(ratios.min()), ratio_max=float(ratios.max()),
                           std=data[:, 2:].mean(0).tolist())
                if visit == 0 and (round_id == 1 or joint_tactile or frozen_control) and row['max_abs_logp_delta'] >= .001:
                    raise RuntimeError(f"Behavior replay mismatch before first update: {row}")
                distribution_log.append(row)
                if row['kl'] > 1.5 * target_kl:
                    kl_stop = row['minibatch']
                    joint_opt.zero_grad(set_to_none=True)
                    kl_skipped = schedule.actor_epochs*n_actions - joint_samples - sum(replay_excluded.values())
                    break
            if used:
                if study and actor_only:
                    study.actor_step(actor, winning_grad, sum(winning))
                joint_samples += used
                passes[epoch] += used
                visits[index] += 1
                norm = torch.nn.utils.clip_grad_norm_(
                    [*enc.parameters(), *dec.parameters(), *actor.parameters()],
                    c.grad_limit,
                    error_if_nonfinite=True,
                )
                if stats:
                    row["actor_grad_norm"] = float(norm)
                    if actor_only and "adv_without_alignment" in transitions[0]:
                        row["alignment_gradient_delta_norm"] = align_grad
                joint_opt.step()
                joint_steps += 1
    from .parallel_update import critic_backward
    critic_width = schedule.critic_minibatch // BPTT
    for _ in range(schedule.critic_epochs):
        for offset in range(0, len(chunks), critic_width):
            group = chunks[offset:offset + critic_width]
            value_opt.zero_grad()
            critic_backward(group, critic, models[:3], audit, timing)
            norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), c.grad_limit, error_if_nonfinite=True)
            if study:
                study.norms.append(norm.item())
            with region("critic_step"):
                value_opt.step()
        if study:
            study.measure(critic, c.grad_limit)
    if timing:
        timing.use("optimizer")
    if study:
        advantage_diagnostics.update(critic_fit_epochs=study.epochs, advantage_credit=study.credit,
            successful_segment_actor_samples=study.winner_samples if actor_only else None,
            actor_gradient_norm_sums_success_other=study.gradient_masses.tolist() if actor_only else None)
    m = np.array(metrics)
    delta = [(module_vector(module) - x).norm().item() for module, x in zip(models, before)]
    result = dict(
        round=round_id,
        **advantage_diagnostics,
        actions=sum(len(e.transitions)-e.update_start for e in episodes),
        replayed=len(m),
        replay_exclusion_reasons=dict(replay_excluded),
        joint_steps=joint_steps,
        minibatches=len(groups),
        actor_epoch_samples=passes,
        effective_actor_epochs=joint_samples/n_actions,
        update_schedule=asdict(schedule),
        actor_loss=m[:, 0].mean(),
        Lp=m[:, 1].mean(),
        LR=m[:, 2].mean(),
        Lsdf=m[:, 3].mean(),
        ratio_min=m[:, 4].min(),
        ratio_max=m[:, 4].max(),
        **dict(zip(("d_encoder", "d_decoder", "d_actor", "d_critic"), delta)),
    )
    if actor_only:
        assert delta[0] == delta[1] == 0
        for key in ('Lp', 'LR', 'Lsdf'):
            result[key] = None
    if target_kl is not None:
        result.update(target_kl=target_kl, minibatch_policy=distribution_log,
                      kl_stop=kl_stop, joint_samples=joint_samples, kl_skipped=kl_skipped)
        assert schedule.actor_epochs * n_actions == joint_samples + kl_skipped + sum(replay_excluded.values())
    if actor_only:
        histogram = [sum(n for n, v in zip(group_sizes, visits) if v == k)
                     for k in range(schedule.actor_epochs+1)]
        assert sum(histogram) == n_actions and sum(k*n for k,n in enumerate(histogram)) == joint_samples
        result["sample_reuse_counts"] = histogram
    if "dense_reward_weighted" in episodes[0].transitions[0]:
        result.update(value_fit(critic, episodes))
    print("UPDATE", result, flush=True)
    if audit:
        csvout("actor_only_grad.csv", [audit])
    return result


def episode_stats(e, round_id):
    tr = e.transitions
    extra = {}
    if "first_capture_reward" in e.reward_fields:
        total = sum(t["total_reward"] for t in tr)
        for k in ("sdf_reward", "dense_reward", "first_capture_reward", "success_reward"):
            extra[k] = sum(t[k] for t in tr)
        if "progress_reward" in e.reward_fields:
            extra["progress_reward"] = sum(t["progress_reward"] for t in tr)
        if "dense_reward_weighted" in e.reward_fields:
            extra["dense_reward_weighted"] = sum(t["dense_reward_weighted"] for t in tr)
        for k in ("first_capture", "first_success"):
            extra[k + "_step"] = tr[-1][k + "_step"] if tr else -1
        for k in ("first_capture_reward", "success_reward"):
            extra[k + "_fraction"] = extra[k] / total if total else 0.
        extra["milestone_fraction"] = (extra["first_capture_reward"] + extra["success_reward"]) / total if total else 0.
    if tr and "first_joint_alignment_reward" in tr[0]:
        last = tr[-1]
        for k in ("initial_aligned","alignment_step","alignment_physics","alignment_z_m","alignment_xy_m",
                  "alignment_angle_rad","left_alignment"):
            extra[k] = last[k]
        extra["first_joint_alignment_reward"] = sum(t["first_joint_alignment_reward"] for t in tr)
        assert extra["first_joint_alignment_reward"] == int(last["alignment_step"] > 0)
        extra["milestone_fraction"] += extra["first_joint_alignment_reward"]/total if total else 0.
    return dict(
        **extra,
        round=round_id,
        seed=e.seed,
        steps=len(tr),
        difficulty=e.difficulty,
        execution_mode=e.execution_mode, success_terminal=getattr(e, "success_terminal", False),
        **getattr(e, "force_stats", {}),
        **{k: v for k, v in e.final_info.items() if k.startswith(('first_success_axial', 'first_success_xy', 'first_success_deg', 'first_success_net', 'first_success_normal', 'post_success_'))},
        start_D_mm=e.start_distance * 1000,
        end_D_mm=e.end_distance * 1000,
        wall_s=e.wall_s,
        reason=e.reason,
        init_id=e.init_id,
        first_precise_s=e.first_precise_s,
        inserted_final=e.final_info.get("inserted"),
        official_last_inserted=(e.final_info["inserted"] if e.final_info.get("natural_last")
                                and e.final_info["penetration_m"] <= .001 else None),
        engagement_reward=sum(x["engagement_reward"] for x in tr),
        reward=sum(x["reward"] for x in tr),
        lip_N=max((x["lip_N"] for x in tr), default=0.0),
        net_N=max((x["net_N"] for x in tr), default=0.0),
        hand_N=max((x["hand_N"] for x in tr), default=0.0),
        **{k: e.final_info[k] for k in ("axial_mm", "lateral_mm", "angle_deg")},
        init_ms=e.forward_ms[0] if e.n else None,
        tracking_ms=np.mean(e.forward_ms[1:]) if len(tr) else np.nan,
    )


@torch.no_grad()
def pose_controls(e, models, before, renderer):
    # Start all branches at the exact selected, twice-refined online pose.
    rows = []
    for name, (enc, dec) in [("held", before), ("pre", before), ("joint", models[:2])]:
        pose = None
        status = "ok"
        feat = {}
        for t in range(e.n):
            d = e.d
            if status == "ok":
                if name == "joint":
                    status = e.status[t]
                    if status == "ok":
                        pose = as_tensor(e.online_pose[t], d["low"].device)[None]
                elif t == 0:
                    status = e.status[0]
                    if status == "ok":
                        pose = as_tensor(e.online_pose[0], d["low"].device)[None]
                elif name == "held":
                    if not d["available"][t].all():
                        status = "missing_image"
                    else:
                        chk = renderer.render_contact(
                            pose[0].cpu().double().numpy(),
                            d["joint_position_m"][t],
                            d["reference_m"][t],
                            d["valid"][t],
                        )
                        if not chk["candidate_valid"]:
                            status = chk["reason"]
                else:
                    prior = pose
                    pose, status = advance(renderer, enc, dec, d, t, pose, feat, enc.cfg.history)
                    if status in ("illegal_update", "illegal_prior"):
                        invalid = prior if status == "illegal_prior" else pose
                        status += (
                            ": "
                            + renderer.render_contact(
                                invalid[0].cpu().double().numpy(),
                                d["joint_position_m"][t],
                                d["reference_m"][t],
                                d["valid"][t],
                            )["reason"]
                        )

            def error(p, g):
                x, r = pose_errors(p.reshape(1, 7).astype(float), g.astype(float))
                return (
                    1000 * x.item(),
                    math.degrees(r.item()),
                    1000 * math.hypot(x.item(), GRIP_Z * r.item()),
                )

            gt = d["label_pose"][t]
            mm, deg, D = error(pose[0].cpu().numpy(), gt) if status == "ok" else [np.nan] * 3
            gm, gr, gD = error(gt, d["label_pose"][0])
            rows.append(
                dict(
                    seed=e.seed,
                    branch=name,
                    t=t,
                    status=status,
                    mm=mm,
                    deg=deg,
                    D=D,
                    gt_mm=gm,
                    gt_deg=gr,
                    gt_D=gD,
                )
            )
            if status != "ok":
                status = "lost"
    return rows


def summarize_rollouts(directory):
    """Summarize recorded physics and reward components, preserving every reset."""
    with (directory / "training.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    result = []
    for row in episodes:
        if row["reason"] == "reset_failed":
            result.append(dict(seed=row["seed"], round=row["round"], steps=0, reason=row["reason"],
                               dense_reward=0., engagement_reward=0., start_z_mm=None, end_z_mm=None,
                               min_abs_z_mm=None, abs_action_sum=0., saturated_components=0,
                               valid_frames=0, frames=0, pose_mm_sum=0., pose_deg_sum=0., pose_D_sum=0.))
            continue
        with np.load(directory / f"train{row['round']}_{row['seed']}.npz") as data:
            a = data["action"]
            actual, predicted = data["label_pose"].astype(float), data["online_pose"].astype(float)
            ok = data["pose_status"] == "ok"
            raw_q, gt_q = predicted[ok, 3:], actual[ok, 3:]
            pos = 1000 * np.linalg.norm(predicted[ok, :3] - actual[ok, :3], axis=1)
            cosine = np.abs((raw_q * gt_q).sum(1)) / (
                np.linalg.norm(raw_q, axis=1) * np.linalg.norm(gt_q, axis=1)
            )
            angle = 2 * np.arccos(cosine.clip(0, 1))
            tcp = data["label_T_F_TCP"]
            z_mm = 1000 * ((tcp[:, 2, :3] * actual[:, :3]).sum(1) + tcp[:, 2, 3])
            dense_reward = data["dense_reward"].sum()
            engagement_reward = data["engagement_reward"].sum()
            expected = data["dense_reward"] + data["engagement_reward"]
            if "first_capture_reward" in data:
                expected += data["first_capture_reward"] + data["success_reward"]
            np.testing.assert_allclose(data["reward"], expected)
            result.append(
                dict(
                    seed=row["seed"],
                    round=row["round"],
                    steps=len(a),
                    reason=row["reason"],
                    dense_reward=dense_reward,
                    engagement_reward=engagement_reward,
                    start_z_mm=z_mm[0],
                    end_z_mm=z_mm[-1],
                    min_abs_z_mm=np.abs(z_mm).min(),
                    abs_action_sum=np.abs(a).sum(),
                    saturated_components=(np.abs(a) >= 0.95).sum(),
                    valid_frames=ok.sum(),
                    frames=len(ok),
                    pose_mm_sum=pos.sum(),
                    pose_deg_sum=np.rad2deg(angle).sum(),
                    pose_D_sum=np.hypot(pos, 1000 * GRIP_Z * angle).sum(),
                )
            )
    csvout("rollout_metrics.csv", result)


def summarize_previous_rounds():
    """One row per previous on-policy batch, including its start and terminal geometry."""
    from collections import Counter, defaultdict
    from scipy.spatial.transform import Rotation

    prior = JOINT_CACHE / "continuation"
    with (prior / "rollout_metrics.csv").open() as f:
        metrics = {r["seed"]: r for r in csv.DictReader(f)}
    episodes = defaultdict(list)
    with (prior / "training.csv").open() as f:
        for r in csv.DictReader(f):
            m = metrics[r["seed"]]
            with np.load(prior / f"train{r['round']}_{r['seed']}.npz") as data:
                tcp = data["label_T_F_TCP"][0]
                plug = data["label_pose"][0]
            xyz = tcp[:3, :3] @ plug[:3] + tcp[:3, 3]
            orient = Rotation.from_matrix(tcp[:3, :3]) * Rotation.from_quat(plug[[4, 5, 6, 3]])
            episodes[int(r["round"])].append(
                (
                    r["reason"],
                    m["start_z_mm"],
                    m["end_z_mm"],
                    1000 * np.linalg.norm(xyz[:2]),
                    r["lateral_mm"],
                    np.rad2deg(orient.magnitude()),
                    r["angle_deg"],
                    m["progress_reward"],
                    m["time_reward"],
                    m["terminal_reward"],
                    r["reward"],
                )
            )
    rows = []
    for number, group in sorted(episodes.items()):
        counts = Counter(r[0] for r in group)
        x = np.asarray([r[1:] for r in group], dtype=float)
        rows.append(
            dict(
                first=number,
                last=number,
                n=len(group),
                success=counts["success"],
                overload=counts["overload"],
                rotation=counts["grasp_slip"],
                batch_cut=counts["batch_cut"],
                **dict(
                    zip(
                        ("start_z", "end_z", "start_xy", "end_xy", "start_deg", "end_deg"),
                        x[:, :6].mean(0),
                    )
                ),
                **dict(zip(("progress", "time", "terminal", "return"), x[:, 6:].sum(0))),
            )
        )
    csvout("prior_rounds.csv", rows)


def run(env, mode, *, slots=None, rollout_budget=None, evaluation=None, reject_near_once=False, relocalize_near_once=False, pose_update_mode=None, fixed_prior=None, execution_comparison=False, training_paths=None):
    global CACHE
    mode = mode.removeprefix("hybrid-")
    original = JOINT_CACHE / env.experiment
    fast = mode == "fast-reset"
    parallel = fast or mode in ("parallel-train", "parallel-evaluate")
    CACHE = JOINT_CACHE / "near-hole-parallel-v1" if parallel else original
    if fast:
        CACHE = JOINT_CACHE / "fast-reset-parallel-v1" / (("batched64-v1" if len(slots)==64 else f"train-env{len(slots)}") if rollout_budget and rollout_budget[0] is not None else f"env{len(slots)}")
    if fast and env.progress_reward:
        CACHE = JOINT_CACHE / env.reward.experiment
    if training_paths:
        CACHE = Path(training_paths[0]).expanduser().resolve()
    control_pose_source = evaluation[7] if evaluation and len(evaluation) > 7 else None
    if evaluation:
        checkpoint, requested_seeds, directory, reference = evaluation[:4]
        pose_ablation = evaluation[4] if len(evaluation) > 4 else None
        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        CACHE = Path(directory).expanduser().resolve()
    CACHE.mkdir(parents=True, exist_ok=True)
    continuing = mode in ("continue", "continue-eval")
    c = replace(Config(), rounds=20, batch=1024, seed=70001) if parallel else Config()
    if env.reset_distribution == 'success_neighborhood' or env.success_terminal:
        c = easy_config(c)
    torch.manual_seed(c.seed)
    rng = np.random.default_rng(c.seed)
    dev = env.robot.device
    pc, enc, dec = load_model(DIRECTORY, "stability_temporal_best.pt", dev)
    saved = None
    if evaluation:
        saved = torch.load(checkpoint, map_location=dev, weights_only=True)
    elif fast and rollout_budget and rollout_budget[4]:
        saved = torch.load(CACHE / "joint.pt", map_location=dev, weights_only=True)
    elif fast and training_paths and training_paths[1]:
        saved = torch.load(Path(training_paths[1]).expanduser(), map_location=dev, weights_only=True)
    profile = saved.get("actor_observation_profile", "legacy") if saved else "legacy"
    actor = Actor(c, env.reference_policy, profile).to(dev)
    critic = Critic(c, env.reference_policy, env.reward_profile in ("pose-progress-success10", "joint-alignment", "inserted-at-horizon")).to(dev)
    models = (enc, dec, actor, critic)
    if (training_paths and len(training_paths) > 6 and training_paths[6]) or (evaluation and pose_ablation == "joint_tactile"):
        torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for module in (enc, dec, actor):
            module.single_state_replay = True
    renderer = CandidateRenderer(dev)
    with np.load(Path(__file__).with_name("data") / "inhand_00015.npz") as f:
        library = f["poses"]
    with np.load(DIRECTORY.parent / "ws-rgb/no_contact.npz") as f:
        bg = f["rgb"]
    extractor = RGBSupport()
    if mode in ("train", "continue", "near-hole-check"):
        source = JOINT_CACHE / "continuation"
        weights = torch.load(source / "joint.pt", map_location=dev, weights_only=True)
        for key, model in zip(("encoder", "decoder", "actor"), models[:3]):
            model.load_state_dict(weights[key])
    if mode == "near-hole-check":
        for seed in (66191, 66192):
            e = collect(env, models, renderer, library, extractor, bg, seed, 1, True, initial_only=True)
            if (e.n != 1 or e.status != ["ok"] or e.init_id < 0 or e.transitions or env.count
                    or env.reward.edge_state["captured"] or env.reward.capture_step >= 0
                    or env.reward.success_step >= 0 or env.reward.prev_sapu_dense_reward != 0):
                raise RuntimeError(f"Near-hole check failed for {seed}: {e.reason}, {e.status}")
            print("NEAR_RESET_OK", seed, e.init_id, json.dumps(e.reset_boundary), flush=True)
        return
    if fast or mode in ("train","continue","parallel-train"):
        joint, val = optimizers(models, c)
        if fast:
            from .fast_parallel import run_batches
            return run_batches(slots,models,(joint,val),renderer,library,extractor,bg,c,rng,rollout_budget,training_paths=training_paths,saved=saved)
        if parallel:
            from .parallel_train import train
            return train(slots, models, (joint, val), renderer, library, extractor, bg, c, rng)
        stats = []
        updates = []
        start = 1
        if continuing and (CACHE / "joint.pt").exists():
            saved = torch.load(CACHE / "joint.pt", map_location=dev, weights_only=True)
            for key, model in zip(("encoder", "decoder", "actor", "critic"), models):
                model.load_state_dict(saved[key])
            joint.load_state_dict(saved["joint_optimizer"])
            val.load_state_dict(saved["value_optimizer"])
            stats, updates = saved["stats"], saved["updates"]
            rng.bit_generator.state = saved["numpy_rng"]
            torch.set_rng_state(saved["torch_rng"].cpu())
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), dev)
            start = saved["round"] + 1
        for i in range(start, c.rounds + 1):
            batch = []
            n = 0
            if continuing and i == start:
                for path in sorted(CACHE.glob(f"train{i}_*.npz")):
                    with np.load(path) as archive:
                        row = json.loads(archive["episode_stats"].item())
                        if row["seed"] != c.seed + len(stats):
                            raise ValueError(f"Noncontiguous partial rollout at {path}")
                        stats.append(row)
                        if row["steps"]:
                            ep = Episode.restore(archive, dev)
                            batch.append(ep)
                            n += len(ep.transitions)
                            # Restore action-sampling RNG after these already recorded observations.
                            for status in archive["pose_status"]:
                                if status == "ok":
                                    actor.dist(torch.zeros((1, 6), device=dev)).sample()
                print("RESTORED_ON_POLICY", i, n, flush=True)
            while n < c.batch:
                seed = c.seed + len(stats)
                e = collect(
                    env,
                    models,
                    renderer,
                    library,
                    extractor,
                    bg,
                    seed,
                    env.cfg.horizon - 1,
                    False,
                )
                row = episode_stats(e, i)
                stats.append({k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()})
                e.save(f"train{i}", stats[-1])
                if e.transitions:
                    batch.append(e)
                    n += len(e.transitions)
                elif len(stats) >= 8 and all(s["steps"] == 0 for s in stats[-8:]):
                    raise RuntimeError("Eight consecutive unavailable initializations")
            metrics = update(batch, models, (joint, val), renderer, env.sdf.to(dev), i, c, rng)
            updates.append({k: v.item() if isinstance(v, np.generic) else v for k, v in metrics.items()})
            # env calculates simultaneous true distances on CPU.
            env.sdf.cpu()
            csvout("training.csv", stats)
            csvout("updates.csv", updates)
            tmp = CACHE / "joint.tmp.pt"
            torch.save(
                dict(
                    round=i,
                    config=asdict(c),
                    reward_experiment=env.reward.experiment,
                    experiment=env.experiment,
                    warm_start="continuation/joint.pt",
                    task=asdict(env.cfg), execution_mode=env.execution_mode,
                    perception_config=asdict(pc),
                    joint_optimizer=joint.state_dict(),
                    value_optimizer=val.state_dict(),
                    stats=stats,
                    updates=updates,
                    numpy_rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(dev),
                    **{
                        k: m.state_dict()
                        for k, m in zip(("encoder", "decoder", "actor", "critic"), models)
                    },
                ),
                tmp,
            )
            tmp.replace(CACHE / "joint.pt")
        return
    weights = saved if evaluation else torch.load(CACHE / "joint.pt", map_location=dev, weights_only=True)
    if weights.get("action_profile", "tcp-centric") != env.action_profile:
        raise ValueError("Evaluation action profile differs from checkpoint")
    models[2].set_observation_profile(weights.get("actor_observation_profile", "legacy"))
    if evaluation:
        if weights.get("reward_config", {}).get("profile", "sdf-progress") != env.reward_profile:
            raise ValueError("Evaluation reward profile differs from checkpoint")
        from .critic_study import check_profile
        check_profile(weights, env)
        if weights.get("bridge_exploration"):
            c = replace(c, initial_log_std=weights["config"]["initial_log_std"])
        override = len(evaluation) > 5 and evaluation[5]
        if weights.get("success_terminal", False) != env.success_terminal and not (
                override and env.success_terminal and not weights.get("success_terminal", False)):
            raise ValueError("Success termination differs from checkpoint; explicit frozen baseline evaluation required")
        env.oracle_control = evaluation[6] if len(evaluation) > 6 else None
        if weights.get("controller_profile") != (reference_profile() if env.reference_policy else None):
            raise ValueError("Evaluation controller/input profile differs from checkpoint")
        if weights.get('privileged_actor', False) and pose_ablation != 'privileged_actor':
            raise ValueError('Privileged policy evaluation requires --privileged-actor')
        if bool(weights.get("joint_tactile")) != (pose_ablation == "joint_tactile"):
            raise ValueError("Joint tactile evaluation requires its matching checkpoint and predicted pose")
        adapting = pose_ablation == "frozen_adaptation"
        if adapting != ("adaptation" in weights):
            raise ValueError("Frozen adaptation checkpoint requires its matching training profile")
        if adapting:
            from .task_checkpoint import validate_round
            validate_round(weights, weights["round"])
            if weights["control_pose_source"] != evaluation[8]:
                raise ValueError("Mismatched frozen control profile")
        if control_pose_source and not ((adapting or weights.get("privileged_actor") or weights.get("joint_tactile")) and actor.observation_profile == Actor.TASK_PROFILE
                                        and env.action_profile == "plug-centric" and env.success_terminal):
            raise ValueError("Expected the frozen task-relative Oracle benchmark")
        if weights.get("log_force_only", False) != env.log_force_only:
            raise ValueError("Evaluation force termination setting differs from checkpoint")
        if (weights.get("reward_config", {}).get("version", weights["experiment"]) if env.progress_reward else weights["experiment"]) != (env.reward.experiment if env.progress_reward else "batched64-v1") or Config(**weights["config"]) != replace(c, **{k: weights["config"][k] for k in ("seed", "rounds", "batch")}):
            raise ValueError("Incompatible fast policy checkpoint configuration")
        print("EVAL_SOURCE", checkpoint, weights["round"], requested_seeds, flush=True)
    if parallel and not evaluation and weights["added_round"] != c.rounds:
        raise ValueError("Final parallel evaluation requires the last completed continuation round")
    for k, m in zip(("encoder", "decoder", "actor", "critic"), models):
        m.load_state_dict(weights[k])
        m.eval()
        if control_pose_source:
            m.requires_grad_(False)
    if evaluation and env.oracle_control == "plug-pulses":
        from .feedback_pulses import run_pulses
        run_pulses(env, requested_seeds, CACHE, checkpoint)
        return
    if execution_comparison:
        from .execution_check import compare
        compare(env, models, renderer, library, extractor, bg, checkpoint, requested_seeds, CACHE,
                single_mode=execution_comparison == 'trace')
        return
    before = None
    if not evaluation or reference:
        _, old_enc, old_dec = load_model(DIRECTORY, "stability_temporal_best.pt", dev)
        before_path = (Path(reference).expanduser() if evaluation else JOINT_CACHE /
                       ("near-hole-reset-v1/joint.pt" if parallel else "continuation/joint.pt"))
        previous = torch.load(before_path, map_location=dev, weights_only=True)
        old_enc.load_state_dict(previous["encoder"])
        old_dec.load_state_dict(previous["decoder"])
        before = (old_enc.eval(), old_dec.eval())
    stats = []
    controls = []
    seeds = env.cfg.evaluation_seeds
    if parallel:
        from .parallel_train import NEW_SEEDS, eval_geometry
        seeds = (*seeds, *NEW_SEEDS)
    if evaluation:
        seeds = requested_seeds
    for seed in seeds:
        if evaluation and control_pose_source:
            print("EVAL_ATTEMPT", seed, flush=True)
        e = collect(env, models, renderer, library, extractor, bg, seed, env.cfg.horizon - 1, True,
                    pose_ablation=pose_ablation if evaluation else None, control_pose_source=control_pose_source,
                    reject_near_once=reject_near_once, relocalize_near_once=relocalize_near_once, pose_update_mode=pose_update_mode, fixed_prior=fixed_prior)
        e.save("eval")
        row = episode_stats(e, "eval")
        if getattr(env, "grasp_x_offset_mm", None) is not None:
            row["grasp_record"] = json.dumps(env.grasp_record)
        if evaluation and control_pose_source:
            from .task_checkpoint import verify_equal
            for key, model in zip(("encoder", "decoder", "actor", "critic"), models):
                assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
                verify_equal(weights[key], model.state_dict())
            row.update(frozen_state_verified=True)
        if pose_update_mode:
            row.update(pose_update_mode=pose_update_mode, decoder_calls=sum(e.decoder_calls))
        if reject_near_once:
            row.update(reject_near_once=True, reject_at=e.reject_at, rejections=int(e.reject_at >= 0))
        if relocalize_near_once:
            row.update(relocalize_near_once=True, attempted=bool(e.relocalization),
                       recovered=e.relocalization.get("accepted", False))
        if parallel:
            row.update(split="new" if seed in NEW_SEEDS else "regression", **eval_geometry(e, env))
        if evaluation:
            row.update(pose_ablation=pose_ablation or "actor_pred", execution_mode=env.execution_mode, split="specified", checkpoint=str(checkpoint), round=weights["round"],
                       reset_error=getattr(e, "reset_error", None), handoff=bool(e.status and e.status[0] == 'ok'))
            if control_pose_source:
                row.update(control_pose_source=control_pose_source, physical_handoff=hasattr(e, "reset_boundary"))
            print("EVAL_RESULT", seed, row["steps"], row["reason"], row["first_success_step"], flush=True)
        if evaluation:
            row.update(action_profile=e.action_profile, policy_action_profile=env.action_profile, success_terminal=env.success_terminal, source_success_terminal=weights.get("success_terminal", False),
                       actor_observation_profile=actor.observation_profile, success_reward_weight=getattr(env.reward, "success_reward_weight", 1.), reward_profile=env.reward_profile, control=env.oracle_control or "actor")
            if e.reason == "success" and env.success_terminal:
                last = e.transitions[-1]
                assert last["terminated"] and not last["truncated"] and last["next_value"] == 0
                assert e.d["physics_step"][e.n-1] == env.reward.success_physics
                assert sum(tr.get("success_event", bool(tr["success_reward"])) for tr in e.transitions) == 1
                assert last["success_reward"] == env.reward.success_reward_weight
                if env.inserted_at_horizon:
                    assert not e.reset_boundary["initial_inserted"] and last["inserted"] and e.final_info["natural_last"]
                else:
                    row.update(env.hold_after_success())
        stats.append(row)
        if before:
            controls.extend(pose_controls(e, models, before, renderer))
        csvout("evaluation.csv", stats)
        csvout("pose_controls.csv", controls)

    if evaluation and env.progress_reward and env.execution_mode == 'leaky':
        from .progress_check import cached, discounted
        comparison = []
        baseline = (JOINT_CACHE / env.reward.source).parent / "validation"
        for seed, row in zip(seeds, stats, strict=True):
            for number in (7, 27):
                src = baseline / f"{number:02d}"
                with (src / "evaluation.csv").open() as stream:
                    old = next(x for x in csv.DictReader(stream) if int(x["seed"]) == seed)
                replay = cached(env, src, seed)
                old.update({k:v for k,v in replay.items() if k!="initial"})
                comparison.append(old)
            with np.load(CACHE / f"eval_{seed}.npz") as data:
                G = discounted(data["reward"]) if "reward" in data else 0.
            comparison.append(dict(row, G=G))
        # All G columns use signed progress plus the same once-only events.
        # Exclude old absolute returns from this comparison.
        keys = ("round","seed","handoff","steps","reason","G","first_capture_step","first_success_step",
                "post_capture_max_advance_mm","post_capture_end_advance_mm","min_axial_abs_mm",
                "min_axial_step","xy_at_min_axial_mm","angle_at_min_axial_deg",
                "axial_mm","lateral_mm","angle_deg","lip_N","net_N")
        csvout("paired_validation.csv", [{k:r.get(k) for k in keys} for r in comparison])
    if mode == "continue-eval":
        summarize_rollouts(CACHE)
