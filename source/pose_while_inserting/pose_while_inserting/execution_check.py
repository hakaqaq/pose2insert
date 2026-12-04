"""Frozen-policy execution comparison and bounded simulation-only contact continuation."""
import math

import numpy as np
from isaaclab.utils.math import quat_apply, quat_error_magnitude, subtract_frame_transforms

from .joint_ppo import collect, csvout
from .ppo_env import vec
from .ws_observation import _matrix


class ContactTrace:
    def __init__(self, extend):
        self.extend = extend
        self.rows = []
        self.first = None

    def record(self, env, action, substep, loads, net, relative, errors, reason):
        ax, xy, angle = errors
        delta = relative[0] + quat_apply(relative[1], env.grip_P) - env.initial_point
        motion = delta.norm().item()
        rotation = quat_error_magnitude(relative[1], env.initial_grasp[1]).item()
        limits = env.cfg
        flags = (net > limits.net_limit_N, loads[0] > limits.normal_limit_N,
                 motion > limits.grip_limit_m, rotation > limits.grip_limit_rad)
        step = int(env.ctx.current_time_step_index)
        fingers = np.asarray(env.contacts()[0], dtype=float)
        pose = subtract_frame_transforms(*env.fixture, env.plug.data.root_link_pos_w,
                                         env.plug.data.root_link_quat_w)
        penetration = max(0., -float(env.reward._phi(env.reward.socket, _matrix(*pose).numpy()).min()))
        row = dict(physics=step, action_step=env.count + 1, substep=substep + 1,
                   action=action.copy(), tcp_F=vec(env.measured()), desired_F=vec(env.desired),
                   plug_TCP=vec(relative), grip_displacement_mm=motion*1000, rotation_deg=math.degrees(rotation),
                   axial_mm=ax*1000, lateral_mm=xy*1000, angle_deg=math.degrees(angle),
                   net_N=net, normal_N=loads[0], hand_N=max(loads[1:]), finger_N=fingers,
                   flags=flags, penetration_mm=penetration*1000, capture_step=env.reward.capture_step,
                   success_step=env.reward.success_step)
        if not all(np.isfinite(x).all() for x in row.values()):
            raise FloatingPointError("Nonfinite physical execution trace")
        self.rows.append(row)
        if self.first is None and any(flags):
            self.first = len(self.rows) - 1
        if not self.extend or reason == "hand_socket":
            return reason
        if penetration > limits.interpen_thresh_m:
            return "diagnostic_penetration"
        # Conservative support check: stop on loss of bilateral support, even if a
        # full drop has not been established. Never continue with a detached part.
        if min(fingers) <= 0.05:
            return "diagnostic_bilateral_support_lost"
        if self.first is not None and step - self.rows[self.first]["physics"] >= 60:
            return "diagnostic_window"
        return "" if reason in ("overload", "grasp_slip") else reason

    def summarize(self, env, episode, checkpoint, directory):
        rows = self.rows
        mode = env.execution_mode
        seed = episode.seed
        name = f"{mode}_{seed}" + ("_continued" if self.extend else "")
        output = dict(mode=mode, seed=seed, continuation=self.extend, checkpoint=str(checkpoint),
                      handed_off=episode.init_id >= 0, reset_error=getattr(episode, 'reset_error', None), init_id=episode.init_id,
                      actions=len(episode.transitions), reason=episode.reason,
                      capture=bool(rows and rows[-1]["capture_step"] >= 0),
                      success=bool(rows and rows[-1]["success_step"] >= 0))
        output["log_force_only"] = env.log_force_only
        output.update(getattr(episode, "force_stats", {}))
        if not rows:
            return output
        np.savez_compressed(directory / f"{name}.npz", **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
        deepest = min(rows, key=lambda r:r["axial_mm"])
        captured = [r for r in rows if r["capture_step"] >= 0]
        output.update(deepest_axial_mm=deepest["axial_mm"], deepest_xy_mm=deepest["lateral_mm"],
                      deepest_angle_deg=deepest["angle_deg"],
                      peak_net_N=max(r["net_N"] for r in rows), peak_normal_N=max(r["normal_N"] for r in rows),
                      max_grip_mm=max(r["grip_displacement_mm"] for r in rows),
                      max_rotation_deg=max(r["rotation_deg"] for r in rows))
        if captured:
            output.update(advance_mm=captured[0]["axial_mm"]-min(r["axial_mm"] for r in captured),
                          end_advance_mm=captured[0]["axial_mm"]-rows[-1]["axial_mm"])
        if self.first is not None:
            first = rows[self.first]
            output.update(would_stop_action=first["action_step"], would_stop_substep=first["substep"],
                          flags=",".join(k for k,v in zip(("net","normal","grip","rotation"),first["flags"]) if v),
                          extra_actions=rows[-1]["action_step"]-first["action_step"],
                          extra_ticks=rows[-1]["physics"]-first["physics"],
                          tail_advance_mm=first["axial_mm"]-rows[-1]["axial_mm"])
        return output


def compare(env, models, renderer, library, extractor, bg, checkpoint, seeds, directory, *, single_mode=False):
    records = []

    def rollout(mode, seed, extend=False):
        env.execution_mode = mode
        trace = env.execution_probe = ContactTrace(extend)
        try:
            episode = collect(env, models, renderer, library, extractor, bg, seed, env.cfg.horizon-1, True)
        finally:
            env.execution_probe = None
        records.append(trace.summarize(env, episode, checkpoint, directory))
        csvout("execution.csv", records)
        print("EXECUTION_RESULT", records[-1], flush=True)

    for mode in ((env.execution_mode,) if single_mode else ("leaky", "nominal")):
        for seed in seeds:
            rollout(mode, seed)
    if single_mode:
        return
    for kind in ("overload", "grasp_slip"):
        example = next((r for r in records if r["mode"] == "nominal" and not r["continuation"]
                        and r["reason"] == kind), None)
        if example is not None:
            rollout("nominal", example["seed"], extend=True)
