"""Two locked development episodes. Offline checks and summary never step the simulator."""

import argparse
import csv
import json

import numpy as np

from frozen_adaptation import ROOT, SOURCE, evaluate, load_manifest
from tracking_near_plane_audit import OUT as AUDIT, error, probe, render, vector, write

BASE = ROOT / "test/source_predicted"
OUT = ROOT / "tracking-reject-once-v1"
SEEDS = (1971434, 1971437)
MODE = ["--privileged-actor", "--reject-near-once"]


def load(folder, seed):
    with np.load(folder / f"eval_{seed}.npz") as f:
        return {k: f[k] for k in f.files if k != "label_sdf_m"}


def check_control(actor, a, source="predicted"):
    from frozen_adaptation_results import control_checks
    from frozen_pose_source import policy, poses

    pose, _ = control_checks(a, source, False)
    low, ref = poses(a)
    inputs, mean = policy(actor, low[:-1], ref[:-1], pose)
    np.testing.assert_allclose(inputs, a["actor_input"], atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(mean, a["pre"], atol=3e-5, rtol=1e-6)
    return float(np.max(abs(inputs - a["actor_input"])))


def check_gate(j, actor, renderer, seed):
    import torch
    from frozen_pose_source import policy, poses
    from pose_while_inserting.plug_action import plug_to_tcp
    from scipy.spatial.transform import Rotation

    a = load(BASE, seed)
    t = len(a["action"])
    assert a["pose_status"][t] == j.NEAR_FAILURE and np.isnan(a["online_pose"][t]).all()
    proposal = torch.tensor(a["pose_candidate"][t : t + 1], device="cuda", dtype=torch.float32)
    prior = torch.tensor(a["online_pose"][t - 1 : t], device="cuda", dtype=torch.float32)
    obs = {k: a[k][t] for k in ("available", "joint_position_m", "reference_m", "valid")}
    assert "illegal_update: " + render(renderer, a, t, proposal[0].cpu().numpy())["reason"] == j.NEAR_FAILURE

    def gate(status=j.NEAR_FAILURE, before=prior, new=proposal, enabled=True, used=False, frame=obs):
        return j.accept_tracking_update(renderer, frame, before, new, status, enabled=enabled, used=used)

    for kwargs in (
        dict(enabled=False),
        dict(used=True),
        dict(before=None),
        dict(before=proposal),
        dict(frame=dict(obs, available=np.array([True, False]))),
        dict(new=proposal * float("nan")),
        dict(before=prior * float("nan")),
    ):
        _, status, check = gate(**kwargs)
        assert status == j.NEAR_FAILURE and check != "ok"
    for status in (
        "missing_image",
        "illegal_prior: indentation beyond near plane",
        "illegal_update: indentation beyond calibrated range",
        "initial_illegal",
    ):
        assert gate(status)[1:] == (status, "not_checked")
    accepted, status, check = gate()
    assert accepted is prior and status == check == "ok"
    # Legal proposals between two failures do not replenish the budget.
    for flag in (False, True):
        same, s, c = gate("ok", new=prior, enabled=flag, used=True)
        assert same is prior and s == "ok" and c == "not_checked"
    assert gate(used=True)[1] == j.NEAR_FAILURE
    delta = check_control(actor, a)
    low, ref = poses(a)
    x, mu = policy(actor, low[-1:], ref[-1:], accepted.cpu().numpy())
    np.testing.assert_array_equal(x[0, 12:], a["executed_tcp_action"][-1])
    np.testing.assert_array_equal(x[0, 6:12], a["reference_error"][t])
    base = Rotation.from_rotvec(ref[-1, 3:].numpy() * np.deg2rad(0.1)) * Rotation.from_quat(
        low[-1, [11, 12, 13, 10]].numpy()
    )
    tcp, _ = plug_to_tcp(np.tanh(mu[0]), base.apply(accepted[0, :3].cpu().numpy()))
    assert np.isfinite(tcp).all()
    return dict(
        seed=seed,
        index=t,
        prior=check,
        proposal=j.NEAR_FAILURE,
        actor_input_max_diff=delta,
        accepted_input=x[0].tolist(),
        offline_tcp=tcp.tolist(),
    )


def offline(stage):
    import torch
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    m = load_manifest()
    w = torch.load(SOURCE, weights_only=True, map_location="cpu")
    validate_round(w, 30)
    c = j.Config(**w["config"])
    _, enc, dec = j.load_model(j.DIRECTORY, "stability_temporal_best.pt", "cuda")
    models = dict(
        encoder=enc,
        decoder=dec,
        actor=j.Actor(c, True, w["actor_observation_profile"]).cuda(),
        critic=j.Critic(c, True, True).cuda(),
    )
    for k, model in models.items():
        model.load_state_dict(w[k])
        model.eval().requires_grad_(False)
    renderer = j.CandidateRenderer("cuda")
    with torch.no_grad():
        if stage == "check":
            records = [check_gate(j, models["actor"], renderer, s) for s in SEEDS]
        else:
            summarize(j, models, renderer)
    for k, model in models.items():
        assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
        verify_equal(w[k], model.state_dict())
    if stage == "check":
        print("OFFLINE_CHECK", records, flush=True)
        OUT.mkdir(exist_ok=False)
        manifest = dict(
            source=str(SOURCE),
            source_sha256=m["source_sha256"],
            setup=m["source_setup"],
            args=m["common"] + MODE,
            seeds=SEEDS,
            control="predicted",
            baseline=str(BASE),
            audit=str(AUDIT),
            max_rejections=1,
            checks=records,
            frozen_state_verified=True,
        )
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify_history(j, models, renderer, a, start):
    """Replay only the continuation, warming up the same causal window one frame at a time."""
    import torch
    from frozen_pose_source import poses

    enc, dec = models["encoder"], models["decoder"]
    d = {k: a[k] for k in ("available", "observed", "opening_m", "joint_position_m", "reference_m", "valid")}
    d.update(low=poses(a)[0].cuda(), images=torch.from_numpy(a["rgb"]))
    cache = {}
    for t in range(max(0, start - enc.cfg.history + 1), start):
        cache[t] = enc.frame_tokens(d["images"][t : t + 1].cuda(), d["low"][t : t + 1])[0]
    delta = []
    for t in range(start, len(a["pose_status"])):
        if a["proposal_status"][t] == "terminal":
            break
        prior = torch.as_tensor(a["online_pose"][t - 1 : t], device="cuda", dtype=torch.float32)
        new, status = j.advance(renderer, enc, dec, d, t, prior, cache, enc.cfg.history)
        assert status == a["proposal_status"][t].split(":")[0]
        if new is not None:
            diff = abs(new[0].cpu().numpy() - a["pose_candidate"][t])
            delta.append(float(diff.max()))
    return max(delta, default=0.0)


def frame(renderer, a, t):
    from pose_while_inserting.contact_masks import compare_masks
    from tracking_near_plane_audit import change

    obs, valid, avail = (a[k][t] for k in ("observed", "valid", "available"))
    gt = a["label_pose"][t]
    tick = a["physics_step"][t]
    r = dict(
        seed=int(a["seed"]),
        index=t,
        physics_step=tick,
        time_s=(tick - a["physics_step"][0]) / 240,
        proposal_status=a["proposal_status"][t],
        prior_recheck=a["prior_recheck"][t],
        status=a["pose_status"][t],
        rejected=a["rejected"][t],
        count=a["rejection_count"][t],
        opening_mm=1000 * a["opening_m"][t],
        **vector("joints_m", a["joint_position_m"][t], "LR"),
        **vector("gt_motion_m_rad", change(gt, a["label_pose"][t - 1])),
        **vector("obs_area", obs.sum((1, 2)), "LR"),
        **vector("ref", a["reference_error"][t]),
        **vector("previous", a["previous_action"][t]),
        arriving_depth_mm=a["edge_min_depth_m"][t - 1] * 1000,
        **{k: a[k][t - 1] for k in ("lip_N", "net_N", "hand_N", "inserted", "natural_last", "height_dist_m")},
    )
    if t < len(a["action"]):
        r.update(**vector("plug", a["policy_action"][t]), **vector("tcp", a["executed_tcp_action"][t]))
    for name, pose in (
        ("gt", gt),
        ("prior", a["online_pose"][t - 1]),
        ("proposal", a["pose_candidate"][t]),
        ("accepted", a["online_pose"][t]),
    ):
        if not np.isfinite(pose).all():
            continue
        diag = dict(**error(pose, gt), **vector("pose", pose, "xyzWXYZ"))
        if a["pose_status"][t] != "missing_image":
            v = probe(renderer, a, t, pose)
            diag.update(legal=v["candidate_valid"], reason=v["reason"], **vector("margin_um", v["minimum"], "LR"))
            if v["candidate_valid"]:
                c = compare_masks(obs, v["contact"], valid, avail, True, return_channels=False)
                diag.update(
                    cost=c["cost"],
                    **vector("area", v["contact"].sum((1, 2)), "LR"),
                    **vector("dice", c["dice"], "LR"),
                    **vector("boundary_px", c["boundary_px"], "LR"),
                )
        r.update({name + "_" + k: v for k, v in diag.items()})
    return r


def paired(seed, old, a, row):
    from tracking_near_plane_audit import change, rot

    n = int(row["steps"])
    base_n = len(old["action"])
    cut = int(row["reject_at"])
    pair = dict(
        seed=seed,
        baseline_actions=base_n,
        baseline_reason=str(old["reason"]),
        physical_handoff=row["physical_handoff"],
        reject_at=cut,
        rejections=row["rejections"],
        actions=n,
        action_delta=n - base_n,
        reason=row["reason"],
        success=row["reason"] == "success",
        inserted_final=row["inserted_final"],
    )
    if not n:
        return pair
    count = min(base_n, n, cut if cut >= 0 else n)
    diff = [error(x, y) for x, y in zip(a["online_pose"][:count], old["online_pose"][:count])]
    pair["max_translation_diff_mm"] = max(v["err_mm"] for v in diff)
    pair["max_angle_diff_deg"] = max(v["err_deg"] for v in diff)
    pair["same_rgb_before"] = np.array_equal(a["rgb"][:count], old["rgb"][:count])
    for k in ("online_pose", "policy_action", "executed_tcp_action", "reference_error", "label_pose"):
        if count:
            pair[k + "_max_abs_before"] = np.max(abs(a[k][:count] - old[k][:count]))
    pair.update(
        compared_actions=count,
        depth_mm=1000 * a["edge_min_depth_m"][-1],
        natural_last=a["natural_last"][-1],
        initial_opening_diff_um=1e6 * (a["opening_m"][0] - old["opening_m"][0]),
        initial_arm_max_rad=max(abs(a["arm_q"][0] - old["arm_q"][0])),
        **vector("initial_hand_m_rad", change(a["label_pose"][0], old["label_pose"][0])),
    )
    for k in ("label_pose", "tcp_in_fixture"):
        pair.update({"initial_" + k + "_" + s: v for s, v in error(a[k][0], old[k][0]).items()})
    x, y = [b["tcp_in_fixture"][0] for b in (a, old)]
    u, v = [b["label_pose"][0] for b in (a, old)]
    pair.update(
        initial_plug_F_mm=1000 * np.linalg.norm((x[:3] - y[:3]) + rot(x).apply(u[:3]) - rot(y).apply(v[:3])),
        initial_plug_F_deg=np.rad2deg(((rot(x) * rot(u)) * (rot(y) * rot(v)).inv()).magnitude()),
    )
    return pair


def plot(rows, cut, seed):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    xs = [r["index"] for r in rows]
    for ax, (key, title, names) in zip(
        axes.flat,
        [
            ("margin_um_L", "Left near margin (µm)", ("gt", "prior", "proposal", "accepted")),
            ("margin_um_R", "Right near margin (µm)", ("gt", "prior", "proposal", "accepted")),
            ("err_mm", "Translation error (mm)", ("prior", "proposal", "accepted")),
            ("err_deg", "Rotation error (deg)", ("prior", "proposal", "accepted")),
            ("dice_L", "Left Dice", ("gt", "prior", "accepted")),
            ("dice_R", "Right Dice", ("gt", "prior", "accepted")),
        ],
    ):
        for name in names:
            ax.plot(xs, [r.get(name + "_" + key, np.nan) for r in rows], ".-", label=name)
        if cut >= 0:
            ax.axvline(cut, color="k", ls="--")
        if "margin" in key:
            ax.axhline(0, color="k", ls=":")
        ax.grid(alpha=0.25)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(f"{seed}  |  observation index  |  " + (f"rejected at {cut}" if cut >= 0 else "no rejection"))
    fig.savefig(OUT / f"{seed}_history.png", dpi=145)
    plt.close(fig)


def summarize(j, models, renderer):
    with (OUT / "evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["seed"]) for r in rows] == list(SEEDS)
    events, post, windows, pairs = [], [], [], []
    notes = [
        "# 单次拒绝闭环验证",
        "",
        "固定原孔口 GT 第30轮权重，在线预测控制。每个开发 seed 只执行一次，禁止重复拒绝。GT 仅用于物理任务和事后对照。"
        "下标 t 从零起，表示已执行 t 个动作后的观测。载荷、深度和插入标志来自刚结束的动作，plug/tcp 是即将执行的命令。"
        "未接受的末帧没有控制位姿。非法渲染只记合法性和可用的几何余量，不把空返回当作真实接触面积。",
        "",
    ]
    for seed, row in zip(SEEDS, rows):
        assert row["frozen_state_verified"] == "True" and row["control_pose_source"] == "predicted"
        old, a = load(BASE, seed), load(OUT, seed)
        p = paired(seed, old, a, row)
        pairs.append(p)
        notes.extend(
            [f"## {seed}", "", f'历史 {p["baseline_actions"]} 动作，本次 {p["actions"]}，终止 {p["reason"]}。']
        )
        if not p["actions"]:
            continue
        t, n = p["reject_at"], p["actions"]
        assert 0 < n <= 255 and a["terminated"][-1] and not a["truncated"][-1] and a["next_value"][-1] == 0
        assert a["rejected"].sum() == int(t >= 0) and len(a["online_pose"]) == n + 1
        np.testing.assert_array_equal(a["rejection_count"], a["rejected"].cumsum())
        np.testing.assert_array_equal(a["proposal_status"][~a["rejected"]], a["pose_status"][~a["rejected"]])
        normal = ~a["rejected"][:n]
        np.testing.assert_array_equal(a["online_pose"][:n][normal], a["pose_candidate"][:n][normal])
        p["actor_input_max_diff"] = check_control(models["actor"], a)
        start = max(1, (t if t >= 0 else n) - 20)
        history = [frame(renderer, a, k) for k in range(start, n + 1)]
        windows.extend(history)
        plot(history, t, seed)
        last = history[-1]
        notes.extend(
            [
                f'交接手内平移差 {1000*p["initial_label_pose_err_mm"]:.4f} µm，旋转差 {p["initial_label_pose_err_deg"]:.6f}°。'
                f'比较前 {p["compared_actions"]} 个动作，预测位姿最大平移差 {p["max_translation_diff_mm"]:.6g} mm，最大角差 {p["max_angle_diff_deg"]:.6g}°，'
                f'Plug 与 TCP 归一化动作最大分量差分别为 {p["policy_action_max_abs_before"]:.6g}、{p["executed_tcp_action_max_abs_before"]:.6g}。',
                f'末次边缘深度 {p["depth_mm"]:.3f} mm，inserted={p["inserted_final"]}，natural_last={p["natural_last"]}，任务成功={p["success"]}。',
            ]
        )
        if t >= 0:
            assert 0 < t < n and a["rejected"][t] and a["proposal_status"][t] == j.NEAR_FAILURE
            assert a["prior_recheck"][t] == "ok" and a["pose_status"][t] == "ok"
            np.testing.assert_array_equal(a["online_pose"][t], a["online_pose"][t - 1])
            p["history_max_abs"] = verify_history(j, models, renderer, a, t)
            p["actions_from_rejection"] = n - t
            p["next_proposal_status"] = a["proposal_status"][t + 1]
            if t == len(old["action"]):
                p["trigger_pose_delta_max"] = np.max(abs(a["pose_candidate"][t] - old["pose_candidate"][t]))
            selected = history[t - start :]
            post.extend(selected)
            r = selected[0]
            assert r["accepted_legal"] and not r["proposal_legal"]
            events.append(
                dict(
                    r,
                    actions_before=t,
                    actions_after=n - t,
                    next_status=p["next_proposal_status"],
                    end_index=n,
                    end_reason=p["reason"],
                )
            )
            notes.append(
                f'拒绝观测 {t}（物理步 {r["physics_step"]}），右余量从复检的 {r["prior_margin_um_R"]:+.3f} 到提案 {r["proposal_margin_um_R"]:+.3f} µm。'
                f'保留估计误差 {r["accepted_err_mm"]:.3f} mm / {r["accepted_err_deg"]:.3f}°。左侧观测与接受估计的接触面积为 {r["obs_area_L"]:.0f} / {r["accepted_area_L"]:.0f} 像素。'
                f'接受估计与 GT 的 mask cost 分别为 {r["accepted_cost"]:.4f}、{r["gt_cost"]:.4f}。'
                f'使用保留估计和真实历史重放，提案最大分量差 {p["history_max_abs"]:.6g}。'
                f'从拒绝起执行 {n-t} 个动作，下一帧 {p["next_proposal_status"]}。'
            )
        else:
            notes.append("拒绝机会未使用。动作数变化不能归因于拒绝。")
        if last["proposal_status"].startswith("illegal_prior"):
            notes.append(
                f'上一估计在原帧右余量 {history[-2]["accepted_margin_um_R"]:+.3f} µm。开度变化 '
                f'{(last["opening_mm"]-history[-2]["opening_mm"])*1000:+.3f} µm 后，同一估计在新帧已不合法。'
            )

        if str(a["reason"]).startswith("illegal_"):
            notes.append(
                f'终止观测 {n} 右余量（µm）为 GT {last["gt_margin_um_R"]:+.3f}、上一估计 {last["prior_margin_um_R"]:+.3f}。'
                + (
                    f'新提案 {last["proposal_margin_um_R"]:+.3f}。'
                    if "proposal_margin_um_R" in last
                    else "先验已非法，无新提案。"
                )
            )
        notes.extend(["", f"![跟踪与接触]({seed}_history.png)", ""])
    write(OUT / "paired_summary.csv", pairs)
    write(OUT / "terminal_windows.csv", windows)
    write(OUT / "reject_events.csv", events)
    write(OUT / "post_reject.csv", post)
    notes.extend(["## 判断", "", f'触发 {len(events)}/2，成功 {sum(p["success"] for p in pairs)}/2。'])
    if events and all(e["actions_after"] == 1 and e["next_status"] == j.NEAR_FAILURE for e in events):
        notes.append("触发的回合仅延后一个动作失跟，未恢复跟踪或实现任务容错。未触发的回合不提供恢复效果证据。")
    notes.append("未验证成功回合无回归或新抓持泛化。保持原判据和默认权重，不扩大拒绝次数。")
    (OUT / "report.md").write_text("\n\n".join(s for s in notes if s) + "\n")
    print("REJECTION_SUMMARY", pairs, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "evaluate", "report"))
    stage = parser.parse_args().stage
    if stage == "evaluate":
        m = json.loads((OUT / "manifest.json").read_text())
        assert m["source_sha256"] == load_manifest()["source_sha256"] and m["seeds"] == list(SEEDS)
        assert m["frozen_state_verified"] and m["max_rejections"] == 1
        # Exclusive per-run reservation, including failed resets and interrupted attempts.
        (OUT / "attempted").touch(exist_ok=False)
        evaluate(SOURCE, OUT, MODE, list(SEEDS), "predicted")
        return
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        offline(stage)
    finally:
        app.close()


if __name__ == "__main__":
    main()
