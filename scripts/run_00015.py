"""Load AutoMate 00015, step for a finite duration, and check state reset."""
import argparse

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=120, help='Total physics steps; reset halfway (minimum 2).')
    parser.add_argument('--num-envs', type=int, default=None, help='Physical clones for fast-reset bench or parallel training')
    parser.add_argument('--rollout-actions', type=int, help='Global action target per PPO batch')
    parser.add_argument('--bridge-budget-50', action='store_true', help='Resume a supported Bridge benchmark to cumulative round 50')
    parser.add_argument('--rollouts', type=int, help='Number of batches in a bounded training run')
    parser.add_argument('--online-batch', type=int, default=8)
    parser.add_argument('--fragment-batch', type=int, default=4)
    parser.add_argument('--success-terminal', action='store_true', help='Terminate on the first precise success substep')
    parser.add_argument('--evaluate-continuing-policy', action='store_true', help='Explicitly evaluate continuing-task weights under success termination')
    parser.add_argument('--oracle-control', choices=('align','zero','axial','retreat','plug-pulses'), help='Fixed true-state feasibility controls for terminal evaluation')
    parser.add_argument('--oracle-batch', action='store_true', help='Archive one privileged behavior batch and stop before optimization')
    parser.add_argument('--frozen-control', choices=('gt', 'predicted'),
                        help='Training control pose for frozen-perception adaptation or its checkpoint')
    parser.add_argument('--joint-tactile', action='store_true', help='Train or evaluate the 18D Bridge policy with online predicted pose and joint perception updates')
    parser.add_argument('--privileged-actor', action='store_true', help='Use live simulator in-hand pose and frozen causal RGB encoder for Actor PPO/evaluation')
    parser.add_argument('--warm-start', help='Initialize all four networks from an explicit progress checkpoint')
    parser.add_argument('--fork-from', help='New training experiment: inherit weights, both Adam states and RNG streams')
    parser.add_argument('--reset-distribution', choices=('original', 'mixed', 'near_goal', 'bridge', 'success_neighborhood'), default='original')
    parser.add_argument('--log-force-only', action='store_true', help='Policy steps log plug/socket force crossings and retain other termination conditions')
    parser.add_argument('--train-dir', help='Independent progress PPO experiment directory')
    parser.add_argument('--probe-external-forces-every-iteration', action='store_true',
                        help='Use the TGS per-iteration external force setting for a signed Z diagnostic')
    parser.add_argument('--unified-com', action='store_true',
                        help='Use the COM-referenced Jacobian during reset IK and execution diagnostics')
    parser.add_argument('--reference-memory-check', action='store_true', help='Paired PGS reference hold, pulse and weak-contact diagnostic')
    parser.add_argument('--solver-probe', choices=('tgs-32-1', 'pgs-32-16'))
    parser.add_argument('--payload-probe', choices=('pos-z','neg-z','pos-x','neg-x','pos-y','neg-y','pos-ry','neg-ry','zero','rim'),
                        help='Nonzero Nominal action test with measured Plug load compensation')
    parser.add_argument('--zero-hold-factor', choices=('baseline', 'payload', 'velocity-fd', 'fixed-target'),
                        default='baseline', help='Change one controller input only during the zero-action diagnostic')
    parser.add_argument('--execution-trace', action='store_true', help='Evaluate only the selected execution mode with substep metrics')
    parser.add_argument('--resume', action='store_true', help='Continue completed rounds from this experiment checkpoint')
    parser.add_argument('--action-profile', choices=('tcp-centric', 'plug-centric'), default='tcp-centric')
    parser.add_argument('--reward-profile', choices=('sdf-progress', 'pose-progress', 'pose-progress-success10', 'joint-alignment', 'inserted-at-horizon'), default='sdf-progress')
    parser.add_argument('--progress-reward', action='store_true', help='Use signed changes in weighted SAPU score')
    parser.add_argument('--execution-mode', choices=('nominal','leaky','bounded-reference'), default='nominal',
                        help='Select Nominal, historical Leaky, or the bounded-reference diagnostic candidate')
    parser.add_argument('--execution-comparison', action='store_true',
                        help='Frozen paired physical diagnosis; requires an explicit progress evaluation')
    parser.add_argument('--checkpoint', help='Evaluate this physical policy checkpoint')
    parser.add_argument('--eval-seeds', type=int, nargs='+')
    parser.add_argument('--result-dir')
    parser.add_argument('--grasp-x-offset-mm', type=int, choices=(-1,0,1),
                        help='Evaluation only. Offset the CAD grip point in TCP X before physical closure.')
    parser.add_argument('--pose-update-mode', choices=('tracking','hold','fixed_prior','tactile_initial_hold','gt_initial_hold'),
                        help='Frozen predicted source evaluation. Hold a validated in-hand pose or track normally.')
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument('--relocalize-near-once', action='store_true',
                          help='Frozen source evaluation only. Direct CAD retrieval once at near-plane tracking loss.')
    recovery.add_argument('--reject-near-once', action='store_true',
                        help='Frozen predicted evaluation only. Reuse a revalidated prior once per episode on near-plane failure.')
    parser.add_argument('--control-pose-source', choices=('gt', 'predicted','fixed_prior','gt_initial_hold'),
                        help='Frozen 18D evaluation: use this pose for both Actor input and action mapping.')
    parser.add_argument('--pose-ablation', choices=('actor_gt','servo_pred','servo_gt'),
                        help='Frozen near-goal evaluation only; replace policy pose or action generator.')
    parser.add_argument('--pose-reference', help='Earlier checkpoint for same-trajectory perception comparison')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--joint-ppo', choices=('check', 'train', 'evaluate', 'slip-check', 'slip-recheck', 'continue', 'continue-eval', 'contact-timing', 'reach', 'reset-check', 'reward-check', 'hybrid-check', 'hybrid-train', 'hybrid-continue', 'hybrid-evaluate', 'hybrid-v2-train', 'hybrid-v2-continue', 'hybrid-v2-evaluate', 'near-hole-check', 'near-hole-train', 'near-hole-continue', 'near-hole-evaluate', 'near-hole-progress-check', 'near-hole-zero-hold', 'payload-motion-check', 'fast-reset-bench', 'near-hole-parallel-train', 'near-hole-parallel-evaluate', 'infra-original', 'infra-single', 'infra-initial', 'infra-trained', 'infra-double', 'infra-four', 'infra-regression', 'infra-activity'),
                      help='Check effort control, train the joint policy, or execute four fixed evaluation resets.')
    mode.add_argument('--sequences', action='store_true', help='Collect the fixed stage-B 12/4/4 physical resets.')
    mode.add_argument('--reset-frames', nargs='?', const='original', choices=['original','expanded','signed-grasp'], help='Record first perception frames after independent grasp preparations.')
    mode.add_argument('--mask-clip', choices=('calibration', 'holdout'), help='Record a synchronized RGB mask clip.')
    mode.add_argument('--observe-rgb', action='store_true', help='Observe compliant WS pads with GelSight proxy RGB.')
    mode.add_argument('--observe', action='store_true', help='Capture paired WS depth during grasp and release.')
    mode.add_argument('--touch', action='store_true', help='Touch the offset socket rim and retract.')
    mode.add_argument('--insert', action='store_true', help='Aligned gravity insertion of 00015.')
    mode.add_argument('--grasp', action='store_true', help='Gravity grasp of 00015; steps control lift duration.')
    mode.add_argument('--xense', action='store_true', help='Check mounted WS finger motion; steps per hold.')
    mode.add_argument('--fr3', action='store_true',
                        help='Run FR3 unloaded checks; --steps is the length of each of five phases.')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    inserted = args.reward_profile == "inserted-at-horizon"
    if args.frozen_control:
        train = (args.joint_ppo == "near-hole-parallel-train" and args.train_dir and args.resume
                 and not args.control_pose_source and args.rollouts == 40)
        evaluate = args.joint_ppo == "near-hole-parallel-evaluate" and args.checkpoint
        if not (inserted and (train or evaluate)) or any((args.joint_tactile, args.privileged_actor, args.oracle_control,
                args.pose_ablation, args.evaluate_continuing_policy, args.bridge_budget_50, args.log_force_only)):
            parser.error("--frozen-control requires original-hole adaptation or evaluation")
    oracle_inserted = inserted and args.privileged_actor
    if inserted and not ((args.joint_tactile or oracle_inserted or args.frozen_control) and args.progress_reward and args.success_terminal
                         and args.action_profile == "plug-centric" and args.reset_distribution == "original"
                         and args.execution_mode == "bounded-reference"):
        parser.error("inserted-at-horizon requires original near-hole GT or joint tactile control")
    if args.joint_tactile:
        train = args.joint_ppo == 'near-hole-parallel-train' and args.resume and args.train_dir and args.rollouts == 60
        evaluate = args.joint_ppo == 'near-hole-parallel-evaluate' and args.checkpoint
        if not ((train or evaluate) and args.action_profile == 'plug-centric' and args.success_terminal
                and args.progress_reward and (inserted or (args.reset_distribution == 'bridge' and args.reward_profile == 'joint-alignment'))
                and (evaluate or not args.control_pose_source)
                and not any((args.privileged_actor, args.pose_ablation, args.oracle_control,
                             args.log_force_only, args.evaluate_continuing_policy, args.bridge_budget_50))):
            parser.error('--joint-tactile requires a supported 18D training or evaluation configuration')
    reference_policy = (args.execution_mode == 'bounded-reference' and (args.privileged_actor or args.joint_tactile or args.frozen_control)
                        and (inserted or args.reset_distribution in ('bridge', 'near_goal', 'success_neighborhood')))
    if args.action_profile == 'plug-centric' and (not reference_policy or args.joint_ppo not in
            ('near-hole-parallel-train', 'near-hole-parallel-evaluate')):
        parser.error('Plug-centric policy requires bounded-reference training or evaluation')
    if args.success_terminal and not reference_policy:
        parser.error('Success termination requires the bounded-reference privileged policy')
    if (args.evaluate_continuing_policy or args.oracle_control) and not (args.success_terminal and args.checkpoint):
        parser.error('Diagnostic overrides require explicit success-terminal evaluation')
    if args.execution_mode == 'bounded-reference' and not (args.reference_memory_check or reference_policy):
        parser.error('Use bounded-reference with the reference probe or privileged success neighborhood')
    if args.reference_memory_check and not (
        args.joint_ppo == 'payload-motion-check' and args.unified_com and args.solver_probe == 'pgs-32-16'
        and args.payload_probe in ('pos-z', 'neg-z', 'zero', 'rim') and args.execution_mode != 'leaky'
        and args.num_envs in (None, 1)
    ):
        parser.error('Reference check requires single-env unified COM PGS 32/16 with zero, signed Z, or rim')
    if args.probe_external_forces_every_iteration and args.payload_probe not in ('pos-z', 'neg-z'):
        parser.error('--probe-external-forces-every-iteration requires a signed Z payload probe')
    if args.unified_com and not (args.fr3 or (args.payload_probe and args.solver_probe)):
        parser.error('--unified-com requires a solver diagnostic or the unloaded FR3 check')
    if args.solver_probe and (not args.payload_probe or args.probe_external_forces_every_iteration or
                              (not args.unified_com and args.payload_probe not in ('pos-z', 'neg-z'))):
        parser.error('Solver comparison uses signed Z; acceptance probes require --unified-com')
    if args.payload_probe in ('pos-y', 'neg-y', 'pos-ry', 'neg-ry', 'zero') and not args.unified_com:
        parser.error('This acceptance probe requires --unified-com')
    if bool(args.payload_probe) != (args.joint_ppo == 'payload-motion-check'):
        parser.error('Select --joint-ppo payload-motion-check and one --payload-probe together')
    if args.zero_hold_factor != 'baseline' and args.joint_ppo != 'near-hole-zero-hold':
        parser.error('--zero-hold-factor applies only to the zero-action diagnostic')
    if min(args.online_batch,args.fragment_batch)<1 or (args.resume and args.joint_ppo!='near-hole-parallel-train'):
        parser.error('Positive execution batch sizes and an explicit parallel training mode are required for resume')
    if args.reward_profile in ("pose-progress-success10", "joint-alignment", "inserted-at-horizon") and not (
        (inserted or args.reset_distribution == "bridge") and args.execution_mode == "bounded-reference"
        and (args.joint_ppo == "near-hole-parallel-evaluate" or
             (args.resume and args.num_envs == 64 and args.rollouts == (40 if args.frozen_control else 60 if args.joint_tactile else 30 if oracle_inserted else 50 if args.bridge_budget_50 else 10) and args.rollout_actions == 4096))
    ):
        parser.error("success10 requires its bounded-reference bridge training budget")
    if args.reward_profile in ("pose-progress", "pose-progress-success10", "joint-alignment") and not (args.progress_reward and args.success_terminal and (args.privileged_actor or args.joint_tactile)):
        parser.error("pose-progress requires privileged success-terminal progress PPO")
    if args.progress_reward and args.joint_ppo not in ("near-hole-parallel-train", "near-hole-parallel-evaluate", "near-hole-progress-check"):
        parser.error("--progress-reward requires a near-hole PPO mode")
    if args.progress_reward and args.joint_ppo == "near-hole-parallel-evaluate" and not args.checkpoint:
        parser.error("Progress evaluation requires an explicit checkpoint and seed list")
    if args.train_dir or args.warm_start or args.fork_from:
        if not (args.joint_ppo == "near-hole-parallel-train" and args.progress_reward and args.train_dir
                and sum(map(bool, (args.warm_start, args.fork_from, args.resume))) == 1):
            parser.error('Use --train-dir with one of --warm-start, --fork-from or --resume for progress PPO training')
    if args.reset_distribution == 'success_neighborhood':
        if not args.privileged_actor or not (args.checkpoint or args.resume):
            parser.error('Success neighborhood requires privileged evaluation or resume from its initialized checkpoint')
    elif args.reset_distribution != 'original' and not (args.success_terminal and args.reset_distribution in ('near_goal','bridge')):
        expected = 'near-hole-parallel-train' if args.reset_distribution == 'mixed' else 'near-hole-parallel-evaluate'
        if args.joint_ppo != expected or not args.progress_reward or args.log_force_only or args.execution_mode != 'nominal':
            parser.error('Mixed training and near-goal evaluation require Nominal progress PPO with force termination')
    evaluation = None
    if any((args.checkpoint, args.eval_seeds, args.result_dir, args.pose_reference)):
        if args.joint_ppo != 'near-hole-parallel-evaluate' or not all((args.checkpoint, args.eval_seeds, args.result_dir)):
            parser.error('Explicit fast evaluation requires checkpoint, eval-seeds and result-dir')
        if len(set(args.eval_seeds)) != len(args.eval_seeds):
            parser.error('Evaluation reset seeds must be distinct')
        evaluation = (args.checkpoint, args.eval_seeds, args.result_dir, args.pose_reference, args.pose_ablation)
    if args.bridge_budget_50 and not (
        args.joint_ppo == 'near-hole-parallel-train' and args.resume and args.train_dir
        and args.reset_distribution == 'bridge'
        and (args.reward_profile == 'pose-progress' or
             (args.reward_profile == 'joint-alignment' and args.action_profile == 'plug-centric'))
        and args.execution_mode == 'bounded-reference' and args.rollouts == 50
        and (args.num_envs, args.rollout_actions, args.online_batch, args.fragment_batch) == (64, 4096, 8, 4)
    ):
        parser.error('--bridge-budget-50 requires a supported bridge configuration and --resume --rollouts 50')
    if args.oracle_batch and not (args.privileged_actor and args.fork_from and args.rollouts == 1
                                  and args.num_envs == 64 and args.rollout_actions == 4096 and args.train_dir):
        parser.error('--oracle-batch requires one 4096-action privileged fork with 64 slots')
    if args.privileged_actor:
        train = args.joint_ppo == 'near-hole-parallel-train' and args.train_dir and (args.fork_from or args.resume) and (oracle_inserted or args.reset_distribution in ('mixed', 'success_neighborhood') or (args.success_terminal and args.reset_distribution in ('near_goal','bridge')))
        if not (train or evaluation) or not args.progress_reward or (args.execution_mode != 'nominal' and not reference_policy) or args.log_force_only or args.pose_ablation or args.pose_reference or args.execution_trace or args.execution_comparison:
            parser.error('--privileged-actor requires a mixed training fork/resume or explicit Nominal progress evaluation')
        if evaluation:
            evaluation = (*evaluation[:4], 'privileged_actor', args.evaluate_continuing_policy, args.oracle_control)
    if args.frozen_control and evaluation:
        evaluation = (*evaluation[:4], 'frozen_adaptation', False, None, args.control_pose_source or args.frozen_control,
                      args.frozen_control)
    elif args.joint_tactile and evaluation:
        evaluation = (*evaluation[:4], 'joint_tactile', False, None, args.control_pose_source or 'predicted')
    elif args.control_pose_source:
        if not (evaluation and args.privileged_actor and not args.oracle_control and not args.evaluate_continuing_policy):
            parser.error('--control-pose-source requires explicit frozen privileged policy evaluation')
        evaluation = (*evaluation, args.control_pose_source)
    if (args.control_pose_source == 'gt_initial_hold') != (args.pose_update_mode == 'gt_initial_hold'):
        parser.error('GT initialization requires matching pose source and update mode')
    if args.pose_update_mode == 'gt_initial_hold' and args.grasp_x_offset_mm is None:
        parser.error('GT initialization is restricted to the grasp X evaluation')
    if args.grasp_x_offset_mm is not None and not (
            args.pose_update_mode in ('fixed_prior','tactile_initial_hold','gt_initial_hold')
            and args.privileged_actor and args.reset_distribution == 'original'):
        parser.error('Grasp X offsets require the frozen original-hole single-localization evaluation')
    fixed_prior = None
    if (args.control_pose_source == 'fixed_prior') != (args.pose_update_mode == 'fixed_prior'):
        parser.error('Fixed prior requires matching pose source and update mode')
    if args.pose_update_mode in ('fixed_prior','tactile_initial_hold','gt_initial_hold') and args.relocalize_near_once:
        parser.error('Single localization evaluations exclude relocalization')
    if args.pose_update_mode and (args.reject_near_once or
                                  (args.pose_update_mode == 'hold' and not args.relocalize_near_once)):
        parser.error('Explicit tracking modes exclude rejection and hold requires --relocalize-near-once')
    if (args.reject_near_once or args.relocalize_near_once or args.pose_update_mode) and not (
            evaluation and oracle_inserted and args.control_pose_source in ('predicted','fixed_prior','gt_initial_hold')
            and not any((args.execution_trace, args.execution_comparison, args.pose_reference, args.log_force_only))):
        parser.error('Near-plane recovery requires frozen source evaluation with predicted control and original protections')
    if args.relocalize_near_once or args.pose_update_mode:
        from pathlib import Path
        from frozen_adaptation import SOURCE, load_manifest
        if Path(args.checkpoint).expanduser().resolve() != SOURCE.resolve():
            parser.error('Tracking evaluation requires the original-hole source round_30.pt')
        load_manifest()  # Check the pinned source digest before starting Kit.
        if args.pose_update_mode == 'fixed_prior':
            from fixed_grasp_prior import locked_pose
            fixed_prior = locked_pose()
    if args.pose_ablation and not (evaluation and args.reset_distribution == 'near_goal' and
            not (args.execution_trace or args.execution_comparison or args.pose_reference)):
        parser.error('--pose-ablation requires an explicit near-goal deterministic evaluation')
    if args.steps < 2:
        parser.error('--steps must be at least 2')
    if args.num_envs is not None and (args.num_envs < 2 or args.joint_ppo not in ("fast-reset-bench","near-hole-parallel-train")):
        parser.error("--num-envs requires a parallel run with at least two slots")
    if args.joint_ppo == "near-hole-parallel-train":
        if not all(x is not None and x > 0 for x in (args.rollouts,args.rollout_actions)):
            parser.error("parallel training requires explicit positive --rollouts and --rollout-actions")
    elif args.rollouts is not None or args.rollout_actions is not None:
        parser.error("rollout budgets apply to near-hole-parallel-train")
    if args.execution_trace and args.execution_comparison:
        parser.error('Choose either a single-mode trace or the paired comparison')
    if (args.execution_comparison or args.execution_trace) and not (evaluation and args.progress_reward and not args.pose_reference):
        parser.error('Execution comparison requires a progress evaluation without a pose reference')
    observe = bool(args.joint_ppo) or args.sequences or args.reset_frames or args.observe or args.observe_rgb or bool(args.mask_clip)
    if observe and not args.enable_cameras:
        parser.error('WS observation requires --enable_cameras')
    launcher = AppLauncher(args, fast_shutdown=False)
    app = launcher.app
    stop_reason = None
    try:
        if args.fr3 or args.xense or args.grasp or args.insert or args.touch or observe:
            from pose_while_inserting.fr3 import run_scene
            stop_reason = run_scene(app, args.steps, args.device, action_profile=args.action_profile, success_terminal=args.success_terminal, zero_hold_factor=args.zero_hold_factor, payload_probe=args.payload_probe, reference_memory_check=args.reference_memory_check, solver_probe=args.solver_probe, unified_com=args.unified_com, probe_external_forces=args.probe_external_forces_every_iteration, xense=args.xense, grasp=args.grasp, insert=args.insert, touch=args.touch, observe=observe, sequences=args.sequences, joint_ppo=args.joint_ppo, num_envs=args.num_envs, reward_profile=args.reward_profile, progress_reward=args.progress_reward or args.joint_ppo=="near-hole-progress-check", evaluation=evaluation, reject_near_once=args.reject_near_once, relocalize_near_once=args.relocalize_near_once, pose_update_mode=args.pose_update_mode, fixed_prior=fixed_prior, grasp_x_offset_mm=args.grasp_x_offset_mm, execution_mode=args.execution_mode, reset_distribution=args.reset_distribution, log_force_only=args.log_force_only, training_paths=(args.train_dir,args.warm_start or args.fork_from,bool(args.fork_from),args.privileged_actor,args.oracle_batch,args.bridge_budget_50,args.joint_tactile,args.frozen_control) if args.train_dir else None, execution_comparison="trace" if args.execution_trace else args.execution_comparison, rollout_budget=(args.rollouts,args.rollout_actions,args.online_batch,args.fragment_batch,args.resume), rgb=bool(args.joint_ppo) or args.sequences or args.reset_frames or args.observe_rgb or bool(args.mask_clip), mask_clip=args.mask_clip, reset_frames=args.reset_frames)
        else:
            from pose_while_inserting.automate_00015 import run_scene
            run_scene(app, args.steps, args.device)
    finally:
        from isaaclab.sim import SimulationContext
        import gc
        sim = SimulationContext.instance()
        # 5.1 tensor views can outlive Kit via retained articulation data in a torch process.
        # Keep the shared handle until the stage's invalidation callbacks have completed.
        tensor_view = sim.physics_sim_view if args.joint_ppo and sim is not None else None
        # Unsubscribe the interactive STOP loop, then invalidate physics views.
        SimulationContext.clear_instance()
        if sim is not None:
            sim.stop()
            sim.clear_all_callbacks()
        del sim
        # Stage-close callbacks must release tensor views while PhysX is still loaded.
        app.context.close_stage()
        app.update()
        gc.collect()
        if tensor_view is not None:
            # Drop the native binding while omni.physx.tensors is still loaded.
            # SimulationView.invalidate() alone retains this binding in Isaac Sim 5.1.
            tensor_view._backend = None
        app.close()
    print('APP_CLOSED', flush=True)
    if stop_reason:
        raise SystemExit(stop_reason)


if __name__ == '__main__':
    main()
