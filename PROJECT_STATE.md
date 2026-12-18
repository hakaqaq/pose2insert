# PROJECT_STATE.md

**2026-12-18，near-hole-online-pose-ablation-v1 原孔口冻结闭环初筛已完成，tactile-encoder-domain-robustness-v1 保持暂停。无运行队列，未经新指令不恢复。** 先读 [AGENTS.md](AGENTS.md)，再读本页，按实验名或下列章节名查 [README.md](README.md)。README 的“当前”“下一步”和命令以各节记录时点为准。不要由历史命令自动恢复训练或采集。

## 当前要解决的问题

当前研究问题是持续触觉六维位姿估计对 AutoMate 00015 完整插入控制的实际价值。保留第 255 动作自然末帧 inserted 作为主要成功判据，P1/P2/P3 仅作辅助。按实际物理装配的插入成功率、最终精度、接触质量和控制稳定性评价。历史双侧触觉、CAD、连续手内六维位姿估计和 Pose Estimation 与 Insertion Policy 联合优化是方法。显式预测位姿连接 18D Actor，估计 ADD 只作解释，必须与真实 Plug 相对装配目标的误差分开。独立 Ry 研究已结束。

连续 X 监督把五档首帧 ADD 从 96.46 降至 59.29 µm。同数据下完整二次读出为 65.52 µm。单轴实验确认强正则压低真实 Ry 响应，降低正则也会放大多轴串扰，尤其是弱二次核的 Rx 及 Rx×Rz。配对实验显示背景一致性可缓解弱正则下的串扰，等权加入响应项没有稳定改善定位。独立神经残差实验显示 SiLU 提高跨位置 Ry 响应，但末轮近零误差与 Rx×Rz 串扰上升，未改善五档 ADD。继续保留原连续 B 线性头作离线参照。旋转、平移和近零稳定性仍存在权衡。上述感知比较均来自既有归档。冻结闭环整合之后，单次更新分支已完成真实随机采样和三种模式各一次 PPO 参数更新。随后锁定首帧，在原 H5 闭环归档上对五种时序模块做小预算监督比较。时序搜索暂停，继续使用原来的两层 Cross-Attention。已回到显式六维估计和插入策略的联合优化，完成单环境两批工程验证、更新后的冻结归因、三组持续训练比较及离线归因。未启动正式大规模训练，未替换部署路径。

## 在哪里工作

- 实际 Git 仓库在 SSH 别名 `rlc123` 的 `/home/rlc123/pose_while_inserting`。远端 `origin` 为 [hakaqaq/pose2insert](https://github.com/hakaqaq/pose2insert)，分支 `main`。工作站 `/home/easonwang` 和临时拷贝不作仓库或权重真源。
- 连续监督提交 `08283b3` 之后的 `34173ab` 仅整理交接文档。之后 `05a0814` 完成非线性六维对照。单轴正则化实验提交为 `a4a9031`。配对监督实验提交为 `4582c5e`。神经残差实验提交为 `e2a0519`。冻结整合提交为 `c5648c8`。Memory 单次 PPO 更新提交为 `03e681c`。时序离线消融提交为 `888754f`。两批连续 PPO 提交为 `876867a`。冻结归因提交为 `da26ec2`。持续受控训练提交为 `306335b`。离线归因开始时 main 和 origin/main 同为 `306335b`，工作树干净。新会话以现场为准，勿回退到记录中的旧提交。
- 4090 D 机器使用已有 Conda `pose2insert`，Python 3.11.18，PyTorch 2.7.0+cu128，Isaac Sim 5.1.0（`~/isaacsim`），Isaac Lab v2.3.2（`~/IsaacLab`）。环境接入、版本与激活提示见 README “当前机器与版本”至“实际验证结果”。以下只查看状态。

```bash
ssh rlc123
cd /home/rlc123/pose_while_inserting
git status -sb
git log -5 --oneline
git remote -v
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
J=$HOME/.cache/pose_while_inserting/joint-ppo
R=$J/tactile-near-hole-frozen-perception-v1
V=$R/grasp-initial-continuous-supervision-v1
N=$R/grasp-initial-nonlinear-6d-v1
U=$R/grasp-initial-ry-regularization-v1
W=$R/grasp-initial-ry-paired-supervision-v1
T=$R/grasp-initial-ry-neural-decoder-v1
O=$J/joint-pose-insertion-reintegration-v1
P=$J/joint-memory-ppo-update-v1
X=$J/tactile-temporal-encoder-ablation-v1
H=$J/joint-memory-ppo-controlled-training-v1
K=$J/joint-memory-ppo-controlled-attribution-v1
D=$J/joint-memory-ppo-actor-lr-v1
E=$J/tactile-encoder-representation-probe-v1
DR=$J/tactile-encoder-domain-robustness-v1
cat "$DR/paused.json"
tail -5 "$D/queue.log"
cat "$K/summary.log"
head -4 "$K/matrix.csv" "$K/effects_stats.csv"
cat "$H/counts.csv" "$H/paired_rep.csv"
tail -4 "$H/report-recovery.log"
Y=$J/joint-memory-ppo-multibatch-v1
Z=$J/joint-memory-pose-policy-attribution-v1
cat "$Z/queue.log" "$Z/checks.csv"
head -n 4 "$Z/arms.csv" "$Z/contrasts.csv"
cat "$Y/boundaries.csv" "$Y/costs.csv" "$Y/conflict.csv"
cat "$Y/episodes.csv" "$Y/fixed.csv"
cat "$X/cost.json"
head -n 3 "$X/paired.csv"
cat "$P/full.json" "$P/changes.csv" "$P/fixed.csv"
cat "$O/manifest.json" "$O/summary.csv" "$O/seed_pairs.csv"
grep -E '^(ATTEMPT|RESULT|BATCH_COMPLETE)' "$O/physical.log"
```

物理入口为 `scripts/run_00015.py`，模型和环境包在 `source/pose_while_inserting/pose_while_inserting/`，下文模块名相对此目录。历史 64 环境训练常用 4,096 动作目标、online batch 8、fragment batch 4，分片可能超额。训练入口 `scripts/train_inserted_joint.sh` 会实际启动训练和评估。近期离线头沿用 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2` 静态渲染与冻结编码，Ridge 用 CUDA 双精度，独立神经残差头用 CUDA FP32。部分离线脚本会加载 Kit 或在导入时读取缓存，单纯查结果可直接读 CSV。

## 机器人、坐标与前向路径

1. **物理交接**　FR3 + Franka Hand，双侧 XENSE G1-WS，A 安装，名义接触片向指尖偏置 7 mm。有重力闭合、预载、稳定窗口和快速原孔口交接。触觉为仿真名义胶面和 GelSight R1.5 外观代理，实物材料、光学、实时性未验证。原随机放置 TCP X ±0.09 mm、Y=0、Z=7±0.18 mm、局部 Ry ±0.08°。扩大 X 在闭合前加偏移，不改变后续随机流。孔口 XY 各 ±0.5 mm、旋转向量各分量 ±1°、倾斜后最低点距顶面 1 mm。见 `automate_00015.py`、`grasp_00015.py`、`ppo_env.py`、`ws_observation.py`。此处“物理”均指真实执行的仿真轨迹。
2. **位姿**　Fixture/Socket 系记 F，P 在下标中指原始 Plug CAD。手内位姿 `T_TCP_P=(R,p)` 把 CAD 点映到 TCP，装配位姿 `T_F_P=T_F_TCP T_TCP_P`。归档 xyz 为米，四元数 wxyz。旋转误差取 TCP 系左乘对数，复合用弧度，表中角度用度。抓持点 `r=(0,0,0.0395) m`，`g=p+Rr`。旋转力臂使 p 的运动可远大于 g。ADD 为 16,384 个同序 CAD 点平均欧氏距离，另报实体插入端中心和 64 点前导边缘。不要混用 Critic/辅助 SDF 的 64 点或奖励的 1,000 点。
3. **共享 Encoder**　`first_frame_pose.py` 读取双侧 RGB 及 low 21 维（7 关节、Fixture 下 TCP 7、开度 1、上一实发动作 6）。ImageTokens CNN、空间位置和侧别、机器人 token → 单帧 spatial Transformer → 两层带 lag 的 temporal Cross-Attention → LayerNorm。M 为 396 个空间 token 加 1 个机器人 token，每个 128 维。空间 token 已融合机器人状态。首帧只有本帧，`sequence_pose.memory_at` 维护最多 30 帧因果缓存。
4. **原在线预测**　`candidate_00015.py`、`contact_masks.py`、`inhand_library.retrieve_top8` 按当前左右关节、reference、valid 等渲染 2,528 项库并按几何 Mask 评分、去重。首帧 `first_frame_training.two_passes` 在同一 M 上两轮精化，PoseDecoder 从 observed/rendered/difference、候选位姿与开度、M 回归六维增量，平移尺度 1 mm、旋转 1°，合法终点按几何评分选取。默认后续 `sequence_pose.advance` 用自身上一预测作 prior，每帧一次更新。旧 Bridge 的 RGB 排序、拒绝、重定位和各类保持都不是默认。近裁面非法 prior 可能没有新提案。
5. **18D 闭环**　`joint_ppo.collect` → `Actor.policy_input`，由 `T_goal⁻¹ T_F_TCP T_TCP_P` 得到 6 维装配误差，加 6 维有界参考误差和 6 维上一实发 TCP 动作。没有直接的 128 维 z 拼接。该手内变换同时进入 `plug_action.plug_to_tcp`。六维 Plug-centric 命令经 bounded-reference 和 OSC 执行，PGS 32/16、统一 COM、载荷补偿，48 Hz 策略对应最多 5 个 240 Hz 子步。Critic 可用特权状态和 SDF。训练、恢复见 `fast_parallel.py`、`task_checkpoint.py`。
6. **成功**　近期原孔口任务使用 `original`、`inserted-at-horizon`，交接须合法且未插入。第 255 动作最后子步仍满足原关键点与高度 inserted 且无保护失败才成功。保留 Capture、对齐、滑移（抓持点 0.60 mm 或转角 2°）、过载（合力 4 N 或法向和 6 N）、手部碰撞等保护。瞬时 inserted 仅记录。旧横向 0.15 mm、轴向 0.20 mm、旋转 0.25° 与保持 0.1 s 不作该协议的验收门槛。

## 不要混用的权重与分支

下列路径相对上文 `$J`。实验分支是缓存子目录，并非 Git 分支。未自动发布任何新部署模型。

|用途|身份与现场状态|
|---|---|
|README 开头保留的工作基线|`nominal-progress-v1/round_05.pt`，Nominal + OSC、差分 SDF+SAPU、原网络及 4/6 N 保护。不能用近期实验默认替换。|
|历史感知与 Bridge|`oracle-bridge-task-relative18-v1/round_10.pt` 是旧 18D 严格 Bridge 及冻结诊断来源。`oracle-bridge-task-relative18-budget50-v1/round_30.pt` 按用户要求停在 30。历史“冻结 B”随实验指代，须核对各节权重与排名配置。|
|**近期统一源策略**|`oracle-near-hole-inserted-from-zero-v1/round_30.pt`。Actor/Critic 从零和空 Adam 开始，继承模板感知并冻结，`--privileged-actor` GT 控制训练。确认源配置及 after/evaluation.csv 见 README “原孔口 18D 在线预测与冻结感知适应”。在线预测评估显式指定 `--control-pose-source predicted`。current Encoder、H5 和同帧 Actor 分析都沿用该源。|
|联合训练，已停止|`--joint-tactile` 更新感知与控制。严格 Bridge 在 `tactile-bridge-task-relative18-joint30-v1/round_35.pt` 停止。原孔口 `tactile-near-hole-inserted-joint30-v1/round_58.pt` 在新增 28 轮后停止，GT/预测均 0/4、都滑移。均非近期初始化。|
|冻结感知适应，已完成|`$R/{2400001,4400001}/{gt,predicted}/round_40.pt`。两种 `--frozen-control` 都只更新 Actor/Critic，保留在线历史。GT 续训和预测适应按相同预测输入评价，两个重复分别同为 12/16、13/16，无明确额外净收益。|
|连续两批工程验证|共同起点 `$P/round_30.pt`，两组独立结果 `$Y/{stop,joint}/round_{31,32}.pt`。新 31、32 各代表一次更新。不能混用 `$P/{stop,joint}/round_31.pt`、原 58 或时序消融读出。|
|离线研究头|H5 有独立显式 `h5_initial_hold` 闭环评估。连续 B 与五折均值动态 C、D 已在新的冻结实验中显式接入。严格折外头仅作历史复现。原 GG-balanced、核读出与 Ry 头未部署。禁止把不同实验的 A/B/C/D/L 字母直接对应。|

## 归档索引与数据边界

以下实验目录均相对 `$R`，读代码在 `scripts/`。先用归档表、清单和脚本里的路径函数定位文件。物理尝试均已消费，禁止重试或补样。历史 README 是详细命令、逐 seed 结果及控制变量的索引，不能把其中首次启动命令当作查询命令。

|目录|主要数据与读取入口|
|---|---|
|`fixed-grasp-prior-ablation-v1`|`calibration.json`。由 2400001/gt 第 31–40 轮 `action_round_NN.npz` 每独立 seed 首动作前的 label_pose 得到平移均值和 SO(3) 内在均值。217 个训练抓持只做标定，不假定有完整 RGB。见 `fixed_grasp_prior.py`。|
|`grasp-x-generalization-v1` 等|1973000–1973007，72 次，触觉组 17 个合法首帧（0/−1/+1 为 6/5/6）。加上固定先验消融的 14 个正常帧为历史诊断 31 帧，20 个 seed。用 `grasp_x_single_frame.load_frames()`。|
|`grasp-x-selective-supervision-v1`|`locked.npz[current_H5]`、各 Encoder 的 .npy。48/8 个抓持提供合成 train/validation 上下文，区别于 217 抓持。见 `grasp_x_selective.py`。原 48/8/8 和探针资格记录另见 README 相关章节及 `$J/oracle-bridge-task-relative18-v1/memory-qualification-v1/`。|
|`grasp-x-nonlinear-readout-v1`|`<group>/<seed>/frame.npz`、handoffs.csv、locked.npz。1974000–1974031，0、±0.5、±1 mm，160 次仅交接，无策略动作。144 合法帧、30 个 seed，27 个五档齐全。用 `grasp_x_nonlinear.py`。|
|`grasp-x-h5-closed-loop-v1`|`<zero或minus或plus>/<A或B或L>/<seed>/eval_<seed>.npz` 与 record.json。1975000–1975031，288 次，A 固定、B 原定位、L 单次 H5 各 87 条合法轨迹。用 `grasp_x_h5_closed_loop.py`、`grasp_x_h5_temporal.paths(k)`。|
|`grasp-x-h5-temporal-replay-v1`、`grasp-dynamic-pose-readout-v1`|前者 motion、pred 和 protection.csv，后者 manifest.json、context、features、weights、oof、curves。例 `oof/plus_L_1975000.npz`，键 fold、C、D。用 `grasp_dynamic_pose.py`、`grasp_dynamic_attribution.archived(i)` 取运动、同源 H5 首帧与锁定 C/D，检查对应 seed 属于 test。|
|`grasp-dynamic-pose-attribution-v1`|`grasp_dynamic_attribution.py` 的 point_terms、commands 复用同点几何和冻结 Actor 同帧重算，切勿执行反事实动作。|
|`grasp-initial-6d-readout-v1`、`grasp-initial-x-ry-attribution-v1`|前者 design.npz、banks、locked.npz、frames，见 `grasp_initial_6d.py`。后者 samples、motion，见 `grasp_initial_x_ry.py`，含 8 个验证上下文和五档 144 帧八组合反事实。|
|`grasp-initial-continuous-supervision-v1`|`grasp_initial_continuous.py`。先查 manifest.json、selection.json、frames_means.csv、dense_means.csv、response_means.csv、motion_means.csv、各 *_pairs / *_ci。B 主对照取 `locked.npz[current_B_fixed]`，区别于 selected。训练分片是复用旧 banks 加 index/extra 的去重存储，按 assemble() 恢复，不能把 extra 当完整 B。|
|`grasp-initial-nonlinear-6d-v1`|`grasp_initial_nonlinear.py`。current.npy 是连续 B 的有序支持库，current.npz 中 A 是上轮 B 固定 λ 的线性系数，B 是归一二次核系数，D 只把 Ry 换成 Q。Qsel、Qraw、Qrawsel、Qdf 独立。先读 locked.json、scores.csv、frames / ry / dense / motion 的 *_means、*_pairs 和 *_ci。直接读文件不运行脚本，fit 会拟合，其他阶段会写归档。|
|`grasp-initial-ry-regularization-v1`|`grasp_initial_ry_regularization.py`。直接读 manifest.json、locked.json、curves.csv、frames / effects / motion 的均值、配对和区间。使用上行有序支持库和固定线性五轴。本轮 npz 保存 Ry 系数和验证预测。validate 只读复核，fit 拟合单轴，其他阶段写归档。|
|`grasp-initial-ry-paired-supervision-v1`|`grasp_initial_ry_paired.py` 复用上行脚本的归因、重放、统计和合法性检查。直接读 manifest、locked、summary.csv 和各表。design.npz 保存配对几何，train/ 是配对训练逐上下文特征。reproduce 只读，plan 要求新目录，train_inputs 静态渲染，fit 只拟合 Ry，其余阶段写结果。|
|`grasp-initial-ry-neural-decoder-v1`|`grasp_initial_ry_neural.py`。直接读 manifest.json、locked.json、epochs.csv、summary.csv、stability.csv、frames_ci.csv、motion_means.csv 等。runs/ 为独立头，依赖连续 B。plan 需要新目录，train 训练，其他阶段写评价，均无需重跑。|

三套首帧分别报告，重复研究后均属于诊断归档。闭环主要来源 L 仅 87 条，30 个基础 seed，22,185 个动作前状态。A/B 为跨控制检查。三来源合计 261 条、66,007 个动作前状态，不能作独立样本数。动作数 n 对应 n+1 个观测，估计用 [0,n)，终观测另作保护核对。偏移标签取实际同帧 GT，不能拿预设 X 当标签。组名 `minus_half/plus_half` 是中间两档。

## 研究脉络与证据边界

按以下实验名可在 README 中定位原命令和完整分母。距离默认 µm，角度为度，旧成功率只在相同协议内比较。

1. **控制与跟踪**　Bridge 从 175D 删除 z 得 47D 没有复现 18D 的任务相对状态收益。冻结 18D 严格 Bridge 的 GT / 预测为 7/8、0/8。换成原孔口新 GT 源策略后，21001–21004 两种输入均 4/4，1971430–1971445 为 14/16、12/16，合法交接均 14。说明旧精度阈值不构成插入的必要条件。联合训练与冻结适应未显示稳定额外收益，不能排除训练条件影响。
2. **恢复与保持**　`tracking-near-plane-audit-v1` 发现持续逆向 Rx 消耗右侧近裁面余量。单拒 1971437 只延后一步，1971434 未触发且 reset 微差，最终非法 prior，合计 0/2。直接 CAD 重定位支持无新提案情形，四个开发 seed 同轮 2/4→4/4。1971434、1971436、1971437、1971444 只作开发回归。1972000–1972015 的 `tracking-necessity-ablation-v1` 三组均 14/16、合法 14/14，恢复未触发。不能证明等效、无需触觉或历史无效。
3. **固定先验到 H5**　同一批 16 个 seed 的固定先验与触觉首帧保持均 14/14 合法后成功，先验首帧 ADD 136，原定位 419。扩大 X 后触觉有收益，+1 mm 的 1973001 仅固定组滑移。粗检索和换选能改善误差，原 Decoder 同 ID 修正弱，换 RGB 重编码的 Memory 有可读 X 但原头响应极小。早期冻结探针在正常分布误修正，残差分解指向其他轴，尤其 Rx、Y×Rx，X 与 Ry 局部近共线，统一投影还损伤 X。H5 用合成多尺度全轴扰动训练零截距线性 **X** 头。单帧特征为相同 low 下实测与先验渲染的空间 M 差，float32 按原序作差再转 float64，50,688 系数已含缩放。仅修正一次 TCP 系 CAD 原点 X。二次核 Q 降低部分过冲，±0.5 mm 无稳定净优势，额外依赖支持特征。
4. **H5 闭环**　`2f9a4fc` 中 H5 与 current_L 系数和 λ 一致。固定 / 原触觉 / H5 成功 85、86、87，各 96 次、合法各 87 次。差异仅在 +1 mm 三例滑移。固定组 1975023、1975024 以旋转为主，原触觉 1975019 以 Z 为主。H5 成功轨迹只作同 seed 参考，不能推断会避免其他策略的滑移。
5. **动态六维**　`7ebdfea` 首帧保持 / 逐帧 H5 / 历史 H5 动态原点 X MAE 146.56 / 167.08 / 167.02。力臂运动使单轴静态监督难直接迁移。`20beef8` 以首帧为参考拟合 Δg 和 ω=Log(RₜR₀ᵀ)，特征为实测减各时刻固定先验渲染后再减本回合首帧差，首帧恒零，绝不能拿它作首帧定位。30 个 seed 按 20261216 打乱，五折 18/6/6，同 seed 的偏移和控制来源均同折，只用 L 拟合和验证，训练取 10、20…250，历史仍连续。C 单帧 73.72、D 原生历史 73.00、重复当前 RGB 73.51。统一总尺度后五帧 Cat 80.40、同五帧注意力 73.23。未显示强历史增量或稳定的预训练优势；三例失败仍存在覆盖、方向和幅度问题。
6. **为何优先首帧**　`43a26ee` 的重建用 R̂ₜ=Exp(ω̂)R̂₀，p̂ₜ=p̂₀+Δĝ−(R̂ₜ−R̂₀)r。H5 配动态 D 的动态 ADD 76.52→33.48，绝对 ADD 190.91→187.74。初始与运动误差会抵消，须看同点平方项与交叉项。`15f7aba` 五档 H5 / 加 Z / GG-balanced 首帧 ADD 162.51 / 126.11 / 96.46。监督坐标一阶变换本身近等价，数据中心与覆盖要单独比较。
7. **过冲归因**　`d8531a8` 的 +1 mm 28 次原点过冲，26 次抓持点已过冲，22 次力臂放大。纯 X 就会诱发虚假 Ry。L 来源 +1 档叠加动态 D 时 ADD 增加 16.49，只用 GT 修抓持点 X、只修 Ry、两者都修时变化 −13.92、−4.88、−39.74。GT 替换仅给改善空间。这促成了已完成的连续监督对照。

## 连续监督已完成，勿重复启动

用户已下达的 `grasp-initial-continuous-supervision-v1` 全部 12 项要求均已执行，见 [README 的协议、结果和复现](README.md#首帧六维连续-x-监督与-ry-独立扰动) 及[逐项交付索引](README.md#连续监督原任务与完成范围)。运行、提交、推送和中文报告已完成。以下是接续所需的锁定条件。

- A 复用 GG-balanced；B 仅连续 X；C 仅重排 Ry；D 两者一起；E/F 在 C/D 上仅把非零 Ry 加倍。每组每个 Encoder 均为 48×9×9=3,888 行。X 由 4 个非零幅度变成 192 个，B/D/F 共享镜像分层表，C/D 共享受约束的 Ry 重排，种子 20261219。其余四轴逐行相同。抓持点监督为 Δg 和左乘 ω，`R̂=Exp(ω̂)R_prior`、`p̂=g_prior+Δĝ−R̂r`。模型只读取当前首帧，不依赖 GT。
- current 和 random71/72/73，固定 λ=0.01 为主，独立选模另报。O/G 验证各 512，四类等权 ADD。current 只有 F 选到 1e−6，五档 ADD 由统一 λ 的 61.14 变为 68.13。未按物理结果重选。统一 λ 的 **B 已作为后续核实验的线性参照**，没有替代工作基线。
- A→B 稠密原点 X MAE 63.89→13.21，虚假 Ry 0.0774°→0.0081°，旧非零锚点 3.96→16.17。五档 ADD 96.46→59.29，30/30 seed 改善，实体端点 134.98→99.25，Z 7.24→6.70。+1 mm 原点 MAE 240.23→103.83，仍 23/28 过冲。纯 X 项 +235.70→+81.02，力臂项 +125.50→+12.93。初始原点误差 ≤50 µm 的五档 5 帧反而 7.35→32.71。B 纯 Ry 增益 0.231，扩围 F 为 0.600，但联合干扰更大。重排不保证独立，current 未稳定胜过三个随机 Encoder。
- B 在 L 来源的全程保持→叠加动态 D，绝对 ADD 97.78→71.73，实体端点 191.10→127.51，TCP 平移命令偏差 1.720→0.972。+1 mm 档 ADD 差从原方案 +16.49 变为 −15.69，23/29 改善，95% 配对区间 [−25.06,−5.20]。相邻命令变化略增。动态 D 没有重拟合，未执行新动作。

## 非线性六维核对照已完成

见 [README 的核对照协议、逐项数据和复现](README.md#首帧非线性六维读出grasp-initial-nonlinear-6d-v1)。已完成 13 项要求。仅拟合独立核 Ridge。复用 217 抓持先验、B 的 3,888 行、48/8 训练和验证上下文、四套冻结 Encoder、O/G 各 512 验证样本、2,840 个诊断输入。线性核复现及归档逐帧检查通过，三套共 262 个首帧无非法。没有追加物理数据。

- current 主对照为统一训练加权平均核对角线、λ=.01 的完整 Q 减 L（本节 B−A）。有效自由度 202.89 / 119.89。五档 ADD 差 +6.23 [3.64,8.53]，5/30 改善。端点 99.25→100.90，Z 6.70→8.40。按训练谱匹配 Qdf 的 ADD 为 68.49。纯 Ry 增益 .231→.184，跨 X .07949→.07826，稠密虚假 Ry .00813→.00795°，未解决解耦。+1 mm 原点过冲 23→27/28，五档原点近零 5 帧 MAE 32.71→36.27。
- 验证选模 Qsel 选到 1e−4，自由度 1323.75，跨 X 增益 .641，虚假 Ry .01498°，五档 ADD 61.99，L 来源首帧 ADD 72.24。合成真实旋转响应可以增强，但联合干扰、近零、实际归档迁移和有效正则化仍需区分。current 未稳定超过随机 Encoder。
- Q 的主要代价来自抓持点 X。仅换 Ry 的预设混合 D 得到 58.24 / 96.56 的五档 ADD / 端点。L 来源 87 条 22,185 帧配原五折动态 D 时，线性 / 完整 Q / 仅 Ry 的全程 ADD 为 71.73 / 78.51 / 70.19，TCP 平移偏差 .972 / 1.019 / .943。收益分布不均，仅为机制诊断。完整 Q 需要 3,888 个支持向量，读出约 788 MB，未改默认路径。

## 首帧 Ry 正则化与多轴串扰

单轴 [协议和完整结果](README.md#首帧-ry-正则化与多轴串扰grasp-initial-ry-regularization-v1) 继续固定 217 抓持先验、连续 B 的 3,888 行以及各 Encoder 的线性抓持点 XYZ、Rx、Rz。只拟合 Ry。A 为零增量，B/C 为线性/归一二次核 λ=.01，D/E 为 λ=.0001。C 对应上轮混合 D，E 仅复用 current Qsel 的 Ry。与五折动态 D 区分。

- current 跨抓持点 X 的配对增益 B→D→E 为 .07949→.59241→.64117。等自由度两组均为线性增益更高。线性/二次核有 93.75%/92.66% 的 Ry 标签能量位于特征值 .01 以下，远高于 X/Z。四套独立 Ry 验证均选 λ=1，平衡验证中零旋转权重 67.5%。
- 五档 144 帧、30 个基础 seed，A/B/C/D/E 的 Ry MAE 为 .13512/.11857/.11675/.11615/.14609°，ADD 为 61.49/59.29/58.24/56.38/64.96 µm。B 优于 A。D 的 ADD 差相对 B 为 −2.91 [−9.77,4.77]，原点 X 改善主要来自抵消。条件 32 子集显示弱线性主要新增 Z 干扰，弱二次核主要新增 Rx 干扰，最强交互为 Rx×Rz。未发现跨条件稳定优势，current 未稳定超过随机 Encoder。
- L 来源首帧 C/D/E 的 ADD 为 57.55/65.60/74.42 µm，加锁定动态 D 的全程为 70.19/74.62/81.73 µm，B 为 71.73。全部结果为旧仿真数据的离线重放。没有新物理步进或控制执行。三套 262 帧共 17,816 个结果均合法。

## 首帧 Ry 配对监督

[配对设计和完整结果](README.md#首帧-ry-配对监督grasp-initial-ry-paired-supervision-v1)。保留上节 A–E 和 L3（旧 λ=.001 线性），只替换 TCP 左乘 Ry，固定每套连续 B 的其余五轴。48×9 个连续 X 位置，每格零/完整/稀疏三背景与 −a/0/+a 交叉，a 为 .5σ 或 1σ。3,888 行共用。四套各 12 个新线性头，S0 绝对回归，S1 加响应，S2 加背景一致性，S3 同时加两者，后缀 2/3/4 分别是 .01/.001/.0001。未选模。

- 新采样 S0 相对原同 λ 线性 B/L3/D，current 跨 X 增益均升高，但五档 ADD 均变差。主对照 S3−S0 增益 +.051/+.091/+.052，非 Ry 偏置和 Rx×Rz 同时增加，五档 ADD 差 +.51/+1.34/+1.21 µm。不能根据纯旋转响应选头。
- λ=.0001 只加背景一致性 S2 对 S0，五档 144、L 87、历史 31 的 ADD 分别下降 3.04/6.83/5.28 µm，但均未超过原线性 D。五档近零 48 帧（16 个基础 seed）Ry MAE .08692→.05694°，Rx×Rz .07443→.05398°，跨 X 增益 .716→.547。current 未稳定超过随机 Encoder。
- 锁定五折动态 D 的 L 来源 22,185 个动作前状态，弱正则 S0/S2/S3 的全程 ADD 84.43/78.76/87.89 µm，旧 B/C 为 71.73/70.19。全部 18,864 个新旧定位结果合法。历史仿真归档反复使用，同帧离线命令无执行，未更新任何工作权重。

## 首帧 Ry 神经残差读出

[配对消融与完整结果](README.md#首帧-ry-神经残差读出grasp-initial-ry-neural-decoder-v1)。固定各 Encoder 的连续 B，五轴逐项不变，只对 Ry 加无偏置共享 128→8、展平 3168→32→1 的残差。复用配对 3,888 条特征，四套 Encoder × N0/N1（Identity/SiLU，S0）、N2/N3（Identity/SiLU，S2）× 三个初始化。48 头各 120 轮 2,160 步。主结果固定末轮，合成验证选轮只作次要对照。先在基础 seed 内平均偏移，再平均三个初始化的指标，配对区间按基础 seed 重采样。

- current 主比较 N3−N2，五档 ADD 从 58.00 至 61.19 µm，差 +3.20 [−1.06,7.22]，8/30 个基础 seed 改善。三次初始化差 +2.70/+4.52/+2.37 µm。Ry MAE 从 .11041 降到 .10365°，但 CAD 原点 X 的力臂误差降幅 4.67 µm 小于抵消量降幅 10.03 µm，+1 mm 过冲加重。
- 跨抓持点 X 增益 .530→.692，纯 X 虚假 Ry .02919→.02714°。完整扰动下有效响应误差下降，Rx×Rz 从 .04698 升至 .06834°，48 帧近零 Ry MAE 从 .06398 升至 .07231°，B 为 .02582°。N3 对 N1 的背景一致性约束降低非 Ry 偏置，同时保留了归档有效响应幅度。
- N3 固定末轮等权验证 MAE .12133°，按验证选轮 .06549°，后者跨位置增益仅 .145。SiLU 过拟合。未稳定超过同数据解析 Ridge。current 的 N3 五档 Ry MAE 低于三个随机 Encoder，完整 ADD 均高于它们。37,728 个定位结果合法。
- L 来源 87 条轨迹加五折动态 D 后 N2/N3 的 ADD 为 76.38/73.84 µm，TCP 平移偏差为 1.052/.951 µm。旧 B/C 的 ADD 为 71.73/70.19 µm。上节 S2_4 保持 ADD 核实为 106.68 µm，加动态后 78.76 µm。命令只做同帧反事实，不能推断闭环收益。

## 位姿与插入重新整合

[实验记录和五张图](README.md#位姿与插入重新整合joint-pose-insertion-reintegration-v1)。实际归档为上文 `$O`，与 `$R` 同级。直接读 manifest、locked.npz、archive.json、replay.csv、gradients.csv、episodes.csv、pairs.csv、seed_pairs.csv、summary.csv、times.csv 和 curves/。各档/组/seed 下保存轨迹。入口 `scripts/joint_reintegration.py` 的 plan 创建新清单，check、gradients、smoke 和 report 写归档，physical 会实际步进物理。已消费清单不可重跑。

- 同一个原孔口从零训练的 round_30，显式 predicted 控制。A 为历史 H5，B 为连续 B 首帧保持，C/D 为 B 加单帧/原生 30 帧动态五折等权系数。`memory_pose.py` 仅通过独立模式进入 `joint_ppo.collect`。双路同权，历史独立。动态量以首帧为锚点，不累计。Actor 和力臂共享预测。GT 只作原有特权路径及评价。
- 按用户后续最小验证要求，完整 144 帧和 87 轨迹历史指标由原表重汇总，新数值检查抽取 5 个首帧、5 折各 1 条轨迹的 7 个时刻。梯度诊断覆盖 25 个时刻，联合模式策略梯度可达共享 Encoder、首帧和动态头，首帧动态梯度按定义为零。每个片段重新计算带梯度的首帧。使用人为单位优势和非退化随机动作，不能证明真实 PPO 更新。未调用优化器。
- 预锁唯一新基础 seed 1976000，0/−1/+1 mm × A–D 共 12 次，全部合法且安全在第 255 步末帧 inserted。全程 ADD 为 171.66/82.08/61.49/59.25 µm，动态 ADD 为 81.29/82.63/33.08/39.45 µm。D 对 C 动态误差三档均更大。正常档 A 与 B 交接时已有小差异。单 seed 不作普遍推断。D 前向含观测约 79.82 ms，CPU 先验渲染约 38.94 ms。
- 正式并行需适配双流合批、按新参数重建缓存和首帧、概率重放、参数组与 checkpoint。原 64 槽调度及独立 Critic 可复用。未进行并行吞吐实测。

## Memory 六维估计器的单次真实 PPO 更新

[实验与数值检查](README.md#memory-六维估计器的单次真实-ppo-更新joint-memory-ppo-update-v1)。使用上文 `$P`，入口 `scripts/joint_memory_update.py`。verify 只读，其他阶段写归档，collect 真实步进 Isaac Sim，update 实际更新模型。清单和更新均已结算。原孔口 round_30 和上一节 D 为共同来源。根目录 round_30.pt 为适配 MemoryPose 后的起点。frozen、stop、joint 各自的 round_31.pt 为一次 Adam 步后的独立副本，不能当成完整训练轮次或部署权重。仅用本分支 build 恢复，旧 Decoder 保留在源文件。

- 新 seed 1977000 的 0 和 +1 mm 各 255 步成功，−1 mm 抓持稳定窗口失败，共 3 次尝试，不补样。真实随机策略采集只进行一次。两条轨迹 510 条动作，终止均零 bootstrap，原 GAE。三组逐槽整批和首批概率重放完全一致，批矩阵最大 log-prob 差 1.91e−6。策略实际用 255 条、Critic 64 条，各 1 步，继承的 Adam 计数分别为 831 和 8373。Frozen 感知不变，Stop 和 Joint 感知状态各一步。
- Joint 策略梯度到达双头及两层时序模块。Actor 占联合梯度平方和 99.90%。接触到首次 inserted 之间策略与 Pose 梯度明显反向。分开反传与合并反传存在小数值差，详见 identity.json。固定观测全程 ADD 更新前、Frozen、Stop、Joint 分别为 51.611、51.611、51.510、51.523 µm。Joint 平均 KL .000146。全部更新后命令只做离线计算，未验证闭环收益。
- 直接读取各组 *_pre.json、*_gradients.csv、*_updates.csv、fixed.csv、changes.csv、各偏移的轨迹及 GAE。共同清单 manifest.json。已验证从当前参数重建首帧和双流历史、恢复优化器与 RNG。该轮只测单槽完整回合，回合内跨批次截断见后文连续两批实验。时序模块替换边界和首帧控制见 README。

## 触觉时序编码器离线消融

[实验协议与归档](README.md#触觉时序编码器离线消融tactile-temporal-encoder-ablation-v1)。独立目录 `$X`，不继承单次 PPO 更新副本。冻结原孔口 oracle 第 30 轮空间编码和 Actor，固定连续监督 B 首帧。五种动态分支各自计算双路历史和首帧差分锚点。H 是旧时序特征配原折外 D 系数的历史参照。架构 A/B 和采集来源 A/B 名称需区分。

- 原 H5 闭环 261 条轨迹、66,007 个动作前观测、30 个基础 seed，原五折，只用 L 训练和选模。五种架构各五折，统一初始化 seed 71，每模型 4 轮。只读 manifest.json、各折架构目录的 epochs.json、best.pt、final.pt 及 cost.json。脚本 `scripts/tactile_temporal.py` 的 cache 写冻结特征，train 拟合独立模型。`scripts/tactile_temporal_eval.py` 的 evaluate 写折外 NPZ，report 写汇总和图，均无需物理环境。

- 直接读 summary、folds、seeds、trajectories、paired、differences、numeric、slips、training 各 CSV。逐帧 oof 与四张图说明见 README。前 202 条回放在 batch-replay.log，原行为批重放在 1975019 遇到浮点偏差后切回单槽核对行为，eval.log 完成余下 59 条。没有放宽阈值、重训或补样。全部 261 条保留，所有逐帧候选合法。
- L 来源接触段，逐位置因果 Transformer D 使用真实历史相对 repeat 改善 3.04 µm，配对区间 [1.89, 4.25]。独立重训时 D 相对单帧 A 仅 −0.20 [−2.56, 2.21] µm。全局 B 接触段 48.88 µm，分离时空 E 全程 44.87 µm，二者在各自指标相对 A 的区间都跨零。C 接触前误更新大。旧 H 全程动态 33.47、绝对 71.73、端点 127.51、TCP 平移 .972 µm，仍保留原工程起点。H 的训练履历不同。单初始化和重复归档不足以支持换 Encoder 或推断闭环插入收益。

## 连续两批联合优化（joint-memory-ppo-multibatch-v1）

- 入口 `scripts/joint_memory_multibatch.py`。只读复查 `$Y` 下清单、日志与 CSV。plan 新建目录，train 执行真实采样及更新，eval 启动物理评价，report 写离线统计与曲线。每次尝试按 reset 前标记计数，禁止重跑清单。
- 两组独立使用训练 1978000 的 0、−1、+1 mm，共各 640 动作。两条完整回合成功，+1 mm 在 130 步按预算截断，未消费备用 1978001，不能据此补跑。在 −1 mm 的第 65 步后保留物理状态和旧 Critic bootstrap，重建双路历史、首帧和锚点，与完整重放逐项相同。第二批整批最大 log-prob 误差 Stop 1.79e−6、Joint 1.43e−6。两次 Adam 各包含 248 条策略样本，Critic 为 63 / 58。每组累计动作 124400，恢复核对通过。
- Joint 两批接触至首次 inserted 阶段的感知参数整体 Policy 与 Pose 余弦 −.682 / −.244，Actor 占联合梯度平方和 99.95% / 98.07%。保持原全局裁剪。未验证并行前缀、长程稳定性或独立多 seed 收益。
- 独立评价 1978002，初始 / Stop / Joint 在 0、−1、+1 mm 均 3/3，合计 2295 动作。闭环全程 ADD 92.11 / 110.46 / 90.34 µm，固定初始观测 92.113 / 92.048 / 92.035 µm。Stop 的 −1 mm 闭环误差明显增大。两组更新后合力峰值、抓持点滑移和预测抖动均值均升高。一次独立 seed 仅支持工程可行性。详情见 README 同名节和 episodes、fixed、prefix、first_update 等 CSV。

## 冻结感知与控制交叉归因（joint-memory-pose-policy-attribution-v1）

- 复用 `$P/round_30.pt` 的 P0、A0 与 `$Y/{stop,joint}/round_32.pt` 的 PS、AS 和 PJ、AJ。无新训练或新工作权重。旧 1978002 九条轨迹共 2295 帧，原组合回放一致。PJ 相对 PS 的固定观测 ADD 仅低 .0091 µm。Stop −1 mm 异常主要跟随轨迹，三套感知重放该轨迹均约 169.6 µm。固定状态的命令变化主要来自 Actor。
- 新 seed 1979000–1979003，三档各一次。P0+A0、PS+AS、PJ+AJ、PJ+A0、P0+AJ 分别成功 11、9、9、9、12 次，各 12 次均合法。13,634 动作，9 次滑移保护和 1 次到时未插入。四个独立 seed 只作风险检查。Joint 比 Stop 的全程 ADD 低 24.31 µm，按五组共同前缀长度仅低 2.05 µm。初态存在小差异。合力与滑移依赖感知和策略的组合，回报没有单独惩罚保护以内的峰值与滑移。未能确认一致协同或裁剪方案的优劣。
- 只读 `$Z` 的 manifest、history、A–E、closed、episodes.csv、prefixes.csv、seeds.csv、contrasts.csv 或按 README 运行 `scripts/joint_memory_attribution_results.py verify`。该脚本其他阶段会写派生结果。`scripts/joint_memory_attribution.py` 的 plan、replay 写缓存，physical 实际采集。60 次全部结算，不重放物理队列。详情及五图见 README 同名节。

## 持续受控训练（joint-memory-ppo-controlled-training-v1）

- 以 `$P/round_30.pt` 为统一起点，训练 1980000–1980011，评价 1980012–1980017。原完整 PPO 调度，单环境独立采集。F 冻结感知，S 只以几何损失更新感知，J 另允许策略梯度回传。预算已结算，勿从部分批或末轮续跑。
- 89 次训练尝试，16,807 动作，34 个完整批，254 次策略和 1,088 次价值更新。整批 log-prob 误差最大 2.38e−6，25 次跨批连续。F1、S1 各用完 12 次，1980003 三档交接失败，各仅三批。剩余 279、208 动作只存档。未补样，未用 round_33 替代。其余七个 round_34 和 I 共评价 144 次，全部合法并在第 255 步成功。
- 共同重复 2、3 等权，I/F/S/J 闭环 ADD 66.85/96.34/89.70/81.99 µm。J−S 为 −7.71 µm，+1 mm 档反向。峰值合力 0.344/0.499/0.399/0.465 N。四条旧轨迹固定回放 ADD 106.701/106.701/106.122/106.081 µm。同帧命令变化主要来自 Actor。未见稳定的历史利用或插入优势。J 接触期六次策略与 Pose 余弦有两次为负。Actor 主导裁剪，尚无机制因果结论。暂不建议直接放大训练。
- 详见 README 同名节及 `$H/manifest.json`、batches.csv、gradients.csv、episodes.csv、paired_*.csv、fixed_run.csv、commands_run.csv、interventions.csv。S1 和评价 I 在完成后清理 Kit 退出挂起。report 首次缺 pxr，已通过 Kit 恢复离线汇总。见 recovery.log、queue.log、closed.log、replay.log、report-recovery.log。旧 pid 和 after.log 仅为历史记录。只读核验 `POSE_DIAGNOSTIC_DEVICE=cpu python scripts/joint_memory_controlled_results.py verify`。

## 持续训练离线归因（joint-memory-ppo-controlled-attribution-v1）

- 只读 `$H` 的全部 144 条既有评价、36,720 动作前帧和 183,600 子步。I 为 `$P/round_30.pt`，共同重复 2、3 为 F/S/J 各自 round_34，J1 单列。34 个批末 checkpoint 均已核对。F1/S1 没有末轮。无新物理采集或优化。交叉回放原组合位姿、输入、均值、Plug 命令精确一致，TCP 最大归一化差 5.96e−8。
- 全程 J−S −7.711 µm。以 S 为参考，感知 +.042、轨迹 −7.825、交互 +.073。Shapley 感知 +.078、轨迹 −7.789，重复 2、3 的感知项分别 +.819 和 −.663。固定相同观测仅换 Actor 的 TCP 平移变化 22.799 µm，仅换感知 .021 µm。轨迹项无法等同于独立 Actor 闭环因果效应。第 33 轮相同步数固定回放仍未显示稳定感知优势。
- 双方都尚未首次 inserted 时差 −.534 µm，均已首次 inserted 后贡献 −6.698 µm。30–70 步早期恶化集中在重复 2。+1 mm 的首帧与动态误差抵消减弱。F 相对 I 的真实 CAD 运动从 67.69 增至 157.72 µm，主增量为 Ry。各组回报下降最大项是装配旋转，原奖励未直接反映保护内接触载荷。六个评价 seed 和两个配对重复仅支持机制诊断。
- 只读核验 `python scripts/joint_memory_controlled_analysis.py verify`，其他回放、统计、作图入口写派生数据。见 README 同名节，`$K` 下 manifest.json、matrix.csv、effects_stats.csv、control_mean.csv、drift_mean.csv、physical.csv、mechanics.csv 和 optimization.csv。优先建议单独验证 Actor 更新幅度，其次评价覆盖和连续接触质量奖励。未经授权不执行。

## 任务状态与下一步

- **当前**　从 676ac81 完成 [near-hole-online-pose-ablation-v1](README.md#near-hole-online-pose-ablation-v1)。原孔口 round_30 预测控制，冻结 B 保持、C 单帧动态、D 历史动态。1982000–1982003 各三档共 36 次全部消费，勿重跑。B/C/D 全尝试 8/12、9/12、9/12，合法 8/8、9/9、9/9。10 次交接失败都在动作前，1982002 整个 seed 无合法回合。三组共同 8 个首帧一致条件仅来自 3 个 seed。C、D 相对 B 末帧 Z 约少 92、89 µm，全程动态 ADD 少 44.56、40.65 µm。接触至首次 inserted 的绝对 ADD 更大，+1 mm 下全程绝对 ADD 更大。没有发现历史相对单帧的稳定额外收益。只作初筛。直接读取 $HOME/.cache/pose_while_inserting/joint-ppo/near-hole-online-pose-ablation-v1 下 manifest、episodes.csv、summary_matched.csv、paired.csv、contrasts_all.csv 和 figures。采集入口已锁，复算覆盖派生文件，见 README。
- **前序**　从 34668c0 完成 precise-insertion-oracle-diagnosis-v1，只读 $J/precise-insertion-oracle-diagnosis-v1 下 checks.json、duplicates.csv、episodes.csv、motion.csv、historical.csv、bridge_reach.csv。原孔口 round_30 与新版初始化 Actor 逐张量相同。GT 留出 14/16 普通成功、合法 14/14，末帧 P1/P2/P3 全零。回归 4/4 普通成功，P1 仅 21002，after 重复不再计。全部合法末帧 Y 负、Rz 正。实测 TCP 绕 X 的力臂位移对 Y 影响突出。Bridge round_10 GT 严格成功 7/8，1 秒固定 TCP 保持全程达标 6/7。持续训练 144 条中没有轨迹进入 Bridge 几何交接范围。勿将局部能力等同原孔口全程能力。
- **前序**　基于 1c56d06 的 precise-insertion-offline-diagnosis-v1 已完成 CPU 归档诊断。只读 $HOME/.cache/pose_while_inserting/joint-ppo/precise-insertion-offline-diagnosis-v1 下 audit.json、counts.csv、episodes.csv、stages.csv、axis.csv、paired.csv 及 frames。历史受控训练 144/144 普通成功，末帧 P1/P2/P3 均 0。初筛 35/60 成功，合法 35/35，精密均 0。首次 inserted 后继续推进减小 Z，常伴随 XY、旋转和手内转动增加。重复 2/3 的 Joint 比 Stop 手内 ADD 小 7.71 µm，实际末帧三维误差大 0.194 mm。持续定位的早期对照只有一个 seed，未证明装配收益。评价协议、配对和证据边界见 README 同名节。
- **暂停**　从 512006d 开始的域偏移离线实验已安全暂停，详见 README 同名节。$DR 下只读清单、locked.json、nominal.json、paused.json。135 份折内读出和 261 条名义复现完成。扰动只完成 12/261 条（L 12/87，3060 帧，每条 12 条件），未汇总或得出结论。余下前向约 76 分钟，超过 30 分钟阈值。GPU 已释放。恢复入口 scripts/tactile_domain.py shift，跳过已有文件，未经重新授权不要执行。不重拟合、不重启旧队列。
- **研究方向**　优先讨论合法孔口横向与角度扰动、抓持 X 非对称性及摩擦或预载对真实手内运动的影响。仅建议，未经授权不启动。precise-insertion-bridge-perception-v1 暂缓，不启动课程、奖励修改或 PPO。按用户要求清理两轮旧动态实验 features 中间数组与完成标记，约 373.94 GiB。保留 context、全部轨迹、模型和已存评价，本轮可独立接续。依赖旧特征的历史脚本见 README 缓存说明。
- **Actor 初筛**　从 b379e24 开始的 Actor 学习率初筛已结束。$D/scope.json 覆盖原 manifest 的执行范围。第一套 S-H、J-H、J-L、S-L 合计 7680 动作，16 份批末状态。I 和四份 round_34 各 7/12 成功，均为合法交接 7/7。降低学习率后 Actor 位移下降约 66%，两组载荷积分下降。低学习率 J−S 插入前端点 −9.81 µm，全程 ADD +9.85 µm，积分 +0.105 N·s。感知固定观测未见优势。仅一次训练重复、三个有效评价 seed。只读复核用 python scripts/joint_memory_actor_lr_results.py verify。保留 deferred 八个分支，不恢复队列或追加评价。
- **表征诊断**　d9b4070 交付 Actor 初筛。tactile-encoder-representation-probe-v1 在物理队列结束后完成。$E 只读查 manifest、validation、seeds、paired、sensitivity、slips 和 figures。复核用 python scripts/tactile_probe_results.py verify。261 条历史轨迹、66007 帧、四套冻结 Encoder，原五折只用 L 拟合及验证。原 space 是历史融合前的空间层。L 满窗绝对六维等效误差为 D 全维 99.23、D 训练折 PCA128 119.88、z 163.84、平均池化 189.23 µm，与 CAD ADD 口径不同。z 有触觉响应，补入 18D 可改善接触至插入阶段判别，但载荷误差上升。D 差分重复当前 RGB 的动态误差只增 0.22 µm。未证明旧策略失败的单一原因或训练 Encoder 的普遍优势。详见 README 同名节。未更新网络、控制路径与部署。随后进行的离线敏感性研究已暂停，未授权域随机化训练。
- **已完成**　上列预算均已结算，包括连续监督、非线性六维核对照、单轴 Ry 正则化、配对监督及独立 Ry 神经残差实验，冻结系统整合、三组单次更新、五折离线时序比较、两批连续 PPO 更新和冻结归因均按约定预算完成。完整实验命令、表格、图及解释边界按 README 检索。README“历史分支交接索引”补记原 AGENTS 中易误读的版本与中断点。
- **中止或提前停止**　孔沿混合 v2 第 4 轮中断、差分 PPO 第 11 轮暂停、旧 18D 首跑保存中断、新运行另计；Bridge 预算续训停于 30、联合严格停于 35、原孔口联合停于 58。均无继续授权。不要因为脚本写有更大上限而补跑。
- **尚未执行或批准**　可讨论原架构并行重建、梯度冲突和持续优化的评价方案。新策略需要重新采样。尚未授权额外消融、扩大训练、其他物理 seed 或冻结整合原计划未运行的 84 次。不得按反复使用的物理归档选择读出或 Encoder 部署。
- **开放问题**　如何在不同抓姿上保留真实旋转响应并抑制虚假响应、过冲和近零漂移，监督分布与表征各限制多少，受控训练下强接触历史信息能否稳定转化为净收益，六维方案有无闭环净收益，仍未解决。四批小规模研究中成功率饱和，控制变化与接触风险、跨重复差异及长期稳定性仍需区分。未启动 Touch2Trace，未改默认部署与工作权重。
