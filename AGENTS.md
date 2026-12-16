# AGENTS.md

## 项目与环境

本项目是独立的 Isaac Lab external project，研究 CAD 引导的视触觉 pose 估计与接触丰富插入任务中的 policy 学习。

- 项目根目录：`/home/rlc123/pose_while_inserting`
- Python 包名：`pose_while_inserting`
- Conda 环境名：`pose2insert`
- 当前依赖基线：Isaac Sim 5.1.0、Isaac Lab v2.3.2（提交前缀 `37ddf62687`）、Python 3.11。

项目目录、包名和环境名分别使用上述约定。实际安装路径、Python 补丁版本及依赖版本在检查后记录到 README，不猜测环境状态。

项目运行和依赖安装使用 `pose2insert`。环境尚未创建时，按初始化任务建立；不把研究依赖安装到 Conda base、系统 Python 或 Isaac Sim 自带 Python。

复用现有 Isaac Sim 安装和 Isaac Lab 源码。常规研究代码在本项目中实现，优先使用现有配置、公开接口和外部子类。核心版本升级或上游修改按明确的任务处理。

## 当前阶段

Bridge precision 的两条 σ=0.15 分支已完成十轮，保留 `oracle-bridge-explore-v1` 和 `oracle-bridge-pose-progress-v1` 的第 5、10 轮权重。A 原差分奖励采样成功 8/41,247 动作，B 真值装配 Huber 进展采样成功 2/41,382 动作。八个固定 seed 最终均为 2/8（合法交接 2/7），成功 seed 均与训练前相同。离线旋转排序和 B 的后期 Critic EV 改善，未观察到可靠的新纠偏行为，未启动侧壁迁移或额外训练。加载 B 时必须显式传 `--reward-profile pose-progress`；A 与历史差分奖励使用 `sdf-progress`。逐轮、逐类、回归与复现命令见 README 的“Bridge 纯 PPO 的探索和装配位姿进展”。

Actor 的几何输入尺度对照已结束。兼容旧权重的 `legacy` 和 `precision` 仅在显式 TCP 误差七维上有差异，通过逆缩放首层对应列可保持第 0 轮输出函数。非验证教师回合按真实 reset 划分，监督 Actor 从原尺度的 2/8 提至精密尺度的 3/8，提升来自旋转组，横向和联合组仍失败。独立纯 PPO 从原 bridge 第 0 轮转换，以相同 Critic 和空 Adam 做五轮，20,586 个实际动作、5 次随机成功；固定 bridge 验证从 2/8 降为 0/8（两次均 7/8 交接）。未替换工作基线。监督产物见 `actor-scale-diagnostic-v1`，纯 PPO 产物见 `oracle-bridge-scaled-v1`。复现命令、输入统计和证据范围见 README 的“Bridge Actor 的显式几何误差尺度”。

`oracle-bridge-pgs-v1` 使用经物理验收的 success-terminal 和 PGS 有界参考，在动作前用真实手内 pose。按 reset 概率 20/30/30/20% 混合原成功邻域、横向、旋转和联合纠偏；每个样本按实际交接误差复核类别。36081 等八个分层 seed 在物理运行前确定。显式真值控制律在七次交接上全部成功，固定负 Z 在六个需要纠偏的样本上全部触发手部碰撞保护。CAD 对称扰动的轴向、横向、旋转正确排序分别为 165/165、146/146、89/135。五轮 20,597 个实采动作均参与更新，共 3 次探索成功（全部是首轮横向组）。bridge 固定验证从 2/8 降为 0/8，末态随误差方向纠偏不稳定；原侧壁集合为 0/8。第五轮权重已保存并停止。逐类数据、范围、种子和复现命令见 README 的“真值 pose 的中间纠偏课程”。

精密成功终止由 `--success-terminal` 显式选择，历史 checkpoint 缺少该字段时按成功后继续执行处理。成功子步停止当前动作，结算一次 Success、保存 terminal observation，bootstrap 为零；同一子步发生保护失败时优先结束为失败。完成后的固定实测 TCP 保持只进入诊断。35081–35088 有七次合法交接，七次成功且各保持 1 s。新近目标侧壁任务使用 33081–33088；真值纠偏控制律在五次合法交接中全部成功，同组零动作、负 Z 推进和正 Z 退离各为零成功。复现命令和实际回报见 README 的“精密成功终止、控制权交接与近目标纠偏”。

近目标专用真值策略 `oracle-near-goal-pgs-v1` 已完成五轮并停止。20,606 个实际动作全部进入更新，一次探索成功；33081–33088 的确定性验证训练前后均 0/8，交接后均 0/5。训练后的五组首十步 Z 命令相近，末态平均轴向超过目标 1.486 mm，旋转误差 0.648°。真值控制律在同组五个交接回合全部成功并保持 1 s。回报、逐方向纠偏、价值拟合、成功终止/截断核对及复现命令见 README；两个 PGS 实验的回合语义分别随 checkpoint 保存。

PGS 有界参考的 64 槽真值策略基准 `oracle-easy-pgs-v1` 已完成并停止。执行采用 FR3 32/16、统一 COM Jacobian 和交接后的 Plug 重力补偿。归一化六维参考误差独立进入 175 维 Actor 与 41 维 Critic 状态分支，跨 rollout 保存现场参考。五轮 20,554 个真实动作、9 个探索首次精密成功；35081–35088 的确定性评估从 0/8 到 7/8，七个交接回合均主动达到目标后继续越过。35088 交接超出横向范围。初末 checkpoint、复现命令与逐轮数据见 README 的“PGS 有界参考的成功邻域真值策略”。

PGS 32/16、统一 COM 和仿真负载补偿下的 `bounded-reference` 已通过本次有界执行检查：35082 严格零动作 255 步 Plug 净漂移 0.00361 mm，±Z 实测方向正确；51010 再接触后反向清载并退出 0.09798 mm。入口为 `--reference-memory-check`，独立缓存 `oracle-easy-v1/reference-memory-v1/`。旧执行模式保留。该单环境检查早于上面的 64 环境基准；真实 reset、跨 rollout 的参考状态以及 Actor/Critic 的可观测性约定见 README。

35082 的 A1（TGS 32/1）仍有反向 Z 响应；A2（PGS 32/16）恢复了 ±Z 方向。显式 `--unified-com` 让抓持、reset IK 和 OSC 共用同一个 COM→TCP Jacobian。PGS 候选的三轴小脉冲方向正确，但严格零动作 Plug 漂移 0.0656 mm，51010 未达到 0.5 N 反向触发值。仍为执行候选，保留历史控制路径。命令、交接差异和具体数据见 README 的“求解器与第 4 关节”。

35082 的负载补偿诊断已修正 Hand 质心到 TCP 的 Jacobian 力臂。逐步 J Δq 与位姿增量一致，读回关节速度积分仍给出反向的轴向净位移；单独开启 TGS 逐迭代外力未消除此现象。两方向原始记录、物理步比较和复现命令见 README。

负载补偿仅作诊断。35082 下 ±X 短脉冲方向正确，±Z 的实测轴向净位移反向；51010 的原轻触命令在预算内未重新接触。固定目标保留作零动作对照。命令、分量及记录见 README 的“负载补偿的短程动作检查”。

已在零动作诊断入口完成 seed 35082 的三个单因素物理回合：载荷前馈、TCP 位姿差分速度、固定交接目标。分别见 README；训练仍使用既有 Nominal 配置。

成功邻域 seed 35082 的严格零动作检查已完成。Nominal 64 周期内实际 TCP 与 Plug 均沿装配方向移动约 0.504 mm，零动作第 40 步达到精密成功。入口 `--joint-ppo near-hole-zero-hold` 只作物理诊断。力矩、速度对照和解释边界见 README。

独立基准 `oracle-easy-v1` 已完成。success_neighborhood 用实际交接残差验收，真值 Actor 使用冻结的 RGB Encoder，并从新 Actor/Critic 和空 Adam 开始。五轮 20,544 个动作，探索中首次精密成功 65 次；固定 35081–35088 的确定性精密成功由 6/8 降至 0/8。工作基线仍为 nominal-progress-v1/round_05.pt。命令、逐轮数据和同刻误差见 README。

已完成 oracle-learning-diagnostic-v1 的归档奖励复算、单批配对更新和八个物理回归。真值纠偏整回合回报在两种 SAPU 记账下均优于退离 Actor；较小 Actor 学习率保住了早期推进，两个分支精密成功均为 0/4。工作基线和默认奖励保持原配置。入口与数据见 README。

已完成仿真特权 Actor/Critic 对照，使用逐帧真值手内 pose、冻结 RGB Encoder 和相同混合课程。部署路径仍使用原感知模型。训练量与前后固定 seed 结果见 README。

已完成近目标固定 seed 的冻结 Actor / 纠偏控制律与预测 / 真值 pose 四组物理对照。复现与结果见 README；真值替换限于诊断评估。

已完成 near-goal-curriculum-v1 的五轮混合课程和固定 seed 评估。精密成功为零，原孔口回归捕获从 4/4 降为 0/4。后续工作基线仍为 nominal-progress-v1/round_05.pt，使用 Nominal 和原 4 N / 6 N 终止条件。实验结果与复现命令见 README。
`nominal-force-log-v1` 的策略阶段只记录任务载荷越线。五轮新采集 20,590 个 Nominal 动作，20,516 个参与当前参数联合重放。首次 Capture 65 次，精密 Success 0 次。固定回归交接 4/4，Capture 0/4，Success 0/4。
独立实验 `nominal-progress-v1` 已完成五轮，最新权重为本地第 5 轮。本实验总共采集 20,655 个动作，当前参数有效重放并参与联合更新 20,654 个，首次捕获 130 次，精密成功 0 次。四个固定回归 seed 交接 4/4，捕获 4/4，精密成功 0/4。
00015 联合策略仿真默认 Nominal + 现有 OSC；每次从实测 TCP 生成一个目标并保持五个子步。历史 Leaky PLAI 通过 `--execution-mode leaky` 复现。差分奖励训练暂停于第 11 轮。冻结策略执行对照存放在 `nominal-execution-v1`；诊断续行只用于仿真对照。
近孔口差分奖励实验为 `progress-sdf-sapu-v1`。先核对完整物理轨迹的回报排序，通过后以固定第 7 轮策略初始化，最多训练 20 轮并完成固定种子验证。原绝对奖励和长训结果保留。
本段长训已完成总第 107 轮，`batched64-v1/joint.pt` 指向 `round_107.pt`。固定 seed 评估复用已保存的权重和训练结果。
阶段 C 的 64 槽长训使用 batched64-v1，从第 7 轮接续到第 107 轮。验证与独立测试 seed、选模及分段保存规则见 README。逐轮统计保留真实 reset 失败和跨批回合，训练与验证各自在独立仿真进程中运行。

已完成确定初态的 AutoMate 00015 对齐插入。使用 FR3 + 双侧 WS A 的有重力抓持，宽头夹持区在接触片上向指尖移 7 mm。--insert 使用实测 TCP 到 plug 的刚体变换生成预插入与装配目标。以 plug 相对 socket 的位姿、配对接触力和夹持漂移判定结果。运行条件及实测值见 README。

已完成 --touch 的确定性孔沿轻触、沿轴退离和无接触回中。运行方式见 README。

已接通双侧 WS 名义胶面与 GelSight R1.5 光学外观代理。`--observe` 保留刚性深度基线，`--observe-rgb --enable_cameras` 在相同 A 安装和 7 mm 指尖偏置下同步输出深度、高度和 RGB。仅接触片使用名义柔顺参数，配对载荷与 plug 真值作为独立诊断。实物 WS 材料与光学校准待确认。运行与样本位置见 README。

已完成 00015 CAD 候选位姿前向接触渲染与缓存帧比较。候选使用 plug 原始坐标系相对 TCP 的米制位置和 wxyz 四元数；传入实际左右关节位移。用固定有效区域的双侧 RGB MAE 评分，高度误差单列。运行入口见 README。

已完成单帧 RGB 局部位姿精化基线。以名义抓持和两组固定扰动初始化，用有边界 Powell 与共享 RGB MAE 更新候选。求解只接收观测、开度、参考、有效区域和初值；三组结束后独立读取真值评估。见 README 单帧精化入口。

已完成单装配体 00015 的几何监督接口。辅助 SDF 损失与 Critic 共用唯一的 `query_points_P[64,3]`、编号、顺序和 Fixture 距离场。每帧真实距离只计算一次并停止梯度，距离残差尺度与 Critic 输入尺度分别定义。接口与点位图位置见 README。

已完成 AutoMate 100 对 CAD 的通用 64 点离线采样。输入资产自己的 Plug/Fixture、装配变换、插入方向与任务范围；每组点位和编号固化在包内。00015 的辅助监督与 Critic 已切换到同一套新点序，沿用原 Fixture 网格。通用入口和覆盖结果见 README。

已完成双侧 RGB 接触区域提取、CAD 候选 mask 和三通道匹配评分。观测侧使用固定的 R1.5 外观代理标定；同帧候选共用实测开度和观测有效域。几何标注、同刻真值及 64 维距离只进入诊断或监督。复现入口见 README。

已完成 00015 固定 in-hand CAD 位姿库和实测开度下的 Top-8 粗检索。构库仅使用抓持先验与 CAD 几何；逐候选按观测评分并按位姿去重。独立片段真值仅用于检索后的覆盖评估。库、入口与浅接触局限见 README。

已完成真实 reset 首帧的共享 Encoder、Top-8 两轮残差 Pose Decoder 与 Pose/SDF 监督更新。训练和留出按独立 episode 划分，实测开度驱动候选重渲染，最终索引按原显式评分选择。已验证 30 步窗口接口；本轮真实训练历史长度为一。运行与留出结果见 README。

已完成首帧同候选逐轮诊断和四个训练 episode 的固定样本拟合。原 checkpoint 与额外拟合权重分别保存，原留出结果按固定 ID 更新和更新后换选分开评估。数值与入口见 README。

当前阶段已完成 00015 的 48 训练 / 8 验证 / 8 新测试独立 reset 首帧实验。训练固定轮换初始候选池，验证集按 episode 平均 D 选模，新测试区分同 ID 更新和显式换选。旧诊断 episode、基线权重与四例拟合权重分别保留。复现命令、候选覆盖和实测结果见 README。

已完成冻结 `expanded_best.pt` 的首帧评分归因。验证集与已知测试 61 分开记录。首帧物理高度未归档，真值位姿生成的接触图仅作为理想 CAD 参照。线上沿用原显式评分，位姿簇间分差只用于诊断。运行入口与结果见 README。

已完成同一验证集 64 枚精化候选的 RGB MAE 排名对照。全有效视场双侧等权 MAE 在 7 帧换选后增加了位姿 D，1 帧同选。默认选择继续使用显式 mask 评分。复现入口为 `scripts/first_pose.py score-rgb`。

阶段 B 已完成 00015 连续观测采集、时序监督训练和独立 reset 流式评估。按 12/4/4 划分，48 Hz 同步记录上一实发的六维 F 系命令，默认 mask 首帧检索后使用自身上帧预测单次更新。选定权重为 `sequence-pose/temporal_best.pt`。独立测试出现递推漂移和一条失跟，30 步历史与当前帧对照效果接近。使用 `--sequences`、`sequence-train`、`sequence-evaluate`，具体指标见 README。该阶段仅训练感知。

已完成阶段 B 的保持初值、真值残差探针与单次局部监督实验。原时序权重保留，追加模型选第 150 次更新。固定原非真值初值可观察到递推改善，但实际初始化下平均误差仍高于保持，测试 16 仍有近裁面越界。各自初值与共用初值的结果分开记录，运行入口与阶段明细见 README。

阶段 C 已完成 00015 单环境联合 PPO 的首轮实跑。从 `stability_temporal_best.pt` 初始化，策略以 48 Hz 仿真周期经 Fixture 增量、Leaky PLAI 和 FR3 任务空间力矩阻抗执行；双指保持原夹持驱动。五轮共 1280 个策略步，独立评估 4 个新 reset 均因夹持滑移终止，插入成功 0/4。同轨迹保持、联合训练前、联合训练后的感知对照使用同一个非真值初值，结果属于 PPO、Pose 和 SDF 的整体联合更新。入口为 `--joint-ppo check/train/evaluate`，权重、证据和复现命令见 README。

00015 联合续训沿用 CAD 抓持参考点 (0,0,39.5 mm) 判定相对 TCP 平移，门限 0.6 mm，转角仍单独按 2° 判定。第七轴显式阻抗在零动作接管时出现子步振荡，续训使用相同增益的隐式离散，32101 的 128 周期保持已复核。旧四个回合保留旧判据，原权重单独保存；新训练与评估入口为 `--joint-ppo continue/continue-eval`，记录在 `joint-ppo/continuation/`。已完成 40 轮、10,240 个新物理策略步。4 个独立新 reset 成功 0/4，2 个过载、2 个相对转角越界；三条同轨迹感知分支均覆盖 210/210 帧。

当前 PPO 初态为未对准的入口轻触。首个 Actor 动作前须在同一同步物理步确认 plug–socket 孔沿承载、横向和姿态错位以及双侧指端夹持；前奏动作不入 buffer。旧自由空间与近到位初态以及此前训练结果保留为历史条件。独立复核入口为 `--joint-ppo reset-check`。训练已停止，后续安排由用户决定。

用户明确进入下一阶段时，按新任务推进并同步更新本节；不要将本阶段范围视为永久限制。

00015 上一版奖励检查使用 `industreal-sdf-sapu-v1`。按 IsaacGymEnvs `aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3` 的 IndustReal 实现，用固定的 1000 个全表面点计算目标 Plug 外部平均距离与 Fixture 最大采样穿透。SDF 比例 10，对数下限 1e-6 m 为项目数值适配。穿透 ≤1 mm 按 `1−tanh(p/0.001)` 加权，更深时保持上一密集奖励。reset 清零缓存，前奏不累计。成功 +10、失败 −1 是项目终止项，与新密集奖励的尺度关系待评估。辅助损失与 Critic 共用原 64 点。该版短检查与公式见 README。

上一轮训练采用 **IndustReal reward，SBC disabled**。复用轻接触 reset 与 1000 点 SDF/SAPU，策略进度从 0 开始，255 为自然末步，只有该步结算官方接合奖励。项目精密成功仅记录，提前失败只中止。4 个世界系关键点的接合定义、孔沿映射、预定评估种子 65201–65204 和新实验入口见 README。旧权重和训练结果独立保存。

该配置已完成 5 轮、1401 个归档策略步及 4 个新 reset 的确定性评估。精密成功 0/4，官方自然末步 inserted 为 0/3，另 1 回合因触觉近裁面越界提前中止。权重与逐回合结果见 README。

当前阶段在 `hybrid-sdf-sapu-blind-v1` 验证 SDF+SAPU、首次捕获 +1、首次精密成功 +1。孔沿 +X 轻触 reset 和终止条件沿用原任务，SBC 关闭，engagement 仅作诊断。捕获使用单独的 64 个 CAD 前导边缘点和孔口内轮廓；两个事件均以物理步真值检测，每回合各结算一次，仅进入奖励与统计。已从 `continuation/joint.pt` 热启动感知和 Actor，使用新 Critic、优化器完成五轮联合 PPO。1,377 个实际动作均参与更新，出现 2 次 First Capture、0 次精密成功。训练、同 reset 回归结果和运行命令见 README。

孔沿混合奖励 v2 使用 SAPU 后密集权重 0.01，Capture 仅在无保护失败的物理子步首次计奖。该实验于第 4 轮中断，第 3 轮 checkpoint 和已归档 rollout 保留。

当前已完成固定近孔口初态的五轮联合 PPO 和 66201–66204 评估，结果在 `near-hole-reset-v1`。Fixture 系 XY 各 ±0.5 mm，旋转向量各分量 ±1°，按倾斜后的真实 CAD 最低点设置 1 mm 顶面间隙。沿用 v2 奖励、实际触觉初始化、原控制器及保护。训练获得 25 次合法 Capture，评估 3/4 Capture、0/4 精密成功，1 次 reset 未交接。运行命令与数据见 README。

阶段 C 并行基础设施使用 `parallel-infra-v1` 独立基准目录，原近孔口实验可复核。每个环境的物理实例、保护判定、RNG、历史、bootstrap 与奖励缓存独立；完整 CAD 库按实测开度分块检索，前缀只在同一 episode、同一 minibatch 参数版本内复用。按 README 的单、双、四环境入口执行有界验证。同一动作预算在就绪环境间共享，前奏不进入 PPO。双、四环境各完成 256 动作和 5 次联合与独立价值更新；四环境采集实测 2.088 actions/s。正式训练仍按单独任务启动。

当前阶段已停止并清理旧四环境长训。快速 reset、物理回合跨 rollout 续接和分档实测使用 `fast-reset-parallel-v1`，统一恢复 `near-hole-reset-v1/joint.pt`；规模、有效交接及吞吐详见 README。正式采集需显式给出环境数、批数与全局动作目标。


64 槽 `batched64-v1` 已从原近孔口第 5 轮恢复并完成两轮联合 PPO，新增 8,265 个实际动作。线上请求上限 8、训练片段微批 4，检查与满历史性能见 README；显式续训使用 `--resume` 和目标总轮数。

## 实现与文件组织

- 在当前任务和现有授权范围内自主完成实现。存在影响结果的关键歧义时，先完成可确定部分，再提出具体问题。
- 修改前了解相关代码与现有改动，保留无关内容。优先复用已有能力，采用满足当前目标的直接实现。
- 按实际功能逐步增加目录和文件，不预生成完整的未来目录树、空模块、占位类或空配置。
- 优先将代码放入职责合适的已有模块；出现独立职责或实际复用需求时再拆分，不提前建立通用框架。
- 同一配置或逻辑保持明确的单一来源。必要参数放在已有配置体系中，不在 Python、YAML、JSON 和文档间重复维护。
- 包导入保持轻量；`import pose_while_inserting` 不自动启动 Isaac Sim。机器相关路径通过配置管理，不散布在业务代码中。
- 在适当边界处理真实错误，避免多层重复检查、无依据的异常兜底和备用实现。不得吞掉异常、伪造结果或静默降级来制造运行成功。

## 控制额外工作

- 默认不新增自定义 SHA256 清单、文件完整性审计、全量扫描或证明性报告。已有工具的内置校验及当前功能确实需要的校验正常使用。
- YAML、JSON、Markdown 等文件应有实际的配置、数据、使用说明或明确交付用途。保留必要的包元数据和依赖记录，不按扩展名一律禁止。
- 优先维护现有 AGENTS.md 和 README。过程计划、审查说明和完成总结默认在对话中汇报，不自动生成独立文档。
- 目录说明只记录真实存在的重要入口，不维护全量文件清单。日志、缓存、环境本体和大型生成数据不纳入普通 Git 跟踪。
- 完成当前目标后停止扩展，不为了“更完善”追加未要求的功能、抽象层、审计流程或配置文件。

## 全局 Skills

本机已安装以下 skills。按当前任务需要选择使用，并读取对应 SKILL.md；不复制其完整规则，不把全部 skills 串成固定流程。

| Skill | 本项目中的使用约定 |
| --- | --- |
| stop-that-shit | 控制范围，收缩过度设计和重复验证；不额外生成一轮审查或报告。 |
| ponytail | 实现前检查已有能力，优先采用直接、清晰的复用方案。 |
| deslop | 清理本次改动中可确认的冗余，不扩展为无关重构，不删除有实际用途的实现和测试。 |
| graphify | 需要理解复杂结构或跨模块依赖时使用；简单初始化不建图，有有效结果时优先复用。 |
| caveman | 日常沟通简洁，保留必要命令、结果和问题；详细解释或论文写作按用户要求展开。 |

这些原则可以指导日常开发，但不要求每次调用所有技能。技能使用不得自行扩大本次任务范围。

## 验证与交付

- 验证范围与改动影响对应。小改动不默认触发完整仿真、全仓扫描或重复环境检查。
- 对功能变化执行能发现实际错误的必要检查；不为凑覆盖率或重复实现而增加测试。
- 复用仍然有效的检查结果。必要验证通过后停止，只有失败、具体异常或明确未解决问题才追加检查。
- 仿真或训练检查应有明确结束条件，并正常释放资源；不能将包导入成功表述为仿真或训练成功。
- 准确区分已通过、失败、未运行和受阻塞事项，不虚构实验数据、性能或完成状态。
- 用中文简洁汇报主要改动、实际执行的验证及剩余问题。安装或使用方式变化时更新 README，不另建完成报告。

## Git 提交与推送

每完成一项项目修改并执行与其对应的必要验证，就将本次相关文件提交到 Git，并把当前分支推送到 GitHub 的 `origin`。此约定也适用于文档修改。沿用项目已有的缓存和实验产物跟踪规则。交付时附上提交号；若推送失败，保留本地提交并说明原因。

B 分支预算验证使用 README 中的 `--bridge-budget-50 --resume --rollouts 50`，保留原分支参数、随机状态和旧评估。完整保存累计第 20、30、40、50 轮；结束后仅对第 20、50 轮执行八个固定 bridge seed，并按 README 的条件使用预留 seed。其他 progress 实验保持原 20 轮上限。
该预算验证已完成并停在 `round_50.pt`（累计 206,467 个动作）。第 20、50 轮固定验证均为 7/8 交接、2/8 精密成功，成功 seed 为 36086、36082。复核历史与新结果用 `bridge_exploration.py budget50-results`；预留泛化 seed 尚未使用。

增强 Critic 组合实验按最新预算执行至累计第 10 轮，在第 5、10 轮保存。`oracle-bridge-critic-success10-v1` 使用 B 的第 0 轮、独立奖励 profile、49 维状态分支和四次 Critic epoch。评估用第 10 轮与 B 第 10 轮配对；核对同权重回报及首次事件布尔数。保持旧分支和所有原始评估。复现及诊断列见 README。
增强 Critic 的十轮实验已完成，最终为 `oracle-bridge-critic-success10-v1/round_10.pt`。探索成功 2/140 个结束回合，固定评估成功 0/8（7 次交接全部超时），泛化 seed 未启用。所有轮、组、epoch 的价值拟合数据及同口径回报见实验目录；工作基线仍保留。

Actor mini epochs 消融使用独立目录 `oracle-bridge-actor-epoch4-v1`，从增强 Critic、Success=10 对照的第 0 轮出发。Actor 与 Critic 的 minibatch、epochs、LR 分别由 checkpoint 的 `update_schedule` 指定。每批只建一次目标，KL 停更覆盖本批所有后续 Actor epoch，Critic 完成自己的预算。按实际样本使用次数统计等效 epoch；真实动作数单独报告。该消融预算十轮，保存第 5、10 轮并在第 10 轮执行固定八 seed 回归。
该消融已在第 10 轮停止。实际 41,285 个动作，Actor 平均使用 2.502 遍；第 7–10 轮均在第一遍 KL 停更，Critic 每轮完成四遍。固定集成功 2/8（交接后 2/7），另有五次手部接触和一次 reset 失败。保留两个实验及 checkpoint，以 README 的逐 seed 结果区分新增横向成功、旋转失败和持续下探。

Actor minibatch 消融从 `oracle-bridge-actor-epoch4-v1/round_00.pt` 继承整份初始状态，用独立目录 `oracle-bridge-actor-minibatch256-v1`。只将既有 `update_schedule.actor_minibatch` 设为 256。十轮、保存第 5/10 轮、末轮固定八 seed；与 minibatch 64 的四遍 Actor 对照配对。汇报时分别计算优化器梯度范数裁剪比例、PPO 概率比裁剪比例，并以实际物理结果评价策略。
minibatch 256 实验已停于第 10 轮。41,336 个实采动作全部至少使用两遍，实际平均 3.811 遍，仅第 7 轮 KL 停更。固定回归 1/8（交接后 1/7），36083 成功、六次超时；对照为 2/8。两组逐 seed、分类结果与载荷终止分析见 README 和实验原始归档。

181 维 Actor 消融使用 `precision-plug-error`、独立目录 `oracle-bridge-actor-plug-error-v1` 和 minibatch 256 对照的第 0 轮权重。六维 Plug 误差由 Actor 所接收的同帧 pose 和实测 TCP 产生，新的六列以零初始化。训练十轮、保存第 5/10 轮，末轮固定八 seed。各符号的命令响应、实际成功和特征敏感性分别报告。
181 维实验已完成第 10 轮并停止。41,380 个真实动作全部复用四遍；3/141 次探索成功均来自横向组。固定评估 0/8（交接后 0/7），七例均超时，采样时刻没有进入轴向容差。175 维同预算对照为 1/8。已实测新增列影响动作，过目标响应只在旧轨迹离线比较，详见 README。

Plug 原点动作消融使用独立目录 `oracle-bridge-plug-action-v1`，从 175 维 minibatch256 的第 0 轮初始化。请按 checkpoint 显式选择 `--action-profile plug-centric`。采样及概率重放用 Plug 命令，以实际 TCP 命令更新动作历史；手写纠偏和历史权重保持原 TCP 语义。评估需区分解析目标、实际 Plug 运动和精密成功。
该动作消融已在第十轮停止。41,158 个真实动作全部参与四遍 Actor 更新，训练与固定评估的 α 均为 1。探索成功 7/138，确定性回归 0/8，七个交接回合均超时；TCP 对照分别为 4/144 与 1/8。旋转的额外横向目标位移已消除到数值精度，Plug 策略的实际推进仍很小，未进入轴向容差。逐 seed 位姿与动作归因见 README。

`oracle-bridge-plug-action-alignment-v1` 使用原 Plug-centric 第 0 轮初始化和 `--reward-profile joint-alignment`。首帧已对齐消费、连续五个安全子步、同动作安全优先、跨 rollout 延续。中间事件与严格 Success 分别计数。原 Plug-centric 使用历史 `pose-progress-success10` 配置，作为十轮等预算对照。
联合对齐消融已完成十轮与固定八 seed 评估。41,255 个实采动作，57 个回合挣得中间奖励，5/139 个完结回合严格成功；其中 3 个先领奖再成功。确定性回归 0/8（交接后 0/7），所有交接末态轴向合格，仍未同时纠正横向和旋转。完整结果及诊断定义见 README。

alignment 第十轮的反馈归因已完成。离线入口为 `scripts/feedback_00015.py actor`，两个指定 bridge seed 的短物理诊断使用确定性评估入口的 `--oracle-control plug-pulses`。原始结果存于 alignment 实验的 `feedback-response-v1/`。解读时分别使用 Actor 原始 Plug 命令、含有界参考的目标、绝对实测运动和同 seed 零动作背景。两个 seed 上均未检出孔壁载荷；局部输入换符号和物理脉冲的覆盖范围见 README。

`task-relative-18` 为独立的 Oracle Plug-centric Actor，严格使用同帧六维 Plug 装配误差、原有界参考误差和上一条实发 TCP 动作。profile 决定首层宽度。初始化、十轮训练、固定 bridge 评估与反馈分析入口见 README；使用 `oracle-bridge-task-relative18-v1/`，保留原 175 维对照。
18D 首次运行完成 20,666 个动作、五轮优化，首次保存第 5 轮权重时进程中断。原始日志和五份动作归档已保留，当前可恢复权重为第零轮。中断归档位于 `oracle-bridge-task-relative18-interrupted5-v1/`，与从原始第零轮重新采集的运行分开计数。读取初始化种子须在释放源 checkpoint 前完成。18D 每一轮的完整状态均须在同文件系统临时文件中通过 `weights_only=True` 校验后原子发布，再更新 `joint.pt`。保存读写核对使用 `scripts/check_task_relative_save.py`；同实验恢复传 `--resume --rollouts 10`。
18D 重跑已在十轮结束并完成第 5/10 轮各八个固定 seed。重跑累计 41,352 个真实动作，30/156 个完结训练回合严格成功；两次确定性回归分别为 6/8、7/8，交接后为 6/7、7/7。最终链接指向 `round_10.pt`，第 1–10 轮均可恢复。175D 第 0/5/10 轮与 18D 同轮次的探针使用同一组 1,785 个真实状态。Ry 的可分辨双向纠偏仍为零；详细方向、幅度和物理结果见 README。本实验预算已完成。

47D 触觉输入消融使用 `oracle-bridge-no-tactile47-v1/` 和 checkpoint profile `precision-no-tactile-47`。Actor 仅使用原 175D precision 输入末尾 47 列，继续使用同帧真值手内 pose 和原 Encoder 采集路径。首次初始化从原 alignment 第零轮投影首层权重，使用原空 Adam 与采样 RNG；每轮完整权重安全读回后发布。训练总预算十轮，第 5、10 轮使用原八个 Bridge seed，配对归档和复现命令见 README。
47D 已在十轮结束，41,333 个动作、11/144 个完结训练回合严格成功。第 5/10 轮固定回归 1/8、2/8，交接后 1/7、2/7；补评 175D 第 5 轮为 0/8。第十轮 Rx 可分辨双向纠偏为 68.6%，X/Y/Ry/Rz 为零。保留全部逐轮权重及 `baseline175_eval05/`；完整比较与证据边界见 README。

冻结 18D 位姿来源评估沿用 `oracle-bridge-task-relative18-v1/round_10.pt`、`--privileged-actor` 与原 Bridge 配置，另显式传 `--control-pose-source gt|predicted`。该开关仅支持冻结评估；Actor 与 Plug→TCP 映射共同使用同帧控制 pose。评估及同帧反事实归档存于 `perception-ablation/`。先导与正式分母分开；GT 轨迹上的估计器重放没有执行新的物理动作。
冻结 18D 控制位姿消融已完成。八个固定 seed 的 GT / predicted 严格成功为 7/8、0/8，合法交接后为 7/7、0/7；预测组的七个合法回合均超时，全部 1,785 个动作前帧有合法预测。归档分开保存同帧位姿替换后的反事实命令与两组实际物理轨迹，两者统计含义见 README。

冻结 18D 手内位姿阶段归因已完成，入口为 `scripts/pose_stage_diagnostic.py`。七个合法 seed 的首帧与 GT 轨迹 186 个动作前状态均从原 perception-ablation 归档重放。结果单列于 `oracle-bridge-task-relative18-v1/pose-stage-diagnostic-v1/`。解释候选排名时区分 RGB 提取区域与 CAD 几何接触区域；GT 或近 GT 初始化分支只作离线误差诊断。逐 seed 结果与复现命令见 README。

冻结 RGB 同口径检索消融已完成，复现使用 `scripts/rgb_cad_retrieval.py` 和 `scripts/rgb_cad_summary.py`。七个合法 Bridge 首帧均离线评分原 2,528 项库，A/B/C/D 保持 Decoder 的几何 mask 通道。原检索加 RGB 终点重排为本次误差较小的冻结对照；四组严格位姿误差达标均为 0/7。逐候选、六轴局部探针及耗时见 18D 实验的 `rgb-consistent-retrieval-v1/` 和 README。

仅微调 Decoder 的 E/F 监督实验已完成。复现入口为 `scripts/decoder_supervised.py` 的 audit、train、evaluate 和 `scripts/decoder_supervised_summary.py`。保留 B 为冻结基准。E/F 各 480 次更新，仅用原 validation split 选定第 384/192 步。三组在七个 Bridge 首帧与八个 test 首帧的 Top-8 中均无严格达标终点。逐候选三阶段、时序失跟、训练日志与独立 checkpoint 保存在 18D 实验的 `decoder-supervised-v1/`。

Decoder 监督根因消融已在两个种子、G/H/I/J 各 480 步后结束，保持冻结 B 为感知基准。入口为 `scripts/decoder_root_cause.py` 与 `scripts/decoder_root_summary.py`，完整档案在 18D 实验的 `decoder-root-cause-v2/`。原 E 批次、validation 选模、两次 raw 输出及左乘残差标签均按 README 约定。降低学习率改善近 GT 保持；两次位姿监督、显式残差标签与移除 SDF 均未使 Bridge 或 test 的实际 Top-8 产生严格达标终点。七条自主跟踪轨迹的新组均合法 186/186、达标 0/186。完整配对数据与九项归因见 README。

00015 抓持先验与混合估计离线消融已完成，复现入口为 `python scripts/grasp_prior_hybrid.py`。48 个原 train 回合各贡献一份稳定手内 GT 用于固定标定，Bridge 七首帧、test 八首帧、七条 GT 轨迹的 186 个动作前状态分别评估。A/B/C/D/E 的含义、误差坐标及统计分母见 README。采用标定旋转后 Bridge 平均转角误差 0.980→0.347°，但七首帧和八个 test 首帧的 ADD 均变大；同帧旋转动作更接近 GT 策略，装配成功率未重新测量。结果独立保存在 18D 实验的 `grasp-prior-hybrid-ablation-v1/`。

正负真实抓持方向诊断已在 27/27 次稳定抓持后完成，物理入口 `--reset-frames signed-grasp`，仅采独立首帧。三个固定基础组、27 个条件及全部尝试记录位于 18D 目录的 `signed-grasp-observability-v1/`，分析使用 `scripts/signed_grasp_model.py`、`scripts/signed_grasp_results.py`。同组中心为实际方向参考；局部 Ry 须换算到 TCP，并与绕 CAD 抓持点产生的原点 X 位移同时报告。冻结 B 实选与事后 Oracle 均为严格达标 0/27。RGB 判号及 Memory 干预、候选排名和原始残差的解释边界见 README。

00015 冻结 Decoder 有符号 X 纠偏场诊断已完成。复用 signed-grasp 的三组物理档案，在每帧实测开度渲染组中心、GT 两侧和真实 Top-1。入口为 `scripts/decoder_signed_response.py` 与 `scripts/decoder_signed_summary.py`，目录为 18D 实验的 `decoder-signed-response-v1/`。GT 构造的候选限离线诊断；实际 Top-8 及其选中结果单列。判向死区为 1 µm，同组配对须两侧均判对。对称邻域 difference 可判号，Decoder 两轮的幅度与换向仍不足。重放设备、分母、中间激活、舍入差异与解释边界见 README。历史推理入口仍默认 CUDA。

冻结 Decoder 的 T0 单次 X 线性探针已完成。入口 `scripts/decoder_x_readout.py`，归档于 18D 目录的 `decoder-x-readout-probe-v1/`。原 train 48 抓持只用 0、±50、±300 µm 拟合，validation 八抓持同三档选 λ，±150 µm、test 八帧及 signed-grasp 固定中心候选均在锁定探针后评价。六组读出共用合法候选和预处理规则。空间特征有较高的组内位移增益及较大跨抓持偏置；query 汇总后的增益下降，head LayerNorm 前后接近。固定候选换观测时 query 仍能读出方向。后续解释需区分成对增益、绝对误差、exact GT 保持和真实触觉对照，详见 README。探针独立于部署、控制和训练路径。

冻结 Decoder 的 X 交叉响应诊断已完成。入口为 `scripts/decoder_x_crossed.py`，输出位于 18D 实验的 `decoder-x-crossed-response-v1/`。三个基础组九张既有观测构成 27 个共享完整 GT 候选主单元与 9 个原生对角，全部合法；新物理数据、网络更新与探针更新均为零。复用已保存的 CNN、post-LN query 与 candidate_only Ridge。解释时分开报告中心行、中心列、交换配对和实际对角漂移。统一条件不足以解释 CNN 的正偏置，query 的候选响应跨组不稳定；原生匹配点零点诊断的建议和复现命令见 README。

冻结 B 的真实历史与仅当前帧 Memory 对照已完成。入口为 `scripts/decoder_x_history.py`，结果在 18D 实验的 `decoder-x-history-memory-v1/`。七条归档 GT 控制轨迹、186 个动作前观测、558 个合法候选；物理采集和参数更新均为零。七个首帧用于一致性检查，其余 179 帧比较历史效果。两种窗口均为 0/179 帧实现 ±150 µm 候选的双向 X 纠偏。解释仅限这些稳定抓持条件下原 Decoder 的单次更新。分母、增益、输出变化和复现命令见 README。

X 比较图零点定位已完成。入口为 `scripts/decoder_x_mask_origin.py`，18D 实验目录下的 `decoder-x-mask-origin-v1/` 保存逐候选与逐配对结果。复用三个基础组的九张原生观测，比较原生、RGB 同口径、GT 几何自匹配三个离线条件。边界误差降至零仍未恢复足量双向 X 修正；空间到 query 和残差的读出值得优先检查。原训练和推理入口保持原语义。

独立抓持上的比较图与候选 X 坐标交叉干预已完成，入口 `scripts/decoder_x_path_response.py`，18D 缓存目录 `decoder-x-path-response-v1/`。8 个原 test 抓持 × 5 种输入，使用冻结读出，不新增采集和训练。逐抓持区分比较图、坐标和原生总增益；基于同抓持 exact GT 的偏置扣除仅用于离线归因。原生 CNN 的相对增益强而绝对零点差，query 的比较图响应跨抓持符号不稳。完整结果、固定候选对照及命令见 README。

候选自参照 X 线性读出已完成，入口 `scripts/decoder_x_self_reference.py`，18D 缓存 `decoder-x-self-reference-v1/`。以同候选的几何 Mask 自比较作为空间特征参照，沿用原 train/validation/test 与 ±150 µm 留幅度协议。选模后的 test 双向正确为 3/8、exact GT 漂移 99.01 µm；固定 λ=100 时原空间读出的漂移更低，归因须使用 README 的同正则对照。仅拟合离线线性探针，未接入控制或默认推理。

已完成候选自参照读出的严格零点约束，入口 `scripts/decoder_x_zero_origin.py`，缓存 `decoder-x-zero-origin-v1/`。固定 λ=100，仅拟合新的线性探针并复核原读出；同特征输出严格为零，但原 test 八抓持的真实 GT 平均漂移仍为 95.71 µm，±50 µm 双向正确 1/8。固定候选的三个正负观测配对单独统计。复现与解释边界见 README。

exact GT 空间误报定位已完成。入口 `scripts/decoder_x_spatial_origin.py`，18D 缓存 `decoder-x-spatial-origin-v1/`。固定八个 test 抓持、原 CNN 和零截距 X 探针；几何候选与 RGBSupport 观测的口径差可在同 GT 的纯渲染输入上复现，统一 RGBSupport 后平均绝对零点误报从 95.71 降到 1.48 µm。逐侧精确分解、象限修复、八个抓持和证据边界见 README。该结论不能替代非零位移纠偏评价。

同口径非零 X 验证入口为 `scripts/decoder_x_matched_response.py`，缓存 `decoder-x-matched-response-v1/`。同口径指实测 RGB 和候选渲染 RGB 同经冻结 RGBSupport，候选 Mask 同时用于 comparison 与自参照。几何候选仅在明确标注的旧口径分支比较。八个 test 抓持上 ±50/150/300 µm 双向正确为 5/8、8/8、8/8；精度、幅度与适用范围见 README。

冻结原六维 Decoder 两轮的 comparison 口径对照入口为 `scripts/decoder_matched_two_pass.py`，输出位于 18D 实验的 `decoder-matched-two-pass-v1/`。原 test 八帧和 Bridge 七个合法首帧分别报告；固定原 Top-8、Memory、开度和 RGB 终点排序，两组在每轮都重渲染自己的当前候选。exact GT 与六轴扰动仅做诊断，不进入 Top-8。实际结果与旧基线重放误差见 README，默认推理和训练未改动。

训练及推理 Mask 口径配对对照已完成，脚本 `scripts/decoder_matched_training.py`；结果在 18D 实验的 `decoder-matched-supervision-v1/`。legacy、rgb_matched 各按同一历史计划更新 Decoder 480 次，只用 validation D_mm 选权重。test/Bridge 未出现严格达标 Top-8 终点；同口径模型的 ±150 µm X 两端累计修正全部为正。详见 README 的配对前后结果、旋转方向、精度保持和复现命令。未更改历史工作权重、默认推理或控制路径。

冻结监督后权重的 X 配对诊断已完成，入口 `scripts/decoder_matched_x_fit.py`，结果在 `decoder-matched-supervision-v1/frozen-x-fit/`。原 train 48、validation 8 个抓持上的两组 Decoder 均为 0/48、0/8 双向正确；按 README 的成对增益、偏置和独立 exact GT 漂移解释。只读取 best 权重并运行离线前向。

480 个实际监督批次的冻结 X 梯度核对已完成，复现入口 `scripts/decoder_x_schedule.py`，缓存 `decoder-matched-supervision-v1/frozen-x-schedule/`。48 抓持均见过两种 X 方向，同口径 best 末次 raw X 的损失下降方向有 1,793/1,870 次朝 GT，但实际训练用多轴镜像对的累计 X 双向正确仅 24/192。初始与 best 的冻结梯度场和历史各步的 Adam 更新应分开解释。

UniTac2Pose 核心架构的本地离线对照已完成，入口 `scripts/unitac_pose.py`，产物在 18D 缓存 `unitac2pose-local-v1/`。双 RGB 分支、标量能量 score matching 与概率流精化在原 48/8/8 split 上训练/选模/测试，另评估七个 Bridge 首帧。共同 Top-8 与全库路径分开报告。严格达标均为 test 0/8、Bridge 0/7；本地实现和官方模型、装配成功率须分别解释。README 记录了配对误差、梯度边界和复现命令。

UniTac2Pose 本地实现的单变量预算实验已在 1,920 步停止。入口 `scripts/unitac_pose.py --budget-1920`，独立缓存 `unitac2pose-budget1920-v1/`。480 步逐项复现；同七个合法验证抓持的 X 双向正确为 4→0→3，最终 test 和 Bridge 的共同 Top-8 严格达标为 0/8、0/7。验证 D_mm 的下降、exact GT 漂移、RGB 置换与两种排序的结果应分别解读。复现命令和档案见 README。

冻结位姿精化路线诊断已完成。入口 `scripts/pose_refinement_routes.py`，18D 缓存 `pose-refinement-routes-v1/`。在七个 Bridge 合法首帧，仅沿 X 直接匹配原始 RGB 的 ±150 µm 双向正确 7/7；从实际 Top-8 做六轴顺序搜索，原 Mask 排序的中位 ADD 从 0.326 降至 0.165 mm，但七帧均无严格合格终点。test 有一帧的合格终点可由像素成本选中。局部 X、实际粗候选、半像素鲁棒性和仿真光学适用范围分别见 README。未执行网络更新或物理控制。

联合估计器首帧 Memory 配对干预入口为 `scripts/joint_pose_memory_readout.py`，缓存 `joint-pose-memory-readout-v1/`。冻结原 Encoder、六维 Decoder，实测表征与错配表征分别进入两轮精化；另在相同合法终点上比较 Mask 与完整 Memory 距离排序。15 帧原实选 ID 全部复现，Memory 距离排序未取得一致的严格精度增益。该实验仅覆盖首帧，未进入物理控制。

原联合估计器中显式读取实测与候选的有符号空间 Memory 差异已完成。独立入口 `scripts/decoder_memory_delta.py train|eval|probe`，18D 缓存 `joint-pose-memory-delta-v1/`。独立线性探针在 test 留出幅度 7/8 双向正确，同中心候选换正负实际触觉为 3/3、错配为 0/3；新增六维读出在相同 480 批末态监督下仍为 test 0/8、Bridge 0/7 双向正确，Top-8 均无严格达标终点。Encoder 冻结，未执行 PPO 或物理控制。首帧单轴表征可读性与完整 Decoder 能力需分别解释。

Encoder 有限训练预算验收入口为 `scripts/memory_qualification.py`，缓存 `memory-qualification-v1/`。原种子随机 Encoder、16 epoch / 192 步、扩大训练第 500 步和当前权重使用相同 X 读出协议，另有两个未训练初始化对照。当前相对原种子在 test 五帧改善，在 Bridge 仅一帧改善；固定候选换真实观测的增益为 0.406（原随机为 0.407）。仅从当前 M 线性读出绝对六维 pose，test/Bridge 严格达标均为零。局部信息可读性、训练增益和下游六维资格须分别解释。没有训练感知网络或策略。

固定同一原 Decoder 的 Encoder 更新/冻结配对实验已在 480 步停止。入口 `scripts/encoder_fixed_decoder_pair.py`，结果在 `encoder-fixed-decoder-pair-v1/`。两组共享 1,870 次有效曝光；更新使真实正负配对从 0/3 到 2/3，但末次增益仅 0.096，错配 Memory 后最大 X 变化 0.0073 µm。八帧 validation 实选 D 从冻结的 1.395 经第 360 步的 1.274 到第 480 步的 1.490 mm，严格达标均为零。按预定的同时、持续改善标准未通过。未启动插入 PPO。

首帧 X 通路与逐步监督的四组等预算消融已完成，入口 scripts/signed_x_replacement.py，缓存 joint-signed-x-replacement-v1/。仅空间 Memory 差直接读出加逐步 X 监督在 192 步取得固定候选三组真实正负抓持 3/3 换向，错配 Memory 后为 0/3，中位正确增益仅 0.0465。实选 D 在 validation 改善、test 恶化，八终点无严格合格位姿。保留独立的替换与权重重放入口，默认估计器沿用原冻结 B。训练清单、选中候选变化及适用范围见 README。

首帧 X 读出的幅度和混合自由度诊断已完成。入口 scripts/signed_x_gain.py，缓存 signed-x-amplitude-v1/。只用 48 个 train 抓持的原曝光标定系数 8.4592。test 局部 ±150 µm 剩余 X 误差由 129.8 降到 49.0 µm，但三个固定候选真实配对的两轮双向正确由 3/3 降为 0/3。保持相同 X 偏差、消除其他候选位姿误差后，test 原头首步方向正确由 34/64 升为 63/64。训练、标定、同帧离线反事实与实际排序须分别解释。未替换默认推理。

X 与其他五个自由度的候选交叉配对训练已完成。入口 scripts/signed_x_replacement.py delta_signed --cross-x-nuisance；末次重放和汇总 scripts/signed_x_pair_results.py 见 README，缓存 signed-x-paired-nuisance-v1/。192 步、1,536 次曝光与历史对照相同。test 粗候选首步错向从 28/64 到 31/64；X 已准而其余轴仍偏时首步绝对误修正中位数从 37.8 增至 112.0 µm。在训练实际见过的 192 个零 X 混合起点上也从 35.8 增至 74.8 µm。默认估计器沿用原权重，未执行物理控制。

原交叉配对训练的 192 步梯度及实际 AdamW 更新归因已完成，入口 scripts/signed_x_update_audit.py 和 scripts/signed_x_update_results.py，缓存 signed-x-update-audit-v1/。96/192 步权重与优化器状态逐项一致。在 192 个混合零 X 起点上，本批更新使首步误修正增大 169 次；到末次权重相对各自刚曝光后再增大 188 次。当前零 X 项在头部平均向内，但动量和 Encoder 特征变化平均向外。分解是沿原训练轨迹的条件归因，不能直接推断移除某损失或冻结 Encoder 的实验结果。数值复核、固定样本及命令见 README。

18D Actor 的预算续训使用独立目录 `oracle-bridge-task-relative18-budget50-v1`。从原 `oracle-bridge-task-relative18-v1/round_10.pt` 完整恢复，原上限为 50，按操作方指示在第 30 轮完整保存后退出。累计 123,713 个动作，最后十轮训练严格成功 1,319/1,335 个已结束回合。保留 `round_30.pt`，未开展新增固定 seed 评估。命令和解释边界见 README。每轮 checkpoint 延续保存，`joint.pt` 指向最近已验证的权重。比较时区分 Bridge 原严格任务与原孔口末帧 inserted 评估协议。

触觉 18D 联合分支使用 `--joint-tactile`，源为原 Oracle 累计第 30 轮，新增 30 轮对应 31–60。Actor 只用在线触觉手内估计，Encoder、Decoder、Actor、Critic 均参与更新。缓存目录 `tactile-bridge-task-relative18-joint30-v1` 单独归档。首轮概率与梯度核对、训练前评估和复现命令见 README 的“18D Bridge 在线触觉联合训练”。历史 Oracle 入口继续使用 `--privileged-actor`。

上述触觉联合严格成功分支实际停在联合 5/30，已保存 `round_35.pt`。后续需明确区分 Bridge 严格成功训练与从初始未插入的原孔口开始、采用末帧 inserted 的装配目标。

原孔口末帧插入联合训练用 `bash scripts/train_inserted_joint.sh`。独立目录 `tactile-near-hole-inserted-joint30-v1`，累计 31–60。恢复使用本分支 joint.pt。成功以原孔口未插入交接、安全自然末帧 inserted 为准；保留历史严格 Bridge 路径。两类成功数分别存储。

原孔口 GT 从零训练与历史 round_30 分叉分目录。入口为 `bash scripts/train_inserted_joint.sh --gt-from-zero`，权重从 round_00 起编号，新建 Actor/Critic 和空 Adam，累计到 round_30 停止，然后评估四个固定原孔口 seed。

原孔口冻结感知适应 `tactile-near-hole-frozen-perception-v1` 已完成。仅在 18D、Plug-centric、原孔口、inserted-at-horizon 的受限续训入口使用 `--frozen-control gt|predicted`。二者只更新 Actor/Critic，预测分支从同帧在线预测构造行为输入与力臂，跨 PPO 更新保留真实触觉历史和跟踪缓存。与历史 `--joint-tactile` 感知反传分开。评估默认采用分支训练来源，显式 `--control-pose-source predicted` 用于将 GT 续训权重也置于在线预测下。不要将旧估计容差加回成功判定。

源为 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`，适应种子 2400001、4400001，各自 gt 和 predicted 两支均保留第 30–40 轮。新增正式采集 165,165 动作，感知全程冻结。旧 21001–21004 源 GT 与源预测均 4/4。新 1971430–1971445 源 GT 成功 14/16，源预测 12/16。两组第 40 轮统一预测控制，GT 续训和预测适应分别同为 12/16、同为 13/16，每组合法交接均为 14。未显示预测适应相对额外训练的净成功率优势。保留原基线。复现入口 `python scripts/frozen_adaptation.py init`（仅新目录）、`prepare`、`regression`、`all`，可分别运行 `train` 和 `test`，离线汇总 `python scripts/frozen_adaptation_results.py`。逐 seed 及首批验证重试边界见 README。

原孔口近裁面离线审计已完成。入口 `python -u scripts/tracking_near_plane_audit.py --output /tmp/near-plane-replay`（pose2insert 环境，指定新目录）。正式归档在上述适应实验根下的 `tracking-near-plane-audit-v1/`，含 report.md、逐帧复检、原始 CAD 射线深度和曲线。1971434、1971436、1971437、1971444 已用于诊断，后续作为开发回归集。24 份归档中 5 次失跟均为当前帧 GT 与上一估计合法、新提案越过右近裁面。源预测两例均有持续逆向 Rx 更新和余量耗尽，最后一步触发全图检查。拒绝一次更新仅证实当帧有合法估计可保留，尚无闭环验证。没有新采集、训练或线上变更，默认权重、物理保护和合法性判据保持原样。复现和解释边界见 README。

原孔口单次拒绝闭环验证已完成，目录为上述适应实验根下的 `tracking-reject-once-v1/`。仅显式评估开关 `--reject-near-once` 允许在首个近裁面非法更新时复检并保留一次上一估计。回合内不补充次数，非法先验不放行。保留原提案、独立接受状态和真实历史。无训练、判据放宽或默认行为及权重变更。1971434 未触发，182 动作后先验非法，瞬时 inserted 不构成自然末帧成功。1971437 拒绝后仅多执行 1 个动作，187 动作后再失跟。两次开发回归均已用完，成功 0/2，未验证原成功回合无回归或新抓持泛化。入口 `python scripts/tracking_reject_once.py` 分 check、evaluate、report，现有归档只用 report。命令和配对边界见 README。

原孔口 `tracking-relocalization-offline-v1` 已完成，保存在冻结感知适应实验根下。入口 `python -u scripts/tracking_relocalization.py` 分 plan、estimate、report，现有归档只用 report。六条开发轨迹、30 个指定位置、36 个固定观测窗口，1971437 含重复前缀。原几何 Top-8 直接检索和两轮精化均能在四个失跟末帧找到合法候选，分别完成 12/12 个短窗，原跟踪 4/12。错误方向的 Rx 更新仍会累积，精化和终点重排无一致净增益。值得后续单独验证一次近裁面失效时直接检索。未运行恢复闭环、采集或训练，未改变默认权重、线上路径或单次拒绝 0/2 的物理结论。详见 README。

原孔口 `tracking-relocalization-once-v1` 已完成，归档在冻结感知适应实验根下。入口 `python -u scripts/tracking_relocalize_once.py` 分 check、evaluate、report。清单 8/8 已执行并正常关闭，仅需 report 离线复核，不重复物理回合。仅显式 `--relocalize-near-once` 允许原 round_30 冻结预测评估对近裁面 illegal_prior 或 illegal_update 做一次原几何 Top-8 直接检索并复检，与单拒互斥，默认关闭。四个开发 seed 同轮关闭 2/4、开启 4/4，均 4 次合法交接。1971434、1971437 前缀一致，触发后执行 73、69 个动作至第 255 步成功，无再失跟或保护。1971436、1971444 未触发且均成功。检索 616–630 ms，仿真物理时钟未推进。支持这两例闭环容错，未证明漂移消除、硬件实时性或泛化。未训练，工作权重、原合法性及成功判据不变。证据和命令见 README。

原孔口 `tracking-necessity-ablation-v1` 已完成，保存在冻结感知适应实验根下。入口 `python -u scripts/tracking_necessity.py` 分 check、evaluate、report，48/48 已用完，现有归档只用 report。仅冻结源策略的显式预测评估可指定 `--pose-update-mode hold --relocalize-near-once`，首帧仍按原几何 Top-8、两轮 Decoder 和排序定位，随后保持手内变换并按当前观测复检，真实历史继续更新。默认逐帧跟踪、原权重和物理规则不变。1972000–1972015 的 tracking、tracking_relocalize、hold_relocalize 均 14/16、合法交接后 14/14，1972002、1972005 均未交接。零次重定位，恢复增益不可评价。跟踪全程平均 ADD 更低，保持最后动作前 ADD 更低，持续更新未带来额外任务成功。不能据此证明两者等效、历史无效或可删除整个 Decoder。未训练，未扩展物理预算。详见 README。

原孔口 `fixed-grasp-prior-ablation-v1` 已完成，位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/` 下。入口 `python -u scripts/fixed_grasp_prior.py` 分 calibrate、check、evaluate、report，32/32 次尝试已用完，现有归档只用 report。仅用 2400001/gt 第 31–40 轮的 217 个独立合法训练 seed 首动作前 label_pose 标定并锁定 TCP 系平移均值和 SO(3) 内在均值。冻结原孔口源 round_30，显式评估模式 fixed_prior 不做触觉定位，tactile_initial_hold 只做原首帧定位。两组均按当前传感器条件复检，无拒绝或重定位。旧 hold 仍须开启重定位，训练、默认推理、工作权重与物理规则不变。

复用 1972000–1972015，两组均成功 14/16、合法交接后 14/14，1972002 和 1972005 均 reset 失败。14 对初态相同，首动作就分化。同帧首帧 ADD 固定 / 触觉为 0.136 / 0.419 mm，触觉平移、旋转与 ADD 全部 14 对更差。触觉组末态横向和旋转较小，合力与法向和峰值分别在 11、12 对中较低，轴向误差略大，首次 inserted 中位数相同。当前分布未显示逐回合触觉定位对成功数的必要性，不推断统计等效、其他抓持分布或完全移除触觉的效果。无后续实验。

原孔口 `grasp-x-generalization-v1` 已完成，位于冻结感知适应实验根下。入口 `python -u scripts/grasp_x_generalization.py` 分 check、evaluate、report，72/72 项已经执行，现有归档只用 report。新参数 `--grasp-x-offset-mm` 只在指定冻结评估中把 0、−1、+1 mm 叠加到闭合前 TCP X 放置点，原 RNG 流与孔口分布不变。fixed_prior 沿用上一节已锁定标定，tactile_initial_hold 仅首帧触觉定位，gt_initial_hold 只复制一次交接真值。均按当前传感器条件复检，无后续更新、重定位或训练。

1973000–1973007 为 8 个配对基础 seed。零偏移三组均 6/8、合法 6/6，−1 mm 均 5/8、合法 5/5，+1 mm 固定 5/8、合法 5/6，触觉与首帧 GT 均 6/8、合法 6/6。唯一差异是 +1 mm 的 1973001 固定组第 51 步触发手内旋转滑移保护。+1 mm 的 1973003 有交接微差。偏移后触觉在所有合法配对中改善绝对 X、平移和 ADD，旋转仍恶化。正端粗检索有错向，精化后选中 ID 切换的收益不能归给同候选残差修正。仅一个配对出现插入收益，不能外推普遍必要性。详见 README 的抓姿分布、任务和同帧定位表。工作权重、默认控制与物理判据未变。

`grasp-x-perception-attribution-v1` 已完成。入口 `python -u scripts/grasp_x_attribution.py --output /tmp/grasp-x-attribution-replay` 只做离线重放，指定不存在的新目录。正式归档保存在原冻结感知适应实验根下。使用上节触觉组 17 个合法首帧，全部复现原 Top-8、实选 ID，终点最大平移差 2.91×10⁻⁵ µm。原归档未保存 T1 的中间候选位姿，只在两条重放路径交叉核对。零残差重排不改变排名。负向收益主要来自粗检索，正向两次 411→2290 换选贡献较大，固定 ID 修正仍弱。仅用 5 个正负配对 seed，保持目标 low 后交换 RGB 重算 Memory 没有改变任何排名，交换 comparison 实测 Mask 则改变负向 1/5、正向 2/5 的实选 ID。不能推出历史 Memory 无效或优先重做 Encoder。Actor 重算未执行，无物理回合、训练或默认路径变更。

`grasp-x-memory-readability-v1` 已完成。复现用 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python -u scripts/grasp_x_memory_readability.py --output /tmp/grasp-x-memory-replay`，输出目录须不存在。正式缓存位于冻结感知适应根下。current 与原孔口 round_30 的 Encoder 状态 63/63 一致，历史 current 配对复算最大差 0.00975 µm，判号和公布增益一致。五个三档合法 seed 的首帧冻结探针均可读出正确顺序，current 正零、负零、正负增益 0.680、0.379、0.530，训练优势不稳定，随机 Encoder 配各自探针也全部判号正确。固定 T0 与首轮 comparison 只变 RGB 对应的 Memory，原 Decoder 跨正负两轮 X 绝对响应均值仅 0.000115 µm。首帧证据支持检查读出，不能推断历史表征无效。未训练、未改线上路径、未新增物理回合。

`grasp-x-single-frame-correction-v1` 已完成。冻结四套 Encoder 与各自的 X 探针，按当前帧实测与 CAD 渲染的空间 Memory 差只修正一次 TCP 系 CAD 原点 X。正常回归 14 帧与扩大偏差的 6/5/6 帧分开。current 在固定先验上令负向 5/5、正向 6/6 的 X 与 ADD 都改善，正常回归却有 13/14 恶化。固定其他五轴有助于降低 X 平均误差，仍有近零误修正和粗选错 ID；正确 RGB 的贡献及随机对照见 README。不能推断闭环改善。正式结果在冻结感知适应实验根下，激活 pose2insert 后用 `POSE_DIAGNOSTIC_DEVICE=cpu python scripts/grasp_x_single_frame.py --report` 复核已有记录。无训练、物理采集、权重或默认路径变更。

`grasp-x-residual-decomposition-v1` 已完成。激活 pose2insert 后用 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python -u scripts/grasp_x_residual_decomposition.py --output /tmp/grasp-x-decomposition-replay` 输出到新目录。正式缓存位于原冻结感知适应根下。31 帧 × 4 套冻结探针全部复现上轮 D。PP 用锁定先验，PT、TP、TT 含 GT，仅作离线归因。正常组 current 的完整 GT 投影绝对均值 0.19 µm，另五轴串扰 273.67 µm。其余五轴正确时，负端和正端的纯 X 平均增益仍仅 0.381、0.684。正常组误修正优先检查多自由度解耦，不能把误差抵消当作准确读出。无训练、物理回合、工作权重或默认路径变更。分组统计、三点曲线与参考点诊断见 README。

`grasp-x-local-decoupling-v1` 已完成。复用上一节 31 个交接首帧及四套冻结权重和探针。激活 pose2insert 后用 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python -u scripts/grasp_x_local_decoupling.py --output /tmp/grasp-x-local-replay` 指定新目录。正式目录在原冻结感知适应根下。P 处 13 个候选只用训练标定和当前传感器条件，1,984 个 GT 组合仅做离线归因。正常组 current 的 X 串扰主要源于 Rx，局部 X 与 Ry 近共线。正交投影削弱串扰也损伤有效 X 增益，局部最小二乘在约 ±1 mm 下不稳定。无统一最优或闭环收益结论，未训练、未改模型、默认路径或物理规则。逐组数据及读出定义见 README。

`grasp-x-selective-supervision-v1` 已完成，正式缓存位于原孔口冻结感知适应根下。入口 `scripts/grasp_x_selective.py` 依次执行 prepare、fit、evaluate，已有数据用 report 汇总。复现环境和命令见 README。48/8 抓持提供上下文，217 抓持提供固定先验与扰动尺度。仅在合成 CAD 上拟合 4 个冻结 Encoder × H0–H5 零截距 X 头，验证后统一锁定。31 个真实首帧仅作重复使用的离线诊断。current H5 正常、0、−1、+1 mm 的 X MAE 为 54.6、56.2、156.4、138.7 µm，两端 X 与 ADD 逐帧优于原完整定位，但 |r|≤50 µm 的 5 帧全部劣于先验。未显示 current 稳定优于随机 Encoder，不能声称近零保持或闭环获益。未修改默认权重、网络或控制路径，无物理回合或 PPO。

`grasp-x-nonlinear-readout-v1` 已完成并停止。正式归档在原孔口冻结感知适应目录下。入口 `scripts/grasp_x_nonlinear.py`，已有 CSV 用 report，已有首帧用 evaluate。fit 只用 H5 缓存核验 L 并拟合 Q，plan 锁定后仅 capture 会启动物理。1974000–1974031 的五档 160 次尝试已全部消费，不得重试或补样。144 个合法交接来自 30 个 seed，27 个五档齐全。稳定窗口失败 10，交接失败 6，策略动作 0。current L/Q 独立首帧 X MAE 为 135.3/124.3 µm，Q 减少大偏移过冲和极近零误修正，但 50–250 µm 响应减弱，±0.5 mm 无稳定净优势，依赖额外支持特征。current 未稳定胜过随机特征。建议后续先验证 current H5 固定先验闭环，尚未执行。本轮没有改变工作权重、部署路径或启动其他训练。协议、设备、统计和复现命令见 README。

原孔口 `grasp-x-h5-closed-loop-v1` 已完成并停止。入口 scripts/grasp_x_h5_closed_loop.py，正式缓存位于冻结感知适应根下。check 核验 current_H5 与 current_L 及五档旧帧并锁定，evaluate 串行运行未开始项，已有结果只用 report。1975000–1975031 的 0、−1、+1 mm 三组共 288 项全部消费，66,007 个动作，不重试。A 固定先验、B 原触觉首帧、L 实验专用 h5_initial_hold 共用原 round_30 及保护。L 不经检索或 Decoder，只从同权重 CPU Encoder 的实测与先验渲染空间 Memory 差作一次 X 修正。三组保持手内变换并维护真实历史，按第 255 步自然末帧 inserted 判定。A/B/L 分别 85/96、86/96、87/96，合法分母均 87。仅 +1 mm 有成功差异，A 两例、B 一例滑移，L 无滑移。扩大偏移后定位优势复现，但任务增益证据有限，近零误修正与过冲仍在。配对置信区间、初态微差、共同成功载荷和案例见 README。无训练或默认部署变更。

`grasp-x-h5-temporal-replay-v1` 已完成并停止。入口 scripts/grasp_x_h5_temporal.py，缓存与上节闭环目录并列。新目录按 README 的 motion、infer（分片 0–4）、report 执行。已有归档只用 report。全部 261 条、66,007 个动作前帧，来源各 87 条，跨档按 30 个基础 seed 等权。L 来源保持、单帧、真实历史、重复当前 RGB、因果平均动态 X MAE 为 146.56 / 167.08 / 167.02 / 167.01 / 163.93 µm。原点 X 变化明显受旋转力臂影响，三次滑移末动作前真实历史均反向。单帧合成 H5 未显示可靠历史迁移收益，不能推断历史无信息。未训练、未执行物理回合或改变在线行为。未启动新读出或 Touch2Trace。

`grasp-dynamic-pose-readout-v1` 完成并停止。入口 scripts/grasp_dynamic_pose.py，缓存与前节并列。新目录按 README 执行 lock、render 五片、features、fit、report，完整归档仅 report。复用 261 条、66,007 帧，30 个基础 seed 分组五折 18/6/6，只有 L 来源拟合与验证。冻结四套 Encoder，只拟合独立零截距 Ridge。L 来源折外动态 CAD X MAE（µm）保持 146.56，原 H5 167.08，单帧 C 73.72，原生历史 D 73.00，重复 E 73.51，历史差 F 74.53。CNN / spatial / 两个 ReadMemory 输出为 74.40 / 74.35 / 73.66 / 73.63。历史 Cat 80.57，差分 Cat 92.72，局部与历史并联 72.68、等维重复局部 72.74。几何读出有效，未见历史融合显著破坏可读性，历史增益有限，current 对随机初始化无稳定优势。三个滑移案例仍有反向或低估。无新增物理尝试，无原模型或线上行为变更，不是独立物理泛化或闭环收益证明。

`grasp-dynamic-pose-attribution-v1` 已完成并停止。入口 scripts/grasp_dynamic_attribution.py，目录与前节并列。新目录依 README 执行 lock、extract、fit、fusion、geometry、actor、coverage、三个 *_tables、report。沿用 261 条、66,007 帧和原五折，补充冻结特征与独立 Ridge，未重拟合 C/D 六维头。统一 Gram 尺度后 L 来源动态 X MAE 为 K 五帧 Cat 80.40、同五帧注意力 Q 73.23、原生 D 73.00 µm。H5 保持到 D 的动态 ADD 76.52→33.48，绝对 ADD 190.91→187.74，实体插入端 244.26→224.16 µm，+1 mm 档反向。初始化与动态误差存在抵消。真实首帧加 D 的 33.47 µm 仅为反事实。冻结 Actor 输入改善，TCP 平移命令未稳定改善。优先建议抓持参考点约束的首帧六维定位，尚未执行。无新物理尝试、原网络更新、线上变更或闭环收益结论。

`grasp-initial-6d-readout-v1` 已完成并停止。入口 scripts/grasp_initial_6d.py，缓存与上节并列。按 README 执行 plan、render 三片、fit、validation、frames、trajectory、actor、三个 `*_stats` 和 report，已有归档只需汇总。原 H5 合成样本 3888/512 直接复用，重新渲染抓持点扰动及均衡组，只拟合独立首帧 Ridge。物理归档 31、144、L 来源 87 帧分开统计。五档 30 个基础 seed 上 H5 / H5Z / GG-balanced 首帧 ADD 为 162.51 / 126.11 / 96.46 µm，端点 189.93 / 157.05 / 134.98 µm。坐标变换自身收益极小，均衡组同时改变尺度和覆盖，current 对随机 Encoder 无稳定优势。复用 261 条 66,007 个动作前帧的五折 C/D，L 来源均衡保持→D 的全程 ADD 134.85→119.98、端点 215.38→176.92、反事实 TCP 平移偏差 1.974→1.406 µm。+1 mm 仍有过冲和误差抵消，动态 D 在该档增加 ADD。无新增物理尝试、网络更新、动态头重拟合或线上变更。不能推断闭环增益，未启动后续训练。

`grasp-initial-x-ry-attribution-v1` 完成并停止。入口 scripts/grasp_initial_x_ry.py，缓存与上节并列。新目录按 README 执行 plan、render 两片、motion、tables、report，已有归档仅 tables、report。复用五档 144、L 87、历史 31 个首帧和原锁定头。8 个验证上下文共 2,040 个网格状态，144×8 个 GT 反事实，均合法。+1 mm 档 28 次原点过冲中 26 次抓持点已过冲，22 次旋转力臂放大。纯 X 即诱发错误 Ry，真实 Ry 变化不足以单独解释。L 来源 +1 档动态 D 相对保持的 ADD 差原始 +16.49、只修正抓持点 X −13.92、仅修正 Ry −4.88、同时修正 −39.74 µm，后者 29/29 改善。GT 替换和 Actor 命令仅作离线诊断。无新拟合、物理尝试、工作权重或部署变更。优先建议等预算检验连续 X 与独立 Ry 联合监督，未执行。

`grasp-initial-continuous-supervision-v1` 已完成并停止。入口 scripts/grasp_initial_continuous.py，缓存与上节并列。新目录按 README 执行 plan、train_inputs 六片、fit、grid 四片、frames 四片、motion、tables、report，已有归档只需汇总。四套冻结 Encoder，六种分布每组 48×81，A 复用 GG-balanced，仅拟合 B–F 独立首帧 Ridge。统一 λ=0.01 时 current 只改连续 X 的 B 将稠密原点 MAE 63.89→13.21 µm、虚假 Ry 0.0774→0.0081°，五档 ADD 96.46→59.29 µm（30/30 基础 seed 改善），近零 5 帧原点 MAE 7.35→32.71 µm。Ry 扩围增强真实旋转响应但仍有串扰。既有 L 来源 87 条、22,185 个动作前状态，+1 mm 档动态 D 相对保持的绝对 ADD 差由 A +16.49 变为 B −15.69 µm。仅为归档回放与命令反事实。无新物理尝试、神经网络或动态头更新、默认路径变更或闭环收益结论。未启动下一步。
