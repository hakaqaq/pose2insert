# pose_while_inserting

> **跨会话入口**　先完整阅读 [AGENTS.md](AGENTS.md) 和 [PROJECT_STATE.md](PROJECT_STATE.md)。本文件保留各阶段当时的设置、复现命令、预算与实测，章节内“当前”“尚未执行”等描述有各自的时间范围。先确认目标实验和执行权限，再使用相应命令。已消费的物理清单不重复运行。
>
> [原孔口持续估计闭环初筛](#near-hole-online-pose-ablation-v1) · [GT 精密能力与执行链](#precise-insertion-oracle-diagnosis-v1) · [精密插入离线诊断](#precise-insertion-offline-diagnosis-v1) · [位姿与插入重新整合](#位姿与插入重新整合joint-pose-insertion-reintegration-v1) · [历史分支交接索引](#历史分支交接索引) · [连续监督原任务与完成范围](#连续监督原任务与完成范围) · [连续监督结果](#首帧六维连续-x-监督与-ry-独立扰动)。首节的 Nominal 工作基线、原孔口 18D 研究源策略及独立离线读出各自保留。

最小 Isaac Lab v2.3.2 external Python 项目。项目目录及 Python 包名是 `pose_while_inserting`；Conda 环境名是 `pose2insert`。普通包导入不启动 Isaac Sim。环境与包初始化已完成；当前入口支持 AutoMate 00015 资产、FR3 空载、双侧 WS 随动、有重力夹持与对齐插入验证。

## 当前 00015 策略执行基线

工作权重固定为 `~/.cache/pose_while_inserting/joint-ppo/nominal-progress-v1/round_05.pt`。使用 Nominal、快速近孔口 reset、差分 SDF+SAPU 和原网络。策略期 Plug–Socket 合力超过 4 N 或各点法向载荷绝对值之和超过 6 N 时终止，入口省略 `--log-force-only`。这项选择依据已有固定种子表现，4 N 与 6 N 仍是工程门限。保留可选开关和 `nominal-force-log-v1` 的历史结果。

**两份第 5 轮权重的归档回报复算。** 下表每格为工作基线 / 仅记录载荷的分支。八条确定性轨迹均有 255 个动作，均达到时限，精密 Success 及其奖励均为零。折扣为 0.99，第一个动作指数为零。最深推进从交接时真实 Plug 轴向位置算起，包含起点。

| Seed | 未折扣回报 | 折扣回报 | 折扣进展项 | 折扣 Capture 项 | 首次 Capture 动作（从 1 起） | 最深推进 mm |
|---|---:|---:|---:|---:|---:|---:|
| 21001 | 1.1115 / −0.0251 | 0.7743 / −0.0096 | 0.0346 / −0.0096 | 0.7397 / 0 | 31 / 无 | 13.72 / 0.00 |
| 21002 | 1.1155 / −0.0084 | 0.7788 / −0.0074 | 0.0465 / −0.0074 | 0.7323 / 0 | 32 / 无 | 14.77 / 0.00 |
| 21003 | 1.0240 / 0.0092 | 0.7548 / −0.0017 | 0.0225 / −0.0017 | 0.7323 / 0 | 32 / 无 | 6.78 / 1.52 |
| 21004 | 1.1234 / −0.0110 | 0.7110 / −0.0100 | 0.0353 / −0.0100 | 0.6757 / 0 | 40 / 无 | 14.68 / 0.00 |

原始输入来自两个实验的 `regression/nominal_<seed>.npz`。轨迹从动作后第一个物理子步开始。动作前首帧采用 `fast-reset-parallel-v1/batched64-v1/validation/27/eval_<seed>.npz` 的真实 reset 位姿，与每条轨迹反解的初始 TCP、相对转角及抓持参考点位移逐一核对。四个首帧加权得分按 seed 为 0.449049、0.448600、0.448685、0.448853。每个动作取最后子步的 `tcp_F × plug_TCP` 重算 CAD 得分，使用归档穿透深度按时间更新 SAPU；事件取首次发生的动作。回归 NPZ 未保存在线预测或 RGB 历史。

前 20 步每个 seed 均呈现相同方向变化。基线共 80 次下探，后续分支共 80 次上抬；按 seed 求平均，期望 TCP 的单步轴向增量分别为 −0.051 至 −0.034 mm 与 +0.165 至 +0.170 mm。第 20 步末真实 Plug 分别推进 0.85–0.93 mm 与后退 0.52–0.61 mm。另在上述第 27 轮的共同观测历史上，分别用两套完整模型冻结重放前 20 帧。8 次首动作与实际归档的最大分量差低于 4e−9。两套模型算出的目标 TCP 均在实测 TCP 下方，目标 Z 相差最多 0.059 mm，轴向动作仍翻转。21004 的初始候选从 2328 变为 74，其余三个 seed 的候选 ID 相同。

分支五轮 Capture 数依次为 56、8、0、0、1。未标准化 advantage 标准差为 0.257、0.110、0.031、0.045、0.057。第 3、4 轮没有事件奖励，首批物理回合一直延续至第 4 轮。五轮更新后 Critic 的 explained variance 为 0.295、0.664、0.957、0.944、0.644；各轮 PPO ratio 极值分别为 [0.463,1.961]、[0.366,1.952]、[0.502,1.876]、[0.491,1.754]、[0.378,2.059]。日志缺少 KL 与裁剪比例。四组轨迹的回报排序支持优先检查联合更新中确定性动作的变化，目前无法单独归因于 Actor、共享表征或载荷终止开关。


策略默认使用 Nominal + 任务空间阻抗。每个 48 Hz 策略周期读取 Fixture 系实测 TCP，计算 `p_d = p_meas + 0.0008 a_xyz`、`R_d = Exp(rad(0.5) a_rot) R_meas`。目标在本周期最多五个 240 Hz 子步内固定。快速 reset 前奏、OSC 增益、隐式稳定化、一次重力补偿和夹指驱动沿用现有实现。复现下文历史阶段 C 命令时加 `--execution-mode leaky`；历史权重和已归档的旧结果使用累计目标，未记录模式的历史 fast checkpoint 按 Leaky 处理。

第 11 轮差分奖励 PPO 已暂停。以下入口单独运行冻结策略的物理对照，输出写入 `nominal-execution-v1`。每份 NPZ 按物理子步记录动作、实测和期望 TCP（Fixture 系，米、wxyz）、手内位姿、抓持参考点位移、实际指端载荷、装配误差、Plug–Socket 合力及各点绝对法向载荷和。四个并列布尔量依次表示 4 N 合力、6 N 法向和、0.6 mm 抓持参考点位移、2° 手内转角越线。最多两次诊断续行在首次越线后额外观察至多 60 个物理步；采样穿透大于 1 mm、任一侧配对法向载荷降至 0.05 N 或以下、手部碰撞、感知失效均停止。低载荷停止表示失去双侧支撑证据。正式策略的保护和奖励规则仍然有效。

```bash
conda activate pose2insert
cd /home/rlc123/pose_while_inserting
root="$HOME/.cache/pose_while_inserting/joint-ppo"
python scripts/run_00015.py --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" \
  --joint-ppo near-hole-parallel-evaluate --progress-reward --execution-comparison \
  --checkpoint "$root/progress-sdf-sapu-v1/round_11.pt" --eval-seeds 21001 21002 21003 21004 \
  --result-dir "$root/nominal-execution-v1"
```

冻结 `progress-sdf-sapu-v1/round_11.pt` 的四个网络，确定性 Actor 各执行四次。八次交接均成功。下表按真实物理子步统计；推进以首次合法捕获为零，净推进可为负。横向和角误差来自轴向最深的同一子步。完整轨迹在 `execution.csv` 及同目录 NPZ。

| 模式 / seed | 动作 / 结束 | 捕获后最深 / 净推进 mm | 最深处横向 mm / 角度 ° | 合力 / 法向和峰值 N | 手内抓持点 / 转角峰值 mm / ° |
|---|---|---|---|---|---|
| Leaky 21001 | 92 / 过载 | 4.48 / 4.47 | 3.55 / 5.18 | 4.02 / 3.93 | 0.137 / 1.04 |
| Nominal 21001 | 255 / 时限 | 6.61 / 5.62 | 0.42 / 3.34 | 2.64 / 2.11 | 0.035 / 0.16 |
| Leaky 21002 | 64 / 过载 | 4.50 / 4.50 | 2.95 / 4.23 | 4.01 / 4.01 | 0.123 / 1.06 |
| Nominal 21002 | 255 / 时限 | 5.23 / 3.06 | 0.65 / 3.22 | 1.65 / 1.32 | 0.017 / 0.008 |
| Leaky 21003 | 255 / 时限 | 1.14 / −16.06 | 2.01 / 2.62 | 0 / 0 | 0.020 / 0.009 |
| Nominal 21003 | 255 / 时限 | 1.04 / −6.95 | 0.37 / 0.88 | 0 / 0 | 0.016 / 0.006 |
| Leaky 21004 | 255 / 时限 | 未捕获 | 0.51 / 1.16 | 0 / 0 | 0.018 / 0.013 |
| Nominal 21004 | 255 / 时限 | 未捕获 | 1.19 / 1.09 | 0 / 0 | 0.011 / 0.011 |

两种执行方式均捕获 3/4、精密成功 0/4。Leaky 的两个终止子步只越过合力线。21002 的初始候选 ID 同为 2259，策略周期开始时 TCP 平移目标最大超前量由 1.50 mm 降至 0.128 mm；21001 的初始候选 ID 分别为 2259 与 2435。Nominal 四个回合均到时限，缺少触发诊断续行的回合。旧权重的即时执行对照不能回答放宽保护后的恢复能力，或使用 Nominal 重新训练的成绩。既有 Leaky 脚本参照 21001、21002 的捕获后推进分别为 24.75、24.69 mm，Plug–Socket 法向和及合力峰值读数均为 0 N，均在动作 188 首次精密成功并保持至 255 动作时限。

### Nominal 差分奖励的五轮联合训练

从 `progress-sdf-sapu-v1/round_11.pt` 加载 Encoder、Pose Decoder、Actor 和 Critic。两个 Adam 从零开始。所有训练动作由 64 个 Nominal 物理环境重新采集，SBC 关闭。每轮 1 个 PPO epoch，在线合批 8，片段微批 4。训练中位数按当轮已结束并触发捕获的回合统计；最近点误差取同一回合、同一观测时刻。回归比较使用同一组旧 seed 和逐物理子步的几何指标。

|轮|采集 / 更新动作|联合 / Critic 更新|首次捕获 / 成功|结束 / 其中已捕获|捕获后最深 / 净推进中位数 mm|最接近时轴 / 横 mm / 角 °|结束原因|采集 / 更新 s|
|---|---|---|---|---|---|---|---|---|
|1|4151 / 4151|72 / 72|56 / 0|0 / 0|— / —|—||226 / 172|
|2|4141 / 4141|71 / 71|10 / 0|12 / 12|4.47 / 4.45|18.33 / 0.52 / 1.95|overload 11, illegal_update: indentation beyond near plane 1|218 / 307|
|3|4103 / 4102|70 / 70|17 / 0|20 / 20|4.52 / 4.46|19.24 / 0.55 / 1.98|overload 17, illegal_update: indentation beyond near plane 3|239 / 386|
|4|4141 / 4141|71 / 71|19 / 0|35 / 35|5.07 / 5.07|13.69 / 0.32 / 2.63|overload 11, illegal_update: indentation beyond near plane 2, horizon 22|258 / 407|
|5|4119 / 4119|72 / 72|28 / 0|4 / 4|4.57 / 4.56|19.45 / 0.76 / 1.56|overload 4|210 / 314|

|seed|冻结第 11 轮 → 新第 5 轮，捕获 / 成功|最深 / 净推进 mm（旧 → 新）|最深处轴 / 横 mm / 角 °（新）|合力峰值 N（旧 → 新）|新策略动作 / 结束|
|---|---|---|---|---|---|
|21001|1 / 0 → 1 / 0|6.61/5.62 → 11.91/11.91|12.70 / 0.24 / 3.53|2.64 → 2.75|255 / horizon|
|21002|1 / 0 → 1 / 0|5.23/3.06 → 12.90/12.05|11.68 / 0.09 / 3.28|1.65 → 0.22|255 / horizon|
|21003|1 / 0 → 1 / 0|1.04/-6.95 → 4.95/2.06|19.65 / 0.86 / 1.81|0.00 → 0.01|255 / horizon|
|21004|0 / 0 → 1 / 0|—/— → 12.85/12.85|11.74 / 0.27 / 3.38|0.00 → 2.94|255 / horizon|

本实验总共采集 20,655 个动作，当前参数有效重放并参与联合更新 20,654 个，首次捕获 130 次，精密成功 0 次。四个固定回归 seed 交接 4/4，捕获 4/4，精密成功 0/4。

```bash
conda activate pose2insert
cd /home/rlc123/pose_while_inserting
base="$HOME/.cache/pose_while_inserting/joint-ppo"
out="$base/nominal-progress-v1"
args=(--headless --enable_cameras --progress-reward --execution-mode nominal
      "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official")
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train \
  --train-dir "$out" --warm-start "$base/progress-sdf-sapu-v1/round_11.pt" \
  --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate \
  --checkpoint "$out/round_05.pt" --result-dir "$out/regression" --execution-trace \
  --eval-seeds 21001 21002 21003 21004
```

正常结束的权重在 `nominal-progress-v1/round_05.pt`。若在更新边界中断，同实验使用同一训练命令，将 `--warm-start 路径` 替换为 `--resume`，保留原目标轮数和执行模式。

### Nominal 策略阶段的载荷越线记录实验

策略期间单独超过 4 N 合力或 6 N 法向和只记录。手部非预期接触、持物相对运动越界、感知失效、时限及 reset 前奏沿用原规则。关闭该开关可复现原载荷终止。首次越线按交接后的物理步记录，推进以首次越线子步的轴向残差为基准；一次降回阈内只表示瞬时减载。统计在现有 episodes.csv、updates.csv 和 regression/execution.csv 中。

五轮新采集 20,590 个 Nominal 动作，20,516 个参与当前参数联合重放。首次 Capture 65 次，精密 Success 0 次。固定回归交接 4/4，Capture 0/4，Success 0/4。

|轮|采集 / 联合重放|联合 / Critic 更新|Capture / Success|结束 / 已越线 / 曾降回|越线后最深 / 净推进中位数 mm|采集 / 更新 s|
|---|---|---|---|---|---|---|
|1|4096 / 4096|64 / 64|56 / 0|0 / 0 / 0|— / —|225 / 152|
|2|4096 / 4096|64 / 64|8 / 0|0 / 0 / 0|— / —|205 / 280|
|3|4096 / 4084|64 / 64|0 / 0|0 / 0 / 0|— / —|231 / 418|
|4|4156 / 4094|72 / 72|0 / 0|64 / 16 / 16|0.02 / -0.31|300 / 554|
|5|4146 / 4146|72 / 72|1 / 0|0 / 0 / 0|— / —|180 / 189|

已结束的 64 个回合中，16 个发生载荷越线，16 个在后续至少一个物理子步降回两条阈值内。越线回合的结束原因 {'illegal_update': 1, 'horizon': 15}。原归档第 5 轮在相同的四个回归 seed 上全部交接、捕获、达到时限，精密成功 0/4。两组结果包含继续训练和终止规则的整体影响。 越线后进一步最深推进中位数 0.021 mm，最大 0.729 mm；结束净推进中位数 -0.314 mm，净推进为正 3/16。 交接 128/130（已解决的 reset）；结束 64 个回合，最后一批边界仍有 64 个策略回合和 0 个前奏。联合重放未包括的动作原因 {'illegal_update': 74}。

|seed|最深 / 净推进 mm（旧 → 新）|最深处轴向 mm / 横向 mm / 姿态 °（旧 → 新）|合力 / 法向和峰值 N（旧 → 新）|动作数和结束原因（旧 → 新）|
|---|---|---|---|---|
|21001|11.91 / 11.91 → — / —|12.70 / 0.24 / 3.53 → 26.42 / 0.17 / 0.49|2.75 / 2.20 → 0.00 / 0.00|255 horizon → 255 horizon|
|21002|12.90 / 12.05 → — / —|11.68 / 0.09 / 3.28 → 26.46 / 0.62 / 0.84|0.22 / 0.18 → 0.00 / 0.00|255 horizon → 255 horizon|
|21003|4.95 / 2.06 → — / —|19.65 / 0.86 / 1.81 → 24.91 / 1.43 / 3.34|0.01 / 0.00 → 0.00 / 0.00|255 horizon → 255 horizon|
|21004|12.85 / 12.85 → — / —|11.74 / 0.27 / 3.38 → 26.42 / 0.51 / 1.16|2.94 / 2.34 → 0.00 / 0.00|255 horizon → 255 horizon|

```bash
conda activate pose2insert
cd /home/rlc123/pose_while_inserting
root="$HOME/.cache/pose_while_inserting/joint-ppo"
out="$root/nominal-force-log-v1"
args=(--headless --enable_cameras --execution-mode nominal --progress-reward --log-force-only
      "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official")
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train \
  --train-dir "$out" --fork-from "$root/nominal-progress-v1/round_05.pt" \
  --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --execution-trace \
  --checkpoint "$out/round_05.pt" --result-dir "$out/regression" --eval-seeds 21001 21002 21003 21004
```

分叉恢复四个网络、两个 Adam 和随机流。进程从新 reset 开始，训练轮次和采样数从零计；本实验中断后将 `--fork-from 路径` 换成 `--resume`，保留原目标总轮数。

### 近目标混合课程与联合 PPO 的 KL 停更

`near-goal-curriculum-v1` 从 `nominal-progress-v1/round_05.pt` 分叉，恢复四个网络和两套 Adam（均从 step 356 开始），沿用 Nominal、差分奖励及原力门限。每次 reset 用独立 seed 派生流以 80% 概率选近目标，其余使用原近孔口采样流。近目标 h 为相对最终装配的 1–2 mm；按当前深度和随机侧向，用 Plug CAD 顶点查询 Fixture 距离，收缩小角扰动，从自由侧放置并用 OSC 就位。交接检查包括有效双侧夹持、五个物理步 0.05–0.50 N 侧壁承载、手部接触检查、实际 h 和触觉初始化。已捕获初态用事件步号 0 标记为已消耗，首帧真实状态初始化差分得分。

六维高斯的 KL(old || new) 使用当批实发动作的压缩前分布参数，在当前参数重放时求各维之和，再对当前有效 minibatch 取均值。超过 0.015 时丢弃该 minibatch 的联合梯度，本轮后续只更新 Critic。PPO clip 为 0.2。每轮四条固定历史各重放前 20 帧；四组平均轴向动作均上抬时触发物理回归。

| 轮 | 真实动作 | 联合更新样本 | 停更 minibatch / KL | 联合 / Critic 更新 | Actor 新 Capture / Success |
|---|---:|---:|---:|---:|---:|
| 1 | 4150 | 2734 | 46 / 0.02590 | 45 / 69 | 17 / 0 |
| 2 | 4124 | 1150 | 21 / 0.01581 | 20 / 71 | 3 / 0 |
| 3 | 4096 | 395 | 8 / 0.01735 | 7 / 70 | 1 / 0 |
| 4 | 4113 | 115 | 3 / 0.01676 | 2 / 71 | 4 / 0 |
| 5 | 4129 | 472 | 9 / 0.01707 | 8 / 69 | 9 / 0 |

累计 20,612 个真实动作，5,182 个完成联合前向重放，4,866 个用于联合更新，15,746 个因 KL 停更未用于联合更新，非法重放排除 0。Critic 使用全批。训练进程用时 25 分 28 秒。近目标 / 原孔口动作 14,160 / 6,452，发起 reset 106 / 38，交接 100 / 38，另有两个近目标 reset 失败，四个仍在前奏。所有 34 次新 Capture 都来自原孔口，训练精密 Success 为 0。完整训练权重为本实验 `round_05.pt`，`joint.pt` 指向它。

冻结基线和最终策略分别在近目标 33081–33088 上交接 7/8，精密 Success 均为 0/8。33085 两次均因实际剩余距离 0.985 mm 未交接。最终模型在其余七回合最接近轴向目标的采样时刻，轴向残差绝对值为 0.001–0.019 mm，同刻横向偏差为 0.565–0.619 mm，姿态误差为 0.436–1.835°。原孔口 21001–21004 的 Capture 从 4/4 降至 0/4，两者精密 Success 均为 0/4。最终原孔口回归四个回合都达到时限。工作基线继续使用原 Nominal 权重。

固定历史上，旧感知配旧 / 新 Actor 的平均归一化 Z 动作为 −0.04695 / +0.20945，新感知配旧 / 新 Actor 为 −0.04111 / +0.21046。新 Actor 在两种感知下均 80/80 上抬。41 维输入中 q、实测 TCP、上一动作相同。两套感知原始预测四元数点积均为正，按 w 选符号后 4/80 帧选到相反半球，姿态测地差最大约 0.70°。目标及预测 pose 输入最大分量差约 2.00，归一化 TCP 误差输入最大分量差 0.0133。实验最终策略的四条探针均值仍为负；真实原孔口回归前 20 步表现为下探减弱并伴随侧移。

复现时使用新的输出目录；归档目录包含 `updates.csv`、`episodes.csv`、`resets.json`、`probe_*.npz` 和三组评估轨迹。近目标训练前评估使用相同的 8 个 seed 和源权重。命令在项目根目录的 pose2insert 环境中执行。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
src="$root/nominal-progress-v1/round_05.pt"
out="$root/near-goal-curriculum-v1-repeat"
args=(--headless --enable_cameras --progress-reward --execution-mode nominal
      "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official")
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --reset-distribution near_goal --checkpoint "$src" --eval-seeds {33081..33088} --result-dir "$out/baseline"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train --reset-distribution mixed --fork-from "$src" --train-dir "$out" --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --reset-distribution near_goal --checkpoint "$out/joint.pt" --eval-seeds {33081..33088} --result-dir "$out/final_goal"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$out/joint.pt" --eval-seeds {21001..21004} --result-dir "$out/final_hole"
```



### 近目标固定 seed 的 pose 来源消融

冻结本课程最终权重 `round_05.pt`，在 33081–33088 上对照动作发生器与 in-hand pose 来源。Actor＋预测直接采用原 `final_goal/`，另外三组使用同样的 reset、Nominal、OSC、真实图像和原保护条件。每条轨迹保留自身实际动作历史，真值组的视觉预测也照常递推并检查失效。Actor 真值组在每次前向中同时替换手内 pose 并重算目标 TCP 与误差。控制律采用 Fixture 系 CAD 原点横向误差和旋转误差的 0.35 倍，单步转角上限 0.12°；横向小于 0.15 mm 且姿态小于 0.25° 时才指令轴向推进，单步轴向上限 0.08 mm，Plug 原点平移向量上限 0.10 mm。换算到 TCP 时补偿绕 CAD 原点旋转的力臂，再通过同一动作缩放和物理执行链。控制律分支的高斯样本及对数概率记作 NaN。

| 组别 | 交接 | 精密成功 | 前20步横向变化中位数 mm | 末态横向中位数 mm | 末态角度中位数 ° | 载荷峰值 合力 / 法向和 N |
|---|---:|---:|---:|---:|---:|---:|
| Actor＋预测 | 7/8 | 0/8 | +0.019 | 0.740 | 1.895 | 0.59 / 0.48 |
| Actor＋真值 | 7/8 | 0/8 | +0.035 | 0.642 | 1.361 | 0.58 / 0.46 |
| 控制律＋预测 | 8/8 | 0/8 | -0.244 | 0.256 | 0.620 | 0.78 / 0.62 |
| 控制律＋真值 | 7/8 | 5/8 | -0.411 | 0.076 | 0.021 | 0.05 / 0.00 |

横向变化取各回合真实 Plug 横向误差在第 20 步与交接时之差，再取中位数。各组实际闭环轨迹可从首个动作开始分岔。成功按原精密装配连续保持及夹持条件统计，分母含 reset 失败。日志和评估 NPZ 存在本课程缓存的 `pose-ablation-v1/<组别>/`。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo/near-goal-curriculum-v1"
group=actor_gt  # 也可指定 servo_pred 或 servo_gt
python scripts/run_00015.py --headless --enable_cameras --joint-ppo near-hole-parallel-evaluate \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" \
  --execution-mode nominal --progress-reward --reset-distribution near_goal --pose-ablation "$group" \
  --checkpoint "$root/round_05.pt" --eval-seeds {33081..33088} --result-dir "$root/pose-ablation-repeat/$group"
```

### 仿真真值手内 pose 的 Actor/Critic 训练对照

`--privileged-actor` 使用当前物理帧的 Plug-in-TCP 真值。采集和 PPO 概率重算都调用原 Actor 的 `geometry_input`，用同帧 TCP 和手内 pose 构造目标及误差。冻结 Encoder 以双侧 RGB、低维输入和最近最多 30 个真实帧生成 z，PPO 在本批复用该固定表征，并重算当前 Actor 概率。此分支跳过候选检索、Decoder 和预测近裁面保护；缺图、无效状态、碰撞、载荷、持物相对运动及真实成功条件仍生效。Actor 和独立 Critic 使用原 Adam 状态、学习率及 KL 停更条件，只有这两组参数更新。该策略依赖仿真特权输入。

为了与原五轮课程在共同起点比较，四个网络和优化器取自 `nominal-progress-v1/round_05.pt`。同样采样 80% 近目标、20% 原孔口 reset。前后分别在近目标 33081–33088、孔口 21001–21004 上实跑真值分支。该对照同时冻结感知并解除预测近裁面终止，结果用于判断准确位姿下的短预算可学习性。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
out="$root/privileged-actor-v1"
src="$root/nominal-progress-v1/round_05.pt"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode nominal --progress-reward --privileged-actor)
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train --reset-distribution mixed --fork-from "$src" --train-dir "$out" --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
# 使用相同参数分别评估训练前的 $src 与训练后的 $out/round_05.pt，各自指定独立结果目录。
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --reset-distribution near_goal --checkpoint "$out/round_05.pt" --eval-seeds {33081..33088} --result-dir "$out/repeat_goal"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --reset-distribution original --checkpoint "$out/round_05.pt" --eval-seeds {21001..21004} --result-dir "$out/repeat_hole"
```

五轮采集 20617 个动作，其中 4760 个用于 Actor 更新。Actor / Critic 分别更新 79 / 352 次，采集期间首次精密成功 0 次。最终权重与源权重逐张量核对，Encoder 与 Decoder 相等，Actor 与 Critic 均有更新。固定 seed 的确定性结果如下。

| 初态 | 策略 | 交接 | 策略获得 Capture 数 | 精密成功 |
|---|---|---:|---:|---:|
| 近目标 | 训练前 | 7/8 | 0 | 0/8 |
| 近目标 | 训练后 | 7/8 | 0 | 0/8 |
| 原孔口 | 训练前 | 4/4 | 1 | 0/4 |
| 原孔口 | 训练后 | 4/4 | 1 | 0/4 |

### 真值 Actor 的单批学习信号诊断

`scripts/oracle_00015.py reward` 按 checkpoint、pose 来源及 seed 读取近目标真实轨迹。A0 使用归档首帧基线和实际动作后 SAPU 分支，A1 独立维护分数，仅把正常分支的乘法权重固定为 1。首帧同时用 CAD 和真实交接变换核对。折扣从第一个动作的 0 次方开始。按真实 Plug 在 F 系的相邻位置定义退离（局部 +Z）；这包含成功后回正或调整的步。成功前、首次成功步和成功后三段都用回合起点的折扣。

下列命令在 `pose2insert` 中执行。输出目录独立，仅采一次新 batch。B0/B1 从同一行为 checkpoint 和两套 Adam 开始，共享实发动作、冻结 z、真值 pose、边界 bootstrap 和片段排列。两个分支的唯一优化配置差异为 Actor 学习率。固定输入探针比较在实际状态上的确定性指令，将 TCP 的平移与旋转一并换算到 Plug 原点。物理效果另由四个固定 seed 的回归测量。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
o="$root/oracle-learning-diagnostic-v1"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode nominal --progress-reward --privileged-actor)
python scripts/oracle_00015.py reward
python scripts/run_00015.py "${args[@]}" --oracle-batch --joint-ppo near-hole-parallel-train --reset-distribution mixed --train-dir "$o" --fork-from "$root/nominal-progress-v1/round_05.pt" --num-envs 64 --rollouts 1 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/oracle_00015.py update
for b in B0 B1; do
  python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --reset-distribution near_goal --checkpoint "$o/$b.pt" --result-dir "$o/eval_$b" --eval-seeds {33081..33084}
done
python scripts/oracle_00015.py compare
```

三组近目标归档各交接 7/8，33085 均在 reset 失败。共同 seed 的折扣回报 A0 均值（训练前 Actor、五轮后 Actor、真值纠偏）为 −0.0130、−0.0783、+0.6770；A1 为 −0.0125、−0.0780、+0.6768。纠偏的五条成功轨迹中两条成功后触发预测近裁面终止，完整回报只算到最后一个实际动作。其余三条成功到时限的轨迹也均优于各自配对 Actor。没有高穿透冻结。退离 Actor 在实际 +Z 步上的正密集贡献均值 +0.0118、负贡献 −0.0967，权重变化净贡献 +0.00213。逐 seed 及成功前/当步/后的账目见 `rewards.csv`。

唯一新批有 4,150 个动作（近目标 2,750、原孔口 1,400），64 个跨批截断均保留 bootstrap，12 次新 Capture、0 次 Success。原始 GAE 的分解见 `learning_signal.npz`；近目标实际退离步的平均即时奖励 −0.00058、价值差 +0.00066、原始 GAE +0.02367（其中后续折扣奖励项 +0.00447、折扣价值差项 +0.01920）。两分支 Critic 最终参数逐项相同。B0/B1 的全批末态 KL 为 0.01123/0.00157；Actor 实际使用 3,639/4,150 与 4,150/4,150 个样本。33081–33084 均交接，未更新、B0、B1 精密成功各 0/4。三组前 20 步实际轴向推进中位数 0.646/0.358/0.641 mm。B1 保住初段动作，三条轨迹后来越过目标轴向平面并触发手部与 Socket 接触。每条轨迹的同刻误差和结束原因见 `physical.csv`。这些结果只覆盖一次更新和这组固定 seed。

### 成功邻域真值策略基准（oracle-easy-v1）

每次 reset 在装配目标上方沿轴采样 0.35–0.55 mm，横向在半径 0.06 mm 的圆盘内按面积采样，旋转轴各向同性、整体转角均匀采样至 0.06°。快速抓持和就位后，按真实轴向残差 0.30–0.60 mm、横向范数 ≤0.08 mm、整体转角 ≤0.10° 验收。就位前后使用 CAD 网格检查，交接要求双指真实承载和手部净空，允许 Plug–Socket 零载荷。已捕获初态消耗 Capture 事件，实际首帧初始化差分奖励基线。

独立实验只从工作基线加载 Encoder、Pose Decoder。冻结的 Encoder 从真实 RGB 和因果历史产生本体 token；Actor 在采集和 PPO 重放中均使用同帧仿真真值手内位姿。Actor/Critic 和两套 Adam 重新初始化。Actor 最后线性层用正交权重（gain 0.01）和零偏置，六维可学习标准差初值为 0.05。Actor/Critic 学习率分别为 3e−5、3e−4。沿用 Nominal、原物理保护、原精密成功条件与差分 SDF+SAPU 奖励。训练 seed 从 80001 开始，确定性评估固定 35081–35088。

在项目根目录激活 `pose2insert` 后运行。初始化命令会保护已有权重。训练命令可从同目录完整 checkpoint 恢复，轮数为本实验的总目标。

```bash
o="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-easy-v1"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode nominal --progress-reward --privileged-actor --reset-distribution success_neighborhood)
python scripts/oracle_00015.py init-easy
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$o/round_00.pt" --eval-seeds {35081..35088} --result-dir "$o/before"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train --train-dir "$o" --resume --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$o/round_05.pt" --eval-seeds {35081..35088} --result-dir "$o/after"
```

**五轮物理采集与更新。** 训练 seed 80001–80128 全部交接，采集和 Actor 实际训练均为 20,544 个动作，两套 Adam 各更新 337 次。初始六维均值在第一轮实际观测上各分量绝对值均小于 0.00036，标准差 0.05；最终标准差为 0.04988–0.05005。Encoder、Decoder 与源权重逐张量相等。

| 轮 | 动作（全部用于 Actor） | Actor / Critic 更新 | 尝试 / 交接 | 新 Success | 加权平均 minibatch KL | 裁剪比例 | 采集 / 更新 s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 64 / 64 | 64 / 64 | 26 | 0.00174 | 0.95% | 181.0 / 0.47 |
| 2 | 4096 | 64 / 64 | 0 / 0 | 0 | 0.00848 | 13.21% | 168.2 / 0.32 |
| 3 | 4151 | 72 / 72 | 1 / 1 | 0 | 0.00808 | 12.17% | 169.6 / 0.35 |
| 4 | 4105 | 73 / 73 | 63 / 63 | 1 | 0.00432 | 4.26% | 175.8 / 0.37 |
| 5 | 4096 | 64 / 64 | 0 / 0 | 38 | 0.00366 | 3.20% | 173.1 / 0.31 |

训练真实交接的轴向残差 0.350–0.542 mm、横向 0.0066–0.0707 mm、转角 0.0016–0.0671°，双指中较小一侧法向载荷 2.55–2.57 N，Plug–Socket 首帧载荷均为零。128 个初始 Capture 均已消耗，训练 Capture 奖励为零。五轮合计 65 个不同回合首次精密成功；其中 26 个来自初始策略带噪声的第一批动作。结束的 64 个回合中 59 个到时限，5 个手部与 Socket 碰撞（第 3 轮 1 个，第 4 轮 4 个）。剩余 64 个在预算边界截断并 bootstrap。第 5 轮的 38 次成功来自跨批接续回合。所有轮次均未触发 KL 停更。训练进程约 15 分 04 秒；采集 867.81 s、更新 1.82 s。PyTorch 峰值预留 3.14 GiB，训练进程运行期间整卡按 5 s 抽样最高 10.75 GiB。

**固定 seed 确定性评估。** 下表每组三项为同一时刻的带符号轴向残差 mm、横向残差 mm、旋转测地角 °。动作编号从 1 起，破折号表示未成功。

| Seed | 初始轴 / 横 / 角 | 首次成功动作 前 / 后 | 训练前首次成功轴 / 横 / 角 | 训练前末态轴 / 横 / 角 | 训练后末态轴 / 横 / 角 |
|---:|---|---|---|---|---|
| 35081 | 0.518 / 0.042 / 0.018 | — / — | — | -2.372 / 0.506 / 0.106 | 0.612 / 0.349 / 0.191 |
| 35082 | 0.357 / 0.034 / 0.029 | 39 / — | 0.149 / 0.035 / 0.034 | -2.103 / 0.561 / 0.198 | 0.401 / 0.445 / 0.090 |
| 35083 | 0.389 / 0.033 / 0.004 | 41 / — | 0.145 / 0.054 / 0.023 | -2.158 / 0.528 / 0.168 | 0.489 / 0.339 / 0.203 |
| 35084 | 0.490 / 0.054 / 0.061 | — / — | — | -2.405 / 0.507 / 0.129 | 0.585 / 0.307 / 0.185 |
| 35085 | 0.421 / 0.047 / 0.008 | 46 / — | 0.145 / 0.053 / 0.013 | -2.177 / 0.555 / 0.186 | 0.465 / 0.383 / 0.092 |
| 35086 | 0.487 / 0.041 / 0.044 | 49 / — | 0.140 / 0.099 / 0.048 | -2.540 / 0.471 / 0.176 | 0.620 / 0.442 / 0.189 |
| 35087 | 0.364 / 0.051 / 0.043 | 39 / — | 0.147 / 0.018 / 0.048 | -2.591 / 0.549 / 0.217 | 0.452 / 0.368 / 0.128 |
| 35088 | 0.415 / 0.066 / 0.028 | 44 / — | 0.147 / 0.046 / 0.026 | -2.491 / 0.162 / 0.101 | 0.533 / 0.395 / 0.115 |

固定 8 个 seed 前后均交接 8/8，成功数 / 全部尝试与成功数 / 交接均从 6/8 变为 0/8。前后各 8 个回合均执行 255 个动作到时限，过载、手部碰撞、持物运动越界均为零。训练前成功回合首次达标后有 129–149 个物理子步仍在三项几何容差内（可不连续），最终全都离开。训练前 Plug–Socket 合力与法向载荷和峰值为 0.124 N、0.099 N；训练后均为 0 N。训练后每个 seed 的最小轴向残差为 0.352–0.515 mm，均未进入 ±0.20 mm。前 20 个动作先按 seed 求均值，再跨 seed 求均值，归一化 Fixture Z 从 −0.000063 变为 +0.00994（退出方向）。这解释了此次确定性评估中推进不足的表现；一次实验无法单独分辨奖励、信用分配与策略更新各自的作用。

初始、最终 checkpoint 分别为 `oracle-easy-v1/round_00.pt` 和 `round_05.pt`，本实验的 `joint.pt` 指向后者。训练前后评估进程分别耗时 7 分 58 秒、8 分 01 秒。逐轮数据在 `updates.csv`，实际交接在 `resets.json`，评估在 `before/` 和 `after/`。本机此次运行先通过 `source /tmp/p15env.sh` 激活环境并设置已有的 NVIDIA 动态库搜索路径。

**严格零动作检查（seed 35082）。** 在相同成功邻域重新物理 reset，交接实测轴向残差 0.3557 mm（此前评估 0.3570 mm）。跳过 Actor，连续下发 64 个六维全零动作，完成 320 个物理子步。目标在每个周期开始与实测 TCP 重合，随后 5 个子步固定。Fixture Z 上 TCP 下降 0.5037 mm、Plug 下降 0.5035 mm，第 40 个动作触发原精密成功，末态轴向残差 −0.1478 mm。全程 Plug–Socket 合力与法向载荷和均为零，双指载荷 2.565–2.574 N。手内 CAD 原点相对 TCP 的净平移为 0.0033 mm。

最后 32 个动作中，从实际下发力矩减去机器人自身重力项，再通过 TCP 雅可比转置最小二乘折算的修正力，沿 Fixture +Z 平均为 0.1828 N。独立 Plug 质量 0.019 kg，重力沿 Fixture Z 分量为 −0.1827 N。控制器读取机器人 articulation 的重力项，夹持载荷由反馈承担。每周期重设位置参考使上一周期积累的静差归零。OSC 使用的轴向速度 `J qdot` 平均 −1.869 mm/s，同窗 TCP 位姿差分 −0.567 mm/s。这一速度差的来源仍待分辨。结果支持持物状态下的零动作下移，尚未通过独立的载荷补偿对照量化各因素。

复现命令为 `python scripts/run_00015.py --headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --joint-ppo near-hole-zero-hold`。每物理子步的期望/实测位姿、OSC 速度、雅可比、重力力矩、指令与 PhysX 驱动力矩读回在 `oracle-easy-v1/zero-hold/35082.npz`。其中 `forces` 按策略步记录 Plug–Socket 峰值合力、峰值法向载荷和、手部–Socket 峰值法向载荷、步末左/右夹持法向载荷，单位 N。

**零动作单因素物理对照。** 复用上面的 35082 基线，每个对照在单独仿真进程中执行相同 reset，交接后才启用一个变化。三组交接时的实测 Plug/TCP 位姿与基线一致到记录精度，各执行 64 个全零动作、320 个物理子步。表中位移相对各自交接时刻，Fixture Z 正向为退出方向，横向为末态 XY 净位移的范数。

| 唯一变化 | TCP ΔZ mm | Plug ΔZ mm | Plug 横向 mm | Plug 转角变化 ° | 峰值合力 N | 首次精密成功动作 |
|---|---:|---:|---:|---:|---:|---:|
| 原 Nominal 基线 | −0.50372 | −0.50352 | 0.02308 | 0.0130 | 0 | 40 |
| 加入 19 g Plug 质心重力前馈 | +0.00004 | +0.00404 | 0.11264 | 0.0301 | 0 | — |
| 阻尼速度改用同一 TCP 在基座系的因果位姿差分 | −1.93367 | −1.93737 | 0.51843 | 0.1073 | 0.382 | — |
| 将零动作目标固定为交接时实测 TCP | −0.01163 | −0.01488 | 0.01346 | 0.0086 | 0 | — |

载荷前馈使用实测质量、当前 Plug 质心与 TCP 之间的力臂，将抵消重力的力与力矩通过雅可比转置加入关节力矩。速度对照使用相邻两个 240 Hz 物理时刻的同点同系位姿计算六维 twist，第一步使用交接前的最后一个真实物理区间。参考固定对照仅用于全零命令。所有组均保持双指接触且无保护终止。此 seed 上，单独补偿载荷基本消除轴向漂移，但横向漂移变大；单独固定位置参考也大幅减少下沉，最后 16 周期 Plug 仅再下移 0.00023 mm。单独替换速度反馈加大了漂移。它们反映局部零动作保持行为；奖励、Actor 和非零控制性能未在本组比较。

在上面的零动作命令末尾分别添加 `--zero-hold-factor payload`、`--zero-hold-factor velocity-fd`、`--zero-hold-factor fixed-target` 即可复现。分支轨迹在原目录 `35082-<factor>.npz`，原轨迹 `35082.npz` 保留。

**负载补偿的短程动作检查。** 保留 Nominal 每周期从实测 TCP 更新一次目标，沿用原 OSC 增益、保护和动作尺度。seed 35082 的全零轨迹中，Plug 沿 Fixture Y 移动 −0.11257 mm。由 TCP 平移、初始手内力臂随 TCP 转动、手内点相对 TCP 运动三项精确分解，分别为 −0.08300、−0.03015、+0.00058 mm。TCP 至 Plug 原点约 56.4 mm。固定交接参考仍只用作零动作对照。

同一成功邻域 seed 独立 reset 四次，初态在记录精度内一致。各沿单轴执行 8 周期归一化 ±0.10（当期目标偏置 ±0.08 mm），再执行 56 周期全零。下表均为实测 Fixture 系位移，单位 mm。全程 Plug–Socket 合力为零，双侧步末夹持载荷均超过 2.56 N。

| 指令 | 8 周期 TCP 指令轴位移 | Plug 指令轴位移 | 减同窗全零的 Plug 指令轴位移 | 后续 56 周期 Plug ΔY / ΔZ |
|---|---:|---:|---:|---:|
| +Z | −0.03452 | −0.02205 | −0.02615 | −0.09218 / −0.02216 |
| −Z | +0.04296 | +0.03884 | +0.03474 | −0.10125 / +0.01453 |
| +X | +0.15908 | +0.19021 | +0.18579 | −0.09299 / −0.17477 |
| −X | −0.17709 | −0.19914 | −0.20356 | −0.09801 / +0.12021 |

±Z 的目标坐标换算误差小于 0.1 µm。两段的 TCP 轴向速度按控制器 `J qdot` 积分为 +0.157 / −0.249 mm，与上表几何位移方向相反。该差异尚未定位到具体控制器或读回实现。

孔沿 seed 51010 交接时 Plug–Socket 法向载荷和为 0.321 N，第一个零动作末降到零。用既有下探/退离速率 −1 / +3 mm/s 生成 Nominal 增量，先退出 0.1033 mm，再下探 222 个动作实际仅前进 0.0071 mm，到 240 动作预算未再次触及孔沿。另一次较大指令的探索记录单独存为 `51010-rim-larger-command.npz`：再接触时合力峰值 3.978 N，反向第一周期法向载荷和为零，四周期退出 0.1244 mm。原小指令未完成完整轻触循环。补偿尚未通过执行基线验收，本轮未训练 PPO。此处质量、世界系质心和 TCP 力臂来自仿真，部署需独立提供质量、CAD 或标定质心及当前手内变换。

在 pose2insert 环境中从项目根目录运行，结果位于 `~/.cache/pose_while_inserting/joint-ppo/oracle-easy-v1/payload-motion/`：

```bash
for probe in pos-z neg-z pos-x neg-x rim; do
  python scripts/run_00015.py --headless --enable_cameras \
    "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" \
    --execution-mode nominal --joint-ppo payload-motion-check --payload-probe "$probe" || break
done
```

**±Z 逐物理步运动学核对（35082）。** 每次独立 reset 后执行原 8 个脉冲和 56 个零动作，记录 320 个相邻物理区间。核对脉冲使用前 40 个区间。物理步前后各自复制 PhysX 关节位置/速度、完整原始 Jacobian、TCP、Hand 原点和质心的世界位姿（wxyz）、世界系原生 Hand 质心速度。相邻步共享端点的记录逐值相等。固定基座实际为 true，臂关节列 0–6，Hand 刚体 8 对应 Jacobian 行块 7。场景 TGS，位置/速度迭代范围分别 1–255 / 0–255，FR3 配置 32/16，Plug 刚体 192/1，Socket 刚体 192/1、其 articulation 32/1。

原始 Hand Jacobian 的线速度行对应 Hand 质心。旧负载补偿路径从 Hand 原点取力臂，相差约 31.6 mm。仅在交接后启用负载补偿的路径修正为 `p_TCP − p_HandCOM`。以相同点、同刻比较，修正后 `J qdot` 与 PhysX 原生速度平移到 TCP 的线速度差 RMS 小于 0.00003 mm/s。下表使用脉冲期间累计的 Fixture Z 位移，单位 mm；速度积分使用每个子步的步前速度。

| 参考点 | 逐迭代外力 | 指令 | TCP 位姿实测 | Σ J Δq | Σ J qdot Δt |
|---|---|---|---:|---:|---:|
| 原 Hand 原点 | 关 | +Z | −0.03453 | −0.03078 | +0.15682 |
| 原 Hand 原点 | 关 | −Z | +0.04295 | +0.03813 | −0.24922 |
| Hand 质心 | 关 | +Z | −0.02731 | −0.02747 | +0.15701 |
| Hand 质心 | 关 | −Z | +0.04286 | +0.04289 | −0.24955 |
| Hand 质心 | 开 | +Z | −0.00969 | −0.00953 | +0.15388 |
| Hand 质心 | 开 | −Z | +0.03059 | +0.03063 | −0.24818 |

原设置修正参考点后，±Z 的逐步平移映射误差 RMS 为 0.216 / 0.189 µm，角增量误差 0.354 / 0.382 µrad。关节速度用区间两端梯形积分，七轴向量与位置差的逐步 RMS 为 12.75 / 17.68 µrad。第四关节在两条脉冲中位置读数均恒定，速度积分却为 +0.390 / −0.657 mrad。换用步末速度也保留轴向分歧。打开逐迭代外力后，七轴差仍为 13.96 / 17.37 µrad。两组交接时 Plug–Socket 均无接触，双指各约 2.57 N；同 seed 开关前后 Plug 位姿相差 0.0091 mm / 0.0045°，TCP 相差 0.2383 mm / 0.0920°。这是相近任务初态，抓持与机器人初态有差别。此开关没有解决速度积分与实测位移的方向分歧。求解器内部产生该差异的环节仍待定位。

按上节命令对 `pos-z`、`neg-z` 各运行一次得到修正参考点的默认 TGS 记录；再各添加 `--probe-external-forces-every-iteration` 得到单开关对照。修正前记录和两组新结果可用以下命令复算：

```bash
trace_dir="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-easy-v1/payload-motion/kinematics"
python scripts/check_payload_kinematics.py "$trace_dir"/*.npz
```

**求解器与第 4 关节（solver-diagnostic-v1）。** A0 使用上节已归档、交接后开启 COM 修正的 TGS 32/16 轨迹。A1 仅将 FR3 速度迭代设为 1；A2 仅改为 PGS。四次新 reset 均用 35082，沿用旧 IK 前奏。三组每次执行 8 个 ±Z 脉冲、56 个零动作。运行时场景外力逐迭代开关均为关，位置/速度迭代上下限保持 1–255 / 0–255，Plug 和 Socket 刚体均为 192/1，Socket articulation 为 32/1。迭代数取运行中场景与 articulation 属性，关节参数由 PhysX tensor view 读回。

第 4 关节在六条旧轨迹的每个 40 子步脉冲内均保持单一 float32 位型。A0 初值 −2.0812084674835205 rad，ULP 为 2.3842×10⁻⁷ rad。硬限位 [−3.04210, −0.15180] rad，距边界 0.96089 / 1.92941 rad，软限位几乎相同。交接后该轴驱动刚度、阻尼和 armature 为零。PhysX 的静摩擦力矩、动摩擦力矩和黏性系数均读回零；另在统一候选验收中核对了旧式 joint friction coefficient，七轴读回也均为零。双指与 Plug 的接触材料保持原样。该轴速度上限 2.62 rad/s、力矩上限 87 Nm。A0 命令与 PhysX actuation 读回逐值一致，脉冲时第 4 轴约 22.31–22.47 Nm。交接 TCP Jacobian 奇异值 [1.8312, 1.7505, 1.0913, 0.3760, 0.3503, 0.1998]，按原 m/rad 坐标不加重标度的条件数为 9.17。没有限位或驱动力矩饱和证据。

下表均为 Fixture 系 8 个动作内轴向位移（mm）。速度列依次为步前、步末和梯形积分。q4 两列为实测角增量与梯形速度积分（mrad）。

| 配置 / 指令 | TCP | Plug | ΣJΔq | ΣJq̇Δt 前 / 末 / 梯形 | q4 实测 / 积分 |
|---|---:|---:|---:|---:|---:|
| A0 TGS 32/16 +Z | −0.0273 | −0.0152 | −0.0275 | +0.1570 / +0.1682 / +0.1626 | 0 / +0.390 |
| A0 −Z | +0.0429 | +0.0383 | +0.0429 | −0.2495 / −0.2526 / −0.2511 | 0 / −0.657 |
| A1 TGS 32/1 +Z | −0.0171 | −0.0048 | −0.0170 | +0.1556 / +0.1668 / +0.1612 | 0 / +0.391 |
| A1 −Z | +0.0364 | +0.0327 | +0.0365 | −0.2486 / −0.2515 / −0.2500 | 0 / −0.655 |
| A2 PGS 32/16 +Z | +0.1544 | +0.1542 | +0.1541 | +0.1429 / +0.1525 / +0.1477 | +0.375 / +0.365 |
| A2 −Z | −0.2159 | −0.2160 | −0.2161 | −0.2154 / −0.2173 / −0.2164 | −0.587 / −0.581 |

| 配置 / 指令 | 脉冲 TCP 横向 mm / 转角 ° | 脉冲 Plug 横向 mm / 转角 ° | 后续 56 个零动作 Plug ΔXYZ mm |
|---|---:|---:|---|
| A0 +Z | 0.0655 / 0.0182 | 0.0747 / 0.0141 | -0.0465, -0.0850, -0.0205 |
| A0 −Z | 0.1010 / 0.0275 | 0.1232 / 0.0249 | +0.0359, -0.0938, +0.0199 |
| A1 +Z | 0.0404 / 0.0111 | 0.0463 / 0.0127 | -0.0194, -0.0005, -0.0132 |
| A1 −Z | 0.0856 / 0.0234 | 0.1087 / 0.0240 | +0.0272, -0.0097, +0.0171 |
| A2 +Z | 0.0090 / 0.0068 | 0.0160 / 0.0083 | +0.0264, -0.0392, +0.0624 |
| A2 −Z | 0.0056 / 0.0018 | 0.0049 / 0.0011 | +0.0378, -0.0437, -0.0443 |

A0/A1/A2 的 6 条轨迹均完成 64 个动作，Plug–Socket 合力、法向载荷和与手部–Socket 峰值均为零，双指步末法向载荷均高于 2.55 N。A0/A1/A2 首帧左右载荷分别为 2.565/2.574、2.568/2.570、2.550/2.553 N。相对 A0，A1 的 Plug / TCP 交接姿态相差 0.00824 mm、0.00808° / 0.00414 mm、0.00331°；A2 为 0.02467 mm、0.01371° / 0.20579 mm、0.10010°。七轴交接最大关节位置/速度差分别为 A1 0.0402 mrad / 0.000695 rad/s，A2 1.4910 mrad / 0.000208 rad/s。逐轴原始值保存在时间对齐的 NPZ 中。

统一 COM 执行候选复用 `tcp_jacobian_w`，将 PhysX 世界系 Jacobian 从刚体质心平移到 TCP，OSC 再将线速度与角速度行一起转到基座系。该候选覆盖抓持 Differential IK、快速 reset IK、OSC 及负载补偿。历史 checkpoint 和求解器消融仍可使用原前奏；`--unified-com` 显式启用候选。

**统一 COM、PGS 32/16 的执行验收。** seed 35082 的全零 64 周期，TCP 的轴向 / 横向 / 三维净漂移为 −0.0183 / 0.0474 / 0.0508 mm，Plug 为 −0.0182 / 0.0630 / 0.0656 mm。两者最大瞬时平移偏差分别为 0.0508 / 0.0656 mm；最大和末态转角分别为 TCP 0.0162°、Plug 0.0167°。最后 16 周期两者仍净移 0.0135 / 0.0170 mm。按本轮 0.05 mm 与 0.05° 的工程目标，角度过关，位置未过关。

同 seed 各自重新交接，8 周期小脉冲的 TCP 指令轴净位移：X +0.1745 / −0.1658 mm，Y +0.1893 / −0.2008 mm，Z +0.1542 / −0.2159 mm；绕 Fixture Y 的旋转向量分量 +0.0595 / −0.0634°。对应 Plug 为 X +0.2026 / −0.1877 mm、Y +0.2022 / −0.2159 mm、Z +0.1543 / −0.2156 mm、绕 Y +0.0601 / −0.0676°。旋转命令伴随 Plug 沿 X −0.1524 / +0.1675 mm 的运动。独立进程重复 +Z，初始 TCP、全部 320 个子步的 TCP/Plug 位姿及力矩读回在记录精度内一致。重复仅检验该 seed 下的幅度复现。

seed 51010 实际孔沿载荷和 0.1205 N，8 个零命令内卸载，随后 +Z 清开 3 步。原 −Z 轻触命令执行 229 步，Plug 下移 0.0934 mm，重新出现弱接触，法向载荷和峰值 0.0469 N、末值 0.0415 N。未达到既有 0.5 N 反向触发值，240 动作预算耗尽；没有执行再接触后的反向命令。全回合合力/法向和峰值 0.1211 / 0.1153 N，双指步末最小载荷 2.510 / 2.514 N，没有保护终止。此项验收未完成，保留 PGS 为候选。未改摩擦、限位或阈值，未启动 PPO。载荷补偿使用仿真实时质心。

从项目根目录复现（已激活 pose2insert）。第一组沿用原抓持前奏，第二组从抓持开始使用 COM 修正。首表的 A0 来自原文件，无需重跑。每个 probe 独立启动仿真并用既定 seed 交接；再次运行同名 probe 会写同名诊断文件。

```bash
easy="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-easy-v1"
out="$easy/solver-diagnostic-v1"
probe=(python scripts/run_00015.py --headless --enable_cameras
  "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
  --joint-ppo payload-motion-check --execution-mode nominal)
for solver in tgs-32-1 pgs-32-16; do
  for axis in pos-z neg-z; do "${probe[@]}" --solver-probe "$solver" --payload-probe "$axis"; done
done
for axis in zero pos-z neg-z pos-x neg-x pos-y neg-y pos-ry neg-ry rim; do
  "${probe[@]}" --solver-probe pgs-32-16 --unified-com --payload-probe "$axis"
done
python scripts/check_payload_kinematics.py "$easy"/payload-motion/kinematics/*-com-external-0.npz \
  "$out"/*.npz "$out"/unified-com/*.npz
```

**PGS 有界参考误差记忆（reference-memory-v1）。** 保留 PGS 32/16、统一 COM Jacobian、原负载补偿和原 Nominal 六维动作尺度。在 Fixture 系，令 `clip(v,c) = v min(1,c/‖v‖)`（零向量保持零）。每个 48 Hz 策略周期读一次实测 TCP 位姿 `p,R`，并使用上一周期实际下发的目标 `p_prev,R_prev`：

```text
p_ref = p + clip(p_prev − p, 0.10 mm) + Δp_action
R_ref = Exp(Δr_action) Exp(clip(Log(R_prev Rᵀ), 0.10°)) R
```

真实 reset 在物理交接时以实测 TCP 初始化上一目标。上限只作用于历史误差；动作仍使用 0.8 mm / 0.5°，新目标在随后五个物理子步内固定。执行候选通过 `bounded-reference` 显式选择。原 Nominal、历史 Leaky 和训练入口配置保留。

成功邻域 35082 使用同一初态。两种全零对照运行至 255 动作时限；新模式的 ±Z 各维持归一化 ±0.10 共 8 周期，此后全零至时限，保留前 64 周期与旧脉冲直接比较。孔沿 51010 分别对两种模式执行一次独立 reset。交接后第一动作直接沿 +Z 卸载，退出至少 0.08 mm 并清载后，以原 −1 mm/s 生成的增量重新接近孔沿。法向载荷和连续 5 个物理子步达到 0.03 N 时，在下一个策略周期下发原 +3 mm/s 的反向增量。退出 0.08 mm 并清载后再保持 16 周期。此阈值仅用于诊断触发，原 4 N / 6 N 等保护持续生效。

35082 四个新回合均在第 255 动作正常到时。交接 Plug 的 Fixture XYZ 为 (−0.04863, −0.01278, 0.33698) mm，左右夹持 2.5503 / 2.5530 N。下表三项依次为相对交接的末态净量、窗口内各物理子步的最大偏差、该窗口最后 16 个动作的净量。平移为三维范数，姿态为旋转测地角。

| 模式与指令 | 测点 | 前 64 平移 mm | 前 64 姿态 ° | 全回合平移 mm | 全回合姿态 ° |
|---|---|---:|---:|---:|---:|
| Nominal 全零 | TCP | 0.05077 / 0.05077 / 0.01349 | 0.01615 / 0.01615 / 0.00384 | 0.19856 / 0.19856 / 0.01321 | 0.06066 / 0.06066 / 0.00379 |
| Nominal 全零 | PLUG | 0.06555 / 0.06555 / 0.01702 | 0.01667 / 0.01667 / 0.00390 | 0.25603 / 0.25603 / 0.01637 | 0.06042 / 0.06046 / 0.00390 |
| 有界全零 | TCP | 0.00191 / 0.02059 / 0.00119 | 0.00086 / 0.00156 / 0.00023 | 0.00208 / 0.02059 / 0.00042 | 0.00149 / 0.00156 / 0.00013 |
| 有界全零 | PLUG | 0.00339 / 0.02105 / 0.00117 | 0.00303 / 0.00413 / 0.00049 | 0.00361 / 0.02105 / 0.00058 | 0.00325 / 0.00434 / 0.00098 |
| 有界 +Z 后全零 | TCP | 0.44247 / 0.48850 / 0.00195 | 0.00051 / 0.00664 / 0.00143 | 0.44271 / 0.48850 / 0.00039 | 0.00139 / 0.00664 / 0.00013 |
| 有界 +Z 后全零 | PLUG | 0.44278 / 0.48873 / 0.00076 | 0.00215 / 0.00846 / 0.00138 | 0.44277 / 0.48873 / 0.00007 | 0.00367 / 0.00846 / 0.00047 |
| 有界 −Z 后全零 | TCP | 0.49567 / 0.54182 / 0.00164 | 0.00130 / 0.00497 / 0.00117 | 0.49473 / 0.54182 / 0.00013 | 0.00140 / 0.00497 / 0.00009 |
| 有界 −Z 后全零 | PLUG | 0.49507 / 0.54190 / 0.00013 | 0.00390 / 0.00665 / 0.00220 | 0.49466 / 0.54190 / 0.00024 | 0.00366 / 0.00665 / 0.00053 |

有界全零的 TCP 和 Plug 均通过原 0.05 mm / 0.05° 目标，全程两种全零均未触发精密成功。脉冲前 8 步实际 TCP / Plug ΔZ：有界 +0.34196 / +0.34191 mm、−0.39544 / −0.39492 mm；复用同初态的原 Nominal 记录为 +0.15419 / +0.15433、−0.21588 / −0.21558 mm。非零阶段后，参考保留部分未跟上的位移，Plug 至第 64 步又移动 +0.1008 / −0.1001 mm。负 Z 轨迹第 9 动作首次精密成功；两条脉冲均无 Plug–Socket 载荷。此处成功由预设命令和真实物理状态产生，未执行学习策略。

51010 两个回合首帧法向载荷和均为 0.12049 N，交接后第一周期直接下发退出命令。两组均清载、重新接触、在载荷仍为正时执行反向命令、退出后无载保持 16 周期。下表的清载时间为从反向命令生效至第五个连续法向载荷和低于 0.0001 N 的物理子步（240 Hz）。

| 模式 | 首次退出 Plug ΔZ mm | 再接触第五 tick / 反向首 tick | 反向前 / 首子步 / 首周期末载荷 N | 清载子步数 | 反向退出 ΔZ mm | 随后 16 零动作 ΔZ mm |
|---|---:|---|---|---:|---:|---:|
| Nominal | +0.08152 | 1360 / 1362 | 0.04119 / 0.02906 / 0 | 8 | +0.08165 | +0.01806 |
| 有界参考 | +0.08121 | 1345 / 1347 | 0.14941 / 0.14186 / 0.10518 | 15 | +0.09798 | +0.09831 |

有界参考回合共 33 个动作，左右夹持逐子步最低 2.525 / 2.500 N，峰值合力 / 法向载荷和 0.15188 / 0.14941 N。Nominal 共 35 个动作。两组均未触发保护。新候选通过本次保持、±Z 主动运动和弱接触再退离检查；承载后停止命令仍可产生后续位移，不能将零动作理解为瞬时制动。结果限于本次两个物理初态。

后续若接入 64 环境，每个槽需持有独立的 Fixture 系上一期望位姿，初始化源为该槽真实交接 TCP。物理回合跨 rollout 或 PPO 更新时保留该目标；按当前网络重建感知状态时不能改写已执行命令的参考。进程重启并物理 reset 后重新初始化。训练与评估需在配置、checkpoint 中显式记录执行模式、限幅、求解器、统一 Jacobian 与补偿源。该目标是新增内部状态，现有 Actor/Critic 输入都未显式包含它。正式训练需明确是依赖因果历史估计，还是提供可部署的参考误差给相应输入；这会影响可观测性和旧权重兼容性。本次未更改输入，也未将仿真实时质心当作部署信息源。

在 pose2insert 环境、项目根目录运行：

```bash
probe=(python scripts/run_00015.py --headless --enable_cameras
  "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
  --joint-ppo payload-motion-check --solver-probe pgs-32-16 --unified-com --reference-memory-check)
for mode in nominal bounded-reference; do
  for test in zero rim; do "${probe[@]}" --execution-mode "$mode" --payload-probe "$test"; done
done
for test in pos-z neg-z; do "${probe[@]}" --execution-mode bounded-reference --payload-probe "$test"; done
out="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-easy-v1/reference-memory-v1"
python scripts/check_payload_kinematics.py "$out"/*.npz
```

## 当前机器与版本

部署机器：`rlc123@192.168.0.106`（SSH 别名 `rlc123`）。以下命令在该机器执行。

| 项目 | 实测值 |
| --- | --- |
| 项目根目录 | `/home/rlc123/pose_while_inserting` |
| Conda | 现有 `/home/rlc123/anaconda3` |
| 环境 / 解释器 | `pose2insert` / `/home/rlc123/anaconda3/envs/pose2insert/bin/python` |
| Python | `3.11.18 (main, Oct 26 2026, 11:35:17) [GCC 15.3.0]` |
| Isaac Sim | `5.1.0-rc.19+release.26219.9c81211b.gl` |
| Isaac Sim 路径 | `/home/rlc123/isaacsim` |
| Isaac Lab | `v2.3.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0` |
| Isaac Lab 路径 | `/home/rlc123/IsaacLab` |
| PyTorch / torchvision | `2.7.0+cu128` / `0.22.0+cu128` |
| PyTorch CUDA / GPU | `12.8` / `NVIDIA GeForce RTX 4090 D` |

新环境 Python 补丁版本为 3.11.18；没有修改原 Isaac Sim 自带的 Python。

## 激活与项目安装

```bash
source /home/rlc123/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd /home/rlc123/pose_while_inserting
PYTHONPATH= python -m pip install -e source/pose_while_inserting
```

安装时仅对 pip 命令清空 `PYTHONPATH`，避免仿真器预捆绑包参与依赖解析；不会清除当前 shell 的运行时设置。依赖均安装到独立环境，未安装到 base、系统或 Isaac Sim 自带 Python。

## Isaac Sim / Lab 接入方式

已执行本机官方入口 `./isaaclab.sh --conda pose2insert` 和激活环境后的 `./isaaclab.sh --install none`，跳过可选 RL 框架。沿用已有 `_isaac_sim -> /home/rlc123/isaacsim` 链接和本机源码，没有重装仿真器或升级 Lab。

官方环境激活脚本设置 `ISAACLAB_PATH`、`ISAAC_PATH`、`CARB_APP_PATH`、`EXP_PATH`、运行库路径并加载 `setup_conda_env.sh`。环境专用 `t0_pose2insert.sh` 在此后、torch hook 前，把当前环境的 site-packages 放在 Sim prebundle 之前，并设置用户可写的 `TMPDIR`。对应 hook 源文件保存在 `environment/activate.sh` 与 `environment/deactivate.sh`，实际部署在 `$CONDA_PREFIX/etc/conda/{activate.d,deactivate.d}/t0_pose2insert.sh`。

官方安装脚本中核心包安装曾因 flatdict 的构建失败而漏装。已固定构建工具后补装同一路径的核心包，并通过完整依赖检查：

- `flatdict==4.0.1` 构建需要 `pkg_resources`，采用 `setuptools==80.9.0`。
- Isaac Lab RL 基础包要求 `packaging<24`，采用 `packaging==23.2`、`wheel==0.45.1`、`pytest==8.4.2`。
- Torch 版本遵循本机 v2.3.2 安装脚本的 CUDA 12.8 配置。

**已知 Conda 提示：** 在激活 Sim 路径后直接执行某些 Conda 命令，base 的 Anaconda 插件可能因跨 Python 版本的 `PYTHONPATH` 报 `pydantic_core` 导入提示。已验证普通激活和 Python/Sim 运行正常，退出环境也成功；未改动 base。退出环境时可避免该提示：

```bash
unset PYTHONPATH
conda deactivate
```

## 验证命令

激活后，在项目目录之外运行：

```bash
cd /tmp
python -c 'import sys, pose_while_inserting; print(sys.executable); print(sys.version); print(pose_while_inserting.__file__)'
python /home/rlc123/pose_while_inserting/scripts/check_environment.py
python /home/rlc123/pose_while_inserting/scripts/check_environment.py --app
PYTHONPATH= python -m pip check
```

检查脚本验证解释器、Python 主次版本、editable 元数据、Lab 源码路径与提交、Torch 实际来源及 CUDA。空应用在独立子进程中先创建 `AppLauncher`，以 headless 模式执行 10 次应用更新，然后 `app.close()`；设置 `fast_shutdown=False`，要求正常返回及进程退出码 0，超时为 180 秒。它不创建物理场景或加载任务资产，不能据此推断物理任务可用。

## 实际验证结果（2026-11-17）

本轮检查确认已有 `pose2insert`、Isaac Sim/Lab 接入和 editable 项目包有效，直接复用，没有重建环境或重复安装依赖。实际从 `/tmp` 执行 `scripts/check_environment.py --app`（使用上文绝对路径）及 `PYTHONPATH= python -m pip check`，均通过。

- 从 `/tmp` 导入项目包成功，路径为 `source/pose_while_inserting/pose_while_inserting/__init__.py`，editable 元数据为 true；导入不启动 Kit。
- 解释器来自 `pose2insert`，Python 为 3.11.18。
- Lab 来源为上述现有 v2.3.2 源码，提交匹配。
- Torch 来自环境自己的 site-packages；CUDA 可用，检测到 RTX 4090 D。
- `pip check`：`No broken requirements found.`
- 空应用：`EMPTY_APP_UPDATED_10`、`EMPTY_APP_CLOSED` 均出现，退出码 0，检查器输出 `EMPTY_APP_OK`。本轮日志未发现 Error/Fatal/Traceback；有 headless 下无默认显示、MaterialX、PhysX 插件依赖声明、已弃用 dynamic_control、CPU powersave 和 IOMMU 警告，未阻塞本次空应用启动与正常退出。
- Isaac Lab tracked 源码无新增修改，已有未跟踪文件保留。

日志存放在 `/home/rlc123/.cache/pose_while_inserting/`，不纳入项目 Git；本项目已初始化独立本地 Git 仓库，无远程推送。

## AutoMate 00015 单组资产

配置与场景代码：`source/pose_while_inserting/pose_while_inserting/automate_00015.py`；运行入口：`scripts/run_00015.py`。`SceneConfig` 是资产目录、初态、目标位姿及物理参数的配置来源。现有 editable 安装直接识别该模块，无需重装环境。

资产来源为现有 Isaac Lab 的 `assembly_tasks_cfg.py` 中 `Insertion.assembly_dir` 所指向的 NVIDIA 资源；代码只使用 `ISAACLAB_NUCLEUS_DIR` 解析资源根目录，不导入 AutoMate 任务环境。实际成功加载的地址为：

- `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/AutoMate/00015/plug.usd`
- `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/AutoMate/00015/socket.usd`

USD 引用的 configuration/几何层由 USD resolver 正常加载；未复制资产或修改上游文件。首次读取或缓存缺失时需要能访问上述资源服务器。

几何与物理约定：

- 米制、Z-up，四元数顺序为 `(w, x, y, z)`，不缩放 CAD。
- socket 固定于世界，保留资产自带固定根关节；使用无可动关节的 `Articulation` 管理它，不引入机器人。
- plug 初态在 socket 坐标系的正 Z 方向分离；装配目标为相对平移零、相对旋转单位四元数，即两者原点和朝向重合。插入方向为 **socket 局部坐标系的 -Z**；当前 socket 朝向为单位旋转，因此也等于世界 -Z。
- plug 为动态刚体。此接入场景没有夹持机器人，明确关闭 plug 重力，避免自由落体影响独立的加载与重置检查。
- 保留 USD 的合并碰撞结构；仅在场景内解除实例化并将实际碰撞 Xform 设置为 **SDF、分辨率 256**，不对可视网格额外添加碰撞。
- 步进前检查新初态包围盒具有大于接触偏移范围的间隙。本轮未重复装配几何和碰撞精度基线验证，也未执行插入任务。

### 运行

在 `rlc123@192.168.0.106` 执行：

```bash
source /home/rlc123/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd /home/rlc123/pose_while_inserting
timeout --kill-after=20s 180s python -u scripts/run_00015.py --headless --steps 120
```

`--steps` 为总物理步数，至少 2，默认 120；时间步长见 `SceneConfig`。前半程给 plug 一个世界坐标系横向测试速度，确认它确实可运动；中点重置其完整位姿和速度，后半程核对复位状态并持续检查 socket 固定及状态有限。该速度仅用于接入检查，不是插入策略。脚本在 `finally` 中释放仿真上下文、关闭 stage 和应用；进程异常或外层超时不会被转换为成功。

在有显示服务的本机终端可去掉 `--headless` 打开窗口，步数仍有限；本轮实际验证的是 headless 模式。

### 本轮实际检查（2026-12-01）

上述 headless 命令完成 120 步，**进程退出码 0**：

- 两个真实资产及其合并碰撞几何均加载成功，SDF 分辨率读回为 256。
- 新初态包围盒垂直间隙约 54.6 mm，超过两侧 contact offset 之和。
- plug 前 60 步横向移动约 5 mm；中点重置后，位姿与速度恢复初态，后续 60 步保持复位状态；socket 始终固定。
- 每步读取的刚体状态数值均有限；输出 `SCENE_OK` 和 `APP_CLOSED`，正常结束。
- 接入中修正了合并碰撞节点的覆盖位置，以及退出时保留资产引用导致的 PhysX tensor view 释放问题。最终通过日志无 Error/Fatal/Traceback；仍有无显示服务、MaterialX、CPU powersave、IOMMU 等平台警告。

原始运行日志：`/home/rlc123/.cache/pose_while_inserting/00015-scene.log`，不纳入 Git。此结果只证明单组资产加载、短时步进及重置可用，不代表接触插入或训练已经验证。

## FR3 与 Franka Hand 空载验证

在远程主机执行以下命令。此模式每阶段 120 个物理步，依次完成初态保持、闭合、张开、定姿上移和重置保持，共 600 步。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd ~/pose_while_inserting
timeout -k 15s 240s python -u scripts/run_00015.py --fr3 --steps 120 --headless
```

机器人配置位于包内 `fr3.py`。资源由 `ISAAC_NUCLEUS_DIR/Robots/FrankaRobotics/FrankaFR3/fr3.usd` 解析。USD articulation root 为 `/fr3`，在场景中映射到 `/World/FR3`。原有 root_joint 将 fr3_link0 固定于世界。基座世界位置为 (0.65, 0, 0) m，朝向为单位旋转。七个旋转关节 fr3_joint1–7 的初始角依次为 (0, −0.6, 0, −2, 0, 1.6, 0.7) rad。正常重力下采用隐式位置驱动（刚度 1200、阻尼 80）和 PhysX 手臂重力补偿。

模型自带的 Franka Hand 通过固定关节连接到 fr3_link8。左右指均为移动关节。主动 fr3_finger_joint1 的刚度为 6000、阻尼为 80，右指 fr3_finger_joint2 沿用资产的 mimic，referenceJoint 指向左指，gearing 为 −1，从指独立驱动刚度和阻尼为零。初始每指位移为 30 mm。

末端 link 为 fr3_hand，TCP 直接读取固定子刚体 fr3_hand_tcp 的 link pose。hand → TCP 平移为 (0, 0, 0.1034) m、旋转为 (1, 0, 0, 0)。使用 Isaac Lab 阻尼最小二乘微分 IK，将 TCP 沿世界 +Z 移动 15 mm 并保持方向。位置和雅可比均使用世界坐标轴。双 XENSE 的任务 TCP 待机械集成后确定。

实测双指闭合到各 5.000 mm，随后张开到各 35.000 mm。初态机器人与两个工件沿世界 X 的保守间距至少 244.7 mm。本次 TCP 世界位姿如下，位置单位为米，四元数顺序为 wxyz。

| 时刻 | 位置 | 四元数 | 距目标的位置 / 角度误差 |
| --- | --- | --- | --- |
| 目标 | (1.0320991, 0.00000024, 0.6132330) | (0.0042615, 0.9940972, 0.0424731, 0.0997424) | — |
| 运动前 | (1.0320991, 0.00000024, 0.5982330) | (0.0042615, 0.9940972, 0.0424731, 0.0997424) | 15.000 mm / 1.26e−7 rad |
| 运动后 | (1.0321187, 0.00000020, 0.6131905) | (0.0042609, 0.9940990, 0.0424729, 0.0997249) | 0.0468 mm / 3.51e−5 rad |

重置时写回全部关节位置、速度和驱动目标，清零附加力矩目标，恢复 IK 的 TCP 目标，并调用现有 plug 重置函数。保持阶段重新逐步计算重力补偿。实测初态保持和重置保持阶段手臂最大角偏差均小于 2e−10 rad，手指位移偏差为零。重置状态、驱动目标、IK 目标和保持结束时速度检查均通过。程序输出 `FR3_OK`、`APP_CLOSED`，退出码 0。PhysX 对原资产 fr3_link8 和 fr3_hand_tcp 的惯量采用小球近似，此次结果仅覆盖空载运动学与保持。原始输出位于本机缓存 `~/.cache/pose_while_inserting/fr3-run.log`。

## 双侧 XENSE G1-WS 机械接入进度

项目方案选用双侧 G1-WS。两侧实物的完整型号、版本和装配关系待核实。项目内此前没有对应 CAD。官方 WS 壳体和 G1-WS 系列 Franka Panda 转接件的原始 STEP 与米制 USD 保存在 `assets/xense/g1_ws/`。[XENSE 传感器 CAD 与尺寸图](https://docs.xenserobotics.com/en/docs/latest/hardware/sensor-models/) · [XENSE 转接件 CAD](https://docs.xenserobotics.com/en/docs/latest/hardware/adapters/)

| 原始 CAD | 导入 USD | 沿 CAD X、Y、Z 的包围盒尺寸（mm） |
| --- | --- | --- |
| `ws-sensor-model.stp` | `ws-sensor-model.usdc` | 52.800 × 22.015 × 27.000 |
| `g1-ws-franka-panda.stp` | `g1-ws-franka-panda.usdc` | 18.300 × 17.900 × 27.000 |

USD 为 Z-up，保留零件 CAD 轴向，顶点由 mm 转为 m。传感器保留两个 STEP 实体，转接件为一个实体。外接触平面属于传感器主体网格。USD 中的 `NominalContact` 是该平面的机械参考系，原点取外平面包围框中心，在传感器 CAD 系为 (28.777, 22.0147, 0) mm。局部 +X 沿 CAD +X，+Y 沿 CAD −Z，+Z 为朝外法向，沿 CAD +Y。此坐标描述未受压的物理表面，有效感测区域的边界尚未确认。

### FR3 双侧 WS 名义装配与空载验证

`--xense` 采用 A 方案。每个运动夹指引用同一份 `candidate-fit.usda`，传感器与转接件孔轴对齐、上表面齐平，保留 CAD 中约 0.115 mm 的台阶间隙。CAD +X 指向 Hand +Z，左、右侧 CAD +Y 分别指向 Hand −Y、+Y。转接件原点在对应夹指系分别为 (0, +21.914701813, 25) 和 (0, −21.914701813, 25) mm。双 M4 孔的中心连线沿 Hand X，间距 12 mm，转接件贴厚 6 mm 的滑块内侧。[Franka Hand 接口图 5.5](https://download.franka.de/documents/Product%20Manual%20Franka%20Hand_R50010_1.1_EN.pdf#page=13)

场景保留原有手指刚体和 mimic。`fr3-slider.usdc` 从 FR3 原左指视觉网格中裁出导座与名义滑块外形，右侧通过旋转复用。安装模式停用整指视觉及覆盖旧指部的三个碰撞盒，仅保留原导座盒。WS、转接件和 NominalContact 以几何或坐标节点接入。有重力夹持模式的负载、碰撞和固定参考坐标见下一节。

每指关节位移 qL、qR 都以向外为正。`xense.py` 将 PhysX 夹指实时位姿与 USD 子坐标逐级组合，输出接触面在原生 `fr3_hand_tcp` 系的位置、wxyz 四元数和 +Z 外法向。将两原点之差投影到左侧外法向取得有符号间距，再用 `g0_sim + qL + qR` 独立核对。g0_sim 来自装配变换，本次为 −0.200000 mm（显示舍入）。左、右外法向分别沿 TCP −Y、+Y，对称开合时中点约为 (0, 0, 9.277) mm。

| 实际保持状态 | 每指读数（mm） | 左 / 右接触原点的 TCP Y（mm） | 面间距（mm） |
| --- | ---: | ---: | ---: |
| 初始张开 | 10.0000 | +9.9000 / −9.9000 | 19.8000 |
| 收拢 | 5.0001 | +4.9001 / −4.9001 | 9.8001 |
| 重新张开 | 9.9999 | +9.8999 / −9.8999 | 19.7998 |
| 从收拢位重置并保持 | 10.0000 | +9.9000 / −9.9000 | 19.8000 |

本轮命令区间为每指 5–10 mm。两个检查位的左右组件网格沿开合轴分离，组件与手掌视觉网格的间隙保守下界均为 1 mm。重置恢复了关节位置、速度、驱动目标与接触坐标。此前一次进程在输出 APP_CLOSED 后段错误，调试运行未复现，最终独立 headless 运行输出 XENSE_OK 和 APP_CLOSED，进程退出码 0。原始运行输出位于 `~/.cache/pose_while_inserting/xense-fr3.log`。

在 192.168.0.106 上执行下列命令。本机保存有官方 5.1 资产及其引用层的缓存，供云端连接超时时使用。每个保持段 60 个物理步，图形桌面查看时去掉 `--headless`，可增大 `--steps` 延长观察时间。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd ~/pose_while_inserting
python -X faulthandler -u scripts/run_00015.py --xense --steps 60 --headless \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

## 双侧 WS 对 00015 的有重力夹持

在远程主机运行以下命令。每步 1/240 s，`--steps 240` 指定提升过程为 1 s。图形桌面查看时去掉 `--headless`。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd ~/pose_while_inserting
python -X faulthandler -u scripts/run_00015.py --grasp --headless --steps 240 \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

抓持部位为 plug 局部 z = 39.5 mm 的宽头双平面，此处横向宽 10.246 mm。预抓持将这两个面置于左右接触片之间，细长插入段朝外。每指预开 5.273 mm、闭合目标 4.473 mm，闭合指令以 12 mm/s 递进。左指使用隐式驱动，刚度 8000 N/m、阻尼 45 N·s/m，`effort_limit_sim` 为 8 N，速度上限 60 mm/s。右指沿用 mimic。位置写入仅发生于初始化和重置。

刚性接触片取 CAD 平面内的 24 × 14 × 2 mm 区域，外表面为 NominalContact 的 z = 0。壳体凸包截至壳体顶面，附片、支架和滑块使用凸包。接触片与其支撑几何使用既有静、动摩擦系数 0.75，恢复系数 0，contact offset 为 0.25 mm。官方 plug 沿用分辨率 256 的 SDF。加载实测 plug 质量 0.019 kg、重力 (0, 0, −9.81) m/s²，PhysX 惯量矩阵对角约 (3.4250e−6, 3.4250e−6, 1.5734e−7) kg·m²。

本模式按每个运动夹指统一写入质量、质心和合成惯量。传感器按 CAD 实体 16.3054 cm³ 与等效密度 1.2 g/cm³ 估算为 19.57 g；支架按 CAD 实体 4.0079 cm³ 与铝材密度 2.7 g/cm³ 估算为 10.82 g；导座与滑块按两个名义铝块估算为 10.55 g。每侧加载读回 40.934 g。转动惯量由各零件体积惯量和平行轴定理合成，接触片已计入传感器总量。这些是仿真估值。原空载资产的 fr3_link8、fr3_hand_tcp 实际各回退为 1 kg，抓持模式将两者改为对应父 link 下的固定 Xform，link7 直接固定连接手体。原 TCP 偏移保留，IK 从手体雅可比换算至 TCP。

无外部支撑的单次运行结果如下。相对漂移均从闭合建立预载后的保持起点计算，力为左右夹指与 plug 各自配对的法向力均值。

| 阶段 | TCP / plug 世界 Z 累计升高（mm） | 左 / 右法向力（N） | 相对 TCP 最大平移 / 转角 |
| --- | ---: | ---: | ---: |
| 保持 1.5 s | 0.000 / 约 0.000 | 2.995 / 2.998 | 0.00067 mm / 0.00127° |
| 平滑上移 1 s | 9.755 / 9.763 | 2.995 / 2.998 | 0.01015 mm / 0.00206° |
| 再保持 0.4 s | 9.919 / 9.923 | 2.995 / 2.998 | 0.00798 mm / 0.00136° |

保持时左、右关节读数约 5.2221 / 5.2226 mm，接触面间距 10.2447 mm。计入切向力后，两指受到的平均世界 Z 向力分别为 −0.07494、−0.11145 N，对应 plug 向上受力约 0.18639 N。逐步转换受载接触点到各自 NominalContact 系，两个刚体配对的受载点均在刚性接触片内，距外平面小于 0.003 mm。张开后约 0.18 s 内下落 132.91 mm，末速度 −1.594 m/s，两侧配对力归零。重置恢复 plug 初态、关节状态和驱动目标，输出 GRASP_OK、APP_CLOSED，进程退出码 0。原始日志为 `~/.cache/pose_while_inserting/grasp-00015.log`。

## 00015 确定初态的对齐插入

在远程主机的 `pose2insert` 环境和项目根目录运行。图形桌面去掉 `--headless` 可查看实际物理步进。

```bash
python -X faulthandler -u scripts/run_00015.py --insert --headless \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

目标为 plug 与 socket 的原点、朝向重合。原宽头居中夹持会使 WS 壳体与 socket 网格相交。插入模式将相同的宽头截面在现有接触片上向指尖移 7 mm。重新截取 plug 局部 z = 39.5 mm，双平面宽仍为 10.246 mm。以稳定抓持的实际变换将组件放到装配目标，壳体、接触片、转接件、Hand 碰撞体与 socket 顶面分别有至少约 4.04、9.57、50.32、68.32 mm 的轴向净空。FR3 原资产关节限位内可解出目标 TCP 的 IK。

socket 固定在世界位置 (1.041, −0.003, 0.504) m，四元数 wxyz 约 (0.994097, −0.004262, −0.099742, 0.042473)。保持抓持 1.5 s 后，用实测 `T_TCP_plug` 求 `T_W_TCP_target = T_W_socket × T_socket_plug_target × inverse(T_TCP_plug)`。预插入沿 socket 局部 +Z 留出 30 mm 原点偏移，初始对齐后尖端在 socket 顶面上方约 4.6 mm。沿局部 −Z 以最多 5 mm/s 推进，步长 1/240 s，到位再保持 0.5 s。夹力、摩擦、碰撞、重力与 --grasp 一致。闭合后至重置前，plug 完全由接触带动。

机械臂各关节力矩上限读回为 (87, 87, 87, 87, 12, 12, 12) N·m，主动指上限 8 N。每步给 IK 的 TCP 目标相对实测 TCP 最多超前 0.8 mm、0.5°。监测 plug–socket 法向矢量和、摩擦矢量和及两者合力。合力超过 4 N、各点法向载荷绝对值之和超过 6 N、手部与 socket 载荷超过 0.02 N、相对夹持漂移超过 0.6 mm 或 2°，均停止推进并重置。若轴向跟踪落后至少 0.4 mm，连续 0.45 s 未前进 0.1 mm，也触发停止。通过条件包括保持末段至少连续 0.1 s 实际轴向误差小于 0.20 mm、横向误差小于 0.15 mm、姿态误差小于 0.25°，且两侧仍夹持。

稳定抓持时左、右指与 plug 的平均法向力分别为 2.995、2.998 N；采用同一个 plug 接触视图读取的左指参照配对为 2.995 N。实测 TCP 到 plug 平移为 (−0.2562, −0.0007, 56.2702) mm，四元数 wxyz 约 (0.00000018, 0.99999744, −0.00000139, 0.00224286)。下表使用实际 plug 状态，轴向残差以 socket 的 +Z 为正。

| 时刻 | 轴向残差（mm） | 横向偏差（mm） | 姿态误差（°） |
| --- | ---: | ---: | ---: |
| 预插入对齐后 | +30.06190 | 0.02286 | 0.00232 |
| 1440 步推进后 | +0.33298 | 0.01272 | 0.00498 |
| 再保持 120 步后 | −0.00149 | 0.01274 | 0.00891 |

推进及保持时，plug–socket 法向项、摩擦项、两者矢量合力和轴向合力的峰值均为 0 N。左右夹指组件（含壳体和转接件）及 Hand 对 socket 的配对载荷也均为 0 N。此次为对齐间隙插入，记录未显示底部压紧。相对稳定抓持基准，plug 对 TCP 的最终平移与旋转变化为 0.00086 mm、0.00052°，全程峰值为 0.01561 mm、0.00697°。最终持续满足装配位姿阈值 0.471 s，双侧仍夹持，终止原因为 assembled。机器人、驱动目标与 plug 初态重置检查通过，进程退出码 0。原始日志：`~/.cache/pose_while_inserting/insert-00015.log`。

### 孔口偏置轻触与退离

在上面的运行命令中把 `--insert` 改为 `--touch`。保留指尖方向 7 mm 的抓持位置。在 socket 上方沿局部 +X 偏置 5.10 mm，再以 1 mm/s 沿局部 −Z 下探。逐步读取 plug–socket 配对各有效接触点法向载荷的绝对值之和。首个达到 0.5 N 的物理步即取消下探，从该步的实测 TCP 沿局部 +Z 退离。实测 plug 原点高于 29.5 mm（孔沿高 25.384 mm）且配对法向载荷与合力归零后横向回中。原有异常停止条件继续生效。

## 双侧 WS 局部深度观测

在已激活的 `pose2insert` 中，从项目根目录运行：

```bash
python -u scripts/run_00015.py --observe --steps 120 --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

两台相机是左右运动夹指 `WS/Sensor/NominalContact` 的子节点，共用 TacSL 的 TiledCamera 渲染和无接触参考接口。图像列向右为接触系 +X（向指尖），行向下为 +Y，光轴为 +Z（朝夹持区域）。夹持截面沿用向指尖偏移 7 mm 的配置。碰撞仍用原有刚性片和壳体。观测模式仅在场景中的壳体视觉网格开窗，并隐藏专用碰撞几何的可视表示。

名义针孔在接触面后 15 mm；在接触面取 24 × 14 mm 的视野，与既有刚性片的矩形大小一致。图像为 144 × 84 像素（该平面约 0.167 mm/px）。在接触面前 0.5 mm 放置仅参与成像的平面，使空视野有可测参考深度。视野、投影、分辨率及光学参考平面均为仿真假设。该构造能观测物体进入这层空间，包括未与刚性片接触的部分。

`PairedObservation.sample` 返回同一物理步的 CPU 数据。缓存 `~/.cache/pose_while_inserting/ws-depth/` 含三个同结构的 NPZ（`no_contact`、`stable`、`released`）及左右并排的 `preview.png`。

| 字段 | 形状、单位与含义 |
| --- | --- |
| `physics_step`, `sides` | 标量步号，侧序固定为 `[left, right]` |
| `depth_m`, `reference_m` | float32，形状 (2, 84, 144)，分别为当前与无接触时沿相机光轴的表面深度，米 |
| `depth_delta_m`, `height_m` | 同形状，米。前者是参考减当前；后者取 max(深度差 − 0.0005 m, 0)，表示侵入名义刚性片表面的几何高度近似 |
| `valid` | 同形状布尔值；两帧均有有限正深度时有效。保留相机原始读数，无效处的差值及高度记为 NaN |
| `joint_position_m`, `joint_opening_m`, `contact_gap_m` | 左右实际关节位移 (2,)，两指关节位移之和（标量），右接触面中心沿左接触面法向的实测间距（标量），均为米 |

本机短运行中每侧 12,096 个像素全部有效。无接触参考约为 15.500 mm；稳定夹持时两侧深度差超过 0.25 mm 的区域各有 1,451 像素，中心在图像中心向指尖约 7.2 mm 处。释放后各像素深度与各自参考相差小于 0.00002 mm。

PhysX 左右指与 plug 的配对力、三维接触点和物体真值仅用于抓持诊断。此版本的原生 TacSL 在初始化相机时会同时启动 GelSight 渲染器，项目用深度子类保留其相机与采集流程，关闭独立力场。在已检查的 WS CAD、项目缓存及 Lab 传感器配置中，缺少配套 WS 无接触背景 `bg.jpg`、包含三通道斜率响应系数的 `polycalib.npz` 以及对应的光学像素尺度。刚性基线 `--observe` 输出深度和刚性几何高度近似，未提供 WS RGB 或实测凝胶形变。

## 名义胶面与 GelSight 光学外观代理

在上述深度命令中将 `--observe` 换为 `--observe-rgb`，保留 `--enable_cameras`。新模式使用相同的 A 安装、7 mm 指尖偏置和抓持动作，输出位于 `~/.cache/pose_while_inserting/ws-rgb/`。三个 NPZ 与 `preview.png` 对应无接触、稳定夹持、释放后；原刚性样本位于同级 `ws-depth/`。

只有两块 2 mm 厚的接触片绑定 PhysX 柔顺接触材料。名义法向弹簧刚度为 4,000 N/m，阻尼为 5 N·s/m，沿用静、动摩擦系数 0.75。选值参考单个接触点承载 0.6 N 时约 0.15 mm 的静态压入；整指配对载荷包含多个接触点。用于渲染的 `height_m = max(reference_m − depth_m − 0.0005, 0)` 表示相对未受压名义面的几何压入，未乘增益。深度差超过 0.25 mm 的区域仅用于几何定位。局部柔顺由接触求解器近似，未标定 WS 胶体的材料响应。

RGB 使用 Isaac Lab v2.3.2 的 `GelsightRender` 和 `GELSIGHT_R15_CFG`。在相机与光学图像中心对齐的名义映射中，R1.5 列向右对应 WS −Y，行向下对应 WS +X。将高度场按米制位置映射到 R1.5 原始 240 × 320 栅格（宽 × 高，0.0877 mm/px），在原始背景和空间多项式坐标上渲染；WS 视野外取零压入。再将 RGB 采回 WS 的 144 × 84 网格。两侧共享同一套 R1.5 标定，WS 标定仍缺失。官方配套文件已缓存于夹爪演示所用的离线资产根目录下 `Isaac/IsaacLab/TacSL/gelsight_r15_data/`。[R1.5 背景](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/TacSL/gelsight_r15_data/bg.jpg) · [R1.5 光学系数](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/TacSL/gelsight_r15_data/polycalib.npz)

`sample()` 增加 `rgb`，形状 (2, 84, 144, 3)，左右顺序，通道 RGB，uint8 [0,255]。深度和开度字段沿用上表。保存的帧另含诊断字段 `diag_pair_normal_N`（左右指与 plug 的配对法向力矢量模，N）与 `diag_plug_in_tcp_xyz_wxyz`（plug 相对 TCP 的位置，米，和 wxyz 四元数）。独立 TacSL 力场分支关闭。

一次运行在步 3、396、655 采样。稳定帧左右配对法向载荷 2.567 / 2.570 N，最大压入 0.1097 / 0.1177 mm，相对无接触帧的 RGB 单通道最大变化 67 / 72 级。持物上移时 plug 相对 TCP 最大平移变化 0.00953 mm、转角变化 0.00226°。释放后 plug 下落 132.57 mm，两侧载荷和高度归零，RGB 与各自无接触帧逐像素相同。

## 00015 候选位姿的前向接触渲染

激活 `pose2insert` 后在项目根目录运行。入口默认读取上节的 `ws-rgb/stable.npz`，比较图写入 `~/.cache/pose_while_inserting/ws-candidates/comparison.png`。可用 `--sample`、`--output` 指定路径。Kit 仅提供本机 USD、Warp 和光学资源接口，全程使用缓存帧，无物理步进。

```bash
python -u scripts/compare_00015.py --headless \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

初始化包内 `candidate_00015.CandidateRenderer(device)` 后可复用其 00015 视觉三角网格、夹指运动学、像素射线和 R1.5 适配器。调用 `render(pose, joints, reference_m, valid)`，其中 `pose` 为 plug 原始刚体/CAD 坐标系相对 TCP 的 `[x,y,z,w,i,j,k]`，位置单位 m；`joints=[qL,qR]` 为实际夹指位移（m）。`reference_m` 和布尔掩码 `valid` 来自同一观测，形状均为 (2,84,144)。先从 FR3 关节坐标和 A 安装得到 TCP 下的左右 NominalContact，再计算 `inverse(T_tcp_sensor) @ T_tcp_plug`。在近裁剪平面发射穿过像素中心的射线，命中距离按光轴方向余弦换算为轴向深度。无遮挡使用该像素的无接触参考。

输出依左、右排列。`depth_m`、`depth_delta_m`、`height_m` 为 (2,84,144)，单位 m；无效处为 NaN。`contact` 为同形状布尔值，表示相对未压面侵入超过 10 µm。`rgb` 为 (2,84,144,3) 的 uint8 RGB，使用原 R1.5 光学映射。比较入口从诊断字段构造真值和扰动候选；评分只用固定有效像素上的 RGB 三通道 MAE（0–255 灰阶值），高度 MAE 单独报告。图中差值放大 4 倍用于显示。

稳定帧为第 396 步。真值诊断候选的左右 RGB MAE 为 0.000083、0.000220，高度 MAE 为 0.00115、0.00037 µm；阈值接触区域 IoU 均为 1。TCP 坐标系下沿 X/Y/Z 分别平移 +0.17/+0.05/+0.03 mm 时，双侧 RGB MAE 分别为 0.38784、0.21984、0.06938。保持 plug 原点位置，绕其自身 Z/Y 轴分别旋转 +0.5°/+0.05° 时得分为 0.15686、0.21036。各候选均单独施加一个扰动。这些误差衡量该缓存姿态下两种渲染的一致性。

## 单帧 RGB 局部位姿精化

激活 `pose2insert` 后从项目根目录运行：

```bash
python -u scripts/run_refine_00015.py --headless \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

包内 `refine_00015.refine_pose(renderer, rgb, joints, reference_m, valid, initial_pose, *, maxfev=600)` 复用传入的候选渲染器。输入按上一节的左右顺序与单位，RGB 为 uint8，位姿为 TCP 下的米制 xyz 与 wxyz。返回已评估候选中 RGB MAE 最低的 `.pose`，以及初始和最佳的图像、评分、实际调用数、求解秒数和 SciPy 终止信息。固定有效像素上合并左右 RGB 通道计算 MAE；诊断真值由运行入口在三次求解结束后单独读取。

名义初值由对称夹指接触面中点、向指尖 7 mm 的放置偏移和 plug 的 39.5 mm 夹持截面计算，得到 TCP 位置 (0,0,55.777) mm，四元数 (0,1,0,0)。以初始 plug 原点为旋转中心，位置更新为 `p0 + Δp_tcp`，朝向更新为 `R0 @ Exp(Δr_plug)`。有界 Powell 的六维变量均在 [−1,1]；平移分别乘 (0.75,0.20,0.75) mm，旋转向量各分量乘 0.6°（用弧度计算）。对置接触面的开合方向取更窄的位置范围。三组初值和边界固定，`xtol=0.001`、`ftol=0.0001`。A 相对名义初值平移 (+0.25,+0.04,−0.20) mm，旋转向量 (+0.15,−0.20,+0.30)°；B 两向量均取反。

同一稳定帧（步 396）上，名义、A、B 的 RGB MAE 分别从 0.99115、0.99084、0.79781 降至 0.06265、0.24104、0.02382。最终平移误差分别为 0.2058、0.3709、0.1227 mm，旋转测地误差分别为 0.3035°、0.5629°、0.1733°，渲染次数为 178、313、513。事后评估显示，A 初值到真值的 TCP Z 位移超过其局部搜索半宽。脚本打印逐组初始与最终误差及耗时，图保存在 `~/.cache/pose_while_inserting/ws-refine/comparison.png`。

## AutoMate 通用 64 点采样

离线入口读取官方 5.1 AutoMate 每组的 `plug.obj`、`socket.obj`（CAD 原点，m）。100 个五位数字 ID 与退出距离来自 `disassembly_dist.json`。沿用 Lab 装配目标（原点、朝向重合）及 Fixture 局部 −Z 插入方向。默认退出上限为各组退出距离加 10 mm 自由行程；横向 5.1 mm、倾斜 2° 为本项目离线筛选范围。输入可通过 `--root`、`--goal x y z w i j k`、`--axis x y z`、`--approach-m`、`--lateral-m`、`--tilt-deg` 替换。资产来自 NVIDIA 的 [AutoMate 任务元数据](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/AutoMate/disassembly_dist.json)，每个 ID 的两个 OBJ 与该文件位于同一资产目录下的对应子目录。

激活 `pose2insert` 后，从项目根目录执行。原始 OBJ 和元数据在本机既有离线官方资产缓存。采样无需启动仿真。

```bash
python scripts/sample_automate_points.py --ids 00015 00081 00271 00471 --preview 00015 00081 00271 00471
OPENBLAS_NUM_THREADS=1 python scripts/sample_automate_points.py --all
```

`automate_points.sample_plug_points(plug, fixture, T_F_P_goal, insertion_F, approach_m, lateral_m, tilt_deg)` 接受两份 (顶点, 三角形索引) 与任务输入，返回原始 Plug 系 float32 米制 `query_points_P[64,3]` 和 `axial_bin[64]`。每组仅保存一份 `data/automate/<ID>.npz`。运行时直接加载，数组行号即共享点编号。

- `Sampling` 默认种子 1729。按面积分层抽取 8192 个三角面点，按长度抽取 2048 个棱边点（相邻面夹角 ≥30°，也包括边界和非流形边）。无棱边时只使用表面候选。
- 在退出比例 0、0.5、1 处各查询对中状态、两个横向轴的四个正负偏移、四个倾斜及四个偏移与倾斜组合，共 39 个静态姿态。倾斜绕 Plug 原点，轴从 Fixture 插入方向构造。保留任何姿态下接近表面或进入实体的候选；近表面阈值为目标姿态下 Plug 两个横向宽度较小者的 3%，限制在 0.15–1 mm。每组直接查询自己的 Fixture 三角网格。非闭合或绕向不一致时仅依据无符号表面距离筛选。
- 用 `−R_F_P_goal.T @ insertion_F`（单位方向）定义从前导到尾端的轴向次序。在合格候选的有效轴向范围内归一化后分四区，各取 16 点。各区优先覆盖近表面、棱边和前导极值，再对整个三维点集做最远点采样，让相隔的区域竞争覆盖。空区或稀疏区转移配额，优先补给已分配数最少的非耗尽区。跨度 ≤ Plug 包围盒对角线的 1e−5 时合为一区。总候选不足时统一按 4 倍、16 倍加密，再不足则报错。最终按分区、轴向值及 CAD xyz 稳定排序。
- 已检查 100/100 对，最大点面距离 4.64 nm。97 对四区均为 16 点。00271、00470、00648 的分配分别为 (32,0,0,32)、(18,18,18,10)、(22,21,0,21)。四个代表资产独立重生成的点与编号逐项一致。11 个 Fixture 使用无符号筛选：00103、00117、00138、00192、00301、00345、00417、00444、00471、00615、00726。预览在 `~/.cache/pose_while_inserting/automate-points/preview.png`。

## 00015 固定查询点与 Fixture SDF

按项目 `Phase1_Model_Framework.pdf` 第 6 节、9.5.2 节，辅助损失与 Critic 读取同一份 `data/automate/00015.npz`。每帧只查询一次真实距离。历史手工点序的标签须由完整 Fixture 相对位姿重新计算。包内 `data/00015_geometry.npz` 只保存原有距离网格和元数据。Warp 从原始 socket 视觉 CAD 计算最近三角面距离及绕数符号：实体外（含孔腔）为正，内为负。第一个网格节点在 Fixture 系 (−18,−18,−4) mm，末节点在 (18,18,106) mm，三轴节点间距 0.2 mm。磁盘数组 `sdf_m[z,y,x]` 形状 (551,181,181)，float32，单位 m；元数据原点与间距按 xyz。覆盖对齐装配、5.1 mm 孔沿偏置、30 mm 预插入和原始场景轴向 80 mm 初态的选定点。越界查询显式报错。三线性插值保留坐标梯度；离散网格的零等值面有插值误差。

```python
from pose_while_inserting.sdf_00015 import FixtureSDF

geo = FixtureSDF().to(T_hat_TCP_P)
d_gt = geo.true_distances(T_gt_F_P)  # (...,64)，m，停止梯度
loss, d_hat = geo.pose_loss(T_F_TCP, T_hat_TCP_P, d_gt)
critic_sdf = geo.critic_input(d_gt)
```

输入为列向量约定的齐次刚体变换 `(...,4,4)`，平移为 m，支持 batch。预测使用 `T_F_TCP @ T_hat_TCP_P`；`query(xyz_F)` 可直接批量查询 Fixture 点坐标。损失对各点和批次均匀求均值，采用单位转折点 Huber。两个可单独设置的工程默认值为 `s_d=0.001` m（距离残差尺度）和 `ell_C=0.010` m（Critic 的真实距离尺度）。调用与训练只依赖 PyTorch、NumPy 和随包数据，可以直接使用已激活的 `pose2insert`。

在项目根目录复核附带数据并生成点位图：

```bash
python -u scripts/prepare_sdf_00015.py --headless \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

上述检查从 USD 独立复核已保存的点，用原距离场重新查询装配、轴向 30 mm 预插入和 80 mm 初态的三个 64 维向量。本机三组距离范围分别为 [0.490,4.943]、[5.985,30.403]、[54.707,80.296] mm；匹配位姿损失为零，扰动反传通过六维中心差分。装配位姿下，新点的 SDF 插值相对独立三角面查询最大误差 10.41 µm。`--build` 仅在需要重新烘焙 00015 Fixture 距离场时使用。单件点位图位于 `~/.cache/pose_while_inserting/sdf-00015/query_points.png`。

## 依赖记录与重建

- `environment/conda-explicit.txt`：Linux x86_64 Conda 包快照。
- `environment/requirements-lock.txt`：实际环境全部 pip 包版本，以及本机 editable 源码路径。
- `environment/constraints.txt`：Lab 版本与兼容性约束。
- `environment/build-constraints.txt`：旧依赖构建兼容性约束。

这些记录绑定本机路径和上述 Lab commit。Conda explicit 不包含 pip 安装的全部依赖，须与 pip 记录配合使用；恢复 pip 记录中的可编辑路径前，必须先保证现有 Lab 源码仍是上述固定版本。不要在已存在的同名环境上盲目重建。

需要安装或补齐官方依赖时，在已激活的 `pose2insert` 中使用：

```bash
cd /home/rlc123/IsaacLab
PYTHONPATH= \
PIP_CONSTRAINT=/home/rlc123/pose_while_inserting/environment/constraints.txt \
PIP_BUILD_CONSTRAINT=/home/rlc123/pose_while_inserting/environment/build-constraints.txt \
./isaaclab.sh --install none
```

若未来重建已移除的环境，先在 Lab 根目录执行 `./isaaclab.sh --conda pose2insert`，激活新环境，安装上述官方依赖，复制两个附加 hook 到对应目录，再重新激活。也可在恢复 Conda 包后按完整 pip 快照安装：

```bash
PYTHONPATH= \
PIP_BUILD_CONSTRAINT=/home/rlc123/pose_while_inserting/environment/build-constraints.txt \
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
-r /home/rlc123/pose_while_inserting/environment/requirements-lock.txt
```

重建后必须重新执行环境检查和空应用检查。环境本体、缓存、运行日志不纳入 Git。

## 双侧接触 mask 与候选匹配

在项目根目录、已激活的 `pose2insert` 环境运行。已有缓存和冻结权重时，只需最后一条命令。

```bash
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
for clip in calibration holdout; do
  python scripts/run_00015.py --mask-clip "$clip" --steps 120 --headless --enable_cameras --kit_args="$asset_arg" || break
done
python scripts/diagnose_masks.py --fit
python scripts/diagnose_masks.py --headless --kit_args="$asset_arg"
```

`--fit` 使用标定片段和已有 `ws-rgb/no_contact.npz` 的固定 RGB 参考，重建包内 `data/r15_mask_weights.npy`。两次抓持都沿用原驱动及胶面参数；标定与独立检查的向指尖偏移分别为 7 和 3 mm。采样模式将固定 socket 放在世界 (1.043, 0, 0.482) m，结束释放时仍在 00015 SDF 有效域内。每段 18 帧，保留无接触、闭合、稳定及释放过程。缓存目录 `~/.cache/pose_while_inserting/ws-mask/` 包含两条 NPZ 和 `comparison.png`。

- **观测。** `RGBSupport().extract(rgb, reference_rgb, valid, available)` 返回左右完整图像的布尔 mask。输入 RGB 为 uint8，顺序 [left,right]，形状 (2,84,144,3)。R1.5 代理主要对表面斜率敏感。提取器对有符号参考差的各颜色通道进行二维泊松积分，用 18 个光学特征和一个偏置做逐像素逻辑分类。系数由标定片段的近边界、内部和背景像素拟合，推理时固定。保留原像素坐标、洞和分离区域。监督阈值统一为扣除测量偏置后的 `height_m > 10 µm`。阈值附近的浅接触存在光学歧义。
- **候选。** `CandidateRenderer.render_contact(pose, joints, reference_m, valid)` 返回 `contact, candidate_valid, reason`。每个候选使用同帧的实测两指位移，按像素中心从针孔投射到 CAD。针孔落入 plug、压入超过相机可观测的 0.5 mm 或数值异常都会使候选无效。这是局部成像几何检查。原 RGB 渲染入口仍使用既有近裁剪设置。
- **比较。** `compare_masks(observed, predicted, valid, available, candidate_valid)` 接受单个或 K 个候选。返回 float32 的 `channels`，形状 (2,3,84,144) 或 (K,2,3,84,144)，通道依次为观测、预测和有符号的观测减预测。无效像素填零。还返回逐侧 `dice, boundary_px, boundary_norm`，有效侧等权求和的 `cost = Σ(1 − Dice + boundary_norm)`，以及 `available, contact_evidence, candidate_valid`。边界包括孔洞，由四邻域腐蚀提取；两个方向的最近边界平均距离各占一半，除以图像对角线 hypot(84,144)。一侧恰有一张空 mask 时该侧代价 2；双方均为空时为 0，且该侧没有接触定位证据。缺测侧指标为 NaN。双侧缺测或非法候选的总代价为 +∞。
- **同步标签。** 每条片段保存 `physics_step, phase, sides, rgb, valid, available, reference_m, joint_position_m, contact_gap_m`。独立字段 `label_mask, label_T_F_TCP, label_T_TCP_P, label_sdf_m` 用于监督及评估。每帧调用一次 `FixtureSDF.true_distances(T_F_TCP @ T_TCP_P)`，输出依包内共享顺序排列的 64 个米制距离。旧 RGB 缓存仅用于图像检查。
- **留出结果。** 11 个有接触的采样时刻逐侧平均，左/右 Dice 0.9764/0.9823，IoU 0.9565/0.9657，对称边界误差 0.425/0.340 px。最后一帧浅接触误差最大，左侧 2.483 px。稳定时日志真值候选的双侧代价 0.04867，TCP Z +0.03 mm 为 0.04506；这条观测不足以唯一分辨两者。完整逐帧及逐候选数值由诊断入口输出。

## 固定 in-hand 位姿库与 Top-8 检索

项目根目录、`pose2insert` 环境下运行。库已随包保存，通常只需运行第二条 Python 命令。

```bash
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
python scripts/retrieve_00015.py --build --headless --kit_args="$asset_arg"
python scripts/retrieve_00015.py --headless --kit_args="$asset_arg"
```

- **库。** `data/inhand_00015.npz` 的 `poses[N_lib,7]` 按固定行号保存 `T_TCP_P`，依次为原始 Plug CAD 原点在 TCP 中的 xyz（m）和 wxyz。以已配置的抓持点 (0,0,39.5) mm 为转动中心，先在 plug 系右乘旋转增量，再将该抓持点在 TCP 系平移。相对名义抓持点的 xyz 范围分别为 ±3、±0.2、[−15,+1] mm；最后一维对应沿接触片相对中心 ±8 mm。允许的 plug 局部旋转向量分量范围分别为 ±4、±4、±6°。这是面向同一宽头夹持方式的工程范围：保留 24×14 mm 接触片内的位置变化，并允许宽头边缘因小角度转动产生亚毫米级法向位移。最终 CAD 原点 TCP 坐标的轴向包围范围为 x [−5.66,+5.59]、y [−2.95,+2.96]、z [40.70,56.78] mm。
- **构建。** `inhand_library.build_library` 由 CAD renderer、名义 pose、CAD 抓持点、范围、探测开度和参考深度驱动。1 个名义位姿，加 25 个轴向位置 × 3 个横向位置的平行放置；另取 2048 个全范围扰动与 512 个近对齐扰动（横向 x/y 和旋转范围乘 0.2，轴向全范围），采用 scrambled Sobol，种子分别为 19、20。四个离线探测开度按夹指运动学与宽头 10.246 mm 算得，每指约 5.103、5.223、5.423、4.923 mm。在任一开度满足双侧均有超过 10 µm 的支撑像素，且通过已有针孔及 0.5 mm 压入限制即入库。2636 个提案得到 **2528 个几何可行位姿**，逐姿态的动力学抓持稳定性仍未验证。39 个 Plug–Fixture 探测姿态和 64 个 SDF 点分别属于此前的两项几何计算。
- **检索。** `retrieve_top8(renderer, poses, observed, joints, reference_m, valid, available)` 对每行使用同一对实测关节位移重新投射 CAD，复用既有双侧 Dice 和归一化边界代价。代价升序，同分按固定行号；与已选 pose 的原点距离 ≤0.4 mm 且旋转测地角 ≤1° 时抑制。四元数正负等价，未折叠 CAD 对称性。返回实际长度 K≤8 的 `index, pose, cost, dice, boundary_px, boundary_norm, candidate_valid, candidate_mask` 及 float32 `channels[K,2,3,84,144]`。另返回 `count, geometry_valid_count, rankable_count, available, contact_evidence` 及全库 `library_cost`。两侧有效空图可产生零代价，定位证据为假；双侧缺图返回 K=0。
- **留出检查。** 在冻结库后读取独立片段。检索结束才用真值按 `hypot(原点距离_mm, 39.5 × 测地角_rad)` 选择最近行。稳定帧全库最近、Top-8 最近和首名的成对误差（mm/°）分别为 0.295/0.319、0.256/0.497、0.256/0.497；释放前浅接触帧分别为 0.299/0.319、0.451/0.358、0.514/0.358。浅接触时全库最近行的原始评分排名为 1310。RTX 4090 D 上三个有接触代表帧的全库检索实测 7.21–10.18 s/帧，不含启动和观测 mask 提取。诊断输出逐候选分项、固定 ID 与成对误差，并将并排图写入 `~/.cache/pose_while_inserting/ws-library/top8.png`。

## 真实 reset 首帧感知训练

在项目根目录、`pose2insert` 环境下运行。已有样本和权重时可直接运行最后一条。前两条重新采集与准备固定检索，第三条会写入新的模型权重。

```bash
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
python scripts/run_00015.py --reset-frames --headless --enable_cameras --kit_args="$asset_arg"
python scripts/first_pose.py prepare  --headless --kit_args="$asset_arg"
python scripts/first_pose.py train    --headless --kit_args="$asset_arg"
python scripts/first_pose.py evaluate --headless --kit_args="$asset_arg"
```

- **样本。** 16 次独立物理 reset，各自重新放置、闭合并保持 1.5 s，通过已有双侧载荷、接触位置与相对漂移检查后开始感知 episode。准备阶段先验使用种子 41，抓持点在 TCP 的 x 偏移 ±1.3 mm、向指尖偏移 −3 至 +6 mm，绕 plug 局部 y 转动 ±2°。按预设 episode 0–11 训练、12–15 留出。每行一个真实首帧，物理步号、reset 与 30 位历史标记随行保存；只有最后一位有效，上一策略动作是 reset 零值。原始 RGB 为 uint8 [left,right]；低维输入为七轴关节角、Fixture 系 TCP xyz/wxyz、`opening_m=joint_opening_m=qL+qR` 和上一归一化动作。另存 qL/qR、面间距、有效像素、参考深度与独立的真值 pose、T_F_TCP、64 维 SDF。缓存文件为 `~/.cache/pose_while_inserting/first-pose/frames.npz`。
- **模型。** `first_frame_pose.Config` 保存网络尺度和训练参数。宽向拼接的 RGB 除以 255；关节角除以 π，Fixture 系平移除以 0.1 m，开度除以 0.01 m。低维 MLP 取 SiLU，末层 LayerNorm。两条独立 CNN 均取 GN8，每侧 11×18 个空间位置，加固定二维正弦余弦位置编码与可学习侧别编码。Encoder 用一层帧内 self-attention、两层历史 cross-attention、可学习 lag 与本体模态编码。各注意力块均为 128 维、4 头、Pre-LN、SiLU FFN 256、dropout 0。输入支持完整 30 帧，丢弃最近 reset 之前及无效位置；当前 M 为 [B,397,128]，末位本体 token 为 z。完整窗口形状检查得到 11910 个 K/V，reset 时只读取 397 个。本轮物理训练数据只覆盖单帧。
- **细化。** 候选平移以 TCP (0,0,50) mm 为中心，按 (6,3,10) mm 缩放；Rot6D 按旋转矩阵前两列依次拼接。每一轮共享 Decoder 用完整 M，执行两块 cross-attention → self-attention → FFN。线性六维头给出 TCP 系增量，位置独立相加，旋转用 Exp 左乘。训练集 Top-8 初始误差中位数 0.901 mm / 1.323°，90 分位 1.736 mm / 2.403°；残差尺度取 1 mm / 1°。每次参数更新取一条训练 episode，两枚局部范围内的检索候选（≤2.5 mm、≤3°），再取两枚有合法双侧支撑的真值扰动（TCP 平移分量 ±0.75/0.08/0.75 mm，旋转分量 ±0.8°）。只缓存固定帧的观测 mask 与初始检索。每次训练前向重算 M，每次 pose 更新后按实测开度重渲染；仅在硬渲染入口 detach。评估对全部 Top-8 执行两轮，以几何有效候选的最终显式代价选择。
- **训练与结果。** 监督施加于第二轮，平移用按 1 mm 缩放的逐轴 Huber，旋转用 1−(单位四元数内积)²，SDF 用现有 1 mm 距离尺度的均匀 Huber；三项权重 1、2000、0.5。AdamW，学习率 0.0002，weight decay 0.001，梯度范数裁剪 1，种子 71，16 epoch 共 192 步。末轮训练原始三项为 0.13235、0.00009787、0.08379。Encoder / Decoder 参数变化 L2 分别为 1.2605 / 1.6334。四个留出 episode 的全部 32 枚同 ID 候选平均误差由 1.121 mm / 1.718° 变为 1.142 mm / 1.723°；重新评分选出的四个最终结果均值为 1.274 mm / 1.749°。首帧链路和梯度已验证，这批留出结果未显示平均精度改善。模型及配置在同一缓存目录的 `model.pt`，并排图在 `holdout.png`，评估入口输出每个库 ID 的初始、第一轮及第二轮误差。

### 同候选残差诊断

复用上节的环境与 `asset_arg`。结果位于 `~/.cache/pose_while_inserting/first-pose/`。

```bash
python scripts/first_pose.py evaluate-train --headless --kit_args="$asset_arg"
python scripts/first_pose.py fit-four --headless --kit_args="$asset_arg"
```

`evaluate-train` 读取原 `model.pt`，对训练集 96 个固定 Top-8 候选及按原种子重放的第一个 epoch 的 48 个实际训练起点逐轮评估。输出 `train_top8.npz`、`train_epoch1.npz`；每条保留 episode、候选 ID、初始与两轮 pose、合法性和四项指标（mm、°、64 点平均 SDF Huber、加权联合损失）。局部扰动以 episode 内的负编号区分。Top-8 平均误差 1.010 mm / 1.509° → 1.004 / 1.507 → 1.001 / 1.506；重放的训练起点平均误差 0.677 / 0.866 → 0.676 / 0.862 → 0.680 / 0.859。

`fit-four` 从原权重出发，在训练 episode 0–3 各固定两个检索候选、两个合法真值扰动，每步重算 memory、两轮更新与重渲染；沿用原损失和 AdamW 超参数，使用新的优化器状态。每 32 步检查固定候选。若末轮的平移和旋转均值及中位数较候选初值均下降超过 35%，至少 3 个 episode 两项均值改善，且全部更新合法，连续两次满足即停止，上限 512 步。本次在 224 和 256 步达到条件。16 个起点平均 0.870 mm / 0.989°，追加拟合后第一轮 0.455 / 0.634，第二轮 0.222 / 0.394。诊断权重为 `four_diagnostic.pt`，起始和结束记录为 `four_start.npz`、`four_final.npz`。

原留出日志的 A（初始首名）、B（固定 A 的 ID 更新两轮）、C（更新后按原评分换选）已整理到 `holdout_abc.csv`。`evaluate` 也会输出此表。四帧均值 A 1.161 mm / 1.479°，B 1.161 mm / 1.479°，C 1.274 mm / 1.749°；主要恶化来自 episode 12 换选，episode 14 换选降低平移误差但增大角误差。四例拟合的训练和停止判断仅使用训练划分。

### 扩展 reset 的 48/8/8 首帧实验

在同一环境和项目根目录运行。命令沿用上节的 `asset_arg`；已有 `expanded_raw.npz`、`expanded_pool.npz` 或选定权重时可分别跳过对应步骤。

```bash
python scripts/run_00015.py --reset-frames expanded --headless --enable_cameras --kit_args="$asset_arg"
python scripts/first_pose.py prepare  --expanded --headless --kit_args="$asset_arg"
python scripts/first_pose.py train    --expanded --headless --kit_args="$asset_arg"
python scripts/first_pose.py evaluate --expanded --headless --kit_args="$asset_arg"
```

训练使用旧 ID 0–11 和新 ID 16–51，验证为 52–59，测试为 60–67，旧诊断 12–15 单独保留。新增 52 次独立 reset 用种子 1481；三个划分共用原有放置范围、同一 TCP 准备姿态和 1.5 s 重力保持检查。每次只保存进入感知 episode 的第一帧、实测状态和同步标签。

`expanded_pose.py` 复用原检索、两轮更新和末轮损失。每帧训练池保留实际 Top-8 中 ≤2.5 mm 且 ≤3° 的候选，另用种子 1482 生成四对 TCP 系反向扰动；每一对均须在实测开度下通过几何检查并有双侧支撑。训练从 `four_diagnostic.pt` 热启动，重建 AdamW；种子 1483 控制打乱，每个周期等次数访问全部训练 episode，每次从该帧独立洗牌的队列连续取至多四枚、不跨队列末尾补样。逐项使用次数保存在 `expanded_usage.npz`。初始观测和候选可复用，每次训练重新计算 memory、各轮位姿、比较输入及更新后的 mask。

热启动和每 100 次更新均用验证集完整实际 Top-8 测量 `D = hypot(原点误差_mm, 39.5 × 测地角_rad)`。第二轮 D 在每个 episode 内平均，再对八个 episode 等权平均，以严格更低的值保存 `expanded_best.pt`；连续五次无改善即停止，最多 2000 步。所有可计算的两轮 pose 都进入 D 统计，即使几何标为无效；检索为空的 episode 的选模 D 记为 +∞。运行时 C 只在有观测证据、几何合法且显式代价有限的候选中选择。新测试集在固定 checkpoint 后才检索和评估。曲线与逐候选/逐 episode 明细位于 `~/.cache/pose_while_inserting/first-pose/expanded_curve.{csv,png}`、`expanded_test_candidates.csv` 和 `expanded_test_abc.csv`。

本次 48 个训练样本稳定后的 Plug CAD 原点在 TCP 系范围（mm）为 x [−2.204,2.042]、y [−0.0289,0.0424]、z [46.940,55.090]。相对名义放置朝向的 plug 局部旋转向量（°）分量分别为 [−0.067,0.036]、[−1.394,2.151]、[−0.093,0.107]。新增 36 个训练状态到旧 12 个状态的最近 D 中位数为 1.077 mm，范围 0.349–2.053 mm。TCP 相对首例最大差异 0.0068 mm / 0.0017°，实测关节总开度 10.2276–10.2317 mm。

池内 359 个检索、384 个局部候选全部参加了监督，各使用 5–6 次。1000 次优化共监督 3875 个候选实例（1877 检索、1998 局部）；48 个 episode 各访问 20–21 次。热启动验证 D 1.5050 mm，第 500 步达到最低 1.2494 mm（平移 0.7879 mm、旋转 1.3698°），第 1000 步触发早停。

在八个新测试 episode 上，先对每帧的八枚候选取均值，再跨帧等权平均。初始 / 第一轮 / 第二轮分别为 1.185 / 1.129 / 1.090 mm，1.933 / 1.872 / 1.798°，D 1.806 / 1.739 / 1.675 mm。三种实际输出 A/B/C 的均值分别为 0.782 mm / 1.421°、0.750 mm / 1.311°、1.316 mm / 2.033°。64 枚候选均合法，八帧都有实际输出；六帧发生换选。第 61 帧固定 ID 2269 更新至 0.405 mm / 1.348°，最终评分选取的 ID 351 为 4.547 mm / 4.717°。同帧候选间减去平均修正后，预测平移修正的 RMS 为 0.209 mm，对应所需 0.831 mm；旋转为 0.074°，对应所需 1.307°（先逐帧计算，再取均值）。同候选的平均误差改善，但候选之间的旋转修正差异仍小，重新评分后最终输出均值变差。

### 冻结 checkpoint 的最终评分复算

在 `pose2insert` 中，从项目根目录运行以下命令。入口读取固定库、`expanded_best.pt`、首帧缓存与既有候选 ID。

```bash
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
python scripts/first_pose.py score-path --expanded --headless --kit_args="$asset_arg"
```

在 `~/.cache/pose_while_inserting/first-pose/` 下，`score_validation_frames.csv` 保存逐帧 A/B/C、理想参照选中结果、同批最小 D、接触证据和位姿去重后的簇间分差。`score_validation_candidates.csv` 按固定库 ID 保存两轮后的 TCP 系位姿（m、wxyz）、左右 Dice、边界距离（px 与归一化值）及总代价。`score_validation.png` 展示验证集 B 到 C 退化最大的换选帧。已知测试样例 61 单独写入 `score_known61_{frames,candidates}.csv`。

8 个验证 reset 的 64 枚初始候选重算代价差为零。两轮后用相同候选评分，RGB mask、真值位姿的理想 CAD mask、事后按 D 选取的平均 D 分别为 0.965、1.192、0.586 mm。reset 缓存未保存独立物理高度。另一个已有物理片段的 3 帧上，真值渲染与物理接触标注的单侧 Dice 为 0.9995–1.0000。验证 55 中，理想轮廓代价更低的 ID 2178 比 ID 66 位姿误差大。已知测试 61 中，RGB 提取区域扩张，左右分项相加后 ID 351 胜出。已有 0.4 mm / 1° 去重尺度只用于检查更新后的竞争位姿。上述诊断未改变在线排序或引入接受阈值。

### 精化后固定候选的 RGB MAE 排名对照

在 `pose2insert` 中，从项目根目录执行。输入为上一节已生成的验证集逐候选最终位姿和逐帧表，以及 `expanded_raw.npz` 中的同步观测。

```bash
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
python scripts/first_pose.py score-rgb --expanded --headless --kit_args="$asset_arg"
```

对验证 52–59 的 64 枚冻结候选，在实测左右开度下渲染 CAD RGB。每侧用固定有效域内所有像素的三通道浮点绝对误差均值，两侧等权，单位为 0–255 尺度的 DN。沿用两轮几何合法性、观测接触证据和初始排序的同分规则。真值 RGB 仅作离线参照。结果位于 `~/.cache/pose_while_inserting/first-pose/`。逐帧的 B/C/R/同批最小 D 及真值左右 MAE 见 `score_rgb_frames.csv`，全部候选见 `score_rgb_candidates.csv`，首个换选帧的左右预测与统一色标差异见 `score_rgb_validation.png`。

在同一批精化位姿上，mask 首名 C 与 RGB 首名 R 的平均 D 分别为 0.965 和 1.382 mm，中位数为 0.818 和 1.294 mm，最大值为 1.785 和 2.173 mm。52、53、55–59 换选后 D 均增加，54 同选。真值位姿逐侧 MAE 范围为 0–0.0811 DN，逐帧双侧均值均低于同帧最佳候选。图像接近程度与有限候选的联合位姿误差顺序存在冲突。项目继续使用原 mask 排名。

### 阶段 B 连续孔沿观测与自预测递推

在项目目录的 `pose2insert` 环境中运行。采集按物理 reset 预分配 episode 0–11 训练、12–15 验证、16–19 测试，放置种子 2801。结果在 `~/.cache/pose_while_inserting/sequence-pose/`。每个 episode 写完后原子保存，重新执行采集会复用已保存序列。

```bash
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
python scripts/run_00015.py --sequences --headless --enable_cameras --kit_args="$asset_arg"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/first_pose.py sequence-train --updates 200 --headless --kit_args="$asset_arg"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/first_pose.py sequence-evaluate --headless --kit_args="$asset_arg"
```

物理步长 1/240 s，每 5 步读取实测机器人状态及同时刻的左右相机，共 48 Hz。在稳定抓持前预置 fixture，使孔沿位于名义前导端下方，沿用 +5.10 mm 横向偏置。先保持并施加 0.04° 小偏航，沿 F 系 −Z 以 1 mm/s 探触，按实测法向载荷 0.5 N 触发，再沿 +Z 以最多 3 mm/s 退离并保持。采样区间持有同一个绝对 IK 目标，逐物理步监测异常载荷和夹持漂移。预设运动只用 TCP、fixture 和接触触发。旋转和平移命令从实际下发的期望位姿增量得到，分别在 F 系左乘、相加。若退离后保持又发生微小接触，沿 +Z 追加 0.6 mm 退离，逐物理步的异常力停止条件继续生效。归一化使用每周期 0.8 mm 和 0.5°，与 Decoder 残差尺度分开。`previous_action[t]` 驱动从 t−1 到 t 的区间，首帧为零。`desired_tcp_F[t]` 为该区间下发的目标。关节总开度单位 m，`joint_position_m` 保留两指的实测位移。

每个 `episode_XX.npz` 保存 RGB、固定深度参考、逐像素有效性、左右可用性、实测状态、步号、模拟时间和上一动作。标签含物理高度、真实 in-hand pose、同刻 fixture–TCP 变换及共享点集的 64 维 SDF。冻结的观测 mask 和首帧 Top-8 可复用。初始化使用默认 mask 评分选取两轮精化后的候选，后续只把上一帧自身预测的 plug-in-TCP 位姿送入一次 Decoder。部分缺图和不合法更新终止该轨迹并记录剩余失跟时长，有效空 mask 保留。帧内 token 在同一参数版本的同一递推中复用；每次优化重新构建前缀、有效历史和 8 步截断片段。跨帧注意力保留每帧 397 个 token、最多 30 帧。片段涵盖四个运动阶段；若拟定起点之前已失效，训练实际可达的末段。

使用 `expanded_best.pt` 初始化，AdamW 和末轮起始网络的 Pose/SDF 权重沿用已有设置。优化中每个被监督时刻使用 Lp + 2000 LR + 0.5 Lsdf。每 100 次更新验证，按完整 episode 平均 D 选模，每个失效或缺失时刻计入预设 20 mm 代价，另记有效覆盖率。连续五次未改善触发早停。流式测试使用选定权重，各自独立运行 30 步与仅当前帧两条递推。逐时刻有效性和误差见 `{validation,test}_history.csv`，`elapsed_ms` 为离线推理墙钟时间。

本次 20 条轨迹每条 110–130 帧，共 2354 帧（训练 1388、验证 462、测试 504）。每条均触碰并退离，孔沿各点法向载荷绝对值之和的逐轨迹峰值为 1.935–3.970 N，最后一帧均为 0 N。20 条轨迹中，记录的期望 TCP 增量与上一命令相差最多约 0.88 µrad，平移小于 1 nm。传感器图像与 64 维 SDF 标签均来自同一个真实采样步。第 9 条首次采集在保持阶段再接触而停止，按相同放置重新采集。

实际运行 200 次 AdamW 更新，覆盖 1575 个时刻。第 100 次验证 D 为 1.348 mm、覆盖 100%；第 200 次为 5.388 mm、覆盖 79.7%。选取第 100 次权重 `temporal_best.pt`。独立进程重放选中模型，验证带失效代价的 D 为 1.342 mm（30 步）与 1.346 mm（当前帧），测试为 1.618 与 1.617 mm。测试两条递推均完成 3/4 条，均在 episode 16 的索引 116 出现一次非法更新，从该时刻起计入全部 11 个缺失输出。30 步在测试有效时刻的平均平移 / 旋转为 0.823 mm / 1.269°，随递推出现漂移。离线测试满历史时刻的推理中位耗时为 7.84 ms，已缓存 reset 检索与观测 mask。该耗时不含采集与在线预处理。仅当前帧的对照与 30 步使用同一权重，各自递推，未观察到稳定的历史收益。

### 时序位姿的保持对照与局部监督

从项目根目录在 `pose2insert` 环境运行。以下四个模式依次复算原权重的真实运动／保持／递推对照、运行离线真值探针、执行一次有局部候选的追加训练、评估新权重并绘图。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
for mode in stability-baseline stability-probe stability-train stability-evaluate; do
  python scripts/first_pose.py "$mode" --headless --kit_args="$asset_arg" || break
done
```

结果在原 `sequence-pose/` 缓存。`stability_{old,new}_{train,validation,test}.csv` 的 `id` 为实际首帧两轮后获选的库 ID。每个模型的保持分支逐帧以当前观测可用性和实测开度检查固定 in-hand pose 的几何合法性。递推沿用单候选单轮更新。接触阶段按采样区间的 plug–socket 峰值法向载荷大于 0.0001 N 划分，优先于原运动阶段。D 使用 CAD 原点误差与旋转测地角，力臂 39.5 mm。`stability_summary.csv` 的有效误差与失效记 20 mm 的指标分列，`paired_delta_D` 只取两条路径均有效的时刻，按 episode 等权汇总。`stability_common_{validation,test}.csv` 用旧模型实际选出的完整初始 pose 驱动新模型，以隔离换初值影响。原第 200 次更新只有验证汇总，无法恢复当时各帧初始 ID 或误差。

追加训练从 `temporal_best.pt` 开始，主递推仍使用自身预测。每个实际训练片段在第一个可监督时刻共用同一份当前历史 memory，另取同刻 GT、一个小扰动及其反向扰动。三个训练输入均通过当前几何判定。平移在 TCP 系各轴均匀采样，半宽为 0.35/0.025/0.35 mm；旋转向量半宽为 0.12/0.4/0.12°，在 TCP 系左乘，绕 CAD 原点。旁支只做一次更新，其三个 Pose/SDF 监督项与片段的主路监督时刻逐个等权平均。每次更新重放前缀，继续使用 8 步截断和原 AdamW。每 50 次计算验证指标，以验证全时段含罚 D 选取追加权重 `stability_temporal_best.pt`。

本次原模型验证集的真实 in-hand 变化、保持误差、自递推误差的平均 D 分别为 0.0072、0.738、1.348 mm。在每个验证 episode 各取一个保持、接触、退离时刻，共 12 个 GT 单步探针；原模型仍输出平均 0.0598 mm / 0.0325° 的修正，12 次 TCP-y 平移同为正。原测试 16 在索引 116 的输出触发 `axial < CLIP[0]`（相机光轴深度低于 14.5 mm）。保持该初值则 127 帧均合法。

200 次追加更新监督了 1576 个主路时刻、200 个 GT 和 400 个带符号扰动。50/100/150/200 次的含罚验证 D 分别为 2.220/3.844/0.867/1.246 mm，选择第 150 次。按各自实际初始化，新模型验证保持 / 自递推 D 为 0.712 / 0.867 mm，462 帧均有效；原测试回归为 0.597 / 0.831 mm（有效误差），含罚递推 D 为 0.980 mm，500/504 帧有效。新模型用原模型的同一完整初值时，验证自递推 D 降至 0.674 mm，原测试回归有效 D 为 0.861 mm，含罚 D 为 1.265 mm。后者仍在测试 16 的索引 116 越过渲染近裁面；采用新模型自己的初值时改为索引 123。新 GT 探针修正仍有 0.0449 mm / 0.0208°，再保持阶段仍有漂移。图见 `stability_validation.png`，原模型与追加模型的逐阶段和逐 episode 指标见 `stability_summary.csv`。这次沿用原测试序列，只作回归比较。

### 阶段 C　00015 单环境联合 PPO

在项目根目录运行。三个模式分别执行持物轻触检查、5 轮物理 rollout 与更新、4 次独立确定性评估。训练会写入同一个 `joint-ppo/joint.pt`，复核已有权重时可单独运行 `evaluate`。

```bash
cd /home/rlc123/pose_while_inserting
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
for mode in check train evaluate; do
  python -u scripts/run_00015.py --joint-ppo "$mode" --headless --enable_cameras --kit_args="$asset_arg" || break
done
```

`ppo_env.py` 使用已有 IK 前奏完成独立放置、闭合和有重力稳定抓持。策略回合从孔口附近开始，名义横向偏置为 0.15 mm，plug 原点高于 fixture 原点 26.4 mm，抓持放置在合法范围内随机化。每次 reset 用实测 TCP 初始化累计目标，首帧历史有效长度为 1，上一步动作为零。实测开度用于 CAD 检索，固定库 Top-8 各细化两次后按原 mask 代价选取完整 in-hand pose，随后用自身上一预测每步更新一次。姿态失效终止推进并保持夹持。

每个策略动作执行最多 5 个 1/240 s 的物理步。Fixture 系平移按 0.8 mm 缩放，旋转向量按 0.5° 缩放并左乘累计朝向。Leaky PLAI 将累计目标相对实测 TCP 的位置与旋转偏差范数分别限制到 1.5 mm、1°。将目标、实测位姿和移至 TCP 的雅可比变换到基座系，交给 Isaac Lab `OperationalSpaceController` 的任务空间阻抗模式。平移刚度/阻尼为 2200 N/m、95 N·s/m，旋转为 45 N·m/rad、3 N·m·s/rad。使用实测关节速度计算 TCP 速度，由控制器加入一次 PhysX 重力补偿，关闭惯性解耦；策略期间七轴位置刚度和阻尼在 PhysX 内读回为零。主动夹指保留 8 N 上限和原 mimic。

该轮历史实验的每步奖励为 `100*(d_prev-d) - 0.002`，其中 `d=hypot(||p_F_P||, 0.0395*角度_rad)` 以米计。轴向误差绝对值 <0.2 mm、横向 <0.15 mm、旋转 <0.25°，连续保持 0.1 s 且两指载荷各 >0.05 N，终止加 10；过载、夹持滑移或失跟终止扣 1。各物理子步监测 plug–socket 法向载荷绝对值之和（6 N）和计入摩擦的合力范数（4 N），指端或 Hand 对 socket 的非预期法向载荷阈值为 0.02 N。夹持相对初态漂移上限 0.6 mm 或 2°。单回合上限 96 个动作；超时和批次边界截断用下一状态价值 bootstrap，真正终止则清零。

`joint_ppo.py` 从 `sequence-pose/stability_temporal_best.pt` 初始化共享感知。Actor 使用 169 维，Critic 独立使用 35 维特权状态和共享点序的 64 维真实距离。动作使用对角高斯、可学习 log-std（初值 −1）和 tanh Jacobian 修正。联合 Adam 的感知/Actor 学习率分别为 1e−7/3e−4，独立价值 Adam 为 3e−4。每轮 256 个实际动作、一个 epoch，按 reset 内连续的至多 8 步分段，最多 8 段一次优化。优势按轮标准化，GAE 为 0.99/0.95，PPO 裁剪 0.2，梯度范数上限 1，熵附加权重 0。联合项为 `L_clip + L_p + 2000*L_R + 0.5*L_sdf`。前缀用当前参数重放，短段内保留梯度，每个时刻保留最近最多 30 帧观测。Critic 单独拟合停止梯度后的回报。

原始按回合存档在 `~/.cache/pose_while_inserting/joint-ppo/{train*,eval*}.npz`，含首帧库索引、原始 RGB、有效信息、实发动作、压缩前高斯样本、旧概率和价值、终止与截断、同刻姿态与 SDF 标签。训练明细、参数变化及纯策略梯度见 `training.csv`、`updates.csv`、`actor_only_grad.csv`。评估用预先固定的 32101–32104 号 reset，执行 `tanh(mean)`。同一物理轨迹各分支使用同一个实际获选的完整初值；`evaluation.csv` 和 `pose_controls.csv` 保留运行和逐帧结果。

实测完成 5 × 256 = 1280 个策略步，32 个训练 reset，每轮 5 次联合更新及 5 次独立价值更新。1280 步全部在新策略重放中有效。24 个回合因夹持滑移终止、2 个过载、1 个达到 96 步上限、5 个在 rollout 边界截断；初始化失败 0，插入成功 0。实际执行 6349 个物理子步（22 个动作因保护条件提前结束）。轻触检查的法向载荷峰值为 1.731 N，退离后为 0 N，末态两指配对载荷分别为 2.489 和 2.556 N。首个真实 minibatch 中，单独 Actor loss 的梯度范数为 z→Encoder 0.7571、pose→Decoder 0.002977、pose→Encoder 0.00001335；切断 pose 仅保留 z 时 Decoder 梯度为 0。五轮内四个网络的参数变化均非零。距离归一化沿用辅助 SDF 的 1 mm 和 Critic 的 10 mm。

确定性评估共执行 232 步，四次均因夹持滑移终止，初始化及跟踪失败为 0，物理插入成功为 0/4。下表载荷为 plug–socket 的逐子步峰值，轴向与横向残差根据终止时 plug 的实测位姿计算。所有回合中指端及手掌对 socket 的监测载荷均为 0 N。

| reset | 动作数 | 法向载荷和 / 合力峰值 (N) | 轴向 / 横向残差 (mm) | 姿态误差 (°) |
|---|---:|---:|---:|---:|
| 32101 | 11 | 0 / 0 | 24.731 / 0.833 | 1.688 |
| 32102 | 81 | 3.777 / 3.781 | 20.118 / 2.380 | 7.851 |
| 32103 | 73 | 3.149 / 3.164 | 20.040 / 1.914 | 7.275 |
| 32104 | 67 | 0 / 0 | 20.620 / 1.984 | 6.709 |

同轨迹感知对照包含 4 个 reset 的 236 帧，各分支覆盖均为 236/236。先在各回合内对有效时刻取均值，再对 4 个回合等权汇总。D 的力臂仍为 39.5 mm，共同初值的平均 D 为 0.802 mm。

| 分支 | 平移 (mm) | 旋转 (°) | 全程 D (mm) | 末帧 D (mm) |
|---|---:|---:|---:|---:|
| 保持共同初值 | 0.6472 | 1.0510 | 0.97378 | 1.41541 |
| 联合训练前递推 | 0.5356 | 0.8473 | 0.79538 | 0.99759 |
| 联合训练后递推 | 0.5358 | 0.8478 | 0.79571 | 0.99856 |

真实 in-hand pose 相对 reset 的最大变化为 0.636 mm、0.960°，最大 D 为 0.914 mm。联合前后误差接近，两者的平均 D 均低于保持初值。此对照反映 PPO、Pose 和 SDF 共同优化后的感知变化。完整在线前向包含同步成像、mask、历史编码、当前开度渲染、精化与 Actor 输出；评估的首帧检索前向中位 6.024 s，常规跟踪 P50/P95 为 38.95/45.33 ms。48 Hz 为仿真调度频率。计入物理抓持 reset、首帧、物理执行及跟踪的 4 次采集总墙钟时间为 93.87 s（2.47 个动作/s），离线对照和存盘另计。

首次完整训练与四回合评估均在保存结果、打印 `APP_CLOSED` 后以 139 退出。原生回溯定位于 Python 最终 GC 析构尚存的 PhysX 张量绑定，属于 Isaac Sim 5.1 的关闭顺序。PPO 入口现在先释放抓持回调和配对视图，等待 stage 关闭后、插件卸载前释放共享 SimulationView 的原生绑定。修正后做了空评估关闭和同一 32101 回合的物理回归，两次进程均返回 0；后者见 `exit_regression.log`。训练和四回合统计沿用首次实跑记录，此回归未计入样本数。

### 阶段 C　持物滑移诊断与联合续训

旧 `train/evaluate` 使用夹持稳定结束、OSC 接管时的真实 plug-in-TCP 位姿作参考。每个 1/240 s 物理子步先检查过载与非预期接触；否则，CAD 原点位移范数 >0.6 mm **或**相对旋转测地角 >2° 即终止，单步触发，无持续计数。四个原回合都触发了原点平移项。下表在相同时间戳复算已有 CAD 抓持参考点 (0,0,39.5 mm)。位置变化均在当时的 TCP 系中比较，不受 TCP 在世界中的刚体运动影响。

|旧 reset|原点 Δxyz (mm)|位移 (mm)|转角 (°)|抓持点位移 (mm)|qL / qR (mm)|
|---|---|---:|---:|---:|---:|
|32101|−0.596, +0.123, +0.001|0.609|0.891|0.0133|5.1196 / 5.1201|
|32102|−0.602, −0.205, −0.019|0.636|0.953|0.0187|5.1292 / 5.1297|
|32103|−0.586, −0.195, −0.035|0.619|0.882|0.0323|5.1258 / 5.1262|
|32104|−0.619, −0.082, −0.005|0.625|0.960|0.0125|5.1132 / 5.1136|

旧存档在终止时没有指端–plug 载荷和接触位置。32101 单独按存档原动作序列回放，在原终止对应的物理子步，配对法向力矢量模为左 2.402 N、右 2.561 N。有效接触点在各侧 NominalContact 系的包围范围为左 (4.267,−2.996,−0.084) 至 (10.569,−0.043,−0.004) mm，右 (4.264,−3.244,−0.214) 至 (10.897,2.720,−0.056) mm，均在原接触片范围。独立回放在这一刻的原点位移为 0.276 mm，未精确复现旧回合的阈值越线。其后固定 TCP 命令短持 24 个周期，末态双侧仍有约 2.43 / 2.51 N 的配对载荷。余下三个旧回合没有补采；抓持点位移和转角表明存在小角度枢转，无法从这些旧记录确定终帧的接触分布。

32101 零动作 128 个周期中，接管目标与实测 TCP 重合；原显式阻抗的第七轴在相邻子步反向，速度峰值 5.260 rad/s，PhysX 回读的外加力矩峰值 16.53 N·m。续训的任务空间弹簧与阻尼改用单物理步隐式 Euler 离散。用实测七轴质量矩阵、同一 TCP 雅可比、原 K/D 与一次重力补偿修正 OSC 力矩，无需增大夹力或摩擦。相同零动作复核的第七轴速度 / 外加力矩峰值为 0.00118 rad/s / 0.0133 N·m，TCP 最大位置 / 姿态跟踪偏差为 0.0168 mm / 0.00358°，抓持点最大位移 0.0050 mm。诊断的逐子步实发与回读力矩、关节投影力矩、速度、TCP、两指力和接触点范围保存在 `joint-ppo/slip_32101_*.npz`。诊断保持段独立于策略回报。

`continue` 用原 CAD 抓持参考点测量平移并保留 0.6 mm 门限，独立的 2° 转角门限、过载、近裁面和奖励定义沿用原值。其 grasp_slip 表示超过允许抓持运动范围。原模型的 32101–32104 结果保留原判据。续训从原 joint.pt 加载四个网络；原权重未保存 Adam 动量，续训起点新建 Adam。感知学习率 1e−6，Actor / Critic 均为 3e−4。40 轮预算，每轮新采 256 个动作，单 epoch。训练种子从 42010 起，新评估种子预先固定为 43101–43104。续训每轮在 `joint-ppo/continuation/joint.pt` 保存模型、优化器和随机数状态。完整轮之间可以从该权重恢复。评估的三条感知分支共用同一实际非真值初始 pose，联合训练前分支使用 `stability_temporal_best.pt`。

```bash
cd /home/rlc123/pose_while_inserting
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
asset_arg="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
for mode in slip-check slip-recheck continue continue-eval; do
  python -u scripts/run_00015.py --joint-ppo "$mode" --headless --enable_cameras --kit_args="$asset_arg" || break
done
```

本次续训实际完成 40 × 256 = 10,240 步，全部进入当前参数重放。联合和价值优化器各 200 次更新。351 次 reset 的结局为过载 256、抓持运动越界 56、rollout 边界截断 39、超时 0、成功 0；56 次越界全部由 2° 转角项触发。训练轨迹真实 plug 轴向残差起始 / 末态的回合均值为 25.670 / 19.616 mm，全程最小绝对轴向残差 6.579 mm。每 10 轮分段的末态均值为 20.406、19.072、19.652、19.605 mm。10,591 帧全部得到合法 pose，以帧计的平移 / 旋转 / D 为 0.563 mm / 0.845° / 0.822 mm。动作分量平均绝对值 0.3173，61,440 个分量中有 1 个达到绝对值 0.95。

该轮旧奖励的进展权重为 100/m，真实装配距离 d 使用 plug 原点平移范数和 39.5 mm 力臂换算的转角。每一步进展奖励为 100(d_prev−d)，时间项 −0.002，成功 +10，失败 −1。上述训练的累计进展、时间、成功和失败回报分别为 +201.195、−20.480、0 和 −312，合计 −131.285。逐回合回报分项、动作和姿态统计在 `continuation/rollout_metrics.csv`，原始同步物理记录保留在同目录。

新 reset 的确定性策略实际执行 206 步，插入成功 0/4。下表载荷为 plug–socket 的法向载荷绝对值之和与含摩擦合力的各自峰值；末态相对运动由同一回合初始真实 plug-in-TCP 计算。

|reset|步数、终止|轴向 / 横向残差 (mm)、姿态 (°)|法向 / 合力峰值 (N)|抓持参考点位移 (mm)、转角 (°)|
|---|---|---|---|---|
|43101|62，转角|19.982 / 1.455，7.565|3.940 / 4.000（未超过 4）|0.301，2.005|
|43102|43，过载|20.040 / 1.695，5.132|3.970 / 4.007|0.035，0.467|
|43103|58，转角|19.874 / 1.272，7.255|3.653 / 3.934|0.090，2.005|
|43104|43，过载|19.974 / 1.443，5.175|3.856 / 4.024|0.082，0.830|

同轨迹保持 / 原联合训练前模型 / 本轮模型各覆盖 210/210 帧，无失跟。每回合内取均值再对回合等权；平移误差依次为 0.503 / 0.358 / 0.351 mm，旋转为 0.801 / 0.585 / 0.571°，D 为 0.749 / 0.545 / 0.532 mm。共同非真值初值平均 D 为 0.616 mm，末帧 D 为 1.512 / 0.797 / 0.712 mm。真实相对位姿的最大原点位移 / 转角 / D 为 1.422 mm / 2.005° / 1.984 mm。此对照描述这四条轨迹上的整体联合训练效果。训练和评估均写完结果并关闭应用。

### 阶段 C　可达性与两种 reset 难度

上一段 continuation 的每轮回合数、成功、过载、转角终止、起止轴向 / 横向 / 角误差以及回报分项保存在 `joint-ppo/mixed/prior_rounds.csv`。每个窗口均覆盖 2560 个策略步；每个起止误差分别按窗口内 reset 等权，回报取窗口总和。

|原训练轮次|回合数|成功 / 过载 / 转角|轴向起→末 (mm)|横向起→末 (mm)|装配角起→末 (°)|进展 / 时间 / 终止 / 总回报|
|---|---:|---|---|---|---|---|
|1–10|64|0 / 40 / 14|25.680→20.406|0.232→2.159|0.409→2.937|31.974 / −5.120 / −54 / −27.146|
|16–25|101|0 / 79 / 13|25.693→19.517|0.217→1.774|0.407→3.559|59.374 / −5.120 / −92 / −37.746|
|31–40|87|0 / 63 / 14|25.659→19.605|0.215→1.890|0.395→4.698|48.880 / −5.120 / −77 / −33.240|

43102 原回合以动作零起算。动作 36 所在的 1276–1280 物理步区间首次测得 plug–socket 法向载荷和 >0.0001 N；步 1280 的观测随后供 Actor 生成动作 37，从步 1281 开始执行。动作 37–42 一共六次，最终在动作 42 的第 2 子步（1307）触发 4 N 合力保护。单次按原动作补录首次接触于动作 36 第 3 子步，即相对 reset 的第 183 步，映射到旧计数为 1278。旧数据没有逐子步点位，故这一精度属于补录。该步主要承载点在 F 系为 (3.146,−1.968,20.022) mm，PhysX 返回的单位法向为 (−0.077,0.034,0.996)。对应旧终止子步的点位为 (3.150,−1.967,20.003) mm，法向 (−0.135,0.070,0.988)。该补录的力值没有完全复现原来的终止越线；原决策次数直接由原始动作、观测和物理步号计算。点位保存在 `continuation/contact_43102.npz`，列为动作索引、子步（1 起）、物理步号、法向载荷和、该点法向力 (N)、F 系位置 (m) 和 F 系法向。

使用 `--joint-ppo reach` 从原始高度向 30 mm 对齐位置移动，按已测完整抓持变换构造 TCP 目标，再以 5 mm/s 沿 F 系 −Z 推进。每个目标增量经过实际 Leaky PLAI 和修复后的力矩 OSC，保持原夹持、硬接触保护与连续 0.1 s 的真实成功判据。单次检查在第 345 个控制周期触发 success，实际轴向 −0.194 mm、横向 0.041 mm、装配角 0.013°；该间隙配合的 plug–socket 和指端–socket 载荷峰值均为 0 N。对齐检查使用 reset 真值，只在诊断进程中执行。

此前的混合初态尝试已停止，存档中有 5 个回合、143 个动作。停止时尚未完成第一轮优化，也未产生混合训练 checkpoint。原始难度曾从孔口附近自由空间开始，近到位分支曾将 fixture 放到部分插入位置；这两种策略初态已从当前 PPO 入口移除。旧训练、评估、可达性及轻触诊断数据按各自当时的初态解释。

### 策略 reset 首帧的入口轻触

当前 PPO reset 复用有重力随机抓持和修复后的 OSC。保持 fixture 固定，在孔口上方将 plug 移到既有的 F 系 +X 5.10 mm 偏置，保持抓持后的姿态错位，再沿 F 系 −Z 以 1 mm/s 建立轻触。按 240 Hz 物理步读取 plug–socket 法向载荷绝对值之和，连续五步落在 0.05–0.50 N 内后清零上一动作与策略步数，将累计目标设到实测 TCP。所有前奏运动均发生在首帧之前。后续感知使用原始双侧 RGB、实测开度和固定候选库。

返回首帧时，检查载荷、有效承载点位于 +X 孔沿且法向朝向 +Z、横向偏置和姿态错位仍在、左右指端分别承载 plug，并复核真实 CAD 最低点与孔沿高度的关系。物理步号与 RGB 同步步号相同。有效点阈值为 0.0001 N；报告中的夹指载荷为每侧与 plug 配对的法向力矢量模。CAD 最低点按当前完整旋转投影，允许倾斜尖端在名义孔沿平面以下至多 0.05 mm，承载位置须位于上表面。位姿、接触点和载荷均为仿真诊断数据。

在项目根目录独立检查 reset，不执行 Actor 动作：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u scripts/run_00015.py --joint-ppo reset-check --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

旧原始 reset 和指定旧近到位分支以同一抓持种子 51010 核对，plug–socket 均无承载点且载荷为 0 N。前者尖端高于孔沿 0.356 mm，后者尖端已低于孔沿 24.600 mm，两者的左右指端载荷均约 2.56 N。修正后两次独立 reset 的首帧记录如下。

|种子 / 步号|plug 在 F 系的 xyz (mm)|相对转角 (°)|plug–socket 法向载荷和 / 合力 (N)|左 / 右指端对 plug 的载荷 (N)|尖端相对孔沿 (mm)|
|---|---|---:|---|---|---:|
|51010 / 1404|5.109, -0.013, 25.398|0.366|0.321 / 0.314|2.566 / 2.558|-0.021|
|43102 / 2789|5.082, -0.024, 25.396|0.350|0.241 / 0.250|2.555 / 2.584|-0.023|

两次各有两个承载点，均在 F 系 +X 孔沿上表面，单位法向约 (0,0,+1)。完整 wxyz、逐点坐标、法向与载荷见本机缓存 `joint-ppo/reset-check.json`；旧初态实测见 `reset-before.json`。两帧策略步计数均为 0，上一动作为全零，应用正常退出。

### 00015 历史移植检查 `industreal-sdf-sapu-v1`

在每个策略动作最后一个实际物理子步之后，用同一时刻的真实 Plug 与 Fixture 位姿结算一次奖励。`data/00015_reward.npz` 保存 `reward_points_P[1000,3]`，种子 1729，按三角形面积在整件 Plug CAD 表面采样，单位 m。任务奖励和 SAPU 共用这些点。Pose 辅助监督与 Critic 继续读取 `data/automate/00015.npz` 中原顺序的 64 点。奖励几何仅由环境读取。

令 `T = inverse(T_W_F) @ T_gt_W_P`，`G = T_F_P_target`，两种 CAD 实体的有符号距离均为外正内负。下式对全部 1000 个原始 CAD 点 `x` 聚合，距离以米计。

```text
m = mean(max(phi_plug(inverse(G) @ T @ x), 0))
sdf_reward = -10 * log(max(m, 1e-6))
p = max_x(max(-phi_fixture(T @ x), 0))
dense_reward = (1 - tanh(p / 0.001)) * sdf_reward    当 p <= 0.001
dense_reward = prev_sapu_dense_reward                当 p > 0.001
total_reward = dense_reward + terminal_reward
```

参考版本为 IsaacGymEnvs 的 `aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3`，比例、采样数和穿透阈值沿用官方配置。项目添加 `1e-6 m` 的对数下限，避免目标重合时发散。reset 时清零上一密集奖励，孔沿接触准备期间不更新缓存。高穿透保留 transition 并沿用现有 PPO/GAE，日志中的权重 0 表示当前原始奖励的系数，返回值取上一密集奖励。[几何算法](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/industreal/industreal_algo_utils.py) · [环境结算](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/industreal/industreal_task_pegs_insert.py) · [官方参数](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/cfg/task/IndustRealTaskPegsInsert.yaml)

项目终止项为成功 +10、失败 −1、普通步和截断 0。旧进展项和时间项已停用。成功提前终止会减少后续可累计的正密集奖励。入口轻触附近单步已约为 44.79，旧终止系数尚未经新尺度下的训练评估。新实验输出在 `~/.cache/pose_while_inserting/joint-ppo/industreal-sdf-sapu-v1/`，逐步记录 `mean_distance_m`、`sdf_reward`、`penetration_m`、`sapu_branch`、`sapu_weight`、`dense_reward`、`terminal_reward` 和 `total_reward`。

在项目根目录的 `pose2insert` 环境中运行短检查。已附带奖励点，需要重新生成时使用 `scripts/prepare_sdf_00015.py --reward-points-only --headless` 并传入相同的资产根路径参数。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -u scripts/run_00015.py --joint-ppo reward-check --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

目标、横移 0.5 mm、绕 Fixture Y 旋转 1° 的原始奖励依次为 138.155、87.821、89.871。采样穿透 0.07837 mm 时密集奖励为 79.170，1.07454 mm 时保持 79.170。孔沿 reset 51010 在物理步 1404 建立 0.321 N 的 plug–socket 法向载荷，缓存为零。四次控制动作在物理步 1409–1424 的总奖励为 44.7881–44.7900。逐步用同步观测中的两个变换独立重建 Plug 位姿，平均外部距离及穿透与环境结果在 0.2 µm 容差内一致。完整数据在新实验目录的 `reward-check.json`。

### IndustReal reward，SBC disabled

00015 保留未对准的孔沿轻接触 reset。每个策略步按上一节的 1000 点 SDF 和 SAPU 计算密集奖励，保留 `1e-6 m` 的对数下限和每个 reset 清零的密集奖励缓存。项目精密插入成功仅记录首次达成的仿真时间，之后继续执行 Actor 动作。过载、持物越界和失跟触发运行中止。奖励只包含 SAPU 密集项，以及自然末步的官方接合项。参考 IsaacGymEnvs 提交 `aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3`。[奖励结算与计数](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/industreal/industreal_task_pegs_insert.py) · [接合函数](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/industreal/industreal_algo_utils.py) · [原始参数](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/cfg/task/IndustRealTaskPegsInsert.yaml)

四个虚拟点沿 Plug 局部 Z 等距分布在 [−0.25, +0.25] m，分别用实测 Plug 位姿和目标装配位姿变换到世界系。四对点的欧氏距离之和严格小于 0.15 m 时为 `close`。00015 装配目标为 Plug 与 Fixture 原点和朝向重合。`socket_top` 取实际孔沿中心 `T_W_F @ [0,0,0.025384,1]`；倾斜 Fixture 下高度比较沿世界 Z。令 `h = plug_world_z − goal_origin_world_z`。`engaged = close and plug_world_z + 0.003 < socket_top_world_z`，`inserted = close and h < 0.003`。0.003 m 底座偏置仅用于接合比较。末步且 engaged 时额外奖励 `10 / (h − 0.003 + 0.1)`，其余情况额外奖励为零。末步官方 inserted 汇总只包含穿透不超过 1 mm 的自然末帧，另记所有实际结束帧的 inserted 状态和项目精密成功事件。

`max_episode_length=256`。前奏结束后进度为 0，每个实际动作后加一，进度 255 为自然末步。自然末步结清本有限时域任务回报，提前中止保留该步密集奖励，外部截断以观测价值 bootstrap。每轮采集到接近 256 个动作且回合结束再更新。Encoder、Decoder、Actor 从旧 `continuation/joint.pt` 热启动，Critic 和两个 Adam 优化器重新初始化。感知学习率 1e-6，Actor/Critic 3e-4。每轮一个 PPO epoch，历史 30 帧、TBPTT 最多 8 步。

在项目根目录执行。新实验缓存为 `~/.cache/pose_while_inserting/joint-ppo/industreal-reward-sbc-disabled/`。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for mode in reward-check train evaluate; do
  python -u scripts/run_00015.py --joint-ppo "$mode" --headless --enable_cameras \
    --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" || break
done
```

本次五轮完整回合采集分别为 260、265、282、287、307 个有效入批动作，1401 个动作全部参与当前参数重放。联合优化器和 Critic 优化器各更新 29 次。80 个进入策略阶段的训练回合中，69 个过载、10 个持物越界、1 个 pose 更新越过近裁面。另有 1 个 reset 未能持续建立轻触，策略步数为 0。训练中精密成功和末步接合奖励均为零。训练首启至结束共 64 分 54 秒（含中断恢复），确定性评估 5 分 34 秒。第 2 轮恢复同一权重已采的 167 步，第 5 轮恢复 143 步。第 5 轮中断时未落盘的那段动作未进入批次，步数未知。对于超过已烘焙 SDF 范围的点，以同一 Fixture CAD 补查原间距网格节点并三线性插值。保留原 64 个点及共享标签。截取原网格验证交界插值时，距离最大差 1.2e-10 m，坐标梯度最大差 5.4e-7。

|新 reset|动作数|末态轴向 / 横向误差 (mm)|角误差 (°)|plug–socket 峰值法向载荷和 / 合力 (N)|结束原因|
|---|---:|---:|---:|---:|---|
|65201|183|36.03 / 8.66|24.99|0.695 / 0.721|预测压入超过近裁面|
|65202|255|43.82 / 14.04|33.46|0.323 / 0.342|自然末步|
|65203|255|43.62 / 13.74|33.76|0.628 / 0.640|自然末步|
|65204|255|43.32 / 13.38|34.17|0.620 / 0.634|自然末步|

精密成功 0/4，四例均无首次达成时刻。四例结束帧 `inserted` 都为假，符合官方自然末步统计要求的三例为 0/3。三例末步接合奖励均为 0。同轨迹、同一完整非真值初值下，先按回合平均有效帧误差，再对四个回合等权平均，得到下表。变化来自 PPO、Pose 和 SDF 联合训练。

|感知分支|平移 (mm)|旋转 (°)|D (mm)|有效帧|
|---|---:|---:|---:|---:|
|保持初值|0.552|1.072|0.929|952/952|
|联合训练前递推|1.199|1.898|1.790|952/952|
|联合训练后递推|1.248|1.960|1.854|951/952|

归档目录中的 `joint.pt` 为第 5 轮权重及两套优化器状态。详见同目录 `evaluation.csv`、`updates.csv` 和 `pose_controls.csv`。

### 00015 混合奖励 `hybrid-sdf-sapu-blind-v1`

`r_total = dense_reward + first_capture_reward + success_reward`。密集项沿用 1000 点 SDF、1 mm SAPU 和每个 episode 清零的密集奖励缓存。两项 milestone 各为 +1，每回合各一次。SBC 关闭；engaged、inserted 和原始 engagement scale 仅供诊断，其奖励分量恒为零。相同的 +X 孔沿轻触初态、保护中止、255 个动作的自然末步、动作执行链和感知输入继续生效。该实验借用 Blind 的三类边缘标签和一次性奖励，捕获深度与精密成功阈值取自本项目。[Blind Precise Assembly 附录 A.1](https://arxiv.org/pdf/2610.23849)

**真实几何。** `data/00015_capture.npz` 单独保存 Plug 原始 CAD 系的 64 个前导点及 Fixture 顶面的两个闭合轮廓，单位 m。前导端面顶点在 −0.049 至 +0.001 mm 的高度带内。取其三角面只出现一次的边，得到 68 顶点、14.764 mm 长的闭环，沿三维弧长等距采样。Fixture 顶面高 25.384 mm，内轮廓 24 段、外轮廓 448 段。点集可通过 `scripts/prepare_sdf_00015.py --capture-only` 和同一资产根参数重新提取。Pose/SDF 监督和 Critic 仍共用原 64 点，捕获点与其单独保存。

每个物理子步把边缘点按真实 `T_F_P` 变换到 Fixture 系。点须投影在孔口内、低于孔沿超过 0.05 mm，并与当前深度处的 Fixture 实体保持超过 0.05 mm 的 CAD 间隙，才标为 Inside。对于通孔底端，在前导点已越过底面、倒角仍处于孔中的一段行程内，另查相同 XY 在出口内侧 0.05 mm 截面处的间隙。其余点若距实体表面不超过 0.05 mm（含进入实体），或投影在顶面材料上且竖向距顶面不超过 1 mm，则标为 Contact。其余空间为 Free，包含尚未穿过孔沿的开口上方空气。Contact 是用于奖励判定的几何标签，PhysX 载荷独立记录。

**First Capture** 要求 64 点全为 Inside，且最浅点至少进入 0.751 mm。这个深度取自前导端面最高点至第一段全宽侧壁的轴向距离。用它区分部分入孔、倒角浅入与整圈进入。**Success** 使用实测轴向误差绝对值 <0.20 mm、横向误差 <0.15 mm、相对转角 <0.25°，连续保持 ≥0.1 s，达成子步两侧夹持载荷均 >0.05 N。达到事件的物理子步和所属动作步分别归档。事件在当次动作结束时结算，后续保持或再次进入均不会重发。每次 reset 清除两个标记，前奏不计奖。事件信息只进入环境诊断和 transition 记录；Actor 使用 `z`、既有低维输入及预测位姿，Encoder 和独立 Critic 均沿用原有输入。

在项目根目录激活 `pose2insert` 后，运行有界检查：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -u scripts/run_00015.py --joint-ppo hybrid-check --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

训练时将同一命令的 `hybrid-check` 换成 `hybrid-train`。此入口沿用 SBC-disabled 实验的起始网络配置（Encoder、Decoder、Actor 从 `continuation/joint.pt` 初始化，独立 Critic 和优化器新建），输出隔离在 `~/.cache/pose_while_inserting/joint-ppo/hybrid-sdf-sapu-blind-v1/`。`hybrid-continue` 恢复本实验 checkpoint，`hybrid-evaluate` 评估本实验权重。

**物理与尺度检查。** 脚本通过真实力矩控制完成一次 210 动作的有界轨迹。reset 51010 在物理步 1404 的 Plug–Socket 法向载荷和为 0.321 N，边缘标签为 Free 39、Contact 25、Inside 0。三个沿孔沿的切向动作均无捕获奖励。离线斜入边界样例有 27 点进入；整圈浅入 0.299 mm 时有 64 点进入；两者均未捕获。实际插入时，第 65 个动作的物理步 1726 首次捕获，奖励 +1。第 204 个动作的物理步 2421 首次精密成功，奖励 +1；该动作结束时轴向 −0.180 mm、横向 0.078 mm、姿态误差 0.0054°。再保持 6 个动作，额外事件奖励为零。reset 43102 后两项历史标记和 SAPU 缓存均已清零，应用正常关闭。

|数据|原始 SDF 累计|SAPU 后密集累计|首次捕获|首次成功|总回报|两个事件合计占比|
|---|---:|---:|---:|---:|---:|---:|
|脚本控制物理检查|12507.775|12507.775|1|1|12509.775|0.01599%|
|既有评估 65201|7754.486|7754.486|0|0|7754.486|0%|
|既有评估 65202|10285.843|10285.843|0|0|10285.843|0%|
|既有评估 65203|10326.781|10326.781|0|0|10326.781|0%|
|既有评估 65204|10369.114|10369.114|0|0|10369.114|0%|

物理检查中 SAPU 权重为 1，两项奖励各占总回报的 0.00799%。四条既有轨迹的捕获只按已保存的策略观测帧离线重算，精密成功读取当时的子步判定记录。新实现逐物理子步检查两项事件。逐动作数值和 CAD 边界样例位于本实验缓存的 `reward-check.json`。该脚本轨迹仅用于检查事件时序和尺度。

#### 五轮真实联合 PPO 与固定 reset 回归

奖励沿用提交 `7527fbb`。Encoder、两轮 Pose Decoder 和 Actor 从 `continuation/joint.pt` 热启动，独立 Critic 和两套 Adam 优化器新建。训练保持 30 帧观测历史、最多 8 步 TBPTT、每轮 1 个 PPO epoch。感知学习率为 1e-6，Actor 和 Critic 均为 3e-4。完整回合结算后更新。五轮共执行 1,377 个策略动作，全部进入联合更新，联合与 Critic 优化器各更新 29 次。

|轮|reset 尝试 / 进入策略|采集 / 参与联合更新|平均回合动作数|最小轴向残差 mm|末态横向 mm / 转角 ° 均值|结束原因及次数|
|---:|---:|---:|---:|---:|---:|---|
|1|24 / 24|260 / 260|10.83|25.378|5.256 / 1.050|过载 21，持物越界 3|
|2|18 / 17|269 / 269|15.82|20.342|4.975 / 1.865|过载 15，持物越界 2，reset 失败 1|
|3|22 / 22|278 / 278|12.64|25.352|5.235 / 1.526|过载 20，持物越界 2|
|4|8 / 8|300 / 300|37.50|23.274|6.195 / 4.499|过载 7，持物越界 1|
|5|2 / 2|270 / 270|135.00|25.390|10.834 / 16.974|持物越界 1，自然末步 1|

最小轴向残差为该轮所有策略观测中的最小绝对值。回合长度、末态误差按已进入策略的回合统计。种子 64136 在 reset 时未能保持孔沿轻接触，产生 0 个动作。训练期没有感知失跟终止。

|轮|原始 SDF 累计|SAPU 后密集累计|Capture 奖励 / 回合占比¹|Success 奖励|首次 Capture 种子 / 动作步 / 仿真时间|ΔGAE RMS / 最大绝对值|原始 advantage 标准差|
|---:|---:|---:|---:|---:|---|---:|---:|
|1|11633.741|11633.741|0 / 0%|0|—|0 / 0|121.804|
|2|12128.795|12128.553|1 / 5.56%|0|64125 / 43 / 0.8875 s|0.179 / 1|210.084|
|3|12445.645|12445.626|0 / 0%|0|—|0 / 0|154.795|
|4|13367.842|13367.694|1 / 12.50%|0|64170 / 29 / 0.6000 s|0.167 / 1|199.115|
|5|10832.212|10832.212|0 / 0%|0|—|0 / 0|151.593|

¹ 分母包含该轮全部 reset 尝试。两次捕获占全部尝试的 2/74（2.70%），占进入策略回合的 2/73（2.74%）。五轮精密成功均为 0%，没有首次成功时刻。总回报 60409.826 中，SAPU 后密集项贡献 60407.826，两个 Capture 共贡献 2（0.00331%）。事件进入了真实 rollout 与优化。诊断对同一批 transition 复用旧 value、bootstrap 和终止掩码，对比总奖励及扣除两个事件项的未标准化 GAE。优化仍使用原总奖励，差值仅写入 `updates.csv`。

**确定性策略回归。** 加载本实验第 5 轮 `joint.pt`，在先前评估使用过的 65201–65204 上共执行 948 个动作。四个回合的 Capture 和 Success 均为 0，首次发生时间均无。下表的位姿误差依次为轴向绝对值（mm）、横向（mm）、角度（°）。三个最小值按各分量独立取，时间点可以不同。载荷取策略动作期间 Plug–Socket 各物理子步的峰值。

|reset|动作数|最小误差（轴 / 横 / 角）|末态误差（轴 / 横 / 角）|法向绝对值和 / 含摩擦合力峰值 N|结束原因|
|---:|---:|---|---|---:|---|
|65201|183|25.402 / 5.099 / 0.388|42.336 / 16.058 / 21.416|0.226 / 0.232|感知更新压入量越过相机近裁面|
|65202|255|25.401 / 5.089 / 0.352|51.450 / 22.889 / 28.312|0.0015 / 0.0418|自然末步|
|65203|255|25.404 / 5.103 / 0.435|51.309 / 22.664 / 28.662|0.0391 / 0.0528|自然末步|
|65204|255|25.404 / 5.103 / 0.428|51.135 / 22.315 / 29.240|0.207 / 0.219|自然末步|

四个回合均远离装配目标。与原 SBC-disabled 实验的相同 reset 相比，四个回合的末态轴向及横向误差均增大，精密成功仍为 0/4。该回归没有观察到确定性策略插入表现改善。

**同轨迹感知。** 每条轨迹三种输出均使用此次实际 Top-8 选出的同一个完整非真值初始 pose。先在回合内对有效输出求均值，再对四个回合等权平均。D 使用 `hypot(平移_mm, 39.5 × 相对转角_rad)`。覆盖分母包含每次 reset 的初始观测及末态。

|输出|平移 mm|转角 °|D mm|有效观测|
|---|---:|---:|---:|---:|
|保持初值|0.552|1.072|0.929|952 / 952|
|训练前递推|1.225|1.897|1.810|952 / 952|
|训练后递推|1.261|1.945|1.857|951 / 952|

联合优化后的递推 D 增加 0.048 mm，65201 最后一个观测触发近裁面保护。该变化反映 PPO、Pose 与 SDF 的联合优化。保持初值在这批实际轨迹上误差最低。

从项目根目录运行：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd ~/pose_while_inserting
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for mode in hybrid-train hybrid-evaluate; do
  python -u scripts/run_00015.py --joint-ppo "$mode" --headless --enable_cameras \
    --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" || break
done
```

训练墙钟用时 57 分 01 秒，确定性策略及同轨迹感知评估共 5 分 49 秒。两次应用均正常关闭。第 5 轮权重及两套优化器状态保存在 `~/.cache/pose_while_inserting/joint-ppo/hybrid-sdf-sapu-blind-v1/joint.pt`。同目录下的 `training.csv`、`updates.csv`、`evaluation.csv` 和 `pose_controls.csv` 保留回合、优化与感知明细。单独运行 `hybrid-evaluate` 可复核已保存权重。

### 00015 混合奖励相对尺度 v2

`hybrid-sdf-sapu-blind-v2` 从 `continuation/joint.pt` 加载 Encoder、Pose Decoder 和 Actor，新建独立 Critic 和两套 Adam 优化器。SBC 关闭。沿用 v1 的 +X 孔沿轻接触 reset、控制、保护条件、30 帧历史和最多 8 步 TBPTT。每轮按完整回合采集，约 256 个实际策略动作，训练 1 个 PPO epoch。

`total_reward = dense_reward_weighted + first_capture_reward + success_reward`。日志中的 `sdf_reward` 为 SAPU 前的原始 SDF 奖励，`dense_reward` 为经过 SAPU 的原尺度输出，`dense_reward_weighted = 0.01 × dense_reward`。高穿透时 SAPU 继续使用同回合缓存的原尺度密集项。Capture 和 Success 各为首次 +1。两版入口分别选用各自的实验目录和 Capture 计奖条件。Engagement 仅作诊断。

v2 在物理子步检查原几何捕获条件，只有当步通过过载、手与 socket 接触、持物越界三项保护才记首次 Capture。几何状态仍可读取；同一动作内先合法捕获、后触发保护时保留已获得的 +1。Success 沿用已有的 0.1 秒精密装配保持及有效夹持条件。分支核对覆盖失败子步首次捕获、合法捕获后同一动作内失败、SAPU 高穿透复用原尺度缓存，以及两项事件各结算一次。

|v1 归档回合|捕获动作 / 物理步|终止动作 / 物理步|间隔（动作 / 物理步）|捕获动作的法向 / 合力峰值 N|终止动作的法向 / 合力峰值 N|原因|
|---:|---:|---:|---:|---:|---:|---|
|64125|43 / 35990|69 / 36119|26 / 129|0 / 0.0035|4.057 / 4.069|过载|
|64170|29 / 104276|43 / 104347|14 / 71|0 / 0|0.433 / 0.542|持物越界|

载荷来自存档动作内 Plug–Socket 法向绝对值和与含摩擦合力各自的峰值。存档可以定位事件物理步，载荷的时间分辨率为一个动作。两回合的捕获均发生在终止子步之前。

在项目根目录运行以下命令，单独使用 `hybrid-v2-evaluate` 可重评已保存的第 5 轮权重。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd ~/pose_while_inserting
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for mode in hybrid-v2-train hybrid-v2-evaluate; do
  python -u scripts/run_00015.py --joint-ppo "$mode" --headless --enable_cameras \
    --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" || break
done
```

孔沿 v2 实验按用户指令中断。最近完整权重为第 3 轮 `hybrid-sdf-sapu-blind-v2/joint.pt`，包含两套优化器状态。前三轮共更新 782 个动作，Capture 和 Success 均为 0。第 4 轮的 64161–64164 四条完整轨迹（245 动作）已归档，未参与优化。64165 进行中被中断，没有完整轨迹或任务结果。Kit 对中断信号没有正常退出，进程由操作系统终止，尚未开始确定性评估。

### 00015 孔口正上方固定初态 `near-hole-reset-v1`

采用 v2 奖励和同一起始 checkpoint，新建 Critic、优化器并重新采集。SBC 关闭。每次物理 reset 先随机放置 Plug 并完成有重力抓持。对目标装配位置在 Fixture 系的 X、Y 分别采样 ±0.5 mm 均匀偏置，旋转向量三个分量独立均匀采样 ±1°（实现使用弧度），在 Fixture 系左乘目标旋转。将实际 Plug CAD 所有顶点按采样朝向旋转，令其最低 Z 达到孔顶面上方 1.0 mm，得到此次 Plug 原点目标高度。

前奏通过现有力矩控制器移动已夹持的 Plug，以真值做前奏反馈，连续 5 个策略周期满足位置、朝向及间隙容差后交接。采用孔顶面到最低点的 ±0.020 mm 间隙容差。首帧重新取实测 TCP 作累计目标，之前的动作和历史清空，从实际双侧图像、实测开度检索 Top-8 并精化。训练采集从随后首个 Actor 动作开始。初始几何及夹持诊断保存在每个 episode 的 `reset_boundary`，仅用于复核。

|检查 seed|实际 XY mm|实际旋转向量 XYZ °|最低点间隙 mm|左 / 右夹持 N|Plug–Socket 法向 N|首帧候选 ID|
|---:|---|---|---:|---|---:|---:|
|66191|−0.453 / −0.345|−0.495 / 0.497 / 0.003|1.004|2.564 / 2.569|0|2164|
|66192|0.101 / −0.490|−0.487 / 0.596 / −0.594|0.989|2.564 / 2.569|0|2082|

两次检查中策略动作数与上一动作均为零，未触发 Capture 或精密 Success，SAPU 缓存为零。首次试跑的增量前奏未能在 66191 稳定到达目标，改用带静态偏差修正的绝对 TCP 目标后，两次检查通过。训练和评估均沿用这个前奏。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
cd ~/pose_while_inserting
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for mode in near-hole-check near-hole-train near-hole-evaluate; do
  python -u scripts/run_00015.py --joint-ppo "$mode" --headless --enable_cameras \
    --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" || break
done
```

训练按完整回合入批。下表中的最小值按各分量分别取该轮策略观测的最小值，末态误差按进入策略的回合等权平均。顺序为轴向绝对值 mm、横向 mm、姿态 °。

|轮|尝试 / 进入策略|采集 / 联合更新动作|平均回合长度|Capture / Success|原尺度密集 / 加权密集|最小误差|平均末态误差|结束原因|
|---:|---:|---:|---:|---:|---:|---|---|---|
|1|8 / 5|269 / 269|53.8|5 / 0|12618.585 / 126.186|19.687 / 0.032 / 0.711|20.452 / 2.866 / 5.742|reset_failed 3，overload 3，grasp_slip 2|
|2|6 / 5|290 / 290|58.0|5 / 0|13495.859 / 134.959|20.057 / 0.016 / 0.777|20.228 / 2.524 / 7.417|reset_failed 1，overload 5|
|3|7 / 5|270 / 270|54.0|5 / 0|12688.436 / 126.884|20.071 / 0.042 / 0.739|20.368 / 2.742 / 5.422|overload 2，reset_failed 2，grasp_slip 3|
|4|5 / 5|265 / 265|53.0|5 / 0|12290.129 / 122.901|20.083 / 0.192 / 0.452|21.382 / 3.118 / 4.331|overload 1，grasp_slip 4|
|5|8 / 5|296 / 296|59.2|5 / 0|13779.870 / 137.799|20.121 / 0.135 / 0.770|20.636 / 3.102 / 4.765|grasp_slip 2，reset_failed 3，overload 3|

Critic 的 target 为同批未标准化 GAE 加旧 value。前后用旧 value 及更新后 Critic 对相同状态的输出计算，解释方差为 1 − Var(target − value) / Var(target)，target 方差 ≤1e-12 时留空。ΔGAE 对照固定旧 value、bootstrap 和终止掩码，在标准化前去除事件奖励。

|轮|旧 value 均值 / 标准差|target 均值 / 标准差|MSE 前 / 后|解释方差前 / 后|ΔGAE RMS / 最大绝对值|原 advantage 标准差|
|---:|---:|---:|---:|---:|---:|---:|
|1|-0.051 / 0.002|5.910 / 2.109|39.987 / 38.816|-0.001 / 0.005|0.376 / 1.000|2.110|
|2|0.048 / 0.007|6.042 / 2.091|40.271 / 38.398|0.005 / 0.016|0.361 / 1.000|2.085|
|3|0.195 / 0.021|6.019 / 2.154|38.488 / 35.257|0.015 / 0.036|0.364 / 1.000|2.137|
|4|0.481 / 0.053|6.103 / 2.214|36.351 / 30.651|0.031 / 0.064|0.380 / 1.000|2.179|
|5|0.990 / 0.118|6.638 / 2.319|36.911 / 27.380|0.067 / 0.124|0.356 / 1.000|2.240|

**确定性评估**

|reset|初始 XY mm|初始旋转向量 XYZ °|最低点间隙 mm|初始 Plug–Socket N|首次 Capture 动作 / 秒|动作数|最小误差|末态误差|法向和 / 含摩擦合力峰值 N|加权密集 / Capture / Success|结束原因|
|---:|---|---|---:|---:|---|---:|---|---|---|---|---|
|66201|-0.324 / -0.114|-0.145 / -0.647 / -0.567|0.984|0.000|19 / 0.3917|64|20.322 / 0.183 / 0.865|20.323 / 3.195 / 8.317|4.122 / 4.001|30.003 / 1.000 / 0.000|overload|
|66202|-0.217 / -0.021|0.586 / -0.902 / -0.277|1.004|0.000|19 / 0.3875|70|20.352 / 0.060 / 1.111|20.384 / 3.173 / 9.671|5.062 / 3.959|32.943 / 1.000 / 0.000|grasp_slip|
|66203|—|—|—|—|—|0|—|—|—|0 / 0 / 0|reset_failed|
|66204|-0.340 / 0.055|0.236 / 0.397 / 0.223|1.011|0.000|18 / 0.3583|70|20.311 / 0.070 / 0.513|20.349 / 3.181 / 8.867|4.730 / 4.063|32.967 / 1.000 / 0.000|overload|

66203 在前奏达到步数上限时测得 XY 为 (−0.5032, −0.4206) mm，最低点间隙 0.9899 mm，未能交接给 Actor，样本计入 4 次评估尝试。其余三条轨迹捕获后分别继续执行 45、51、52 个动作（222、253、262 个物理步）。真实轴向残差从捕获动作结束时的 24.497、24.457、24.460 mm 降至约 20.3 mm，末态横向误差超过 3 mm、姿态误差超过 8°。三个回合均无精密成功时刻。

训练共 34 次 reset，25 次成功交接，9 次因前奏未在预算内稳定到目标而结束。实际动作 1,390 个，全部参与联合更新，联合与 Critic 优化器各更新 25 次。25 个进入策略的回合均获得合法 Capture（全部尝试的 73.5%），首次发生在第 11–47 个动作、0.213–0.975 s。随后继续执行 18–64 个动作，14 回合过载，11 回合持物越界，精密成功和感知失跟均为 0。总奖励为 673.729，其中原尺度 SAPU 密集项 64872.879，加权后 648.729，Capture 合计 25，Success 合计 0。

**同轨迹感知。** 三种输出均从各回合实际选择的同一个非真值初始 pose 开始。先在回合内对有效帧求均值，再对三个有观测的评估回合等权平均。66203 没有策略首帧，三种输出均无可评估轨迹。

|输出|平移 mm|旋转 °|D mm|有效帧|有轨迹 / 尝试回合|
|---|---:|---:|---:|---:|---:|
|保持初值|0.787|1.039|1.098|207 / 207|3 / 4|
|训练前递推|0.680|0.705|0.887|207 / 207|3 / 4|
|训练后递推|0.675|0.700|0.882|207 / 207|3 / 4|

相对各自起点，真实 in-hand 最大平移、转角分别为 66201 的 0.557 mm、0.880°，66202 的 1.386 mm、2.016° 和 66204 的 1.264 mm、1.796°。这些轨迹上的平均递推 D 在联合优化后下降 0.005 mm。

旧孔沿 v1 的训练 Capture 为 2/74、评估 0/4。该实验的密集权重为 1，采用原孔沿初态及 v1 捕获计奖规则。旧孔沿 v2 使用相同的 0.01 权重与失败子步规则，中断前 3 轮全部 60 次尝试均未捕获。近孔口训练在首轮更新前的 5 个可执行回合已经全部捕获，最终确定性评估为 Capture 3/4、精密成功 0/4。初态分布和评估种子均已变化。本次结果说明近孔口分布更容易产生捕获，尚无精密插入成功证据。

本实验训练用时 27 分 08 秒，确定性评估及同轨迹重放用时 3 分 23 秒。两者均正常退出。第 5 轮模型及两套优化器状态位于 `~/.cache/pose_while_inserting/joint-ppo/near-hole-reset-v1/joint.pt`，同目录的 `training.csv`、`updates.csv`、`evaluation.csv`、`pose_controls.csv` 和逐回合 NPZ 保留实测数据。

## 阶段 C · 近孔口任务的并行采集与 PPO 基准

基线为 `f904d59`。各吞吐档从 `continuation/joint.pt` 加载感知模型和 Actor，使用相同初始化的新 Critic。每档采满 256 个实际动作，执行一个 PPO epoch。就绪环境从全局动作预算中取下一步，已经下发的动作完成后按各自下一观测计算 bootstrap。预算耗尽时，进行中的前奏单列为中断。此前的 `near-hole-reset-v1` 保留。结果目录为 `~/.cache/pose_while_inserting/joint-ppo/parallel-infra-v1/`。

`InteractiveScene` 在同一个应用中克隆物理场景并过滤跨环境碰撞。每个 FR3 有独立的关节状态、OSC、配对接触视图、参考深度、历史、递推、动作随机数生成器和奖励状态。所有左右相机进入同一个 RTX tiled render product，按完整 prim 路径拆分，重置时逐像素核对空载参考面。各环境在物理步、渲染及网络调用处交还控制权。同一时刻就绪的环境共用一次 PhysX 步进与一批网络前向，一个环境的前奏可以和另一个环境的策略动作重叠。首条近孔口前奏命令对齐到共同的五子步边界，交接仍须通过原容差与夹持检查。每个子步均执行原接触保护。

每帧只提取一次观测 mask；全库按 32 个候选分块光线查询，缓存该帧的有效域、边界和边界距离场。双向欧式边界距离、Dice、合法性、固定行号同分排序及 pose 去重均沿用原定义。PPO 按 episode 单独计算 GAE，每个 minibatch 按其最新参数重放一次各自所需的最长前缀，保留片段起点的分离状态。梯度片段重新计算最长 30 帧的特征和当前 log-prob，最多连续回传 8 步。联合优化器一更新即丢弃该组前缀。训练以两个片段为一组聚合有梯度前向，Critic 使用整个 minibatch 的对应特权状态和价值目标。

复现时在项目根目录使用已激活的 `pose2insert`，沿用本机缓存的官方资产根目录。各模式只写本基准的同名子目录。对照档次应依序运行并检查上一档结果。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
infra() {
  python -u scripts/run_00015.py --joint-ppo "infra-$1" --headless --enable_cameras \
    --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
}
infra original
infra regression
infra single
infra double
infra four
infra regression
infra initial
infra trained
```

每个采集更新档的 `episodes.csv`、`updates.csv`、`profile.json`、逐回合 NPZ 与 `benchmark.pt` 可分别核对动作、更新和耗时。多环境另存 `concurrency.json`（共享物理步上各环境所处阶段和实际网络批大小）与 `actor_only_grad.csv`。checkpoint 含模型、两套优化器、打乱采样 RNG 与各环境的下一 reset seed 和动作 RNG。每卡显存与利用率用 `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 1` 每秒采样；下表按基准工作区间筛选，包含同卡其他进程。

单环境按作用域同时记录 `perf_counter` 和 CUDA Event，结束时同步再读取。嵌套区间允许重叠，CUDA Event 的流时间包含提交间隙。单独的 40 动作 CUPTI 采样将 CUDA 内核、内存复制及显式主机等待分别按时间区间取并集；RTX 图形队列使用墙钟计时。编译与运行命令如下。

```bash
P="$CONDA_PREFIX/lib/python3.11/site-packages"
D="$P/nvidia"
B="$HOME/.cache/pose_while_inserting/joint-ppo/parallel-infra-v1"
mkdir -p "$B"
g++ -O2 -std=c++17 -shared -fPIC scripts/cuda_intervals.cpp \
  -I"$D/cuda_cupti/include" -I"$D/cuda_runtime/include" -I"$P/triton/backends/nvidia/include" \
  -L"$D/cuda_cupti/lib" -Wl,-rpath,"$D/cuda_cupti/lib" -l:libcupti.so.12 -o "$B/cuda_intervals.so"
infra activity
```

原始单环境 256 动作的墙钟计时如下。Encoder 和 Decoder 包含采集、前缀和有梯度训练中的调用；活动采样的 `rollout/*` 可单独核对在线阶段。因保护条件提前结束的动作保留其实际子步数。

|作用域|次数|P50 ms|P95 ms|合计 s|
|---|---:|---:|---:|---:|
|物理 reset 全流程|8|34974.16|36946.17|277.882|
|有重力抓持|8|8523.79|8802.12|68.498|
|近孔口前奏|8|26455.77|28141.56|209.239|
|首帧 RGB 采集|5|21.32|23.23|0.109|
|接触 mask|261|10.68|13.78|2.913|
|全库 Top-8|5|6227.54|6349.14|31.088|
|首帧两轮精化|40|48.61|92.11|2.425|
|历史 Encoder|1421|1.18|2.53|2.467|
|单轮 Decoder|1381|1.29|1.88|2.015|
|Actor|261|0.54|1.40|0.174|
|一策略动作的物理子步及监测|256|123.97|194.60|34.954|
|PPO 无梯度前缀|35|200.46|505.32|7.836|
|TBPTT 正反向|35|197.24|440.46|7.179|
|Critic 正反向|35|1.74|2.91|0.064|
|Critic optimizer step|5|0.21|0.36|0.001|
|保存 checkpoint|1|26.15|26.15|0.026|

在原始路径单独采集的 40 动作 GPU 活动探针中，物理 reset 墙钟 40.00 s，CUDA 内核活跃 26.89 s，显式主机同步 0.57 s；全库检索分别为 6.55、2.48、2.56 s；PPO 更新分别为 2.35、0.84、0.27 s。在线历史 Encoder 的墙钟 P50/P95 为 1.88/2.66 ms，递推 Decoder 为 1.82/4.12 ms。每次 WS 四次视图渲染的墙钟 P50/P95 为 16.66/18.18 ms，后续光学映射为 1.48/2.75 ms。各作用域的 GPU、复制、同步、墙钟 P50/P95 与总量见 `activity/profile.json`。这次额外跟踪不计入 256 动作吞吐比较。

固定观测回归使用 64102、64103 的 118 个真实动作。逐候选全库代价、几何有效数、Top-8 的固定 ID 和 mask 均通过对照；两个真实首帧的标量/分块检索分别耗时 6.30/0.65 s 和 6.07/0.63 s。在相同输入和 minibatch 下，精化 pose、Actor 均值、新 log-prob、参数梯度最大绝对差分别为 5.96e-8、2.98e-8、2.98e-7、6.76e-8。实际训练批上前缀重放由 7.84 降至 4.64 s，整个更新由 15.14 降至 11.89 s。两次单环境物理运行中 256 个动作、旧 log-prob、旧 value、奖励、在线 pose、事件与物理步号均逐步相同。

初始 Actor 与 `near-hole-reset-v1/joint.pt` 第 5 轮 Actor 都在同一组近孔口 reset 上重新确定性执行。第 5 轮的动作数、终止原因、初始化 ID、事件步号、峰值载荷、末态误差和回报与旧评估逐回合一致。下表列出首次 Capture 动作号、实际动作数和结束原因，四个尝试均计入分母。

|seed|初始策略|第 5 轮策略|
|---|---|---|
|66201|13 / 42 / 过载|19 / 64 / 过载|
|66202|13 / 51 / 过载|19 / 70 / 持物越界|
|66203|无 / 0 / reset 未交接|无 / 0 / reset 未交接|
|66204|12 / 43 / 过载|18 / 70 / 过载|

两种策略均为 Capture 3/4、精密 Success 0/4。起始策略已经能在这三个 reset 取得 Capture，这组结果没有显示五轮 PPO 提高了捕获率。

采集吞吐包含 reset、失败前奏、实时感知和轨迹保存。端到端吞吐额外包含一个 PPO epoch 与 checkpoint 写入，两个口径均从模型和场景就绪开始计时。显存与利用率取本次基准工作区间的每秒整卡样本。回合耗时取实际有动作、完整结束回合的中位数，首帧耗时取成功交接回合的中位数。

|物理环境|入批/重放动作|有效回合/reset 失败|采集 s|采集 actions/s|回合/首帧 s|PPO 更新 s|联合/Critic 步|端到端 actions/s|峰值 GiB / 平均 GPU 利用率|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|原始单环境|256/256|5/3|356.91|0.717|48.37/6.31|15.14|5/5|0.688|9.74 / 78.0%|
|优化单环境|256/256|5/3|331.53|0.772|42.84/0.72|11.89|5/5|0.745|9.74 / 81.3%|
|双环境|256/256|6/3|231.37|1.106|48.52/0.73|11.31|5/5|1.055|10.03 / 73.5%|
|四环境|256/256|7/1|122.62|2.088|65.52/0.76|10.72|5/5|1.919|10.25 / 64.2%|

双环境各槽动作数为 [208, 48]。共享物理步共 7857 次，至少两槽同时处于策略阶段 159 次，策略/前奏并存 948 次，预算末中断前奏 1 个。Actor 的实际批大小与调用数为单槽 200 次、双槽 31 次。共享仿真步 P50/P95 19.60/20.62 ms，单次共享 RTX 渲染 4.35/5.55 ms，minibatch 2.41/3.11 s。

双环境 Actor-only 梯度范数分别为 z→Encoder 0.4613、pose→Encoder 1.193e-05、pose→Decoder 0.003772。Pose 与 SDF 对 Decoder 的梯度范数为 0.8232 和 0.1425。槽 0,1 分别求出的 Actor 输出层梯度与实际 minibatch 聚合梯度最大差 1.5e-08；Critic 单独反传对共享模型和 Actor 无梯度。

四环境各槽动作数为 [91, 16, 79, 70]。共享物理步共 3097 次，至少两槽同时处于策略阶段 442 次，策略/前奏并存 598 次，预算末中断前奏 1 个。Actor 的实际批大小与调用数为单槽 55 次、双槽 74 次、四槽 15 次。共享仿真步 P50/P95 19.96/29.35 ms，单次共享 RTX 渲染 4.65/5.97 ms，minibatch 2.29/3.11 s。

四环境 Actor-only 梯度范数分别为 z→Encoder 1.149、pose→Encoder 3.493e-05、pose→Decoder 0.01056。Pose 与 SDF 对 Decoder 的梯度范数为 0.7873 和 0.1536。槽 0,1,2,3 分别求出的 Actor 输出层梯度与实际 minibatch 聚合梯度最大差 1.5e-08；Critic 单独反传对共享模型和 Actor 无梯度。

原始、优化单环境、双环境、四环境的总墙钟依次为 372.10、343.45、242.76、133.40 s。相同的 256 动作预算下，四环境采集吞吐为原始单环境的 2.91 倍，端到端为 2.79 倍。各档遇到的失败数和前奏长度不同，速度比对应本批实际工作量。物理时钟维持 240 Hz，策略每 5 个物理步下发，仿真策略频率 48 Hz。采集每一秒墙钟，四档共享物理时钟分别推进 0.156、0.168、0.141、0.105 秒；动作吞吐计入同时执行策略的所有环境。

各环境沿用相同固定 seed 的目标采样规则。与单环境共同成功交接的 seed 上，双／四环境实测 XY 分量最大差 0.0078／0.0048 mm、旋转向量分量最大差 0.0050／0.0096°、间隙最大差 0.0236／0.0159 mm。各自都通过原始首帧检查。用各环境归档的动作后真值重查 SDF/SAPU 并加回各子步事件，双／四环境与所发奖励的最大差为 2.77e-7／1.83e-6。把各槽的观测和已执行动作分开逐帧重放，两个档次各核对 256 个动作，首帧入选 ID 全部相同。双／四环境在线 pose 分量的最大差为 5.97e-8／2.61e-5，拆槽重放与在线采集的 log-prob 最大差为 4.77e-7／5.01e-6，value 最大差均为 7.46e-9。详见 `regression/physical_comparison.json`。

在这套 Sim 5.1 安装中，原生物理复制绑定在解释器退出时仍持有 Python 对象。最终使用 `InteractiveScene.clone_environments` 克隆 USD、显式过滤碰撞，PhysX 将各副本解析到同一 GPU 场景（`replicate_physics=False`）。双、四环境都已走完物理采集、反传、保存、关闭并以状态 0 退出。

## 阶段 C · 快速物理 reset 与跨 rollout 采集

旧四环境长训已取消，`near-hole-parallel-v1/` 已删除。此次每档独立从 `near-hole-reset-v1/joint.pt` 第 5 轮恢复四个模型及两套 Adam，联合优化器 2 个参数组、136 份参数状态，Critic 优化器 1 组、14 份状态，起始步数均为 25。结果在 `~/.cache/pose_while_inserting/joint-ppo/fast-reset-parallel-v1/envN/`。

夹爪保持原重力、0.012 m/s 闭合速度、目标与 70 ms 预载。快速路径用连续 6 个物理步的双侧配对载荷、手内相对运动和相对速度判定抓稳；依据实际手内变换与采样目标求 TCP，在 reset 中最多 8 次阻尼 IK/FK 刷新，写入七轴关节状态、目标及与实测 FK 一致的 Plug 位姿和速度。切回 OSC 后最多稳定 38 步，再次检查手内漂移、实际位姿差分速度、贴片载荷、孔顶间隙和非预期接触。闭合、预载、抓稳与交接稳定上限合计 119 个物理步。演示入口仍可运行原 360 步保持和最多 1,200 步近孔伺服。旧四环境基准成功交接的首批槽到达首帧的全局物理步号为 1315、1360、1575，旧物理 reset 墙钟 P50/P95 为 49.80/60.16 s。

Fixture 局部 XY 均匀采样 ±0.5 mm，旋转向量各分量 ±1°，倾斜后 CAD 最低点目标间隙 1.0 mm。实际稳定 XY 和旋转仍须在原范围内，间隙接受容差为 ±0.12 mm。接受分布会受新的稳定流程和拒绝条件影响。无接触参考来自隔离放置时的同槽相机，合法参考在后续 reset 复用；参考校验失败时清除该槽参考并记为 reset 失败。单槽连续失败三次后停止该槽的本次采样。正式策略交接来自实际双侧 RGB、实测开度、完整 Top-8 和两轮细化。

采集边界位于共享的五子步策略时钟上，已发动作均完成物理步进。边界观测提供本批 GAE bootstrap。未结束的槽和前奏保持现场，更新后先从该物理 reset 按当前参数重放真实历史和已执行动作，再从相同观测继续。PPO 只更新本批新动作。全局动作目标可以因同 tick 的一批就绪槽而略超；默认 minibatch 为 64 个目标动作，最多 8 步 TBPTT，按最多两个有梯度片段累积。在线模型请求每次最多合并两个槽，历史仍为 30 帧。

激活 `pose2insert` 后，在项目根目录运行短测。四槽仅用四个指定 seed，每槽一次尝试；其他规模的 reset seed 从 80001 起按槽数间隔递增。每档均从同一源重新加载；基准不会写入源权重。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -u scripts/run_00015.py --joint-ppo fast-reset-bench --num-envs 4 --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

将 `--num-envs` 改为 16、32、64 或 128 可单独运行相应短测。正式入口 `--joint-ppo near-hole-parallel-train` 使用同一采集与更新路径，必须显式传入 `--num-envs N --rollouts R --rollout-actions A`。R 为批数，A 为所有槽合计的实际动作目标，已就绪的同 tick 动作作为一组发出。正式输出在 `fast-reset-parallel-v1/train-envN/`，保存模型、两套优化器、每槽下一 seed 和动作 RNG。本轮仅运行有界基准。

### 实测

采集墙钟含物理 reset、完整首帧检索及在线动作；总时间为采集加更新。建景和应用启动退出另计。显存为 `nvidia-smi` 每秒采样的整卡占用峰值。交接率分母为得出成功或失败结论的 reset 尝试，分子为成功进入策略的回合。另列触觉初始化完成时的墙钟 P50/P95。

| 槽数 | 动作 / 更新动作 | 每槽平均动作 | PPO minibatch | 采集 s | 更新 s | 合计 s | 动作/s | 峰值 GiB | 交接/完成尝试 | 交接 P50/P95 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 66/66 | 16.50 | 2 | 9.91 | 3.04 | 12.95 | 5.10 | 7.32 | 3/4 | 4.11/4.16 |
| 16 | 256/256 | 16.00 | 4 | 26.27 | 7.03 | 33.29 | 7.69 | 7.80 | 16/16 | 13.67/13.75 |
| 32 | 535/535 | 16.72 | 12 | 49.65 | 17.36 | 67.01 | 7.98 | 8.29 | 32/33 | 24.86/24.92 |
| 64 | 1079/1079 | 16.86 | 24 | 95.82 | 33.32 | 129.14 | 8.36 | 9.10 | 64/65 | 48.30/48.39 |
| 128 | 2141/2141 | 16.73 | 48 | 187.93 | 65.46 | 253.39 | 8.45 | 10.93 | 127/132 | 95.01/95.19 |

四槽固定检查的成功交接均用 47 个物理步，物理 reset 墙钟 P50/P95 为 2.50/3.02 s。三个回合跨更新边界继续运行，省去三次重新抓持。两批分开计算优势，并以更新前最后实测状态的 value 自举。

| seed | 实际 XY mm | 实际旋转向量 ° | 最低点间隙 mm | 左/右载荷 N | 初始候选 ID |
|---|---|---|---:|---|---|
| 66201 | -0.330 / -0.111 | -0.145 / -0.630 / -0.563 | 0.9961 | 2.568 / 2.566 | 73 |
| 66202 | -0.234 / -0.019 | 0.583 / -0.883 / -0.276 | 0.9964 | 2.568 / 2.570 | 2468 |
| 66203 | -0.502 / -0.410 | -0.910 / 0.614 / -0.061 | 0.9961 | 2.563 / 2.569 | XY 越界，未交接 |
| 66204 | -0.336 / 0.052 | 0.231 / 0.394 / 0.219 | 0.9976 | 2.567 / 2.570 | 2120 |

4 槽失败 1 次（首帧范围 1）。
32 槽失败 1 次（首帧范围 1）。
64 槽失败 1 次（首帧范围 1）。
128 槽失败 5 次（无接触参考 3、首帧范围 2）。

所有已交接样本中，最低点间隙范围 0.9938–0.9996 mm，双侧配对载荷 2.555–2.577 N。各槽目标、实测稳定状态、接触点与首帧候选保存在对应的 `resets.json`；`updates.csv` 记录实际更新数和重放数。不同规模会遇到不同的拒绝样本和保护终止，本表用于选择采集规模。

4 槽从启动到退出约 34 s（1 Hz 整卡监测样本数估算），对应 1.94 动作/s。
16 槽从启动到退出约 58 s（1 Hz 整卡监测样本数估算），对应 4.41 动作/s。
32 槽从启动到退出约 97 s（1 Hz 整卡监测样本数估算），对应 5.52 动作/s。
64 槽从启动到退出约 169 s（1 Hz 整卡监测样本数估算），对应 6.38 动作/s。
128 槽从启动到退出约 312 s（1 Hz 整卡监测样本数估算），对应 6.86 动作/s。

本次有效动作循环的最高吞吐为 128 槽的 8.45 动作/s。128 槽首测在槽 96 的空载深度校验处中止；最终实现保持原 5 µm 容差并按槽计入失败。各规模均完成独立 PPO epoch。

这台 4090 D 上建议先用 64 槽。128 槽完成 2,141 个动作的一次联合更新，整卡峰值 10.93 GiB，动作循环吞吐仅比 64 槽高约 1.1%。槽 96 三次空载参考超差，退出本次采样，其余 127 槽成功交接。该结论对应当前短窗口和梯度片段批量。

## 阶段 C · 64 环境批量续训

从 `near-hole-reset-v1/joint.pt` 第 5 轮（历史 1,390 动作）恢复四个网络和两套 Adam。新增两轮，每轮目标 4,096 个实际动作，SBC 关闭。在线每批最多合并 8 个同方法请求，PPO 微批最多包含 4 个有梯度的 TBPTT 片段，按原 minibatch 的总动作数归一化、累积梯度并更新一次。两条链分别保留每槽的 30 帧因果历史和最多 8 步的梯度展开。每个 minibatch 内跨 episode 合批重放无梯度前缀，优化器更新后重新生成。

在 8 个归档物理回合的 24 个观测上，2/8 槽的首帧入选 ID 和输出顺序一致。动作均值、log-prob 最大绝对差分别为 2.98e-08 和 4.77e-07。2/4 片段比较覆盖相同的 16 个动作，Encoder、Decoder、Actor、Critic 聚合梯度相对 L2 差依次为 3.66e-06、2.15e-05、2.23e-07、0。

| 总轮号 | 采集 / 参与联合更新 | 满历史动作 | 两套优化器步数 | 采集 s | 更新 s | 采集 / 含更新动作每秒 | PyTorch allocated / reserved 峰值 GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 4119/4119 | 1616 (39.2%) | 70/70 | 265.18 | 144.76 | 15.53/10.05 | 1.72/3.22 |
| 7 | 4146/4146 | 2043 (49.3%) | 73/73 | 254.00 | 175.74 | 16.32/9.65 | 1.57/3.22 |

| 主线程独占墙钟 s | 第 6 轮 | 第 7 轮 |
|---|---:|---:|
| 物理 reset/稳定 | 11.40 | 7.72 |
| 首帧观测、检索、两轮精化 | 69.10 | 47.85 |
| 常规采集，短历史 | 107.57 | 92.26 |
| 常规采集，满历史 | 76.86 | 97.15 |
| 跨更新在线历史重建 | 0.00 | 8.75 |
| PPO 无梯度前缀 | 75.35 | 103.63 |
| 有梯度 TBPTT | 68.34 | 70.94 |
| Critic 反传和 step | 0.71 | 0.78 |
| 更新准备、联合优化器及其他更新工作 | 0.36 | 0.40 |
| 在线调度 | 0.24 | 0.27 |
| 保存 checkpoint | 0.034 | 0.039 |

墙钟由同一 Kit 主线程的调度边界计时，跨槽共享的物理、渲染及模型调用按参与槽平摊；异步 GPU 的执行耗时归入主线程实际等待的位置。首轮首次可发动作耗时 48.30 s，第二轮有 51 个跨边界片段。

按同一策略时钟上全部就绪的槽划分采集窗口。下列吞吐包含窗口期间并发的 reset、检索和物理步，只在有实际样本的窗口报告。
含并发 reset 的两轮采集墙钟中，每秒实采 7.05 个满历史动作；仅按满历史采集分摊的服务时间计为 21.03 个/s。前者同时包含短历史工作，后者是分摊服务率。
从整卡监控启动到首轮采集起点约 29.6 s（含建景、恢复与一次数值核对），首组可执行策略动作距启动约 77.9 s。
- 全部短历史共 1,837 动作、80.51 s，22.82 动作/s。
- 全部满历史窗口没有样本。
- 满短历史混合共 6,428 动作、390.36 s，16.47 动作/s。

两轮合计 8,265 个动作，其中 3,659 个具有完整 30 帧（44.3%）。整卡 1 Hz 采样峰值 11.23 GiB，采集 15.92 动作/s，含更新 9.84 动作/s。旧 64 槽短测为 8.36 动作/s，平均每槽约 17 个动作；此次历史长度、前缀和跨批工作量不同。

在线模型合批直方图按实际发起的调用统计，每格为该槽请求批大小的调用次数。首帧单槽的 Decoder 请求可包含多达 8 个候选。

| 模型方法 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| actor.forward | 29 | 28 | 19 | 11 | 11 | 15 | 26 | 969 |
| critic.forward | 152 | 60 | 25 | 13 | 8 | 18 | 30 | 967 |
| decoder.forward | 141 | 57 | 30 | 25 | 44 | 18 | 30 | 1164 |
| encoder.frame_tokens | 96 | 32 | 24 | 24 | 44 | 18 | 29 | 1151 |
| encoder.history_memory | 96 | 32 | 24 | 24 | 44 | 18 | 29 | 1151 |

第 6 轮新发起 117 次 reset，已得出结果的尝试中交接 104/105，在该轮结束的物理回合 52 个，其中 44 个 Capture、0 个精密 Success。结束原因 overload 26、grasp_slip 26。
这些回合末态平均轴向残差、横向偏差、姿态误差分别为 21.650 mm、3.144 mm、5.405°。

第 7 轮新发起 73 次 reset，已得出结果的尝试中交接 72/74，在该轮结束的物理回合 71 个，其中 64 个 Capture、0 个精密 Success。结束原因 overload 33、grasp_slip 38。
这些回合末态平均轴向残差、横向偏差、姿态误差分别为 21.504 mm、2.980 mm、6.350°。

从项目根目录运行，先激活 `pose2insert`。正常启动和进程重启共用以下命令；重启时在末尾追加 `--resume`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -u scripts/run_00015.py --joint-ppo near-hole-parallel-train --num-envs 64 \
  --rollouts 2 --rollout-actions 4096 --online-batch 8 --fragment-batch 4 \
  --headless --enable_cameras \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

结果为 `~/.cache/pose_while_inserting/joint-ppo/fast-reset-parallel-v1/batched64-v1/`。第 6、7 轮分别保存为 `round_06.pt`、`round_07.pt`，`joint.pt` 指向最后完整轮次。进程内未结束回合保留现场；重启时从每槽下一 seed 新建物理回合，恢复两套优化器、四个网络、全局和各槽 RNG、已完成轮数及累计动作。`--rollouts` 表示本实验目标总轮数，已完成两轮时指定 2 不会继续采集。逐回合数据在 `episodes.csv`，逐轮计时和模型合批分布在 `updates.csv`。

按独占墙钟计，第二轮相对第一轮增加最多的阶段依次为 无梯度前缀重放 +28.28 s、满历史采集 +20.29 s、在线重建 +8.75 s。总时间差还包括 reset、初始化次数与短历史工作量的变化。

首帧阶段占两轮采集的 22.5%。本轮保留原有单槽全库分块，并行优化集中在不同 episode 的前缀模型调用。各回合仍有独立 CAD 视图、实测开度与显式评分。

### batched64-v1 长训和独立评估

从总轮号 7 接续至 107，实验内目标为 102 个 PPO batch。一个 batch 收集全场至少 4096 个实际动作，在线合批 8、片段微批量 4。物理配置、64 槽训练随机流（80001 起）、学习率及辅助损失沿用第 7 轮。每轮记入 updates.csv 和 episodes.csv。完整权重在第 27、47、67、87、107 轮写入后原子更新 joint.pt。SIGTERM/SIGINT 在完成更新后补存；非正常退出从最近一次完整保存恢复，此后的未保存轮次重算。进程内跨批保持现场，重启从保存的每槽下一 seed 重新 reset。

验证固定为 21001–21016，测试固定为 22001–22032。每个指定 seed 尝试一次，reset 失败计入分母。先执行 round_07 验证基线，再开始训练；结束后分别验证五个保存节点。以全部 16 次尝试的精密成功数选模，同分选较晚轮次。独立测试对第 7 轮及选中模型各用相同 32 个 seed。选中模型的轨迹同时用于保持初值、训练前和训练后感知对照。

在 pose2insert 环境及项目根目录中运行以下命令。首次启动和断点恢复使用同一入口，进程锁位于实验目录。

```bash
d="$HOME/.cache/pose_while_inserting/joint-ppo/fast-reset-parallel-v1/batched64-v1"
nohup setsid env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u scripts/long_00015.py >> "$d/long-run.log" 2>&1 </dev/null &
tail -f "$d/long-run.log"
```

单独复现验证基线时可指定另一个输出目录。确定性动作取 tanh(mean)，运行使用快速 reset；可用 --pose-reference 指向早期感知权重，沿同一条实测轨迹重放。

```bash
python scripts/run_00015.py --joint-ppo near-hole-parallel-evaluate --headless --enable_cameras \
  --checkpoint "$d/round_07.pt" --eval-seeds $(seq 21001 21016) --result-dir "$d/validation/07-repeat" \
  --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
```

本段长训实测（总轮号 8–107）：新增 412,739 个真实动作，两套优化器各更新 7,034 次，耗时 16 小时 36 分钟。全部 rollout 共记录 526 次首次捕获、0 次精密成功。1,968 个已结束回合中 520 个发生捕获；从首次捕获到最深位置的推进中位数为 1.424 mm。完整训练统计、学习曲线、固定 seed 的验证与独立测试结果见实验目录中的 `training_report_00015.html`，其中未完成的评估单列。

### 近孔口差分奖励实验 progress-sdf-sapu-v1

本实验沿用 64 槽快速 reset 和原训练器。原始 SAPU 缓存保留未缩放几何得分；每个环境另外保存上一步已乘 0.01 的几何得分。策略交接前从同刻真实 Plug 位姿初始化两者。单步环境回报为当前与上一加权得分的有符号差，加上各发一次的合法 Capture 和精密 Success（各 +1）。高穿透沿用此前得分并发零进展回报。物理终止步正常结算，跨 rollout 保留基线；进程重启执行新 reset。该简单差分为项目工程奖励，折扣仍为 0.99。

`previous_score`、`dense_reward_weighted`、`progress_reward` 分别为策略步前得分、步后得分与它们的差；`reward` 和 `total_reward` 包含事件。先以 21001、21002 的配对轨迹及当前力矩执行链检查整回合、捕获后分支的折扣回报。通过后从明确的 `round_07.pt` 复制 Encoder、Decoder 和完整 Actor，重新初始化 Critic 和两套 Adam。轮号在新实验内从 1 开始。正常流程在第 20 轮保存，提前正常停止时沿用更新边界保存。

在项目根目录激活 pose2insert 后运行：

```bash
base="$HOME/.cache/pose_while_inserting/joint-ppo"
out="$base/progress-sdf-sapu-v1"
before="$base/fast-reset-parallel-v1/batched64-v1/round_07.pt"
sim=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official")
python scripts/run_00015.py --joint-ppo near-hole-progress-check "${sim[@]}"
python scripts/run_00015.py --joint-ppo near-hole-parallel-train --progress-reward --num-envs 64 --rollouts 20 --rollout-actions 4096 --online-batch 8 --fragment-batch 4 "${sim[@]}"
python scripts/run_00015.py --joint-ppo near-hole-parallel-evaluate --progress-reward --checkpoint "$out/round_20.pt" --eval-seeds $(seq 21001 21016) --pose-reference "$before" --result-dir "$out/validation" "${sim[@]}"
```

验收数据在 `reward-check.json`。正式入口读取该实验的验收结果。固定种子验证保留旧第 7、27 轮轨迹，并用新公式统一重算折扣回报；最小轴向残差的横向、姿态和时刻单列。训练状态和历史实验分别保存。

### PGS 有界参考的成功邻域真值策略（oracle-easy-pgs-v1）

训练和确定性评估共用 PGS、FR3 32/16 及抓取 IK、快速 reset IK、OSC 的 Hand COM→TCP Jacobian。各槽在实际交接时把期望 TCP 初始化为实测 TCP，之后每个策略周期在 Fixture 系从实测位姿加上有界历史误差和本步动作。历史误差按向量范数分别限于 0.10 mm 和 0.10°，旋转先补历史误差再左乘当前动作。每个目标保持至多五个物理步。仿真 Plug 质量和实时世界系质心提供的重力及力矩补偿从策略交接开始生效。

独立字段 `reference_error` 保存动作前两组三维限幅误差除以各自上限的结果。Actor 把六维量接在原 169 维输入后，Critic 把它接在原 35 维状态分支后。两者从同帧归档值进行概率重放、value 更新和边界 bootstrap。跨 rollout 的现场保留每槽独立的期望位姿。低维感知输入仍为 21 维。冻结 Encoder 提供真实触觉历史特征，策略的手内位姿取自同刻仿真真值。

初始权重继承 `oracle-easy-v1/round_00.pt` 的四个网络，仅 Actor/Critic 两个扩宽的首层各追加六列零权重。两套 Adam 从空状态开始。checkpoint 的 `controller_profile` 记录策略输入和执行语义；历史版本沿用各自的网络维度。标定、感知和负载参数来源均需在实物部署时另行验证。

在项目根目录激活 `pose2insert` 后执行：

```bash
o="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-easy-pgs-v1"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode bounded-reference --progress-reward --privileged-actor --reset-distribution success_neighborhood)
python scripts/oracle_00015.py init-easy-pgs
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$o/round_00.pt" --eval-seeds {35081..35088} --result-dir "$o/before"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train --train-dir "$o" --resume --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$o/round_05.pt" --eval-seeds {35081..35088} --result-dir "$o/after"
```

**五轮训练。** 20,554 个实际动作全部进入 Actor 更新，Actor/Critic 的 Adam 各执行 340 次，均未触发 KL 停更。64 槽首次采集读回 PGS 和各自的 FR3 32/16；交接参考为实测 TCP，首帧限幅误差在浮点容差内为零。第一次更新前的 58 个样本重放 ratio 范围 [1, 1]，KL 为零。后四轮分别有 64、64、64、50 个已交接回合经当前参数更新后继续，检查了现场参考与归档观测。初末 Encoder、Decoder 参数逐张量相等。扩展的六列权重由零更新至 Actor Frobenius 范数 0.0231、Critic 0.2845。

| 轮 | 动作 | Actor / Critic 更新 | 交接 / 已判定 reset | 策略结束 | 新精密成功 | KL / clip % | Critic EV 更新前 → 后 | 采集 / 更新 s | Torch 峰值预留 MiB |
|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| 1 | 4120 | 71 / 71 | 64 / 74 | 0 | 3 | .00341 / 3.03 | .00042 → .00654 | 189.65 / .39 | 3164 |
| 2 | 4096 | 64 / 64 | 0 / 0 | 0 | 1 | .00390 / 4.83 | −.01840 → .00067 | 180.74 / .31 | 3164 |
| 3 | 4096 | 64 / 64 | 0 / 0 | 0 | 1 | .00214 / .98 | −.00082 → .00044 | 182.95 / .31 | 3164 |
| 4 | 4134 | 72 / 72 | 47 / 52 | 60 时限、1 持物相对运动越界 | 1 | .00437 / 4.77 | −.00034 → .00170 | 191.32 / .37 | 3170 |
| 5 | 4108 | 69 / 69 | 17 / 23 | 3 时限 | 3 | .00331 / 3.33 | .00046 → .00754 | 182.80 / .34 | 3174 |

KL、clip fraction 按各 minibatch 实际样本数加权。第 4 轮有 14 个 reset 前奏进入下一批；五轮共 149 次尝试、128 次交接，14 个交接超出成功邻域验收范围，6 个短时夹持窗口未通过，1 个 reset IK 后稳定检查未通过。最后还有 64 个回合在采集边界 bootstrap。训练进程墙钟 965.77 s，整卡每五秒采样峰值 10,963 MiB。

| 轮 | 原始 GAE P5 / P50 / P95 | 平移 / 旋转参考达到范数上限的动作占比 | 更新时六维标准差范围 |
|---:|---|---|---|
| 1 | −.04990 / .000007 / .03906 | 27.82% / 5.44% | .049965–.050015 |
| 2 | −.02948 / .00590 / .04048 | 31.74% / 6.05% | .049952–.050040 |
| 3 | −.02861 / .00407 / .03058 | 35.30% / 6.18% | .049947–.050054 |
| 4 | −.01773 / .01200 / .04397 | 36.09% / 5.93% | .049961–.050062 |
| 5 | −.05547 / −.00549 / .02935 | 32.47% / 5.79% | .049967–.050061 |

六维误差的轴顺序为 Fixture 系 x/y/z 平移、x/y/z 旋转。每轮每轴的均值、标准差、P5/P50/P95 存于 `updates.csv` 的 `reference_mean`、`reference_std`、`reference_p05_p50_p95`。达到上限按各组三维范数 ≥1−1e−6 统计。

| 轮 | 平移参考误差 x / y / z（均值 ± 标准差） | 旋转参考误差 x / y / z（均值 ± 标准差） |
|---:|---|---|
| 1 | -0.015±0.511 / +0.020±0.416 / +0.001±0.427 | -0.020±0.346 / -0.016±0.430 / +0.002±0.266 |
| 2 | +0.044±0.506 / -0.045±0.463 / -0.065±0.424 | +0.014±0.366 / +0.006±0.437 / +0.015±0.271 |
| 3 | +0.041±0.501 / -0.088±0.469 / -0.127±0.419 | -0.007±0.361 / +0.030±0.435 / +0.011±0.265 |
| 4 | +0.011±0.485 / -0.176±0.453 / -0.160±0.421 | -0.056±0.371 / +0.053±0.429 / +0.007±0.265 |
| 5 | -0.051±0.496 / -0.079±0.454 / -0.055±0.432 | -0.066±0.361 / +0.018±0.423 / -0.000±0.264 |

**同 seed 确定性评估。** 35081–35088 在训练前后均有 7/8 交接。35088 两次均因实际横向误差 0.08338 mm 超过 0.08 mm 的交接上限而在零动作步结束。初始策略 0/8 精密成功（交接后 0/7），最终策略 7/8（交接后 7/7）。成功以原连续 0.1 s 判据计，仍继续执行至 255 步。下表的三项首次成功误差和 Plug–Socket 合力/法向载荷取自同一个物理子步。成功后对齐列表示后续仍在位置、姿态容差内且无保护失败的物理步数 / 全部后续物理步数。

| seed | 首次成功动作 | 仿真 s | 轴向 / 横向 mm | 旋转 ° | 合力 / 法向和 N | 成功后对齐步数 | 末态轴向 mm |
|---:|---:|---:|---|---:|---|---:|---:|
| 35081 | 37 | .7625 | .1540 / .0780 | .0839 | 0 / 0 | 138 / 1092 | −1.976 |
| 35082 | 21 | .4333 | .1530 / .0772 | .0606 | 0 / 0 | 150 / 1171 | −2.092 |
| 35083 | 24 | .5000 | .1536 / .0883 | .0511 | 0 / 0 | 119 / 1155 | −2.054 |
| 35084 | 35 | .7208 | .1534 / .0454 | .0735 | 0 / 0 | 179 / 1102 | −1.998 |
| 35085 | 28 | .5667 | .1540 / .0232 | .0582 | 0 / 0 | 176 / 1139 | −2.066 |
| 35086 | 35 | .7125 | .1541 / .0983 | .1379 | 0 / 0 | 95 / 1104 | −1.994 |
| 35087 | 22 | .4458 | .1537 / .1061 | .0877 | 0 / 0 | 84 / 1168 | −2.068 |
| 35088 | 交接失败 | — | — | — | — | — | — |

最终策略至首次成功的平均归一化 Z 命令在七个 seed 上为 −0.01251 至 −0.01229，物理轴向进给约 0.19–0.35 mm。成功后仍持续下探，七条轨迹到时限时均已越过目标，末态横向误差 0.470–0.574 mm、旋转误差 0.405–0.606°。七条轨迹的全程最大合力 0.192 N、最大法向载荷和 0.185 N。首次成功要求双指有效夹持；表中零载荷对应 Plug–Socket。训练前、后评估进程分别用时 393.12 和 388.13 s。

旧 `oracle-easy-v1` 有 65 个探索成功，固定 seed 精密成功从 6/8 降到 0/8。本实验相应为 9 个、0/8 到 7/8。七个成功交接的 seed 显示训练后 Actor 能主动完成短程推进，目标处稳定保持仍未达成。比较同时涉及执行链和控制状态观测，适用范围为使用仿真真值手内 pose 和实时质心的成功邻域基准。

### 精密成功终止、控制权交接与近目标纠偏

`--success-terminal` 在合法首次成功的物理子步锁存事件、结束当前命令，按该子步同步的几何状态结算差分 SDF+SAPU 和一次 Success +1，保存 terminal observation，置 terminated、清除 truncated，terminal bootstrap 为零。同子步保护失败优先。原任务的 255 动作自然时限仍单独记为 horizon，采集边界单独截断并保留 bootstrap。旧权重的默认语义为成功后继续；只有显式 `--evaluate-continuing-policy` 才能用旧权重做本节的跨语义冻结评估。每槽维持原 bounded-reference、PGS 32/16、统一 COM Jacobian、交接后的负载重力补偿和全部原保护条件。

**成功后交接。** 每次完成 RL episode 后，固定成功子步实测的 Fixture 系 TCP 位姿，关闭策略输出，原 OSC 继续执行 240 个物理步。保持阶段沿用逐子步的碰撞、载荷和持物相对运动保护，并监测双指接触；保持步不写入 RL transition 或奖励。下表误差依次为轴向 mm、横向 mm、整体旋转 °。峰值列分别取整个保持窗口各分量的最大绝对值。

| seed | 首次成功动作 / 物理子步 | terminal 误差 | 保持峰值 | 保持末态 | 左 / 右夹持载荷最小值 N |
|---:|---:|---|---|---|---|
| 35081 | 37 / 3 | 0.1540 / 0.0780 / 0.0839 | 0.1562 / 0.0787 / 0.0850 | 0.1532 / 0.0770 / 0.0832 | 2.5497 / 2.5551 |
| 35082 | 20 / 5 | 0.1535 / 0.0775 / 0.0597 | 0.1559 / 0.0785 / 0.0614 | 0.1535 / 0.0775 / 0.0591 | 2.5500 / 2.5528 |
| 35083 | 24 / 5 | 0.1536 / 0.0883 / 0.0511 | 0.1564 / 0.0908 / 0.0529 | 0.1542 / 0.0904 / 0.0508 | 2.5500 / 2.5528 |
| 35084 | 35 / 3 | 0.1533 / 0.0453 / 0.0735 | 0.1560 / 0.0459 / 0.0744 | 0.1539 / 0.0449 / 0.0728 | 2.5445 / 2.5475 |
| 35085 | 27 / 2 | 0.1547 / 0.0211 / 0.0566 | 0.1573 / 0.0233 / 0.0585 | 0.1552 / 0.0229 / 0.0571 | 2.5499 / 2.5528 |
| 35086 | 33 / 5 | 0.1542 / 0.0956 / 0.1370 | 0.1565 / 0.0973 / 0.1385 | 0.1540 / 0.0969 / 0.1366 | 2.5365 / 2.5398 |
| 35087 | 22 / 2 | 0.1536 / 0.1061 / 0.0877 | 0.1563 / 0.1084 / 0.0894 | 0.1540 / 0.1077 / 0.0874 | 2.5500 / 2.5529 |
| 35088 | reset 未交接 | — | — | — | — |

七个交接回合在 1,680 个保持物理步内始终满足容差，Plug–Socket 合力和法向载荷和的峰值均为 0 N。35088 实际横向误差 0.0924 mm，超过原 0.08 mm 交接上限。七个成功 episode 的最后一条 transition 均只发一次 +1，terminated=True、truncated=False、next_value=0。

旧 255 步轨迹按 γ=0.99 从首动作计折扣，七个成功 seed 截至首次成功所在策略步的平均回报为 0.8054，全回合为 0.7183。成功后的已执行动作平均贡献 -0.0871，七条均为负。旧归档按动作分段，新实验可在动作内部结束；逐 seed 结果见缓存 terminal_results.csv。

**近目标初态和对照。** 复用既有 1–2 mm 剩余轴向距离、随机方向侧壁就位和 0.05–0.50 N 连续五子步接触的验收。旧旋转采样三个分量各 ±0.08°，命令扰动的最大整体角度约 0.139°，低于 0.25° 成功容差。本实验沿用对称随机轴，整体扰动角取 0.35–0.50°；沿用原 CAD 检查对不可行的倾转逐级缩小，再按真实交接误差统计旋转难度。八个 seed 固定为 33081–33088。真值控制律先按实测 TCP 计算对齐目标，再从 bounded-reference 目标基座反解平移及左乘旋转命令；动作按原范围限幅。单轴对照使用固定归一化 Z 命令 −0.10 或 +0.10，其余五维为零。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
o="$root/oracle-near-goal-pgs-v1"
base="$root/oracle-easy-pgs-v1/round_05.pt"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode bounded-reference --privileged-actor --progress-reward --success-terminal)
eval_args=(--joint-ppo near-hole-parallel-evaluate --checkpoint "$base" --evaluate-continuing-policy)
python scripts/run_00015.py "${args[@]}" "${eval_args[@]}" --reset-distribution success_neighborhood --eval-seeds {35081..35088} --result-dir "$o/easy_hold"
for mode in align zero axial retreat; do
  python scripts/run_00015.py "${args[@]}" "${eval_args[@]}" --reset-distribution near_goal --oracle-control "$mode" --eval-seeds {33081..33088} --result-dir "$o/$mode"
done
python scripts/oracle_00015.py terminal-results
```

下表按八个指定 reset 尝试计端到端成功率，均值仅汇总实际交接。回报从第一个真实动作起按 γ=0.99 折扣，包含终止子步的奖励。

| 执行方式 | 交接 | 精密成功 / 尝试 | 初始轴向 / 横向 / 旋转 | 末态轴向 / 横向 / 旋转 | 折扣回报均值 | 结束原因（交接后） |
|---|---:|---:|---|---|---:|---|
| 真值纠偏 | 5/8 | 5/8 | 1.559 / 0.411 / 0.460 | 0.086 / 0.008 / 0.007 | 0.7596 | success ×5 |
| 严格零动作 | 5/8 | 0/8 | 1.561 / 0.410 / 0.464 | 1.555 / 0.428 / 0.494 | 0.0005 | horizon ×5 |
| 固定负 Z | 5/8 | 0/8 | 1.558 / 0.424 / 0.449 | -4.019 / 0.438 / 0.428 | -0.0094 | hand_socket ×5 |
| 固定正 Z | 5/8 | 0/8 | 1.561 / 0.410 / 0.464 | 18.305 / 0.392 / 0.473 | -0.1437 | horizon ×5 |
| 训练前 Actor | 5/8 | 0/8 | 1.561 / 0.410 / 0.464 | -0.706 / 0.506 / 0.430 | 0.0325 | horizon ×5 |
| 训练后 Actor | 5/8 | 0/8 | 1.561 / 0.410 / 0.464 | -1.486 / 0.470 / 0.648 | 0.0305 | horizon ×5 |

所有位置误差单位为 mm，旋转为整体测地角 °。逐 seed 的交接状态、动作、终止同步误差、峰值载荷与每个成功回合的 1 s 保持结果均归档在 `terminal_results.csv`。

| 轮 | 实采 / Actor 使用动作 | Actor / Critic 更新 | 探索成功 | 更新后 Critic EV | MSE | 预测 / 目标方差 | 采集 / 更新秒 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4105 / 4105 | 68 / 68 | 0.0 | 0.0535 | 0.00016918 | 7.4433e-06 / 0.00017686 | 211.0 / 0.66 |
| 2 | 4153 / 4153 | 71 / 71 | 1.0 | 0.0108 | 0.0025015 | 8.6475e-06 / 0.0025286 | 187.0 / 0.49 |
| 3 | 4147 / 4147 | 71 / 71 | 0.0 | 0.0439 | 0.00028097 | 2.4056e-06 / 0.00028378 | 189.4 / 0.53 |
| 4 | 4104 / 4104 | 70 / 70 | 0.0 | 0.2014 | 0.00014947 | 1.5231e-05 / 0.00015686 | 205.9 / 0.56 |
| 5 | 4097 / 4097 | 68 / 68 | 0.0 | 0.1409 | 0.00010777 | 9.7068e-06 / 0.00010652 | 191.7 / 0.48 |

前十个实际命令在 Plug 原点的横向投影包含 TCP 旋转力臂。旋转投影取在当前姿态误差反方向的分量。两列取正值表示该分量指向目标。这是对命令的诊断，表中的末态误差由同一物理时刻的真实位姿计算。

| seed | 初始 XY / 旋转 | 初始横向方向 X,Y / 旋转向量 | 训练前末态 XY / 旋转 | 训练后末态 XY / 旋转 | 训练后前十命令横向 / 旋转纠偏分量 | 训练后 Z 命令 | 训练后结果、动作数 / 首次成功时刻 |
|---:|---|---|---|---|---|---:|---|
| 33081 | 0.464 / 0.514 | -0.14, 0.44 / 0.13, -0.41, -0.28 | 0.460 / 0.640 | 0.271 / 0.883 | 0.00300 / 0.00290 | -0.0180 | horizon, 255 / — |
| 33083 | 0.490 / 0.386 | -0.35, -0.34 / 0.13, 0.11, 0.35 | 0.574 / 0.503 | 0.574 / 0.684 | -0.00607 / -0.00096 | -0.0185 | horizon, 255 / — |
| 33086 | 0.328 / 0.533 | 0.28, -0.17 / 0.33, 0.42, -0.00 | 0.432 / 0.664 | 0.572 / 0.614 | 0.00172 / -0.00074 | -0.0185 | horizon, 255 / — |
| 33087 | 0.374 / 0.452 | -0.16, -0.34 / 0.35, -0.10, 0.26 | 0.531 / 0.191 | 0.504 / 0.469 | -0.00596 / 0.00156 | -0.0185 | horizon, 255 / — |
| 33088 | 0.395 / 0.433 | -0.06, -0.39 / 0.22, -0.29, 0.24 | 0.534 / 0.150 | 0.428 / 0.589 | -0.00512 / 0.00216 | -0.0185 | horizon, 255 / — |

五轮真实训练共 20,606 个动作，Actor 与 Critic 各更新 348 次，全部实际动作均通过当前行为策略概率重放。最大 log-prob 绝对误差 1.91×10⁻⁶。独立 λ-return、GAE 标准化和 clipped surrogate 数值核对通过。63 个自然结束的片段（含成功与时限）末值均为零，294 个外部批次边界使用边界观测的真实 Critic bootstrap。冻结的 Encoder、Decoder 在最终权重中与初始权重逐参数完全相同。训练墙钟 1,023.74 s。初始策略、探索方差和冻结感知继承成功邻域第 5 轮，Critic 随机重建，两套 Adam 的初始状态为空。最大 minibatch KL 为 0.01463，加权平均 KL 0.00601，clip fraction 7.97%，没有触发停更。

156 次 reset 中 126 次交接，30 次未交接（14 次就位后的接触或位姿不合格、11 次 IK 后抓持漂移或速度、5 次短抓持窗口不合格）。训练结束时 62 个回合已到时限，1 个精密成功，另有 63 个已交接回合尚未结束。唯一探索成功来自第 2 轮的 seed 80025，第 129 个动作（2.679 s）触发；同刻轴向 −0.1000 mm、横向 0.0828 mm、旋转 0.2081°，Plug–Socket 合力 0 N。

Critic 更新后 EV 范围为 0.0108–0.2014。第 2 轮仅 7 个动作前观测已有非零连续对齐计数，其平均 λ-return 为 0.8213，同轮其余 4,146 个样本均值 0.0224。其余四轮没有这类动作前样本。按动作前 SAPU 得分的中位数分组，低分/高分组的平均 λ-return 在第 2 轮为 0.0234/0.0241，第 5 轮为 0.0252/0.0220。这是同批关联；单次成功、计数与真实几何的相关性限制了对 Critic 输入缺失的归因。

训练前后八个固定验证 seed 均有五次真实交接。33082 的 reset IK 后抓持漂移或速度超标，33084 的短抓持窗口不合格，33085 实际剩余深度 0.967 mm，低于 1 mm 下界。这三次继续计入全部尝试。真值纠偏控制在 54–72 个动作内成功，五个成功回合的 1 s 固定 TCP 保持均持续满足容差。零动作和退离均超时，固定负 Z 推进最终五次触发手部与 Socket 接触保护。相同 seed 的各分支重新进行了物理 reset，配对采用真实交接记录。

Actor 的五个合法回合在训练前后均跑满 255 步。训练后平均轴向净推进从 2.267 增至 3.047 mm，平均末态超过目标 1.486 mm；五个方向前十动作的平均 Z 命令都位于 −0.0185 至 −0.0180。五个 seed 中横向命令平均投影有三个背离目标，旋转投影有两个背离目标。训练前合力/法向载荷和的全组峰值为 0.710/0.574 N，训练后为 0.497/0.391 N，均未引发载荷保护。两次评估耗时 303.17 / 297.19 s。Actor 在本近目标固定集合没有触发成功，因而没有 Actor 成功后的保持窗口。训练 126 个交接回合中有 122 个在横向和角度两项均超出成功容差。实测结果支持任务可解和轴向推进，五轮 PPO 尚未获得可重复的横向与整体姿态纠偏能力。

下列命令复用上文的 `o`、`args` 以及同一组近目标 seed。在物理保持、任务可解性和折扣回报验收通过后，执行一次初始化；中断恢复从本实验已有的 joint.pt 接续。

```bash
python scripts/oracle_00015.py init-near-goal-pgs
ev=(--joint-ppo near-hole-parallel-evaluate --reset-distribution near_goal --eval-seeds {33081..33088})
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$o/round_00.pt" --result-dir "$o/before"
python scripts/run_00015.py "${args[@]}" --reset-distribution near_goal --joint-ppo near-hole-parallel-train --train-dir "$o" --resume --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$o/round_05.pt" --result-dir "$o/after"
python scripts/oracle_00015.py terminal-results
```

### 真值 pose 的中间纠偏课程（oracle-bridge-pgs-v1）

本实验使用 success-terminal、PGS 32/16、COM→TCP Jacobian、原 OSC/负载补偿和 bounded-reference。Actor 及其可学习 log-std 与冻结的 Encoder、Decoder 均继承 `oracle-easy-pgs-v1/round_05.pt`，Critic 随机初始化，两套 Adam 从空状态开始。Actor 和 Critic 学习率分别为 3e-5 和 3e-4；行为采样、网络输入归一化和差分 SDF+SAPU 及两个首次事件均沿用前一基准。

**真实状态上的 CAD 方向性。** 在旧 near_goal 的 align、before、after 各五条合法轨迹上，分别取包含两端的 11 个等间隔帧。按该帧的真实装配误差，仅改变一个方向：轴向和横向各取 ±0.020 mm，旋转沿整体误差轴在 F 系左乘 ±0.030°、固定 Plug 原点。某维误差小于该维扰动时跳过该项。两侧从同一归档的动作前 SAPU 得分分叉；末帧取最后一次结算的几何分。下表为 0.01 倍 SAPU 后得分，括号为 P10 / P50 / P90。此分析不生成物理 transition。

| 方向 | 纠偏优于反向 | 朝目标的增量 | 背离目标的增量 | 纠偏减反向 |
|---|---:|---|---|---|
| 轴向 | 165/165 | 0.00080 / 0.00099 / 0.00309 | −0.00332 / −0.00100 / −0.00080 | 0.00160 / 0.00199 / 0.00671 |
| 横向 | 146/146 | 0.00174 / 0.00299 / 0.00742 | −0.01993 / −0.00605 / −0.00185 | 0.00364 / 0.00977 / 0.02718 |
| 旋转 | 89/135 | −0.00169 / 0.00041 / 0.00185 | −0.00211 / −0.00048 / 0.00162 | −0.00336 / 0.00083 / 0.00405 |

反事实位姿的最深采样穿透 0.0456 mm，全部走低穿透分支。SAPU 权重使横向配对差的中位数从原始几何的 0.00543 变为 0.00977，三个方向的配对排序均未翻转。旋转方向 46/135 次反向更高；这些状态中的误差通常同时包含平移与旋转。相邻帧相关，统计按探针计数。

**固定分布。** 每次 reset 用独立于抓持的随机流按 20/30/30/20% 抽取成功邻域、横向、旋转、联合四类。原成功邻域使用原采样及原交接界限。另三类的采样轴向剩余距离 0.35–0.65 mm；横向需纠偏时半径 0.19–0.23 mm，其余在 0.06 mm 圆盘内；旋转需纠偏时整体角 0.30–0.38°，其余 0–0.06°。横向方位和旋转轴对称。固定随机 CAD 预筛每类 128 个组合，其最小顶点净空依次为 0.411、0.243、0.324、0.146 mm。每个实际样本再做原 CAD 检查和物理稳定。新三类实际交接范围为轴向 0.30–0.70 mm、横向不超过 0.29 mm、旋转不超过 0.46°；用实际 XY 范数 0.15 mm 和测地角 0.25° 划分类别，拒绝实际类别与请求类别不符的 reset。保留双指接触与原保护条件，已捕获初态消耗 Capture。新分布无主动侧壁预压。

验证 seed 在物理运行前按类别固定为成功邻域 36081、36086；横向 36082、36083；旋转 36085、36087；联合 36084、36090。选取规则为从 36081 起依序取各分组流的前两个编号，未查询其物理结果。侧壁迁移沿用 33081–33088。

在项目根目录激活 pose2insert 后运行；固定方向对照为归一化 Z=−0.10。
```bash
o="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-pgs-v1"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode bounded-reference --progress-reward --privileged-actor --success-terminal)
ev=(--joint-ppo near-hole-parallel-evaluate --reset-distribution bridge --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090)
python scripts/oracle_00015.py bridge-geometry
python scripts/oracle_00015.py init-bridge
for mode in align axial; do
  python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$o/round_00.pt" --oracle-control "$mode" --result-dir "$o/$mode"
done
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$o/round_00.pt" --result-dir "$o/before"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train --reset-distribution bridge --train-dir "$o" --resume --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$o/round_05.pt" --result-dir "$o/after"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-evaluate --reset-distribution near_goal --eval-seeds {33081..33088} --checkpoint "$o/round_05.pt" --result-dir "$o/transfer"
python scripts/oracle_00015.py bridge-results
```

| 评估 | 合法交接 / 尝试 | 精密成功 / 尝试 | 合法回合末态 XY / 旋转 | 平均轴向净推进 | 平均折扣回报 |
|---|---:|---:|---:|---:|---:|
| 真值纠偏 | 7/8 | 7/8 | 0.028 mm / 0.038° | 0.362 mm | 0.9924 |
| 固定负 Z | 7/8 | 1/8 | 0.139 mm / 0.209° | 4.008 mm | 0.0419 |
| 训练前 Actor | 7/8 | 2/8 | 0.432 mm / 0.432° | 1.771 mm | 0.2162 |
| 训练后 Actor | 7/8 | 0/8 | 0.512 mm / 0.604° | 0.153 mm | -0.0342 |
| 训练后侧壁迁移 | 5/8 | 0/8 | 0.425 mm / 0.538° | 0.086 mm | 0.0034 |

| seed / 类别 | 交接 XY / 旋转 | 训练前末态 XY / 旋转 | 训练后末态 XY / 旋转 | 训练后前十命令 XY / 旋转向内分量 | 训练后平均 Z 命令 | 结局 / 动作 |
|---|---|---|---|---|---:|---|
| 36081 / 成功邻域 | 未交接 | — | — | — | — | reset 失败 |
| 36086 / 成功邻域 | 0.011 / 0.037 | 0.052 / 0.064 | 0.529 / 0.600 | -0.00084 / -0.00044 | -0.0004 | horizon / 255 |
| 36082 / 横向 | 0.206 / 0.026 | 0.567 / 0.417 | 0.525 / 0.608 | -0.00260 / -0.00152 | -0.0009 | horizon / 255 |
| 36083 / 横向 | 0.220 / 0.029 | 0.564 / 0.395 | 0.537 / 0.359 | -0.00040 / -0.00092 | -0.0009 | horizon / 255 |
| 36085 / 旋转 | 0.058 / 0.364 | 0.587 / 0.661 | 0.491 / 0.740 | 0.00176 / -0.00165 | -0.0009 | horizon / 255 |
| 36087 / 旋转 | 0.062 / 0.337 | 0.576 / 0.645 | 0.442 / 0.724 | -0.00061 / -0.00100 | -0.0009 | horizon / 255 |
| 36084 / 联合 | 0.209 / 0.366 | 0.564 / 0.597 | 0.524 / 0.914 | -0.00224 / -0.00165 | -0.0009 | horizon / 255 |
| 36090 / 联合 | 0.172 / 0.289 | 0.111 / 0.243 | 0.538 / 0.279 | 0.00123 / 0.00155 | -0.0007 | horizon / 255 |

before：各 seed 首十步命令分量范围，平移 / 旋转（归一化） [0.0003, -0.0019, -0.0125, -0.0024, 0.0016, -0.0028] 至 [0.0007, -0.0018, -0.0123, -0.0024, 0.0019, -0.0026]。

after：各 seed 首十步命令分量范围，平移 / 旋转（归一化） [0.0013, -0.0015, -0.0009, -0.0026, 0.0005, -0.0036] 至 [0.0022, -0.0014, -0.0004, -0.0022, 0.0011, -0.0031]。

transfer：各 seed 首十步命令分量范围，平移 / 旋转（归一化） [0.0013, -0.0015, -0.0009, -0.0026, 0.0005, -0.0036] 至 [0.0022, -0.0014, -0.0004, -0.0022, 0.0011, -0.0031]。

| 轮 | 实采 / 使用 | Actor / Critic 更新 | 探索成功 | EV | 全批最大 log-prob 误差 | 采集 / 更新 s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4131 / 4131 | 71 / 71 | 3 | 0.0008 | 1.9e-06 | 193.9 / 0.67 |
| 2 | 4096 / 4096 | 64 / 64 | 0 | 0.0139 | 1.9e-06 | 186.7 / 0.47 |
| 3 | 4096 / 4096 | 64 / 64 | 0 | 0.0098 | 1.9e-06 | 185.0 / 0.46 |
| 4 | 4141 / 4141 | 73 / 73 | 0 | 0.0305 | 1.9e-06 | 192.0 / 0.60 |
| 5 | 4133 / 4133 | 71 / 71 | 0 | 0.0199 | 1.9e-06 | 185.1 / 0.51 |

| 实际类别 | 尝试 / 已交接 | 动作 | 完成 / 未完成 | 精密成功 | 完成回合初始→末态 XY mm / 旋转 ° | 几何差分 / Capture / Success | 原始 GAE 均值 / SD | 向内命令比例 XY / 旋转 | 各轮更新后 EV 范围 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| 成功邻域 | 28 / 23 | 2994 | 8 / 15 | 0 | 0.036→0.471 / 0.030→0.654 | -2.727 / 0 / 0 | -0.0104 / 0.0193 | 28.5% / 34.9% | -0.009–0.055 |
| 横向 | 39 / 39 | 5733 | 20 / 19 | 3 | 0.205→0.351 / 0.045→0.669 | -1.840 / 0 / 3 | 0.0001 / 0.0714 | 38.9% / 28.5% | -0.002–0.039 |
| 旋转 | 43 / 42 | 7107 | 23 / 19 | 0 | 0.043→0.463 / 0.353→0.791 | -3.277 / 0 / 0 | -0.0083 / 0.0195 | 33.0% / 29.2% | -0.004–0.035 |
| 联合 | 29 / 27 | 4763 | 16 / 11 | 0 | 0.217→0.413 / 0.331→0.863 | -1.264 / 0 / 0 | -0.0056 / 0.0206 | 29.8% / 45.6% | 0.005–0.036 |

训练结局：{'success': 3, 'horizon': 64}。

五轮训练墙钟 982.87 s，共 20,597 个真实动作，Actor 和 Critic 各更新 343 次。全部动作参与更新，最大 minibatch KL 0.00921，全批 log-prob 重放最大绝对误差 1.91×10⁻⁶。首批 GAE、return 和 PPO clipped loss 独立核对通过；共核对 67 个回合终点及 315 个需要 bootstrap 的外部截断片段。最终 Encoder 和 Decoder 与初始权重逐参数相等。训练用 80001 起的独立 seed 流。139 次 reset 尝试中 131 次交接，8 次拒绝（5.8%）：短抓持窗口 4 次、交接幅度越界 2 次、IK 后漂移或速度 1 次、实际类别不符 1 次。表中的未完成数是最后一次采集边界仍在运行的已交接回合；初末误差基于同一已完成回合配对。GAE 汇总使用标准化前的 return − old value。训练命令投影从实发动作的行为分布取 tanh(mean)，按动作前误差方向投影，横向计入 TCP 旋转力臂；评估投影用真实确定性命令，单位分别为 mm 和 °。

训练中的三次成功全部发生于第 1 轮横向组（80011、80036、80060，分别第 25、25、55 动作）。每千动作首次成功数为 0.146，旧侧壁专用训练为 0.049（1/20,606），原成功邻域基准为 0.438（9/20,554）。这些数比较的是不同 reset 分布和相应回合协议下的实际探索密度。八个 bridge 验证 seed 中，36081 的首帧 XY 误差约 0.083 mm，超过原成功邻域的 0.08 mm 上限。冻结 Actor 在 36086 和 36090 成功；训练后七个交接回合均超时。训练前评估归档并核对完成后，Kit 在释放框架时卡住，结束了该进程；所有八个 seed 的结果均已保存。

训练后首十步的负 Z 输出明显减小。需横向纠偏的四条验证轨迹中只有一条首十步命令的平均横向分量朝向目标；需旋转纠偏的四条也只有一条旋转分量朝向目标。36082 和 36083 的初始 X 误差分别为 +0.077 和 −0.169 mm，但二者首十步平均归一化 X 命令均约 +0.0022。联合组 36084 和 36090 的初始旋转误差向量约为 (−0.062,+0.176,−0.315)° 和 (+0.040,−0.204,+0.201)°，策略三个旋转分量都保持相同符号。真值显式控制律在七次合法交接中均达到成功，首次成功在第 11–23 个动作；固定负 Z 控制仅在成功邻域交接样本上成功，其余六条均触发 hand_socket。各验证回合中途的正负误差及原始六维命令可由 eval_*.npz 复算。

迁移到原近目标侧壁集合后，33082、33084、33085 仍未交接，其余五个全部到时限，精密成功 0/8（交接后 0/5）。平均轴向推进仅 0.086 mm，末态横向 0.425 mm、旋转 0.538°；同组原冻结 Actor 的归档结果为 0/8、推进 2.267 mm。最终 bridge 评估耗时 392.16 s，侧壁迁移 300.15 s。结果与可续训权重分别在配置目录的 `terminal_results.csv`、`updates.csv`、`round_05.pt`。本轮在第五轮停止。较小的中间误差提高了相对侧壁训练的采样成功密度，但确定性推进减弱，未观察到可靠的随方向纠偏或侧壁成功。Critic EV 较低，旋转局部得分排序也比平移弱；本实验无法独立判定输入归一化、探索与信用分配各自的影响。

## Bridge Actor 的显式几何误差尺度

两个 Actor 都使用冻结的 30 帧触觉 Encoder、同刻真实手内 pose 和动作前的六维有界控制参考误差。175 维输入的零基列 149–151 是目标 TCP 减实测 TCP 的 F 系平移，列 152–155 是相应的规范化 wxyz 误差四元数。Plug 原点相对目标的平移还受到 TCP 旋转力臂的影响。旧模式 `legacy` 将平移除以 0.03 m。候选 `precision` 将平移除以 0.001 m，只将四元数 xyz 除以 sin(0.5°)。从原 bridge 初始权重出发，将第一层同列除以相应的放大倍数，保留偏置、log-std 和其余参数。缺少 `actor_observation_profile` 字段的历史权重按 legacy 加载。

在原 align、before、after 的 128、1,331、1,785 个动作前状态上复算完整因果输入。转换前后 mean 和 tanh(mean) 最大绝对差均为 2.80×10⁻⁹ 以内，标准差差为零，log-prob 最大差 9.54×10⁻⁷。before、after 使用归档的压缩前动作；显式控制律没有行为概率，在 align 上对两模型使用同一压缩前探针动作。第 5 轮 Actor 在 before 状态上，显式平移和旋转误差组对第一层的去均值贡献范数分别为 0.0156 和 0.00157，对六维确定性动作的局部 Jacobian Frobenius 范数均值分别为 0.000160、0.000133。固定其余输入，将显式平移误差设成该组样本均值，Z 动作的 RMS 改变量为 0.00000227。这是旧策略对单个输入组的局部响应；当前 TCP、目标 TCP 和手内 pose 还携带相关信息。逐组分位数、各输入列、输出灵敏度与带力臂的正负误差响应保存在诊断目录的 CSV 中。

教师轨迹从 110001 起按现有 seed→课程类别映射分别选前八次尝试，每类前六个 seed 训练、后两个留出。划分先于采集，保留交接失败。监督目标是有界参考反解后经实际执行链下发的命令，使用动作前 RGB、原 low、因果 z、实测参考误差和真值手内 pose。两个诊断 Actor 从相同输出函数出发，各使用空 Adam、学习率 3e−4、同一 500×64 索引表及六维确定性动作 MSE。闭环评估由冻结 Actor 单独驱动。方向统计使用包含有界历史参考和旋转力臂的目标位移，物理成功采用原精密判据。

复现命令在项目根目录的 pose2insert 环境中运行。结果分别保存在 `actor-scale-diagnostic-v1/teacher`、`legacy_fit`、`precision_fit` 和两份 `*_eval` 目录。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
base="$root/oracle-bridge-pgs-v1"
out="$root/actor-scale-diagnostic-v1"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode bounded-reference --progress-reward --privileged-actor --reset-distribution bridge --success-terminal)
ev=(--joint-ppo near-hole-parallel-evaluate)
seeds=(36081 36086 36082 36083 36085 36087 36084 36090)
python scripts/actor_scale_00015.py inputs
read -ra teacher <<< "$(python scripts/actor_scale_00015.py seeds)"
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$base/round_00.pt" --eval-seeds "${teacher[@]}" --result-dir "$out/teacher" --oracle-control align
python scripts/actor_scale_00015.py fit
for profile in legacy precision; do
  python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$out/${profile}_fit/actor.pt" --eval-seeds "${seeds[@]}" --result-dir "$out/${profile}_eval"
done
python scripts/actor_scale_00015.py results
```

监督数据共 32 次尝试，其中 110007 未通过原成功邻域的交接验收。23 个训练回合提供 430 个真实动作，8 个独立留出回合提供 155 个。下表为与实际执行教师命令的归一化六轴 RMSE。

| 输入 / 划分 | X | Y | Z | Rx | Ry | Rz |
|---|---:|---:|---:|---:|---:|---:|
| 原尺度 / 训练 | .02045 | .01780 | .02120 | .02368 | .02533 | .01980 |
| 精密尺度 / 训练 | .00881 | .01542 | .02118 | .01990 | .01152 | .01497 |
| 原尺度 / 留出 | .02470 | .01695 | .02090 | .01307 | .02177 | .03228 |
| 精密尺度 / 留出 | .01414 | .01563 | .02090 | .01179 | .01517 | .02992 |

留出集总 RMSE 由 0.02244 降至 0.01891，逐回合有 6/8 个改善。仅统计动作前超过对应容差的状态，横向向内比例由 12/15 升到 14/15，旋转均为 24/24。正负误差下仍有分量偏差。例如初始到终止间所有留出状态按 X 误差负/正分组，显式控制律产生的平均横向目标 X 位移为 +0.0044/−0.0223 mm，精密尺度 Actor 为 +0.0082/−0.0094 mm。负 Ry 误差组的平均目标旋转分量为 −0.0015°，教师为 +0.0005°。正确的二维或三维总方向允许个别轴响应偏弱或反向。

| 冻结物理评估 | 36081 | 36086 | 36082 | 36083 | 36085 | 36087 | 36084 | 36090 | 成功 / 尝试 |
|---|---|---|---|---|---|---|---|---|---:|
| 类别 | 邻域 | 邻域 | 横向 | 横向 | 旋转 | 旋转 | 联合 | 联合 | |
| 监督原尺度 | 交接失败 | 成功 15 | 手部碰撞 212 | 手部碰撞 208 | 手部碰撞 196 | 成功 31 | 手部碰撞 200 | 手部碰撞 196 | 2/8 |
| 监督精密尺度 | 交接失败 | 成功 15 | 手部碰撞 209 | 手部碰撞 204 | 成功 17 | 成功 20 | 手部碰撞 197 | 手部碰撞 196 | 3/8 |

表内数字为到终止的实际动作数。两个监督 Actor 在训练集外的旋转组表现不同，但都未能处理四个横向或联合回合。为检验这种输入改动能否通过强化学习利用，纯 PPO 单独从原 bridge 第 0 轮转换；初始 Encoder、Decoder、Critic、Actor 的 log-std 和其余 Actor 参数完全一致，两套 Adam 均为空。

纯 PPO 使用相同的 64 槽、80001 起的训练随机流、探索标准差、每批约 4096 动作、单 epoch 和原 KL 停更规则。执行转换会保留第 0 轮 Critic 的逐项权重及两套空 Adam。以下命令依赖上面的 shell 变量。

```bash
s="$root/oracle-bridge-scaled-v1"
python scripts/actor_scale_00015.py init-ppo
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$s/round_00.pt" --eval-seeds "${seeds[@]}" --result-dir "$s/before"
python scripts/run_00015.py "${args[@]}" --joint-ppo near-hole-parallel-train --train-dir "$s" --resume --num-envs 64 --rollouts 5 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${args[@]}" "${ev[@]}" --checkpoint "$s/round_05.pt" --eval-seeds "${seeds[@]}" --result-dir "$s/after"
python scripts/actor_scale_00015.py results
```

在由监督 Actor 真实访问、最终发生手部碰撞的回合中，按归档状态离线反解同刻显式纠偏命令。精密尺度的四个失败回合，前 10 步、第 11–50 步及其后命令的总 RMSE 分别为 0.0625、0.0681、0.1051，原尺度五个失败回合分别为 0.0862、0.0925、0.1240。两组失败子集不同。这说明拟合误差在前十步就已存在，随后在自主访问的状态上加大。原教师验证轨迹上，同法重建命令与实际下发值的最大分量差为 0.000041；监督目标始终取实际下发值。

原 bridge 第 5 轮 Actor 在 before 的 1,331 个动作前状态上的分组诊断。前五列统计组内全部标量，后三列先逐样本求范数再取均值。第一层贡献为无偏置的组乘积，梯度为六维确定性动作对该组输入的局部 Jacobian。分组内部的非零常量会影响分位数和原始线性贡献。

| 输入组 | 均值 | SD | P5 | P50 | P95 | 输入范数 | 第一层贡献范数 | 动作梯度范数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| z | -4.004e-05 | 1.012 | -1.737 | 0.01979 | 1.514 | 11.45 | 7.691 | 0.0008326 |
| q | -0.01466 | 0.3401 | -0.663 | -5.322e-05 | 0.5323 | 0.9005 | 0.6336 | 0.0001882 |
| tcp | 0.2153 | 0.3751 | -0.003203 | 0.001718 | 1 | 1.144 | 0.8423 | 0.0003845 |
| goal | 0.137 | 0.4116 | -0.003372 | 0.0005854 | 1 | 1.148 | 0.8184 | 0.0002687 |
| error_p | 0.008116 | 0.01836 | -0.01126 | 0.004627 | 0.0519 | 0.02978 | 0.02128 | 0.0001601 |
| error_q | 0.2505 | 0.4327 | -0.002943 | 0.001683 | 1 | 1 | 0.7097 | 0.0001327 |
| previous_action | -0.002808 | 0.004578 | -0.01251 | -0.001813 | 0.001735 | 0.01312 | 0.009621 | 0.0001568 |
| inhand | 0.02344 | 0.4331 | -1 | -0.0003577 | 0.5646 | 1.148 | 0.7995 | 0.0002483 |
| reference | -0.1082 | 0.2069 | -0.5152 | -0.03292 | 0.04391 | 0.4256 | 0.009021 | 2.805e-05 |

| 纯 PPO 轮次 | 实采 / Actor 使用 | Actor / Critic 更新 | 探索成功 | Critic EV | 原始 GAE 标准差 |
|---|---:|---:|---:|---:|---:|
| 1 | 4131 / 4131 | 71 / 71 | 3 | .00086 | .08441 |
| 2 | 4096 / 4096 | 64 / 64 | 0 | .01113 | .01959 |
| 3 | 4096 / 4096 | 64 / 64 | 0 | .01259 | .01388 |
| 4 | 4141 / 4141 | 73 / 73 | 0 | .02643 | .01358 |
| 5 | 4122 / 4122 | 71 / 71 | 2 | .0022 | .06852 |

64 环境训练共 981.81 s、20,586 动作、两个优化器各更新 343 次。全批概率重放最大绝对误差 1.91×10⁻⁶，首批 GAE、return、clipped loss 复核通过；69 个完成回合（5 成功、64 到时限）与 314 个截断片段分别核对 bootstrap。最大 minibatch KL 为 .01157，未触发停更；冻结的 Encoder 和 Decoder 起止逐参数相同。旧尺度五轮有三次随机成功，来自首轮相同的横向 seed；新尺度第 5 轮多了横向 80119（14 动作）和旋转 80177（50 动作）。工作权重与旧实验保留。

精密尺度纯 PPO 确定性评估从 2/8 降至 0/8。训练前复现 36086（24 动作）和 36090（32 动作）成功。训练前后 36081 均未交接。训练后 7 个合法回合全部在第 255 动作到时限；平均末态横向 0.447 mm、姿态 0.489°，而成功容差分别为 0.15 mm、0.25°。训练后旋转组 36085、36087 的首十步目标旋转分量全部朝误差增大方向，末态分别达 0.698° 和 0.627°。首十步按回合平均的 Z 命令由 −0.01248 减至 −0.00136。确定性前后评估耗时 317.15 s、393.15 s。初始与最终纯 PPO 权重分别为 `oracle-bridge-scaled-v1/round_00.pt` 和 `round_05.pt`。

放大误差对教师动作拟合有实际作用，尤其是部分旋转状态，但固定预算下两组监督 Actor 都未可靠复现横向闭环纠偏。PPO 的少量额外采样成功也没有保留为可靠的确定性行为。稀少的成功经验和接近零的价值解释方差支持继续区分探索覆盖与信用分配；本次没有分别操纵两者，也没有排除自主轨迹上的纠偏拟合误差。

## Bridge 纯 PPO 的探索和装配位姿进展

A（`oracle-bridge-explore-v1`）与 B（`oracle-bridge-pose-progress-v1`）均从 `oracle-bridge-scaled-v1/round_00.pt` 初始化。同一份 precision Actor 均值网络、Critic、冻结 Encoder/Decoder、空 Adam 和每槽随机状态，仅把可学习的六维初始标准差从 0.05 改为 0.15。A 使用历史差分 SDF+SAPU 及两个一次性事件。B 增加三项真实装配误差进展。在 CAD 目标系计算 Plug 原点的绝对轴向误差、横向范数和整体旋转测地角，分别除以 0.20 mm、0.15 mm 和 0.25°，各取单位转折点的 Huber 代价。每项发放 `0.1 × (动作前代价 − 动作后代价)`。动作前或后任一端的 1000 点 SAPU 穿透超过 1 mm 时，三项均为零，同时记住实际动作后状态。零基线、跨回合补发均会破坏这项记账。实际首次交接初始化每槽缓存，跨 rollout 延续；成功步结算到实际终止子步。`--reward-profile` 在训练及评估时与权重的配置核对，历史权重缺省 `sdf-progress`。物理控制、成功终止、约束以及 Actor/Critic 的观测保持原定义。

**离线验收。** 9,546 个真实动作来自既有 bridge 与 near-goal 归档。三个额外单步分量的均值 / 标准差依次为 −0.00572 / 0.01486、−0.000224 / 0.00543、−0.000092 / 0.00810。归档无超过 1 mm 的端点；进入、持续、退出和随后恢复计奖的边界用构造的边序列核对。已有 CAD 对称扰动的正确排序（轴向 / 横向 / 旋转）从 165/165、146/146、89/135 变为 165/165、146/146、135/135；旋转向内减向外的分差中位数从 0.000834 增至 0.02463。局部几何扰动未进入训练。下表为合法交接回合平均的真实折扣回报，γ=0.99；原始逐 seed 回报保存在 B 的 `offline_returns.csv`。

| 归档任务 | 策略 | 实际交接 | 原奖励 | 加入位姿进展 |
|---|---|---:|---:|---:|
| bridge | 真值纠偏 | 7 | 0.9924 | 1.2332 |
| bridge | 固定下探 | 7 | 0.0419 | −0.9726 |
| near-goal | 真值纠偏 | 5 | 0.7596 | 1.5838 |
| near-goal | 零动作 | 5 | 0.0005 | −0.0137 |
| near-goal | 固定下探 | 5 | −0.0094 | −0.4864 |
| near-goal | 退离 | 5 | −0.1437 | −3.1208 |

两个分支分别训练 10 轮，每轮约 4096 个动作、64 槽、单 epoch，第 5、10 轮保留可恢复权重。复现使用训练机 pose2insert 环境和现有官方资产缓存。为避免覆盖历史数据，初始化只允许写入尚无权重的分支目录。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
args=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" --execution-mode bounded-reference --progress-reward --privileged-actor --success-terminal)
seeds=(36081 36086 36082 36083 36085 36087 36084 36090)
python scripts/bridge_exploration.py init
python scripts/bridge_exploration.py offline
for branch in explore pose-progress; do
  o="$root/oracle-bridge-${branch}-v1"
  profile=sdf-progress
  if [[ $branch == pose-progress ]]; then profile=pose-progress; fi
  python scripts/run_00015.py "${args[@]}" --reward-profile "$profile" --reset-distribution bridge --joint-ppo near-hole-parallel-train --train-dir "$o" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
done
for round in 05 10; do
  for branch in explore pose-progress; do
    o="$root/oracle-bridge-${branch}-v1"
    profile=sdf-progress
    if [[ $branch == pose-progress ]]; then profile=pose-progress; fi
    python scripts/run_00015.py "${args[@]}" --reward-profile "$profile" --reset-distribution bridge --joint-ppo near-hole-parallel-evaluate --checkpoint "$o/round_$round.pt" --eval-seeds "${seeds[@]}" --result-dir "$o/eval$round"
  done
done
python scripts/bridge_exploration.py results
```


**训练与确定性评估结果。** A 用 37 分 13 秒完成 41,247 个动作，Actor 和 Critic 各 708 次优化；B 用 42 分 13 秒完成 41,382 个动作，两个优化器各 716 次。所有动作参与更新。A 首次运行在首轮更新后的新统计代码处中断，修正已经释放的 checkpoint 引用后从同一初始状态重跑；中断尝试另外消耗 4,146 动作、231.71 秒，权重和数据未进入最终训练。每轮全批概率重放最大绝对误差 A 为 1.91×10⁻⁶，B 为 9.54×10⁻⁷。两分支首批 GAE、return、截断与真终止检查通过，起止 Encoder/Decoder 逐参数相等。

| 轮 | A 动作 / 成功 | B 动作 / 成功 | A / B Critic EV | A / B 最大 minibatch KL |
|---:|---:|---:|---:|---:|
| 1 | 4146 / 1 | 4146 / 1 | 0.021 / 0.012 | 0.0025 / 0.0041 |
| 2 | 4103 / 1 | 4145 / 0 | 0.001 / 0.022 | 0.0011 / 0.0036 |
| 3 | 4148 / 0 | 4151 / 0 | 0.011 / 0.017 | 0.0038 / 0.0038 |
| 4 | 4112 / 0 | 4130 / 0 | 0.023 / 0.023 | 0.0016 / 0.0129 |
| 5 | 4114 / 2 | 4154 / 0 | 0.006 / 0.029 | 0.0034 / 0.0090 |
| 6 | 4099 / 0 | 4124 / 0 | 0.013 / 0.037 | 0.0030 / 0.0035 |
| 7 | 4124 / 1 | 4131 / 0 | 0.002 / 0.076 | 0.0012 / 0.0122 |
| 8 | 4125 / 0 | 4121 / 1 | 0.006 / 0.143 | 0.0030 / 0.0143 |
| 9 | 4148 / 3 | 4133 / 0 | 0.001 / 0.174 | 0.0002 / 0.0102 |
| 10 | 4128 / 0 | 4147 / 0 | 0.010 / 0.116 | 0.0022 / 0.0094 |

| 分支 / 类别 | 合法交接 | 动作 | 完成回合 | Success | 每千动作成功 | mean 向内 XY / 旋转 | 采样命令向内 XY / 旋转 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A / success_neighborhood | 39 | 7464 | 25 | 2 | 0.268 | 36.1% / 46.6% | 43.2% / 48.1% |
| A / lateral | 64 | 12607 | 46 | 5 | 0.397 | 38.4% / 47.6% | 45.6% / 49.0% |
| A / rotation | 58 | 11568 | 43 | 1 | 0.086 | 38.4% / 49.4% | 45.6% / 50.1% |
| A / combined | 48 | 9608 | 31 | 0 | 0.000 | 36.7% / 49.8% | 44.5% / 49.8% |
| B / success_neighborhood | 38 | 7940 | 25 | 1 | 0.126 | 39.1% / 48.4% | 45.3% / 49.6% |
| B / lateral | 63 | 12554 | 43 | 1 | 0.080 | 39.6% / 48.3% | 45.4% / 49.6% |
| B / rotation | 56 | 11554 | 41 | 0 | 0.000 | 39.7% / 49.9% | 46.0% / 50.1% |
| B / combined | 46 | 9334 | 30 | 0 | 0.000 | 39.8% / 51.0% | 46.2% / 50.8% |

“向内”按同一动作前状态，含有界历史参考以及旋转力臂的目标增量与 Plug 误差方向的投影计算。A 有 119 个到时限、18 个持物相对运动越界、8 个成功；B 分别为 113、24、2。安全终止占已结束回合的 12.4% 和 17.3%。十轮按样本加权的平移 / 旋转参考限幅比例分别为 A 85.0% / 63.7%，B 85.0% / 63.6%；最终六维探索标准差均在 0.1497–0.1502。未触发 KL 停更。最后一轮 Critic 的 MSE、预测方差、目标方差分别为 A（0.000687、0.00000643、0.000694），B（0.02452、0.00263、0.02440）；两者目标的尺度不同。B 的 EV 在后四轮达到 0.076、0.143、0.174、0.116。方差解释能力有所提高，仍有大部分变异未解释。

| 确定性策略 | 成功 / 全部 | 成功 / 合法交接 | 成功 seed（动作数） | 合法交接平均末态 XY / 旋转 |
|---|---:|---:|---|---:|
| 共同均值起点 | 2/8 | 2/7 | 36086（24）、36090（32） | 0.432 mm / 0.432° |
| 历史 precision 第 5 轮，σ 初始值 0.05 | 0/8 | 0/7 | 无 | 0.447 mm / 0.489° |
| A 第 5 轮 | 1/8 | 1/7 | 36090（26） | 0.486 mm / 0.518° |
| B 第 5 轮 | 0/8 | 0/7 | 无 | 0.135 mm / 0.562° |
| A 第 10 轮 | 2/8 | 2/7 | 36086（28）、36090（30） | 0.440 mm / 0.515° |
| B 第 10 轮 | 2/8 | 2/7 | 36086（46）、36090（40） | 0.432 mm / 0.466° |

所有评估都保留 36081 的 reset 拒绝。第 10 轮两组均有 5 个合法回合达到时限。B 在横向组 36082、36083 的初始 Plug X 偏差分别为 +0.071、−0.169 mm，首十步平均归一化 X 动作分别为 +0.001482、+0.001487，二维横向增量向内的比例均为零；两个旋转组首十步的旋转纠偏比例也均为零。B 的固定评估逐步复算三项奖励，最大分量差 0.0000385。两份最终权重只恢复起点已有的两个成功 seed，未显示跨误差方向的可靠纠偏，因此未触发侧壁迁移评估。未追加训练。A、B 缓存各自的 `round_05.pt`、`round_10.pt`、`round_results.csv`、`group_results.csv`、`fixed_results.csv` 保存权重和比较细目。`updates.csv` 的 `bridge_groups` 保留按误差正负分组的输出以及各奖励分项矩；`fixed_results.csv` 包含逐 seed 初末误差与保护原因。

等五轮预算的探索成功密度（每千动作）为历史 0.243、A 0.194、B 0.048。扩大方差没有增加这次匹配预算下的成功覆盖。新增奖励明确改善了离线旋转方向排序和对新回报目标的部分价值预测，真实确定性成功覆盖没有扩大。有限 seed 和一条训练随机流无法把剩余差距唯一归因于探索、价值估计或时序信用分配。

### B 分支累计 50 轮预算对照

`--bridge-budget-50` 仅用于恢复 `oracle-bridge-pose-progress-v1`。从第 10 轮的 41,382 个实际动作继续，`--rollouts 50` 表示累计轮数，新增 40 轮。在第 20、30、40、50 轮写入完整 checkpoint 后更新 `joint.pt`。重启时恢复四个网络、两套 Adam、探索标准差、随机流、每槽 seed 游标和累计统计。上次退出时仍在运行的物理回合从下一 seed 重新开始；同一进程内继续跨 rollout 保留现场。每轮照常检查全批行为概率和终止／截断的 bootstrap。

```bash
b="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-pose-progress-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --execution-mode bounded-reference --progress-reward --reward-profile pose-progress
      --privileged-actor --success-terminal --reset-distribution bridge)
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$b" --resume --bridge-budget-50 --num-envs 64 --rollouts 50 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
for k in 20 50; do
  python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$b/round_$k.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$b/eval$k"
done
python scripts/bridge_exploration.py budget50-results
```

第 0、5、10 轮复用归档轨迹。第 0 轮与 precision 初始策略的确定性动作相同，折扣回报在原轨迹上统一按 B 奖励重算，首次动作折扣为 1。交接失败计入八次尝试；回报和误差均值只对实际交接的回合计算。若第 50 轮在原先失败的纠偏 seed 上表现出可重复的精密成功和随误差方向改变的纠偏动作，再评估预留的同分布 seed。成功邻域、横向、旋转、联合各两例，依次为 `120002 120007 120006 120011 120005 120008 120001 120003`，结果目录为 `eval50_new`。

**累计 50 轮实测结果（2026-12-07）**。同一个训练进程从第 10 轮恢复，新增 165,085 个真实动作，累计 206,467；训练墙钟 7,689 秒。重启前 64 个槽均有未结束回合，恢复后按各槽下一 seed 开始新回合。四份完整权重均已写入，`joint.pt` 指向 `round_50.pt`。Encoder 和 Decoder 的最终张量与第 10 轮逐项相同；Actor、Critic 的 Adam 步数分别由 716 增至 3,350、3,554。全批行为 log-prob 最大重放误差为 1.91×10⁻⁶。保留既有检查范围：每批检查行为概率、旧 value、真实终止和截断 bootstrap，GAE/return 的独立递推复核在本实验原始首批执行。

| 累计轮次 | 实采动作 | Actor 使用动作 | Actor / Critic 更新 | 探索成功 / 已结束 | 超时 / 持物运动越界 | 更新后 EV / MSE（各轮均值） |
|---|---:|---:|---:|---:|---:|---:|
| 11–20 | 41,262 | 41,262 | 708 / 708 | 0 / 132 | 120 / 12 | 0.158 / 0.0184 |
| 21–30 | 41,285 | 41,285 | 712 / 712 | 0 / 188 | 176 / 12 | 0.165 / 0.0178 |
| 31–40 | 41,260 | 33,958 | 585 / 711 | 4 / 146 | 129 / 13 | 0.092 / 0.0186 |
| 41–50 | 41,278 | 36,770 | 629 / 707 | 5 / 188 | 169 / 14 | 0.088 / 0.0179 |

新增阶段的 790 次 reset 尝试中，712 次交接，73 次拒绝，5 次前奏到预算结束仍未完成。成功邻域、横向、旋转、联合四组的探索成功／已结束分别为 4/122、2/198、2/197、1/137。654 个已结束回合中有 51 个因持物相对运动越界终止（7.8%）。五轮触发 KL 停更（37、39、40、42、50），11,810 个动作未用于 Actor 更新；检查到的最大 minibatch KL 为 0.0164。最终六轴标准差范围 0.14840–0.15005。新增动作的未折扣奖励总和为 −463.145，其中 SDF/SAPU 差分 −53.579，轴向／横向／旋转进展 −66.914／−124.565／−227.087，Capture 0，Success +9。各组每轮 mean 与采样动作的方向比例、奖励矩和价值指标在同目录 `budget50_group_results.csv`、`budget50_round_results.csv` 和 `updates.csv`。

| 确定性策略轮次 | 交接 / 尝试 | 精密成功 / 交接 | 成功 seed | 平均折扣回报 | 横向初→末 mm | 旋转初→末 ° |
|---|---:|---:|---|---:|---:|---:|
| 0 | 7/8 | 2/7 | 36086、36090 | 0.085 | 0.134→0.432 | 0.207→0.432 |
| 5 | 7/8 | 0/7 | 无 | −0.169 | 0.134→0.135 | 0.207→0.562 |
| 10 | 7/8 | 2/7 | 36086、36090 | 0.122 | 0.134→0.432 | 0.207→0.466 |
| 20 | 7/8 | 2/7 | 36086、36082 | −0.131 | 0.135→0.404 | 0.207→0.467 |
| 50 | 7/8 | 2/7 | 36086、36082 | 0.192 | 0.135→0.183 | 0.207→0.871 |

第 20、50 轮八例评估分别耗时 314、316 秒。两次均有五例到时限，36081 的初始横向误差 0.08285 mm 超过其成功邻域交接上限 0.08 mm。逐 seed 动作、误差和回报见 `budget50_fixed_results.csv`。第 50 轮的 36082 在第 16 个动作成功，横向误差 0.203→0.110 mm；原先成功的联合组 36090 此次到时限，横向 0.172→0.210 mm、旋转 0.289→1.390°。另一横向样本 36083 实际缩小了横向误差（0.227→0.106 mm），同时姿态从 0.029° 偏至 1.463°。对全部交接回合分别计算前十步目标增量朝误差内侧的比例，再对回合等权平均，横向／旋转从第 10 轮的 32.9%／17.1% 上升至第 50 轮的 51.4%／64.3%。不过在初始 Y 偏差符号相反的 36082 和 36090，前十步 Plug 目标的平均 Y 增量仍同为正（+0.0359、+0.0092 mm/步）。预算增加带来了一个可重复的新横向成功案例，同时丢失原联合成功，端到端成功率仍为 2/8。两个旋转组和两个联合组在第 50 轮均未成功；尚无跨方向可靠纠偏的证据，预留泛化种子未启用。

### Bridge 真值策略：增强 Critic 与首次成功 +10（十轮）

本实验从 B 分支 `oracle-bridge-pose-progress-v1/round_00.pt` 继承四个网络、原探索与随机流，两套 Adam 从空状态开始。Critic 保留原 41 维状态与同序 64 点 SDF。状态分支追加目标 CAD 系中的真值 Plug 有符号 XYZ 和旋转对数向量，分别按 (0.15, 0.15, 0.20) mm 和 0.25° 归一化，再追加 `min(settled_ticks,24)/24` 与 `max(255-count,0)/255`。这八维独立归档为同刻的 `critic_context`，包含切批时的 bootstrap 观测和成功子步的终态。Actor 维持 175 维。新列初始为零。历史 checkpoint 默认首次成功 +1、Critic 1 epoch；本实验保存并核对 +10、49 维、4 epochs 及独立奖励 profile。布尔首次成功事件与奖励金额分别统计。

每批先用旧 value 计算一次 GAE，Actor 执行原单 epoch。Critic 对同一份未标准化 target 和同一批 minibatch 顺序共做四个 epoch，后面三个只有价值回归。每轮 `updates.csv` 中 `critic_fit_epochs` 从采集旧 value（索引 0）记录到 epoch 4。A 为轴向未合格；B 为轴向合格、横向或旋转未合格；C 为三项均合格且保持未满 24 个物理步，细分为 0–5、6–11、12–17、18–23。常数均值基线 MSE 等于该组 target 方差。梯度范数取裁剪前值。成功对 GAE 的直接贡献固定旧 value、边界与动作，用同批成功奖沿原 trace 递推。Actor 梯度统计按本批实际观察到终止成功的片段分组，对通过 KL 检查的 minibatch 计算各组对完整 clipped loss 的梯度范数并分别求和；跨批回合较早片段只有当时可见的结算信息。

复用 `pose2insert` 环境，在项目根目录执行：
```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-critic-success10-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --execution-mode bounded-reference --progress-reward --privileged-actor --success-terminal
      --reward-profile pose-progress-success10 --reset-distribution bridge)
python scripts/bridge_exploration.py critic-init
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$n" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$n/eval10"
python scripts/bridge_exploration.py critic-results
```

初始化仅在空实验目录执行一次。恢复使用同一训练命令；保存累计第 5、10 轮。第 0 轮复用原归档，第 10 轮与历史 B 同预算比较，折扣回报统一换算为首次成功 +10。逐 seed 评估见 `fixed_results.csv`，逐轮逐组逐 epoch 在批拟合见 `critic_fit.csv`。仅当固定集形成可靠的新横向和旋转纠偏成功时，才评估上一节预留的八个独立 seed。

十轮实际采集 41,324 个动作（1,957 秒），Actor 用 39,857 个动作做 682 次更新；第 7 轮触发 KL 停更，跳过 1,467 个 Actor 样本。Critic 完成 2,828 次更新，四个 epoch 共 20 次梯度裁剪（0.71%）。全批 log-prob 最大重放差为 1.43×10⁻⁶；最终 Encoder、Decoder 与源权重逐张量一致。新旧初始 Critic 在相同 1,368 个真实归档观测上的最大输出差为 3.73×10⁻⁹。第 5、10 轮权重均已通过完整恢复格式读取检查。本次运行保存时将嵌套诊断中的 NumPy 标量转换为 Python 数值以兼容安全加载，模型、优化器、随机状态和统计数值均保留。仓库实现直接写入兼容格式。

| 同预算分支 | 实采动作 | 探索成功 / 已结束 | 成功邻域 | 横向 | 旋转 | 联合 | 超时 / 持物越界 | 各轮更新后 EV 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原 B | 41,382 | 2/139 | 1/25 | 1/43 | 0/41 | 0/30 | 113 / 24 | 0.065 |
| 增强 Critic、成功 +10 | 41,324 | 2/140 | 1/26 | 1/42 | 0/42 | 0/30 | 120 / 18 | 0.338 |

新配置 223 次 reset 中 204 次成功交接，19 次拒绝。第 1、9 轮各获得一次合法首次成功，对该批未标准化 GAE 的直接贡献 RMS 分别为 0.450、0.415。成功所在片段分别占当轮 28、14 个动作，对有效 minibatch 的分组 Actor 梯度范数和分别占 48.9%、32.5%，十轮合计占 5.0%。这是裁剪 PPO 目标、梯度范数裁剪前的分组量，Adam 的参数位移还受方向抵消与动量影响。成功批目标方差为 0.229、0.214；其他八批约 0.020–0.041。记录到的最大 minibatch KL 为 0.0152，原 B 为 0.0143。

下表将十轮中各自行为策略采到的动作按动作前状态汇总。每个阶段使用对应批次的 Critic；合并 EV 含轮间差异，与上表逐轮 EV 的均值口径不同。所有拟合数据均来自训练批。

| 组 | 动作数 | 固定目标均值 ± SD | epoch 4 预测均值 ± SD | epoch 0→4 MSE | epoch 0→4 合并 EV |
|---|---:|---:|---:|---:|---:|
| A 轴向未合格 | 35,376 | −0.147 ± 0.218 | −0.147 ± 0.140 | 0.0315→0.0268 | 0.344→0.433 |
| B 轴向合格、仍需纠偏 | 5,871 | −0.184 ± 0.329 | −0.168 ± 0.120 | 0.0936→0.0881 | 0.162→0.190 |
| C 三项几何合格、保持未满 | 77 | +0.707 ± 3.139 | −0.232 ± 0.165 | 10.553→10.429 | 0.009→0.031 |

C 的四段保持进度分别只有 30、24、16、7 个动作；最后一段 7 个动作的目标均值 +3.894，预测均值 −0.234。整体价值预测有更明显的状态区分，但成功前的高价值仍严重低估。两组奖励尺度及采样轨迹不同，因此表中跨分支 EV 只描述各自配置，MSE 不作同目标横比。

八个固定 seed 的确定性物理回归（新评估 400 秒）。三组均有 36081 首帧交接被拒绝，计入端到端分母。回报均按 +10 首次成功、γ=0.99 重算，对七个实际交接回合等权平均。

| 权重 | 精密成功 / 全部 | 精密成功 / 交接 | 平均折扣回报 | 平均横向初→末 mm | 平均旋转初→末 ° | 三项几何同时合格 / 动作后帧 |
|---|---:|---:|---:|---:|---:|---:|
| 共同第 0 轮 | 2/8 | 2/7 | 2.047 | 0.134→0.432 | 0.207→0.432 | 11/1,331 |
| 原 B 第 10 轮 | 2/8 | 2/7 | 1.809 | 0.134→0.432 | 0.207→0.466 | 11/1,361 |
| 增强 Critic、成功 +10，第 10 轮 | 0/8 | 0/7 | −0.094 | 0.134→0.534 | 0.207→0.580 | 0/1,785 |

原 B 的 36086、36090 分别在第 46、40 个动作精密成功；新策略失去这两例，没有新增成功。七个真实策略回合均到 255 步时限，均曾进入轴向容差，末态越过目标 0.229–0.338 mm；动作后归档的最大保持计数均为零。首次进入轴向容差前后各最多十个动作，新 Actor 的归一化平均 Z 命令均约 −0.0059。36082（初始 Y −0.191 mm）和 36090（+0.141 mm）的前十步 Plug 目标平均 Y 增量同为正（+0.0190、+0.0176 mm/步）。横向与旋转首十步目标投影向内比例平均为 52.9%、50.0%，原 B 为 32.9%、17.1%。早期命令方向的变化没有形成可持续的多轴协同；未启用预留独立 seed。该组合实验改善了常见状态的价值拟合，在这组固定回归上未增加成功经验的利用率或装配成功率；三个修改的单独作用仍未区分。

## Actor mini epochs 单因素对照

`oracle-bridge-actor-epoch4-v1` 继承 `oracle-bridge-critic-success10-v1/round_00.pt` 的全部初始权重、两套空 Adam、64 个动作随机流和下一 reset seed。每批约 4096 个真实动作。Actor 与 Critic 分别读取 checkpoint 的 `update_schedule` 中各自的 minibatch、epochs 和 LR。本分支 Actor 为 64 / 4 / 3e−5，Critic 为 64 / 4 / 3e−4。历史对照的 Actor 为 64 / 1 / 3e−5。旧 checkpoint 从原配置读取；没有单列 Critic epochs 的旧实验按 1 处理。

每批固定行为 log-prob、旧价值、一次 GAE 得到的优势与未标准化 return。沿用对照片段洗牌顺序，各遍重复该顺序。Actor 在每个 minibatch 更新前检查六维高斯 KL，超过 0.015 即丢弃该次梯度并结束本批所有剩余 Actor 更新。Critic 独立完成四遍。实际 Actor epoch 按成功执行梯度更新的样本使用次数除以实采动作数计算；复用直方图按每条原始动作被使用 0 至 4 次计数。

在项目根目录和 `pose2insert` 环境内运行。首次初始化后，恢复只需执行同一训练命令。

```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-actor-epoch4-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --execution-mode bounded-reference --progress-reward --privileged-actor --success-terminal
      --reward-profile pose-progress-success10 --reset-distribution bridge)
python scripts/bridge_exploration.py actor-epochs-init
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$n" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$n/eval10"
python scripts/bridge_exploration.py actor-epochs-results
```

`round_results.csv` 并列两组逐轮实际复用次数、停更位置、已应用 minibatch 的 KL 与裁剪比例、成功片段的梯度范数和。`updates.csv` 保留每个 minibatch 的记录。`critic_fit.csv` 按状态与 Critic epoch 记录在批拟合，`fixed_results.csv` 按 seed 对照首次进入轴向容差前后最多十步的归一化 Z 动作。

十轮真实采集与同预算历史对照如下。第 0 轮 checkpoint 的四个网络、优化器、随机流及 seed 游标逐项相同。首批两组同为 4,146 个动作，GAE 汇总、第一遍 71 个 minibatch 的 KL 和 Critic 四遍的拟合记录逐项相同。实验组第 10 轮安全加载后，Encoder 的 63 个及 Decoder 的 64 个状态张量均与第 0 轮相同。

| 十轮指标 | Actor 1 epoch | Actor 最多 4 epochs |
|---|---:|---:|
| 实采动作 / Actor 样本使用次数 | 41,324 / 39,857 | 41,285 / 103,280 |
| 每条动作平均有效使用遍数 | 0.965 | 2.502 |
| Actor / Critic Adam 更新次数 | 682 / 2,828 | 1,792 / 2,864 |
| KL 停更轮 | 7 | 7、8、9、10 |
| 已执行更新的 KL / clip fraction（动作加权） | 0.00337 / 3.43% | 0.00711 / 9.82% |
| 全部检查过的 minibatch 中最大 KL | 0.01522 | 0.01633 |
| 成功片段样本使用次数 / 分组梯度份额 | 42 / 5.03% | 232 / 9.88% |
| 探索成功 / 完结，超时 / 持物相对运动越界 | 2/140，120 / 18 | 3/140，120 / 17 |
| 完成交接 / 已结算 reset | 204/223 | 203/221 |
| 十轮各自更新后全批 EV 的均值 | 0.338 | 0.408 |

新组前六轮每条动作均用了四遍。第 7–10 轮在第一遍的第 27、18、14、13 个 minibatch 超过停更线，实际接受 1,513、995、739、677 次样本使用。十轮中 12,522 条动作未参与 Actor 更新，3,924 条用过一次，24,839 条用过四次；Critic 每轮都完成四遍。已执行 Actor 更新的裁剪前梯度范数均值 1.923，中位数 1.680，最大 26.858；1,280/1,792 次超过原范数上限 1。旧对照只归档成功与其他片段各自的范数和。成功片段与其他片段的范数和在旧组为 79.79 / 1,505.25，新组为 342.33 / 3,122.51。该份额衡量裁剪 PPO 目标的分组梯度量；向量抵消与 Adam 状态都会影响参数的实际位移。

新组的三个采样成功来自第 1 轮横向、第 6 轮旋转、第 9 轮成功邻域。最后一次所在片段在 KL 停更前获得 **0** 次 Actor 更新。按成功邻域 / 横向 / 旋转 / 联合分类的新组成功与完结数为 1/24、1/43、1/42、0/31。全批行为 log-prob 最大重放误差 1.20×10⁻⁶。训练进程耗时 1,943 秒，其中采集 1,893 秒，更新 12 秒。

| 动作前状态 | 旧组样本 / epoch 4 合并 EV | 新组样本 / epoch 0→4 合并 EV |
|---|---:|---:|
| A，轴向未合格 | 35,376 / 0.433 | 35,688 / 0.907→0.935 |
| B，轴向合格，横向或旋转待纠偏 | 5,871 / 0.190 | 5,536 / 0.244→0.350 |
| C，三项几何合格，等待保持 | 77 / 0.031 | 61 / −0.001→0.077 |

合并 EV 按全部动作的预测残差与目标方差计算，包含轮间差异。两组从第二轮起采到不同的 on-policy 轨迹。新组 C 的在批 MSE 从 18.34 降到 16.89，样本少，接近成功时的价值预测仍弱。

第 10 轮八 seed 确定性物理回归耗时 128 秒。两组均为 7/8 合法交接。单 epoch 策略七个回合均超时；四 epoch 上限策略成功 2/8（交接后 2/7），五个回合因手部与 Socket 接触结束。两组使用相同 seed 和 reset 分布，个别实际交接误差有轻微物理差异。按七个交接回合等权计算的 +10 折扣回报从 −0.094 升至 +1.413。

| Seed | 类别 | 单 epoch 第十轮 | 四 epoch 第十轮 | 动作数 | 四 epoch 末态轴向 / 横向 mm，旋转 ° |
|---|---|---|---|---:|---|
| 36081 | 成功邻域 | reset 拒绝 | reset 拒绝 | 0 | — |
| 36086 | 成功邻域 | 超时 | 精密成功 | 9 | −0.090 / 0.123，0.122 |
| 36082 | 横向 | 超时 | 精密成功 | 11 | −0.129 / 0.099，0.158 |
| 36083 | 横向 | 超时 | 手部碰 Socket | 78 | −4.157 / 0.637，0.970 |
| 36085 | 旋转 | 超时 | 手部碰 Socket | 85 | −4.017 / 0.678，1.514 |
| 36087 | 旋转 | 超时 | 手部碰 Socket | 78 | −3.869 / 0.619，1.118 |
| 36084 | 联合 | 超时 | 手部碰 Socket | 74 | −3.838 / 0.618，1.145 |
| 36090 | 联合 | 超时 | 手部碰 Socket | 85 | −4.034 / 0.648，1.011 |

共同初始 Actor 成功 2/8（36086、36090）。新策略保留 36086，在原本失败的 36082 将横向误差从 0.206 mm 降到 0.099 mm，同时满足三轴容差并保持 24 个物理子步；失去 36090。两个旋转与两个联合回合均未成功。首次进入轴向容差前后各取最多十个真实动作，七回合等权的平均归一化 Z 命令从 −0.1126 变为 −0.1053（单 epoch 为 −0.0059→−0.0059）。四 epoch 组到深度后的窗口内上抬比例为零。七回合末态横向均值 0.489 mm、旋转 0.863°，单 epoch 为 0.534 mm、0.580°。该固定集支持一次新的横向纠偏成功和更强的轴向推进；五次手部接触、持续负 Z 以及旋转类别的结果表明多方向协同与到深度后的减速仍不可靠。

## Actor minibatch 64 与 256

`oracle-bridge-actor-minibatch256-v1` 从 `oracle-bridge-actor-epoch4-v1/round_00.pt` 开始。两组每批都允许 Actor 使用四遍数据，学习率为 3e−5；Critic 均为 minibatch 64、四遍、3e−4。唯一修改的训练配置为 `update_schedule.actor_minibatch`，从 64 提至 256。现有 PPO 按物理回合分片，每个 Actor minibatch 最多容纳 32 个八步片段；短片段和不足一批的尾部均按实际动作数归一化。采集量仍为 64 个环境每轮合计约 4096 个动作。

在项目根目录、`pose2insert` 环境内执行。第 0 轮仅初始化一次，后续从本实验最后完整 checkpoint 恢复时复用训练命令。

```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-actor-minibatch256-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --execution-mode bounded-reference --progress-reward --privileged-actor --success-terminal
      --reward-profile pose-progress-success10 --reset-distribution bridge)
python scripts/bridge_exploration.py actor-minibatch-init
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$n" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$n/eval10"
python scripts/bridge_exploration.py actor-minibatch-results
```

`round_results.csv` 按轮配对两档的更新、未使用动作比例、成功片段使用量、KL 停更位置和梯度裁剪次数。`fixed_results.csv` 记录八个固定 seed 的物理结果及首次进入轴向容差前后各最多十步的 Z 命令；`group_results.csv` 保留四类训练初态的成功和完结数。

两组第 0 轮的模型、空 Adam、动作采样流、全局 RNG 及 reset seed 游标逐项相同。首批均采到 4,146 个实际动作，GAE 汇总及 Critic 四遍拟合记录逐项一致。Actor 四遍分别做 284 和 72 次更新，成功片段在两组均被使用 112 次。

| 十轮训练指标 | minibatch 64 | minibatch 256 |
|---|---:|---:|
| 物理采集动作 / Actor 样本使用次数 | 41,285 / 103,280 | 41,336 / 157,535 |
| 实际复用遍数 / 完全未用于 Actor 的动作比例 | 2.502 / 30.33% | 3.811 / 0% |
| Actor / Critic 优化步数 | 1,792 / 2,864 | 686 / 2,856 |
| 已应用 minibatch 平均 KL / PPO clip fraction（按动作加权） | 0.00711 / 9.82% | 0.00422 / 5.22% |
| 最大检查 KL（含被拒 minibatch） | 0.01633 | 0.01530 |
| 裁剪前 Actor 梯度范数均值 / 中位数 / 最大值 | 1.923 / 1.680 / 26.858 | 1.250 / 1.203 / 7.729 |
| 梯度范数超过 1 的更新 | 1,280/1,792（71.4%） | 414/686（60.3%） |
| 成功片段样本使用次数 / 分组梯度范数份额 | 232 / 9.88% | 312 / 13.27% |
| 成功 / 已结束训练回合 | 3/140 | 4/144 |
| 超时 / 持物相对运动越界 | 120 / 17 | 119 / 21 |

64 组在第 7、8、9、10 轮第一遍的第 27、18、14、13 个 minibatch 超过 KL 停更线。256 组仅在第 7 轮第三遍第 3 批（累计第 39 批）越线；3,680 条动作被使用两次、449 条三次、37,207 条四次。两组 Critic 各轮均完成四遍。成功片段使用次数按参与已接受更新的动作计重复；范数份额按同一 minibatch 中两组梯度的裁剪前范数累计计算。256 组的四次探索成功出现在第 1、6、9、9 轮，相应三轮分别使用成功片段 112、52、148 次。

| 训练初态类别，成功 / 已结束 | 成功邻域 | 横向 | 旋转 | 联合 |
|---|---:|---:|---:|---:|
| 64 | 1/24 | 1/43 | 1/42 | 0/31 |
| 256 | 1/25 | 2/43 | 0/44 | 1/32 |

256 组 228 次已结算 reset 中 208 次完成交接。训练进程用时 1,951 秒，其中采集 1,905 秒、更新 9.75 秒。全批行为 log-prob 最大重放差 1.91×10⁻⁶。各轮 Critic 更新后全批 EV 等权均值为 0.259，对照为 0.408；从第二轮起，两组的在批价值指标来自各自采集的轨迹。

第十轮八 seed 确定性物理评估耗时 359 秒。两组均交接 7/8，36081 均在 reset 拒绝。横向组两种配置各成功一例，成功的 seed 发生交换。四个旋转和联合样本全部失败。末态列为 256 组同刻的有符号轴向误差、横向误差和整体旋转误差。

| Seed | 初态类别 | minibatch 64 | minibatch 256 | 256 组动作数 | 256 组末态轴向 / 横向 mm，旋转 ° |
|---|---|---|---|---:|---|
| 36081 | 成功邻域 | reset 拒绝 | reset 拒绝 | 0 | — |
| 36086 | 成功邻域 | 成功 | 超时 | 255 | −1.429 / 0.603，0.853 |
| 36082 | 横向 | 成功 | 超时 | 255 | −1.201 / 0.646，1.089 |
| 36083 | 横向 | 手部碰 Socket | 成功 | 33 | +0.159 / 0.066，0.195 |
| 36085 | 旋转 | 手部碰 Socket | 超时 | 255 | −1.257 / 0.601，0.908 |
| 36087 | 旋转 | 手部碰 Socket | 超时 | 255 | −1.163 / 0.595，0.986 |
| 36084 | 联合 | 手部碰 Socket | 超时 | 255 | −1.251 / 0.656，1.120 |
| 36090 | 联合 | 手部碰 Socket | 超时 | 255 | −1.132 / 0.625，1.170 |

精密成功从 2/8 降至 1/8（交接后 2/7→1/7），七个交接回合等权的折扣回报从 1.413 降至 0.803。36083 的横向误差从 0.220 mm 降到 0.066 mm，保持计数达到 24 个物理子步。新策略没有触发手部碰撞保护，但六次到达时限时均已越过目标 1.13–1.43 mm。七回合首次进入轴向容差前后各最多十个动作的平均归一化 Z 为 −0.0108→−0.0106，对照为 −0.1126→−0.1053；两组进入后的窗口内均无正 Z 命令。减小下探幅度后，策略仍持续下探。末态横向和旋转误差的均值从 0.489 mm、0.863° 变为 0.542 mm、0.903°。更完整的样本复用和较低的裁剪比例没有带来固定集多轴装配成功率提升。这次比较为单训练随机流、八个开发回归 seed，保留所有交接失败。

## Actor 显式 Plug 装配误差（175→181）

`oracle-bridge-actor-plug-error-v1` 从 `oracle-bridge-actor-minibatch256-v1/round_00.pt` 继承四个网络、空 Adam、探索方差、随机状态和下一 reset seed。在 precision 的 175 个输入末尾追加六维，首层新增六列权重置零。checkpoint 的 `actor_observation_profile=precision-plug-error` 指定训练、概率重放和评估使用的输入；旧 precision 使用 175 维。共同的 Actor minibatch / epochs / LR 为 256 / 4 / 3e−5，Critic 为 64 / 4 / 3e−4，成功奖励为 +10。

Actor 用动作前实测 TCP 与**本次传给 Actor 的手内 pose**组合出 `T_F_P`，左乘 CAD 装配目标的逆。在目标坐标系中，有符号 XYZ 分别除以 0.15、0.15、0.20 mm；相对旋转的最短 SO(3) Log 三分量除以 0.25°。四元数取单位长度并统一符号，sinc 形式在零转角处连续。本实验沿用 Oracle 路径；同一 Actor 接收 Decoder 估计时，六项随估计 pose 计算，保留 PyTorch 梯度。49 维 Critic 继续使用自己的原输入。

在项目根目录的 `pose2insert` 环境中执行。初始化只需一次，训练命令从本实验最新完整 checkpoint 恢复。

```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-actor-plug-error-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --execution-mode bounded-reference --progress-reward --privileged-actor --success-terminal
      --reward-profile pose-progress-success10 --reset-distribution bridge)
python scripts/bridge_exploration.py actor-plug-init
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$n" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$n/eval10"
python scripts/bridge_exploration.py actor-plug-results
```

`fixed_results.csv` 记录配对物理回合、同时合格帧和过目标后的 Z 命令。`plug_response.csv` 汇总两套末轮策略在相同归档观测上、按误差符号分组的确定性命令和 Plug 目标运动（包括旋转力臂和历史参考误差）。`plug_features.csv` 记录六列权重、样本中心化后的首层贡献、将该组输入替换为其样本均值后的动作变化，以及各动作对归一化特征的局部导数。交叉重放只做离线响应诊断。

第 0 轮的首层原 175 列逐项相同，新增六列的非零元素数为零。四个网络的其他参数、空 Adam 和随机流与对照一致。用基线第十轮的 1,563 个真实动作前观测和相同压缩前样本核对，初始 mean / tanh(mean) / log-prob 最大差为 2.80×10⁻⁹ / 2.80×10⁻⁹ / 4.77×10⁻⁷。追加特征与矩阵变换及 SciPy 旋转向量的最大归一化差为 0.000122；零旋转点通过双精度 pose 梯度数值核对。首批均采到 4,146 个动作，原始 GAE 标准差、目标方差和四遍 Critic 拟合记录相同。

| 十轮训练 | 175 维 | 181 维 |
|---|---:|---:|
| 实采动作 / Actor 样本使用次数 | 41,336 / 157,535 | 41,380 / 165,520 |
| Actor 有效遍数 / KL 停更轮数 | 3.811 / 1 | 4.000 / 0 |
| Actor / Critic Adam 更新 | 686 / 2,856 | 724 / 2,860 |
| 已应用更新平均 KL / PPO clip fraction | 0.00422 / 5.22% | 0.00465 / 5.79% |
| 交接 / 已结算 reset | 208/228 | 205/224 |
| 精密成功 / 完结回合 | 4/144 | 3/141 |
| 成功邻域、横向、旋转、联合成功 / 各类完结 | 1/25、2/43、0/44、1/32 | 0/24、3/43、0/43、0/31 |
| 超时 / 持物相对运动越界 | 119 / 21 | 118 / 20 |

181 维训练用时 1,985 秒，其中采集 1,937 秒、更新 10.57 秒。三个成功出现在第 1、2、6 轮。全批行为 log-prob 最大重放误差 1.44×10⁻⁶。第 5、10 轮的可恢复权重和逐轮统计保存在实验目录。

### 第十轮确定性评估和动作响应

八个原固定 seed 的物理评估耗时 398 秒，36081 两组均未通过 reset。175 维对照为 1/8 精密成功（交接后 1/7，横向 36083 在第 33 个动作成功），另六例超时。181 维为 0/8（交接后 0/7），七例全部超时。按合法交接分母，两组的成功邻域、横向、旋转、联合成功覆盖分别为 0/1、1/2、0/2、0/2 与 0/1、0/2、0/2、0/2。三项误差同时合格的动作后观测从 8/1,563（0.51%）降为 0/1,785。两组用相同生成规则与 seed，实际交接状态有轻微物理差异。

| Seed | 181 维初态→末态轴向 mm（正值为仍需推进） | 181 维初态→末态横向 mm | 181 维初态→末态旋转 ° |
|---|---:|---:|---:|
| 36081 | reset 拒绝 | — | — |
| 36086 | 0.369→0.926 | 0.011→0.485 | 0.037→0.685 |
| 36082 | 0.501→0.716 | 0.206→0.427 | 0.026→0.582 |
| 36083 | 0.431→0.945 | 0.220→0.496 | 0.029→0.640 |
| 36085 | 0.408→0.724 | 0.058→0.378 | 0.364→0.525 |
| 36087 | 0.507→0.972 | 0.062→0.461 | 0.337→0.458 |
| 36084 | 0.545→0.903 | 0.209→0.342 | 0.366→0.676 |
| 36090 | 0.398→1.135 | 0.172→0.528 | 0.289→0.697 |

181 维七个回合在策略观测中均未进入轴向容差，全程平均 Z 命令为 +0.00326；计入力臂与有界参考后，仅 2.69% 的动作将 Plug 轴向目标指向纠偏方向，末态轴向残差均大于初态。对照在实际越过目标的 1,207 个动作前状态上，平均 Z 命令 −0.00970。用 181 维策略读取**同一批归档状态和已执行的动作历史**，平均 Z 命令变为 +0.02744，但换算成 Plug 目标增量后仅 24.86% 指向恢复方向。这一结果描述离线动作响应；新策略自身没有到深度后制动或反向的闭环成功样本。

在新策略自己执行的每回合首十步中，负 Y、正 Y 误差分别对应平均 +0.00359、−0.00416 mm 的 Plug 目标 Y 增量（47、23 帧）。同口径下 X 两种符号均产生正向平均增量，Rx、Ry、Rz 各自的平均命令效果也没有随误差符号反向。在原 175 维轨迹首十步的共同输入上，181 维的两种 Y 符号还都产生正向平均增量。Y 的局部方向变化依赖所访问状态，七回合全程没有形成持续的多轴纠偏。

### 新输入对策略的实际贡献

末轮六列的二范数依 X/Y/Z/Rx/Ry/Rz 顺序为 0.210、0.158、0.260、0.126、0.062、0.112，合并 Frobenius 范数 0.411。使用 181 维策略自己的 1,785 个动作前观测，新增特征去均值后对首层线性输出向量的 RMS 范数为 0.286，全部输入去均值的对应值为 0.994。不同分组间有协方差，两者的比值不代表方差解释率。仅用逐列均值替换最后六维时，六个归一化动作分量的 RMS 变化为 0.00045、0.00032、0.00144、0.00081、0.00028、0.00032。

固定其他输入，对每个同轴误差增加一个归一化单位，确定性动作的局部斜率均值依次为 −0.000638、−0.000472、−0.002352、−0.000711、+0.000058、−0.000231；完整交叉导数保存在 `plug_features.csv`。新输入已参与动作生成，Z 通路的同轴响应最强。闭环结果表明，这些局部响应没有保住推进能力或提高多轴装配成功率。此处是一次训练随机流的固定种子回归。

## Plug CAD 原点动作消融

`oracle-bridge-plug-action-v1` 使用 minibatch256 对照的 `round_00.pt`。Actor 为原 175 维 precision 输入。冻结感知模型、Oracle 同帧手内 pose、49 维 Critic、Success=10、bridge 分布和两套更新日程均沿用对照。初始网络、空 Adam、全局及逐槽随机状态逐项相同。相同的策略采样在两种作用点下可生成不同的物理目标。

`--action-profile plug-centric` 先取 bounded-reference 给出的 TCP 基准，令 `r=Rbar r_CP`、`D=Exp(alpha dw)`。TCP 增量为 `alpha dp + r - D r`，朝向为 `D Rbar`。换算后超出原 TCP 分量限幅时，将六维命令按同一最大可行比例缩放。实现按分量导数的零点划分单调区间，再求各轴可行区间的交集。所有动作仍通过原 OSC。手写控制律直接下发 TCP 命令。

每轮 `action_round_NN.npz` 与确定性轨迹记录 `policy_action`、`pre`、`action_alpha`、`effective_plug_action`、`executed_tcp_action` 和实际设入 OSC 的 `tcp_target_F`。PPO 概率在策略采样空间计算。历史中的 `previous_action` 和原归档列 `action` 均使用实发 TCP 指令。旧 checkpoint 缺省为 `tcp-centric`；恢复及评估会检查动作配置。

在项目目录、`pose2insert` 环境中执行以下命令。初始化只需在新实验目录执行一次。

```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-plug-action-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --execution-mode bounded-reference --action-profile plug-centric --progress-reward --privileged-actor
      --success-terminal --reward-profile pose-progress-success10 --reset-distribution bridge)
python scripts/bridge_exploration.py plug-action-init
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$n" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$n/eval10"
python scripts/bridge_exploration.py plug-action-results
```

在归档的 21 个真实动作前状态上完成 1,659 个解析检查，含 1,176 个限幅用例。Plug 位置及朝向与独立刚体正向组合的最大偏差分别为 3.80×10⁻¹¹ m、4.50×10⁻¹⁰ rad。极限测试的最小 α 为 0.6143。实际策略的限幅率以训练与评估轨迹为准。

### 十轮真实训练

| 指标 | TCP 原点 | Plug 原点 |
|---|---:|---:|
| 实采动作 / Actor 样本使用次数 | 41,336 / 157,535 | 41,158 / 164,632 |
| 平均使用遍数 / KL 停更轮数 | 3.811 / 1 | 4.000 / 0 |
| Actor / Critic 更新次数 | 686 / 2,856 | 708 / 2,804 |
| 已应用更新的加权平均 KL / PPO clip fraction | 0.00422 / 5.22% | 0.00284 / 2.79% |
| 已交接 / 已结算 reset | 208/228 | 202/221 |
| 精密成功 / 已结束回合 | 4/144 | 7/138 |
| 成功邻域、横向、旋转、联合各组成功 / 完结 | 1/25、2/43、0/44、1/32 | 2/25、3/43、0/42、2/28 |
| 超时 / 持物相对运动越界 | 119 / 21 | 123 / 8 |
| 成功片段参与 Actor 更新的样本次数 | 312 | 824 |
| 批内 Critic 更新后 EV 的十轮均值 | 0.259 | 0.133 |

Plug 原点训练用时 2,024.12 秒，采集占 1,973.94 秒，更新占 10.43 秒。全批 log-prob 最大重放差为 1.43×10⁻⁶。第 5、10 轮均已保存；末轮两个 Adam 步数分别为 708 和 2,804，Encoder、Decoder 参数与初始权重逐项相等。全部 41,158 个策略采样的 α 均为 1，动作探索标准差末值在 0.1496–0.1503 之间。随机探索成功分别发生于第 1、3、5、8、9（两次）、10 轮。

### 同八个 bridge seed 的第十轮回归

末轮 Plug 确定性评估耗时 399.13 秒。36081 在两组都未通过成功邻域交接，纳入分母。其余七个 seed 在 Plug 组均执行满 255 个动作。下表的三项误差取自同一末态，轴向为有符号剩余距离。

| seed | 类别 | TCP 对照 | Plug 原点 | Plug 末态轴向 mm / 横向 mm / 姿态 ° |
|---|---|---|---|---|
| 36081 | 成功邻域 | reset 失败 | reset 失败 | — |
| 36086 | 成功邻域 | 超时 | 超时 | +0.257 / 0.167 / 1.094 |
| 36082 | 横向 | 超时 | 超时 | +0.387 / 0.174 / 1.023 |
| 36083 | 横向 | 第 33 动作成功 | 超时 | +0.345 / 0.105 / 1.433 |
| 36085 | 旋转 | 超时 | 超时 | +0.262 / 0.225 / 1.019 |
| 36087 | 旋转 | 超时 | 超时 | +0.367 / 0.279 / 0.764 |
| 36084 | 联合 | 超时 | 超时 | +0.423 / 0.267 / 0.897 |
| 36090 | 联合 | 超时 | 超时 | +0.264 / 0.115 / 1.225 |

TCP 原点回归成功 1/8（交接后 1/7），Plug 原点为 0/8（0/7）。三个误差同时合格的动作后观测为 8/1,563 和 0/1,785。固定 seed 配对的实际首帧有小幅物理差异，轴向最大差为 0.0158 mm。Plug 组七例的最小轴向残差分布在 0.248–0.414 mm，高于 0.20 mm 容差。回归中实测合力及法向载荷和的峰值分别为 0.255 N、0.217 N。

- **目标解耦**。从 bounded-reference 基准到最终目标，扣除命令平移后，由旋转引入的额外 XY 目标位移均值从 0.00494 mm 降至 0.000000235 mm，Plug 组最大 0.0000543 mm。按实际归档的 OSC 目标复核，TCP 位置和朝向与反算值的最大差为 3.34×10⁻⁹ m、9.93×10⁻⁷ rad。全部 1,785 个确定性动作的 α 也是 1。
- **轴向推进和制动**。相对动作基准，每步 Plug 轴向目标增量的均值从 TCP 组的 −0.00795 mm 降至 Plug 组的 −0.000615 mm；实际逐步轴向位移均值分别为 −0.00666、−0.00048 mm。TCP 组首次进入轴向容差前、后各至多十步，目标增量分别为 −0.00864、−0.00845 mm；过目标后的 1,207 步，含参考记忆的 Z 目标仍全部朝推进方向。Plug 组没有进入容差的动作观测，现有轨迹无法检验到位制动或过目标反向恢复。
- **带符号纠偏**。对七个回合各取前十个动作，Plug 组 X 误差为负/正时，Actor 的归一化 X 命令均值分别为 −0.00303 / −0.00303；Rx 为 +0.00604 / +0.00412；Ry 为 −0.00298 / −0.00298。Y 命令均值为 +0.000046 / −0.000298，出现小幅反向响应。加入有界参考后，各轴的实际目标还受历史参考影响。按目标运动与误差向量内积小于零计，前十步中横向与旋转同时内收的目标比例为 TCP 37.1%、Plug 34.3%；实际下一帧同时内收为 35.7%、24.3%。全回合相应目标比例为 2.4%、1.6%，实际为 19.3%、2.8%。全回合比例按动作加权，较长轨迹权重较大。
- **实际执行**。Plug 目标位移与下一帧真实位移的三维差范数均值为 0.0273 mm、旋转差为 0.0122°。这些误差混合了有限周期跟踪、接触和手内运动，不能单凭差值分配各项原因。实测策略在轴向到位前已给出很小的推进目标；训练和评估均未观察到限幅压缩探索。随机成功增多，但十轮预算下没有取得稳定的确定性多轴纠偏。

逐轮结果在 `updates.csv`、`round_results.csv` 和 `group_results.csv`，逐 seed 结果在 `fixed_results.csv`；`action_eval_steps.csv` 保留动作前误差、目标及实际的有符号运动，`action_scaling.csv` 保留每轮 α 分布。训练和评估已结束。

## 首次横向与旋转联合对齐奖励

`oracle-bridge-plug-action-alignment-v1` 从 `oracle-bridge-plug-action-v1/round_00.pt` 继承四个网络、空 Adam、全局与逐槽随机状态和 seed 游标。两份初始 checkpoint 的差异为实验名、来源和奖励 profile。学习策略继续使用 175 维 precision 输入、Plug 原点动作和原 bridge 课程。

在 CAD 装配目标坐标系，每个物理子步用真实 Plug 位姿检查横向误差 <0.18 mm、旋转测地角 <0.30°、有符号轴向残差在开区间 (−0.20, +0.80) mm 内、原物理保护及双侧有效夹持。连续 5 个合格子步首次达到门槛才产生待结算事件。动作结束且该动作安全时加 1；同动作稍后的保护失败会取消待发奖励。首帧几何已合格直接消费事件。连续计数、首次事件及其物理步号属于各自物理回合，随跨批回合延续。总奖励为原 SDF/SAPU 与三项位姿进展、Capture、严格 Success 加该项。严格成功仍需 24 个子步，合法成功结算 +10 并终止。

此版本借鉴 Blind Precise Assembly 的一次性中间事件，以及 IndustReal 对部分插入的奖励设计。上述联合对齐几何和结算条件是 00015 的实验定义。IndustReal 的官方接合项在回合末步计算。[Blind Precise Assembly](https://arxiv.org/abs/2610.23849) · [IndustReal 官方实现](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/industreal/industreal_task_pegs_insert.py#L377)

### 归档与子步核对

四类 bridge 既有脚本纠偏轨迹共 8 次尝试、7 次交接。其中两个首帧已在区域内，其余五个回合在动作观测 2–3 首次进入，之后在动作 17–23 严格成功。同 seed 的归档基线策略和固定下探各有 7 次交接、2 个初态已合格，其余均无策略帧进入；另一组侧壁退离对照的 5 次交接也无进入。这些归档只提供策略帧，短暂的子步进入可能漏记。各轨迹首次可见的同刻轴向、横向、旋转误差在 `archived_alignment.csv`。

训练前另做两次真实物理检查。36086 初态消费后始终未领 +1，第 12 动作严格成功。36082 第 2 动作末已连续 4 个合格子步，在第 3 动作首子步达到 5，领取一次；当时误差为 +0.4695 mm、0.1640 mm、0.0167°，第 19 动作才严格成功。基于真实子步掩码独立重算了事件；以同一候选事件注入同动作失败标记，结算为 0。检查控制律轨迹仅供验证。

在项目目录激活 `pose2insert` 后，使用以下命令复现。结果位于实验目录，第 5、10 轮各保存可恢复权重。

```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-plug-action-alignment-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --action-profile plug-centric --execution-mode bounded-reference --progress-reward --privileged-actor
      --success-terminal --reward-profile joint-alignment --reset-distribution bridge)
python scripts/bridge_exploration.py alignment-init
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_00.pt" --eval-seeds 36086 36082 --oracle-control align --result-dir "$n/physical_check"
python scripts/bridge_exploration.py alignment-check
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$n" --resume --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$n/eval10"
python scripts/bridge_exploration.py alignment-results
```

### 十轮训练和奖励利用

| 指标 | Plug-centric 对照 | 新增联合对齐 +1 |
|---|---:|---:|
| 真实动作 / Actor 样本使用次数 | 41,158 / 164,632 | 41,255 / 165,020 |
| Actor / Critic Adam 步数 | 708 / 2,804 | 708 / 2,800 |
| 合法交接 / 已结算 reset | 202/221 | 203/223 |
| 严格成功 / 完结回合 | 7/138 | 5/139 |
| 超时 / 持物相对运动越界 | 123 / 8 | 126 / 8 |
| 已应用更新的加权平均 KL / clip fraction | 0.00284 / 2.79% | 0.00394 / 4.85% |
| Actor 梯度范数超过 1 的更新 | 269/708 | 443/708 |
| Critic 四遍更新后的批内 EV，逐轮均值 | 0.133 | 0.286 |

| 新奖励训练初态 | 交接 | 首帧消费 | 首次领奖 / 交接 | 首次领奖 / 可领奖交接 | 严格成功 / 完结（对照） |
|---|---:|---:|---:|---:|---:|
| 成功邻域 | 38 | 38 | 0/38 | 0 个可领奖 | 2/27（2/25） |
| 横向 | 61 | 8 | 34/61 | 34/53 | 3/44（3/43） |
| 旋转 | 55 | 4 | 12/55 | 12/51 | 0/41（0/42） |
| 联合 | 49 | 0 | 11/49 | 11/49 | 0/27（2/28） |

共有 57 个回合在 Actor 接管后领奖，56 个随后至少一个物理子步离开联合几何区域。训练结束时，其中 16 个仍在执行。已完结的 41 个领奖回合中，3 个分别在 4、19、23 个动作后严格成功，37 个超时，1 个持物越界。另有 2 个严格成功来自 reset 已对齐的回合。37 个领奖后超时回合全部曾离开区域；其中 4 个结束时轴向残差高于领奖时，只有 1 个退至 +0.80 mm 外。其余 33 个净向插入方向移动，整个超时子集的轴向残差变化中位数为 −0.792 mm。领奖后失去对齐很常见，持续退离没有主导这些轨迹。

首批 4,101 条动作的槽号、seed、物理步、策略采样、TCP 命令和旧 log-prob 与对照逐项相同。逐轮中间事件数为 23、2、0、4、10、0、0、7、10、1。全部训练动作中，461 条具有非零的中间奖励直接 GAE 贡献；对同一旧 value、bootstrap、掩码，未标准化 advantage 的差值 RMS 为 0.0762，最大为 1。在相同参数、实际接受的 minibatch 上，去除该项并按原规则重新标准化后重算 PPO clipped loss。裁剪前 Actor 梯度差范数之和为实际梯度范数之和的 14.7%。该比例描述同批目标变化，不能解释为最终参数变化的百分比。两组均完整使用四遍样本，无 KL 停更。557 个跨批接续片段检查了真实计数和事件锁存。训练用时 2,016.97 秒。

两份可恢复权重 `round_05.pt`、`round_10.pt` 中的事件轴向坐标已统一为 Python 标量，并通过 `weights_only=True` 加载。该修正只涉及历史回合统计；修正前后四个网络参数逐项一致。

### 第十轮确定性配对回归

两组均为 0/8 严格成功，交接后均为 0/7。36081 均未交接，余下七例均在第 255 动作超时。新策略在 36086、36090 的 reset 消费了联合对齐事件，另五例没有挣得该项奖励。八个 seed 的实际评估用时 402.08 秒。

| seed | 新策略末态有符号轴向 mm | 横向 mm | 旋转 ° |
|---|---:|---:|---:|
| 36081 | reset 失败 | — | — |
| 36086 | +0.194 | 0.200 | 0.552 |
| 36082 | +0.027 | 0.440 | 0.692 |
| 36083 | −0.040 | 0.348 | 0.694 |
| 36085 | −0.065 | 0.199 | 0.821 |
| 36087 | +0.036 | 0.255 | 0.656 |
| 36084 | +0.069 | 0.411 | 0.865 |
| 36090 | −0.068 | 0.258 | 0.692 |

轴向推进改善。七例末态轴向全部合格，平均绝对残差由 0.329 降至 0.071 mm；平均末态横向由 0.190 增至 0.302 mm，旋转由 1.065 降至 0.710°。两组同时满足三项严格容差的动作后帧均为 0/1,785。新策略有 702 个动作前观测已在轴向容差内，仍给出平均 −0.00177 mm 的 Plug 轴向增量（进入容差前为 −0.00165 mm）。没有观察到到位减速。

| 横向与旋转误差方向诊断 | 原奖励 | 新奖励 |
|---|---:|---:|
| 前十步目标横向内收 / 旋转内收 / 同时内收 | 51.4% / 68.6% / 34.3% | 81.4% / 47.1% / 32.9% |
| 前十步真实运动同时内收 | 24.3% | 25.7% |
| 全回合目标横向内收 / 旋转内收 / 同时内收 | 7.8% / 21.5% / 1.6% | 77.1% / 2.7% / 2.1% |
| 全回合真实运动横向内收 / 旋转内收 / 同时内收 | 42.2% / 7.9% / 2.8% | 12.0% / 3.0% / 2.1% |

方向按动作前误差与运动向量内积小于零统计；目标含有界参考，真实运动取下一帧 Plug 位姿。前十步中，新策略在负/正 X 误差下的平均 X 目标分别为 +0.00042/−0.00043 mm，出现小幅换向；Rx 平均目标分别为 +0.00990/+0.00642°，仍朝同一方向。两组各七条已交接轨迹，每条长度均为 255。不同策略会访问不同的误差状态，比例为各自轨迹上的实测行为。此次奖励改变了学习信号和轴向推进，在这组回归上没有转化为可靠的横向与旋转同时纠偏或精密成功。

`alignment_episodes.csv` 按真实物理 episode 合并跨批记录，区分进行中、首帧消费、实际发奖、离开区域、净退离和领奖至成功的间隔。`alignment_credit.csv`、`updates.csv` 和 `action_eval_steps.csv` 分别保留未标准化 GAE 贡献、实际应用更新的梯度对照以及逐动作目标/实测运动。训练已停于第十轮。

### 联合对齐领奖后的保持失效（离线归因）

输入为 `bd202fc` 对应的归档。十轮训练中有 57 个物理回合实际领到联合对齐奖励。第十轮八个确定性评估 seed 中七个合法交接，各执行 255 步并超时，合计 1,785 步。36086、36090 在 reset 消费了里程碑，其余五个执行中未领奖。因此训练归档回答「领奖后发生了什么」，评估 NPZ 可逐步区分 Actor 命令、OSC 目标和实测运动。两批轨迹的动作分布不同。

**训练领奖后窗口。** 起点为首次实际发奖的物理子步，+N 为发奖动作之后第 N 个动作末。`train_windows.csv` 保留所有 57×4 个窗口、每个可见窗口的物理时间和分母。以下 Z 为有符号轴向残差，减少表示朝插入方向移动；XY 为横向误差范数。表中变化量相对领奖时刻，单位 mm。

| 领奖后动作 | 可观测回合 | 此前曾离开联合几何区域 | 该动作末仍满足联合几何及夹持安全条件 | 可反解位置的回合 | 反解子集平均 ΔZ / ΔXY | 全部可见回合平均 ΔZ 的界 | 全部可见回合平均 ΔXY 的界 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +1 | 57 | 23 | 36 | 36 | −0.007 / +0.001 | [−0.0551, +0.0191] | [−0.0404, +0.0534] |
| +5 | 56 | 43 | 20 | 39 | −0.040 / +0.047 | [−0.0749, −0.0123] | [+0.0164, +0.1140] |
| +10 | 56 | 55 | 8 | 32 | −0.060 / +0.147 | [−0.1350, −0.0475] | [+0.0637, +0.2064] |
| +20 | 54 | 54 | 5 | 24 | −0.236 / +0.156 | [−0.2530, −0.1400] | [+0.0537, +0.2491] |

训练 NPZ 保存了实发动作、OSC 目标、动作前力臂、逐子步合格位和**首次发奖时锁存**的几何误差。对于相邻目标，若平移和旋转两个有界参考都明确饱和，可以反解动作前的 TCP 与 Plug 原点。具体做法是从当前目标扣除实发命令得到有界基准，再沿「上一目标到本次基准」的方向撤销有界残差。反解要求基准与上一目标可分辨地相差超过 0.01 mm 和 0.01°。在 23 个有独立归档读数的训练动作末核对，Z 或 XY 的最大偏差为 0.000040 mm。另用评估真实位姿构造双限幅的解析输入核对公式。不能唯一反解的位置使用 0.10 mm / 0.10° 上限、实测力臂及已知几何区间给界；反解值另留 0.001 mm 数值余量。表中全体均值界已向外取整，反解子集以限幅状态筛选，不能视为随机样本。

训练缺少逐动作实测手内朝向与接触力，OSC 目标四元数也不能给出实际 Plug 姿态。四个窗口中仅两条记录恰与归档的最小绝对轴向残差快照重合。80063 在 +1 时横向变化 −0.0209 mm、旋转误差变化 +0.0507°；80165 在 +20 时分别为 −0.0867 mm、+0.1123°。两者的轴向残差绝对值为 0.0094 和 0.0312 mm。+5/+10 没有精确旋转读数，无法给出各窗口的全体平均旋转变化。界、精确快照与反解值在 CSV 分列。10,872 条领奖后动作中，3,155 条能在相邻两端反解位置，其横向内收投影平均为目标 −8.81 µm、实测 +4.67 µm。这批随机探索中的双限幅动作与下面的确定性评估表现不同，不能用七条评估替代全部训练动作做旋转归因。

56/57 个领奖回合曾离开几何区域，在这 56 个回合中首次离开的动作偏移中位数为 3。已结束的 41 个回合有 3 个严格成功（领奖后第 4、19、23 个动作）、37 个超时、1 个持物相对运动越界。16 个在训练结束时仍未完结。53/57 个回合领奖后实际采样的平均 Z 命令为负，56/57 个回合的平均确定性 Z 命令为负。37 个超时回合中有 33 个在领奖后取得净轴向推进。

**第十轮确定性动作。** 将 Plug 目标和实际位移分别投影到动作前误差的内收方向，XY 使用二维误差，旋转使用 SO(3) 对数误差。正值表示纠偏。每个动作保留归一化原始命令、限幅后的 Plug 命令、含 bounded-reference 的 Plug 目标增量、实发 OSC TCP 目标、下一帧实测 TCP/Plug 增量及残差。1,785 个动作的统一幅度系数均为 1。以下分类使用含参考记忆的目标。任一方向的投影绝对值 ≤1 µm 或 ≤0.001° 时归入「方向未分清」，其中也包括切向运动，另一个轴仍可具有明确方向。门槛用于方向统计，未作为传感器标定噪声。

| 目标类别 | 动作数 | 原始命令 XY / 旋转 | 含参考目标 XY / 旋转 | 实测 XY / 旋转 | 三维位置 / 旋转跟踪残差 | 检出接触的动作 |
|---|---:|---:|---:|---:|---:|---:|
| 同时纠偏 | 20 | +0.50 / +0.00058 | +3.73 / +0.00338 | +0.47 / +0.00071 | 7.60 / 0.01087 | 0 |
| 仅横向纠偏 | 598 | −0.59 / −0.00215 | +1.97 / −0.00847 | −0.59 / −0.00215 | 4.78 / 0.00768 | 4 |
| 仅旋转纠偏 | 0 | — | — | — | — | — |
| 两者均向外 | 314 | −0.42 / −0.00180 | −3.01 / −0.00667 | −0.27 / −0.00183 | 5.90 / 0.00721 | 51 |
| 方向未分清 | 853 | −0.87 / −0.00190 | +0.41 / −0.00731 | −0.87 / −0.00195 | 4.32 / 0.00738 | 14 |

表内距离单位为 µm、角度为 °，分组均值按动作计算。两项门槛同时减半或加倍，明确同时纠偏的动作分别为 30 或 11。完整逐轴量、真实 TCP 目标、轴向深度、区间载荷和手内运动见 `eval_actions.csv`，按类别和 seed 的均值见 `eval_groups.csv`。

- **横向目标与实测之差。** 原有 77.1% 目标内收、12.0% 实测内收统计仅判正负，逐步复算一致。加入幅度判定后，640 步有明确内收目标，其中实测 8 步明确内收，582 步径向位移在 ±1 µm 内，50 步明确向外。这 640 步的平均内收投影从原始 Actor 的 −0.53 µm，经参考记忆变为 +2.08 µm，实测为 −0.53 µm。将实测与目标位置相减，TCP 平移跟踪项为 +1.14 µm，TCP 姿态跟踪偏差经手内力臂映射为 −3.75 µm，手内平移变化项约 0.00 µm。三项逐动作相加与实际残差一致。目标较小、实际径向响应常低于分辨线；在平均残差上占主导的是姿态跟踪经力臂产生的位移。
- **旋转目标本身的方向。** 旧口径只有 2.7% 目标内收。新口径下原始 Actor 有 1,581 步明确向外，含参考目标有 1,705 步明确向外。在后者上，原始旋转内收投影平均 −0.00204°，加入参考后 −0.00786°，实测 −0.00206°。把手内朝向固定为该步步前值，仅代入下一帧实测 TCP 朝向，得到 −0.00204°。这些轨迹中，大部分旋转偏差在策略给出的命令上已出现，参考记忆进一步放大目标向外分量。
- **推进与接触。** 1,530 步原始 Z 命令向下超过 1 µm，实测 Z 平均下降 1.85 µm，同一步 XY 误差平均增长 0.64 µm、旋转误差增长 0.00197°。多轴命令同时变化，离线记录只能确认伴随关系。按该动作内 Plug–Socket 合力或法向载荷和峰值超过 0.0001 N 计，只有 69 步检出载荷，峰值分别为 0.04485 N 和 0.03983 N。其余 1,716 步仍出现目标横向平均内收 0.66 µm、实测平均向外 0.66 µm。抓持参考点逐步位移中位数为 0.324 µm，相对 reset 的最大位移 2.12 µm、手内转角最大 0.0492°。这些数据不支持用持续孔壁载荷或明显持物滑移解释七例的整体趋势。训练阶段缺少逐步力和手内运动，个别接触动力学成因仍未分离。

**事件历史的可观测性。** Actor 175 维输入和 Critic 49 维状态分支都没有显式的 `alignment_claimed` 和 `alignment_ticks`。Critic 的 `settled_ticks/24` 针对更严格的最终成功条件，和中间门槛的五子步计数不同。Actor 的因果触觉历史可能包含线索，但没有提供整回合的领奖锁存位。57 个领奖回合中，24 个此后在合格中断后又连续满足五子步，共 43 段。已消费的事件后续不会再付 +1；这说明相似几何区域的后续奖励确实依赖历史。现有轨迹没有在固定物理状态和动作下只改变锁存位的配对价值结果，因而无法量化它对 Critic 偏差或 Actor 保持能力的因果影响。

复现命令（项目目录，`pose2insert` 环境）：

```bash
python scripts/alignment_hold.py
```

输出位于 `~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-plug-action-alignment-v1/alignment-hold-offline/`。`train_actions.csv`、`train_episodes.csv`、`train_windows.csv`、`train_window_summary.csv` 分别记录逐动作、逐领奖回合、逐窗口和窗口汇总；`direction_sensitivity.csv` 保存方向分辨线敏感性。全部结果来自原有训练及评估归档。

### Plug-centric 横向和旋转命令的反馈与物理响应

第十轮 `oracle-bridge-plug-action-alignment-v1/round_10.pt` 的 Actor 在七个交接 seed 上给出的 XY 命令范数平均 **1.017 µm**，旋转平均 **0.00262°**。真实动作前观测中，每一帧的旋转命令都保持 Rx 正、Ry 负、Rz 负。两种相反误差方向的真实脉冲检查则表明，正确的较大命令可以同时引起横向、旋转和轴向运动。物理响应需要多个策略周期。

**误差符号切换。** 使用归档 RGB、实际动作历史、原冻结 Encoder 和 30 帧因果窗口重建 1,785 个动作前的 z。原权重重放压缩前均值与归档最大绝对差为 5.4×10⁻⁹。局部反事实固定同帧实测 TCP、关节、上一 TCP 动作、z 和有界参考误差；在 F 中指定 Plug 原点和旋转对数向量，反解自洽的手内变换，再经现有 Actor 计算手内 pose、目标 TCP 和显式 TCP 误差。单独改变一个装配误差分量，同时保留其余五项。该切片测量冻结触觉特征下的输入响应；真实移动整只手时，关节、触觉和历史也可一起改变。用此路径重建原状态，均值误差最大 1.7×10⁻⁸。含参考记忆的 Plug 目标用生产路径的四元数增量生成，与归档 OSC 目标组合后逐轴核对，最大平移偏差 0.0019 µm、角度偏差 0.00000028°。

| 改变的误差分量 | 误差取值 | 原始对应命令，负误差 / 正误差 | 含参考的对应目标，负误差 / 正误差 | 同轴局部导数均值 |
|---|---:|---:|---:|---:|
| X | ±0.15 mm | +0.610 / +0.593 µm | +1.612 / +1.595 µm | −0.0568 µm/mm |
| Y | ±0.15 mm | −0.766 / −0.763 µm | +1.381 / +1.384 µm | +0.0130 µm/mm |
| Rx | ±0.25° | +0.001007 / +0.001295° | +0.005327 / +0.005615° | −0.000178 °/° |
| Ry | ±0.25° | −0.001379 / −0.001393° | −0.004919 / −0.004933° | −0.0000273 °/° |
| Rz | ±0.25° | −0.001780 / −0.001793° | −0.006581 / −0.006594° | −0.0000258 °/° |

每个状态都成对测试 XY 的 ±0.05/0.15/0.30 mm 及三个旋转分量的 ±0.10/0.25/0.50°。五个轴、三个幅度、每组 1,785 对，**原始 Actor 对应轴换向次数全部为零**。X 有微弱负反馈，但 ±0.15 mm 仅改变约 0.017 µm 的命令，远小于约 +0.60 µm 的偏置。Rx 的局部导数和有限跨区响应符号不同，±0.25° 的 1,600 对输入跨过手内四元数 w≥0 的换符号边界；两侧仍输出正 Rx。七条真实轨迹中，仅 50/1,785 步原始旋转命令向内，含记忆后为 49/1,785 步（严格按内积符号）。其中 69 步有可检出 Plug–Socket 载荷，原始和含记忆旋转均为 0/69 向内。逐帧完整 6×6 Jacobian 分别按压缩前均值、执行尺度下的 tanh(mean) 保存。导数包含跨轴项；上表只摘同轴均值。

**有限物理脉冲。** 预定 36084、36090，各八次真实 bridge reset。16/16 完成交接。每次执行一个零动作、一个指定脉冲、四个零动作，每动作五个物理子步，共 96 动作、480 子步。GT 只确定脉冲时刻应朝哪个 F 系方向纠偏；使用原 Plug-to-TCP 映射、bounded-reference、OSC 和全部保护。36084 的实际横向纠偏主要向 +Y，旋转纠偏的主要分量向 −Ry/+Rz；36090 的横向朝 −X/−Y，旋转主要向 +Ry/−Rz。36084 各次首帧轴向残差为 537.1–545.1 µm、横向 208.5–209.2 µm、旋转 0.3662–0.3676°；36090 对应为 398.3 µm、172.4 µm、0.2894°（显示精度内一致）。

下表为沿脉冲纠偏方向的**真实 Plug 位移扣除同 seed 零动作背景**。每格为脉冲末（第 5 子步）/ 随后四个零动作末（第 25 子步）。这是各脉冲相对自己动作前的变化再扣零动作组，36084 两组的微小首帧差异仍是限制。

| Plug 命令 | 36084 响应，5 / 25 子步 | 36090 响应，5 / 25 子步 |
|---|---:|---:|
| 横向 5 µm | +1.31 / +4.43 µm | +1.18 / +4.50 µm |
| 横向 20 µm | +4.92 / +17.93 µm | +4.62 / +17.75 µm |
| 横向 50 µm | +11.76 / +44.83 µm | +11.74 / +44.45 µm |
| 旋转 0.005° | +0.00089 / +0.00346° | +0.00029 / +0.00341° |
| 旋转 0.020° | +0.00379 / +0.01473° | +0.00299 / +0.01192° |
| 旋转 0.050° | +0.00995 / +0.03488° | +0.00827 / +0.03064° |
| 混合，XY +20 µm、旋转 +0.020°、Z −20 µm | XY +5.62 / +17.84 µm；旋转 +0.00421 / +0.01432°；Z −1.20 / −18.86 µm | XY +6.86 / +19.67 µm；旋转 +0.00360 / +0.01312°；Z −2.48 / −19.88 µm |

零动作组相同时段本身有运动。36084 的 XY 径向为 −1.17 / −1.55 µm、旋转 +0.00107 / +0.00084°；36090 为 −2.00 / −1.89 µm、−0.00196 / −0.00262°。36090 的 5 µm 和 0.005° 脉冲在第 5 子步**未扣背景的实测**仍分别向外 0.83 µm、0.00166°。增至 20 µm、0.020° 后两个 seed 在第 5 子步的绝对实测均朝纠偏方向。20 µm 横向脉冲前五个子步的扣背景轨迹分别为 [0.27, 1.38, 2.62, 3.85, 4.92] 和 [0.07, 0.72, 1.96, 3.27, 4.62] µm。这里能分辨小命令的增量作用，也能看到它在一个周期内被背景运动盖过；两例无法标定普适的死区或硬阈值。

**参考记忆与实际跟踪。** 混合脉冲的原始横向目标均为 20 µm，计入参考记忆后分别为 20.59、18.88 µm。紧接着第一个零动作，两个 seed 仍有 16.39、12.98 µm 的横向目标，旋转目标为 0.01593、0.01648°。这解释了为何停止输入后实际 Plug 仍朝原脉冲方向继续移动。以 36090 的纯 0.05° 脉冲为例，第 5 子步横向跟踪差分解为 TCP 平移 +28.23 µm、TCP 姿态误差通过力臂 −23.46 µm、手内平移变化 −0.57 µm。大项抵消后仍有可测横向余量。纯旋转第 5 子步实测 TCP 旋转沿纠偏方向为 0.01016°、0.00723°，Plug 分别为 0.01102°、0.00631°。主要短时滞后已出现在 TCP。原始载荷、夹持相对运动、真实 OSC 目标、每一子步的 TCP 与 Plug 位姿均已保留。两 seed 全部脉冲及后续保持的 Plug–Socket 合力/法向峰值为 0 N，双指各自载荷均超过 2.54 N，保护终止为零。有载子组样本数为零，不能外推到承载侧壁。

**归因。** 当前策略在测试的几何切片上有导数，却没有形成足以越过动作偏置的换向反馈。执行链在两个无孔壁载荷的代表状态能跟踪给对方向的较大单轴和混合命令；一个 48 Hz 周期只实现部分目标。微小命令、参考记忆和 TCP 转动经力臂带来的横移共同影响下一帧实测。该证据支持把策略的反馈方向与幅度列在首位，同时保留短时跟踪对小动作表现的解释。它没有识别出一个应当统一放大动作的倍数。

复用已有归档执行 `python scripts/feedback_00015.py actor` 和 `python scripts/feedback_00015.py physics`。输出在 alignment 实验的 `feedback-response-v1/`。其中 `actor_response.npz` 保存逐状态 Jacobian、固定输入和反事实命令，`actor_pairs.csv`、`actor_jacobian.csv`、`actor_directions.csv` 汇总动作响应。`pulses.jsonl` 为真实子步记录，`physical_ticks.csv`、`physical_summary.csv`、`physical_contact_groups.csv` 分别按子步、seed/幅度、阶段/接触状态统计。新目录中独立复现物理采集：

```bash
n="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-plug-action-alignment-v1"
o="$n/feedback-response-replay"
python scripts/run_00015.py --headless --enable_cameras \
  "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" \
  --action-profile plug-centric --execution-mode bounded-reference --privileged-actor \
  --progress-reward --reward-profile joint-alignment --success-terminal --reset-distribution bridge \
  --joint-ppo near-hole-parallel-evaluate --checkpoint "$n/round_10.pt" \
  --eval-seeds 36084 36090 --oracle-control plug-pulses --result-dir "$o"
python scripts/feedback_00015.py physics --result-dir "$o"
```

### 18 维任务相对状态的 Plug-centric Actor

`oracle-bridge-task-relative18-v1` 复用 `oracle-bridge-plug-action-alignment-v1/round_00.pt` 的 Critic、Encoder、Decoder 与采样随机流。唯一的新 Actor profile 是 `task-relative-18`。策略按顺序读取以下三组观测：

1. 从动作前同帧 TCP 和手内 pose 计算的 Plug 装配误差，XYZ 按 0.15、0.15、0.20 mm 归一化，SO(3) Log 三个分量按 0.25° 归一化。00015 的装配目标为 Fixture 系单位变换。
2. 原六维有界参考误差。
3. 原 low 第 15–20 列（从零计数），即上一条实际下发的归一化 TCP 命令。

Actor 为 18→256→256→128→6，沿用 SiLU、tanh Gaussian 和 Plug-centric 执行。全部 mean 参数使用独立 CPU 种子 180051 重建，末层使用 gain=0.01 的正交初始化和零偏置，六维初始标准差均为 0.15。源权重的两个 Adam 均为空；新实验继承空状态和种子起点 80001 的训练流。原冻结感知仍按既有流程执行，Actor 的 18 列中不含 z、关节角或绝对位姿。原 joint-alignment 奖励和成功终止、49 维 Critic、64 槽及 PPO 更新设置沿用对照。

初始化时在旧评估的 1,785 个动作前观测上与独立矩阵乘法、SciPy 旋转向量核对，六项归一化误差的最大绝对差为 0.000177；另检验了 X/Y/Z/Rx/Ry/Rz 正负单位误差、q 与 −q 等价性以及实发 TCP 动作的历史对齐。对七个交接 seed 每条轨迹等距选八个原始状态，逐轴比较向内与向外的等幅几何扰动。平移最多 10 µm，旋转最多 0.02°，靠近零误差时取该分量绝对值的一半。以下为同一起点「向内奖励减向外奖励」的均值。每轴均为 56 对，672 个扰动末态及其起点全部低于 SAPU 高穿透门限。

| 轴 | SDF/SAPU | 轴向 Pose Progress | 横向 Pose Progress | 旋转 Pose Progress | 连续奖励合计 | 向内更高 |
|---|---:|---:|---:|---:|---:|---:|
| X | +0.00171 | 0 | +0.00547 | 0 | +0.00719 | 53/56 |
| Y | +0.00506 | 0 | +0.00888 | 0 | +0.01395 | 55/56 |
| Z | +0.00231 | +0.00786 | 0 | 0 | +0.01017 | 55/56 |
| Rx | +0.00369 | 0 | 0 | +0.00537 | +0.00906 | 51/56 |
| Ry | +0.00131 | 0 | 0 | +0.00629 | +0.00760 | 50/56 |
| Rz | −0.00002 | 0 | 0 | +0.01045 | +0.01044 | 56/56 |

Pose Progress 在有效样本上的纠偏方向一致。SDF/SAPU 在个别姿态下反向，16 对连续总奖励未偏好纠偏。此检查只计算静态几何反事实；五子步里程碑和最终成功仍按真实物理轨迹独立结算。

在项目环境复现（从空的新实验目录开始，已有第零轮时跳过初始化）：

```bash
o="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --progress-reward --privileged-actor --action-profile plug-centric --execution-mode bounded-reference
      --success-terminal --reward-profile joint-alignment --reset-distribution bridge)
# 仅全新实验目录使用 init。本次重跑复用首次运行原件 round_00.pt。
python scripts/task_relative_00015.py init
python scripts/check_task_relative_save.py "$o/round_00.pt"
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$o" --resume \
  --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
for j in 05 10; do
  python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --checkpoint "$o/round_$j.pt" \
    --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$o/eval$j"
done
python scripts/task_relative_00015.py results
```

#### 第一次运行的中断与已完成数据

第一次运行已完成五批真实采集和更新。训练器在第 5 轮首次保存完整权重时引用了已经释放的源 checkpoint 字典，触发 `UnboundLocalError`。训练进程退出前已经写入五份动作 NPZ 并输出全部五轮 `FAST_UPDATE`，常规 `updates.csv` 写到第 4 轮。此次运行只留下第零轮可恢复权重，未产生训练后八 seed 的评价。原始产物完整保存在同级目录 `oracle-bridge-task-relative18-interrupted5-v1/`。

| 18D 已完成轮 | 实发动作 | Actor / Critic 优化步 | 首次联合对齐 | 严格成功 | 更新后 Critic EV |
|---|---:|---:|---:|---:|---:|
| 1 | 4,155 | 72 / 284 | 23 | 2 | 0.016 |
| 2 | 4,096 | 64 / 256 | 2 | 0 | 0.071 |
| 3 | 4,151 | 72 / 288 | 0 | 0 | 0.108 |
| 4 | 4,133 | 76 / 292 | 7 | 0 | 0.074 |
| 5 | 4,131 | 72 / 280 | 13 | 4 | 0.014 |

共 20,666 个动作，Actor 复用 82,664 个样本次，356 次更新；Critic 更新 1,400 次。满批旧 log-prob 重放最大误差 9.54×10⁻⁷，冻结的 Encoder/Decoder 参数变化为零。采集累计 1,007.3 秒，优化累计 5.5 秒。成功邻域、横向、旋转、联合四类已结束回合的严格成功分别为 1/9、3/22、2/23、0/16，其他跨批未结束回合没有计为失败。175 维基线前五轮采集 20,533 个动作、2 次探索成功。18 维的 6 次探索成功均来自随机策略采集。

前五轮均无 KL 停更。18 维 Actor 的 235/356 次更新触发梯度裁剪，对照为 179/344。按动作数加权的 minibatch 平均 KL 为 0.00303，clip fraction 为 3.43%。压缩前均值 RMS 为 0.00884，实采噪声 RMS 为 0.15041；第五轮开始时逐轴探索标准差 0.14972–0.15021。按固定旧价值、bootstrap 和终止掩码计算，Success 奖励对原始 GAE 的直接贡献 RMS 为 0.4387，原始 GAE 总 RMS 为 0.4801；两者之比不能解释为梯度贡献百分比。

同一组 1,785 个真实状态的训练前探针中，X/Y 的 ±0.15 mm 和 Rx/Ry/Rz 的 ±0.25° 分别反转时，五个同轴命令的正确双向换向均为 0/1,785。Y 有 118 对随误差换向，但方向为向外。X、Y 的平均动作偏置分别为 +0.237、−0.133 µm；Rx/Ry/Rz 分别为 −0.000201、−0.000170、−0.000173°。每轴多个幅度的正反向幅值、每个状态的完整 Jacobian 和均值见 `feedback_pairs.csv`、`feedback_jacobian.csv`、`feedback_initial.npz`。这些结果只描述随机初始化策略。动作归档未包含恢复五轮模型和 Adam 所需的完整训练输入与优化状态，因此无法重建训练后相同观测的反馈或确定性物理成功率。首次中断运行未能回答训练后的反馈问题。

保存代码已改为在释放源 checkpoint 前单独取出初始化种子；用 18D 与历史 175D 的第零轮状态分别验证了修正后的元数据取值、临时序列化和重读。`python scripts/task_relative_00015.py partial` 可查看已归档的中断运行统计。

#### 从原始第零轮重跑与恢复

恢复前，对原实验目录中的权重、临时文件和 `joint.pt` 的实际指向进行了核查。唯一能用 `weights_only=True` 读回的权重是第 0 轮，两套 Adam 均为空，累计动作数为零。原目录整体迁移到 `oracle-bridge-task-relative18-interrupted5-v1/`。规范路径使用逐字节相同的 18D `round_00.pt` 重新开始，Actor 初始化种子 180051 及原有训练随机状态随文件保留。首次五批数据独立计数。

18D 路径在每轮更新结束后写入临时文件，刷盘并以 `weights_only=True` 读回。检查模型、Adam 步数与矩张量形状、轮号、累计动作、配置和各槽随机状态后，原子发布轮次文件，再原子更新 `joint.pt`。同一个 `--resume --rollouts 10` 命令会补齐到本实验总轮次 10；进程重启时重新建立物理现场。采集前在实验文件系统的临时子目录用真实 18D 权重、模拟的更新计数和 Adam 缓冲完成读写验证，故意提交进度不符的下一轮后，原链接与可加载状态保持完好。

**重跑的十轮训练。** 每轮按「实发动作 / 首次联合对齐奖励 / 严格 Success」记录，依次为 4155/23/2、4096/2/0、4151/0/0、4133/7/0、4131/13/4、4151/0/1、4142/6/1、4126/11/4、4128/18/13、4139/5/5。前五轮重新采集的槽位、seed、物理步索引、压缩前样本及 Plug 策略动作均与中断归档逐项相同。第 1–10 轮权重均经磁盘读回，冻结的 Encoder、Decoder 张量逐项等于原始第 0 轮。

| 十轮训练量 | 175D 对照 | 18D 重跑 |
|---|---:|---:|
| 实发动作 / Actor 样本次 | 41,255 / 165,020 | 41,352 / 165,408 |
| Actor / Critic 更新 | 708 / 2,800 | 716 / 2,824 |
| 联合对齐奖励 / 严格成功 | 57 / 5 | 85 / 30 |
| 严格成功 / 已结束回合 | 5/139 | 30/156 |
| 成功邻域、横向、旋转、联合组的成功/完结 | 2/27、3/44、0/41、0/27 | 16/35、6/46、5/43、3/32 |
| 梯度裁剪次数 / Actor 更新 | 443/708 | 361/716 |
| KL / clip fraction（逐轮按动作数加权） | 0.00394 / 4.85% | 0.00249 / 2.61% |
| 第 5 / 10 轮更新后 Critic EV | 0.028 / 0.426 | 0.014 / 0.187 |
| 累计采集 / 优化墙钟秒 | 1,967.5 / 10.4 | 2,032.9 / 11.0 |

18D 压缩前均值和实际探索噪声的逐轮 RMS 加权均值为 0.01319、0.15027。逐轮的探索标准差、样本复用、成功片段参与更新量和 GAE 分项见 `optimization_compare.csv`，各类交接和结束分母见 `group_compare.csv`。每个回合从自己的首次事件计数，跨批仍在运行的回合不进入完结分母。

**相同输入上的反馈。** 固定 175D 对照评估归档的 1,785 个动作前状态，保持每帧参考误差、上一实发 TCP 命令及其他输入。每次只翻转一条装配误差轴，175D 同步重构相应手内 pose 和 TCP 派生输入。18D 在其实际编码的同一物理状态上施加扰动，原点重放核对原始确定性命令。下表每格为「负误差下命令为正且正误差下命令为负 / 两侧命令均超过方向分辨线」的状态比例。分辨线为平移 1 µm、旋转 0.001°。X、Y 翻转 ±0.15 mm，旋转轴翻转 ±0.25°。

| 权重 | X | Y | Rx | Ry | Rz |
|---|---:|---:|---:|---:|---:|
| 175D 第 0、5、10 轮（各自） | 0/0% | 0/0% | 0/0% | 0/0% | 0/0% |
| 18D 第 0 轮 | 0/0% | 0/0% | 0/0% | 0/0% | 0/0% |
| 18D 第 5 轮 | 46.7/37.6% | 100/100% | 94.5/42.7% | 13.6/0% | 66.6/22.9% |
| 18D 第 10 轮 | 85.5/83.9% | 100/100% | 21.3/14.8% | 3.5/0% | 52.7/41.0% |

第 0 轮 18D 的 Y 命令有 118 对向外换向。表中其余轮次在这些指定幅度处发生的符号翻转均朝向纠偏。相同探针上的 18D 原始确定性命令平均范数（XY µm / 旋转 °）从 0.298/0.000318 升至第 5 轮的 6.29/0.00264、第 10 轮的 27.35/0.00884；175D 对应为 1.56/0.00201、2.01/0.00334、1.02/0.00262。第 10 轮 18D 的六轴压缩前 mean RMS / 探索标准差依次为 0.161、0.209、0.519、0.068、0.053、0.090；训练最后一个 minibatch 逐轴标准差范围为 0.14944–0.15036。十轮没有 KL 停更，全批行为概率重放的最大 log-prob 差为 1.20×10⁻⁶ 以内。

| 18D 探针轴 | 第 5 轮平均偏置 / 半响应 | 第 10 轮平均偏置 / 半响应 |
|---|---:|---:|
| X (µm) | +6.18 / +5.86 | +14.85 / +30.58 |
| Y (µm) | −0.41 / +3.81 | +3.42 / +16.40 |
| Rx (°) | +0.000318 / +0.001450 | +0.005162 / +0.002697 |
| Ry (°) | +0.000452 / +0.000194 | −0.002444 / +0.000362 |
| Rz (°) | −0.001314 / +0.001942 | −0.003761 / +0.004694 |

偏置取正负误差两条同轴命令的平均；半响应取负误差命令减正误差命令，再除以二。第 10 轮平均局部 Jacobian 的六个对角项为 −200.04、−115.84、−211.39、−0.0110、−0.0016、−0.0189（命令 µm、° 对误差 mm、°）。跨轴耦合仍清晰，例如 Y 误差对 X 命令约 −61.17 µm/mm，X 误差对 Ry 命令约 +0.0261 °/mm。Ry 的平均导数朝纠偏方向，但它抵不过偏置，固定幅度翻转的可分辨率仍为零。每个 checkpoint 的完整 6×6 Jacobian、逐状态分布、多种误差幅度和未阈值化的计数见 `feedback_jacobian.csv`、`feedback_pairs.csv` 和 `feedback_*.npz`；175D 第十轮原始矩阵沿用对照的 `feedback-response-v1/actor_response.npz`。这些输入探针没有产生新的物理转移。

**确定性物理回归。** 表中数字为从交接起计的首次严格成功动作。36081 两次均在策略接手前因实际横向误差约 0.0829 mm 超过成功邻域 0.08 mm 交接上限被拒绝。七个已交接回合中，两份 18D 权重均有两例在 reset 消费联合对齐、五例在策略阶段首次获得奖励，获奖后都未再离开对齐区。两个权重的策略阶段均无安全保护终止。第 5 轮 36085 虽然领奖，末态旋转仍为 0.270°，在 255 步时超时。

| Bridge seed | 类别 | 175D 第 10 轮 | 18D 第 5 轮 | 18D 第 10 轮 |
|---|---|---:|---:|---:|
| 36081 | 成功邻域 | reset 拒绝 | reset 拒绝 | reset 拒绝 |
| 36086 | 成功邻域 | 超时 | 12 | 9 |
| 36082 | 横向 | 超时 | 23 | 11 |
| 36083 | 横向 | 超时 | 16 | 10 |
| 36085 | 旋转 | 超时 | 超时 | 50 |
| 36087 | 旋转 | 超时 | 118 | 49 |
| 36084 | 联合 | 超时 | 167 | 46 |
| 36090 | 联合 | 超时 | 17 | 11 |

| 物理量 | 175D 第 10 轮 | 18D 第 5 轮 | 18D 第 10 轮 |
|---|---:|---:|---:|
| 严格成功 / 尝试；成功 / 合法交接 | 0/8；0/7 | 6/8；6/7 | 7/8；7/7 |
| 实际执行动作 | 1,785 | 608 | 186 |
| 末态平均绝对轴向 / 横向 (µm) / 旋转 (°) | 71.3 / 301.6 / 0.710 | 73.7 / 94.0 / 0.160 | 27.9 / 37.6 / 0.167 |
| 原始 Plug 命令使 XY / 旋转 / 两者同时内收 | 1.6 / 0.1 / 0.0% | 20.2 / 20.1 / 7.2% | 45.7 / 84.9 / 35.5% |
| 加上参考记忆后的目标内收 | 34.6 / 1.4 / 1.0% | 21.4 / 75.2 / 14.1% | 47.3 / 78.0 / 31.2% |
| 实测 Plug 运动内收 | 1.5 / 0.4 / 0.2% | 20.6 / 25.5 / 7.9% | 49.5 / 71.0 / 31.7% |
| 首次入轴向容差前 / 之后的平均原始 Z 命令 (µm) | −1.65 / −1.77 | −39.39 / −2.43 | −79.07 / −5.13 |

物理内收取动作前后 XY 误差范数降低超过 1 µm、旋转测地角降低超过 0.001°。各策略在自己的实测轨迹上计数，成功即停止；1,785 状态探针另外提供相同输入下的配对比较。实测轴向绝对残差下降超过 1 µm 的动作中，同时出现 XY 或旋转明确恶化的比例分别为 1,262/1,428（约 88.4%）、16/108（14.8%）、31/100（31.0%）。第十轮首次进入轴向容差后的 143 步，实际 XY 与旋转平均每步继续缩小 1.96 µm 和 0.00210°。七个末态均完成严格保持条件；各步原始/目标/实测方向与各 seed 首次进入松对齐、领奖、丢失、到达轴向容差及严格成功时刻见 `eval_motion.csv`、`eval_outcomes.csv` 及 `eval05/`、`eval10/`。两组完整评估进程各约 3 分 25 秒、2 分 2 秒。

在固定 Bridge 回归上，18D 策略表现出可执行的横向纠偏、到位减速和多轴协同，随机成功也转化为确定性成功。第十轮横向平均幅度超过既有两个 seed 的 20 µm 物理脉冲，平均旋转低于其 0.02° 脉冲；这两项脉冲提供量级参考，不能据此标定通用执行死区。旋转各轴换向能力不均，Rx 可分辨换向比第 5 轮下降，Ry 仍无可分辨双向纠偏。固定 seed 成功支持这个任务相对表示；同时移除触觉潜变量、关节和绝对位姿，并独立初始化 Actor，因此不能把差异单独归于输入维数。回归仅覆盖当前 Oracle Bridge 分布。

### 47D Actor：仅移除冻结的触觉特征

`oracle-bridge-no-tactile47-v1/` 从 `oracle-bridge-plug-action-alignment-v1/round_00.pt` 初始化。输入为原 precision Actor 的第 128–174 列（从零计数），顺序为关节角 7、当前 TCP 7、目标 TCP 7、显式 TCP 误差 7、上一实发 TCP 动作 6、同帧手内 pose 7、有界参考误差 6。首层复制原权重的 `[:,128:175]` 及原偏置，其余 Actor 参数含 log-std、49D Critic、Encoder、Decoder、空 Adam 和训练 RNG 均继承。RGB 和历史 Encoder 仍运行，47D Actor 的线性层只接收上述几何和历史量。输入、训练和评估的 observation profile 为 `precision-no-tactile-47`。

在相同 1,785 个归档动作前状态上逐列核对了 47 维输入。以真实压缩前采样核对概率时，47D 与将 z 置零的原 175D Actor 的 mean、tanh(mean)、log-prob 和 log-std 最大差均为 0。175D 对照在自身训练和物理评估时继续使用实际 z。64 槽、采样 seed 起点 80001、Bridge 分布、Plug-centric 动作与映射、奖励、优化配置及严格成功终止沿用对照；每轮验证并原子发布完整 checkpoint。

在项目环境中复现，新建第零轮仅运行一次。第 5 轮的 175D 对照使用既有权重补评，结果留在新目录，18D 两轮及 175D 第 10 轮使用已有归档。

```bash
root="$HOME/.cache/pose_while_inserting/joint-ppo"
o="$root/oracle-bridge-no-tactile47-v1"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --privileged-actor --progress-reward --success-terminal --reward-profile joint-alignment
      --reset-distribution bridge --action-profile plug-centric --execution-mode bounded-reference)
seeds=(36081 36086 36082 36083 36085 36087 36084 36090)
python scripts/task_relative_00015.py init --no-tactile47
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --train-dir "$o" --resume \
  --num-envs 64 --rollouts 10 --rollout-actions 4096 --online-batch 8 --fragment-batch 4
for j in 05 10; do
  python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate \
    --checkpoint "$o/round_$j.pt" --eval-seeds "${seeds[@]}" --result-dir "$o/eval$j"
done
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate \
  --checkpoint "$root/oracle-bridge-plug-action-alignment-v1/round_05.pt" --eval-seeds "${seeds[@]}" --result-dir "$o/baseline175_eval05"
python scripts/task_relative_00015.py results --no-tactile47
```

**等预算训练。** 47D 共 41,333 个真实动作、165,332 个 Actor 样本次，每个动作参与四遍更新。每轮实际动作依次为 4,101、4,154、4,133、4,127、4,159、4,148、4,145、4,105、4,141、4,120；采集累计 2,000.0 秒，优化累计 11.1 秒。十轮的完整权重均经 `weights_only=True` 反序列化，核对四个模型、两套 Adam、轮号、累计动作、随机状态及训练配置。冻结的 Encoder 和 Decoder 在每个 checkpoint 中均与原件逐项相同。

| 十轮指标 | 175D | 47D | 18D |
|---|---:|---:|---:|
| 实发动作 | 41,255 | 41,333 | 41,352 |
| 探索严格成功 / 完结回合 | 5/139 | 11/144 | 30/156 |
| 首次联合对齐奖励 | 57 | 63 | 85 |
| Actor / Critic 更新次数 | 708 / 2,800 | 724 / 2,860 | 716 / 2,824 |
| Actor 原始梯度范数超过 1 | 443/708（62.6%） | 325/724（44.9%） | 361/716（50.4%） |
| 平均 KL / clip fraction | 0.00394 / 4.85% | 0.000707 / 0.195% | 0.00249 / 2.61% |
| 更新后 Critic EV，第 5 / 10 轮 | 0.028 / 0.426 | 0.010 / 0.106 | 0.014 / 0.187 |

KL 及 clip fraction 使用实际执行的 minibatch 并按样本次数加权。三组都完成十轮、均未因 KL 停更。随机探索与确定性指标分别统计；训练中跨批尚未结束的回合不计入完结分母。

**固定八 seed 物理回归。** 表中严格成功均使用原 24 子步保持和物理保护。36081 在全部分支均未通过首帧交接，计入八次尝试；已交接后未成功的回合均以时限结束。175D 第 5 轮为本次补评。

| 权重 | 成功 / 尝试（交接后） | 原始 Plug 命令 / 含参考记忆目标 / 真实运动的 XY 与旋转联合内收率 | 首次入轴向容差前 → 后的平均 Z 命令 (µm) |
|---|---|---|---|
| 175D 第 5 轮 | 0/8（0/7） | 0.2% / 0.3% / 0.6% | +2.08 → 未进入 |
| 47D 第 5 轮 | 1/8（1/7） | 0.3% / 1.8% / 3.1% | −14.53 → −11.22 |
| 18D 第 5 轮 | 6/8（6/7） | 7.2% / 14.1% / 7.9% | −39.39 → −2.43 |
| 175D 第 10 轮 | 0/8（0/7） | 0.0% / 1.0% / 0.2% | −1.65 → −1.77 |
| 47D 第 10 轮 | 2/8（2/7） | 0.2% / 1.4% / 6.2% | −9.58 → −6.48 |
| 18D 第 10 轮 | 7/8（7/7） | 35.5% / 31.2% / 31.7% | −79.07 → −5.13 |

联合内收要求横向距离缩小超过 1 µm 且旋转测地角缩小超过 0.001°，按各策略自己的动作数统计。47D 两次回归各执行 1,554、1,336 个动作；两轮都成功的 36086 为成功邻域，分别用 24、26 步。第十轮新增横向组 36083（35 步）。36082 虽在第十轮领到对齐奖励，后来又离开了对齐区。第十轮五个超时回合都曾进入轴向容差，但最终超过 CAD 目标 1.19–1.34 mm；旋转、联合组均未严格成功。47D 第十轮七个交接回合末态平均绝对轴向、横向、旋转误差为 0.936 mm、0.274 mm、0.443°。175D / 18D 第十轮对应为 0.071 / 0.028 mm、0.302 / 0.038 mm、0.710 / 0.167°。

**同一组 1,785 个动作前观测上的换向。** 正确双向要求负误差给正命令、正误差给负命令。下表进一步要求两侧命令均超过 1 µm 或 0.001°。X/Y 比较 ±0.15 mm，旋转比较 ±0.25°，单位为占全部配对状态的百分比。命令幅度为未加入参考记忆的确定性 Plug 命令平均范数。

| 权重 | X | Y | Rx | Ry | Rz | XY 幅度 (µm) | 旋转幅度 (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 175D 第 5 轮 | 0 | 0 | 0 | 0 | 0 | 2.01 | 0.00334 |
| 47D 第 5 轮 | 0 | 0 | 0 | 0 | 0 | 5.11 | 0.00320 |
| 18D 第 5 轮 | 37.6 | 100 | 42.7 | 0 | 22.9 | 6.29 | 0.00264 |
| 175D 第 10 轮 | 0 | 0 | 0 | 0 | 0 | 1.02 | 0.00262 |
| 47D 第 10 轮 | 0 | 0 | **68.6** | 0 | 0 | 3.52 | 0.00301 |
| 18D 第 10 轮 | 83.9 | 100 | 14.8 | 0 | 41.0 | 27.35 | 0.00884 |

47D 第 5 轮在五轴上即使只看符号也均无正确双向换向。第 10 轮 Rx 正确换向 1,446/1,785（81.0%），其中 1,225 对超过分辨线。其他四轴均为 0。第十轮 47D 在负/正误差下的平均原始同轴命令分别为 X +2.953/+2.946 µm、Y +0.279/+0.358 µm、Rx +0.002215/−0.001154°、Ry −0.000459/−0.000467°、Rz −0.000991/−0.001127°。完整偏置、各探针幅度、Jacobians 和逐步物理方向分别见 `feedback_pairs.csv`、`feedback_jacobian.csv`、`eval_motion.csv`。全批 log-prob 重放最大绝对误差为 1.43×10⁻⁶。47D 训练在成功邻域、横向、旋转、联合四类的探索成功/完结数为 2/25、6/46、2/43、1/30。

在本次相同预算与固定随机流的 Oracle Bridge 实验中，删除 z 改善了 Rx 反馈和部分 seed 的成功率，同时保留原 47 维几何特征仍不足以学到多轴协调与到位制动。18D 的横向反馈及确定性覆盖优势无法仅由删除 z 解释。实验测量的是冻结潜变量作为当前策略输入的效果；Encoder 表征质量、触觉对其他任务或预测 pose 的价值需要独立证据。固定开发 seed 和单条训练随机流也限制了泛化判断。

### 冻结 18D Actor 的控制位姿来源

`oracle-bridge-task-relative18-v1/perception-ablation/` 保存同一个 `round_10.pt` 在 GT 和在线触觉预测下的回归。两组都传 `--privileged-actor` 选择原 Oracle benchmark 配置，再由评估专用的 `--control-pose-source gt|predicted` 选择实际控制输入。四个网络从指定 checkpoint 严格加载、eval 并关闭梯度。预测组在动作前用实测双侧触觉、开度和固定库 Top-8，两轮精化后以自身上一帧预测沿 `sequence_pose.advance` 递推。递推的输入字典只包含观测与首帧候选。Actor 的六维 Plug 装配误差与 Plug→TCP 力臂共享本帧同一份 pose，原参考误差、上一实发 TCP 动作、保护、奖励、成功终止语义保持一致。Critic 仍可读取标签，不参与动作生成。

`eval_*.npz` 保存动作前的 `actor_input`、`online_pose`、`pose_candidate`、`pose_status`、真实位姿、实发命令及目标。每个观测的 `frame_control_pose_source` 记录实际发动作时的来源，末帧标记 `unused`。reset 失败单列，物理交接与感知初始化分别记录。先导使用 36086、36084；正式评估重新按原顺序运行全部八个 seed，先导回合不计入正式分母。

```bash
r="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1"
d="$r/perception-ablation"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --joint-ppo near-hole-parallel-evaluate --checkpoint "$r/round_10.pt"
      --action-profile plug-centric --execution-mode bounded-reference --progress-reward
      --privileged-actor --success-terminal --reward-profile joint-alignment --reset-distribution bridge)
for src in gt predicted; do
  python scripts/run_00015.py "${base[@]}" --control-pose-source "$src" --eval-seeds 36086 36084 --result-dir "$d/pilot/$src"
done
python scripts/frozen_pose_source.py --pilot
for src in gt predicted; do
  python scripts/run_00015.py "${base[@]}" --control-pose-source "$src" \
    --eval-seeds 36081 36086 36082 36083 36085 36087 36084 36090 --result-dir "$d/$src"
done
python scripts/frozen_pose_source.py
```

`pose_frames.csv` 对相同动作前状态用实际来源和 GT 分别重算 Actor、限幅映射及 TCP 目标。固定原命令、只替换力臂的目标差单独记录。手内平移残差为预测减真值（TCP 系，mm），旋转残差为 Log(R_pred R_gtᵀ)（TCP 系，°）。真实装配目标偏差另在 Fixture 系记录。内收方向分辨线沿用每步 1 µm 和 0.001°。`paired_physical_states.csv` 是两组实际访问的状态，按 seed 和动作序号配对，包含实际物理步号；`estimator_on_gt_observations.csv` 是在 GT 已执行轨迹的真实 RGB 和实发动作历史上离线运行同一估计器的结果。`physical_outcomes.csv` 提供完整分母、初态、终态、跟踪有效性、事件和结束原因。

#### 八个固定 Bridge seed 的实测结果

同一个冻结 round_10 Actor 用真值手内位姿控制时，7 个合法交接全部严格成功；切换为触觉预测后，7 个均到达过轴向容差，均执行满 255 个动作并超时。36081 在两组都未通过物理 reset。七个 GT 回合共 186 个动作，其确定性输出及归档手内真值与原 eval10 逐帧一致。按 seed 配对的两组实际首帧 Plug 位姿差最大为 0.019 mm / 0.005°。

| 指标 | GT | 触觉预测 |
|---|---:|---:|
| 严格成功 / 全部 reset | 7/8 | 0/8 |
| 严格成功 / 合法交接 | 7/7 | 0/7 |
| 接管后首次领取联合对齐奖励 | 5 | 1（36082，随后离开） |
| 实际动作数 | 186 | 1,785 |
| 横向、旋转同时内收的原始命令 / 真实运动占比 | 35.5% / 31.7% | 3.9% / 7.2% |
| 末态平均绝对轴向 / 横向误差（mm） | 0.028 / 0.038 | 0.080 / 0.484 |
| 末态平均旋转误差（°） | 0.167 | 1.315 |
| Plug–Socket 合力峰值 / 法向载荷和峰值（N） | 0 / 0 | 0.219 / 0.195 |
| 执行中失跟 / 物理保护终止 | 0 / 0 | 0 / 0 |

| seed | GT 首次精密成功动作 | 预测控制首帧手内误差（mm / °） | 预测控制末态有符号轴向 / 横向 / 旋转误差（mm / mm / °） |
|---|---:|---:|---:|
| 36081 | reset 失败 | 无交接 | 无交接 |
| 36086 | 9 | 0.669 / 1.160 | +0.096 / 0.637 / 1.439 |
| 36082 | 11 | 0.230 / 1.441 | +0.020 / 0.333 / 0.636 |
| 36083 | 10 | 0.765 / 1.182 | −0.037 / 0.557 / 1.422 |
| 36085 | 50 | 0.620 / 0.830 | −0.025 / 0.312 / 1.422 |
| 36087 | 49 | 0.838 / 1.215 | +0.356 / 0.443 / 0.502 |
| 36084 | 46 | 0.593 / 1.579 | −0.010 / 0.574 / 2.022 |
| 36090 | 11 | 0.741 / 1.179 | +0.013 / 0.533 / 1.760 |

首帧七组 Top-8 中，56 个粗候选均未同时达到对应的轴向、横向、旋转误差容差。所选粗候选手内平移 / 旋转误差中位数为 0.703 mm / 1.196°，两次精化后为 0.669 mm / 1.182°。其后 1,778 个跟踪帧均有合法输出，误差中位数为 0.510 mm / 1.103°，P95 为 0.778 mm / 1.987°。动作前装配误差估计的横向偏差在 95.6% 的帧超过 0.15 mm，旋转偏差在 98.8% 的帧超过 0.25°，轴向偏差在 30.2% 的帧超过 0.20 mm。首帧预测减真值的 TCP 系平移均值为 [+0.518, +0.193, +0.118] mm，跟踪期为 [+0.175, +0.264, +0.147] mm。各 seed 和时刻的偏差有变化。

在预测组实际访问的 1,785 个动作前状态上，换用 GT 离线重算后，横向与旋转同时向内的命令从 3.9% 增至 93.4%。同帧六维 Gaussian mean 差的范数中位数为 0.111，TCP 目标差中位数为 63.0 µm / 0.0263°。固定同一条 Plug 命令仅替换力臂时，TCP 位置差中位数为 0.052 µm，最大为 0.576 µm。此次控制损失主要发生在估计误差改变 Actor 对纠偏方向的判断。离线替换没有执行这些反事实动作。

相邻帧平移 / 旋转估计残差变化的中位数为 0.0041 mm / 0.0089°，最大为 0.232 mm / 0.534°。1,778 对相邻帧中，预测动作逐轴可分辨换向共 160 次，同帧 GT 重算为 24 次。抖动确实存在，但大部分时刻的持续偏差更大。在 GT 成功轨迹的 186 个实际动作前观测上，离线运行同一估计器得到 0.567 mm / 1.112° 的误差中位数；预测控制分支相同 seed 与动作序号上为 0.555 mm / 1.124°。误差在成功策略经过的状态上已经出现。GT 分支较早成功终止，因此后期状态分布变化的独立贡献仍无法量化。现有观测也不能将首帧误差唯一归因于候选库覆盖、检索排序或 Decoder 精化中的某一项。

### 手内位姿估计的分阶段误差归因

**优先让候选渲染与实测触觉使用可比较的接触 mask，再验证首帧精化的纠错能力。** 七个合法 Bridge seed 中，现行评分全部偏向几何错误的精化位姿。保持开度、位姿、左右顺序、CAD、相机和评分函数不变，把候选 CAD 渲染成触觉 RGB 再经过同一个固定提取器，七次比较全部改为偏向真值。当前输入的实测侧取 RGB 提取区域，候选侧取高度大于 10 µm 的几何接触区域；两种区域的面积、质心和边界存在可重复差别。

使用冻结的 18D 第十轮 checkpoint、原候选库、实际触觉及动作历史。36081 两组均无物理交接；其余七个 seed 各取两次实际 reset 的首帧，各自使用同帧 GT，不将它们合并成十四个独立 seed。下表取预测控制归档，另一组首帧单列于 CSV。GT 控制轨迹的时序比较覆盖 186 个动作前状态。七个预测控制首帧重放的 Top-8 与所选 ID 均与在线归档一致。GT 轨迹的 186 个动作前状态与上次独立重放相比，平移和角误差最大绝对差分别为 1.4×10⁻⁷ mm 和 3.9×10⁻⁷°。全程新增物理 reset、动作、优化步均为零。以下 mm / ° 为 CAD 原点平移范数和 SO(3) 测地角。

#### 库覆盖、检索与实际精化

位置与角度通常不能同时取得各自最小值。Oracle 使用事先指定的联合距离 `hypot(平移误差 / 0.15 mm, 角误差 / 0.25°)` 选一份真实候选。完整库遍历全部 2,528 项，Top-8 用实际检索、合法性筛选和去重。实际选择依据八项**两轮精化之后**的 mask 代价；表中“实选粗姿态”回溯到同一候选的初值。两项独立最小值、候选 ID 和排名保存在 library.csv。

| seed | 完整库 Oracle | Top-8 Oracle | 实选粗姿态 | 精化一轮 | 精化两轮 | 真值起步精化两轮 |
|---|---:|---:|---:|---:|---:|---:|
| 36086 | 0.490 / 0.330 | 0.453 / 0.489 | 0.664 / 1.143 | 0.662 / 1.150 | 0.669 / 1.160 | 0.147 / 0.037 |
| 36082 | 0.035 / 0.554 | 0.035 / 0.554 | 0.365 / 1.483 | 0.294 / 1.462 | 0.230 / 1.441 | 0.011 / 0.021 |
| 36083 | 0.105 / 0.453 | 0.105 / 0.453 | 0.769 / 1.196 | 0.768 / 1.190 | 0.765 / 1.182 | 0.008 / 0.019 |
| 36085 | 0.127 / 0.496 | 0.127 / 0.496 | 0.703 / 0.871 | 0.656 / 0.850 | 0.620 / 0.830 | 0.017 / 0.017 |
| 36087 | 0.270 / 0.415 | 0.552 / 0.495 | 0.865 / 1.232 | 0.851 / 1.223 | 0.838 / 1.215 | 0.087 / 0.006 |
| 36084 | 0.245 / 0.446 | 0.342 / 0.454 | 0.595 / 1.591 | 0.594 / 1.585 | 0.593 / 1.579 | 0.095 / 0.010 |
| 36090 | 0.146 / 0.450 | 0.146 / 0.450 | 0.743 / 1.193 | 0.743 / 1.187 | 0.741 / 1.179 | 0.033 / 0.016 |

全库最佳进入 Top-8 的有 4/7，缺失的三个 seed 为 36086、36087、36084。七个实选候选均与 Top-8 几何 Oracle 不同。完整库最近、Top-8 最近、实际粗候选、实际精化两轮的跨 seed 中位数依次为 **0.146 / 0.450、0.146 / 0.489、0.703 / 1.196、0.669 / 1.182**。完整库能提供较近初值，但在这七帧中没有候选使估计偏差的 Fixture 横向、轴向、旋转三项同时小于 0.15 mm、0.20 mm、0.25°。这衡量估计偏差，不等于任务的精密成功计数。即使把几何 Oracle 交给现有 Decoder，完整库与 Top-8 的两轮结果也仅为 0.149 / 0.438、0.149 / 0.477。各阶段比较的是不同选择与初值，误差不能相加。

有符号误差按预测减 GT 计算。平移在 TCP 系，旋转取 Log(R估 R真ᵀ)，单位 mm、°。下列六分量为逐列中位数；initial.csv 另记每个 seed 每一轮的 Fixture 装配平移偏差、相对旋转及显式装配 log 向量之差。

| 阶段 | TCP 系 ΔX / ΔY / ΔZ | TCP 系 ΔRx / ΔRy / ΔRz | Fixture 系 ΔX / ΔY / ΔZ | Fixture 系 ΔRx / ΔRy / ΔRz |
|---|---:|---:|---:|---:|
| 完整库 Oracle | 0.024 / 0.024 / -0.009 | 0.027 / 0.448 / -0.038 | 0.024 / -0.025 / 0.009 | 0.029 / -0.448 / 0.039 |
| Top-8 Oracle | -0.073 / 0.025 / 0.065 | 0.025 / 0.450 / -0.038 | -0.072 / -0.026 / -0.066 | 0.023 / -0.450 / 0.039 |
| 实选 | 0.623 / 0.211 / 0.094 | -0.329 / 0.705 / -0.953 | 0.624 / -0.211 / -0.092 | -0.335 / -0.704 / 0.951 |
| 精化一轮 | 0.609 / 0.210 / 0.099 | -0.329 / 0.691 / -0.947 | 0.610 / -0.209 / -0.097 | -0.334 / -0.690 / 0.945 |
| 精化两轮 | 0.597 / 0.209 / 0.104 | -0.329 / 0.686 / -0.939 | 0.597 / -0.209 / -0.102 | -0.335 / -0.684 / 0.937 |
| GT 起步两轮 | -0.004 / -0.000 / 0.033 | -0.001 / -0.006 / 0.014 | -0.004 / 0.000 / -0.033 | -0.001 / 0.006 / -0.014 |

#### Decoder 的局部响应

同一帧固定 RGB、开度、有效域及 Encoder memory，保留原始两轮 Decoder。真值起步时 7/7 离开真值，七例仍在误差容差内；两轮后的中位数为 0.033 mm / 0.017°，最大平移偏离为 0.147 mm。其 TCP 系 Z 偏移有 5/7 为正。实际粗候选的旋转偏差远大于此局部更新。36082、36085 的精化减小了平移误差，36086 的平移与旋转误差均略增。实选和两个 Oracle 起点均未在两轮后达到三项误差容差。

每个幅度做七个 seed × 三轴 × 两个符号，共 42 个离线初值；只按完整合法路径统计改善。“改善”指联合距离降低，“达标”指两轮后估计偏差进入三项容差。纯扰动绕 Plug CAD 原点、轴取 TCP 系。

| 扰动 | 合法 / 42 | 联合误差改善 / 合法 | 两轮后达标 / 合法 |
|---|---:|---:|---:|
| 0.05 mm | 42/42 | 8/42 | 42/42 |
| 0.15 mm | 42/42 | 13/42 | 22/42 |
| 0.50 mm | 28/42 | 15/28 | 0/28 |
| 0.10° | 42/42 | 6/42 | 42/42 |
| 0.25° | 42/42 | 10/42 | 23/42 |
| 1.00° | 28/42 | 8/28 | 0/28 |

在 0.05 mm 或 0.10° 纯扰动上的全部合法结果仍在容差内，但多数联合误差没有缩小。0.50 mm 或 1° 的合法结果均未进入容差。当前观测支持一个有限的保持范围，无法给出对所有方向都成立的收敛半径。

#### 实测 mask、开度与渲染口径

所有首帧均用实际两个夹指关节位移，已校验开度等于两者之和，并从归档 RGB 与原无载背景逐像素复现了观测 mask。预测组开度中位数 10.208 mm，左右关节位移中位数 5.103 / 5.105 mm。相机无载参考深度约 15.500 mm。渲染采用 USD 标定链、测得的关节位移及原左右光学模型。下表给出各自跨 seed 中位数，质心差是渲染减观测，在原 144×84 像素图上计算。

| GT 对应候选的比较方式 | 侧 | 观测 / 候选面积 px | IoU | Dice | 边界距离 px | 质心 Δu / Δv px |
|---|---|---:|---:|---:|---:|---:|
| 几何接触 | 左 | 2899.000 / 1409.000 | 0.381 | 0.551 | 9.982 | 3.640 / 16.985 |
| 几何接触 | 右 | 2256.000 / 1423.000 | 0.455 | 0.626 | 8.191 | -7.291 / 12.574 |
| 候选 RGB 经同一提取器 | 左 | 2899.000 / 2899.000 | 1.000 | 1.000 | 0.000 | 0.000 / 0.000 |
| 候选 RGB 经同一提取器 | 右 | 2256.000 / 2256.000 | 1.000 | 1.000 | 0.000 | 0.000 / 0.000 |

原评分越低越好。下表先在原几何口径下比较 GT 与实选精化终点，再对两个位姿均使用同一 RGB 提取器。七组 GT 合成 RGB 与归档 RGB 的平均绝对像素差均低于 0.002 DN（单通道 0–255）；14 张左右图的同口径 GT mask IoU 最低为 0.9993。左右顺序、开度或外参存在大偏移的解释与该结果不符。此项只核对当前仿真资产和观测模型，不能验证真实传感器标定。

| seed | 原代价 GT / 实选终点 | 同 RGB 口径 GT / 实选终点 | 同口径在原八个精化终点中所选的误差（mm / °） |
|---|---:|---:|---:|
| 36086 | 0.539 / 0.521 | 0.00037 / 1.321 | 0.478 / 0.525 |
| 36082 | 0.920 / 0.908 | 0.00046 / 1.385 | 0.408 / 1.082 |
| 36083 | 0.930 / 0.920 | 0.00041 / 1.415 | 0.405 / 1.048 |
| 36085 | 0.945 / 0.930 | 0.00000 / 1.417 | 0.406 / 1.059 |
| 36087 | 0.926 / 0.912 | 0.00025 / 1.392 | 0.461 / 1.057 |
| 36084 | 0.911 / 0.896 | 0.00041 / 1.707 | 0.474 / 1.042 |
| 36090 | 0.944 / 0.928 | 0.00000 / 1.419 | 0.407 / 1.048 |

此离线重排只用现有八个合法精化候选的观测代价，真值没有参加选取。重排结果中位数为 **0.408 / 1.048**，其中 0/7 进入三项偏差容差。它衡量现有候选池内的可达到效果；改变完整库检索、重新精化后的闭环成功率未经测试。原 Decoder 根据训练得到的残差更新，并没有显式对 mask 代价做梯度下降；确定会直接受错配代价影响的环节是候选排序。

#### 同一实际观察序列上的时序比较

A 使用实际检索与两轮精化，然后自主跟踪。B 只在首帧从 GT 加 TCP 系 +X 0.05 mm、+Ry 0.10° 开始，首帧两轮精化后完全自主。C 每帧重新从该帧 GT 起步，仅观察一步 Decoder 输出。三组都使用同一 GT 策略实际留下的 RGB、开度、历史和动作。下表帧号从 1 开始，到达该帧的真实回合才参与统计。

| 帧 | seed 数 | A 实际检索 | B 近 GT 起步 | C 每帧 GT 一步 |
|---|---:|---:|---:|---:|
| 1 | 7 | 0.620 / 1.182 | 0.055 / 0.095 | 0.018 / 0.009 |
| 5 | 7 | 0.590 / 1.186 | 0.076 / 0.094 | 0.018 / 0.009 |
| 10 | 6 | 0.562 / 1.132 | 0.052 / 0.109 | 0.014 / 0.008 |
| 20 | 3 | 0.568 / 1.105 | 0.173 / 0.153 | 0.056 / 0.006 |
| 50 | 1 | 0.395 / 0.616 | 0.124 / 0.464 | 0.008 / 0.009 |

| seed | 动作前帧数 | A 全程中位数 | B 全程中位数 | C 全程中位数 | B 最后一帧 |
|---|---:|---:|---:|---:|---:|
| 36086 | 9 | 0.712 / 1.184 | 0.233 / 0.132 | 0.077 / 0.021 | 0.249 / 0.133 |
| 36082 | 11 | 0.173 / 1.362 | 0.034 / 0.092 | 0.005 / 0.011 | 0.037 / 0.117 |
| 36083 | 10 | 0.753 / 1.144 | 0.026 / 0.092 | 0.004 / 0.010 | 0.014 / 0.105 |
| 36085 | 50 | 0.485 / 0.675 | 0.049 / 0.234 | 0.008 / 0.009 | 0.124 / 0.464 |
| 36087 | 49 | 0.732 / 1.077 | 0.177 / 0.177 | 0.056 / 0.004 | 0.222 / 0.341 |
| 36084 | 46 | 0.564 / 1.439 | 0.183 / 0.173 | 0.063 / 0.006 | 0.202 / 0.323 |
| 36090 | 11 | 0.448 / 0.741 | 0.070 / 0.093 | 0.018 / 0.008 | 0.069 / 0.107 |

全部 186 帧均有效。按帧合并，中位误差 A 为 0.567 mm / 1.112°，B 为 0.155 mm / 0.146°，C 为 0.056 mm / 0.006°；进入三项偏差容差的帧数依次为 0、131、186。A 和 B 的相邻帧估计残差变化 P95 分别为 0.017 mm / 0.012°、0.011 mm / 0.011°。A 能小幅修正部分初值，仍保留明显偏差；B 在三个较长回合末端都积累了超过 0.25° 的旋转误差。C 给出局部更新大小，不能视为部署可达到的跟踪表现。有限时域中的残余偏差也不足以证明出现数学意义上的局部极小值。

#### 复现与归档

在训练机的仓库根目录使用现有 pose2insert 环境执行：

```bash
conda activate pose2insert
python scripts/pose_stage_diagnostic.py
```

结果位于 `~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/pose-stage-diagnostic-v1/`。library.csv 记录全库覆盖、完整库 mask 排名与去重后的 Top-8；initial.csv 保存每个初值每轮的有符号误差与合法性；mask.csv 保存逐侧面积、质心、边界、重叠和开度；rerank.csv 保存同一候选的两种代价；tracking.csv 保存各分支逐帧六维误差、合法性和残差变化。每个首帧有独立 NPZ，含原始比较 mask、真实与 GT 合成 RGB、八条精化路径、传感器变换和全库代价。diagnosis.md 保存本节报告。原评估档案和模型权重保留。

### 冻结首帧的 RGB 同口径全库检索

**建议下阶段优先重新训练并验证 Decoder，保留原几何 Top-8 + RGB 终点重排（B）作为冻结对照。** 七个 seed 上，B 相对原方案 A 的归一化联合误差全部降低，但仍为 0/7 达到严格位姿容差。全库也采用 RGB 评分的 D 仅在 1/7 优于 A。去重后的 RGB Top-8 只覆盖几何前五近邻中的 4/35，原方案覆盖 12/35。当前串行 RGB 全库评分中位耗时 24.65 秒，原分块几何检索约 0.61 秒。

若事后按 GT 从八个精化终点选取最佳，原检索的误差中位数为 0.149 mm / 0.477°，新检索为 0.192 mm / 0.604°。RGB 终点排序分别仅在 1/7、0/7 选中这个几何最佳终点，因此候选选择仍是瓶颈；即使选对，现有 Decoder 的精化终点也有明显旋转残差。下阶段可检验 Decoder 从实际粗候选能否减小有符号六维残差，同时维持近真值初值。重新训练的效果尚未测量。

直接从实际 RGB Top-1 做无监督六维局部优化的依据不足：新 mask 代价在 GT 周围能辨别全部合法对称扰动，在实际 Top-1 周围却只在 91/182 对中选对方向。数值阈值下这里没有判平，主要问题是方向反转与非单调。原始 RGB 在几何近邻周围更有方向性，在实际 Top-1 仍只有 97/182。有限配准和光度扰动没有证明 RGB 必须依赖逐像素完美一致的光学模型；更大差异及真机表现仍未知。

使用上次触觉预测控制归档中七个合法 Bridge seed 的动作前首帧。36081 在原实验 reset 未交接，本轮无需新增物理采集。加载原 18D 第十轮的冻结 Encoder/Decoder，使用归档触觉 RGB、真实关节开度、无载 reference、左右传感器变换和 valid/available。四条分支均沿用冻结 Decoder 训练时的输入：实测 RGBSupport mask 与候选**几何**接触 mask 及其差。实际检索和终点排序均未读取 GT。GT 仅在选择完成后的误差计量与明确标注的离线局部探针中使用。

每帧对固定的 2,528 项库沿用原几何合法性筛选，通过者以 `RGBSupport.extract(CandidateRenderer.render(candidate).rgb)` 生成候选区域，两侧均用原 Dice 加归一化边界距离代价。首个 seed 先核对了八个已归档精化终点，随后每个 seed 重放同样的检查。A 重现原在线候选 ID 和位姿，B 重现此前离线 RGB 重排选择。单位为 mm / °，容差是估计引入的 Fixture 横向偏差 <0.15 mm、绝对轴向偏差 <0.20 mm、旋转偏差 <0.25°。

#### 全库排名与去重

库中几何最近的候选由 `hypot(平移误差 / 0.15 mm, 旋转误差 / 0.25°)` 定义。排名从 1 开始，距离计算和排名评价不参与选取。下表的“最佳”是对已取回候选的离线评价。每项的 ID、误差、代价及去重前后八项列表均已保存。

| Seed | 最近候选名次 原 / RGB | Top-1 误差 原 | Top-1 误差 RGB | 去重 Top-8 最佳 原 | 去重 Top-8 最佳 RGB |
|---|---:|---:|---:|---:|---:|
| 36086 | 36 / 108 | 0.664 / 1.143 | 1.090 / 1.299 | 0.453 / 0.487 | 0.389 / 0.805 |
| 36082 | 8 / 10 | 0.365 / 1.483 | 1.210 / 1.219 | 0.035 / 0.554 | 0.035 / 0.554 |
| 36083 | 15 / 11 | 0.561 / 0.828 | 1.098 / 1.161 | 0.105 / 0.452 | 0.105 / 0.452 |
| 36085 | 7 / 11 | 0.565 / 1.080 | 0.667 / 0.667 | 0.127 / 0.497 | 0.127 / 0.497 |
| 36087 | 30 / 368 | 0.865 / 1.232 | 1.025 / 1.679 | 0.552 / 0.495 | 0.255 / 0.973 |
| 36084 | 29 / 367 | 0.595 / 1.591 | 0.998 / 1.646 | 0.342 / 0.454 | 0.491 / 0.652 |
| 36090 | 14 / 12 | 0.566 / 0.825 | 1.054 / 1.161 | 0.146 / 0.449 | 0.258 / 0.983 |

原几何检索中，全库最近候选进入未去重 / 去重 Top-8 的比例为 2/7 / 4/7。与全库前五近邻重叠的总数为 7/35、12/35。主实验沿用 0.4 mm 且 1° 内抑制的原规则。

RGB 同口径检索中，全库最近候选进入未去重 / 去重 Top-8 的比例为 0/7 / 3/7。与全库前五近邻重叠的总数为 3/35、4/35。主实验沿用 0.4 mm 且 1° 内抑制的原规则。

#### 同一冻结 Decoder 的四组结果

A 为原检索、原终点排序；B 为原检索、RGB 终点排序；C 为 RGB 检索、原终点排序；D 为 RGB 检索、RGB 终点排序。每条路径从终点回溯到对应初值。A/B 共享八条逐轮精化轨迹，C/D 也共享。

| seed | A | B | C | D |
|---|---:|---:|---:|---:|
| 36086 | 0.669 / 1.160 | 0.478 / 0.525 | 0.467 / 1.066 | 1.071 / 1.282 |
| 36082 | 0.230 / 1.441 | 0.408 / 1.082 | 0.408 / 1.082 | 0.408 / 1.082 |
| 36083 | 0.765 / 1.182 | 0.405 / 1.048 | 0.837 / 1.181 | 1.071 / 1.158 |
| 36085 | 0.620 / 0.830 | 0.406 / 1.059 | 0.074 / 0.477 | 1.106 / 1.619 |
| 36087 | 0.838 / 1.215 | 0.461 / 1.057 | 0.863 / 1.211 | 1.023 / 1.628 |
| 36084 | 0.593 / 1.579 | 0.474 / 1.042 | 0.474 / 1.042 | 0.970 / 1.583 |
| 36090 | 0.741 / 1.179 | 0.407 / 1.048 | 0.192 / 0.982 | 1.040 / 1.166 |

| 分支 | 粗候选 | 第一轮 | 第二轮 | 达严格容差 | 两轮相对初值联合距离减小 | 终点 Fixture 有符号 XYZ 中位数 mm | 终点 Fixture 旋转 log 偏差中位数 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.703 / 1.196 | 0.662 / 1.190 | 0.669 / 1.182 | 0/7 | 6 /7 | 0.597 / -0.209 / -0.102 | -0.335 / -0.684 / 0.937 |
| B | 0.451 / 1.041 | 0.420 / 1.044 | 0.408 / 1.048 | 0/7 | 6 /7 | -0.017 / 0.396 / -0.069 | 0.601 / -0.334 / -0.787 |
| C | 0.487 / 1.040 | 0.473 / 1.052 | 0.467 / 1.066 | 0/7 | 6 /7 | 0.172 / 0.394 / 0.001 | 0.598 / -0.476 / -0.435 |
| D | 1.054 / 1.299 | 1.042 / 1.290 | 1.040 / 1.282 | 0/7 | 7 /7 | 0.778 / 0.398 / 0.132 | 0.607 / -1.034 / -0.787 |

#### 局部代价能否给出方向

在 TCP 系内沿 X、Y、Z 或绕 Plug CAD 原点的 Rx、Ry、Rz 对称扰动。平移 10、50、100、200 µm，旋转 0.01、0.05、0.10、0.25、0.50°。GT 周围检查同轴两侧是否**都**比中心代价高。另在全库几何最近初值和实际 RGB Top-1 周围，比较正负候选中真值误差更小的一侧是否获更低代价；原始 RGB 按全有效域逐像素、逐通道绝对差均值（DN）评分。跳过非法对和在几何上无法分辨近远的对。代价判平阈值为 10⁻⁶（mask）、10⁻⁴ DN（RGB）。每个 seed 各有 54 个非零扰动/中心，分母按真实合法样本计算。

| 中心 | mask 正确 / 总数 | mask 反向 / 判平 | RGB MAE 正确 / 总数 | RGB MAE 反向 / 判平 |
|---|---:|---:|---:|---:|
| gt | 182/182 | 0 / 0 | 182/182 | 0 / 0 |
| library_oracle | 128/182 | 54 / 0 | 132/182 | 50 / 0 |
| rgb_top1 | 91/182 | 91 / 0 | 97/182 | 84 / 1 |

GT 中心的低代价与沿轴连续单调是两项不同性质。以同一正/负射线上相邻幅度为一段，同口径 mask 及原始 RGB 的“外移后代价升高 / 持平 / 降低”区间数如下。

| 轴 | mask 升 / 平 / 降 | RGB 升 / 平 / 降 | RGB Top-1 处 mask 正确 | RGB Top-1 处 RGB 正确 |
|---|---:|---:|---:|---:|
| X | 49 / 0 / 7 | 56 / 0 / 0 | 18/28 | 20/28 |
| Y | 56 / 0 / 0 | 56 / 0 / 0 | 6/28 | 11/28 |
| Z | 56 / 0 / 0 | 56 / 0 / 0 | 24/28 | 28/28 |
| Rx | 61 / 0 / 2 | 63 / 0 / 0 | 22/28 | 14/28 |
| Ry | 59 / 0 / 11 | 70 / 0 / 0 | 12/35 | 15/35 |
| Rz | 52 / 0 / 18 | 64 / 0 / 6 | 9/35 | 9/35 |

在误差更小的一侧确实比中心更靠近 GT 的合法配对中，下面直接检查“朝 GT 走一步”的代价有无降低。

- library_oracle：mask 62/126，RGB MAE 104/126。
- rgb_top1：mask 57/182，RGB MAE 81/182。

同一剩余误差下，轴向扰动的方向判断随 seed 和步长改变。下表列出 RGB Top-1 周围各 seed 的配对数，以便区分多帧一致性与少数容易样本。GT 中心的误差正负具有几何对称性，成对外移都更贵只能说明该点局部易于识别。

| seed | RGB Top-1 处 mask 正确 | RGB Top-1 处 RGB MAE 正确 | 全库几何近邻处 mask 正确 |
|---|---:|---:|---:|
| 36086 | 13/26 | 11/26 | 13/26 |
| 36082 | 14/26 | 11/26 | 18/26 |
| 36083 | 14/26 | 12/26 | 19/26 |
| 36085 | 13/26 | 21/26 | 18/26 |
| 36087 | 13/26 | 15/26 | 20/26 |
| 36084 | 15/26 | 14/26 | 20/26 |
| 36090 | 9/26 | 13/26 | 20/26 |

在 GT 周围按单轴幅度汇总时，用两侧较低分与中心分之差衡量可分辨信号。mask 单位为 Dice 损失加归一化边界距离，RGB 为 DN；两列只在各自单位内比较。

| 扰动 | 合法对数 | mask 代价差中位数 | RGB MAE 差中位数（DN） |
|---|---:|---:|---:|
| 10.0 µm | 21 | 0.01199 | 0.03549 |
| 50.0 µm | 21 | 0.02061 | 0.09783 |
| 100.0 µm | 21 | 0.02837 | 0.17518 |
| 200.0 µm | 21 | 0.05612 | 0.44293 |
| 0.01 ° | 21 | 0.00984 | 0.02523 |
| 0.05 ° | 21 | 0.06435 | 0.12397 |
| 0.1 ° | 21 | 0.16553 | 0.26286 |
| 0.25 ° | 21 | 0.16531 | 0.41082 |
| 0.5 ° | 14 | 0.12427 | 0.57549 |

另外只在离线局部计量中，把双侧**观测** RGB 水平平移 0.5 像素（线性插值、复制边界），再分别计算两种代价。它量化对一个固定配准误差的敏感性；不能由此推断真机光照、胶面形变或其他标定误差下的表现。

- gt 正确方向数：原始 / 平移观测后的 RGB 为 182/182 / 180/182；mask 为 182/182 / 64/182。
- rgb_top1 正确方向数：原始 / 平移观测后的 RGB 为 97/182 / 97/182；mask 为 91/182 / 74/182。

另固定候选光学模型和无载背景，只把实测 RGB 相对背景的 R/G/B 对比度乘 0.80/1.15/0.90，再取整到 8 位。两种评分均使用相同的扰动观测，模型、位姿和物理状态仍然冻结。
- gt 光度扰动前 / 后：RGB 182/182 / 182/182；mask 182/182 / 154/182。
- library_oracle 光度扰动前 / 后：RGB 132/182 / 131/182；mask 128/182 / 132/182。
- rgb_top1 光度扰动前 / 后：RGB 97/182 / 99/182；mask 91/182 / 80/182。

#### 计算成本与复现

耗时为 RTX 4090 D 的实际墙钟。原几何全库检索包含分块合法性与几何评分；RGB 全库评分计时复用其合法集合，独立部署需另计合法性预筛。Decoder 计时包括原几何终点评分；仅 RGB 终点排序的增量单列。各项不含归档读取、进程和模型启动。

| seed | 全库合法数 | 原检索 s | RGB 全库评分 s | A/B、C/D 合法终点 | A/B、C/D 两轮 Decoder + 几何评分 s | B、D 增量 RGB 终点评分 s |
|---|---:|---:|---:|---:|---:|---:|
| 36086 | 1763/2528 | 0.70 | 23.12 | 8 / 8 | 0.198 / 0.047 | 0.106 / 0.105 |
| 36082 | 1882/2528 | 0.61 | 24.73 | 8 / 8 | 0.048 / 0.047 | 0.105 / 0.106 |
| 36083 | 1882/2528 | 0.61 | 24.55 | 8 / 8 | 0.048 / 0.047 | 0.105 / 0.106 |
| 36085 | 1882/2528 | 0.61 | 25.53 | 8 / 8 | 0.048 / 0.047 | 0.106 / 0.106 |
| 36087 | 1882/2528 | 0.61 | 24.58 | 8 / 8 | 0.048 / 0.047 | 0.108 / 0.106 |
| 36084 | 1882/2528 | 0.61 | 25.49 | 8 / 8 | 0.048 / 0.047 | 0.106 / 0.106 |
| 36090 | 1882/2528 | 0.61 | 24.65 | 8 / 8 | 0.048 / 0.047 | 0.105 / 0.105 |

在项目根目录的 pose2insert 环境下复现：

```bash
python scripts/rgb_cad_retrieval.py
python scripts/rgb_cad_summary.py ~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/rgb-consistent-retrieval-v1
```

每个 seed 的 NPZ 保留全库位姿、两种全库代价、检索 ID、Decoder 三阶段位姿及两类终点代价。library、ranking、endpoints、branches、cost、probes 六份逐 seed CSV 分别保留逐候选误差、去重影响、精化路径与评分、选中分支误差、耗时与合法性、六轴局部扰动和原始/扰动光学评分。probe_pairs、gt_monotonicity 和 branch_summary 提供配对方向、逐段单调性和汇总。原 checkpoint、任务与所有历史评估保持完整。

### 仅微调 Pose Decoder 的两轮监督精化

**仍保留冻结 B。** E 和 F 均完成 480 次 Decoder 更新。七个 Bridge 首帧以及原 test split 的八个首帧，三组所有合法 Top-8 终点都没有进入三项精度容差。RGB 代价会选中有额外误差的终点，但本次没有一个严格合格的终点被漏选。E 在原 test 集上降低了部分粗候选误差，未迁移为 Bridge 达标或稳定的自主跟踪。F 增加真实粗候选占比后，也未改善这两项结果。

#### 数据、初值与配对预算

以 `oracle-bridge-task-relative18-v1/round_10.pt` 的同一 Encoder、Decoder 为起点。按原 expanded first-frame episode 划分，仅训练 48 个 train 首帧，validation 八个，test 八个（60–67）；另保留七个已反复使用的合法 Bridge seed 作诊断。36081 无可用交接首帧。开训前重放 B 的七个在线评分选择，与之前 RGB 终点重排的候选 ID 逐项一致，误差中位数复现为 0.408 mm / 1.048°。表中的“严格”衡量估计误差造成的 Fixture 横向偏差 <0.15 mm、绝对轴向偏差 <0.20 mm、旋转测地偏差 <0.25°。本轮没有执行任何物理动作。

原 expanded_usage 中有 359 个满足距离筛选的粗候选和 384 个合法近 GT 扰动候选，分别展示 1,877 和 1,998 次，全部通过第一轮合法性筛选进入监督损失。下面按历史展示次数对初始误差统计 P10/P50/P90；单位依次为 mm、mm、mm、°、°、°，均在 TCP 系。历史计数来自归档，残差幅度另用本轮初始 Decoder 在同一池中重放。

| 来源 | P10 XYZ / RxRyRz | P50 | P90 |
|---|---|---|---|
| coarse | -1.237, -0.472, -0.347, -0.658, -1.382, -0.974 | -0.079, -0.014, +0.034, +0.021, -0.077, +0.035 | +1.147, +0.444, +0.428, +0.690, +1.912, +0.920 |
| local | -0.610, -0.066, -0.559, -0.171, -0.633, -0.629 | +0.000, +0.000, -0.000, +0.001, -0.005, +0.024 | +0.604, +0.067, +0.558, +0.171, +0.633, +0.631 |

初始权重回放粗候选时，第一轮六轴绝对修正幅度的候选中位数为 [0.0045, 0.0016, 0.0537] mm、[0.0036, 0.0059, 0.0108]°；第二轮为 [0.0040, 0.0015, 0.0435] mm、[0.0033, 0.0053, 0.0093]°。对近 GT 扰动的第一轮为 [0.0047, 0.0018, 0.0630] mm、[0.0035, 0.0069, 0.0108]°，第二轮为 [0.0043, 0.0018, 0.0524] mm、[0.0032, 0.0064, 0.0097]°。大多数旋转更新远小于原粗候选的旋转误差。

因此固定 F 的目标为约 3:1，粗候选来自全部实检合法 Top-8，可包含原距离过滤掉的项。近 GT 样本仍从原扰动池采。E 使用原 eligible 混合队列，每次最多四项。F 与 E 逐步共享 episode、批大小、四十八帧的轮转和训练种子 1483。两组分别展示 **897 + 973** 和 **1,412 + 458** 个粗候选与扰动，均有 1,870 个有效监督样本、480 次 AdamW 更新，训练末轮输出无几何非法样本。保留原最终位姿上的平移 Huber、符号不变四元数旋转损失和 64 点 SDF 损失，三项权重分别为 1、2000、0.5，AdamW LR 0.0002、weight decay 0.001、梯度限幅 1。Encoder 固定 eval，缓存的是同一冻结 Encoder 生成的首帧 memory；Decoder 的两次调用和几何 mask 通道均保留，未更改 Actor、Critic 或控制器。

每 48 步使用一次原 validation 的全候选平均末态 D_mm（CAD 抓持力臂将角度折算为长度）选取已训练权重，最佳 E=384 步、1.218 mm，F=192 步、1.232 mm。两组也均保留第 480 步 checkpoint；末步权重未用于选取超参数。训练及轮间验证墙钟分别为 23.3、21.3 秒，不含环境载入和最终离线诊断。

#### 八个精化终点与实际选择

下表按首帧分别取中位数。RGB 选择只读候选的 RGB 同口径 Dice + Boundary 评分。Oracle 事后按最小 hypot(平移范数/0.15 mm, 旋转角/0.25°) 选取。独立枚举所有合法终点检查“至少一个同时达标”，避免联合距离的最小者与严格成功条件有差异。
| 数据 | 模型 | RGB 平移 / 旋转 | RGB 横向 / 绝对轴向 mm | Oracle 平移 / 旋转 | Oracle 横向 / 绝对轴向 mm | RGB 达标 / 有达标终点的回合 |
|---|---|---:|---:|---:|---:|---:|
| test | B | 1.160 / 1.721 | 1.160 / 0.107 | 0.516 / 1.160 | 0.490 / 0.056 | 0/8 · 0/8 |
| test | E | 0.992 / 1.517 | 0.963 / 0.221 | 0.493 / 0.953 | 0.473 / 0.100 | 0/8 · 0/8 |
| test | F | 1.116 / 1.419 | 1.099 / 0.207 | 0.523 / 1.040 | 0.464 / 0.101 | 0/8 · 0/8 |
| bridge_predicted | B | 0.408 / 1.048 | 0.402 / 0.069 | 0.149 / 0.477 | 0.115 / 0.063 | 0/7 · 0/7 |
| bridge_predicted | E | 0.359 / 1.117 | 0.345 / 0.100 | 0.189 / 0.745 | 0.134 / 0.138 | 0/7 · 0/7 |
| bridge_predicted | F | 0.564 / 1.243 | 0.514 / 0.231 | 0.380 / 0.676 | 0.350 / 0.127 | 0/7 · 0/7 |

#### 候选是否真的向 GT 修正

每一个测试初值均保留粗姿态、一轮、两轮输出。小扰动为每轴 ±0.05 mm 或 ±0.10°；边界为 TCP 系三轴 ±0.15、±0.15、±0.20 mm 或每轴 ±0.25°；中等为 ±0.50 mm 或 ±1°。注意测试扰动轴在 TCP 系，容差在 Fixture 系，边界和初始达标均用实际变换判断。非法路径单独记录，误差中位数限于该阶段合法路径。下表的“变好”使用联合归一化误差相对同一真实初值是否下降；角度是**第二次**六维修正与该步所需修正的夹角中位数。XYZ 除以 0.15 mm，旋转除以 0.25°，两部分也单独计算夹角。

| 数据 | 模型/初值 | 粗姿态 mm / ° | 一轮 mm / ° | 两轮 mm / ° | 末合法 / 总数 | 两轮达标 | 两轮变好 | 初始达标被推出 | 六维夹角 ° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test | B coarse | 1.057 / 1.771 | 1.051 / 1.755 | 1.050 / 1.750 | 64/64 | 0 | 43 | 0/0 | 77.2 |
| test | E coarse | 1.057 / 1.771 | 1.051 / 1.676 | 0.992 / 1.499 | 64/64 | 0 | 40 | 0/0 | 71.6 |
| test | F coarse | 1.057 / 1.771 | 1.090 / 1.622 | 1.041 / 1.494 | 64/64 | 0 | 33 | 0/0 | 84.8 |
| test | B small | 0.025 / 0.050 | 0.052 / 0.056 | 0.056 / 0.057 | 96/96 | 96 | 14 | 0/96 | 113.3 |
| test | E small | 0.025 / 0.050 | 0.185 / 0.162 | 0.236 / 0.302 | 96/96 | 14 | 0 | 82/96 | 149.2 |
| test | F small | 0.025 / 0.050 | 0.316 / 0.316 | 0.472 / 0.608 | 96/96 | 2 | 0 | 94/96 | 144.8 |
| test | B boundary | 0.075 / 0.125 | 0.080 / 0.136 | 0.111 / 0.144 | 96/96 | 48 | 28 | 37/73 | 95.3 |
| test | E boundary | 0.075 / 0.125 | 0.190 / 0.243 | 0.284 / 0.336 | 96/96 | 10 | 6 | 64/73 | 135.7 |
| test | F boundary | 0.075 / 0.125 | 0.295 / 0.333 | 0.469 / 0.561 | 96/96 | 2 | 2 | 71/73 | 134.0 |
| test | B moderate | 0.250 / 0.500 | 0.213 / 0.513 | 0.170 / 0.529 | 64/96 | 1 | 33 | 0/0 | 85.5 |
| test | E moderate | 0.250 / 0.500 | 0.242 / 0.493 | 0.236 / 0.848 | 64/96 | 8 | 32 | 0/0 | 80.7 |
| test | F moderate | 0.250 / 0.500 | 0.313 / 0.663 | 0.404 / 0.720 | 64/96 | 1 | 21 | 0/0 | 96.4 |
| test | B exact | 0.000 / 0.000 | 0.041 / 0.016 | 0.031 / 0.021 | 8/8 | 8 | 0 | 0/8 | 173.9 |
| test | E exact | 0.000 / 0.000 | 0.205 / 0.147 | 0.235 / 0.278 | 8/8 | 2 | 0 | 6/8 | 157.1 |
| test | F exact | 0.000 / 0.000 | 0.321 / 0.313 | 0.496 / 0.587 | 8/8 | 0 | 0 | 8/8 | 143.4 |
| bridge_predicted | B coarse | 0.594 / 1.041 | 0.576 / 1.043 | 0.572 / 1.048 | 56/56 | 0 | 47 | 0/0 | 73.4 |
| bridge_predicted | E coarse | 0.594 / 1.041 | 0.552 / 1.038 | 0.567 / 1.035 | 56/56 | 0 | 29 | 0/0 | 100.2 |
| bridge_predicted | F coarse | 0.594 / 1.041 | 0.565 / 1.033 | 0.653 / 1.108 | 56/56 | 0 | 19 | 0/0 | 100.9 |
| bridge_predicted | B small | 0.025 / 0.050 | 0.051 / 0.053 | 0.063 / 0.059 | 84/84 | 84 | 14 | 0/84 | 125.5 |
| bridge_predicted | E small | 0.025 / 0.050 | 0.103 / 0.158 | 0.171 / 0.289 | 84/84 | 24 | 0 | 60/84 | 137.1 |
| bridge_predicted | F small | 0.025 / 0.050 | 0.321 / 0.217 | 0.458 / 0.516 | 84/84 | 0 | 0 | 84/84 | 97.1 |
| bridge_predicted | B boundary | 0.075 / 0.125 | 0.098 / 0.132 | 0.111 / 0.138 | 84/84 | 45 | 25 | 29/63 | 107.4 |
| bridge_predicted | E boundary | 0.075 / 0.125 | 0.137 / 0.165 | 0.188 / 0.289 | 84/84 | 12 | 9 | 55/63 | 121.2 |
| bridge_predicted | F boundary | 0.075 / 0.125 | 0.319 / 0.255 | 0.462 / 0.439 | 84/84 | 2 | 1 | 61/63 | 109.4 |
| bridge_predicted | B moderate | 0.250 / 0.500 | 0.234 / 0.513 | 0.224 / 0.528 | 56/84 | 0 | 23 | 0/0 | 92.8 |
| bridge_predicted | E moderate | 0.250 / 0.500 | 0.182 / 0.505 | 0.173 / 0.507 | 56/84 | 11 | 31 | 0/0 | 74.8 |
| bridge_predicted | F moderate | 0.250 / 0.500 | 0.322 / 0.501 | 0.425 / 0.623 | 56/84 | 1 | 22 | 0/0 | 93.5 |
| bridge_predicted | B exact | 0.000 / 0.000 | 0.018 / 0.009 | 0.033 / 0.017 | 7/7 | 7 | 0 | 0/7 | 175.6 |
| bridge_predicted | E exact | 0.000 / 0.000 | 0.097 / 0.157 | 0.168 / 0.313 | 7/7 | 2 | 0 | 5/7 | 119.3 |
| bridge_predicted | F exact | 0.000 / 0.000 | 0.321 / 0.183 | 0.470 / 0.550 | 7/7 | 0 | 0 | 7/7 | 95.4 |

七个 Bridge 首帧的 56 个真实粗候选中，两轮后联合误差下降的数量从 B 的 47 降至 E 的 29、F 的 19；真实粗候选全程均合法。F 的 84 个初始合格小扰动全被推出容差；E 为 60/84，B 为 0/84。E 的收益有明确局部性：中等扰动在 Bridge 上有 11/56 个合法终点达标，但原 test 集的 96 个小扰动中有 82 个被推出。这里按候选计数，同一首帧的候选相关。七个开发 seed 与单一训练种子不足以检验总体统计显著性。

#### 原 GT 控制轨迹上的自主跟踪

三组各自在对应 GT 轨迹的真实首帧运行 Top-8、两轮精化和 RGB 选取。首帧后都只使用自身上一预测及相同的真实触觉、开度和动作历史。首帧实际位姿可与预测控制归档略有差异。首次失跟即停止该分支，此后帧仍计入总分母。帧间变化衡量相邻帧**估计残差**之差，转动用 SO(3) 相对转动。

| 模型 | 首帧 mm / ° | 有效帧中位 mm / ° | 帧间残差变化 mm / ° | 有效覆盖 | 严格达标 / 总帧 | 失跟回合 |
|---|---:|---:|---:|---:|---:|---:|
| B | 0.408 / 1.049 | 0.375 / 1.120 | 0.005 / 0.009 | 186/186 | 0/186 | 0/7 |
| E | 0.360 / 1.119 | 0.470 / 2.211 | 0.072 / 0.117 | 147/186 | 0/186 | 3/7 |
| F | 0.565 / 1.243 | 3.068 / 2.914 | 0.222 / 0.258 | 165/186 | 0/186 | 1/7 |

三个长回合（36085/36087/36084）的 B 末帧旋转误差为 1.343/1.256/1.244°。E 分别在第 38/37/34 帧 illegal_update，最后合法帧误差为 6.451/3.919/4.280°。F 的 36085 在第 30 帧 illegal_update，最后合法帧为 3.662°；另两个长回合完整跟踪，末帧分别为 1.889/1.829°。没有 GT 重启或丢弃失败回合。大量无效帧会使“仅有效帧中位数”低估全程失效，因此同时报告覆盖。

本轮只验证了固定首帧数据、现有损失和该预算下的监督微调。它没有把选择代价造成的额外连续误差与候选几何精度混为一谈，也没有证明更长训练有效或现有结构不可学习。没有使用 Bridge 选步数，没有追加训练。

#### 运行与归档

```bash
conda activate pose2insert
python scripts/decoder_supervised.py audit
python scripts/decoder_supervised.py train
python scripts/decoder_supervised.py evaluate
python scripts/decoder_supervised_summary.py ~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/decoder-supervised-v1
```

独立目录 `oracle-bridge-task-relative18-v1/decoder-supervised-v1/` 内分开保存 `E_best.pt`、`E_last.pt`、`F_best.pt`、`F_last.pt`，含冻结 Encoder、Decoder、AdamW 状态、源权重、配置、种子、CPU/CUDA RNG、完整采样计划和当前步数。pool_audit、schedule、train、validation 记录训练池、采样和损失。candidates.csv 的每一行是一个模型、初值和精化阶段，包含六轴有符号误差、逐轴修正量、夹角、合法性以及真实/事后选取标志。selected.csv 与 tracking.csv 保留逐 seed 结果和失跟时间。三个 summary CSV 为候选分组、选择和时序汇总。

### Decoder 的 GT 监督为何没有形成六轴闭环精化

实验从 `0778dce` 的冻结 B 和历史 E/F 出发。新增 G/H/I/J 各用两个训练种子，只更新同一个两轮残差 Decoder。每组 480 个 AdamW 更新，总计 3,840 次。使用原 48 个 train episode，八个 validation episode 决定最佳步数。原 test 八帧与已反复使用的七个 Bridge 首帧在八组训练全部结束后统一离线评价。没有新增物理帧。这里的达标指估计造成的 Fixture 横向误差 <0.15 mm、绝对轴向误差 <0.20 mm、旋转测地误差 <0.25° 三者同时成立。

#### 配对方式与计量

- 1483 逐步复用 E 归档的 480 个批次。1484 在每 48 步的块内重排同一批次，完整保留批内候选与 episode。同一种子四个分支逐批配对；两个种子考查训练顺序的重复性，共享同一组物理观测。
- G 唯一更改为 LR 2e−5。H 将 T1 和 T2 的原三项监督取平均。I 在 H 上加入两次 raw residual 的平均 SmoothL1，标签为 `(pGT−p)/s_p` 和 `Log(RGT Rᵀ)/s_R`，标签侧停止梯度。用最初 16 个训练批次在初始模型上的参数梯度范数之和求比，得到权重 3.774844。J 沿用 I，仅令 SDF 的权重为零。原三项权重为 1、2000、0.5，全局参数梯度范数上限为 1。
- 每 48 步完整保存权重、AdamW、随机状态和相同的验证指标，按全候选平均 D_mm 最低选模，同分选较早步。监测小扰动保持率、边界误差；这两项不参与选模。每个种子内四组的 AdamW 均从空状态开始。
- 预测量直接取两次 `PoseDecoder.head` 的输出。方向与幅度采用 Decoder 实际单位；单位 1 分别对应 1 mm、1°。逐轴将绝对归一化目标 ≤1e−5 的轴单列，避免用零目标判断符号。按轴区分错向、正确但不足所需一半、正确方向的其他幅度，并在 ± 对称初值上检查能否双向换向。每个候选与阶段另存了 Fixture 实际误差与合法性。所有比较均从同一候选开始。
- 梯度诊断用八个 validation 首帧，每帧各取 exact、small、boundary、moderate、实际粗候选各一项。将同一个末态目标分别对第一、第二次 raw 输出以及共享 Decoder 参数求导。T1 位姿到 T2 的加法、左乘旋转和位姿条件可微；T1 到重渲染 CAD mask 的 NumPy 路径没有导数。在两步上将所需残差代回原 `update_pose`，均能恢复真实位姿（位置通过 atol=1e−8 m、rtol=1e−7 的逐分量核对，旋转差 <2e−6 rad）。

#### 首帧、GT 邻域与自主跟踪

下表的 RGB/事后最佳误差为按帧选定终点后的中位数。小扰动有 84 项（七帧各 12 个），准确 GT 有七项，均使用各模型相同的实际首帧。跟踪列从模型各自的 RGB 终点出发。

| 权重 | validation 最佳步 / D_mm | test RGB mm / ° | Bridge RGB mm / ° | Bridge 事后最佳 mm / ° | Bridge 小扰动保持 | 准确 GT 保持 | 跟踪合法 / 达标（186 帧） |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | — | 1.160 / 1.721 | 0.408 / 1.048 | 0.149 / 0.477 | 84/84 | 7/7 | 186 / 0 |
| E | 384 / 1.218 | 0.992 / 1.517 | 0.359 / 1.117 | 0.189 / 0.745 | 24/84 | 2/7 | 147 / 0 |
| F | 192 / 1.232 | 1.116 / 1.419 | 0.564 / 1.243 | 0.380 / 0.676 | 0/84 | 0/7 | 165 / 0 |
| G1483 | 480 / 1.311 | 1.175 / 1.549 | 0.434 / 1.108 | 0.144 / 0.562 | 78/84 | 7/7 | 186 / 0 |
| G1484 | 480 / 1.298 | 1.168 / 1.513 | 0.421 / 1.115 | 0.143 / 0.560 | 79/84 | 7/7 | 186 / 0 |
| H1483 | 480 / 1.303 | 1.107 / 1.532 | 0.421 / 1.114 | 0.151 / 0.557 | 78/84 | 7/7 | 186 / 0 |
| H1484 | 480 / 1.294 | 1.087 / 1.509 | 0.422 / 1.116 | 0.168 / 0.553 | 79/84 | 7/7 | 186 / 0 |
| I1483 | 480 / 1.300 | 1.095 / 1.562 | 0.424 / 1.132 | 0.146 / 0.588 | 55/84 | 6/7 | 186 / 0 |
| I1484 | 480 / 1.293 | 1.083 / 1.550 | 0.420 / 1.126 | 0.152 / 0.581 | 68/84 | 6/7 | 186 / 0 |
| J1483 | 480 / 1.291 | 1.173 / 1.465 | 0.421 / 1.140 | 0.168 / 0.622 | 36/84 | 3/7 | 186 / 0 |
| J1484 | 480 / 1.283 | 1.127 / 1.789 | 0.419 / 1.135 | 0.160 / 0.618 | 43/84 | 4/7 | 186 / 0 |


#### 梯度与输入干预

下表给出同一组 40 个 validation 初值的中位数。左三列是第二次六维 raw 输出上的加权梯度范数；参数总范数在共享 Decoder 全部参数上计算。最后两列是归一化六维输出空间中 SDF 与平移、旋转梯度间的余弦。

| 权重 | 平移 | 旋转 | SDF | 参数总范数 | 全局 clip 系数 | SDF·平移 | SDF·旋转 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 0.033 | 0.010 | 0.039 | 0.616 | 1.000 | 0.926 | 0.005 |
| E | 0.070 | 0.086 | 0.045 | 1.602 | 0.624 | 0.386 | 0.010 |
| F | 0.096 | 0.137 | 0.051 | 3.371 | 0.297 | 0.291 | −0.003 |

在各自的平移或旋转子空间，末次更新的 pose loss 下降方向与尚需的 GT 修正方向余弦中位数均近 1。对第一次 raw 输出求末态 loss 的梯度，该余弦在 B/E/F 分别为平移 0.999/0.927/0.962、旋转 1.000/0.994/0.995。F 的第一步有 3/40 例 SDF 与旋转梯度余弦低于 −0.05。两项位姿监督确实传回纠偏信号；共享参数对许多样本的更新仍可使个别已准的初值变差。单样本诊断中 B/E/F 分别有 15/40、30/40、40/40 达到参数梯度限幅。全局 clip 对同一个样本的三项参数梯度统一乘同一系数，保持其相对方向与比例。实际训练 minibatch 的限幅率在两种子分别为 G 82.1%/82.5%、H 63.5%/61.9%、I 98.1%/98.3%、J 96.7%/97.1%。

同一候选、开度及其他通道固定，清零 signed mask difference 后，六维输出变化范数相对正常输出的中位数在 B/E/F 为 120%/65%/84%。用下一 validation episode 的观测替换差分通道，相应变化为 100%/105%/106%；重复原输入为零。只换 memory 为 0.00067%/0.00050%/0.00068%。八对 donor 的 memory 自身范数相对变化仅约 0.10%，且 memory 包含 RGB 与机器人状态。换 donor 或仅置换差分会打破输入的自然相关性。这组结果支持首帧修正对 mask discrepancy 敏感，不能直接证明触觉不可辨识，也不能据此将六轴误差全部归因于 Encoder。

D_mm 的选模局限在 validation 上已经可见。所有新模型在第 48 步都保住小扰动的 96/96，第 480 步是每组的最低 D_mm，此时 G/H/I/J 的小扰动保持分别为 84/83、77/78、67/72、43/55（各数分母 96，按种子 1483/1484）。边界附近初始严格合格的 56 个候选，相应保住 26/25、24/25、22/23、21/18。减小平均粗候选误差和把精确位姿稳定地留在容差内是两项不同的实验结果；本次没有事后更改选模规则。

#### 根因判定

| 问题 | 配对证据与判断 |
|---|---|
| 1. 是否读出了六轴方向？ | 只读出部分方向。七个 Bridge 首帧、56 个实际粗候选，I1483 首轮 X/Y/Z/Rx/Ry/Rz 符号正确率分别为 30/59/84/70/18/70%。保持同一帧观测、按轴对称翻转小扰动，两个种子的八个新模型在 X、Y、Ry、Rz 上均为 **0/7** 双向正确。部分模型能在少数帧对 Z 或 Rx 换向。 |
| 2. 是否只差修正幅度？ | I1483 六轴预测/所需幅度比的中位数分别为 0.101、0.027、1.510、0.022、0.071、0.028。旋转修正量普遍很小，Ry 又常错向，Z 则倾向过量；把所有残差乘同一常数解释不了这些结果。不同精化轮次、正负目标及正确但幅度不足的数量均见 direction_axes.csv。 |
| 3. 损失项是否冲突？ | 局部存在梯度冲突。B 的 SDF 参数梯度与平移梯度余弦中位数 0.940，与旋转为 0.006；E/F 的后者为 0.028/−0.016。J 去掉 SDF 后，两种子 validation D_mm 均略低，近 GT 保持和持续跟踪误差却恶化。没有证据支持 SDF 是六轴失败的主要来源。 |
| 4. 只监督 T2 是否导致 T1 失效？ | G→H 两种子的 validation D_mm 仅降低 0.008 和 0.004 mm，Bridge 小扰动保持数分别完全相同，真实粗候选最终仍无一合格。逐步监督没有建立首轮可靠方向反馈。 |
| 5. 学习率是否破坏准确初值？ | 在完全重放 E 的训练计划时，降低 LR 后，G 将 Bridge 小扰动保持从 24/84 恢复到 78/84，exact GT 从 2/7 到 7/7，跟踪合法帧从 147 到 186。第二个顺序得到 79/84、7/7、186 帧。较大步幅明显加剧退化；低 LR 仍有非零漂移。 |
| 6. 显式 GT 残差监督是否有效？ | H→I 后 Bridge 小扰动保持从 78/79 降至 55/68，首轮 6D 余弦两种子约 0.07，未形成精密两步收敛。训练池上能改善部分方向和幅度，未转化为 Bridge 收益。I 的参数梯度频繁限幅，故结论限定于本轮固定权重、预算与更新约束。 |
| 7. 初值准确时能否保持？ | 从 exact GT 开始，本来不需要修正，B 两步后仍产生 0.033 mm / 0.017° 的中位误差。G 虽保持 7/7 合格，两种子仍产生约 0.11 mm / 0.13°。I 推出 1/7，J 推出 4/7、3/7。GT 处的非零更新是独立失败模式。 |
| 8. Decoder 与排序谁限制严格达标？ | 全部 11 套权重，在 Bridge 7/7 和 test 8/8 个首帧中，八个实际粗候选精化后都没有合法且严格达标的终点。RGB 选择仍会损失精度，例如 B 的 Bridge RGB 中位 0.408 mm / 1.048°，事后最佳为 0.149 mm / 0.477°。在固定的原 Top-8 下，上游生成和精化没有给排序留下合格解。 |
| 9. 泛化与时序跟踪是否改善？ | 粗候选 T2 的归一化六维剩余范数中位数，B→I1483 在 train 为 1.529→1.447，validation 为 1.563→1.531，test 为 1.998→1.928，Bridge 为 1.129→1.165。一般留出集有小幅误差改善，精密方向反馈未迁移到 Bridge。新组全部取得 186/186 合法、0/186 严格。全程误差中位数为 0.828–1.162 mm / 1.361–1.828°，B 为 0.375 mm / 1.120°。七条轨迹每帧以自身上一步预测递推。 |

相同观测下的首轮符号、修正幅度与正负换向都显示，当前表示学到部分轴向反馈，却有难以被横向和旋转误差反转的修正偏置。证据同时支持**优化步幅影响近 GT 稳定性**和**训练所学的方向反馈在 Bridge 泛化不足**。八对首帧的 memory 变化很小，真实 mask 差分又确实影响输出。仅凭这些数据无法区分精密方向信息在物理观测中缺失、在编码时受损，还是现有样本不足以让 Decoder 提取它。两个训练种子共享同一批 episode，七个 Bridge 帧也不是新的独立总体样本。

**方法取舍。** 保留 B 作冻结基准。目前没有证据支持直接替换为 Flow Matching。换成流场仍需从相同条件输入决定往哪一侧旋转，不能自行补充缺失的符号信息。Energy-based refinement 相对有针对性的前提，是同一观测下在目标邻域存在可跨 episode 泛化、朝真值降低且能分辨正负扰动的能量面。已有 RGB 排序在远离 GT 时可排序，但这轮没有建立这种局部性质。在辨识上述证据缺口前，不将更复杂的更新形式视为已验证的改进。

#### 数据与复现

在项目根目录激活 `pose2insert` 后运行，`out` 可指向新的独立目录。相同路径贯穿各阶段。

```bash
out="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/decoder-root-cause-v2"
python scripts/decoder_root_cause.py diagnose --output "$out"
python scripts/decoder_root_cause.py train --output "$out"
python scripts/decoder_root_cause.py evaluate --output "$out"
python scripts/decoder_root_summary.py "$out"
```

每个分支目录保存十个完整的 step checkpoint、best.pt、train.csv、validation.csv。各权重均只用 validation 选定，八个新分支均选中第 480 步。冻结 B/E/F 的 132 条首帧选择记录和 558 个跟踪帧已与旧归档逐项核对，所选 ID、合法性、严格判据与失跟状态一致，误差数值差在 1e−5 内。目录中分别保存以下数据。

- `*_residuals.csv/.npz` 按模型、episode、候选和更新轮次配对，保存原始输出、所需左乘残差、更新后剩余误差和合法性。`direction_axes.csv` 和 `symmetric_feedback.csv` 分开计单轴同向和成对换向。
- `gradients.csv`、`gradient_summary.csv`、`interventions.csv`、`memory_pairs.csv` 分别记录逐样本梯度、加权与限幅、固定输入干预及 donor 差异。
- `candidates.csv` 保存 T0/T1/T2 的六轴真实误差、合法性及阶段指标。`selected.csv` 和 `paired_bridge_seeds.csv` 保存逐首帧 RGB 实选与事后上界。`tracking.csv`、`tracking_endpoints.csv` 和 `tracking_summary.csv` 保存每帧、逐 seed 首末/失跟、逐帧更新及误差抖动。

## 抓持先验与混合手内位姿估计（grasp-prior-hybrid-ablation-v1）

基于 `f4e03db` 离线重放 00015。A 为名义抓姿，B 为仅用原 train 标定的常量抓姿，C 为历史冻结方案 B，D/E 均使用 C 的平移、分别使用 A/B 的旋转。所有位姿取同一 Plug CAD 原点，坐标为 TCP 系 xyz 米、wxyz。冻结 C 继承几何库去重 Top-8、两轮既有精化、RGB 终点评分。复算读取归档候选 ID、合法性、评分及网络原始残差，用原 `update_pose` 重组。七个 Bridge 的 RGB 赢家与独立归档的实际终点一致。七个 Bridge、八个 test 与 186 个 GT 控制帧的 C 平移、旋转、ADD 和 ADD-S 逐帧与 `add-metrics-v1` 一致（绝对差限 0.00002，各指标原单位）。

**标定与样本。** `ws_observation.FirstFrames` 保存稳定抓持后的 `label_pose=T_TCP_P`，另存 `T_F_TCP`。原 train 的 episode 0–11、16–51 各取一个交接首帧，平移等权平均，旋转用 SO(3) 内在均值。锁定后才读取 test 60–67 和 Bridge。标定位移为 (0.000109, 0.010941, 51.349112) mm，四元数为 (0.00019041, 0.99999926, −0.00016228, 0.00118801)。GT 减名义中心的六轴均值为 (0.0001, 0.0109, −4.4279 mm, −0.0218, −0.1361, −0.0186°)，标准差为 (0.9949, 0.0140, 2.6058 mm, 0.0203, 1.1358, 0.0553°)，中位数为 (−0.0573, 0.0093, −4.3715 mm, −0.0186, 0.1873, −0.0314°)。训练集平均平移/旋转误差由名义的 4.609 mm / 0.972° 变为标定的 2.571 mm / 0.999°。测地均值优化平方角度，因此平均角度可以微增。

**首帧配对结果。** 连续量为样本均值，长度为 mm、角度为度。「分项/联合」依次为 Fixture 横向 <0.15 mm、绝对轴向 <0.20 mm、测地角 <0.25° 以及三项同时达标的帧数。七个 Bridge 来自 predicted 控制归档首帧，36081 的历史 reset 失败，没有可评价首帧。另七条 GT 控制重建的首帧单独保存。

| 首帧 | 方法 | 平移 | XY | 绝对 Z | 旋转 | ADD | ADD-S | 分项/联合 |
|---|---|---:|---:|---:|---:|---:|---|
| Bridge 7 | A 名义 | 0.664 | 0.394 | 0.518 | 0.473 | 0.567 | 0.249 | 0/0/0/0 |
| | B 标定 | 4.960 | 0.365 | 4.946 | 0.347 | 4.952 | 1.130 | 0/0/0/0 |
| | C 冻结 | 0.434 | 0.405 | 0.127 | 0.980 | 0.334 | 0.226 | 0/5/0/0 |
| | D 触觉平移＋名义旋转 | 0.434 | 0.405 | 0.127 | 0.473 | 0.527 | 0.328 | 0/5/0/0 |
| | E 触觉平移＋标定旋转 | 0.434 | 0.405 | 0.127 | 0.347 | 0.506 | 0.318 | 0/5/0/0 |
| test 8 | A 名义 | 5.446 | 1.715 | 5.055 | 1.352 | 5.388 | 1.168 | 1/0/1/0 |
| | B 标定 | 3.167 | 1.024 | 2.721 | 1.275 | 3.023 | 0.797 | 0/0/1/0 |
| | C 冻结 | 1.036 | 1.022 | 0.128 | 1.845 | 0.546 | 0.343 | 0/6/0/0 |
| | D 触觉平移＋名义旋转 | 1.036 | 1.022 | 0.128 | 1.352 | 0.808 | 0.479 | 0/6/1/0 |
| | E 触觉平移＋标定旋转 | 1.036 | 1.022 | 0.128 | 1.275 | 0.806 | 0.479 | 0/6/1/0 |

同一候选 CAD 完整表面按面积固定 16,384 点（seed 9217），ADD 对应点求平均距离，ADD-S 用同点集最近邻。逐帧有符号平移取估计减真值，旋转取左误差 Log(R_est R_GTᵀ)；将两者用同帧实测 TCP 旋转表示到 Fixture。相对首帧运动另用 T₀⁻¹Tₜ。在 Bridge 七帧，C/E 平均表面**平方**位移的平移项同为 0.190 mm²，旋转项从 0.117 降为 0.033 mm²，而平移与旋转的交叉项由 −0.186 变为 +0.045 mm²。原旋转误差在表面点上部分抵消了原点平移误差。表中 ADD 直接平均距离，未用平方距离替代。

| 从前者换到后者 | Bridge 平移 / 旋转 / ADD | test 平移 / 旋转 / ADD |
|---|---|---|
| A→B | 0:7:0 / 7:0:0 / 0:7:0 | 6:2:0 / 6:2:0 / 6:2:0 |
| B→C | 7:0:0 / 1:6:0 / 7:0:0 | 7:1:0 / 4:4:0 / 8:0:0 |
| C→D | 0:0:7 / 6:1:0 / 0:7:0 | 0:0:8 / 5:3:0 / 1:7:0 |
| C→E | 0:0:7 / 6:1:0 / 0:7:0 | 0:0:8 / 4:4:0 / 0:8:0 |
| B→E | 7:0:0 / 0:0:7 / 7:0:0 | 7:1:0 / 0:0:8 / 7:1:0 |

单元格内为改善:恶化:持平，数值死区为各指标原单位的 1e−6。五组严格达标均持平。逐 seed 和各指标的均值、中位数、P90、最大值均保存于缓存。

**冻结 18D Actor。** `round_10.pt` 只读加载。同帧 GT、A、B、C、D、E 各自同时用于 Actor 的装配误差和 Plug→TCP 映射。参考误差、上一实发 TCP 动作与原记录完全相同，GT 分支在全部 186 帧复核输入、mean、实发 TCP 动作和 TCP 目标。方向一致采用死区后向量内积为正，横向死区 1 µm、旋转死区 0.001°。用 GT 参考可分辨帧作分母；另用真实装配误差计算原始命令带来的解析联合内收，考察两个方向是否同时缩小超过死区。两者回答不同问题。test 首帧缺实际控制器参考状态，只评估感知。

| GT 控制 186 帧 | 横向同向 /149 | 旋转同向 /186 | 两者同向 /149 | 原始命令解析联合内收 /186 |
|---|---:|---:|---:|---:|
| GT | 149 | 186 | 149 | 66 |
| A | 96 | 64 | 51 | 5 |
| B | 100 | 70 | 54 | 0 |
| C | 62 | 130 | 44 | 84 |
| D | 55 | 163 | 49 | 48 |
| E | 60 | 162 | 55 | 36 |

独立列出的 Bridge 七首帧 C→E，旋转方向一致 2→6，两者一致 1→3，TCP 位置目标偏差 56.1→61.7 µm，旋转目标偏差 0.0234→0.0112°。在七条 GT 轨迹的后续 179 帧，横向同向 60→57/142、旋转同向 128→156/179、两者同向 43→52/142。合计 186 帧的 mean 偏差 L2 为 0.1020→0.0638，tanh 后为 0.1019→0.0637，TCP 目标偏差为 53.81→43.83 µm、0.0306→0.0091°。固定方法动作仅切换到真实力臂的平均差是 0.197/0.065 µm，主差异来自输入引起的命令变化。联合内收次数下降表明靠近 GT Actor 命令与每一帧同时缩小两种几何误差不能互相替代。

**时序与根因。** 每条轨迹沿用同一初始抓持；186 个状态来自七次抓持。首帧和后续 179 帧分别统计，逐 grasp 均值、最终帧及逐帧量见缓存。

| 问题 | 实测与解释 |
|---|---|
| 1. 抓持是否集中 | Bridge 的真实抓姿相对名义 TCP Z 平均 +0.515 mm、标准差 0.139 mm。train 的对应值为 −4.428 mm、2.606 mm。抓姿的集中程度及中心随数据来源而变。 |
| 2. 标定先验精度 | B 的 test 平移/旋转为 3.167 mm / 1.275°，Bridge 为 4.960 mm / 0.347°。Bridge 名义旋转的平均误差经标定下降 0.126°，仍高于 0.25°。 |
| 3. 触觉平移增益 | 固定同一标定旋转，B→E 在 Bridge 七帧全部改善平移，在 test 改善 7/8。Bridge 的绝对轴向误差 4.946→0.127 mm，横向均值却由 0.365 变为 0.405 mm。 |
| 4. 触觉旋转增益 | C 的平均旋转误差在两组均高于固定旋转。E 在 Bridge 改善 6/7，在 test 为 4 优 4 劣。 |
| 5. 先验、检索与精化 | 历史逐帧 `initial-gain-v1/paired.csv` 的 Bridge 平均 ADD：名义 0.5666，几何 Top-8 加 RGB 排序、未精化 0.3657，同一冻结链两轮后 0.3337 mm。从名义到最终的 0.2329 mm 改善中，检索及评分对应 0.2010 mm，两轮精化再改善 0.0320 mm。这是该顺序下的配对变化；CAD 与触觉评分的独立因果份额仍未识别。 |
| 6. 混合是否全面胜出 | E 在两组每个首帧的 ADD 均高于 C，严格达标仍为 0/7、0/8。Bridge 上残留横向误差使所有 C/D/E 首帧均未通过 XY 容差。 |
| 7. 哪些动作受影响 | 七首帧 C→E 的 Rx 命令与 GT 同号从 1/7 升到 5/7，Rz 从 0/7 升到 6/7；Y 保持 2/7。后续帧部分旋转分量反而退化，具体轴与抓姿相关。 |
| 8. Actor 偏差 | E 的 186 帧 mean 与旋转目标偏差下降。横向同向及联合内收没有同步提高。所有替换共享原物理状态，实验只测量反事实命令。 |
| 9. 时序旋转 | 后续 179 帧真实相对首帧转角中位数 0.0016°，C 报告 0.1623°。C 平均误差 1.121°，E 为 0.312°，171/179 帧改善，按抓持均值为 6/7 改善。同批完整冻结跟踪较保持自身首帧旋转在 179/179 帧恶化。C 的 ADD 0.316 mm 仍小于 E 的 0.460 mm。 |
| 10. 可辨识性 | 现有数据支持以轴向为主的平移增益和近静止抓持下的额外估计运动。触觉观测中是否存在可利用的有符号旋转信息、哪一阶段损失了它，仍需独立干预。 |

建议下一项只做稳定夹持后的成对正负 X / Ry 偏差辨识。固定开度、负载和参考，在多次独立抓持上分别比较 GT、双侧 RGB/mask、候选得分和冻结残差的方向分辨率，同时记录真实伴随平移。它能区分观测是否携带方向，以及现有估计器是否利用了该方向。本轮到离线结果为止。

**复现。** 在项目根目录激活 `pose2insert`，执行 `python scripts/grasp_prior_hybrid.py`。输入为原 first-pose 的 `frames.npz` / `expanded_raw.npz`、项目 CAD 库及完整 Plug、`decoder-root-cause-v2` 候选与跟踪原始输出、`rgb-consistent-retrieval-v1`、`perception-ablation`、历史 `add-metrics-v1` 和 18D 第十轮。程序只启动已有 Isaac 运行时以加载原模块，物理 reset、动作、训练更新均为零。输出位于 `~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/grasp-prior-hybrid-ablation-v1/`。标定与训练分布见 `calibration.json`、`distribution*.csv`；五组原始位姿、公共 CAD 样本、误差和逐指标配对结果见 `poses.npz`、`cad_points.npz`、`pose*.csv`；同帧六轴动作/目标、运动及终帧见 `actor*.csv`、`motion*.csv`、`terminal.csv`。

## 正负抓持扰动与触觉方向可辨识性（signed-grasp-observability-v1）

在 `c73aa61` 的独立 FR3 首帧抓持入口上，使用 00015、双侧 WS 安装和原 GelSight RGB 光学代理。三个随机基础条件 74091/74092/74093 各自固定其他抓持设置，以固定随机顺序执行中心、TCP X ±0.15/0.30 mm、Plug 局部 Ry ±0.25/0.50°。组内预设相同的 pad Z，三组分别约 6.959、6.922、7.081 mm。实际判断均相对于同组稳定中心帧，用 CAD 原点位置差和 TCP 系左旋转差 Log(R R₀ᵀ)。名义姿态近 Rx(π)，局部 +Ry 对应 TCP 负 Ry。旋转围绕 CAD z=39.5 mm 处的抓持点。另存原点和抓持点位移，区分旋转力臂和真实夹持运动。

**历史 48 次。** 从原训练两个采集器的固定 seed 41/1481 重建放置指令，并将两份原采集日志的 HOLD 载荷、相对运动与每个 episode 对齐。稳定抓持参考点 X 与预设 X 同号 47/48，CAD 原点 X 同号 33/48，TCP Ry 与预设符号经坐标变换后同号 47/48。原点 X 落入 −/+0.15 mm 附近（±0.05 mm）的数量为 4/0，−/+0.30 mm 为 1/2；TCP Ry 落入 −/+0.25° 附近（±0.10°）为 0/6，−/+0.50° 为 2/3。1,128 对历史抓持中，按平移/0.15 mm、转角/0.25°联合距离最近的 48 对，左右 RGB 平均差 1.47/1.49 DN，最远 48 对 2.36/2.29 DN。历史数据库有联合变化，也缺少独立有符号对照。原 NPZ 含实际深度参考；RGB 空载参考沿用原 ws-rgb 归档，历史载荷取 HOLD 均值。

**物理采集。** 27 次尝试、27 次合法抓持、零重试。每次使用原双指预开、闭合、预载和 360 子步保持。左右最终法向载荷分别为 2.547–2.567 N 和 2.552–2.570 N。保持窗口相对抓姿的最大实测偏移为 0.0064 mm、0.0089° 以内；归档还保留 PhysX 末步世界速度，两者的参考系和物理量不同。每次实际左右开度、完整帧、空载参考、有效域、关节和刚体状态及尝试号均在独立缓存。每个非中心条件的实际方向都超过预设分析死区（0.01 mm / 0.02°）且与预设换算同向。X 组正负 CAD 原点间距均值为 0.300/0.600 mm；Ry 两档实际正负旋转间距均值为 0.494/1.006°，同时引入 0.338/0.699 mm 的原点 X 间距。

| 扰动幅值 | 左 RGB 正负差 / 同条件重复差，DN | 右 RGB 正负差 / 重复差，DN | 左右 mask 正负 Dice 损失 | 左右 mask 正负边界距离，像素 |
|---|---:|---:|---:|---:|
| X 0.15 mm | 0.522 / 0.145 | 0.653 / 0.150 | 0.046 / 0.052 | 0.90 / 1.02 |
| X 0.30 mm | 0.823 / 0.143 | 0.895 / 0.150 | 0.096 / 0.105 | 1.89 / 2.06 |
| Ry 0.25° | 0.301 / 0.260 | 0.569 / 0.251 | 0.412 / 0.366 | 10.90 / 8.01 |
| Ry 0.50° | 0.764 / 0.153 | 0.816 / 0.161 | 0.508 / 0.427 | 11.89 / 9.39 |

每格含 3 个组内相反符号配对或 6 个跨组同符号重复配对。逐侧接触区和非接触区 RGB、面积、质心、边界和组别均有归档。按实测符号、同预设幅值，在剩余两个基础组取类别均值原型，以原始观测至原型的均方距离判号。每一折保留整组，原 test 和 Bridge 样本均未参与。X：RGB / mask 均 12/12，开度 4 对、6 错、2 次平票。Ry：RGB 12/12、mask 11/12、开度 10/12、左右载荷 9/12。在 X 组，正负帧平均开度差不足 0.01 µm，伴随转角约 0.0001°，观测方向重复出现。Ry 的 ±0.25° 对平均开度差 4.75 µm，±0.50° 对为 0.93 µm，另有 CAD 原点横移。Ry 的 RGB 判别结果适用于这些真实耦合抓姿，不能识别独立 Ry 的光学贡献。

**候选、Memory 与 Decoder。** 所有 27 帧各使用自己的实测开度、无载参考及有效域，完整比较原 2,528 项库的几何与 RGB 同口径评分，沿用原去重。预先固定的公共候选为库的名义抓姿，全部帧合法。公共候选独立以单候选运行，实际几何 Top-8 按原八候选批次运行；两者独立得到两次 raw residual。冻结 B 的精化器始终使用几何比较通道，实际选择仅用合法终点的 RGB 代价。GT 用于同刻左乘残差标签及事后 Oracle。全程仅重用 18D round_10 的冻结 Encoder/Decoder。

| 证据链 | X 平移 | Ry 旋转 |
|---|---|---|
| 实际抓姿与混杂 | 相对各自中心，12/12 保留预设方向，正负组伴随的 Z、旋转、开度和载荷变化很小。 | 12/12 保留换算后的方向。仅用实测 CAD 原点 X 判 Ry 已达 12/12；抓持点 X 判对 10/12。角度、平移力臂、部分开度/载荷线索仍然耦合。 |
| 观测及 Memory 的留组判号 | RGB、mask、正常 Memory、中心低维输入＋当前 RGB 的 Memory 均 12/12；中心 RGB＋当前低维为 6/12。 | 依次为 12/12、11/12、11/12、11/12；中心 RGB＋当前低维为 7/12。mask 判错发生在 74091 的局部 +0.25°。 |
| 最近合法候选进入 Top-8 | 几何 7/12，RGB 全库 3/12，最近候选排名中位数分别 4、49.5。 | 几何 3/12、RGB 全库 1/12，排名中位数 22、171.5。 |
| 成对大小顺序正确 / 同组中心两侧均正确 | 几何 Top-1 为 6/6 和 1/6；RGB 全库 Top-1 为 2/6 和 0/6；冻结 B 的 RGB 终点为 6/6 和 1/6。 | 依次为 2/6 和 0/6、5/6 和 0/6、2/6 和 0/6。 |
| 公共候选的实际 raw 更新 | 第一轮 12/12 朝所需方向，中位幅度仅为所需的 1.91%；第二轮 2.49%。该候选的 12 个 X 真值标签全部为负，无法用它检验绝对 X 残差跨零。正负状态引起的首轮 X 输出差仅约为实际间距的 0.9–1.7%。 | 第一轮可分辨且正确 2/12，中位幅度比 0.24%；第二轮 7/12、0.37%。三对 ±0.50° 的真实标签跨零，首轮可分辨的正确双向输出为 0/3。 |
| 实际几何 Top-8 纠偏 | 第一轮有 96 个可判 GT 标签，69 个输出超过死区且同向，中位幅度比 0.92%；第二轮 67/96，1.08%。 | 第一轮 52/96，1.59%；第二轮 48/95，1.29%。RGB 最终选中的候选，其第一轮 Ry 仅 1/12 可分辨且同向。 |
| 终点选择对方向的影响 | 实选相对同组实测中心的绝对符号对 10/12；事后 Oracle 对 12/12。 | 实选 7/12，事后 Oracle 12/12。Oracle 能正确排序 6/6 对，实选 2/6。 |

每个自由度 12 个有符号样本形成六个正负配对。成对顺序要求输出间距达到 0.01 mm 或 0.02°；中心两侧均正确，还要求两端相对同组中心的同方法输出均越过相应死区。原始残差按网络尺度 1 mm / 1° 还原，用 0.001 mm / 0.001° 判断输出方向可分辨；所需 GT 方向使用物理扰动死区。所有混淆矩阵（含平票）、逐组标签、幅度和误差均在缓存。三个基础组是三次留组对照，不能把同组多个候选当作独立抓持。

**精度与输入干预。** 对 27 个稳定首帧，实际 RGB 终点的平均平移/旋转/ADD 为 0.498 mm / 0.868° / 0.326 mm；同八个合法终点事后按几何距离取最佳为 0.233 mm / 0.460° / 0.188 mm。RGB 选中该事后最佳 8/27 次。全部 216 个几何 Top-8 初值与全部精化终点中均无同时满足 Fixture XY、|Z|、旋转三项容差的候选，故本组不能估计“已达标却被推出”的概率。全库最近候选及 0.15 mm 三维范数 / 0.25° 粗近邻覆盖另存 `ranking.csv`，两种精度定义分开。

公共候选下，固定低维输入时正负 RGB 在 Encoder Memory 中仍可分辨。交换正负 Memory 的 L2 差中位数为 X 0.099、Ry 0.084，Decoder 六维 raw 输出变化却仅约 1e−7（各分量归一化）。只清零第三个 mask 差通道，六维 raw 变化中位数分别为 0.0138、0.0139；换成相反一侧观测条件的差通道为 0.0198、0.0218。直接替换开度为本组中心值的输出变化分别约为 0、2e−7。固定公共候选时仍保留代表原图及候选的其余通道。固定同一观测、改用它的不同真实 Top-8 初值时，X/Ry 输出跨度的中位数分别为 0.0189 mm、0.0308°；候选位姿和对应渲染同时改变，无法把这一跨度单独归于网络的候选位姿条件。置零与交换均为离线干预。

**研究判断。** X 的光学信号穿过了二值 mask 与 Encoder，主要损失出现在怎样把配对差异变成方向和幅度都合适的残差。优先检验 Decoder 在**同一真实观测、位于 GT 两侧的合法候选**上能否利用已保留的信息给出足量、反向的 X 更新。终点排序也有损失，单独修排序在本组最多仍为严格达标 0/27。Ry 至少同时受到机械耦合、粗候选和微弱残差影响。现阶段保留抓持旋转先验作为对照；对 Ry 监督做选择前，优先在固定 CAD 原点 X、匹配开度/负载条件下区分正负 Ry。当前实验只支持仿真 GelSight 代理下三个基础条件的结论。本轮在离线归因后停止。

复现环境为 `pose2insert`、Isaac Sim 5.1.0、Isaac Lab v2.3.2。保留原首帧抓持求解器、光学设置和夹持参数。以下命令在项目根目录运行。缓存目录为 `~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/signed-grasp-observability-v1/`；采集入口复用已完成的抓持，尝试日志用于累计 36 次硬上限。每个 `grasp_*.npz` 是一次物理记录，`cad_*.npz` 含两种全库代价、Top-8 和原始两轮残差，`intervene_*.npz` 含受控 Memory 和输出。分组、逐配对 CSV 与 `paired_rgb_masks.png` 直接从这些记录产生。

```bash
conda activate pose2insert
python scripts/signed_grasp_results.py history
python scripts/run_00015.py --reset-frames signed-grasp --headless --enable_cameras --kit_args="--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
python scripts/signed_grasp_model.py cad
python scripts/signed_grasp_model.py intervene
python scripts/signed_grasp_results.py all
```

## 冻结 Decoder 的有符号 X 纠偏场（decoder-signed-response-v1）

从 `eecdc0e` 的 27 份稳定抓持档案重放冻结 B。三个基础组各有一个实测中心和四个真实 X 抓持，12 个 X 帧用于方向诊断。组中心候选与 GT±X 候选均由评价标签构造，仅用于离线探针。历史 CAD Top-8 始终使用归档的真实检索索引。两轮之间按 T1 重新渲染；两轮的目标均为 TCP 系 CAD 原点的平移差和左乘旋转差 Log(Rgt Rᵀ)，raw 的单位分别对应 1 mm 和 1°。针对 X 预设 1 µm 输出死区，方向正确且幅度小于当前所需一半计作不足。新实验没有物理步、reset、网络更新或新权重。

**同一观测，候选跨越 GT。** 12 个中心候选和 84 个 GT 邻域候选全部合法，两轮后仍全部合法。表中每个方向分母为 12，双向要求同一观测的两个候选均朝正确方向且越过死区。幅度比为每个候选绝对比值的中位数；第二轮的分母按 T1 重算。

| 初始候选距 GT | 轮 | 需正向判对 | 需负向判对 | 成对双向 | 死区 / 错向 / 判对但不足（共24） | 输出绝对幅度中位 | 绝对幅度比中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 µm | 1 | 6 | 4 | 0/12 | 5 / 9 / 10 | 2.15 µm | 4.29% |
| 50 µm | 2 | 0 | 12 | 0/12 | 2 / 10 / 12 | 5.87 µm | 12.74% |
| 150 µm | 1 | 6 | 5 | 0/12 | 3 / 10 / 11 | 2.24 µm | 1.49% |
| 150 µm | 2 | 1 | 12 | 1/12 | 1 / 10 / 13 | 5.63 µm | 3.78% |
| 300 µm | 1 | 6 | 9 | 3/12 | 6 / 3 / 15 | 2.43 µm | 0.81% |
| 300 µm | 2 | 0 | 12 | 0/12 | 3 / 9 / 12 | 4.52 µm | 1.52% |

初始误差从 50 到 300 µm 增加六倍，第一轮绝对输出只从 2.15 到 2.43 µm。三个距离两轮后剩余绝对 X 误差中位分别为 49.19、149.07、297.67 µm。72 个非零起点中 59 个连续两轮输出都小于当时所需幅度的 10%；36 个两轮 X 输出异号，19 个先降低绝对 X 误差又在第二轮增大。第二轮 71/72 个输出指向负 X。exact GT 起步的 12 个候选，第一轮绝对 X 位移中位 1.87 µm，两轮后中位 X 误差 6.75 µm，全平移和全转角误差均值 0.0462 mm、0.0262°。

**同一中心候选，更换真实抓持。** 在 ±0.15 mm 的三组配对上，第一轮 1/3 对双向正确；±0.30 mm 为 3/3。后者的绝对幅度也只有所需的 1.74%（中位），两档第二轮均为 0/3。固定候选时真实观察能影响输出；较大间距上出现的首轮换向没有转化成稳定的两轮纠偏。

**比较图与 CAD 代价。** 按 δ 分层，使用另外两个基础组的正负原型，以均方像素距离判别留出组的单个比较图。仅 difference 通道在三档均为 24/24。完整三通道分别为 16/24、24/24、24/24；仅 observed 在三档均为 24 次平局，同一真实图对两侧候选完全相同。仅 rendered 分别为 15、15、21/24。配对去均值后 rendered 和 difference 均可分，故单独保留单图结果；配对去均值并非单候选部署规则。只有三个独立基础组。

| 有限差分位置与判据 | 50 µm | 150 µm | 300 µm |
|---|---:|---:|---:|
| GT 代价严格低于两个邻点，几何 / RGB | 10/12、12/12 | 12/12、12/12 | 12/12、12/12 |
| 同组中心，较低代价方向指向 GT，几何 / RGB | 12/12、12/12 | 12/12、12/12 | 12/12、12/12 |
| 实际几何 Top-1，较低代价方向指向 GT，几何 / RGB | 7/12、8/12 | 7/12、11/12 | 7/12、10/12 |

在七个离散采样点上，围绕实际 Top-1 的 12 条 RGB 曲线中有 10 条出现至少两个内部局部极小点。结果描述固定其余自由度时的 X 截面；GT 两侧代价不对称本身没有规定的梯度符号。实际粗位姿处的评分方向和近 GT 的表现有明显差异。

**条件输入在网络中的传播。** 六个正负配对均固定同组中心候选。比较图沿用各帧的双侧实测关节位置，送入 Decoder condition 的开度统一为配对平均，同时保存实测开度对照。四种正负 Memory、comparison 组合中，两个交叉组合属于离线错配。保持负抓持 comparison，只换成正抓持 Memory，六维输出变化范数中位为 8.49×10⁻⁸；只换 comparison 时为 0.0388。只换 comparison 的六个 X 输出差均为正，中位为 +7.12 µm。小幅有符号响应与较大的固定方向偏置可以同时存在。

| 正负配对、只换 Memory | 差值 L2 中位 | 相对原激活范数中位 |
|---|---:|---:|
| 原始 Memory | 0.0991 | 4.34×10⁻⁴ |
| 第一层归一化 K/V | 0.0969 | 4.33×10⁻⁴ |
| 第一层 cross-attention 输出 | 0.00318 | 2.84×10⁻⁵ |
| 第一层后 query token | 0.000168 | 1.11×10⁻⁵ |
| 第二层归一化 K/V | 0.0971 | 4.34×10⁻⁴ |
| 第二层 cross-attention 输出 | 0.00345 | 1.99×10⁻⁵ |
| 第二层后 query，即 head 输入 | 0.000250 | 7.73×10⁻⁶ |
| 六维 head 输出 | 8.49×10⁻⁸ | 2.02×10⁻⁶ |

两层均读到变化的 K/V，第一次注意力聚合时已经明显衰减。只换 comparison 时，comparison token 差值范数中位 67.9，head 输入差为 8.41。各层宽度、尺度不同，不能单凭范数推断某一个层丢弃了全部符号信息。

以真实配对中点的反向梯度与输入差做内积，另做有限差分，仅求网络可微段。FP64 复制相同冻结参数，沿整段输入变化对 X 的响应绝对中位分别为 Memory 7.30×10⁻⁹、comparison 7.12×10⁻³；固定图与 Memory，仅将候选 X 条件从 −0.15 到 +0.15 mm 时为 3.26×10⁻⁴（约 0.326 µm）。中点方向导数分别为 7.30×10⁻⁹、8.18×10⁻³、3.26×10⁻⁴；按输入向量 L2 单位化后为 6.55×10⁻⁸、2.66×10⁻⁴、1.09/m。应比较实际跨度再解释空间单位。FP32 的微小 Memory 响应受舍入与运算路径影响，FP64 的梯度和差分仍检出这一微弱依赖。相同 FP32 输入及前向模式重复运行的 X 差为零；切换梯度记录路径最大相差 3.73×10⁻⁹。逐轴正负主效应、交互、重复前向、ULP 以及三种差分跨度均归档。CAD 重渲染保持不可微。

**与实际 Top-8 的配对解释。** 在 12 个 X 抓持的 96 个实际候选中，第一轮需 +X 的 28 个只判对 12 个，需 −X 的 68 个判对 57 个；对应绝对幅度比中位为 0.73% 和 1.53%。RGB 实选与按历史归一化位姿距离事后选出的 Oracle，其 ADD 均值在 X 子集为 0.251/0.145 mm，在全部 27 帧为 0.326/0.188 mm。两者严格达标均为 0/27。重排有损失，候选集中也缺少严格达标的终点。GT 两侧的诊断不用于推理和选模。

**结论与下一项实验。** X 的观测和局部候选差分都可判号。最清楚的失效在于 Decoder 很少双向纠正、输出幅度对误差距离响应很弱，以及第二轮稳定偏向负 X。对于本次真实配对，comparison 对 X 输出的影响大于直接候选 X 编码，Memory 传播到输出的影响极小。真实粗候选还叠加了 CAD 评分的非单调性。上述现象与历史监督消融的端点失败相容；本实验未检验各次训练中失败的唯一机制。下一项优先单独检验 Decoder 从 candidate-conditioned difference 到有符号残差的读出：固定其他输入和训练计划，在独立抓持组按侧别、距离检验两轮换向、增益和 exact GT 的零更新，再考察是否迁移到真实 Top-8。Ry 仍有抓持点力臂混杂，本结果仅覆盖仿真光学代理和 X。

**复现与归档。** 使用 pose2insert 环境、Isaac Sim 5.1.0、Isaac Lab v2.3.2，只启用离线 CAD 与冻结网络。实验主机重启后实时内核没有可用 NVIDIA 驱动，本轮使用 CPU Warp 和 PyTorch FP32 推理。27/27 历史 RGB 胜出槽及所有 Top-8 合法标志一致。相对历史 CUDA，raw 分量最大差 4.83×10⁻⁵（平移等效 <0.049 µm），逐候选位姿三维平移差最大 0.072 µm，RGB mask 代价最大差 0.00263。部署统计取原始归档。结果在 18D 实验的 `decoder-signed-response-v1/`，含逐候选 T0/T1/T2、三时刻六轴标签、两轮 raw、合法性、原型逐条预测、CAD 曲线、激活与敏感度、实际 Top-8 对照及图片。

```bash
conda activate pose2insert
cd ~/pose_while_inserting
POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python scripts/decoder_signed_response.py
python scripts/decoder_signed_summary.py
```

## 冻结 Decoder 的 X 线性读出（decoder-x-readout-probe-v1）

基于 `a9e856e` 的冻结 B，只研究 T0 的一次更新。原始 difference 曾在按距离分层的判号任务中得到 72/72；本次探针必须从单个候选预测连续的有符号修正，输入中没有距离档、配对号或 GT 标签。保持真实双侧 RGB、实测夹持和原 CAD comparison。仅拟合六组带截距的线性 Ridge，原始第一轮输出和零更新为参照。

### 数据和拟合

原 train 48 抓持、validation 8 抓持分别构造 240/240、40/40 个合法拟合/选模候选（每帧 0、±50、±300 µm）。六组权重锁定后才计算 train、validation 的 ±150 µm（96/96、16/16 合法）以及原 test 八帧全部七个候选（56/56 合法）。扰动沿 TCP X 轴移动 CAD 原点，其余五轴固定为该帧 GT。另有三个 signed-grasp 基础组、六对独立于原 split 的真实正负条件，12/12 个中心候选合法。七个 Bridge seed 未进入本次实验。每次前向的 hook 与无 hook 位姿输出逐元素相同。使用项目 pose2insert 环境、Isaac Sim 5.1、Isaac Lab v2.3.2、CPU 离线 Warp 与 PyTorch，没有新物理采集。

各组保留空间排列，按 train 加权均值中心化，再除以整组一个加权元素 RMS。各抓持等权，每抓持三档等权，同档两侧各半。求解归一化 X 标签上的加权平均平方误差加 λ‖w‖²，截距不惩罚；五个 λ 为 1e−6、1e−4、1e−2、1、100，按 validation 同权三档 MAE 最小选择，同分选较大者。输入维数不同，λ 和斜率只在本协议下比较。预测后没有再次标定。

| 输入取点 | 维数 | 选中 λ | 拟合三档 train / validation MAE，µm |
|---|---:|---:|---:|
| 双侧 observed − rendered 差分 | 24,192 | 100 | 100.79 / 105.10 |
| 完整双侧三通道 comparison | 72,576 | 100 | 84.19 / 103.72 |
| comparison CNN 最后一块输出，加入位置和侧别前 | 50,688 | 1e−6 | <0.01 / 86.74 |
| 最终 query，head 首层 LayerNorm 前 | 128 | 0.01 | 91.32 / 116.36 |
| 同一 query，LayerNorm 后 | 128 | 0.01 | 90.55 / 114.83 |
| 条件 MLP 的 10 维输入及 128 维输出，只含候选和开度 | 138 | 0.01 | 122.29 / 117.41 |

### 留出抓持与未见幅度

一次更新的预测 MAE 等于更新后的真实绝对 X 残差。表中按独立抓持汇总，误差单位为 µm。gain=1 表示两侧的预测差完整反映了目标差，双向正确还要求两侧各自越过 1 µm 死区且指向 GT。零更新统计中，相等的误差不计作缩小。

| 输入或参照 | ±150 MAE，train / val / test | test exact GT 平均漂移 | test ±50 / ±300 MAE | test ±150 增益 | test ±150 双向正确 | test ±150 实际缩小 |
|---|---:|---:|---:|---:|---:|---:|
| difference | 119.3 / 118.7 / 128.9 | 47.5 | 61.4 / 249.4 | 0.181 | 3/8 | 11/16 |
| comparison | 98.4 / 106.4 / 125.1 | 85.7 | 90.4 / 221.9 | 0.301 | 1/8 | 8/16 |
| cnn_spatial | 27.3 / 96.8 / 216.5 | 222.2 | 210.3 / 190.5 | 0.852 | 2/8 | 5/16 |
| query_pre_ln | 91.0 / 95.1 / 155.5 | 115.1 | 115.7 / 262.1 | 0.162 | 1/8 | 8/16 |
| query_post_ln | 91.2 / 93.7 / 156.9 | 120.4 | 120.8 / 267.5 | 0.169 | 1/8 | 8/16 |
| candidate_only | 141.4 / 141.2 / 141.1 | 26.3 | 50.7 / 282.2 | 0.059 | 2/8 | 10/16 |
| 原冻结 B | 149.4 / 150.1 / 150.3 | 4.3 | 49.6 / 299.7 | −0.002 | 0/8 | 7/16 |
| 零更新 | 150 / 150 / 150 | 0 | 50 / 300 | 0 | 0/8 | 0/16 |

CNN 展平读出在 train 新幅度双向正确 48/48，validation 为 7/8，test 为 2/8。test 的成对增益仍达 0.852，但 ±150 的组内偏置绝对值平均 216.5 µm；exact GT 的最大漂移达 448.0 µm。候选移位可读，同一抓持的两侧也可以一起被推偏。query 汇总后的增益明显变小，绝对误差却没有沿网络逐层单调恶化。pre/post LN 的 test 双向数在三档均相同（1/8、1/8、2/8）。按相同规则看不到 LayerNorm 造成突发损失。原 B 的 exact GT 保持比六个 Ridge 探针好，增大响应伴随了实际的保持代价。

### 固定候选，改变真实触觉

沿用三组各自的实测中心 GT 作为诊断候选。同对使用平均开度作为 Decoder 条件，CAD 按各观测的实测关节位置渲染。Encoder 使用组中心 low 与各自实际 RGB。按两份真实 GT 算目标差，约为 300 或 600 µm。表中增益为六个配对各自预测差/真实目标差的平均。真实单帧目标的正负和各轴几何的精确数值可由归档追溯。

| 输入或参照 | 正负预测排序正确 | 两侧均正确 | 平均增益 |
|---|---:|---:|---:|
| difference | 6/6 | 0/6 | 0.029 |
| comparison | 6/6 | 0/6 | 0.057 |
| cnn_spatial | 6/6 | 0/6 | 0.285 |
| query_pre_ln | 6/6 | 5/6 | 0.515 |
| query_post_ln | 6/6 | 4/6 | 0.497 |
| candidate_only | 0/6（全平） | 0/6 | 0 |
| 原冻结 B | 6/6 | 4/6 | 0.015 |
| 零更新 | 0/6（全平） | 0/6 | 0 |

错配敏感性对照进一步将每对的 Memory 固定为组中心 Memory，此时只让真实 comparison 改变。两个 query 探针仍为 5/6、4/6，整对预测差相对正常条件最多改变 0.0062、0.0071 µm。固定候选下观察到的 query 响应可由这批 comparison 变化解释；跨抓持时并不能据此假设 query 只使用触觉。候选单独在留出 test 有约 0.059 的增益，也证实只改变候选时可利用几何先验取得部分分数。

### 归因、复现和归档

优先检查 comparison 空间特征汇总到 query 时，**随候选位移变化的增益**与**不同抓持下的零点偏置**如何分别被保留。现有空间特征在留出抓持内有很强的差分响应，但不能给出可靠的绝对残差。下一步若检查汇总路径，应同时看配对增益和 exact GT 保持；只把头换成幅度更大的回归器，同样可能推坏精确初值。对于固定候选、更换真实观测的子任务，原 head 对 query 的现成方向信号确实读得偏弱。对于留出抓持的候选精化，post-LN 线性头仍未做到可靠纠偏；整个故障不能定位到原 head。CNN 与 query 的维数、信息来源不同，本实验衡量线性可读性，不证明某层不可逆地丢失信息。八个 test 抓持与三个固定基础组分别计数。结果只针对 T0 单次 X 更新，不评价实际 Top-8、多轴或闭环性能。

```bash
cd ~/pose_while_inserting
conda activate pose2insert
POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_readout.py
```

独立目录为 18D 实验下的 `decoder-x-readout-probe-v1/`。其中 `candidates.csv` 与 `features/` 以文件名和行号一一对应，`feature_sites.csv` 记录维数和取点。各组 `*_ridge.npz` 保存训练均值、RMS、截距、全部 λ 的系数和选中行。`regularization.csv` 保存全部 30 次拟合和验证分数，`predictions.csv`、`episode_metrics.csv`、`episode_slopes.csv`、`split_metrics.csv`、`exact_gt.csv` 给出候选、抓持与误差档位明细。正常与固定 Memory 的配对数据分开，三张 test 图分别显示预测与目标、组内增益和 exact GT 漂移。

## 同组真实观测与共享候选的 X 交叉响应（decoder-x-crossed-response-v1）

基于 `11c920a`。三个 signed-grasp 基础组各取实际 −X、中心、+X 三张已存观测，预设幅度只用 ±0.15 mm。每组的三份实测完整 TCP 系抓姿直接作为共享候选，同一列使用相同完整位姿。三组相对中心的实测 X 分别为 [−149.924, 0, +150.032]、[−150.031, 0, +149.915]、[−150.043, 0, +150.011] µm。跨单元非 X 平移向量范数最大 0.136 µm，伴随转角最大 0.000224°。目标按实际 GT 减候选计算，六轴标签使用原平移加法与左乘旋转约定。

共 27/27 个主单元、9/9 个原生对角合法。主矩阵的 Decoder 开度取本组三帧实测均值，Encoder 使用中心 low 与当前实际 RGB，CAD 取观测行的实际关节、reference 与 valid。原生对角恢复该帧实际 low、RGB 和开度。三个组的最大跨行开度差 0.01491 µm，单指关节差至多 0.00792 µm。27 个固定列跨行配对中，reference 有效域内差值、valid/available 变化和左右 rendered mask 异或像素数均为零。observed mask 异或像素数左侧最多 136、右侧最多 153。列响应衡量真实观测条件的整体变化。每个主对角与原生对角的 comparison、CNN 特征及 CNN 预测逐元素相同。

复用原冻结 B 的 round_10.pt 和上一轮 cnn_spatial、query_post_ln、candidate_only 三组已选 Ridge 的均值、整体 RMS、系数和截距。三个 λ 分别为 1e−6、0.01、0.01。另保存原 B 的第一轮 X 和零更新。9 张物理观测、3 个基础组构成全部数据；新增物理数据、网络更新、探针更新均为零。

### 同一网格里的行与列

中心行固定中心观测、移动候选；中心列固定中心候选、改变实际观测条件。表中依次为中心行斜率 / 中心列斜率，理想值均为 1。每项仅用本组三个实际目标和各自对应的输出拟合。对角输出另行直接测量。

| 基础组 | CNN 探针 | post-LN query 探针 | 原冻结 B | 仅候选探针 | 零更新 |
|---|---:|---:|---:|---:|---:|
| 74091 | 0.583 / 0.314 | 0.019 / 0.555 | −0.002 / 0.009 | 0.053 / 0 | 0 / 0 |
| 74092 | 0.520 / 0.290 | −0.171 / 0.534 | −0.005 / 0.005 | 0.053 / 0 | 0 / 0 |
| 74093 | 0.448 / 0.288 | −0.661 / 0.131 | 0.006 / 0.017 | 0.052 / 0 | 0 / 0 |

CNN 在 27 个主单元的输出全部为正（+2.56 至 +251.15 µm），能随目标变化但不能跨过零点。query 在前两个组的中心列有较大增益，第三组中心行甚至出现反向关系。仅候选探针在固定列中的输入与输出完全相同，三组列增益均为零。

### 零点、双向率与实际误差

对角为 exact GT。下表绝对漂移以 µm 报告，主 / 原生在表中精度下相同。中心行和中心列分别以 3 对为分母；交换以 9 对为分母。双向判对要求两侧输出都朝各自 GT 且超过 1 µm。误差缩小独立根据更新后的绝对误差计算。

| 方法 | 对角绝对漂移均值 / 中位 / 最大 | 原生与主对角最大绝对差 | 中心行 / 列双向正确 | 交换双向正确 / 两侧均缩小 | 非对角 MAE | 非对角缩小 |
|---|---:|---:|---:|---:|---:|---:|
| 冻结 B | 1.94 / 2.07 / 3.53 | <0.000004 | 0/3、1/3 | 4/9、4/9 | 198.31 | 12/18 |
| CNN | 121.74 / 118.46 / 161.71 | 0 | 0/3、0/3 | 0/9、0/9 | 147.06 | 9/18 |
| query_post_ln | 49.12 / 28.76 / 160.79 | <0.00050 | 0/3、1/3 | 3/9、4/9 | 161.92 | 13/18 |
| 仅候选 | 23.68 / 23.46 / 32.21 | <0.00016 | 0/3、0/3 | 0/9、0/9 | 194.74 | 9/18 |
| 零更新 | 0 / 0 / 0 | 0 | 0/3、0/3 | 0/9、0/9 | 199.99 | 0/18 |

CNN 三组的对角平均绝对漂移分别为 121.54、110.77、132.93 µm。query 对应为 31.67、17.96、97.72 µm，非对角 MAE 为 134.95、146.69、204.10 µm；74093 的零更新 MAE 为 200.04 µm。CNN 九个交换配对共同偏置全部为正，均值 +128.46 µm。query 交换配对的反对称误差绝对值均值 129.30 µm。原 B 虽有若干次符号正确，九对平均增益仅 0.007。已对 45 个方法-交换配对分别核对 MAE 与 max(|bias|, |1−gain|·d) 相等。

**判断与唯一后续建议。** 最清楚的共同问题是观测与候选完全匹配时，CNN 探针仍稳定给出较大的正修正；改回原生条件也维持该偏置。query 探针在固定候选下能读出部分真实观测变化，但移动候选时没有稳定的同向反馈，跨组零点也变化很大。证据不足以把问题定位到 query 汇总或原 head 的某一层，也不支持直接旁路 CNN。下一步只检查**原生 exact-GT 匹配点的零点偏置来源**：在已有原 train/test 和 signed-grasp 的匹配观测上，用同一冻结 CNN 探针，将预测拆为截距及各侧空间位置的线性贡献，对照 observed−rendered 边界差异，检验相同偏置是否跨抓持重现。这可以区分优先查观测与 CAD 的系统差异，还是查读出对抓持分布的依赖。现有三组不足以对两者作因果区分，本次没有校准输出或改变结构。

```bash
cd ~/pose_while_inserting
conda activate pose2insert
POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_crossed.py
```

数据位于 18D 实验的 `decoder-x-crossed-response-v1/`。`frames.csv`、`states.csv`、`sources.csv` 保存来源与输入条件，`states.csv` 中方法列均为预测 µm，六轴 `target_*_raw` 为原 Decoder 单位（分别对应 1 mm、1°）。三个按组命名的 NPZ 保留共享候选 [x,y,z,w,qx,qy,qz]、标签、合法性、预测/误差矩阵、实际特征和渲染 mask；矩阵按观测行、候选列排列。每组三行热图分别显示目标、预测、预测减目标，三组共用同一对称 µm 色标。`geometry.csv` 为固定列跨行的几何差，`lines.csv` 保留各行列原始三点、斜率与截距，`center_pairs.csv`、`swaps.csv`、`diagonal.csv`、`summary.csv` 分开报告各分母。

### 冻结 Decoder 的历史 Memory 对 X 纠偏的影响

`decoder-x-history-memory-v1` 在同一动作前状态上比较原 Encoder 的两种输入窗口。单帧组只保留当前帧；历史组使用回合内至多 30 帧的真实双侧 RGB 和机器人状态。两组共享当前帧的 Encoder tokens、真实开度、候选、CAD 渲染和 comparison。权重来自 18D 的 `round_10.pt`。每帧以手内 GT 及 TCP 系 CAD 原点 X 偏移 ±150 µm 为三个诊断初值，各自只执行一次冻结 B 的原 Decoder 更新。候选按帧独立构造，输出不递推。

数据来自 `perception-ablation/gt` 已归档的八个 Bridge reset。36081 交接失败，七条 GT 控制轨迹共有 186 个动作前观测，排除末动作之后的 terminal observation。558 个候选全部合法，两个分支共 1,116 次候选输出。七个首帧的 Memory 和输出均逐项一致。其余 179 帧用于历史效果比较，其中 58 帧具有完整 30 帧窗口。新增物理数据、reset 和参数更新均为零。

| Seed | 有历史的帧数 | 单帧 / 历史的双向正确帧 | 单帧 / 历史的更新后绝对 X 误差均值（µm） |
|---|---:|---:|---:|
| 36082 | 10 | 0 / 0 | 149.7484 / 149.7484 |
| 36083 | 9 | 0 / 0 | 151.0013 / 151.0015 |
| 36084 | 45 | 0 / 0 | 151.1950 / 151.1950 |
| 36085 | 49 | 0 / 0 | 151.0768 / 151.0771 |
| 36086 | 8 | 0 / 0 | 149.5610 / 149.5608 |
| 36087 | 48 | 0 / 0 | 150.4517 / 150.4521 |
| 36090 | 10 | 0 / 0 | 150.7456 / 150.7458 |

双向正确要求两侧各自朝 GT 且输出超过 1 µm。两组均为 0/179；逐侧计算，均有 170/358 次更新使误差缩小。七条轨迹等权时，单帧 / 历史的平均剩余误差为 150.5400 / 150.5401 µm，成对增益为 −0.003600 / −0.003601（理想值 1），exact GT 初值的平均绝对漂移为 3.3449 / 3.3463 µm。加入历史后，Memory 的相对 L2 变化按轨迹等权为 0.0948%；在 179×3 个配对候选上，X 输出变化绝对值的中位数为 0.00186 µm，最大值为 0.00334 µm。

这些轨迹的手内相对运动很小。历史确实进入了模型，但在这组输入上没有改善原输出头的单步 X 双向纠偏。结果不能区分过去帧提供的额外线索本来很少，还是 Decoder 对这些线索响应很弱，也不能推断发生明显滑移时历史的作用。对 X 后续优先检查原生观测与候选匹配时的 comparison 和读出零点。

在项目根目录、`pose2insert` 环境中运行：

```bash
POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_history.py
```

结果写入 `~/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/decoder-x-history-memory-v1/`。`coverage.csv` 保留 reset 分母；`candidates.csv` 保存实际目标、合法性和两组有符号输出；`frames.csv`、`per_seed.csv`、`seed_equal.csv` 分别给出逐帧、逐轨迹和等权汇总。

### X 纠偏的比较图零点定位（decoder-x-mask-origin-v1）

取 signed-grasp 三个基础组各自的 −0.15 mm、中心、+0.15 mm 三张既有观测。对每张观测构造完整手内 GT 及其 TCP 系 X±150 µm 候选，共 27 个合法位姿。每个候选在三种 comparison 下执行原 Decoder 的第一步，合计 81 个输入。每张图的真实 RGB Memory、机器人状态、实际开度、valid 和候选均在三分支间匹配。原生 GT 对角的原 B、CNN 和 query 探针逐帧重放与先前交叉矩阵相差小于 0.02 µm。九张图来自三个基础组，不代表 81 个独立抓持。

| comparison 条件 | GT 评分严格优于两侧 | CNN / post-LN query / 原 B 的配对增益均值 | 原 B 双向正确 | 原 B 更新后平均绝对 X 误差 |
|---|---:|---:|---:|---:|
| 实测 RGB mask 与几何渲染（原生） | 9/9 | 0.536 / 0.069 / 0.002 | 0/9 | 149.71 µm |
| 实测与渲染均用原 RGBSupport 提取 | 9/9 | 0.586 / −0.225 / −0.018 | 0/9 | 152.64 µm |
| GT 几何渲染作观测，与候选几何渲染比较 | 9/9 | 0.583 / −0.230 / 0.004 | 1/9 | 149.35 µm |

增益为两侧输出之差除以 300 µm，理想值 1，双向判定死区 1 µm。原生条件在 GT 的平均左右边界距离为 0.217 / 0.096 像素，RGB 同口径后降至 0.0016 / 0.0000 像素，合成几何自匹配时为零。三条件的 CNN 探针在 GT 仍分别输出平均绝对 121.74、119.45、114.79 µm；query 为 49.12、143.52、60.36 µm；原 B 为 1.94、2.08、1.67 µm。两种干预都改变了 Decoder 训练时的 comparison 分布，第三种使用 GT 生成合成观测。

边界不一致可以测到，修正该不一致未恢复现有模型的 X 响应。在原生的九张图上，移动候选时 CNN 探针的增益全部为正；到最终 query，仅 5/9 为正，原 B 的总体增益接近零。这里定位到空间特征至最终残差的读出路径。CNN 探针自身的绝对零点也偏移，且各阶段探针的维度和读出权重不同，尚不能将责任唯一归于某个注意力层或最后的 head。评分比较仅覆盖 GT 和 ±150 µm 三点，不是连续梯度或线上可知的 GT。建议下次在原生输入下对冻结 CNN 空间特征的直接 X 读出与经 query 读出作同预算对照，同时检验跨抓持零点、移动候选和固定候选换观测的响应。

复现：在项目根目录的 pose2insert 环境执行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_mask_origin.py`。逐侧边界、面积、评分及有符号预测在 18D 实验目录 `decoder-x-mask-origin-v1/cells.csv`，逐观测增益、漂移与剩余误差在 `pairs.csv`。新增物理采集和权重更新均为零。

### 独立抓持上的 CNN、query 与候选坐标路径（decoder-x-path-response-v1）

直接复用同预算已选定的空间 CNN 和 post-LN query Ridge（48 个训练抓持、8 个 validation 抓持），以及原冻结 B。原 test 的 8 个抓持各提供同一观测的 GT±150 µm 比较图和对应的候选坐标。每个抓持固定原生完整 Memory 和开度，将两张比较图与两套坐标交叉输入原 Decoder，并单独重放 exact GT。每个抓持共五种输入，两项交叉条件在物理上不匹配，仅作诊断。24 个原生输入的三个读出与历史预测逐项相差小于 0.025 µm。无新物理数据、训练、重选正则或部署路径修改。

表中增益以 300 µm 的两端目标差为分母，理想值为 1。图像增益对两种固定坐标的响应取平均；坐标增益对两张固定比较图的响应取平均。二者之和精确等于原生两端的总增益。候选坐标包括进入 condition 的位姿；在本次输入中仅 X 不同。表中比较对象是不同位置已训练好的读出器，数值不能直接解释为各网络层保存的信息百分比。

| 八个 test 抓持等权 | 比较图增益 | 坐标增益 | 原生总增益 | exact GT 平均绝对输出 (µm) | 两侧都正确 | 平均剩余误差 (µm) |
|---|---:|---:|---:|---:|---:|---:|
| CNN 空间探针 | 0.852 | 0 | 0.852 | 222.17 | 2/8 | 216.51 |
| 最终 query 探针 | 0.115 | 0.055 | 0.169 | 120.42 | 1/8 | 156.89 |
| 原 B 第一步 | −0.00281 | 0.00086 | −0.00195 | 4.26 | 0/8 | 150.29 |

空间探针对比较图的有限差分在 8/8 抓持为正，最终 query 探针为 4/8。query 对坐标的增益在 8/8 为正（0.045–0.059），不能用坐标路径抵消强图像响应解释整体失效。另行复用三个 signed-grasp 组固定候选换真实正负观测的旧结果；CNN / query / 原 B 的目标顺序均为 3/3，按 1 µm 死区双向正确分别为 0/3、1/3、1/3，原 B 的增益仅 0.005–0.016。两组数据各自保留分母。

用每个抓持自身的 exact GT 输出扣除偏置后，CNN 双向正确升至 8/8，剩余误差降至 32.81 µm；query 为 3/8、146.04 µm；原 B 为 1/8、150.29 µm。该诊断需要知道 GT，不能作为可部署校准。它支持两个可区分的问题：空间读出的跨抓持零点不稳，而经过 query 后即使事后给出正确零点，图像变化的有效读出仍不足。后续优先比较能够保留双侧空间响应、同时从实际观测确定零点的残差读出。结论限于局部单轴、冻结权重和该组探针，不排除 query 仍含可被其他方式读出的信息。

复现命令：在项目根目录的 pose2insert 环境运行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_path_response.py`。18D 缓存的 `decoder-x-path-response-v1/` 内，`cells.csv` 保存所有匹配与错配输出，`episodes.csv` 保存逐抓持响应与零点对照，`fixed_observation_pairs.csv` 保留跨物理观测的独立对照。

### 不依赖测试 GT 的候选自参照 X 读出（decoder-x-self-reference-v1）

用冻结 B 的同一双侧 CNN 计算两个空间特征：原生实测/渲染 comparison，以及同一候选的几何 Mask 与自身比较得到的 comparison（两个相同的 Mask 通道及一个零 difference 通道）。保留空间排列，以两者之差拟合单次 TCP 系 X 修正。候选自参照只使用当前候选的几何渲染，不使用该抓持的真实位姿或 exact GT 时的输出。GT 用于构造评测候选、提供训练标签及评价。比较图数据、抓持划分、Ridge 截距、整体 RMS 标准化、抓持和幅度权重、五档正则网格均沿用原空间探针；原网络始终冻结。特征差为零时，含截距的线性读出仍可输出常量，本次为 +43.28 µm。真实 exact GT 的两种 Mask 也并非强制相同。

48 个 train 抓持拟合、8 个 validation 抓持按预设 MAE 选模，仅用 0、±50、±300 µm，±150 µm 留作插值。下表为原 8 个 test 抓持，合法配对均为 8/8。数字为等权平均绝对剩余 X 误差（µm），括号内为两侧均朝 GT 且超过 1 µm 的抓持数。第零列为真值候选的绝对漂移。

| 读出 | exact GT | ±50 µm | ±150 µm | ±300 µm |
|---|---:|---:|---:|---:|
| 原 CNN 空间 Ridge | 222.17 | 210.35（0/8） | 216.51（2/8） | 190.48（5/8） |
| 候选自参照 Ridge | 99.01 | 99.54（0/8） | 110.35（3/8） | 175.87（6/8） |

exact GT 漂移在 8/8 抓持上减小；±150 µm 的剩余误差在 7/8 抓持上减小。±150 µm 的 test 增益从 0.852 降到 0.457。新读出在 train / validation / test 的 ±150 µm 双向正确分别为 48/48、5/8、3/8。另取三组实际正负观测，固定每对候选及开度；新读出的 ±150 µm 观测响应增益为 0.30–0.31，双向 0/3；±300 µm 增益为 0.27–0.29，双向 3/3，原空间读出为 0/3。它可以跟随部分观测变化，但在小偏差时仍容易受偏置支配。

两组 validation 各自选中的 λ 不同：原空间读出为 1e−6，自参照为 100。固定同一 λ 并读取已经拟合的系数，原空间 / 自参照的 test 结果为：λ=1e−6 时 exact GT 漂移 222.17 / 176.49 µm，±150 µm 剩余误差 216.51 / 176.05 µm；λ=100 时分别为 93.71 / 99.01 µm 和 118.04 / 110.35 µm。因此原空间读出仅加强正则也能大幅降低漂移；自参照在两档配对下均改善了 ±150 µm 的平均误差，但在强正则下没有零点优势。该核对未用于重选模型。当前精度不足以接入六维精化或闭环控制。

复现命令：在项目根目录的 pose2insert 环境运行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_self_reference.py`。18D 缓存目录 `decoder-x-self-reference-v1/` 保存所选线性读出、五档验证分数、逐候选预测、逐抓持与固定候选对照、同正则配对数据。物理采集、Encoder/Decoder 和 PPO 更新均为零。

### 候选自参照读出的严格零点约束（decoder-x-zero-origin-v1）

在同一冻结 CNN 自参照特征差 δ 上比较三个离线单步 X 读出：原带截距 Ridge；保持原权重仅减去其 δ=0 时的 +43.283 µm；使用相同特征、训练集 RMS、样本权重和 λ=100，约束 f(0)=0 后重新闭式拟合。约束组直接在 δ/RMS 上求无截距解。48 个 train 抓持，仅用 0、±50、±300 µm 拟合；validation 及 test 各 8 个抓持，未重新选 λ。所有原读出合法输入逐项重放至 1e−7 µm 绝对容差，另核对训练均值、RMS 与约束解的一阶最优条件。物理数据、Encoder/Decoder 和 PPO 更新均为零。

原 test 八个抓持等权。表中为平均剩余绝对误差（µm），括号内为两侧均正确且超过 1 µm 死区的抓持数。exact GT 列表示从真实 GT 候选出发的绝对漂移。

| 方法 | exact GT | ±50 µm | ±150 µm | ±300 µm |
|---|---:|---:|---:|---:|
| 原自参照 Ridge | 99.01 | 99.54（0/8） | 110.35（3/8） | 175.87（6/8） |
| 原权重仅减常量 | 99.03 | 101.97（1/8） | 119.58（2/8） | 177.32（7/8） |
| 约束零点重拟合 | 95.71 | 96.38（1/8） | 110.20（3/8） | 176.57（6/8） |

约束后完全相同的特征输出严格为零。真实 GT 候选仍有实测与渲染差异，八个 test 抓持的有符号输出为 −183.54 至 +179.82 µm，平均 −4.65 µm，平均绝对值 95.71 µm；相对原读出仅 2/8 抓持的 GT 漂移变小。各抓持 ±50 µm 两端预测的中点与该抓持 exact GT 输出的绝对差平均 5.86 µm，说明这些局部误差跟随各抓持自身的偏置。约束后的 train / validation / test 的 exact GT 平均漂移为 15.96 / 47.75 / 95.71 µm；±50 µm 双向正确为 35/48、2/8、1/8。固定候选换真实观测的三个 signed-grasp 基础组单列：±150 µm 双向正确从 0/3 升到 3/3，单减常量也到 3/3；约束组增益为 0.30–0.32。±300 µm 三组均为 3/3（原、减常量、约束）。纠正固定偏移对局部配对有效，对原 test 的跨抓持零点作用很小；来源仍需区分实际 Mask 差异与读出对差异的敏感性。

复现命令：在项目根目录的 pose2insert 环境中运行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_zero_origin.py`。18D 缓存 `decoder-x-zero-origin-v1/` 保存约束 Ridge 系数及尺度、逐候选预测、逐抓持误差和固定候选对照。默认模型与控制路径不变。

### 真实 GT 上的空间误报定位（decoder-x-spatial-origin-v1）

冻结上一轮 λ=100 的零截距 X 读出和原 CNN，重放原 test 的 8 个独立抓持（60–67），每帧仅用 exact GT 候选。核对缓存的实测/候选通道与重新生成的 Mask 逐像素一致，原有符号输出均在 0.002 µm 绝对误差内复现。利用末端线性权重，把每个空间单元的通道贡献加和，再按传感器分别求和。输入图固定分成四个象限，枚举全部 16 种差异保留组合；在各组合中将选定象限的观测恢复为候选 Mask，同步重算 difference。逐侧用 Shapley 值分配非线性交互，并独立记录只修复单区后的输出变化。象限以各传感器图像的行列为准，CNN 特征单元的位置不能直接等同于致因像素。

| 抓持 | 左侧贡献 | 右侧贡献 | 实测总输出 | 改为 GT 渲染 RGB 观测、仍配几何 Mask | 实测与候选均用 RGBSupport |
|---|---:|---:|---:|---:|---:|
| 60 | +180.32 | −109.98 | +70.34 | +70.06 | +0.61 |
| 61 | +120.14 | −303.68 | −183.54 | −183.61 | +0.02 |
| 62 | +3.12 | +2.48 | +5.60 | +5.60 | 0.00 |
| 63 | −119.46 | +39.31 | −80.15 | −83.89 | +10.14 |
| 64 | −70.27 | −31.79 | −102.06 | −101.77 | −0.75 |
| 65 | +20.68 | +159.13 | +179.82 | +179.82 | 0.00 |
| 66 | +245.86 | −281.55 | −35.69 | −35.70 | +0.31 |
| 67 | +279.71 | −171.21 | +108.50 | +108.52 | −0.04 |

单位均为 µm，GT 所需修正为零。八个抓持中有五个左右侧输出异号。61 的右图右下象限分摊 −302.45 µm，仅修复该象限使总输出从 −183.54 变为 +87.22 µm；65 的右图右上象限分摊 +132.23 µm，仅修复该象限使总输出从 +179.82 变为 +58.52 µm。其余抓持也有左图占主导的情况。误差像素数量本身不足以决定输出符号。

原生实测 RGBSupport 与几何候选在 16 幅单侧图上合计 31,509 个不一致像素（28,786 个仅观测有、2,723 个仅几何有）；其中 3,147 个距几何边界不超过 2 像素。使用相同 GT、指关节、无载参考和有效域渲染 RGB 再提取 RGBSupport，与实测 RGBSupport 总共仅差 26 个像素。在固定几何候选与自参照的路径中，仅用合成 RGBSupport 替换实测观测即可复现 8/8 个输出符号，有符号输出变化的平均绝对值为 0.55 µm。保留实测观测、将候选及自参照同时换为 RGBSupport 后，同一冻结读出在八个抓持上的平均绝对误报由 95.71 降至 1.48 µm，8/8 均下降，最大仍为 10.14 µm。

证据将这一组 **exact GT 的 X 读出偏置** 定位到混用 RGB 提取与几何接触两种 Mask 后，遗留的空间差异被读出为位移。结论限定于仿真、该自参照线性读出和八个 GT 候选。冻结 B 原 Decoder 的动作、偏离 GT 时的增益、旋转、实际装配均未在本轮评价。此前九个 signed-grasp 原 Decoder 单步对照也显示，仅对齐口径不能自动恢复双向纠偏。下一步应在冻结权重、同八个抓持的非零偏差上验证 RGB 同口径是否同时保留方向和幅度。

复现：在项目根目录、pose2insert 环境执行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_spatial_origin.py`。18D 实验缓存 `decoder-x-spatial-origin-v1/` 保存逐抓持、逐侧和逐象限 CSV、八份空间贡献与 Mask 的 NPZ，以及统一色标的 `spatial.png`。无新增物理采集、模型或探针更新。

### 同一 RGBSupport 口径下的非零 X 修正

在原 test 八个抓持上比较两条独立标记的离线路径。两者的观测 Mask 均由冻结 RGBSupport 提取。`rgb_matched` 把每个候选渲染为双侧 RGB，使用与实测相同的提取器、背景、有效域、传感器可用状态，再将同一候选 Mask 用于 comparison 和自参照。`legacy` 仅作历史对照，候选采用几何接触 Mask。CNN、零截距 Ridge 系数和归一化尺度完全冻结（权重沿用旧口径拟合结果）。GT 仅用于构造/评价候选，56 个候选全部合法，两组共 112 个单步输出。所有旧口径输出及同口径的八个零点与上轮归档相差小于 0.003 µm。

| 初始 X 偏差 | 双向正确，旧 → 同口径 | 更新后平均剩余绝对误差（µm），旧 → 同口径 | 同口径平均增益 |
|---|---:|---:|---:|
| exact GT | — | 95.71 → 1.48 | — |
| ±50 µm | 1/8 → 5/8 | 96.38 → 31.98 | 0.378 |
| ±150 µm | 3/8 → 8/8 | 110.20 → 79.37 | 0.471 |
| ±300 µm | 6/8 → 8/8 | 176.57 → 179.89 | 0.400 |

双向正确要求同抓持两侧均向 GT 修正且超过 1 µm；逐侧独立核对两侧误差均缩小的抓持数，在同口径下分别为 5、8、8。±50 µm 未通过的是 60、61、65，65 的成对增益为 −0.117。统一口径改善 X 零点及换向可靠性，±300 µm 的平均剩余误差仍略有上升。结果限于冻结的单轴自参照读出一次更新。旧 Decoder 按原训练口径的重放与本次同口径诊断分开保存。

复现：在 pose2insert 环境运行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_matched_response.py`。18D 缓存 `decoder-x-matched-response-v1/` 中 `candidates.csv` 保存有符号输出，`pairs.csv` 保存逐抓持方向、幅度和剩余误差。本轮无训练和物理采集。

### 原六维 Decoder 的两轮 RGB 同口径精化（decoder-matched-two-pass-v1）

冻结 18D 第十轮 checkpoint 中的原 Encoder 和六维 Decoder，在 CPU 上配对重放原 test 8 个首帧、Bridge 预测控制归档中 7 个合法首帧（36081 保留原 reset 失败）。每帧复用原几何检索的同一组 Top-8 候选及顺序、首帧真实触觉 Memory 和开度。旧比较输入为实测 RGBSupport 与几何接触 Mask，新输入将每个候选渲染成双侧触觉 RGB，与实测使用相同的冻结 RGBSupport、背景和有效域。两组都在第一轮更新后按各自实际位姿重新渲染；原几何合法性门限逐轮累积，最终统一以 RGB Mask 评分从原八个终点选一个。另对 exact GT 与单轴对称初值做两轮诊断，这些候选始终在排名之外。全部是离线推理，无物理采集及权重更新。

两轮后实际 RGB 排序选中终点的中位误差与严格达标如下。历史分支在 15/15 帧重放同一候选 ID，与已有冻结 B 记录的最大误差差值为 0.000012 mm、0.000005°。每种口径的 120 个库候选及 255 个诊断起点均合法至第二轮结束。严格估计容差沿用 Fixture 横向 <0.15 mm、轴向绝对值 <0.20 mm、完整旋转 <0.25°。

| 集合 | 旧平移 / 旋转 | 同口径平移 / 旋转 | 严格达标，旧 → 同口径 |
|---|---:|---:|---:|
| test，8 帧 | 1.160 mm / 1.721° | 1.102 mm / 1.539° | 0/8 → 0/8 |
| Bridge，7 帧 | 0.408 mm / 1.048° | 0.409 mm / 1.036° | 0/7 → 0/7 |

同口径下两组各帧的八个终点中也无严格达标者。test 有 2/8 帧更换获选 ID；逐帧看平移仅 4/8 改善，旋转 3/8 改善。Bridge 获选 ID 全部相同。exact GT 初值经过同口径第一轮 / 第二轮后的平移漂移中位数为 test 56.01 / 20.65 µm、Bridge 58.94 / 45.19 µm；旧口径对应为 41.03 / 30.53、18.24 / 33.48 µm。前一项线性 X 读出的 1.48 µm 与这里原 Decoder 的三维漂移须分开解读。

两轮累计的双向修正要求两端都朝 GT，平移输出超 1 µm、旋转输出超 0.001°；仅考察所扰动轴，有效增益理想值为 1。按 X/Y=±0.15 mm、Z=±0.20 mm、Rx/Ry/Rz=±0.25° 顺序，test 的旧/新正确抓持数为 [0,2,6,3,1,0] / [0,1,8,2,1,1]（各分母 8），Bridge 为 [0,0,6,1,1,0] / [1,0,7,0,2,1]（各分母 7）。同口径的平均 Z 增益为 test 0.689、Bridge 0.806；X 对应为 −0.009、0.010。统一输入口径后，冻结旧权重主要沿 Z 作出有效修正；原网络训练时使用几何 comparison，本轮未检验按新口径学习的上限。

复现命令：在项目根目录的 pose2insert 环境运行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_matched_two_pass.py`。18D 缓存 `decoder-matched-two-pass-v1/` 中 `states.csv` 保存所有候选每轮位姿误差，`ranking.csv`、`direction_pairs.csv`、`replay.csv` 分别保存排序、成对响应和历史重放，NPZ 保存完整路径及合法性。默认模型和在线路径未改动。

### Decoder 训练与推理使用同一 Mask 口径的配对对照

`decoder-matched-supervision-v1` 从同一 18D `round_10.pt` 恢复冻结 Encoder 和相同的原 Decoder。两条分支均在同一 CPU 环境重新拟合 Decoder。沿用低学习率 G 方案的末态平移、旋转及 SDF 监督、权重、两轮推理、clip_grad 与 AdamW，学习率 2e−5；seed 1483，复用历史 E 的 480 个训练批次，每 48 次以原 8 个 validation 抓持的回合等权平均 D_mm 选 best。每个候选在两轮间实际重渲染，CAD 边界按原定义截断梯度。第一轮后非法样本沿用原损失掩码。两组只有候选 comparison 改变：legacy 用几何 Mask，rgb_matched 从候选渲染 RGB 用冻结 RGBSupport 提取；训练、验证与测试均匹配各自口径。两组都使用归档实测 RGBSupport，逐帧重提取 48 train + 8 validation 的观测 Mask，差异为零像素。

权重均在打开 test 和 Bridge 前完成选择。最终以原 test 8 帧、Bridge 预测控制归档 7 个合法首帧（36081 为历史 reset 失败）配对评估。检索仍使用同组原几何 Top-8；终点都按 RGB 一致性评分选择。精化与排序不读取 GT。exact GT 和对称局部初值单独用于读出诊断，严格精度沿用 Fixture XY <0.15 mm、|Z| <0.20 mm、旋转 <0.25°。

每组实际完成 480 次更新，两个训练日志逐项匹配全部 480 个 episode/候选批次，各有 1,870 次候选曝光及有效损失样本。两组 validation 都选第 480 步；最小 D_mm 分别为 legacy 1.30990、rgb_matched 1.35819。计入逐轮验证的训练耗时分别为 164 s、371 s。

| 两轮后 RGB 实选终点，中位平移 / 旋转 | test（8 帧） | Bridge（7 帧） |
|---|---:|---:|
| legacy，微调前 | 1.160 mm / 1.721° | 0.408 mm / 1.048° |
| legacy，微调后 | 1.176 mm / 1.547° | 0.434 mm / 1.108° |
| rgb_matched，微调前 | 1.102 mm / 1.539° | 0.409 mm / 1.036° |
| rgb_matched，微调后 | 1.122 mm / 1.534° | 0.407 mm / 1.033° |

两个训练后模型的 64 个 test 和 56 个 Bridge 库候选终点都合法，各组均无严格达标终点可供选择。训练后 rgb_matched 相对 legacy 在 test 的平移/旋转分别有 5/8、4/8 帧改善，Bridge 则各 6/7；但相对各自的冻结起点变化小，未产生新的严格达标案例。

从 exact GT 开始，训练后两轮平移漂移中位数为 test 164.0 / 96.5 µm（legacy / rgb_matched）、Bridge 115.4 / 44.7 µm；test 保持严格容差分别 4/8、7/8，Bridge 均为 7/7。与冻结 rgb_matched 自身比较，test 的漂移由 20.6 增至 96.5 µm，Bridge 由 45.2 变为 44.7 µm。第一步即有明显偏移，训练后 rgb_matched 的 exact GT 首步 TCP 系 Z 修正中位数分别为 +148.5、+161.9 µm。

两轮累计双向正确要求同一初态两侧分别输出朝向 GT 的同轴修正（超 1 µm 或 0.001°）。以 X/Y=±0.15 mm、Z=±0.20 mm、Rx/Ry/Rz=±0.25° 为例，训练后 legacy / rgb_matched：
- test（分母各 8），按 X/Y/Z/Rx/Ry/Rz 的正确数为 [0,0,7,2,1,0] / [0,1,6,0,3,2]。
- Bridge（分母各 7），正确数为 [0,2,6,0,1,0] / [0,0,7,2,1,7]。同口径的 Bridge Rz 虽有 7/7 双向响应，平均增益仅 0.202，且 test 同轴仅 2/8。
- RGB 同口径下，±150 µm X 探针的累计 X 修正在 test 16/16、Bridge 14/14 个端点均为正且超过死区，所需方向各半。修正绝对值中位数分别为 37.6、47.9 µm。说明即使训练与推理一致，当前读出依然会对 X 两侧施加同向偏移。尚不能区分训练集本身未拟合双向关系与跨抓持泛化不足。

复现：在项目根目录的 pose2insert 环境执行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_matched_training.py`。新实验目录为 18D 实验下的 `decoder-matched-supervision-v1/`，保存 legacy / rgb_matched 的 best、last 诊断 checkpoint、逐步训练/验证 CSV、逐帧 ranking、states、direction_pairs 和完整两轮路径。归档与冻结评估共用入口；从头复现实验应使用独立的空输出目录。新权重未接入 Actor、在线跟踪或物理控制。无新增物理采集及 PPO。

### 冻结监督后 Decoder，核对训练抓持上的 X 双向响应

使用 `decoder-matched-supervision-v1` 已由 validation 选出的两个第 480 步 best，冻结原 Encoder 及两个 Decoder。在原 train 48、validation 8 个独立抓持的真实首帧上，分别构造 TCP 系 CAD 原点 X 为 GT−150 µm、exact GT、GT+150 µm 的候选。其余自由度取该帧 GT。两轮推理各用原生开度、触觉 Memory 和对应分支的渲染比较。每个分支 168 个起点全部合法到终点。GT 构造的局部候选用于诊断；没有重新评估 Top-8，也没有新增物理采集或参数更新。

两轮累计结果如下。双向正确要求两侧分别指向 GT 且超过 1 µm。成对增益 = (左侧修正 − 右侧修正)/300 µm，理想值为 1。成对偏置取两侧修正的均值，exact GT 漂移取第三个独立前向结果。后三列均按抓持取中位数。

| 口径 | 抓持 | 双向正确 | 两侧误差均缩小 | 增益 | 成对偏置 µm | exact GT 绝对 X 漂移 µm |
|---|---|---:|---:|---:|---:|---:|
| 原几何 | train | 0/48 | 0/48 | −0.0076 | +65.3 | 86.4 |
| 原几何 | validation | 0/8 | 0/8 | −0.0134 | +72.4 | 80.8 |
| RGB 同口径 | train | 0/48 | 0/48 | +0.0174 | +42.8 | 39.5 |
| RGB 同口径 | validation | 0/8 | 0/8 | −0.0345 | +40.6 | 41.9 |

同口径训练集 96 个非零端点中，两轮后 93 个输出大于 +1 µm，2 个小于 −1 µm，1 个落在死区；验证集 16/16 均输出正向。两组只看第一轮也均为 train 0/48、validation 0/8 双向正确。此前同口径 test 0/8、Bridge 0/7 的现象在训练观测上已可复现。训练集在此指已见抓持，独立构造的对称候选未必在训练批次原样出现。这项结果将问题收窄到已学到的局部 X 响应；监督样本覆盖、末态损失与网络读出各自的作用仍待区分。

复现命令（项目根目录，pose2insert 环境）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_matched_x_fit.py`。两组冻结权重所在目录下的 `frozen-x-fit/{states,pairs,summary}.csv` 分别保存各阶段实际位置、成对输出和汇总。

### 480 批实际 X 监督与冻结输出梯度

复用上述两组的归档训练日志，按 step、episode 和候选索引核对历史 E 采样计划。在训练初始权重和已选第 480 步权重上，各自按原 comparison 口径、真实开度和触觉 Memory 重放两轮，用原末态加权平移、旋转、SDF 损失对每轮的 raw X 求导。相同抓持内重复出现的同一候选可共享冻结前向；计算批统计时恢复原曝光次数及批长。两个固定参数点描述训练前后的损失场，中间各步的逐样本历史梯度未归档。本次没有 optimizer step、物理采集或评估集调参。

48 个抓持、480 批、1,870 次实际曝光，包括 743 个不同的抓持/候选组合。按动作前 TCP 系 CAD 原点的 GT−候选 X，953 次需要正修正，917 次需要负修正（1 µm 死区内为零个）；所有 48 个抓持以及 384/480 个批次包含两种方向。897 次是库候选，973 次是局部扰动。88/480 批包含同抓持的一对完整镜像局部候选。局部扰动同时改变其他轴：按 |Y|、|Z| ≤1 µm 且整体角误差 ≤0.001° 检查，本次实际曝光里没有纯 X 候选。

192 对实际训练用的多轴镜像局部候选可按相同抓持去重配对。下表为两轮累计 X 修正，使用 1 µm 输出死区。偏置是两端输出平均；增益是两端输出差除以各自所需修正之差，理想增益为 1。

| 口径 / 快照 | 双向正确 | 偏置中位数 µm | 增益中位数 |
|---|---:|---:|---:|
| legacy 初始 | 38/192 | −8.6 | 0.004 |
| legacy best | 37/192 | +42.1 | 0.024 |
| rgb_matched 初始 | 29/192 | −9.0 | 0.007 |
| rgb_matched best | 24/192 | +39.9 | 0.015 |

rgb_matched best 的 1,870 次实际曝光中，需 +X 的两轮累计输出有 911/953 次方向正确且超死区，需 −X 时仅 100/917 次。对最终位置独立核对平移 Huber 损失的 X 导数与解析式。含 SDF 等原损失在第二轮 raw X 上的下降方向，rgb_matched 初始为 1,784/1,870、best 为 1,793/1,870 次指向末态 GT；legacy 为 1,817/1,870、1,842/1,868（末态残差在 1 µm 内者排除）。这些是固定权重下的局部梯度，未还原各步 Adam 实际更新。

进一步将末层线性 X 行单次调用的批平均梯度写为 mean(g) mean(h) + mean((g−mean(g))(h−mean(h)))，g 为原损失对该次 raw X 的导数，h 为末层输入附加常数 1。前项来自批内共有梯度和特征，后项来自二者随样本共同变化，均保留原样本权重。rgb_matched 第二轮后项/前项范数比的批次中位数从 0.326 到 0.614，best 时前项较大的批次有 301/480；仅看含正负标签的批次，中位比为 0.911。不能据此断言训练只推动偏置。结合实际输出，方向监督到达输出端，但拟合后正偏置远大于镜像候选的典型响应增益。当前证据可排除整体标签单号和普遍反向的损失梯度；不足以独立区分多轴样本覆盖、共享特征读出及优化轨迹。指标限 X。

复现命令（pose2insert 环境）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/decoder_x_schedule.py`。在 `decoder-matched-supervision-v1/frozen-x-schedule/` 保存实际曝光、两次输出及下降方向、逐批分解、去重镜像对和梯度汇总。

### UniTac2Pose 能量网络与当前 Decoder 的本地对照

在 00015 原首帧上复现 UniTac2Pose 的核心计算。左右触觉 RGB 横向拼接，与相机标定下候选 CAD 图像分别经过两个 CNN；空间特征拼接、残差卷积、两层 ViT、位姿与噪声条件生成九维 Φ。标量 E=〈Φ,p〉对九维位姿求导，用加权 denoising score matching 训练，沿概率流 ODE 更新并以高 E 排序（依论文式 4–6）。本轮核对时第一作者页面 Code 指向 Coming Soon，没有找到可核验的官方训练代码或权重。本实验是独立实现，评价的是该实现配合项目数据和预算的表现。[论文](https://proceedings.mlr.press/v305/wu25d.html) · [作者主页](https://aaronanima.github.io/)

保留 48 train / 8 validation / 8 test 的独立抓持切分，另用原 Bridge 首帧 7 个合法交接，36081 仍计原 reset 失败。初始化种子 1483，沿用历史训练日志的抓持顺序与批长，共 480 次 AdamW 更新、1,870 次带噪位姿曝光。新能量模型从头训练，每次采样新的九维高斯扰动；原 Decoder 从历史权重微调。validation 每 48 步按原 Top-8 平均 D_mm 选模，第 480 步为 1.18938 mm。没有用 test 或 Bridge 选权重。两者的训练目标、初值、推理步数均不同，结果只能用于方法对照。

本地实现使用双侧 WS 原始 RGB、固定顺序每侧 21×36 采样，CAD 视图从同一标定的双侧相机光线产生，以深度和两个法线分量编码。使用 00015 网格和 Warp 射线求交；在命中三角形上对交点解析求导，轮廓处的跨面可见性切换不反传。采用 3 平移 + 6 旋转表示，TCP 系平移尺度 1 mm、旋转矩阵前两列尺度 rad(1°)，中心为已知名义参考。训练噪声标准差在归一化坐标中取 0.05–1（对数均匀），学习率 2e−4；推理固定六步显式积分。论文使用 nvdiffrast、RK45 与多 CAD 仿真数据。这些适配限制了对原论文模型的推断。

固定同一批 15 帧。表内各项为逐抓持中位数，ADD 复用上一轮固定的 16,384 个 CAD 表面点，对应点逐一匹配。严格达标要求估计误差的 Fixture XY、|Z|、整体旋转分别小于 0.15 mm、0.20 mm、0.25°。

| 方法 | test 平移 / 旋转 / ADD | Bridge 平移 / 旋转 / ADD |
|---|---:|---:|
| 原 rgb_matched 监督 Decoder，几何 Top-8 + RGB 排序 | 1.122 mm / 1.534° / 0.526 mm | 0.407 mm / 1.033° / 0.258 mm |
| 能量精化，相同 Top-8 + RGB 排序 | 0.924 mm / 1.445° / 0.564 mm | 0.598 mm / 0.443° / 0.541 mm |
| 能量精化，相同 Top-8 + 能量排序 | 1.096 mm / 1.191° / 0.708 mm | 0.897 mm / 0.610° / 0.816 mm |
| 2,528 项 CAD 全库能量预排、前 16 个合法候选精化、能量终排 | 4.248 mm / 2.077° / 3.893 mm | 2.402 mm / 0.884° / 2.260 mm |

四行都是 test 0/8、Bridge 0/7 严格达标。按候选合法路径筛选，任一方法均没有严格达标的合法终点可供排序。相同 RGB 排序下 test 有 6/8 个抓持平移改善，Bridge 有 7/7 个旋转改善但只有 1/7 平移改善。Bridge 的 Fixture 横向中位误差从 0.407 减至 0.314 mm，轴向从 0.018 增至 0.523 mm。

X ±150 µm 两侧的 GT 辅助诊断与检索独立。新模型在 test 有 2/8 抓持双向正确（两侧全程合法的 6 个中有 2 个，均缩小误差；60、67 两端路径不合法），Bridge 0/7；原模型对应 0/8 和 0/7。新模型合法配对的增益中位数为 test 0.388、Bridge 0.368，但 Bridge 成对偏置为 +228.6 µm，从 exact GT 出发的绝对 X 漂移中位数为 226.2 µm。同一候选、同一夹爪状态下，把实测触觉 RGB 循环换成同 split 的下一抓持，原八候选精化终点的三维变化（先按八候选取平均，再按抓持取中位数）只有 test 2.03 µm、Bridge 0.80 µm。该干预支持在此数据与预算下对实测 RGB 的响应很弱，不能证明触觉没有方向信息或官方模型具有同一行为。

渲染导数核对使用一个训练帧的已选权重；以 1 µm 的 X 扰动检查时，固定命中面后的中心差分 −1.07908 与自动微分 −1.07901 一致。两侧重新投射射线的中心差分为 −4.70495，提示当前逐面梯度没有完整描述轮廓变化。全库排名明显退化也可能涉及训练噪声覆盖与全库先验的不匹配。局部实现与小样本结果不足以排除这些影响或将差距归因给能量架构本身。

复现命令（项目根目录、pose2insert 环境、首次运行使用独立空目标）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/unitac_pose.py`。结果在 18D 缓存的 `unitac2pose-local-v1/`，包含模型、480 步训练日志、逐候选轨迹和能量、完整库分数、逐帧指标、X 配对、RGB 交换和梯度核对。默认位姿估计器、Actor、物理闭环及 PPO 均沿用历史实现。

### UniTac2Pose 本地实现的更新预算对照（480 / 960 / 1,920）

`unitac2pose-budget1920-v1` 在同一 CPU 环境从种子 1483 重建初始模型和空 AdamW。原 480 批的抓持顺序与批长重复四遍，噪声生成器和优化器持续推进。训练抓持始终为原 48 个，共 7,480 次带噪候选曝光。网络、学习率 2e−4、去噪损失、渲染器、六步精化、噪声范围及每 48 步的 Top-8 验证全部沿用。第 480 步与历史归档逐项核对，参数、前 480 批损失和验证 D_mm 的最大差值均为零。

预先指定 480、960、1,920 三个步数，分别用原八个 validation 抓持从 GT−150 µm、exact GT、GT+150 µm 沿 TCP X 作局部诊断。正负两端必须全程合法、分别朝 GT 移动且超过 1 µm。单列两侧误差均缩小的抓持数。exact GT 漂移为合法路径的累计绝对 X 位移中位数。RGB 置换固定候选与夹爪状态，使用同 split 下一抓持的触觉 RGB，测八个库候选末端的三维位移变化（先抓持内均值、再跨抓持中位数）。该置换仅测量敏感性。选模仍只用原 validation D_mm；下列对照固定使用指定步数的权重。

| 步数 | 验证 D_mm | X 双向正确 / 全 8，括号为合法对数 | 两侧误差均缩小 | exact GT 绝对 X 漂移 µm（合法数） | RGB 置换位移 µm |
|---:|---:|---:|---:|---:|---:|
| 480 | 1.1894 | 4/8（7） | 4/8 | 41.7（7） | 1.62 |
| 960 | 1.2247 | 0/8（8） | 0/8 | 122.3（8） | 1.09 |
| 1,920 | 1.0891 | 3/8（8） | 3/8 | 133.6（8） | 0.88 |

固定到三个检查点均合法的相同七个抓持，X 双向正确数依次为 4、0、3；成对增益中位数 0.249、0.267、0.251；exact GT 绝对 X 漂移中位数 41.7、118.2、107.4 µm。480 步正确的抓持为 52、53、54、56，1,920 步为 56、58、59。1,920 步也是本次 40 次验证中 D_mm 最低的一次。延长预算有助于这个平均指标，但没有增加稳定双向纠偏。

最终权重复用相同 Top-8 对 test 八帧和 Bridge 七个合法首帧评估。以下均为 480 → 1,920 步中位数；历史 36081 的 reset 失败保留。RGB 排序下 test 的平移/旋转从 0.924 mm / 1.445° 变成 0.987 mm / 1.710°，ADD 0.564 → 0.520 mm；Bridge 从 0.598 mm / 0.443° 变成 0.571 mm / 0.259°，ADD 0.541 → 0.485 mm。使用模型自身的能量排序，test ADD 从 0.708 增到 0.731 mm，Bridge 从 0.816 增到 0.946 mm。两种排序在两个预算下都没有严格达标首帧；原八候选的合法精化终点中也没有严格达标者。X 双向探针在 test 从 2/8 到 1/8（合法对从 6 到 8），在 Bridge 保持 0/7，Bridge 的 exact GT 绝对 X 漂移从 226 增至 378 µm。本轮没有重跑全库预排或物理装配。

复现命令（独立输出目录首次运行）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/unitac_pose.py --budget-1920`。归档包含 `replay.csv`、完整训练曲线、`validation_x.csv`、`comparison.csv`、最终逐候选路径和 `step_0480.pt`、`step_0960.pt`、`step_1920.pt`。三个指定步数的 checkpoint 均含模型、AdamW 和噪声随机状态。结果限定于本地实现、相同训练集和该随机种子。

### 三种冻结位姿精化路线的配对比较

`pose-refinement-routes-v1` 使用八个历史 test 抓持及七个合法 Bridge 首帧。原 36081 交接失败。比较的四条路径共用原几何检索 Top-8 和双侧实测传感器几何。第一条保持候选。第二条用既有的零截距空间线性读出仅修正 X 一次，实测与候选 RGB 均经 RGBSupport，再扣除候选自身比较的 CNN 特征。第三条仅沿 TCP X 搜索，第四条依次沿 TCP 的 XYZ、RxRyRz 搜索。每次比较当前及正负邻居，最小化双侧有效像素中渲染与实测 RGB 的平均绝对差，平分时保持当前姿态。平移初始步幅为 0.416 mm，旋转初始步幅为 0.64°，每级减半，共六级；旋转绕 Plug CAD 原点左乘。步幅固定，所有候选使用原合法性检查。没有新增权重、物理抓持或策略动作。

下面把两个问题分开计量。局部双向测试把其他五轴设为同帧 GT，只在 X 设置 ±150 µm。实际估计从八个原始库候选各自开始，终点分别按既有 RGBSupport Mask 代价和原始像素代价选出；选择时均只用观测。ADD 在历史固定的 16,384 个面积采样 CAD 表面点上计算。严格达标要求 Fixture 系 XY <0.15 mm、|Z| <0.20 mm 及旋转 <0.25° 同时成立。

| 方法 | test 双向正确 | Bridge 双向正确 | test / Bridge 双侧剩余 X（µm） | test / Bridge 原 Top-8 实选 ADD（mm） |
|---|---:|---:|---:|---:|
| 保持初始候选 | 0/8 | 0/7 | 150 / 150 | 0.512 / 0.326 |
| 同口径空间特征线性读出 X | 8/8 | 6/7 | 89.2 / 120.0 | 0.595 / 0.297 |
| 直接匹配 RGB，只搜索 X | 8/8 | 7/7 | 6.0 / 6.5 | 0.552 / 0.278 |
| 直接匹配 RGB，搜索六轴 | 8/8 | 7/7 | 6.0 / 6.5 | 0.402 / 0.165 |

表中双向判定沿用 1 µm 死区；各方法两侧均缩小实际误差的抓持数与双向计数一致。剩余量为抓持内两侧绝对 X 误差取平均，再取抓持中位数。ADD 为共用 RGBSupport Mask 终点排序的中位数，该排序下所有方法严格达标均为 test 0/8、Bridge 0/7。空间读出在 test 上重放以往同口径输出，最大差小于 0.001 µm。exact GT 初值时，空间读出的绝对 X 漂移中位数为 0.17 / 0.46 µm；两种搜索均为 0 / 0 µm。

独立的固定候选诊断使用三组已配对抓持的各两张真实仿真 RGB。每组正负图片共用该组中心抓持的实测候选、左右关节位置、参考和有效域。相对中心的实测位移为 −150.04 至 −149.92 µm、+149.91 至 +150.03 µm；开度最多相差 0.0131 µm。空间读出、仅 X 搜索、六轴搜索的双向正确均为 3/3，但成对增益分别为 0.317–0.340、0.996–0.997、0.953–0.954，六张图的平均绝对 X 剩余误差分别为 100.2、6.5、13.0 µm。双侧观测水平平移半个像素后，三者分别为 0/3、3/3、3/3，平均绝对误差 113.7、6.5、15.2 µm。该扰动只检验一种小幅配准偏移。

原 Top-8 的 120 个粗起点在每种方法下均取得合法终点。六轴搜索保持原 Mask 排序时，test / Bridge 的中位横向误差为 0.981 / 0.420 mm，绝对轴向误差为 0.181 / 0.003 mm，旋转误差为 1.444 / 0.667°。改为按原始 RGB 像素成本选择相同终点时，ADD 为 0.402 / 0.149 mm，严格达标为 1/8（test 65）及 0/7。即使事后按 GT 检查所有八个终点，含合格终点的抓持也仅 1/8、0/7。Bridge 每组的 ADD 均比保持原候选并用原 Mask 排序更低，但旋转与横向尚未同时进入容差。

用 GT 仅作评分诊断，15 帧上真值的像素成本均低于六轴搜索所找到的最低成本。test 的成本中位数为 0.00061 对 0.18977，Bridge 为 0.00030 对 0.06944（8-bit RGB 强度单位）。每帧至少有一个原候选的三个平移分量在每轴总步幅 0.819 mm 范围内，这只检查连续平移边界。现有结果支持检查平移与旋转联合搜索能否进入正确的低成本区域，对该局部搜索是否遇到特定局部极小点、步长离散或旋转范围限制尚无区分。位姿与观测共享仿真光学代理；这些数字只评价首帧估计，没有测量实物精度或闭环插入成功率。

复现（项目根目录，激活 `pose2insert`，首次运行到独立空目标）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/pose_refinement_routes.py`。18D 实验目录下的 `pose-refinement-routes-v1/{local,candidates,selection,observation_pairs}.csv` 分别保存 180 条 GT 邻域结果、480 条库候选结果、120 条排序结果和 48 条正负观测结果。同一抓持的多个候选与处理方法为配对结果。

### 联合估计器中 Encoder 表征对首帧位姿的贡献

`joint-pose-memory-readout-v1` 复用冻结 B、test 八个首帧和 Bridge 七个合法首帧。原 Encoder 用当前双侧触觉 RGB 和 21 维机器人状态产生完整 Memory，原六维 Decoder 在相同几何 Top-8 上执行两次更新。15 帧的原始 Mask 排序实选 ID 均复现归档。每个首帧只有一帧有效历史。

首先单独替换 Decoder 收到的 Memory：在同一数据集内固定选择下一抓持的双侧 RGB（末项循环到首项），重新编码时仍用本帧机器人状态。第一次更新的候选、比较图和开度完全相同；第二次按各自的第一轮结果重新渲染。每帧先在八候选上平均，再取抓持中位数，错配前后最终三维平移变化在 test / Bridge 为 0.000434 / 0.000152 µm，全部 120 个终点的最大变化为 0.00746 µm 以下。两组的旋转变化中位数均低于 0.000001°。生产数值精度下这类变化很小，不能用其符号判定因果增益。此处单独隔离 Memory 通路，comparison 仍含本帧触觉。

再保留由本帧 Memory 和 Decoder 生成的全部终点，将各自的渲染 RGB 用同一 Encoder 和本帧机器人状态编码为候选 Memory。按全部对应 token 的均方差选终点，无新拟合。三种选择的中位平移 mm / 旋转 ° / 全 CAD ADD mm 如下。

| 从同一组 Decoder 终点选择 | test（8） | Bridge（7） |
|---|---|---|
| 原 RGBSupport Mask 排序 | 1.160 / 1.721 / 0.564 | 0.408 / 1.048 / 0.307 |
| 本帧实测 Memory 与候选 Memory 比较 | 1.150 / 1.657 / 0.496 | 0.507 / 0.830 / 0.317 |
| 错配 Memory 与候选 Memory 比较 | 0.954 / 1.544 / 0.574 | 0.620 / 0.847 / 0.317 |

相对原 Mask 排序，本帧 Memory 排序的 ADD 改善 / 持平 / 恶化为 test 3/3/2，Bridge 3/1/3；各组严格估计达标均为零。原 Decoder 中 Memory 通路对这次输入替换的响应微弱。直接用表征距离挑终点能够改变选择，尚未表现出跨两组数据的一致收益。这项首帧干预不能判定表征缺少位姿信息，也没有检验长历史动态滑移或闭环装配。

复现（独立空输出目录）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/joint_pose_memory_readout.py`。同名 18D 缓存内 `responses.csv`、`scores.csv`、`choices.csv` 分别保留两轮配对位姿误差、各候选评分和逐帧实选结果。未更新模型或进行物理采集。

### 在联合 Pose Decoder 内显式使用实测与候选的表征差

`joint-pose-memory-delta-v1` 诊断首帧。双侧触觉 RGB 和机器人状态进入同一个冻结 Encoder，分别得到实测与 CAD 候选的完整 Memory。两者共享本帧机器人输入和有效历史长度。按左右及空间位置对齐，取 396 个空间 token（每个 128 维）的实测减候选差，排除末尾的机器人 token。空间 token 本身已经融合机器人状态。原 Decoder 仍通过 cross-attention 读完整实测 Memory，同时保留原候选条件及几何 comparison。新增零初始化、无偏置的 50,688→6 线性映射，将差异映射成六维增量，加在原 head 输出上，再按原平移与左乘 SO(3) 规则更新。两轮均使用各自更新后的候选重新渲染、编码。训练保留原末态 Pose/SDF 损失和权重；CAD 重渲染和冻结 Encoder 不参与反传。

从原 18D 第十轮的感知权重出发，训练 48 个抓持，以同一历史 E 计划执行 480 次 AdamW 更新（种子 1483，LR 2e−5），每 48 次以八个 validation 抓持的 D_mm 选择权重。对照复用已完成的 `decoder-matched-supervision-v1/legacy_best.pt`。新增映射初始输出为零，两组初始函数一致；新增 304,128 个参数，因此相对历史架构的性能差异不能全部归因于表征。另在同一已训练模型中错配观测 Memory：留出集合循环使用下一抓持的 RGB 及原帧机器人状态，当前真实 comparison 不变；物理正负配对仅互换对应的 RGB，候选、机器人状态及传感器几何固定为组中心。两轮后的状态变化包含第一轮修正对第二轮渲染的影响。

独立 X 线性探针只读取同一有符号空间 token 差，使用 48 个 train 抓持的 exact、±50、±300 µm，输入仅按训练整体范数作一次缩放，零截距。正则由 8 个 validation 抓持上三档等权 MAE 选取（λ=0.01）；±150 µm 留作未见幅度。下表为同一观测两侧均输出正确且大于 1 µm 的抓持数、成对增益、两侧剩余绝对 X 误差的抓持中位数，以及 exact GT 起点的中位绝对 X 漂移。

| 冻结表征的线性读出 | 双向正确 | 增益（理想为 1） | 剩余误差 µm | exact GT 漂移 µm |
|---|---:|---:|---:|---:|
| train，留幅度 | 48/48 | 1.013 | 16.8 | 0.23 |
| validation，留幅度 | 8/8 | 1.077 | 20.2 | 0.34 |
| test，留抓持及幅度 | 7/8 | 0.940 | 22.9 | 0.19 |
| Bridge，历史诊断集 | 7/7 | 0.530 | 70.4 | 0.09 |

在三个独立基础抓持组中使用相同的中心 GT 辅助候选和中心机器人状态，只换正负实际物理抓持 RGB，正确 Memory 的探针双向为 3/3，中位增益 0.406、中位成对剩余 89.1 µm；交换正负 RGB 得 0/3、−0.406、210.9 µm。这里比较的是同一个候选，候选位置本身不能给出两次不同的答案。结果支持冻结表征在当前仿真分布上含可线性读取的 X 信息，也显示读取幅度随抓持分布变化。该检验不能证实纯 Ry、滑移历史或完整六维定位精度。

完整 Decoder 两组各用 1,870 次有效候选曝光，逐步抓持顺序一致，首批损失同为 0.14837448；各自 validation 最优均为第 480 步，D_mm 从对照 1.30990 到显式差异组 1.29598。历史对照的 15 个实选 ID 全部复现。以下为真实 Memory 的两轮结果，精密估计要求 Fixture 横向、轴向、旋转三项误差同时进入原容差。

| 首帧 | Decoder | ±150 µm 双向 | X 增益中位 | exact GT 绝对 X 漂移 µm | 原 Top-8 实选 ADD 中位 mm | 严格达标 |
|---|---|---:|---:|---:|---:|---:|
| test | 原对照 | 0/8 | 0.003 | 83.1 | 0.542 | 0/8 |
| test | 加表征差 | 0/8 | 0.014 | 86.2 | 0.545 | 0/8 |
| Bridge | 原对照 | 0/7 | −0.046 | 105.2 | 0.273 | 0/7 |
| Bridge | 加表征差 | 0/7 | −0.046 | 105.2 | 0.276 | 0/7 |

两组在这 15 帧的原八候选中均未产生严格达标终点。联合差异组错配 Memory 后，test 的中位 X 配对偏置从 68.0 变为 82.8 µm，但双向仍为 0/8；Bridge 仍为 0/7。在相同中心候选的三组真实正负观测上，原对照与差异组均仅 1/3 双向正确，差异组的中位增益为 −0.018，错配后为 −0.025。与独立 X 探针相比，完整六维训练未实现能够克服偏置的局部 X 反馈。两项试验所用监督目标、候选分布和读出的工作方式不同，不能进一步将差距单独归因于损失或优化器。评价仅限首帧仿真数据，未执行 PPO 或闭环装配。

复现时在项目根目录激活 `pose2insert`，设置 `export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2`。首次在空目标运行 `python scripts/decoder_memory_delta.py train`，随后分别运行同入口的 `eval` 和 `probe`。18D 缓存子目录 `joint-pose-memory-delta-v1/` 保留 best/last（含新读出与优化器状态）、训练及验证曲线、各模型逐帧 Top-8 实选、两轮 X 残差、真实配对观测、独立探针系数与选模结果。

### 有限训练预算下的 Encoder 表征验收

`memory-qualification-v1` 将“固定表征中能读出信息”与“训练相对随机初始化带来增益”分开。种子 71 按首帧训练源码顺序重建 Encoder 初始化，另用 72/73 两个未训练 Encoder 检查随机特征的变化范围。训练后检查初始 12 抓持训练 16 epoch（192 次更新）的 `model.pt`、扩大数据训练阶段选中的第 500 步 `expanded_best.pt`、当前 18D 第十轮 Encoder。扩大数据阶段另有四帧热启动，后续时序和联合训练也改变了目标及数据；各阶段不构成相同设置的连续 epoch 曲线。已验证当前 Encoder 与 18D 第零轮逐张量相同；最近一次 480 步 Decoder 训练没有更新它。

每个权重的候选相对 X 探针都按 `joint-pose-memory-delta-v1` 的协议独立拟合。只有读出权重接受训练，原 48/8/8 抓持划分、正则网格与 validation 选模口径相同。test、七帧 Bridge 和三个真实正负观测配对仅评价。当前权重复用上一轮已冻结的同协议探针。所有相对探针共用同一 CAD 模型、实测开度和 RGB 代理；随机 Encoder 仍拥有卷积、位置编码、注意力等架构以及有监督的线性读出。

另一项诊断取消候选，仅从首帧完整 Memory 的全部 token 用带截距 Ridge 回归绝对手内位姿。标签为 TCP 系平移与相对训练集平均旋转的左乘 SO(3) Log，预测在 SO(3) 上复合回位姿。以训练数据中心化和缩放特征，用八帧 validation 按 0.15/0.15/0.20 mm 及 0.25° 缩放的六维残差选正则，网格与 X 探针相同。分别输入原生 RGB 与 low、只改变 RGB（固定训练集代表性 low），或只改变 low（固定无载 RGB）；训练先验则恒定输出训练标签均值。每种输入干预各自拟合及选模。严格估计达标要求 Fixture XY <0.15 mm、|Z| <0.20 mm 且旋转 <0.25°。这些探针没有替换原 Decoder。

| Encoder 权重 | test ±150 µm 双向 / 剩余 µm | Bridge 双向 / 剩余 µm | 固定候选换真实正负 RGB 的增益 |
|---|---:|---:|---:|
| 原种子 71 初始化 | 7/8 / 33.1 | 7/7 / 55.4 | 0.407 |
| 同种子训练 16 epoch / 192 更新 | 8/8 / 29.1 | 7/7 / 62.9 | 0.402 |
| 扩展训练选中第 500 次更新 | 7/8 / 23.3 | 7/7 / 56.2 | 0.422 |
| 当前用于 18D 的 Encoder | 7/8 / 22.9 | 7/7 / 70.4 | 0.406 |
| 随机种子 72 | 8/8 / 35.4 | 7/7 / 69.0 | 0.505 |
| 随机种子 73 | 8/8 / 54.7 | 7/7 / 76.3 | 0.336 |

每个抓持两侧先取剩余绝对 X 误差均值，再跨抓持取中位数。六套权重对三个固定中心候选的真实正负观测均能 3/3 双向换向。初次训练 Encoder 相对原初始化的参数变化 L2 为 1.26047，与历史记录一致。当前相对原初始化在 test 八帧的五帧改善，中位配对改善 4.34 µm；在 Bridge 七帧仅一帧改善，中位配对恶化 13.33 µm。当前权重在 Bridge 的剩余误差逐帧均大于扩大训练第 500 步的权重。同一真实抓持组中，当前增益与原初始化接近，且落在其他随机对照的范围内。随机特征可读并不能推出任意触觉观测都可区分。

去掉候选，仅用当前原生 Memory 拟合绝对姿态，test 平移 / 旋转中位误差为 1.691 mm / 2.038°，Bridge 为 3.647 mm / 0.515°，分别 0/8、0/7 严格达标。原种子未训练特征为 1.699 mm / 1.789° 与 3.467 mm / 0.556°，严格达标同为零。固定训练机器人状态、只改变 RGB 时，当前权重分别为 1.691 mm / 2.038° 与 3.650 mm / 0.517°。固定训练先验为 3.903 mm / 1.515° 与 4.997 mm / 0.303°。只改变机器人状态的线性读出在 Bridge 严重失稳（当前中位平移预测误差 18,523 mm）；此输入干预读出的跨分布误差只用于诊断。绝对位姿读出是比候选附近 X 修正更强的要求，其失败不能证明完整 M 没有六维信息。当前结论只支持静态仿真首帧的局部 X 可读，训练收益随数据分布变化；尚未确认跨抓持六维精密估计及时间历史的价值。

复现（首次使用空目标）：激活 `pose2insert`，执行 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/memory_qualification.py`。18D 缓存子目录 `memory-qualification-v1/` 下的 `stages.csv` 记录模型来源与参数变化，每组权重含相对 X 读出的正则、系数、每帧/每配对结果和绝对 pose 逐样本结果 `absolute.csv`。无新增抓持、Encoder、Decoder 或 Policy 参数更新。

### 固定同一 Pose Decoder，配对检验是否值得继续更新 Encoder

`encoder-fixed-decoder-pair-v1` 从 18D 的 `round_10.pt` 拷贝两个相同的 Encoder，并共享同一个完全冻结的原始 Decoder（原几何 comparison、两轮六维更新）。两组用历史 E 计划的同 480 个 batch、同 48 个 train 抓持和同一末态 Pose/SDF 损失。冻结组逐批计算损失但不更新任何参数；更新组只对 Encoder 使用 AdamW（LR 2e−5、原权重衰减及梯度裁剪）。全程 eval，模型在 CPU 上运行。首批数值核对最初要求浮点数逐位相等，梯度模式下前向路径不同使该预检退出。正式比较从原权重重启，双方统一禁用 PyTorch MHA 快速路径，通过首批数值一致性检查。每个检查点核对 Decoder 权重，结束时核对冻结 Encoder 与源权重逐张量一致。

检查步数预定为 0、120、240、360、480。验证使用历史 validation 的 8 个抓持（本轮不进优化器）及 3 个已有正负物理抓持配对（已反复使用的诊断集）。第一项固定同组中心候选和机器人状态，只换真实正负触觉，同时保留原感觉比较图。双向正确要求两侧实际需要的修正均同向且大于 1 µm。增益用两侧累计 X 修正之差除以两侧真实所需修正之差，三个组取中位数；另计算错配 Memory 的输出及原有冻结线性探针的输出。第二项对每个 validation 抓持只用原几何 Top-8，从两轮终点按原 RGBSupport Mask 成本选一个；对八个实选终点报告等抓持权重的平均误差，D 为平移和 39.5 mm 力臂缩放旋转的联合距离。严格估计容差保持原定义。预定验收同时看最后两次检查的双向正确配对数、增益距 1 的距离，以及实选 D 的变化。

| Encoder 更新次数 | 双向正确（3 对） | 中位 X 增益（理想为 1） | 正负成对剩余误差 µm | validation 实选 D mm | 实选 ADD mm | 严格精度 |
|---:|---:|---:|---:|---:|---:|---:|
| 0（冻结参照，五次相同） | 0/3 | 0.0045 | 149.3 | 1.3952 | 0.5542 | 0/8 |
| 120 | 1/3 | 0.0039 | 149.4 | 1.3957 | 0.5543 | 0/8 |
| 240 | 0/3 | 0.0130 | 148.0 | 1.3006 | 0.5038 | 0/8 |
| 360 | 2/3 | 0.0410 | 143.8 | 1.2742 | 0.5344 | 0/8 |
| 480 | 2/3 | 0.0961 | 135.6 | 1.4902 | 0.5678 | 0/8 |

两组训练各计入 1,870 次有效候选曝光，首批损失均为 0.14837450，全程平均损失由冻结的 0.32973 降到 0.32200，最后 120 批由 0.33558 降到 0.31797。第 360 步 validation 平均 D 改善主要来自抓持 54 换选候选，按冻结组的同一候选 ID 重算为 1.4102 mm。第 480 步仅 1/8 个实选 D 优于冻结组，抓持 52 换选候选；固定原 ID 得 1.4063 mm，全部同 ID 候选的平均 D 比冻结组小 0.0145 mm。所有检查点、两组 64 个候选终点均无严格达标样本。

第 480 步固定中心候选，三个组所需的两侧修正约为 ±150 µm。原生条件的 X 输出依次为 [−4.85,+23.97]、[+34.40,+33.99]、[−28.27,+29.25] µm；只交换正负 Memory、保留本帧 comparison 后，最大输出变化为 0.0073 µm，仍为 2/3 正确、增益 0.0961。编码器更新改变了原 Decoder 的工作点，但这次配对没有显示其方向改善依赖于使用对应观测的 Memory。冻结的旧线性探针在新特征上的双向正确由 3/3 降为 0/3；它没有重新拟合，因此只能说明原读出与新特征的匹配变差。预定两项验收未同时持续改善。结果支持检查 Encoder 接收的监督是否鼓励观测相关的有符号纠偏；不能排除冻结 Decoder 的读出限制或以后的联合适配。此次未用 test 或 Bridge 调参，未运行 PPO、物理采集或装配闭环。

复现（独立空目录，`pose2insert` 环境）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/encoder_fixed_decoder_pair.py`。18D 缓存子目录 `encoder-fixed-decoder-pair-v1/` 保留两个分支逐批损失与候选编号、全部 validation 终点、真实配对结果及四个 Encoder/AdamW 快照。冻结 Decoder 沿用源 checkpoint。

### 联合估计器 X 残差读出替换与逐步监督的 2×2 消融

`joint-signed-x-replacement-v1` 比较两个因素。第一个因素是每轮六维修正向量中的 X 从哪里读出：原 query 经输出头的隐藏特征（128 维，带偏置），或实测与候选渲染的空间 Memory 有符号差（同一 Encoder、同一机器人状态，396×128，直接线性读出、无偏置）。第二个因素是保持原末态 Pose/SDF，或在其上增加两轮等权的有符号 X SmoothL1。第 t 轮标签为当前手内 GT 减该轮 CAD 原点 X，目标分支停止梯度；误差按 0.15 mm 缩放，总损失中新增项权重为 1。候选渲染仍不可微，差异组的实测与渲染 RGB 均通过共享 Encoder 反传。两种 X 头均从零权重开始，四组初始输出相同；原 Decoder 其余五维参数逐项继承并冻结。Encoder 的变化仍可通过原 cross-attention 影响其他五个输出。另完整重放未改动的实际工作基线。与未改动基线相比，四个实验组都重新初始化了 X 头。两种 X 头的容量和零点约束不同，因此读出对照是整体设计比较。

在原 48 个 train 抓持中预先组成 24 个不重叠的配对。训练专用共享起点为两帧实际抓姿的中点，优先选择 X 相距约 0.30 mm、其他轴接近的组合。24/24 组中点对双方都合法。实际 X、Z 间距和转角的中位数为 0.389 mm、0.514 mm 和 0.302°，属于伴随其他自由度变化的真实观测。每个抓持还使用 exact GT、轮换的 ±50/300 µm 起点和实际 Top-8 库候选。所有分支共用相同合法候选、顺序和两轮重渲染；只有训练和标注为局部诊断的起点使用 GT 构造。每组 8 遍、192 次 AdamW（LR 2e−5，原梯度裁剪），在第 96 和 192 步保存，与先前实验的 480 批预算分开。第 96 步记录 validation，第 192 步固定评价全部分支。精密估计容差、检索和 RGBSupport 终点排序均沿用原定义。

替换判断同时看同中心候选的三组真实 ±X 观测、只错配 Memory 的方向及幅度变化、局部 ±150 µm 与 exact GT，以及原几何 Top-8 在 validation、test 与 Bridge 上实际选中的完整位姿。后两者各有 8、7 个首帧。三组真实抓持和 Bridge 均为历史诊断集；此次没有采集物理数据，没有评估滑移时序或闭环装配。

四组的训练清单逐步一致，每组 1,536 个起点曝光。下表是未改动基线及第 192 步结果。双向要求两侧输出方向均正确且分别超过 1 µm。增益为同候选两观测的累计修正之差除以真实目标之差，1 表示完整恢复。D 为各抓持经 RGBSupport 选中的完整两轮终点的平均联合距离，定义为 hypot(平移 mm, 39.5 × 旋转 rad)。

| X 输出与监督 | 固定候选换真实观测，双向 / 中位增益 | 留出 test ±150 µm，双向 / 中位增益 | 实选 D mm（validation / test / Bridge） |
|---|---:|---:|---:|
| 未改动的冻结 B | 0/3 / 0.0045 | 0/8 / 0.0006 | 1.3952 / 1.6991 / 0.8094 |
| query，原损失 | 0/3 / −0.0053 | 0/8 / −0.0015 | 1.3960 / 1.6994 / 0.8107 |
| query，加逐步 X | 0/3 / 0.0009 | 0/8 / 0.0008 | 1.3973 / 1.6990 / 0.8107 |
| 空间表征差，原损失 | 0/3 / 0.0058 | 2/8 / 0.0137 | 1.3960 / 1.6959 / 0.8107 |
| 空间表征差，加逐步 X | 3/3 / 0.0465 | 8/8 / 0.1346 | 1.2481 / 1.8447 / 0.8108 |

组合分支第 96 步 validation ±150 µm 双向 3/8、真实配对 0/3；第 192 步分别为 7/8、3/3，Bridge 局部候选为 7/7。物理归档配对中，三组两侧各需约 ±150 µm，最终两轮实际输出依次为 [−12.15,+1.81]、[−18.87,+3.12]、[−5.63,+2.90] µm。保留 comparison，仅把 Memory 换成同组另一侧后，三组均反向，增益变为 −0.0914；这检验本次 X 通路对匹配观测的依赖。原 B 正确与错配的增益都约为 0.0045。组合分支在真实配对的中位剩余误差仍为 143.0 µm，在 test 同观测 ±150 µm 下仍为 129.8 µm；test 从 exact GT 出发的累计 X 漂移中位数由 7.42 降到 0.83 µm。

各组实选及八终点事后择优的严格达标数均为 validation 0/8、test 0/8、Bridge 0/7。与原 B 相比，组合分支有 4/8、5/8、3/7 个实选 D 下降。验证和测试各有一个抓持更换实选 ID。若固定原 B 的候选 ID，组合分支三组平均 D 分别为 1.3847、1.6807、0.8108 mm。验证 54 换选带来主要改善，测试 62 则从原 ID 在新模型上的 1.7071 mm 换到了 3.0196 mm。终点评分影响平均误差的方向，实际候选池也缺少合格终点。局部 X 换向、六维估计精度与装配控制效果须分别判断。本轮只在独立首帧实验中替换 X 输出；默认继续使用原冻结 B。该结果只覆盖此训练预算、一个训练种子及三个固定真实抓持配对。

复现环境为项目主机的 pose2insert、PyTorch CPU、已有 CAD 与抓持缓存。全量训练命令写入新的空实验目录；已有结果可以直接用末条命令重放（生成独立 replay_0192 子目录，若已存在则拒绝覆盖）。

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for arm in original query_pose query_signed delta_pose delta_signed; do
    python scripts/signed_x_replacement.py "$arm" || break
done
python scripts/signed_x_replacement.py delta_signed --replay 192
```

结果在 18D 缓存下的 joint-signed-x-replacement-v1/，包括每步训练曝光与损失、各组两次训练权重与 AdamW、全部终点、逐抓持局部 X 和 Memory 交换记录；冻结 Decoder 由 checkpoint 的 source 字段定位。

### 固定 X 读出的幅度标定

`signed-x-amplitude-v1` 只检验上一个实验的 `delta_signed/step_0192.pt` 是否能通过一个正比例系数产生足量修正。Encoder、Decoder 和 X 头均冻结。只用 48 个原训练抓持、按上次训练日志中 1,536 次起点曝光加权，以单次更新的 X SmoothL1（转换点 150 µm）确定一个无截距系数。拟合得到 8.4592。对照系数为 1。两组在每轮 X 输出处应用各自系数，然后按实际的新候选重新渲染、执行第二轮、使用原 RGBSupport 规则选终点。验证、测试、Bridge 及真实正负配对均未参与标定。这个标量优化的是第一轮训练 X 误差，没有直接优化两轮精化、其他自由度或候选排序。

固定机器人状态和夹爪几何，复用三个中心候选及各自的两张正负 X 观测。将实测两侧的空间 Memory 差，与相同完整 GT 位姿下 CAD 渲染的两侧 Memory 差进行比较。三组实测 / 渲染相应方向的余弦为 0.99998、0.99997、1.00000。原头对实测约 300 µm 间距的第一轮增益分别为 0.0341、0.0359、0.0334，对渲染间距为 0.0341、0.0359、0.0334。实测差与 X 头权重向量的余弦为 0.153–0.162。在这三组仿真配对和共享几何条件下，信号已进入 M，但该头投影出的 X 幅度很小。该结果既受头权重也受特征尺度影响，不能单独定位 Encoder 或头的训练原因。

训练样本在原头的第一轮已有方向错误。1 µm 死区下，只改变 X 的 192 个起点为 161 正确、26 近零、5 错向；48 个共享中点为 40/2/6；384 个实际库候选为 224/10/150。系数标定后，局部训练点从平均初始 175 µm 降到两轮后 64.1 µm（未标定为 154.4 µm）。但共享中点由初始 195.9 µm 变成 198.9 µm（未标定 164.4 µm），从 exact GT 出发的两轮平均 X 漂移由 2.48 增至 20.98 µm。

为分开「X 距离较大」和「其他自由度同时有误差」，对 validation、test 各 8 个抓持，在原 Top-8 的每个候选做同帧第一轮四格对照。四格分别使用原候选、保留候选 X 且 Y/Z/旋转改为 GT、仅把 X 改为 GT、完整 GT。全程只改变 CAD 候选并重新渲染；同张实测 RGB、同一 Memory、同一原头。128 个候选的四格全部合法。下表按原头、1 µm 死区统计；这些是 GT 构造的离线反事实。照原候选直接计算首步和在两轮推理中截取首步的方向计数相同，单点最大数值差 0.31 µm。

| 同帧诊断 | validation，64 个候选 | test，64 个候选 |
|---|---:|---:|
| 完整粗候选首步 X 正确 / 近零 / 错向 | 34 / 1 / 29 | 34 / 2 / 28 |
| 保留相同 X 误差，其余自由度对准 GT | 61 / 3 / 0 | 63 / 0 / 1 |
| 原本错向，去掉其余误差后转为正确 | 27/29 | 28/28 |
| X 已准确、其余仍偏，首步绝对 X 输出中位数 | 39.13 µm | 37.77 µm |
| 完整 GT，首步绝对 X 输出中位数 | 0.025 µm | 0.015 µm |

去掉其余误差后，validation 8/8、test 7/8 个抓持的首步方向正确数上升。这里控制了 X 误差本身，但其余五个自由度共同变化，不能据此判定具体是 Z、某一旋转轴或它们的交互在起作用。每个集合只有八个独立抓持。

| 两轮指标 | 同一第 192 步原头 | 训练集标定系数 |
|---|---:|---:|
| test 同观测 ±150 µm，中位增益 / 双向正确 | 0.135 / 8/8 | 0.830 / 8/8 |
| test 同观测 ±150 µm，中位剩余误差 | 129.8 µm | 49.0 µm |
| test 完整 GT 起步，两轮绝对 X 漂移中位数 | 0.83 µm | 6.97 µm |
| 固定候选换真实正负观测，中位增益 / 双向正确 | 0.047 / 3/3 | 0.209 / 0/3 |
| 固定候选换真实正负观测，中位成对剩余误差 | 143.0 µm | 118.6 µm |
| validation / test / Bridge 实选平均 D mm | 1.248 / 1.845 / 0.811 | 1.422 / 1.612 / 0.813 |
| validation / test / Bridge 全部库候选的两轮平均绝对 X 误差 µm | 702 / 1052 / 414 | 754 / 1091 / 474 |

三组真实配对中，标定后两轮的负侧 / 正侧累计修正依次为 [−107.8,−45.2]、[−164.0,−36.5]、[−47.7,−35.8] µm。成对增益为正与正负两侧分别正确是两个条件。实选 D 的验证和测试变化均受候选换选影响；固定原对照的候选 ID 时，标定版三组平均 D 为 1.205、1.820、0.813 mm。两组实选严格达标均为 0/8、0/8、0/7；标定版在 test 抓持 65 的候选 49 有一个严格达标终点，实际排序未选中。未标定对照重放时与第 192 步档案的全部实选 ID、方向计数及严格判定一致。

默认估计器继续使用原工作权重。单一系数能缓解局部输出幅度不足，但对混合粗候选有方向串扰，准确起点的两轮漂移也会放大。下一项更有针对性的对照是在训练抓持内加入相同 X 误差配不同 Y/Z/旋转误差的候选，并包含 X 已准确时维持零修正的例子；用相同训练预算比较粗候选与固定候选上的双向响应。本次只完成诊断，没有更新网络或运行物理控制。

复现（项目主机、pose2insert 环境、独立空输出目录）：`POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/signed_x_gain.py`。18D 缓存下 `signed-x-amplitude-v1/` 保存系数、训练曝光、阶段输出、同帧反事实、Memory 差向量的投影统计、原候选及实际排序。原 checkpoint 始终只读。

### 保持训练偏差的边际分布，交叉配对 X 和其他自由度

`signed-x-paired-nuisance-v1` 从同一轮零初始化的 X 头和冻结 B 的原 Encoder 权重开始训练，参照为 `joint-signed-x-replacement-v1/delta_signed` 的同预算档案。使用空间 Memory 差直接读出 X、两轮原 Pose/SDF 加逐步有符号 X 监督；Encoder 和 X 头可更新，原 Decoder 其余参数冻结。对照和实验组都使用原始输出尺度。上轮用训练集标定的 8.4592 倍系数没有进入本轮训练和评价。

每次抓持的四个训练起点依次为同一对抓持共享的中点、完整 GT、仅 X 错位的局部候选、一项实际 Top-8 粗候选。保持这四个 X 不动，在第 2、4、5、7 遍中分别从第 2、4、1、3 个起点取其余五个自由度，四元数整体搬移。例如，第二个候选现在 X 恰好正确但有原粗候选的 Y/Z 和旋转误差。每个局部 X 档位在原配对和交叉配对中各出现一次。四个候选共用一张实测图和同一机器人状态。每个交叉候选按新几何重新渲染，若任何一个起点非法，整个四元组恢复原配对并记录原因。每批 X 标签及其他五维位姿的集合分别完全相同，改变的是它们的共同分布。这也改变了完整粗候选作为训练输入出现的次数。GT 构造的候选只用于离线训练或明确标注的诊断，实际实选精度用原检索和 RGB 排序。

两组使用相同训练抓持、初始化、种子、候选编号顺序、192 次 AdamW 更新与 1,536 次起点曝光。最初保持原配对的 24 批，逐批 pose loss、signed loss 和裁剪前梯度范数与历史日志完全一致。验收固定在末次检查点，第 96 步仅作中途记录。方向判别死区为 1 µm，八个候选来自同一抓持，统计时另保留逐抓持结果。

实际 384 组四候选中，192 组照原样使用、192 组按计划交换，非法回退 0 组。全部 1,536 个训练起点在两轮更新后均合法。

| 末次指标，对照 → 交叉配对 | validation（8 抓持） | test（8 抓持） | Bridge（7 抓持） |
|---|---:|---:|---:|
| 原粗候选数 | 64 | 64 | 56 |
| 首步 X 正确 / 近零 / 错向 | 34/1/29 → 35/2/27 | 34/2/28 → 33/0/31 | 38/2/16 → 42/1/13 |
| X 已准确、其他轴仍偏，首步绝对误修正中位数 µm | 39.1 → 83.6 | 37.8 → 112.0 | 未测 |
| 纯 X ±150 µm 两轮中位增益（理想值 1） | 0.126 → 0.340 | 0.135 → 0.283 | 0.076 → 0.221 |
| 从完整 GT 起步，两轮绝对 X 漂移中位数 µm | 0.97 → 1.89 | 0.83 → 1.16 | 0.21 → 0.41 |
| 两轮全部粗候选剩余 X MAE µm | 702.0 → 686.6 | 1051.5 → 1051.0 | 414.4 → 390.0 |
| 实选两轮终点平均 D mm | 1.248 → 1.265 | 1.845 → 1.668 | 0.811 → 0.811 |
| 实选严格位姿达标 | 0/8 → 0/8 | 0/8 → 0/8 | 0/7 → 0/7 |

零 X 串扰在每一个 test 抓持的候选中位数上均增大；validation 也为 8/8。将其他五个自由度对准 GT 后，相同 X 粗偏差的首步方向正确数在两种模型中均为 validation 61/64、test 63/64。对实际 test 粗候选，交叉组首步正确的 33 个，两轮累计修正仍同向 33 个，而从第一轮到第二轮绝对 X 误差继续减小的只有 32/64。保持方向与继续减少绝对误差为不同指标。

同一中心候选换三组真实正负触觉时，首步两组均 3/3 双向正确。两轮累计中位成对增益从 0.0465 提至 0.2220，但两侧都超过 1 µm 死区且方向正确的配对从 3/3 变为 2/3。74092 负侧的第一轮为 −8.63 µm，两轮累计为 +0.43 µm，落回死区。其他两组交叉训练后的两侧累计修正为 [−11.58,+55.01]、[−14.70,+53.96] µm，真实需要约 ±150 µm。交换两侧 Memory 后，两轮双向正确均为 0/3。与三组真实配对分开，在同观测下构造两侧局部候选时，交叉组第 96 步 validation 为 7/8，末次为 8/8，原对照分别为 3/8、7/8。对照和交叉组在 test 的局部 ±150 µm 均为 8/8。

实际 Top-8 终点即使事后择优，两组在三个集合仍无严格达标候选。固定原对照的实选 ID，交叉组平均 D 为 1.224、1.829、0.811 mm。按原 RGB 规则选择时，validation 抓持 57 和 test 抓持 62 各改变一个候选 ID，test 的实选平均改善大部分来自此次换选。本轮不采用交叉组替换工作权重。只测了一个训练种子和现有抓持集合，没有新物理采集或装配控制。

从保存的末次权重独立重放了训练抓持。对照与实验均使用交叉组训练时实际出现的 192 个「X 已准、其他轴来自粗候选」起点，48 个抓持各 4 个。192/192 个两轮终点合法。首步绝对 X 误修正中位数由对照 35.77 增至交叉组 74.79 µm；两轮累计由 68.16 增至 143.73 µm。48 个训练抓持中有 44 个的首步中位误修正变大。按相同历史粗候选检查训练抓持，首步方向正确为 224/384 → 222/384；原纯 X 局部起点为 161/192 → 171/192。训练内也未学会在 X 已准时保持，泛化不足不能单独解释此结果。下一步可在相同批次检查零 X 与非零 X 样本、末态 Pose/SDF 对 X 头的梯度和合成更新方向，判断出错样本是否真正得到有效优化；本轮没有测量这些梯度之间的冲突。

复现（项目主机 pose2insert 环境，历史参照档案须存在，训练和重放分别使用空目标目录）：

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python scripts/signed_x_replacement.py delta_signed --cross-x-nuisance
python scripts/signed_x_replacement.py delta_signed --cross-x-nuisance --replay 192
python scripts/signed_x_pair_results.py
```

18D 缓存下 `signed-x-paired-nuisance-v1/` 保存第 96/192 步 Encoder、X 头和 AdamW，逐批曝光与置换日志、原始评估和重放、逐抓持指标、训练抓持与固定候选的两轮结果。末次重放实选候选、严格判定及合法性一致，三组物理配对输出逐项复现。

### 交叉配对训练中零 X 样本的梯度与实际更新

`signed-x-update-audit-v1` 重放 `signed-x-paired-nuisance-v1` 已执行的 192 个 AdamW 步，按原 CSV 的抓持、候选和顺序恢复。前半从原初始化开始。初次尝试从第 96 步权重和 AdamW 独立续算后半程，第 112 步的全局梯度范数与历史日志相差 0.0000123，仅恢复检查点不足以保证逐步归因精度。正式结果让原训练入口从头连续重放，并在后半程逐步捕获真实参数、裁剪后头梯度与 AdamW 矩。归因时按步读回这些状态，梯度分量与实际头梯度的数值差额单列，不归给任何损失。每步核对原日志中的末态损失、逐步损失、全局梯度范数，并在 96/192 步核对参数和优化器。工作 checkpoint 始终只读。本轮只在 CPU 上重放旧轨迹的监督更新，没有新增训练分支或物理采集。

对每批两个抓持各四个初值，按初始候选的 X 是否等于 GT 固定分组。零 X 组与非零 X 组都保留两次精化的逐步监督；第二轮所需残差随第一轮结果变化，标签按原定义停止梯度。每项沿用原有均值分母、权重和不可微 CAD 重渲染。记录两组逐步监督以及加权末态平移、旋转、SDF 对 X 读出头的梯度，并检查其和重构总梯度。余弦只解释该批 X 头的原始梯度关系。

对实际参数步，使用该步全局裁剪因子和 AdamW 实际二阶矩分母，将头部位移分解为五项当前梯度、继承的一阶动量及解耦权重衰减。该分解固定了共同分母，不能当作删除某一项损失再训练的因果结果。首轮 X 是线性头读出的结果，因此在同一候选上还能分开实测的头部、Encoder 特征和二者交互项；两轮总结果用更新后的实际 Encoder/头重新推理并重新渲染第二轮候选。下文正负变化均以 X 绝对误差衡量，变化计数采用 0.001 µm 数值死区。跨批结果比较同一零 X 混合起点在本批更新之后和归档末次权重上的输出，不能据此指定哪一个后续批次引起了变化。

96 个交叉批次共有 192 个真实曝光的零 X 混合起点，来自 48 个独立抓持。其余 96 批的零 X 起点为完整 GT，另行汇总。交叉批次里，按原分母加权的头梯度范数中位数分别为：零 X 逐步监督 0.02166、非零 X 逐步监督 0.73390、末态平移 0.04214、末态旋转 0.00004、SDF 0.00730。零 X 和非零 X 梯度在 68/96 批内点积为负，中位余弦 −0.191；零 X 与总梯度在 59/96 批冲突。34/96 批触发全局梯度裁剪。方向与大小应同时解释：末态旋转项与零 X 项的中位余弦约 −0.89，但它在 X 头上的范数很小。以上范数已包含每种起点的曝光比例，不能当成单样本比较。

| 交叉训练的同一零 X 起点 | 平均变化 µm | 中位变化 µm | 变小 / 变大 / 死区 |
|---|---:|---:|---:|
| 本批更新前后，第一轮绝对误修正 | +0.370 | +0.135 | 22 / 169 / 1 |
| 本批更新前后，两轮累计绝对误修正 | +0.716 | +0.263 | 24 / 168 / 0 |
| 本批更新后到末次权重，第一轮绝对误修正 | +79.07 | +60.29 | 4 / 188 / 0 |

对同一候选，按原误差的符号把首步输出变化投影成向外（正）或向内（负），在 192 个起点上取均值。当前零 X 监督对头部的贡献为 −0.0501 µm，非零 X 为 +0.0210 µm，末态平移 −0.00036、旋转 +0.00001、SDF +0.00066 µm。继承的 AdamW 一阶动量为 +0.1264 µm。按相同旧特征计算的头部实际贡献为 +0.0977 µm，按相同旧头计算的 Encoder 特征变化为 +0.2697 µm，交互项为 +0.0023 µm。动量已包含在头部总量中，不能重复相加。这里分解的是 X 头的梯度以及 Encoder 更新对最终 X 输出的净影响，未进一步把 Encoder 内的变化分摊到各损失。历史动量也不能全归给当前非零 X 样本。

四次出现交叉批次的 epoch 2、4、5、7 中，本批首步平均误差增量依次为 +0.020、+0.137、+0.334、+0.987 µm。192 个起点各自在本批更新后的平均首步误修正为 13.38 µm，末次达到 92.45 µm。该比较包含曝光时点、起点分布及其后全部更新的共同影响；它不能区分每一个后续批次的责任。证据支持零 X 监督在 X 头上确实提供了向内修正，但共享梯度、优化器历史和 Encoder 特征变化共同影响实际更新。没有证据将问题单独归因于 SDF 或某一学习率。

下一项能直接检验这次结果的对照为在完全相同的交叉曝光与预算下只冻结 Encoder，保持 X 头可训练，并检查混合零 X 漂移、非零 X 双向幅度及真实 Top-8。过去固定 Decoder 改变 Encoder 更新方式的实验没有固定这次的空间差头和候选配对。本轮仅完成归因，不执行该对照或物理控制。

最终连续重放的 192 条训练日志与原档逐条相同，第 96 与第 192 步 Encoder、X 头及 AdamW 状态的最大绝对差均为 0。192 批头梯度分解重构误差最大 5.97e−8（参数分量绝对值），相对于实际裁剪后头梯度的最大未归属范数比例为 1.17e−7，AdamW 头参数步的最大分量重构误差 1.75e−10。实测与统计只使用 verified/half_1、verified/half_2 及对应原档。原样配对批次的完整 GT 起点首步平均误差增量为 +0.00175 µm，192 次中有 174 次变化落入数值死区，应与混合零 X 起点分开解读。

复现（项目主机、pose2insert 环境、独立空结果目录）：

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python scripts/signed_x_update_audit.py trace
python scripts/signed_x_update_audit.py 1
python scripts/signed_x_update_audit.py 2
python scripts/signed_x_update_results.py
```

18D 缓存下的 signed-x-update-audit-v1/ 保存逐批梯度和 AdamW 分解、逐样本前后输出、末次误差与曝光配对、分 epoch 汇总。trace 中的后半段中间状态用于复核数值归因。此次未替换估计器权重。

## 18D Bridge 从第 10 轮续训，实际止于累计第 30 轮

在 RTX 4090 D 的 `pose2insert` 环境中，把已验证的 18D 第 10 轮 checkpoint 原样复制到独立目录。训练沿用 Bridge、真值手内 pose、Plug-centric 动作、joint-alignment 奖励与严格成功终止。第 10 轮记录 41,352 个实采动作，Actor/Critic Adam 分别已更新 716/2,824 步。进程重启时保留 64 槽的动作随机状态和下一次 reset seed；旧进程中的 62 个活动回合、2 个 reset 前奏在此处划界。第 11 至 30 轮在同一训练进程内执行，每轮沿用原可恢复 checkpoint 保存逻辑。命令中的 50 为最初预算。按操作方指示，在第 30 轮实际采集期间向训练 Python 进程发送 SIGTERM，原生处理器在当轮完整更新、原子保存后退出。

以下初始化仅在全新的输出目录执行一次。已有续训目录直接执行训练命令，从其 `joint.pt` 恢复。

```bash
src="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1"
out="${src%-v1}-budget50-v1"
mkdir "$out" && cp "$src/round_10.pt" "$src/updates.csv" "$out/" && ln -s round_10.pt "$out/joint.pt"
python -u scripts/run_00015.py --headless --enable_cameras \
  "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official" \
  --joint-ppo near-hole-parallel-train --train-dir "$out" --resume --bridge-budget-50 \
  --rollouts 50 --rollout-actions 4096 --num-envs 64 --online-batch 8 --fragment-batch 4 \
  --reset-distribution bridge --privileged-actor --action-profile plug-centric \
  --execution-mode bounded-reference --progress-reward --reward-profile joint-alignment --success-terminal
```

本次在第 30 轮停止，累计 123,713 个动作，续训新增 82,361 个动作。新增部分采集与更新合计 71.4 分钟。以下计数来自 updates.csv，成功率以已结束训练回合为分母，包含探索噪声。EV 为各轮更新前、使用采集时 Critic 预测计算的解释方差的算术平均。

| 累计轮次区间 | 实采动作 | 严格成功 / 已结束 | 成功比例 | 更新前 EV |
|---|---:|---:|---:|---:|
| 1–10 | 41,352 | 30 / 156 | 19.2% | 0.034 |
| 11–20 | 41,183 | 251 / 335 | 74.9% | 0.311 |
| 21–30 | 41,178 | 1,319 / 1,335 | 98.8% | 0.586 |

最后十轮四类初态分别有 229（成功邻域）、431（横向）、395（旋转）、264（联合）次严格成功。训练使用真值手内 pose。冻结 Encoder 和 Decoder 参数已与源 checkpoint 逐项核对。最终文件为 `oracle-bridge-task-relative18-budget50-v1/round_30.pt`；权重、两套 Adam、计数和 64 槽随机状态通过原验证器检查。`joint.pt` 已指向该文件。同期没有执行第 20 或 30 轮的固定 seed 物理评估，确定性策略泛化与触觉预测控制性能尚待测量。

## 18D Bridge 在线触觉联合训练

独立目录 `tactile-bridge-task-relative18-joint30-v1` 从原真值策略累计第 30 轮分叉。联合阶段 1–30 对应 checkpoint 累计编号 31–60。在线控制的 18D 装配误差和 Plug→TCP 力臂使用同一帧的触觉预测位姿。每次交接从 CAD Top-8 两轮精化开始，后续按真实动作历史递推；感知失效按原规则处理。GT 用于 Critic、Pose/SDF 辅助损失、奖励及任务判定。Actor、Critic 和感知的学习率分别沿用 3e-5、3e-4 和 1e-6。继承原 Adam 和随机状态，源感知参数组尚无 Adam 动量，其首批动量在真正反传后建立。

在 RTX 4090 D 上激活 `pose2insert` 后，在项目根目录运行。仅在新目录初始化时复制源权重和统计，后续恢复直接用现存 `joint.pt`。

```bash
src="$HOME/.cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-budget50-v1"
out="${src%/*}/tactile-bridge-task-relative18-joint30-v1"
mkdir "$out" && cp "$src/round_30.pt" "$src/updates.csv" "$out/" && ln -s round_30.pt "$out/joint.pt"
base=(--headless --enable_cameras "--kit_args=--/persistent/isaac/asset_root/cloud=$HOME/.cache/pose_while_inserting/official"
      --reset-distribution bridge --action-profile plug-centric --execution-mode bounded-reference
      --success-terminal --progress-reward --reward-profile joint-alignment)
seeds=(36081 36086 36082 36083 36085 36087 36084 36090)
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --privileged-actor \
  --control-pose-source predicted --checkpoint "$src/round_30.pt" --eval-seeds "${seeds[@]}" --result-dir "$out/before"
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-train --joint-tactile --resume \
  --train-dir "$out" --rollouts 60 --rollout-actions 4096 --num-envs 64 --online-batch 8 --fragment-batch 4
python scripts/run_00015.py "${base[@]}" --joint-ppo near-hole-parallel-evaluate --joint-tactile \
  --checkpoint "$out/round_60.pt" --eval-seeds "${seeds[@]}" --result-dir "$out/after"
```

训练前确定性预测控制交接 7/8，成功 0/8；7 个合法回合均超时。各回合逐步手内位姿误差的中位数再按回合取中位数，平移为 0.533 mm、旋转为 1.165°。最初一次真实采集在第一个 minibatch 因参数未更新时 log-prob 重放差达 0.00975 被拒绝，未做优化器更新。该次记录单独保留为 `train-replay-mismatch.log`。用四条归档轨迹各 255 步重放固定权重和噪声，原路径最大差为 0.115。联合分支在共享模型请求中统一逐状态前向形状，关闭 TF32 与 MHA 推理快速路径，保留原 0.001 一致性检查线。实际联合首轮 4,143 个动作的已执行位姿/动作核对最大 log-prob 差 0.000113，首个完整感知重放 minibatch 最大差 0.000019。PPO 单项对 Encoder/Decoder 的首个样本梯度范数分别为 0.2035/71.382。第一个 checkpoint 中 Encoder 的 63 个和 Decoder 的 64 个参数张量均已改变，两组网络的 127 份 Adam 状态均累计了 3 步。NumPy CAD 渲染、候选排序和物理仿真仍沿用原不可微实现。

这条严格成功分支已在联合第 5 轮（累计 `round_35.pt`）保存并停止。5 轮共有 64 个已结束训练回合，1 个严格成功，63 个超时。旧 Oracle 的 181/181（第 30 轮）与本分支共用横向 <0.15 mm、轴向绝对值 <0.20 mm、旋转 <0.25°、连续 0.1 秒的成功判据。独立原孔口评估使用的末帧 `inserted` 并未替换 PPO 奖励。对本次训练前固定 Bridge 集的 7 个合法交接首帧复算，CAD 原点距目标 0.369–0.584 mm，四个关键点的距离和为 1.548–4.297 mm，全部已满足 `inserted`。这七个初态无法直接用于验证“从未插入到插入”。未运行联合第 30 轮终点评估。

## 原孔口末帧插入的 18D 触觉联合训练

运行 `bash scripts/train_inserted_joint.sh`（项目根目录，4090 D，pose2insert 环境）。分支 `tactile-near-hole-inserted-joint30-v1` 从 Oracle Bridge 的 `round_30.pt` 继承四个网络、两个 Adam、随机状态与 64 槽下一批 seed。新物理回合从原孔口、实际 `inserted=False` 交接。在线预测手内位姿同时用于 Actor 与动作映射，Encoder、Decoder、Actor 和 Critic 均可更新。累计编号 31–60 对应新增的 30 轮。

`--reward-profile inserted-at-horizon` 使用项目已有的 CAD 关键点距离和及相对目标世界高度判据。只有安全执行第 255 个动作，且最后一个物理子步仍为 inserted，才奖励 +10 并以 success 结束。安全失败优先。旧横向 0.15 mm、轴向 0.20 mm、旋转 0.25° 与 0.1 s 保持均已从成功门槛移除，几何误差仍用于稠密奖励与诊断。保留已有对齐和 Capture 中间奖励。逐轮用 inserted_success 记录新任务的成功数，checkpoint 中前 30 行统计属于旧 Oracle 任务。

训练前，21001–21004 四个固定回合全部交接，分别在动作 25、33、24、25 触发 grasp_slip，末帧插入成功 0/4。训练脚本在累计第 60 轮后对相同四个 seed 做一次确定性评估。

### 原孔口 round_58 同权重 GT / 触觉对照

新增联合训练在第 28 轮保存后停止。对同一 round_58.pt，在 4090 D 以 21001–21004 分别确定性评估 GT 与预测控制。沿用上节评估命令，为每组单独设置 result-dir，并传入 `--control-pose-source gt` 或 `--control-pose-source predicted`。两组各 4/4 合法交接，各 0/4 末帧成功。八个回合均获得 Capture，捕获后最深推进 4.27–4.51 mm，最深位置距目标 20.03–20.10 mm。八个回合均因抓持参考点相对平移超过 0.60 mm 而触发 grasp_slip，相对旋转仅 0.26–0.48°。全部 202 个动作的原始 Plug Z 确定性命令为 −1。相同 seed 的两次交接实测 Plug 位姿差最大 0.0164 mm、0.0082°。结果只适用于此冻结策略和固定孔口回归集。轨迹与 paired.csv 位于实验目录的 round58-pose-source-v1 下。

### 原孔口 GT 从零训练

在 4090 D 的项目根目录、pose2insert 环境运行 `bash scripts/train_inserted_joint.sh --gt-from-zero`。独立目录 `oracle-near-hole-inserted-from-zero-v1`。Actor 与 Critic 使用随机种子 180051、180052 重新实例化，Actor 的末层增益为 0.01，偏置为零。Actor 只接收由 GT 构造的装配误差、控制参考误差和上一 TCP 动作。冻结的感知张量和配置来自历史 round_00 模板。初始六轴标准差为 0.15，两套 Adam 均为空，实采计数为零，64 槽从 80001–80064 开始。训练至累计第 30 轮。第 28 轮可与上次提前停止的触觉实验按相近动作预算比较。本次运行保留最初连续的 28 轮，随后从已验证的 round_28.pt 接续第 29–30 轮；进程间恢复模型、Adam 和随机状态，未结束的物理回合在新进程重新 reset。两组的初始化和位姿来源均不同。首末评估使用 21001–21004，沿用原孔口未插入交接和安全自然末帧 inserted 判据。

## 原孔口 18D 在线预测与冻结感知适应

实验目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/`。使用 4090 D 上的 pose2insert、Isaac Sim 5.1.0 和 Isaac Lab v2.3.2。源为 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`，SHA-256 为 `a7f7d8fdeb9f272efbfcbe5cb6e5e78ecc6cfe32c0f503992d9228307a84a158`。已核对原 after/evaluation.csv 的 checkpoint、控制来源、奖励、末帧 inserted 与 255 步终止记录。原 Bridge 的 175D、47D、18D 比较及冻结策略替换使用不同初态与严格容差。历史触觉联合训练还会更新感知。这些结果均不作为本次同权重回归。

`--frozen-control gt` 和 `--frozen-control predicted` 指定训练控制来源，两者均将感知置于 eval 并关闭参数梯度。历史 `--privileged-actor` 和 `--joint-tactile` 的含义保留。新权重评估需匹配训练标志，默认用该来源，另用 `--control-pose-source` 显式覆盖评估控制。预测使用原 sequence_pose.advance 的首帧几何检索、两次精化和原排序，后续使用本回合的 RGB、本体历史和上一预测。跨更新保留缓存、参考和在线姿态，只重算价值和动作。估计失效按原规则结束，不用真值修补。真值用于 Critic、物理奖励、成功计算和诊断。

两组随机重复从同一预训练权重开始，继承 123,760 个动作、前 30 轮记录及两套 Adam（Actor 830 步，Critic 8,372 步）。每组为新仿真进程，未完物理回合不接续。按 2400001、4400001 重设适应期随机流，各组内 GT 和预测分支共享相同起点、64 槽采样流和预定 reset 流，闭环访问状态可以分化。实验前锁定 manifest.json，SHA-256 为 `4e7bae9f5f4356f28898e673a3c7f67c273d0c0623057d6c6a366ef56bd05171`。测试集固定为 1971430–1971445，旧回归为 21001–21004。第 40 轮为唯一训练后测试权重。

每支目标每批 4096 动作，沿用 Actor 256 样本、4 遍、3e-5 和 Critic 64 样本、4 遍、3e-4，原 KL 停更、GAE 和裁剪规则。保存实发前 18 维输入、behavior_pose、参考、上一实发动作、原始 Plug 样本和 TCP 映射。Actor 只重放行为位姿与同刻 low 和参考，概率使用压缩前的高斯样本。保留 Critic 的真实 SDF。每轮验证完整感知张量、无梯度、无感知 Adam 步进、Actor/Critic 实际变化、全批和首 minibatch 的概率重放，并读回完整 checkpoint 后才发布。每支目录保留 round_30 至 round_40、joint.pt、updates.csv、episodes.csv、resets.json、action_round_NN.npz。统计仅取 31–40 轮。

在项目根目录运行。init 仅用于全新目录，prepare 在已有起点上只做核验。调度器 all 按随机重复依次运行，每对两支并行，所有训练完成后再运行新测试。单支中断后可用下列 train 示例从最新完整轮次恢复。恢复续接模型和随机流，物理回合重启。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
python scripts/frozen_adaptation.py init
python scripts/frozen_adaptation.py prepare
python scripts/frozen_adaptation.py regression
python scripts/frozen_adaptation.py all
# 也可分步运行
python scripts/frozen_adaptation.py train --seed 2400001 --control predicted
python scripts/frozen_adaptation.py train
python scripts/frozen_adaptation.py test
python scripts/frozen_adaptation_results.py
```

成功要求原孔口合法且未插入交接、安全执行至第 255 步自然末帧、原 close_keypoints 和高度差小于 3 mm。沿用 Capture、联合对齐、SDF/SAPU、位姿进展及末帧成功奖励。XY 0.15 mm、|Z| 0.20 mm、旋转 0.25° 仅用于估计误差诊断。插入深度使用末帧孔沿判据中的最小边缘深度，另存高度差。动作饱和按任一分量绝对值至少 0.99 统计。跟踪误差先对每回合首帧之后的动作前状态求均值，再对回合等权平均。

源策略重跑旧四个 seed，GT 与在线预测均成功 4/4，均为 4 次物理交接。平均末帧最小边缘深度分别为 24.989 和 24.830 mm。预测首帧平均平移与旋转误差为 0.662 mm、1.209°，跟踪为 0.552 mm、0.913°。四条预测轨迹所有动作前观测均至少一项未达旧精度容差。旧回归没有成功数提升空间。

### 新增训练的实际预算

|适应种子|训练控制|实采|Actor 去重样本|Actor 含复用|Actor / Critic 步数|KL 停更轮数|reset 尝试 / 交接|成功 / 已结束|采集 / 更新秒|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|2400001|GT|41,224|27,336|57,476|242 / 2,808|8|240 / 217|124 / 153|3815 / 33|
|2400001|预测|41,386|34,991|93,176|406 / 2,856|6|223 / 201|122 / 137|4296 / 24|
|4400001|GT|41,287|27,244|76,687|334 / 2,844|6|251 / 217|126 / 153|3904 / 35|
|4400001|预测|41,268|28,829|65,792|287 / 2,844|7|239 / 205|124 / 141|4141 / 30|

四支在预算边界各有 64 个未结束回合。按表中行序，滑移分别为 29、14、27、17 次，第一组预测另有一次 illegal_prior 越过近裁面。两组预测分支中已结束回合的成功比例较高，但训练分布随策略变化，不能代替相同输入协议下的确定性测试。40 批共 165,165 个动作，Critic 使用全部样本，Actor 受原 KL 规则限制。全批和首次 minibatch 的 log-prob 重放最大误差分别为 4.77e-6、5.01e-6，均低于 0.001。每轮感知参数及 buffer 与源一致，感知 Adam 无状态，Actor、Critic 均有更新。

首次 2400001 GT 采集在第 31 轮更新前因批量重算的归一化旋转输入最大差 8.19e-5 停止，未保存这批动作或更新权重。日志和 reset 另存 gt/failed-replay，该次额外采集不计入上表，缺少精确动作计数。修正后按单状态形状从行为位姿和同帧状态重建并核对输入，用采集的 18 维输入重放 head，从原起点恢复 GT 支。已在跑的第一组预测分支沿用按 behavior_pose 批量重建的版本，未重启。该支十批均通过原全批与首次 minibatch 核对，事后另以归档逐帧、64 和 256 分块复算 18 维输入，预热后与存档相同。第二组两支均采用修正入口。独立汇总脚本还核对每步行为位姿参与的力臂、Plug 到 TCP 的映射、实发动作与下一帧历史、参考误差、物理子步和终止 bootstrap。

结果文件为根目录下的 training_rounds.csv、training_summary.csv、regression_episodes.csv、regression_summary.csv、test_episodes.csv 和 test_summary.csv。原始轨迹保存在 regression/{gt,predicted} 和 test 下各策略目录。训练及评估日志保留实际命令。

### 新测试集的确定性结果

每行均为固定的 16 次尝试，14 次合法交接。1971441 和 1971442 在所有方案上都因夹持稳定窗口检查失败而未交接。深度、参考量和预测误差以有动作的回合等权计算，包含提前结束的失败回合。第一列是训练来源，第二列是实际评估输入。

|策略|控制|成功 / 尝试|成功 / 交接|估计失效 / 滑移|末帧最小边缘深度 mm|首帧 mm / °|跟踪 mm / °|参考误差 mm / °|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|源第 30 轮|GT|14/16|14/14|0 / 0|24.971|真值|真值|0.096 / 0.026|
|源第 30 轮|预测|12/16|12/14|2 / 0|23.819|0.708 / 1.075|0.606 / 0.845|0.097 / 0.026|
|2400001 GT 续训|预测|12/16|12/14|0 / 2|23.811|0.709 / 1.075|0.634 / 1.097|0.085 / 0.027|
|2400001 预测适应|预测|12/16|12/14|1 / 1|24.054|0.709 / 1.075|0.556 / 0.863|0.097 / 0.028|
|4400001 GT 续训|预测|13/16|13/14|1 / 0|24.957|0.708 / 1.075|0.550 / 0.945|0.098 / 0.053|
|4400001 预测适应|预测|13/16|13/14|1 / 0|25.012|0.708 / 1.075|0.582 / 0.899|0.099 / 0.043|

下表列出交接后所有出现过失败的 seed 及动作数。其余 10 个合法 seed（1971430–1971433、1971435、1971438–1971440、1971443、1971445）六种条件全部成功。失跟均为在线更新后预测越过近裁面。六种条件均未出现过载、手部碰撞、超时或其他保护终止，Plug 和实发 TCP 动作饱和率、映射缩放率均为零。

|seed|源 GT|源预测|2400001 GT 续训|2400001 预测适应|4400001 GT 续训|4400001 预测适应|
|---|---|---|---|---|---|---|
|1971434|成功|失跟 97|滑移 72|滑移 40|成功|成功|
|1971436|成功|成功|滑移 229|成功|成功|成功|
|1971437|成功|失跟 186|成功|成功|失跟 170|失跟 139|
|1971444|成功|成功|成功|失跟 232|成功|成功|

按 seed 配对。1971435 和 1971437 的实际首帧与其他策略重置结果有微差，六种条件之间两两最大手内平移差 0.0024 mm、旋转差 0.0035°，Fixture 系 Plug 初始位置最大差 0.019 mm。其余合法 seed 的首帧 label_pose 与 label_T_F_TCP 逐项相同。以上是原孔口分布上的新 reset，不代表覆盖了更宽的抓姿分布。

源策略换在线预测后损失 2 个成功，均有明确的估计失跟记录。每个预测控制条件下，所有成功回合的首帧和最后一个动作前都至少一项估计误差超过旧门限。现有策略可以带着估计误差插入。相对源预测，预测适应两次分别净增 0 和 1 个成功，等预算 GT 续训也分别净增 0 和 1 个。两次配对成功率差均为零，第一组成功集合不同，第二组完全相同。未观察到稳定的预测适应额外收益。两次重复共享源权重和同一测试集，不能当作 32 个独立测试抓持。结果限于当前初始化、十轮预算与原孔口协议，不能推断估计误差无关、训练普遍无效或策略具有显式不确定性估计和通用六维纠偏能力。四支均停在第 40 轮，未变更默认部署权重。

## 在线预测越过触觉 CAD 近裁面的离线审计

`tracking-near-plane-audit-v1` 复查上一节 1971434、1971436、1971437、1971444 四个 seed 的 24 份归档。上表保留逐策略结果，四个 seed 此后均作开发回归用。根据源 manifest、checkpoint 和 evaluation.csv 核对轮次、来源、任务配置、感知权重及控制来源。只有源 GT 使用真值控制。各策略访问的状态不同，同 seed、同步号不能互换 GT。

在仓库根目录运行，依赖已有原孔口实验归档和原 CAD 资产。脚本启动 headless Kit 加载原 GPU 渲染依赖，不创建物理场景，无 reset、控制或训练。默认写入下列目录，拒绝覆盖。再次复现指定新的输出路径。

```bash
conda activate pose2insert
# 首次归档
python -u scripts/tracking_near_plane_audit.py
# 已有归档时复查，选用未占用的目录
python -u scripts/tracking_near_plane_audit.py --output /tmp/near-plane-replay
```

结果在 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/tracking-near-plane-audit-v1/`。见 `report.md`、`manifest.json`、逐帧和逐轴 CSV、`render_probes.npz`、每个失败观测的渲染与时序图。NPZ 中深度来自原 CAD 射线，历史观测未保存原始传感器深度和逐帧手指力。未改默认权重、物理规则、在线推理或合法性判据。

**直接终止原因。** 5 次均为 `illegal_update: indentation beyond near plane`。已执行 n 个动作，动作输入下标为 0 至 n−1。末动作结束后，观测 n 有同帧 GT 和完整非法 `pose_candidate`，`online_pose` 为 NaN，没有再执行动作。末次转移 terminated 为真、truncated 为假、bootstrap 为零。原动作前误差均值不含失效帧。源预测两例分别为 97 动作 / 98 帧（物理步 5810→5815）和 186 动作 / 187 帧（9425→9430）。

**同帧复检。** 固定各自失败帧的夹爪、参考深度、有效域和传感器变换。下表为原渲染右侧最小轴向余量，单位 µm。上一估计是拿到当前帧重新检查的结果。5 例 GT 和上一估计均合法，左侧均无越界。

|策略（续训列名指训练来源）|seed|n|GT|上一估计|新提案|越界像素数|
|---|---:|---:|---:|---:|---:|---:|
|源预测|1971434|97|357.665|7.192|−0.572|2|
|源预测|1971437|186|359.875|2.125|−1.919|2|
|2400001 预测适应|1971444|232|370.983|4.543|−1.247|1|
|4400001 GT 续训|1971437|170|362.459|1.191|−2.991|3|
|4400001 预测适应|1971437|139|346.363|0.869|−7.353|18|

两次源失跟均为右侧零基坐标（列、行）(116,52)、(117,52)。全图任一轴向深度小于 14.5 mm 就在标定范围检查前返回。5 例的 26 个越界像素均位于 valid 和实测 RGB 接触区，按后续公式独立复算也超过 0.5 mm 压入上限。未见相机在物体内部、NaN 或负无穷。相同 float32 网格和射线上独立双精度求交与原结果最大差 0.00263 µm，无证据支持无效边缘或求交舍入翻号。未独立验证整个光学模型。

**上游演变。** 复用归档首帧候选、因果触觉和本体历史，GT 只用于诊断。5 条失败轨迹自主重放的初选、状态和原因一致，最大平移分量差 0.0373 µm。每步输入归档上一已接受估计时，全部提案逐项复现，表中 residual 据此从冻结 head 取得。右侧余量分两步计算，先固定上一估计换到当前夹爪条件，再应用当帧更新。

|源 seed|最后 20 步右余量起点 µm|夹爪直接贡献 µm|位姿更新贡献 µm|末步需要 / 输出 Rx（°）|末步 Rx / Rz 余量贡献 µm|
|---|---:|---:|---:|---:|---:|
|1971434|136.07|+3.97|−140.61|+0.23461 / −0.00908|−6.75 / −1.11|
|1971437|99.03|−12.45|−88.50|+0.23648 / −0.00658|−4.89 / −0.52|

从观测 54、117 起，两例分别持续需要正 Rx，Decoder 仍向负 Rx 更新。1971437 的右余量在观测 117 一度回到 302.54 µm，至 174 单帧夹爪变化额外消耗 21.83 µm。末步真实 CAD 原点只移动 3.60、13.42 µm，开度改变 −0.60、−0.78 µm。真实手内运动与开度变化存在，不能把整个过程视为静止，也不能从余量分解排除其对观测的间接影响。

固定失败帧条件，对 TCP 平移和左乘旋转 Log 六轴的所有子集重渲染，按所有加入顺序的平均边际贡献分摊最小余量变化。首帧预测到提案的 Z 变化达 +2.44、+2.48 mm，对右余量仅贡献 +4.02、+3.86 µm。Rx 贡献 −423、−583 µm，Y 抵消 +158、+312 µm。这是端点几何分解。末步单独去掉 Rx 分量，几何余量变为 +6.17、+2.99 µm，未改变实际执行。成功的源预测 1971436 也有 253/254 次负 Rx，最小余量仍有 301.95 µm。负 Rx 频率不能单独判定会失跟。

**恢复边界。** 结果支持累计漂移消耗余量，最后的小更新触发越界。两例上一估计渲染的左接触均为空，观测仍有 2922、1707 个接触像素。尚不能确定失配如何影响 Decoder。上一估计虽在当前帧合法，但误差已达 2.736 mm / 1.366°、2.743 mm / 0.887°。建议下一步只在两个源失败 seed 各验证一次原权重闭环，每回合仅首次提案非法且上一估计当帧复检合法时保留一次，下一帧继续原跟踪，再失效即停。记录再次失效、保护和自然末帧 inserted。本轮未部署或测试该方案，不能把当帧可保留计为插入成功。

## 在线预测近裁面失跟的单次拒绝闭环验证

在 RTX 4090 D 上使用上一节同一份 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`，沿用 `source_predicted` 的原孔口在线预测评估。仅在显式指定 `--reject-near-once` 时启用。该开关限于冻结源策略的确定性预测评估，默认关闭。无训练或参数更新，四个模型均为 eval，每回合核对完整 state_dict 和冻结状态。保留原近裁面、标定范围、有效域、保护、奖励及 255 步自然末帧 inserted 判定。默认工作权重不变。

仅首次 `illegal_update: indentation beyond near plane` 且双侧可用、位姿有限、上一估计按当前帧夹爪与 reference/valid 重渲染合法时，拒绝本次新提案，沿用上一估计执行一次动作。Actor、Plug→TCP 和下一帧跟踪共用接受位姿。真实观测历史、上一实发动作、参考状态和时钟照常推进。拒绝机会在整个回合永久消耗。缺图、非法先验、其他非法原因或再次失效均按原规则停机。GT 和接触一致性不参与接受决策。

|开发 seed|历史动作数|本次动作数|拒绝次数|终止|末次边缘深度 mm|当时 inserted|自然末帧成功|
|---|---:|---:|---:|---|---:|---|---|
|1971434|97|182|0|illegal_prior，近裁面|22.351|是|否|
|1971437|186|187|1|illegal_update，近裁面|22.165|否|否|

**1971434 未触发。** 交接手内 GT 与历史相差 4.619 µm、0.00693°，Fixture 系 Plug 原点差 12.152 µm。前 97 个动作的预测平移最大差 1.887 mm，归一化实发 TCP 动作最大分量差 0.03288。观测 181 的右侧余量仅 +0.146 µm，开度减小 16.762 µm 后，同一位姿在观测 182 的余量为 −7.738 µm，GT 仍为 +369.561 µm。跟踪在生成新提案前已停止。多出的 85 个动作无法归因于拒绝。虽满足瞬时 inserted，未安全到达自然末帧。

**1971437 仅延后一个动作。** 交接、前 186 个动作的 RGB、预测、参考误差、Plug 和 TCP 动作以及首次非法提案与旧轨迹逐项相同。观测 186（物理步 1935）右侧上一估计余量 +2.125 µm，提案 −1.919 µm。复检保留的估计误差 2.743 mm / 0.887°，左侧渲染接触为 0 像素，实测为 1707。其双侧 Dice 为 0 / 0.111，原 mask cost 3.066，同帧 GT 为 1.017。执行一次后，观测 187（物理步 1940）上一估计仍合法（+1.766 µm），新提案再次越界（−1.426 µm），按规则终止。用实际接受位姿和历史重放这两帧，提案逐项一致。

两次尝试均合法交接，共 369 个动作，成功 0/2。唯一触发回合没有恢复跟踪或获得任务成功。未检验原成功回合是否无回归，也未验证新抓持泛化。未增加拒绝次数、修改 Rx 或实施重新检索。

归档在 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/tracking-reject-once-v1/`。保留 manifest.json、日志、完整 NPZ、evaluation.csv、reject_events.csv、post_reject.csv、terminal_windows.csv、paired_summary.csv、时序图和 report.md。NPZ 中 `pose_candidate/proposal_status` 为原提案和原因，`online_pose/pose_status` 为实际接受结果，`prior_recheck` 仅记录额外复检，`rejected/rejection_count/reject_at` 记录事件、累计次数和零基观测下标。未接受的终止帧无控制动作。

```bash
conda activate pose2insert
# 首次实验，check 只读源归档并在新目录写入清单，evaluate 锁定两次物理尝试，不允许重复启动
python -u scripts/tracking_reject_once.py check
python -u scripts/tracking_reject_once.py evaluate
# 已有本次归档时仅离线汇总
python -u scripts/tracking_reject_once.py report
```

## 原孔口在线跟踪失效后的离线重定位

`tracking-relocalization-offline-v1` 仅使用原有开发归档。源权重为 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`，四个模型冻结，前后逐张量核对。未采集、训练、执行控制或改变默认行为。上节的两次物理结果仍为 0/2。单拒 1971434 未触发，动作数从 97 到 182 的差异不能归给拒绝，瞬时 inserted 不满足自然末帧要求。单拒 1971437 实际保留了一次估计，前 186 个动作与源回合逐项相同，下一帧再失跟。

先写入清单，每条轨迹仅取 0、n−20、n−5、n−1、n。源预测 1971434、1971437 和单拒 1971434、1971437 的 n 分别为 97、186、182、187。源预测成功对照 1971436、1971444 的 n 均为 255。30 个归档位置中，两份 1971437 到观测 186 的传感器和原提案相同，选点 0 和 186 重合。窗口也有重叠，不能按独立抓持推断统计显著性。

**同帧方法。** 当前夹爪、双侧 RGB、原 observed、reference、valid、available、本体和上一实发动作均取自本条轨迹。按原时刻构造最多 30 帧的因果 Memory。两支共用原 2528 项 CAD 库的批量几何 Mask 检索和去重 Top-8。直接检索按原几何代价取最优粗候选。精化分支原样调用 two_passes，两轮累计合法、几何 Mask 终点排序，不用 RGB 重排。实际选择与递推锁定后才按 GT 评价。六个首帧均复现归档候选顺序和获选 ID。D_mm 为 1000 × hypot(平移误差 m, 0.0395 × 旋转测地误差 rad)。六轴有符号误差为 TCP 系估计减 GT 以及 Log(R估计 R真值ᵀ)，单位 mm、°。ADD 复用原 16,384 个 Plug 表面点。Oracle 每次取同一合法候选的完整位姿。

### 四个失跟观测

下表除右侧最小余量外均为 mm。上一估计在当前帧重渲染，单拒 1971434 的上一估计非法，保留其几何误差供诊断。直接 / 精化均为本帧实际评分选择。三列 Oracle 按 D_mm 事后选择。

|归档与观测|上一估计 D|首帧估计 D|全库 / 粗 / 末 Oracle D|直接 / 精化 D|直接 / 精化 ADD|直接 / 精化右余量 µm|
|---|---:|---:|---|---|---|---|
|源 1971434 · 97|2.894|0.857|0.562 / 0.562 / 0.548|1.500 / 1.476|0.650 / 0.630|290 / 293|
|源 1971437 · 186|2.810|0.858|0.390 / 0.390 / 0.401|0.771 / 0.758|0.207 / 0.214|340 / 337|
|单拒 1971434 · 182|2.112|0.789|0.411 / 0.558 / 0.530|0.839 / 0.841|0.234 / 0.171|349 / 339|
|单拒 1971437 · 187|2.809|0.871|0.399 / 0.399 / 0.412|0.785 / 1.059|0.212 / 0.386|339 / 330|

- 四处均能得到合法新估计。单拒 1971434 的 illegal_prior 没有 Decoder 提案也可从当前观测检索。三处 illegal_update 的上一估计左侧渲染均为空，直接检索后左 Dice 为 0.595、0.890、0.888。illegal_prior 不把非法返回的空掩码计为真实面积，重定位后左 Dice 为 0.921。四处 GT 自身几何代价分别为 0.817、1.017、0.478、1.018。匹配分数不能充当真值精度。
- 首帧估计在 30/30 处重渲染合法。24 个非首帧上，其 D 和 ADD 均小于原上一估计。四个失跟点的首帧 / 直接 / 精化平均 D 分别为 0.844 / 0.974 / 1.034，平均 ADD 为 0.759 / 0.326 / 0.350。两种指标关注的几何量不同，值得重新评估持续更新的必要性。本轮没有以固定首帧控制。
- 30 个位置每帧有 1822–1964 项全库合法候选。全库 D 最优进入 Top-8 共 12/30，四个失跟点为 3/4。全库、粗、末 Oracle 平均 D 为 0.462、0.543、0.523。实际直接与精化分别为 1.016、1.027，均未选中各自 D 最优项。失跟点尤其支持排序仍有损失，库覆盖和筛选也有局限。
- 240 个 Top-8 起点在 T0、T1、T2 各阶段均无非法。T0→T1、T1→T2、T0→T2 的 D 分别有 164、154、159 项下降。原直接赢家沿自身路径精化后 26/30 改善，重排后 23/30 改善、7/30 恶化。单拒 1971437 的观测 187 中，2259 号自身从 0.785 改善到 0.773，排序却改选 2435 号（1.059）。精化和重排需要分开判断。

### 固定观测序列上的递推和控制跳变

各轨迹在 n−20、n−5 分别从归档已接受估计、直接实选、精化实选起步，之后仅按原单次更新递推，任一非法立即停止，无拒绝、重检或 GT 注入。36 个分支窗口中，5 个原跟踪短窗复用相同起始位姿与因果输入的长窗后缀。首次计算在首个窗口写盘前因失败原因记录缺少函数导入中断，补齐导入后沿用原清单和已有结果，没有追加实验条件。

|轨迹|两个起点|原跟踪合法后续帧数|直接结束 D（长 / 短）|精化结束 D（长 / 短）|
|---|---|---|---|---|
|源 1971434|77、92|19/20、4/5|1.483 / 1.598|1.451 / 1.588|
|源 1971437|166、181|19/20、4/5|0.821 / 0.742|0.815 / 1.040|
|单拒 1971434|162、177|19/20、4/5|1.337 / 0.739|1.328 / 0.748|
|单拒 1971437|167、182|18/20、3/5|0.828 / 0.755|0.825 / 1.057|
|源 1971436|235、250|20/20、5/5|0.929 / 0.916|0.931 / 0.916|
|源 1971444|235、250|20/20、5/5|1.002 / 1.083|0.988 / 1.068|

两种重定位均走完各自 12/12 个窗口。单拒 1971437 的原跟踪在观测 186 就停止，未沿用归档拒绝。成功归档观测 255 本来无控制调用，按离线协议将这张真实图像计入估计器回放。失败后不补零。8 个失跟关联窗口按最后共同合法观测配对，直接比原跟踪降低 D 0.735–2.079 mm，精化降低 0.744–1.999 mm。

两支在失跟关联窗口各 100 次后续更新均为负 Rx（含重叠），各有 3/8 窗口结束 D 高于自身起点，4/8 右侧余量减小。单拒 1971434 从 162 起，直接检索后 20 次更新都需要正 Rx 却全部负向，累计 −0.081°，右余量减少 12.46 µm，D 从 1.290 增至 1.337。仍有漂移迹象，20 步内未再次越界。负 Rx 本身不等于失效。

成功对照 1971444 在 235 的原已接受估计 D 为 1.168，直接 / 精化为 1.221 / 1.207，当帧反而恶化。24 个有已接受命令的观测上重算原控制并核对实发。失跟轨迹非首帧有原命令的 12 处，相对同帧原命令，直接 / 精化的 TCP 目标位置变化为 23.0–108.9 / 23.8–108.3 µm，角度变化均不超过 0.0071°。六个末观测无原动作，只记录可算的反事实与上一实发命令的跨时刻差异。以上命令未执行，真实后续观测来自原策略，不能推断恢复成功或无回归。

**下一步值得验证一次故障时直接检索。** 仅在这两个开发 seed 首次近裁面 illegal_prior 或 illegal_update 时，尝试一次原几何 Top-8 直接检索。无合法项或再失效仍停机。保留原保护，观察动作跳变、再失效及自然末帧 inserted。两轮精化没有一致增益。本轮未实施此闭环方案。

### 归档与复现

输出目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/tracking-relocalization-offline-v1/`。manifest.json 和 frames.csv 固定来源与索引。逐帧 NPZ 保存全库代价、Top-8 路径和窗口输出。coverage.csv、candidates.csv、same_frame.csv、commands.csv、sequence.csv、windows.csv 和 report.md 分别提供筛选、候选、同帧、反事实、逐帧和逐窗口结果及图。仅加载原资产和离线渲染环境，无物理场景。

```bash
conda activate pose2insert
# 首次归档才运行 plan，estimate 按已锁定帧计算并跳过已保存项
python -u scripts/tracking_relocalization.py plan
python -u scripts/tracking_relocalization.py estimate
# 已有完整估计归档只需离线评价
python -u scripts/tracking_relocalization.py report
```

## 原孔口近裁面失跟后的单次直接重定位闭环

本轮使用 `tracking-relocalization-once-v1`，在同一 RTX 4090 D 上先运行关闭组，再用独立进程按相同顺序运行开启组。固定清单为 1971434、1971437、1971436、1971444，每组各一次。四个 seed 都是开发回归。两组均加载适应实验锁定的 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`，Encoder、Decoder、18D Actor、Critic 处于 eval，关闭梯度，每回合核对四份 state_dict。沿用原孔口交接、在线预测、Plug-centric 动作、bounded-reference、OSC、保护、奖励和 255 步自然末帧 inserted。旧位姿精度门限不参与成功判断。无训练或默认权重变更。

**触发与选择。** `--relocalize-near-once` 默认关闭，仅允许指定源权重的确定性预测评估，与 `--reject-near-once` 互斥。首帧仍由原几何检索、两轮精化和排序初始化。后续仅在未终止且原跟踪因近裁面 illegal_prior 或 illegal_update 即将停止时检查。双侧观测可用且有有效接触证据时，用当前 Mask、夹爪和标定调用原 2528 项 CAD 库 retrieve_top8，按原几何代价选合法有限分数最小的粗候选，转换到实际 float32 后同帧复检。没有新提案的非法先验也可触发。发起即消耗整回合唯一机会，无可用项、复检失败或再失跟均按原规则停机。不拒绝后沿用旧估计，不对检索结果额外精化。接受位姿用于当帧 Actor、Plug→TCP 和下一帧原跟踪。保留真实历史、缓存、首帧数据和控制时钟。GT 仅用于物理任务和事后诊断。

**复现与归档。** 在项目根目录、pose2insert 环境运行。依赖原源权重、冻结适应 manifest、原预测与单拒轨迹、离线直接检索结果以及既有 16,384 点 CAD 采样。check 复用两张历史失败帧，核对 2283、2259 两个原评分赢家和失败分支，验证通过后新建独占目录并锁定清单。evaluate 在每次 reset 前将 EVAL_ATTEMPT 刷入日志，续接时跳过已开始的条目，包括 reset 失败和中断。已完成的归档只需 report，不再运行物理评估。

```bash
conda activate pose2insert
python -u scripts/tracking_relocalize_once.py check
python -u scripts/tracking_relocalize_once.py evaluate
python -u scripts/tracking_relocalize_once.py report
```

输出目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/tracking-relocalization-once-v1/`。manifest.json 保存配置与顺序，off/ 和 on/ 下分批保存 evaluation.log、evaluation.csv 及完整 NPZ。pose_candidate、proposal_status 保留原提案与状态，online_pose、pose_status 记录实际接受结果，relocalization 独立记录事件。根目录 evaluation.csv、paired_summary.csv、events.csv、relocalization_metrics.csv 和触发回合时序图给出逐回合、配对、检索、控制跳变和同帧渲染诊断。非法渲染的接触面积和 Dice 留空。终止观测没有后续执行动作。

### 同轮配对结果

|开发 seed|关闭组动作数与终止|开启组动作数与终止|触发观测及原状态|检索 ID / 全库合法数|接受后实发动作|
|---|---|---|---|---:|---:|
|1971434|182，先验非法|255，成功|182，illegal_prior|2283 / 1912|73|
|1971437|186，更新非法|255，成功|186，illegal_update|2259 / 1880|69|
|1971436|255，成功|255，成功|未触发|—|—|
|1971444|255，成功|255，成功|未触发|—|—|

两支各 4 次尝试、4 次合法交接，关闭组成功 2/4，开启组 4/4，以合法交接为分母结果相同。两次触发均复检合法，触发后正式成功 2/2，未再失跟，无滑移、过载或碰撞保护。没有中断、重试或补样。开启组四次最小边缘末深度按表序为 24.562、24.455、24.488、24.529 mm。

逐 seed 核对交接时手内位姿、Fixture 系 Plug 位姿及开度，差值均为零。以交接为相对时钟原点，前 182、186、255、255 个动作的预测、参考、Plug 命令和实发 TCP 动作分别逐项相同，RGB、GT 和原提案还核对到各自公共前缀的末观测。两对失跟均在相同观测得到相同原失效，首次分化是开启组在该处接受新估计并发出动作。1971436 与 1971444 全程未触发，未观察到回归，不能据此推断触发后安全。绝对物理步随同进程前序回合长度变化。重放触发帧至最后一次跟踪时的原提案，最大分量差为零。逐动作核对实际 Actor 输入、参考、上一实发动作、力臂、执行映射和物理步数。

1971434 关闭组停机时瞬时 inserted 为真，未到自然末帧，仍计失败。它和更早源预测的 97 步失跟有 reset 差异，本次比较以同轮关闭组 182 步为准。1971437 过去单次拒绝只多执行一次动作，本次直接检索后完整执行了 69 次。动作数从触发帧发出的动作算起。两次静态检索期间物理步分别保持 960 和 2300，用时 616.4 和 630.4 ms，含复检的恢复路径为 618.4 和 632.8 ms，计入同帧推理。这远超 48 Hz 的约 20.8 ms 周期，未验证硬件实时运行。

|开发 seed|原始越界对象及右余量 µm|接受后左 / 右余量 µm|几何代价|左 / 右 Dice|上一估计 → 接受 → 观测 254 的 D_mm|对应 ADD mm|
|---|---|---:|---:|---:|---|---|
|1971434|先验 −7.738，无提案|323.8 / 348.9|0.478|0.921 / 0.653|2.112 → 0.839 → 1.034|1.867 → 0.234 → 0.531|
|1971437|新提案 −1.919|321.1 / 339.7|1.004|0.890 / 0.257|2.810 → 0.771 → 0.639|2.799 → 0.207 → 0.339|

1971437 的上一估计当帧仍有 +2.125 µm 右余量，左侧渲染接触从 0 恢复到 1429 像素，实测 1707。重定位帧相对上一实发 TCP 目标的跨时刻平移 / 旋转变化分别为 114.2 µm / 0.00759° 和 108.0 µm / 0.00809°，包含物理运动和参考变化。观测 254 是最后一个动作前状态，两例此时旋转估计误差仍有 1.179°、0.577°，左 Dice 降至 0.282、0.349，ADD 均比接受当帧增大。

**结论。** 两个复现失跟的开发回合均恢复了有效控制并完成正式任务。证据支持在该仿真条件下容忍一次跟踪故障。估计偏差和接触失配仍存在，累计漂移机制未被修正。四个已知 seed 不能证明新抓持泛化或普遍安全性，保持默认关闭。

## 原孔口持续位姿更新的必要性

`tracking-necessity-ablation-v1` 用 16 个新 reset seed 配对比较三种确定性预测控制。按 joint-ppo 下已有 manifest.json、resets.json、episodes.csv 和 evaluation.csv 中的 seed 记录排重，共查 180 份小型文件。从 1972000 递增取满 16 个，无需跳号。首次 reset 前固定 1972000–1972015 和全部 48 项。每组独立进程，按表序串行、组内同序，无附加物理检查。复用上节 4090 D、源 round_30、冻结检查、原孔口交接、同步推理、18D Actor、Plug→TCP、物理保护、奖励和第 255 步自然末帧 inserted 协议。没有训练，旧精度门限不参与任务或恢复判断。

三组均用真实首帧触觉进行原 2528 项 CAD 几何 Top-8 检索、两轮 Decoder 精化和几何排序。此后仍按实际触觉、本体和上一实发 TCP 动作维护因果 Memory。tracking 每帧按原规则更新，失跟即停。tracking_relocalize 仅增加上节的单次直接检索。hold_relocalize 每帧用当前夹爪、reference 与 valid 复检最近定位的 Plug 相对 TCP 变换，合法时沿用它，跳过后续 Decoder，不固定世界位姿、参考或 Actor 动作。后两组使用相同的近裁面恢复函数和一次尝试预算，成功后分别继续更新或保持新结果。默认推理与工作权重不变。

### 实验入口与归档

```bash
conda activate pose2insert
# 仅首次创建清单与执行其未开始的条目
python -u scripts/tracking_necessity.py check
python -u scripts/tracking_necessity.py evaluate
# 已完成归档只运行此离线汇总
python -u scripts/tracking_necessity.py report
```

目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/tracking-necessity-ablation-v1/`。原评估入口新增 `--pose-update-mode tracking` 或 `--pose-update-mode hold`，仅限冻结源策略预测评估。hold 必须同时指定 `--relocalize-near-once`。原训练与默认跟踪入口无需新参数。

manifest.json 固定源权重、任务配置、清单与顺序。三组子目录保留 reset 前的 EVAL_ATTEMPT、完整日志与原始 NPZ。pose_source 指实际接受来源，decoder_calls 记录调用次数，未调用的保持帧 pose_candidate 留空，原状态与接受状态分开保存。evaluation.csv、paired.csv、summary.csv 分别记录逐回合、同 seed 对照和条件汇总。frames.csv 包含逐帧误差、相对首帧的 GT 运动、相对最近定位的估计变化、双侧渲染余量与接触、推理耗时。events.csv、failure_and_recovery.csv 仅在触发或失跟时有事件行。ADD_mm.png 和 margin.png 分 seed 展示实际轨迹。动作分化后，同下标只表示各自回合进度。

### 16 个新初态的任务结果

|条件|正式成功 / 尝试|成功 / 合法交接|reset 失败|重定位尝试 / 接受|实际动作|首帧后 Decoder 调用|
|---|---:|---:|---:|---:|---:|---:|
|tracking|14/16|14/14|2|禁用|3570|3556|
|tracking_relocalize|14/16|14/14|2|0 / 0|3570|3556|
|hold_relocalize|14/16|14/14|2|0 / 0|3570|0|

三组共有 48 个尝试记录，未重试、补样或中断。每组另有 28 次首帧 Decoder 调用。成功均为安全执行至 255 步且末帧 inserted。三组估计非法、滑移、碰撞、过载和到时未插入均为 0。未触发恢复，触发后成功数与再失跟数均为零，条件成功率与恢复耗时无分母。

|seed|tracking|tracking_relocalize|hold_relocalize|
|---|---|---|---|
|1972000|成功|成功|成功|
|1972001|成功|成功|成功|
|1972002|首帧交接失败|首帧交接失败|首帧交接失败|
|1972003|成功|成功|成功|
|1972004|成功|成功|成功|
|1972005|夹持稳定窗口失败|夹持稳定窗口失败|夹持稳定窗口失败|
|1972006|成功|成功|成功|
|1972007|成功|成功|成功|
|1972008|成功|成功|成功|
|1972009|成功|成功|成功|
|1972010|成功|成功|成功|
|1972011|成功|成功|成功|
|1972012|成功|成功|成功|
|1972013|成功|成功|成功|
|1972014|成功|成功|成功|
|1972015|成功|成功|成功|

以 seed 配对，tracking_relocalize 分别对 tracking、hold_relocalize 均为新增 0、丢失 0、相同 16（同成功 14、同失败 2）。1972002 在策略执行前未通过原孔口验收，1972005 未通过夹持稳定窗口。两者都没有动作前有效估计，保留在尝试分母，不给误差补零。

### 估计随时间的变化

14 个合法 seed 在三组间的交接手内位姿、装配初态、实测开度、首帧 Top-8 ID 顺序、选中 ID 和初始估计均一致。两组逐帧跟踪在整个公共前缀内的 RGB、原提案、接受位姿、参考、动作和实发 TCP 命令无分化。保持组与 tracking_relocalize 的首次 Plug 和 TCP 动作分化均在观测 1（第二个动作）。其后各自用本回合同帧 GT 评价，不能将不同闭环的差异当作同一物理状态下的估计器误差差。

下表先对各回合的有效动作前帧汇总，再对 14 个 seed 等权。每组 3570 帧，最后一帧指观测 254。D_mm 沿用 39.5 mm 特征长度，ADD 使用同一 16,384 点 Plug CAD 采样。

|条件与时刻|平移 mm|旋转 °|D_mm|ADD mm|左 / 右近裁余量 µm|左 / 右 Dice|几何代价|
|---|---:|---:|---:|---:|---|---|---:|
|三组首帧|0.722|1.301|1.162|0.419|339 / 316|0.600 / 0.600|0.913|
|两组逐帧跟踪，各自全程|0.597|1.050|0.949|0.368|340 / 328|0.613 / 0.619|0.878|
|保持，全程|0.646|1.219|1.072|0.400|339 / 316|0.634 / 0.618|0.853|
|两组逐帧跟踪，各自最后动作前|0.910|1.410|1.340|0.501|324 / 330|0.515 / 0.581|1.036|
|保持，最后动作前|0.395|1.041|0.832|0.314|343 / 319|0.507 / 0.714|0.890|

逐帧跟踪的全程平均 ADD 在 10/14 个 seed 上更小，例外为 1972000、1972001、1972006、1972010。最后动作前则是保持组在 11/14 个 seed 上 ADD 更小，例外为 1972004、1972008、1972011。末帧最小边缘深度均值为逐帧跟踪 24.757 mm、保持 24.847 mm。两组逐帧跟踪与保持在整个有效轨迹中的双侧最小余量分别为 206.2、160.8 µm。每帧推理耗时（含初始化，扣除采集）依次为 24.83、24.82、21.15 ms，未检验硬件实时性。

最后动作前，逐帧跟踪组的 GT 手内位姿较首帧变化均值为 0.483 mm / 0.731°，估计变化为 0.919 mm / 1.224°。保持组 GT 变化为 0.524 mm / 0.803°，估计变化为零。真实手内位姿确有变化，保持组的末段误差降低也可能包含真实运动与原始估计偏差的抵消。不能把运动幅值差直接解释为噪声或据此断言逐帧更新始终有害。

**判断。** 新 seed 未复现近裁面失跟，无法评价触发后的恢复增益，先前 4 个开发回合的收益不能外推。相同恢复规则下，持续更新有部分全程精度收益，未显示正式插入成功数上的净收益。14 个合法初态已全部成功，指标区分力有限，结果不证明统计等效。保持仍使用首帧触觉、Decoder 和当前传感器复检，两组均维护因果 Memory。本轮没有直接操纵历史，缺少将任务失败归因于历史表征的依据，不能推出触觉、历史或整个 Decoder 可以移除。

## 原孔口固定抓姿先验与触觉首帧定位

`fixed-grasp-prior-ablation-v1` 复用上一节的 16 个 seed，检验每回合触觉定位的任务价值。先标定、锁定，再在 RTX 4090 D 上依次执行 fixed_prior 和 tactile_initial_hold。每组按 1972000–1972015 递增，独立进程、每项一次，reset 前写入 EVAL_ATTEMPT。这里是 16 个配对初态的复用实验，不是新测试集。

### 训练数据标定与运行配置

只读 `tactile-near-hole-frozen-perception-v1/2400001/gt/action_round_31.npz` 至 `action_round_40.npz`。按 fast_parallel 的 `slot_seed_action_physics` 第三列等于 0 定位首动作前观测，核对 GT 来源、合法交接和状态。十轮分别贡献 65、3、0、46、16、4、3、37、33、10 条。按独立 reset seed 去重后共 217 个，等权使用同帧 `label_pose`，即 Plug CAD 原点相对 TCP 的真实变换。未用评估数据标定或选参。

平移取算术平均，旋转迭代求 SO(3) 内在均值。锁定的 xyz（m）与 wxyz 为

```text
-0.000442741597543389   0.000000789557514693   0.05628186404224365
 0.000099752839552971   0.9999903407936928    -0.000067515093942530   0.004393610178139771
```

训练抓姿相对均值的总体标准差为 XYZ 0.12976 / 0.06650 / 0.10385 mm，RxRyRz 0.08837 / 0.15002 / 0.11144°，旋转向量取 TCP 系 Log(Rgt Rcalᵀ)。下表是标定集内误差。ADD 始终使用与上一节相同的 16,384 个完整 Plug CAD 表面点，按同名点距离求均值。

|217 个训练抓持|均值|中位数|P90|P95|最大|
|---|---:|---:|---:|---:|---:|
|平移 mm|0.16142|0.15620|0.24922|0.30507|0.48875|
|旋转 °|0.18052|0.14839|0.30671|0.38004|0.59539|
|ADD mm|0.12412|0.12434|0.19262|0.21543|0.28506|

唯一权重为 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`，SHA-256 为 `a7f7d8fdeb9f272efbfcbe5cb6e5e78ecc6cfe32c0f503992d9228307a84a158`。沿用原孔口未插入交接、确定性 task-relative-18、Plug-centric、bounded-reference、PGS 32/16、原 OSC、奖励及全部物理保护。每次尝试后对照源文件检查四个网络参数和 buffer。只认安全到第 255 步自然末帧的 inserted。旧估计门限不参与判定。无训练、拒绝、重定位或部署默认值变更。

- A 组 fixed_prior 使用 `--control-pose-source fixed_prior --pose-update-mode fixed_prior`。每帧用当前传感器条件复检同一训练常量，不检索、不调用 Decoder。
- B 组 tactile_initial_hold 使用 `--control-pose-source predicted --pose-update-mode tactile_initial_hold`。首帧沿用 2528 项几何 Top-8、两轮 Decoder 与原几何排序。后续仅复检并保持该回合首帧手内变换。旧 hold 入口仍要求重定位开关。
- 两组都采集 RGB 并维护因果特征缓存，缺图及位姿非法仍会终止。A 的 Memory 不参与位姿或动作计算。两组均使用当前 TCP、参考误差和上一实发 TCP 动作。同一接受位姿用于 Actor 和力臂映射。耗时包含当前观测预处理、Encoder 缓存、合法性检查及策略推理，按 forward_ms 减 sense_ms 统计，不代表去掉硬件后的延迟。

### 复现与归档

```bash
conda activate pose2insert
# 仅首次在空实验目录位置执行前三步
python -u scripts/fixed_grasp_prior.py calibrate
python -u scripts/fixed_grasp_prior.py check
python -u scripts/fixed_grasp_prior.py evaluate
# 已完成的归档只运行离线汇总
python -u scripts/fixed_grasp_prior.py report
```

归档根为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/fixed-grasp-prior-ablation-v1/`。training.csv 记录各首帧出处、手内变换和误差，calibration.json 保存先验、十份 NPZ、reset 清单及 CAD 点文件的哈希，锁定文件 SHA-256 为 `c6ca76903292189d16eec433e0c668ad552949d341a005dbafaf58dedb9f2eec`。manifest.json 保存源配置、检查结果和运行清单。各组目录保留完整命令、日志、原始 NPZ 和逐回合 CSV。根目录 evaluation.csv、frames.csv、paired.csv、same_frame.csv、summary.csv 分别给出回合、动作、配对、同帧对照和按 seed 等权的汇总。

### 配对任务结果

**固定抓姿先验完成了与触觉首帧定位相同的 14 个插入回合。** 32/32 次尝试用完，无重试、补样或中断。1972002 在原孔口首帧交接检查失败，1972005 在抓持稳定窗口失败，两组一致，均未发出策略动作。两组均无估计非法、滑移、碰撞、过载、到时未插入或其他终止。以下统计只在有效配对中计算连续量，先按回合汇总，再对 14 个 seed 等权。

|条件|成功/全部|成功/合法交接|reset 失败|动作数|首帧 / 后续 Decoder 调用|首次 inserted 后保持至结束|
|---|---:|---:|---:|---:|---:|---:|
|A 固定先验|14/16|14/14|2|3570|0 / 0|14/14|
|B 触觉首帧|14/16|14/14|2|3570|28 / 0|14/14|

14 对合法交接的真实手内变换、Fixture 系 Plug 位姿和夹爪开度均逐项相同。14 对的 Plug 命令和实发 TCP 动作均从第 1 个动作分化。各自使用本回合真实轨迹分析。归档复核了固定值、Decoder 次数、18D 输入、确定性输出、力臂映射、下一帧 previous_action、物理步与终止语义。重算 18D 输入最大绝对差 3.53×10⁻⁵。离线初始化检查与旧路径同一候选，重复前向最大分量差 4.66×10⁻¹⁰。

下表每格按 **A / B**。首次 inserted 为动作结束时首次达标的动作序号，从 1 开始。其后每个动作末均保持，不推断物理子步之间的状态。XY 是真实末帧横向误差，Z 为有符号轴向误差，R 为旋转测地误差，深度沿用最小边缘深度。合力与法向和分别取该回合 Plug–Socket 合力模和接触法向载荷总和的峰值。

|seed|正式结果|首次 inserted|XY mm|Z mm|R °|深度 mm|合力 N|法向和 N|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|1972000|两组成功|164/160|0.685/0.670|0.591/0.567|2.104/1.886|24.722/24.749|0.611/0.274|0.581/0.229|
|1972001|两组成功|165/160|0.696/0.567|0.552/0.427|1.393/1.068|24.795/24.941|1.284/0.276|1.227/0.237|
|1972002|两组 reset 失败|—|—|—|—|—|—|—|
|1972003|两组成功|163/164|0.657/0.639|0.726/0.721|2.260/2.314|24.584/24.584|0.313/0.263|0.292/0.222|
|1972004|两组成功|163/167|0.577/0.593|0.265/0.241|1.142/1.056|25.071/25.100|0.872/1.093|0.821/1.007|
|1972005|两组 reset 失败|—|—|—|—|—|—|—|
|1972006|两组成功|199/167|0.569/0.566|0.916/0.415|1.607/1.319|24.436/24.949|1.022/1.008|0.938/0.928|
|1972007|两组成功|160/162|0.573/0.576|0.203/0.342|1.394/1.395|25.132/24.989|0.356/0.245|0.320/0.212|
|1972008|两组成功|162/161|0.626/0.574|0.360/0.436|1.556/1.045|24.972/24.905|0.788/0.239|0.731/0.195|
|1972009|两组成功|162/164|0.656/0.624|0.628/0.684|1.792/1.686|24.705/24.650|0.389/0.215|0.316/0.159|
|1972010|两组成功|162/159|0.592/0.581|0.423/0.410|0.929/0.839|24.926/24.939|0.300/0.242|0.246/0.182|
|1972011|两组成功|159/161|0.562/0.579|0.160/0.354|0.592/0.680|25.201/25.003|0.368/0.248|0.341/0.198|
|1972012|两组成功|162/163|0.645/0.585|0.642/0.728|2.214/2.056|24.680/24.595|0.277/0.288|0.253/0.230|
|1972013|两组成功|160/159|0.574/0.519|0.209/0.308|1.129/0.952|25.141/25.042|0.960/0.456|0.884/0.416|
|1972014|两组成功|161/162|0.649/0.590|0.399/0.551|1.828/1.942|24.938/24.781|0.360/0.335|0.326/0.243|
|1972015|两组成功|162/164|0.582/0.544|0.547/0.705|1.584/1.698|24.789/24.623|0.235/0.297|0.180/0.267|

|任务量，回合均值|A 固定先验|B 触觉首帧|B 更低 / 持平 / 更高|
|---|---:|---:|---:|
|末帧 XY mm|0.618|0.586|11 / 0 / 3|
|末帧绝对轴向误差 mm|0.473|0.492|6 / 0 / 8|
|末帧旋转 °|1.537|1.424|9 / 0 / 5|
|末帧深度 mm|24.864|24.847|8 / 0 / 6|
|首次 inserted 步|164.57|162.36|6 / 0 / 8|
|合力峰值 N|0.581|0.391|11 / 0 / 3|
|法向和峰值 N|0.533|0.338|12 / 0 / 2|
|首帧推理 ms|25.63|709.83|0 / 0 / 14|
|后续推理 ms/动作|18.55|18.48|8 / 0 / 6|
|含首帧推理 ms/动作|18.58|21.19|0 / 0 / 14|

B 的横向和旋转末态均值较小，轴向误差略大、深度略小。两组首次 inserted 的中位数均为第 162 步。B 平均早 2.21 步，但 1972006 单对就提前 32 步，超过全部 14 对净提前的 31 步。B 只在 6 对中更早，首帧计算开销也更高，没有稳定加速的证据。载荷变化更一致，B 相对 A 的合力与法向和峰值配对差中位数为 −0.085 N、−0.096 N。1972001 降幅较大，1972004 和 1972015 两种峰值反而上升。

### 同帧定位误差和实际手内运动

对每个 B 组合法交接的同一真实首帧，用该帧自己的 GT 分别评价锁定先验和实际触觉估计。固定值取送入 Actor 的 float32 精度。平移、旋转、ADD 三项上 B 都是 **改善 0、持平 0、恶化 14**。不需要借用 A 的 GT。same_frame.csv 保留同帧原值与差值，contrasts.csv 给出同帧和闭环配对的差值汇总。

|seed，A / B|首帧平移 mm|首帧旋转 °|首帧 ADD mm|全程 ADD mm|最后动作前 ADD mm|首次插入后丢失次数|
|---|---:|---:|---:|---:|---:|---:|
|1972000|0.149/0.588|0.186/1.560|0.113/0.325|0.170/0.316|0.196/0.324|0/0|
|1972001|0.048/0.652|0.111/1.629|0.043/0.323|0.113/0.293|0.085/0.286|0/0|
|1972003|0.205/0.786|0.143/1.188|0.176/0.510|0.216/0.453|0.316/0.355|0/0|
|1972004|0.248/1.104|0.291/1.852|0.171/0.523|0.170/0.721|0.138/0.563|0/0|
|1972006|0.103/0.285|0.227/1.159|0.068/0.313|0.164/0.304|0.161/0.214|0/0|
|1972007|0.203/0.573|0.129/0.812|0.193/0.245|0.196/0.227|0.212/0.123|0/0|
|1972008|0.134/0.789|0.164/1.179|0.091/0.500|0.113/0.441|0.218/0.325|0/0|
|1972009|0.136/0.776|0.118/1.226|0.105/0.468|0.139/0.403|0.238/0.298|0/0|
|1972010|0.141/0.625|0.111/1.616|0.132/0.339|0.146/0.320|0.174/0.307|0/0|
|1972011|0.272/0.886|0.330/1.225|0.187/0.445|0.165/0.403|0.171/0.332|0/0|
|1972012|0.186/0.757|0.134/1.194|0.148/0.475|0.180/0.428|0.234/0.329|0/0|
|1972013|0.229/0.751|0.127/1.194|0.205/0.440|0.204/0.418|0.222/0.315|0/0|
|1972014|0.166/0.766|0.172/1.164|0.121/0.482|0.133/0.435|0.194/0.286|0/0|
|1972015|0.173/0.773|0.105/1.214|0.149/0.478|0.169/0.440|0.259/0.342|0/0|

|手内估计误差，A / B|平移 mm|旋转 °|ADD mm|
|---|---:|---:|---:|
|交接首帧|0.171 / 0.722|0.168 / 1.301|0.136 / 0.419|
|全程动作前平均|0.244 / 0.646|0.294 / 1.219|0.163 / 0.400|
|最后动作前|0.372 / 0.395|0.512 / 1.041|0.201 / 0.314|

两组手内估计均保持不变。对各自首帧 GT，真实手内变换在动作前的平均变化为 A 0.139 mm / 0.246°、B 0.207 mm / 0.346°，回合内峰值的均值为 A 0.403 mm / 0.664°、B 0.587 mm / 0.904°。第 255 步执行后的真实变换相对交接变化为 A 0.294 mm / 0.477°、B 0.527 mm / 0.806°。B 末段估计误差下降时并没有新的定位更新。全程 ADD 在所有配对中 A 较小，最后动作前有 13 对 A 较小，例外为 1972007。

**结论。** 这批重复抓持条件下，训练标定先验已经足以支持现有策略完成全部合法插入。每回合触觉定位未增加正式成功数，也未提高首帧位姿精度。触觉组出现部分末态几何和载荷收益，但因两组从首个动作起就访问不同状态，不能解释为更准确的估计带来了改善。相同成功数不证明统计等效。只有 14 个合法初态且两组均达到成功数上限，当前任务不足以证明逐回合触觉定位是必要条件，也未检验更分散的抓持、显著滑移或移除传感器的效果。本轮到此停止。

## 原孔口抓姿 X 偏移泛化

`grasp-x-generalization-v1` 检查抓取前增加 TCP X 放置偏差时，每回合定位能否提高安全到达第 255 步且末帧 inserted 的成功数。复用上节 RTX 4090 D、原孔口源 round_30、冻结确定性 18D Actor、Plug-centric、bounded-reference、PGS 32/16、OSC、奖励和全部保护。每次尝试后核对四个网络参数与 buffer，无训练、重定位、拒绝更新或部署变更。

### 固定条件与复现

首次 reset 前，用 189 份历史 manifest、reset、episode 与评估记录查重，从 1973000 递增取 8 个新基础 seed，锁定 1973000–1973007。按 ΔX 为 0、−1、+1 mm 的顺序，每档依次跑 A、B、C，每组 8 个 seed 递增，各组独立进程串行。固定 72 项，每次 reset 前记 EVAL_ATTEMPT。基础 seed 是配对单位。

- A fixed_prior 直接读取上一节已锁定的 217 抓持先验，校验 calibration.json 的 SHA-256，三个偏移使用相同常量，不做触觉定位。
- B tactile_initial_hold 仅首帧用真实触觉做原几何 Top-8、两轮 Decoder 和几何排序，之后保持实选位姿。
- C gt_initial_hold 仅交接首帧复制一次真实手内变换，后续控制不读取新的 GT。该组衡量准确初值的作用，不提供持续跟踪真值。

三组保持的是手内变换。每帧在真实夹爪、有效域及参考条件下复检，Actor 和 Plug→TCP 力臂共用接受位姿。新参数 `--grasp-x-offset-mm` 仅用于上述冻结评估。在 AssemblyEnv.reset 中按原顺序采样 X、Z 和局部 Ry，X 在 ±0.09 mm 基础上加 ΔX，Y 保持 0，Z 保持 7±0.18 mm，Ry 保持 ±0.08°。grasp_00015.demonstrate 在闭合前放置物体，绕 CAD 抓持点施加局部旋转。沿用物理闭合、预载、稳定窗口与快速 IK 交接。离线复核三个偏移后 RNG 产生的孔口 XY 和旋转向量逐项相同，并核对实际交接记录。每轴 XY 仍在 ±0.5 mm，旋转向量各分量 ±1°，目标间隙 1 mm。

```bash
conda activate pose2insert
# 仅首次锁定和执行未开始的清单条目
python -u scripts/grasp_x_generalization.py check
python -u scripts/grasp_x_generalization.py evaluate
# 归档完成后只用离线汇总
python -u scripts/grasp_x_generalization.py report
```

目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-generalization-v1/`。manifest.json 和 manifest.sha256 锁定来源、采样、配置和顺序。zero、minus、plus 下按条件独立保留日志、逐次结果和 NPZ。根目录 evaluation.csv 包含逐回合实际抓姿、开度、左右载荷、孔口初态、失败原因与任务指标。frames.csv 记录动作前误差和动作后结果。paired.csv 为同档两两配对，same_frame.csv 保存 B 首帧各阶段实选 ID、位姿及误差，summary.csv 和 localization_summary.csv 分别按条件和定位阶段汇总。

### 表一　物理交接与扰动保留

72/72 次尝试已执行。每档三组交接集合相同。以 B 组每个合法 seed 一票描述抓姿，位置单位 mm，绝对位置列为均值 ± 总体标准差。参考点为手内 CAD 原点加上手内旋转作用于 (0,0,39.5 mm)。稳定指闭合后、快速 IK 前，交接指首个策略观测。变化列对同 seed 的零偏移作差再平均，负向仅使用有配对的 5 个 seed。

|预设 ΔX|各组交接|稳定点 X|交接点 X|交接 CAD 原点 X|稳定点 ΔX|交接点 ΔX|CAD 原点 ΔX|
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|6/8|−0.105 ± 0.056|−0.104 ± 0.056|−0.431 ± 0.106|0|0|0|
|−1|5/8|−1.104 ± 0.057|−1.103 ± 0.057|−1.398 ± 0.066|−1.007|−1.007|−0.998|
|+1|6/8|+0.893 ± 0.058|+0.893 ± 0.058|+0.551 ± 0.136|+0.997|+0.997|+0.982|

实际交接点的变化保留了预设方向，负向为 −1.018 至 −1.004 mm，正向为 +0.984 至 +1.001 mm。按原 float32 quat_apply 复核了参考点。除 +1 mm 的 1973003 外，每档每个合法 seed 的三组手内变换、Fixture 系 Plug 位姿和夹爪开度都逐项相同。该例 B 与 C 相同，A 相对它们的差异为手内 0.00198 mm / 0.00231°，Fixture 0.00552 mm / 0.00286°，开度差 0.00559 µm，三组都成功。

### 表二　配对闭环任务

共 51 次合法交接，实际执行 12,801 个动作。表中均值按该格合法回合等权，提前保护终止用实际停止状态。首次 inserted 从 1 计数且只统计曾达到的回合，所有 50 个达到的回合均从首次达标保持至第 255 步，每个动作末均未丢失。没有估计非法、手与孔座碰撞、过载或超时。A 在 +1 mm 有一次滑移，未达到 inserted。深度为真实最小边缘深度。合力与法向和分别为每回合 Plug–Socket 两种载荷峰值的均值。

|ΔX mm|条件|成功/尝试|成功/交接|动作数|首次 inserted 步|末态 XY / Z mm|旋转 °|深度 mm|合力 / 法向和 N|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0|A|6/8|6/6|1530|165.3|0.614 / 0.438|1.719|24.896|0.624 / 0.561|
|0|B|6/8|6/6|1530|162.2|0.587 / 0.433|1.575|24.901|0.476 / 0.427|
|0|C|6/8|6/6|1530|162.8|0.608 / 0.398|1.619|24.940|0.593 / 0.538|
|−1|A|5/8|5/5|1275|160.2|0.541 / 0.268|1.536|25.068|0.403 / 0.354|
|−1|B|5/8|5/5|1275|164.2|0.601 / 0.492|1.621|24.844|0.567 / 0.508|
|−1|C|5/8|5/5|1275|162.8|0.600 / 0.422|1.611|24.915|0.612 / 0.556|
|+1|A|5/8|5/6|1326|168.6（5 次）|0.618 / 3.425|1.604|21.903|0.962 / 0.888|
|+1|B|6/8|6/6|1530|161.0|0.577 / 0.608|1.500|24.729|0.462 / 0.406|
|+1|C|6/8|6/6|1530|162.2|0.613 / 0.396|1.550|24.941|0.633 / 0.578|

|seed|0 mm|−1 mm|+1 mm|
|---|---|---|---|
|1973000|全成功|全成功|全成功|
|1973001|全成功|全成功|A 滑移，B、C 成功|
|1973002|抓持稳定窗口失败|抓持稳定窗口失败|快速 IK 后漂移或速度未通过|
|1973003|全成功|抓持稳定窗口失败|全成功|
|1973004|全成功|全成功|全成功|
|1973005|全成功|全成功|全成功|
|1973006|孔口首帧验收失败|孔口首帧验收失败|孔口首帧验收失败|
|1973007|全成功|全成功|全成功|

**唯一有成功差异的配对是 +1 mm、1973001。** 三组交接相同，GT 手内 X 为 +0.554 mm，A 用 −0.443 mm，B 用 +0.300 mm。A 在动作 51 触发 grasp_slip，参考点位移峰值 0.339 mm 未到 0.6 mm 上限，但手内旋转达到 2.020°，超过原 2° 上限。停止深度 7.518 mm，合力峰值 1.325 N。B、C 末帧深度 24.492、24.811 mm，合力峰值 0.605、0.965 N。B 的粗选与终选均为库 ID 2290，粗选 X 已为 +0.310 mm。此例支持每回合定位的局部价值，不能把成功单独归功于 Decoder 或某一轴。

### 表三　同帧手内定位

只用 B 组各自交接首帧的同一 GT 评价四个解。粗检索为原稳定排序 Top-8 的第一项，精化为两轮后原评分实际选中项。X 偏差为估计减真值，平移与 ADD 单位 mm，旋转为 SO(3) 测地角。ADD 复用上节同一 CAD 点集。GT 自身四个误差均为零。

|ΔX mm|配对数|方法|X 有符号|X 绝对|平移|旋转 °|ADD|
|---:|---:|---|---:|---:|---:|---:|---:|
|0|6|固定先验|−0.012|0.086|0.145|0.168|0.110|
|0|6|几何粗选|+0.611|0.611|0.749|1.448|0.396|
|0|6|精化实选|+0.609|0.609|0.748|1.433|0.400|
|−1|5|固定先验|+0.955|0.955|0.959|0.122|0.992|
|−1|5|几何粗选|+0.467|0.467|0.598|0.612|0.391|
|−1|5|精化实选|+0.432|0.432|0.527|0.541|0.332|
|+1|6|固定先验|−0.994|0.994|1.000|0.204|0.995|
|+1|6|几何粗选|−1.056|1.142|1.339|2.272|0.764|
|+1|6|精化实选|−0.194|0.423|0.602|1.058|0.450|

- 相对各自零偏移，负向 X 变化方向粗选与精化均正确 5/5，正向为 3/6、4/6。直接比较正负两端同时交接的 5 个 seed，正端 X 大于负端的次数为粗选 3/5、精化 5/5。1973000 和 1973005 正向粗选均落在 −2.347 mm（ID 411），精化后均换到 ID 2290。能区分两端的相对高低仍不保证能恢复实际偏移幅度。
- B 对比同帧先验，零偏移 6/6 的绝对 X、平移和 ADD 均更差，负向 5/5、正向 6/6 的三项均改善。三个偏移下旋转误差均逐例恶化。跨偏移不可把同 seed 当作新独立样本。
- 两轮精化加排序相对粗选的 ADD 改善数依次为 2/6、4/5、4/6，换候选 ID 次数为 0/6、1/5、4/6。沿最终胜出 ID 自身从起点到终点统计，平均 ADD 变化依次为 +0.004、−0.087、−0.010 mm。尤其正向，粗选与终选之间 ADD 降低 0.314 mm，但胜出 ID 自身绝对 X 平均还增加 0.003 mm。该档主要差异来自选中不同候选，不能据此认定 Decoder 学会了毫米级 X 纠偏。

下表为各自轨迹，单元均按 A / B / C 排列。估计误差和 CAD 原点真实运动均按有效动作前状态汇总，最后动作前指实际停止前最后一次发出动作的观测。真实运动为相对交接的位移、转角各自峰值的回合均值。+1 mm 的 A 包含一次仅 51 步的回合。

|ΔX mm|全程平均 ADD mm|最后动作前 ADD mm|真实原点位移峰值 mm|真实转角峰值 °|
|---:|---|---|---|---|
|0|0.127 / 0.372 / 0.071|0.174 / 0.290 / 0.139|0.405 / 0.540 / 0.399|0.673 / 0.798 / 0.655|
|−1|0.935 / 0.326 / 0.060|0.786 / 0.274 / 0.145|0.604 / 0.403 / 0.367|0.911 / 0.611 / 0.566|
|+1|0.965 / 0.457 / 0.072|0.980 / 0.498 / 0.139|0.522 / 0.407 / 0.395|0.870 / 0.648 / 0.655|

**结论。** 物理抓持和交接验收是全部尝试的主要损失来源，21 次 reset 失败集中在 7 个 seed×偏移组合。交接后，准确首帧在三档均足够，尚无 Actor 在这些合法初态上普遍失效的证据。固定先验在 +1 mm 出现一次失败，触觉首帧与准确初值均完成了该回合。负向即使估计大幅改善，正式成功数也没有提高，接触峰值反而更高。正向几何粗检索有错向，精化后候选切换有帮助，精化自身的修正不稳定。现有数据无法区分触觉表示、检索打分与 Decoder 的全部贡献，也不能凭一个新增成功证明普遍必要性。实验预算已用完。

## 抓姿 X 扩展后的首帧感知归因

`grasp-x-perception-attribution-v1` 只读取上节 tactile_initial_hold 的合法交接首帧。0、−1、+1 mm 各有 6、5、6 帧。按偏移分别对基础 seed 等权，候选先在帧内汇总。复用原 round_30、217 抓持标定、2528 项库、WS 渲染、几何 Mask 和同一 16,384 点 CAD 表面。没有物理步、reset、训练、权重变化或默认推理修改。入口仅初始化 Kit 依赖并离线计算。

```bash
conda activate pose2insert
# 使用独立的新输出目录，不覆盖正式归档
python -u scripts/grasp_x_attribution.py --output /tmp/grasp-x-attribution-replay
```

正式归档位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-perception-attribution-v1/`。manifest.json 保存输入哈希与来源。reproduction.csv 记录重放差异，逐帧 NPZ 保存路径、Memory、raw residual、合法性与代价。candidates.csv、changes.csv、results.csv、actor.csv 分别保存候选、输入干预、实选和离线控制。per_frame.csv、conditioning.csv、contrasts.csv、summary.csv 保存帧内、分条件及配对汇总。

### 复现与分支

从原 RGB、无载参考及有效域复算 observed。17/17 帧实测 Mask、Top-8 ID 顺序、候选位姿、初始渲染 Mask、粗选代价及终选 ID 与归档一致。实选位姿与归档七维分量最大绝对差 5.96×10⁻⁸，最大平移差 2.91×10⁻⁵ µm，最大旋转差 1.07×10⁻⁷°。原 NPZ 只保留 T0 与实选终点，全部候选的 T1、T2 以原 advance 与独立调用 two_passes 交叉复核，两轮最大分量差各 9.31×10⁻¹⁰。四个网络前后参数及 buffer 校验通过。

A 为冻结先验，B 为原几何粗选，C 保持原位姿重渲染重排，D 为原粗选第一名的两轮终点，E 为原完整实选，F 为 E 胜出 ID 的起点。G 和 H 分别在初始及累计合法精化终点中按最小 ADD 事后选一个真实候选，不能部署。所有评分与实际选择先锁定，再读 GT 做误差评价。C 与 B 全部排名相同，最大代价差小于 3×10⁻¹⁶，未见评分实现本身导致换选。原生和干预路径未出现非法候选。

表中平移和 ADD 单位为 mm，旋转为 °。X 取绝对误差。后四列在同一交接状态下相对 GT 控制输出计算。动作是归一化六维 tanh(mean) Plug 动作与实际映射 TCP 命令的 L2 偏差。末两列是 TCP 目标位置、旋转偏差。每个解同时用于 Actor 与力臂映射。反事实命令未执行，不能推断成功数。

|ΔX mm|方案|样本|绝对 X|平移|旋转|ADD|Plug L2|TCP L2|目标 µm|目标 °|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|A|6|0.0855|0.1451|0.1680|0.1098|0.00233|0.00204|1.275|0.000603|
|0|B|6|0.6113|0.7487|1.4484|0.3957|0.01430|0.01221|8.162|0.003269|
|0|C|6|0.6113|0.7487|1.4484|0.3957|0.01430|0.01221|8.162|0.003269|
|0|D|6|0.6090|0.7478|1.4333|0.3998|0.01406|0.01196|7.929|0.003248|
|0|E|6|0.6090|0.7478|1.4333|0.3998|0.01406|0.01196|7.929|0.003248|
|0|F|6|0.6113|0.7487|1.4484|0.3957|0.01430|0.01221|8.162|0.003269|
|0|G|6|0.2816|0.4346|0.8167|0.2957|0.00988|0.00845|5.375|0.002399|
|0|H|6|0.1900|0.3929|0.7234|0.2774|0.00953|0.00825|5.130|0.002439|
|-1|A|5|0.9549|0.9590|0.1216|0.9923|0.01401|0.01292|10.068|0.001461|
|-1|B|5|0.4669|0.5983|0.6119|0.3910|0.00799|0.00665|3.548|0.002239|
|-1|C|5|0.4669|0.5983|0.6119|0.3910|0.00799|0.00665|3.548|0.002239|
|-1|D|5|0.4569|0.5450|0.6004|0.3217|0.00713|0.00576|2.785|0.002162|
|-1|E|5|0.4324|0.5265|0.5414|0.3319|0.00658|0.00543|3.077|0.001764|
|-1|F|5|0.4438|0.5978|0.5564|0.4193|0.00776|0.00667|4.075|0.001848|
|-1|G|5|0.4207|0.4729|0.4967|0.2961|0.00617|0.00556|3.809|0.001138|
|-1|H|5|0.3926|0.4143|0.4308|0.2527|0.00437|0.00388|2.731|0.000779|
|1|A|6|0.9936|1.0000|0.2042|0.9950|0.01386|0.01258|9.739|0.001543|
|1|B|6|1.1420|1.3393|2.2719|0.7642|0.02125|0.01804|12.486|0.004320|
|1|C|6|1.1420|1.3393|2.2719|0.7642|0.02125|0.01804|12.486|0.004320|
|1|D|6|1.1505|1.3500|2.2757|0.7653|0.02109|0.01780|12.247|0.004357|
|1|E|6|0.4230|0.6015|1.0576|0.4499|0.01188|0.00999|6.312|0.002901|
|1|F|6|0.4202|0.6041|1.0661|0.4597|0.01216|0.01031|6.609|0.002890|
|1|G|6|0.1220|0.2467|1.0578|0.3248|0.00649|0.00639|3.885|0.002063|
|1|H|6|0.1930|0.3277|0.8294|0.3024|0.00622|0.00575|3.528|0.001808|

### ADD 收益分解

每个差值为后者减前者，负号表示误差下降。固定 ID 的改善数按 ADD 逐 seed 比较。D→E 只比较同一批精化终点中的选择。B→F 回看两种胜出 ID 的原始姿态，F→E 才是最终胜出 ID 自身的修正。两种分解描述同一净变化，不能把各列全相加。

|ΔX mm|A→B|B→D 固定 ID（改善）|D→E 换选（换 ID 数）|B→F|F→E（改善）|B−G 初选损失|E−H 终选损失|
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|+0.2859|+0.0041（2/6）|0（0/6）|0|+0.0041（2/6）|0.1000|0.1224|
|−1|−0.6013|−0.0693（4/5）|+0.0102（1/5）|+0.0283|−0.0873（4/5）|0.0949|0.0792|
|+1|−0.2308|+0.0011（5/6）|−0.3155（4/6）|−0.3045|−0.0098（4/6）|0.4394|0.1475|

负向大部分收益已由粗检索获得，精化有进一步收益，唯一一次换选使 ADD 变差。正向固定粗选 ID 的平移 0/6 改善，绝对 X 仅 1/6 改善，平均 ADD 也未下降。重排 4 次中 2 次改善、2 次恶化，两个较大改善主导净值。零偏移连初始 Oracle 都落后于固定先验。Top-8 内事后最优值仍有残差，只能量化当前池和两轮更新的局限，不能把池内下界等同于全库下界。

按每帧八候选先分别取中位数，再按 seed 平均。0、−1、+1 mm 所需 X 修正为 437.7、953.9、414.7 µm，两轮净修正绝对值为 12.1、15.7、13.5 µm。逐候选绝对比例的帧内中位数均值为 3.45%、1.73%、3.39%。净修正与目标同号且超过 1 µm 的比例为 60.4%、85.0%、39.6%。负向经常方向正确但幅度不足，正向还存在错向。X 方向分辨死区仅用于分析。

### 条件输入干预

只用正负与零档均合法的 1973000、1973001、1973004、1973005、1973007。每个方向均为 5 个 seed，+1 mm 对照中不含 1973003。M1 为对应子集原生输入。M2、M3 分别仅用反向、零偏移的双侧 RGB 重算 Memory，保留目标帧的 low、开度及全部渲染条件。M4 将 Memory 置零，仅作分布外敏感性检查。X 保留 M1，仅向 Decoder 输入反向实测 Mask 和重新计算的 difference。第二轮渲染各自第一轮终点，所有终选统一用目标帧的正确 Mask。错配均非部署方案。

|方向|条件|Memory 相对 L2|余弦|第一 / 二轮 raw 变化 L2|同 ID 终点平移变化 µm|每帧变名次候选数|换选|实选 ADD mm|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|−1|M1|0|1|0 / 0|0|0|0/5|0.3319|
|−1|M2|0.000951|0.99999955|2.33e−7 / 2.16e−7|0.000496|0|0/5|0.3319|
|−1|M3|0.000759|0.99999971|1.10e−7 / 1.13e−7|0.000194|0|0/5|0.3319|
|−1|M4|1|未定义|0.0484 / 0.0426|56.49|3.8|1/5|0.3995|
|−1|X|0|1|0.0528 / 0.0426|88.96|3.2|1/5|0.3138|
|+1|M1|0|1|0 / 0|0|0|0/5|0.4699|
|+1|M2|0.000951|0.99999955|2.37e−7 / 2.25e−7|0.000225|0|0/5|0.4699|
|+1|M3|0.000718|0.99999974|2.92e−7 / 2.83e−7|0.000250|0|0/5|0.4699|
|+1|M4|1|未定义|0.0435 / 0.0387|50.17|3.0|1/5|0.4290|
|+1|X|0|1|0.0351 / 0.0270|53.48|3.6|2/5|0.3622|

M2、M3 实选 ADD 相对 M1 的最大绝对变化仅 1.48×10⁻⁶ mm，未改变候选排名或实选 ID。M4 的强响应表明 Decoder 对 Memory 的整体输入敏感，不能据此证明它利用了当前抓姿特有的 RGB 差异。X 的影响明显更大，负向两轮 X 方向正确率从 85% 降到 62.5%，正向配对子集从 35% 降到 32.5%。错配 Mask 后部分换选碰巧降低平均 ADD，不能据此认为错误观测更优。零偏移只有原生对照，未额外做错配。

以下为同一配对子集的实选细项。M2、M3 的差异小于表中显示精度。动作和目标偏差均以同帧 GT 控制为参照。

|ΔX mm|条件|绝对 X mm|平移 mm|旋转 °|ADD mm|Plug L2|TCP L2|目标 µm|目标 °|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|-1|M1|0.4324|0.5265|0.5414|0.3319|0.00658|0.00543|3.077|0.001764|
|-1|M2|0.4324|0.5265|0.5414|0.3319|0.00658|0.00543|3.077|0.001764|
|-1|M3|0.4324|0.5265|0.5414|0.3319|0.00658|0.00543|3.077|0.001764|
|-1|M4|0.6384|0.7990|1.1408|0.3995|0.01351|0.01070|6.232|0.003598|
|-1|X|0.4411|0.5144|0.5470|0.3138|0.00635|0.00515|2.821|0.001758|
|1|M1|0.3703|0.5842|1.1077|0.4699|0.01305|0.01092|6.842|0.003210|
|1|M2|0.3703|0.5842|1.1077|0.4699|0.01305|0.01092|6.842|0.003210|
|1|M3|0.3703|0.5842|1.1077|0.4699|0.01305|0.01092|6.842|0.003210|
|1|M4|0.3319|0.5156|0.9009|0.4290|0.01081|0.00909|5.760|0.002574|
|1|X|0.2636|0.4617|1.1387|0.3622|0.01084|0.00940|5.999|0.002764|

### +1 mm 的三个关键回合

每格为 TCP 系 CAD 原点 X（mm）/ 几何代价 / 名次。完整七维位姿见 candidates.csv。M2、M3 均保留下面的实选结果。

|seed|ID|T0|T1|T2|
|---|---:|---|---|---|
|1973001|411|−2.3470 / 0.92753 / 2|−2.3579 / 0.92596 / 2|−2.3649 / 0.92658 / 2|
|1973001|2290|0.3096 / 0.91448 / 1|0.3047 / 0.91394 / 1|0.3000 / 0.91434 / 1|
|1973000|411|−2.3470 / 0.91859 / 1|−2.3589 / 0.92963 / 4|−2.3660 / 0.93082 / 4|
|1973000|2290|0.3096 / 0.91959 / 2|0.3100 / 0.91302 / 1|0.3066 / 0.91308 / 1|
|1973005|411|−2.3470 / 0.86540 / 1|−2.3565 / 0.88038 / 4|−2.3609 / 0.88523 / 4|
|1973005|2290|0.3096 / 0.86983 / 2|0.3088 / 0.86754 / 1|0.3067 / 0.86773 / 1|

1973001 是上轮固定先验失效、触觉成功的唯一配对。ID 2290 在粗选时已胜出，ADD 从 0.3794 变为 0.3732 mm，X 从 0.3096 降至 0.3000 mm，反而略远离真值 0.5543 mm。A、B、E 对 GT 的 TCP 目标位置差分别为 9.587、7.261、7.122 µm。原始定位结果的任务收益不能单独归功于残差或 Memory。

1973000、1973005 在 T1 已完成 411→2290 的名次反转。原粗选 ID 自身两轮后 ADD 仍为 1.5934、1.5099 mm，终选后分别为 0.4725、0.4017 mm。B→E 的 TCP 目标偏差分别从 24.131 降至 6.692 µm、23.714 降至 6.420 µm。切换至 2290 精化前的 F 已达到 6.560、6.396 µm。全部为离线首帧反事实，不推断这些替换方案的实际插入结局。

**判断。** 当前数据更支持优先检查候选几何排序与连续残差读出。正向尤其要分清精化改变排名和真正移近 GT。比较图确实影响输出，但未稳定提供足量的纠偏。控制其他条件后未测到正确首帧 RGB 经 Memory 带来的实质定位收益。不能据此定位到 Encoder 本身，也不能判断历史信息是否有用。本轮不改模型、不启动后续实验。

## 扩大抓姿后的首帧 Memory 可读性

`grasp-x-memory-readability-v1` 复用上一节五个基础 seed 的 15 个真实交接首帧和已保存的 M1、M2、M3。检验同候选下，改变 RGB 后，已有相对 X 线性探针和部署 Decoder 分别响应多少。全程冻结，无新物理尝试、优化、拟合、重选正则或输出标定。

### 权重和计算核对

历史 18D round_10 与原孔口 round_30 的 Encoder 配置相同，63 个状态张量的键、形状、dtype 和值全部相同，无额外 buffer。历史随机组仅保存初始化种子，沿用 CPU 上 torch.manual_seed(71/72/73) 后构造 Encoder(cfg) 的方式恢复。各组相对 71 的参数距离与 stages.csv 一致，使用各自的 memory-qualification-v1 探针，四个已选 λ 均为 0.01。current 探针与 joint-pose-memory-delta-v1 原文件哈希相同。

先用历史三个物理组的 ±150 µm 观测重放正确与错配 RGB。四组原生均 3/3 双向正确，current、71、72、73 的中位增益为 0.406、0.407、0.505、0.336。三套随机组逐项完全复现。current 的最大预测差 0.00975 µm，未通过最初的 0.001 µm 逐项核对，独立历史路径重算也有相同差异，原因未确定。保留差值，按原 1 µm 判号、增益公布精度及小于 0.1 µm 的数值差复核，未更改探针或任何输出。新数据以归档 current Memory 为准。

每个 seed 分别固定 −1 和 +1 帧的 21 维 low、开度、传感器及 T0 条件。M1 对应本帧 RGB，M2 为反向 RGB，M3 为零偏移 RGB。所有 Encoder 用相同 uint8 双侧 RGB、原 frame_tokens 归一化与首帧 lag=0 的 memory_at。GPU float32 重算并核对 current 归档，随机组同路径编码。只取左右空间顺序的 396×128 个特征，排除最后一个机器人 token。探针为零截距，coef_um 已含原整体缩放。在共同候选下相减，渲染项抵消，故用 coef_um 直接投影空间 Memory 之差。独立以同一粗选第一名重渲染，按历史 Frame.delta 分别读出再相减，120 项最大差 0.00000314 µm。

真值为两张对应物理交接帧各自的 TCP 系 CAD 原点 X 之差。正零、负零、正负分别为 +1 减 0、−1 减 0、+1 减 −1。探针原拟合幅度为 0、±50、±300 µm，这里是跨幅度、跨抓持诊断。每个方向只计五个基础 seed，两个 low 等权，Decoder 先在固定 ID 的八个候选上等权。增益先按 seed 用预测除以真值再平均。方向按 seed 平均预测判号，顺序要求两个 low 下都满足负 < 零 < 正。MAE 先逐条件取绝对值，零基线改善为真实位移绝对值减 MAE，均以 µm 报告。

### 冻结探针与同候选 Decoder

|方向|读出|实际 µm|预测 µm|正确方向|增益|MAE µm|零基线改善 µm|
|---|---|---:|---:|---:|---:|---:|---:|
|正零|current|999.98|680.40|5/5|0.6804|319.58|680.40|
|正零|random71|999.98|589.83|5/5|0.5898|410.16|589.83|
|正零|random72|999.98|530.42|5/5|0.5304|469.56|530.42|
|正零|random73|999.98|513.55|5/5|0.5135|486.43|513.55|
|正零|raw|999.98|-7.001e-05|0/5|-7.000e-08|999.98|-7.001e-05|
|正零|T1|999.98|-7.410e-05|0/5|-7.410e-08|999.98|-7.410e-05|
|正零|T2|999.98|-1.401e-04|0/5|-1.401e-07|999.98|-1.401e-04|
|负零|current|-997.75|-374.63|5/5|0.3794|623.13|374.63|
|负零|random71|-997.75|-407.19|5/5|0.4064|590.56|407.19|
|负零|random72|-997.75|-493.00|5/5|0.4906|504.75|493.00|
|负零|random73|-997.75|-454.77|5/5|0.4569|542.98|454.77|
|负零|raw|-997.75|-2.900e-05|4/5|3.012e-08|997.75|2.900e-05|
|负零|T1|-997.75|-3.761e-05|4/5|3.891e-08|997.75|3.761e-05|
|负零|T2|-997.75|-6.656e-05|4/5|6.882e-08|997.75|6.656e-05|
|正负|current|1997.74|1055.02|5/5|0.5296|942.71|1055.02|
|正负|random71|1997.74|997.02|5/5|0.4984|1000.72|997.02|
|正负|random72|1997.74|1023.42|5/5|0.5108|974.31|1023.42|
|正负|random73|1997.74|968.33|5/5|0.4843|1029.41|968.33|
|正负|raw|1997.74|-4.100e-05|2/5|-2.012e-08|1997.74|-4.100e-05|
|正负|T1|1997.74|-3.649e-05|2/5|-1.784e-08|1997.74|-3.649e-05|
|正负|T2|1997.74|-7.357e-05|2/5|-3.607e-08|1997.74|-7.357e-05|

raw 为第一轮 head 的 X 残差乘原平移尺度，T1 为实际写入位姿的第一轮增量，T2 为两轮累计增量。表中均取两种 RGB 的更新差。每次比较 T0、首轮 comparison、开度和 low 一致，第二轮按各自 T1 重渲染，保持同一候选 ID。新定位的换选不能影响此表。Decoder 方向列仅列浮点符号，最大逐候选绝对响应也只有 0.000350 µm，按历史 1 µm 分辨尺度没有可判定的纠偏。四个探针在两个 low 下的顺序均为 5/5，Decoder 三项均为 0/5。

### 逐 seed 配对位移

所有数值为 µm。T1、T2 列为有符号响应，原始逐候选值另存。

|方向|seed|实际|current|random71|random72|random73|T1|T2|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|正零|1973000|999.78|663.55|582.62|556.89|510.85|-5.065e-05|-8.785e-05|
|正零|1973001|1000.16|633.76|592.32|541.55|551.33|-9.919e-05|-1.934e-04|
|正零|1973004|999.60|755.13|544.91|416.52|406.62|-4.593e-05|-8.862e-05|
|正零|1973005|1000.25|717.33|640.61|593.86|546.58|-8.941e-05|-1.589e-04|
|正零|1973007|1000.12|632.23|588.68|543.29|552.38|-8.532e-05|-1.719e-04|
|负零|1973000|-1022.04|-317.16|-396.69|-484.91|-414.52|-6.719e-05|-1.188e-04|
|负零|1973001|-1019.90|-345.20|-440.35|-543.83|-444.59|2.427e-05|4.999e-05|
|负零|1973004|-905.52|-498.91|-300.81|-303.97|-455.06|-8.384e-05|-1.465e-04|
|负零|1973005|-1020.55|-382.71|-448.58|-576.78|-512.78|-1.950e-05|-4.812e-05|
|负零|1973007|-1020.76|-329.13|-449.53|-555.52|-446.93|-4.178e-05|-6.935e-05|
|正负|1973000|2021.82|980.71|979.31|1041.80|925.36|1.654e-05|3.092e-05|
|正负|1973001|2020.06|978.96|1032.67|1085.38|995.92|-1.235e-04|-2.433e-04|
|正负|1973004|1905.12|1254.04|845.71|720.49|861.68|3.791e-05|5.792e-05|
|正负|1973005|2020.80|1100.05|1089.19|1170.64|1059.36|-6.992e-05|-1.108e-04|
|正负|1973007|2020.88|961.36|1038.20|1098.81|999.31|-4.354e-05|-1.025e-04|

### 解释与复现

- current 的三档增益为 0.680、0.379、0.530，方向和顺序可读，位移幅度系统偏小。两个 low 下同一个对比的 current 输出最大差约 0.0072 µm。此结果衡量配对响应，不能当作单次绝对定位精度。
- 按逐 seed MAE 与 71、72、73 分别比较，正零各胜 5/5，负零各胜 1/5，正负分别胜 3/5、1/5、3/5。正负的平均误差虽低于三个对照，但 1973004 贡献很大，特别是与 72 比较时仅该 seed 获益。随机 Encoder 也有各自受监督的冻结线性读出。不能把正确判号归因于 Encoder 训练，训练带来的正向优势没有稳定覆盖负向。
- 正负对比先取绝对响应再汇总，current 探针为 1055.02 µm，原 Decoder T1、T2 为 0.0000641、0.0001149 µm。后者已非常接近数值分辨尺度，即使避免正负抵消仍极小。该结果指向当前 Decoder 对首帧 RGB 经 Memory 传入的抓姿差异利用不足。它仍可通过 comparison 读取触觉，不能断言忽略全部触觉。探针有独立 X 监督，两个读出不承担完全相同的任务，不能单独归因到某个注意力层。
- 优先验证已有可读信号能否在独立抓持上改善同 ID 的有符号残差和实际候选定位。训练的方向不对称值得后续研究，但本轮不支持直接把新的表征预训练列为首要修复。只有首帧，无法判断历史触觉建模价值，也未执行新的物理验证。

正式缓存位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-memory-readability-v1/`。manifest.json 和 encoder_tensors.csv 保存配置、权重、探针及数据来源核对。history_replay.csv、projection.csv 保存旧配对复核和两种计算的逐项差值。decoder.csv、decoder_pairs.csv 保存同候选增量和配对差，contexts.csv、by_seed.csv、summary.csv 保存分层统计。RTX 4090 D 上复跑至另一目录，全部 CSV 和 manifest 逐字节一致。Kit 只为加载项目依赖与静态渲染，不创建物理环境。

```bash
conda activate pose2insert
POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 \
  python -u scripts/grasp_x_memory_readability.py --output /tmp/grasp-x-memory-replay
```

## 单帧触觉 Memory 对固定先验和粗候选的 X 纠偏

`grasp-x-single-frame-correction-v1` 是离线位姿诊断。只用两个实验各自 tactile_initial_hold 的合法交接首帧。回归为 fixed-grasp-prior-ablation-v1 的 14 帧，另一套为 grasp-x-generalization-v1 的零偏移 6 帧、−1 mm 5 帧、+1 mm 6 帧。两套不混合，偏移间复用基础 seed。没有物理尝试、网络或探针训练、标定、反复迭代或控制输入变更。

### 数据与实现

从已锁定的 217 抓持先验读取 A，按原控制 float32 常量取值。B 为归档几何 Top-8 第一名，C 为历史两轮精化和几何终点排序实际接受的 online_pose。正常回归的旧轨迹无 initial_cost，由保存的双侧实测和候选 Mask 按原 compare_masks 复核顺序，无换选。两个实验已有 79 个同帧 ADD 值均核对通过，采用同一完整 CAD 表面 16,384 点。

沿用上节已核对的部署 round_30 Encoder、三个随机初始化和各自 x_probe.npz。启动时核对权重与探针指纹。实测与候选 RGB 均为 uint8，使用同一帧夹爪位置、参考、有效域和同一 low。复用 Frame.delta，CPU 单张输入、float32 编码、首帧 lag=0，实测减渲染的 396×128 空间 token 按历史顺序展平，以原 coef_um 做 float64 点积。没有再次归一化或增益缩放。仅向 TCP 系 CAD 原点 X 加一次预测值，其他五轴逐项不变。31 帧 × 4 Encoder 的同 RGB 零点输出全部为 0。所有 2,596 条记录中，候选输入渲染失败与输出位姿非法均为零。记录包含同帧的多个对照与干预。

- D 从 A 渲染并修正。E 从 B 渲染并修正，禁止更换 ID。
- F0 取 B 的 X 和 A 的其余五轴。F 用 F0 重新渲染并修正。E、F 扩展到每个 Top-8 槽位，保留各自原始 X 和 ID。
- G 只把 D 的终点 X 放回 B。G 相对 B 报告净变化量，该量包含参考位置改变，不能当作探针本身的输出。C 与 B 的差异可能包括换选。
- GT 仅在输出锁定后评价，实测 RGB 错配单独统计。所有均值按独立基础 seed 等权，候选组先在帧内汇总。以下只比较本次固定读出，不应用历史的 8.4592 倍系数。

### current 与原定位的同帧结果

有符号 X 为估计减 GT。X、需要量和实际变化量用 µm，平移与 ADD 用 mm，旋转用度。方向列为同号且输出绝对值超过 1 µm 的帧数。降/平/升比较修正前后的绝对 X 误差。增益为逐项实际变化除以所需变化后取均值，初始误差不超过历史最小非零训练幅度 50 µm 的项目单列，不参与比值，仍进入 MAE 和判向。该统计分档不控制推理。C 行的初始量取粗检索第一名 B。

|分布|方法|n|有符号X|初始MAE|需修正|实修正|方向正确|增益|末MAE|降/平/升|平移|旋转|ADD|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|回归|A|14|-57.7|113.5|57.7|—|—|—|113.5|—|0.1707|0.1677|0.1358|
|回归|B|14|542.2|599.6|-542.2|—|—|—|599.6|—|0.7057|1.2395|0.4329|
|回归|C|14|657.0|599.6|-542.2|—|—|—|657.0|—|0.7224|1.3008|0.4190|
|回归|D|14|-212.4|113.5|57.7|-154.7|1|-1.364|281.8|1/0/13|0.3094|0.1677|0.2582|
|回归|E|14|303.0|599.6|-542.2|-239.1|10|0.243|406.2|10/0/4|0.5385|1.2395|0.3585|
|回归|F0|14|542.2|599.6|-542.2|—|—|—|599.6|—|0.6159|0.1677|0.6291|
|回归|F|14|-142.9|599.6|-542.2|-685.0|12|0.970|251.4|12/0/2|0.2820|0.1677|0.2312|
|回归|G|14|-212.4|599.6|-542.2|-754.5|12|1.150|281.8|12/0/2|0.4273|1.2395|0.5889|
|0|A|6|-11.8|85.5|11.8|—|—|—|85.5|—|0.1451|0.1680|0.1098|
|0|B|6|611.3|611.3|-611.3|—|—|—|611.3|—|0.7487|1.4484|0.3957|
|0|C|6|609.0|611.3|-611.3|—|—|—|609.0|—|0.7478|1.4333|0.3998|
|0|D|6|-159.6|85.5|11.8|-147.8|2|-0.995|230.0|1/0/5|0.2622|0.1680|0.2182|
|0|E|6|399.2|611.3|-611.3|-212.1|5|0.199|399.2|5/0/1|0.5576|1.4484|0.3089|
|0|F0|6|611.3|611.3|-611.3|—|—|—|611.3|—|0.6333|0.1680|0.6442|
|0|F|6|-96.5|611.3|-611.3|-707.9|5|1.022|191.7|5/0/1|0.2212|0.1680|0.1659|
|0|G|6|-159.6|611.3|-611.3|-771.0|5|1.113|230.0|5/0/1|0.4175|1.4484|0.6279|
|−1|A|5|954.9|954.9|-954.9|—|—|—|954.9|—|0.9590|0.1216|0.9923|
|−1|B|5|466.9|466.9|-466.9|—|—|—|466.9|—|0.5983|0.6119|0.3910|
|−1|C|5|432.4|466.9|-466.9|—|—|—|432.4|—|0.5265|0.5414|0.3319|
|−1|D|5|436.6|954.9|-954.9|-518.4|5|0.544|436.6|5/0/0|0.4445|0.1216|0.4773|
|−1|E|5|335.9|466.9|-466.9|-130.9|5|0.303|335.9|5/0/0|0.5188|0.6119|0.3459|
|−1|F0|5|466.9|466.9|-466.9|—|—|—|466.9|—|0.4747|0.1216|0.5075|
|−1|F|5|182.9|466.9|-466.9|-284.0|5|0.619|182.9|5/0/0|0.2010|0.1216|0.2316|
|−1|G|5|436.6|466.9|-466.9|-30.3|4|0.064|436.6|4/0/1|0.5792|0.6119|0.3812|
|+1|A|6|-993.6|993.6|993.6|—|—|—|993.6|—|1.0000|0.2042|0.9950|
|+1|B|6|-1055.7|1142.0|1055.7|—|—|—|1142.0|—|1.3393|2.2719|0.7642|
|+1|C|6|-194.2|1142.0|1055.7|—|—|—|423.0|—|0.6015|1.0576|0.4499|
|+1|D|6|-441.4|993.6|993.6|552.2|6|0.579|441.4|6/0/0|0.4777|0.2042|0.4597|
|+1|E|6|-956.3|1142.0|1055.7|99.4|3|-0.767|1211.1|2/0/4|1.3667|2.2719|0.7300|
|+1|F0|6|-1055.7|1142.0|1055.7|—|—|—|1142.0|—|1.1664|0.2042|1.1334|
|+1|F|6|-927.2|1142.0|1055.7|128.5|4|-0.299|1005.7|3/0/3|1.0278|0.2042|0.9966|
|+1|G|6|-441.4|1142.0|1055.7|614.2|4|-0.026|441.4|3/0/3|0.6183|2.2719|0.7631|

大偏差下 D 的 X 和 ADD 在负向 5/5、正向 6/6 均优于 A。回归 14 帧中 13 帧 X 和 ADD 恶化。零偏移 6 帧中 5 帧 X 恶化，6 帧 ADD 恶化。D 的平均 ADD 在回归与零偏移优于 C，但仍落后于 A。负、正偏移 D 的 ADD 仅 1/5、2/6 优于 C。F 在负向的 ADD 优于 C 的有 4/5，在正向仅 2/6。没有观察到一个稳定兼顾正常先验精度和两侧扩展分布的方案。

### 冻结表征对照

各格为 X MAE（µm）/ ADD（mm）。随机组沿用各自已监督拟合的探针。

|分布|Encoder|D|E|F|G|
|---|---|---|---|---|---|
|回归|current|281.8/0.2582|406.2/0.3585|251.4/0.2312|281.8/0.5889|
|回归|random71|112.5/0.1383|563.6/0.3942|277.0/0.3187|112.5/0.4386|
|回归|random72|81.1/0.1412|643.3/0.4430|381.0/0.4250|81.1/0.4117|
|回归|random73|159.6/0.1588|573.6/0.4063|287.5/0.3281|159.6/0.4843|
|0|current|230.0/0.2182|399.2/0.3089|191.7/0.1659|230.0/0.6279|
|0|random71|106.7/0.1143|595.5/0.3630|259.9/0.3023|106.7/0.4741|
|0|random72|87.2/0.1236|697.3/0.4198|386.2/0.4232|87.2/0.4469|
|0|random73|140.5/0.1226|589.2/0.3680|260.8/0.2982|140.5/0.5296|
|−1|current|436.6/0.4773|335.9/0.3459|182.9/0.2316|436.6/0.3812|
|−1|random71|549.6/0.5891|372.5/0.3458|251.2/0.2963|549.6/0.4513|
|−1|random72|498.9/0.5389|376.6/0.3482|337.3/0.3797|498.9/0.4174|
|−1|random73|451.3/0.4921|318.2/0.3276|181.1/0.2297|451.3/0.3839|
|+1|current|441.4/0.4597|1211.1/0.7300|1005.7/0.9966|441.4/0.7631|
|+1|random71|402.8/0.4100|1025.8/0.5852|912.0/0.8826|402.8/0.8083|
|+1|random72|435.2/0.4409|983.0/0.5756|857.5/0.8509|435.2/0.8410|
|+1|random73|529.9/0.5350|1036.8/0.5918|980.2/0.9599|529.9/0.8489|

D 的 current 在负向比 71、72、73 的 X MAE 都小，但正常回归比三个对照都大，正向也落后于 71 和 72。E 和 F 的 current 在正常回归和零偏移有优势，在正向落后三个随机对照。当前训练收益随候选和抓姿变化，不能从可读性推出稳定训练增益。

### 其他五轴及零点

first 为原粗选第一名。top8 保留原槽位，方向翻转只统计超过死区的反号。槽位数仅用于说明变化发生在哪些输入，最后一列按每帧 X MAE 配对。

|分布|范围|翻转/槽位|E正确率|F正确率|E错向率|F错向率|E末MAE|F末MAE|F相对E降/平/升|
|---|---|---|---|---|---|---|---|---|---|
|回归|first|2/14|71.4%|85.7%|28.6%|14.3%|406.2|251.4|11/0/3|
|回归|top8|16/112|71.4%|71.4%|28.6%|28.6%|361.6|302.2|12/0/2|
|0|first|0/6|83.3%|83.3%|16.7%|16.7%|399.2|191.7|6/0/0|
|0|top8|5/48|72.9%|79.2%|27.1%|20.8%|342.0|221.0|6/0/0|
|−1|first|0/5|100.0%|100.0%|0.0%|0.0%|335.9|182.9|4/0/1|
|−1|top8|2/40|92.5%|97.5%|7.5%|2.5%|625.6|394.5|5/0/0|
|+1|first|1/6|50.0%|66.7%|50.0%|33.3%|1211.1|1005.7|6/0/0|
|+1|top8|20/48|56.2%|77.1%|43.8%|20.8%|628.5|522.0|4/0/2|

F 的四组平均 X MAE 均低于 E，支持其他五轴影响 X 读出。正向 Top-8 的 20/48 个槽位换向，错向率从 43.8% 降至 20.8%。五轴一起替换，尚不能单独指认哪个轴。G 与 E 保留相同的非 X 位姿，改从 A 渲染并取 D 的终点 X 后，X MAE 在回归、零、正向下降，在负向从 335.9 升至 436.6 µm。正向 G 的 ADD 却从 E 的 0.7300 升至 0.7631 mm。单轴误差和表面点误差不能互相代替。

初始 X 已在 50 µm 内时，current D 在正常回归 3 帧的平均绝对输出为 222.1 µm，X MAE 从 32.1 升至 254.2 µm。零偏移 2 帧输出 240.7 µm，MAE 从 9.4 升至 247.0 µm。E/F 在 Top-8 的相同近零子集也存在误修正，按每帧先平均：

|分布|涉及 seed / 槽位|初始 MAE µm|E / F 平均绝对输出 µm|E / F 末 MAE µm|
|---|---:|---:|---:|---:|
|回归|12 / 14|26.1|124.9 / 268.8|140.4 / 285.5|
|0|3 / 3|15.5|77.4 / 317.3|62.9 / 301.8|
|−1|0 / 0|—|—|—|
|+1|3 / 4|14.3|155.0 / 284.7|165.2 / 271.6|

相同图像的数学零点成立，真实抓姿 X 接近候选 X 时仍可能产生大更新。替换非 X 轴能降低平均串扰，却没有保证准确起点稳定。

### 真实观测贡献

配对 seed 固定为 1973000、1973001、1973004、1973005、1973007。正向去掉只有部分档合法的 1973003。目标帧候选、low、传感器及渲染不变，只替换实测双侧 RGB。paired_native 为本帧，opposite 为反向抓姿，zero 为零偏移抓姿。下表为 current，每行 5 个 seed，X 用 µm，ADD 用 mm。

|偏移|方法|RGB|需修正|输出|方向正确|X末MAE|ADD|
|---|---|---|---|---|---|---|---|
|−1|D|paired_native|-954.9|-518.4|5|436.6|0.4773|
|−1|D|opposite|-954.9|536.5|0|1491.4|1.5272|
|−1|D|zero|-954.9|-142.9|4|812.0|0.8496|
|−1|E|paired_native|-466.9|-130.9|5|335.9|0.3459|
|−1|E|opposite|-466.9|924.0|0|1390.8|1.2169|
|−1|E|zero|-466.9|244.5|0|711.4|0.5947|
|−1|F|paired_native|-466.9|-284.0|5|182.9|0.2316|
|−1|F|opposite|-466.9|770.9|0|1237.7|1.2740|
|−1|F|zero|-466.9|91.5|1|558.3|0.5975|
|+1|D|paired_native|1042.8|534.9|5|507.9|0.5055|
|+1|D|opposite|1042.8|-519.9|0|1562.7|1.5389|
|+1|D|zero|1042.8|-144.5|1|1187.3|1.1652|
|+1|E|paired_native|1267.7|123.3|2|1450.2|0.8136|
|+1|E|opposite|1267.7|-931.6|1|2199.3|1.7229|
|+1|E|zero|1267.7|-556.1|1|1827.6|1.3590|
|+1|F|paired_native|1267.7|157.3|3|1204.6|1.1687|
|+1|F|opposite|1267.7|-897.6|1|2165.3|2.1419|
|+1|F|zero|1267.7|-522.1|2|1789.8|1.7693|

D 的正确 RGB 相比两种错配，在每个方向各 5/5 的 X 和 ADD 都更好。反向 RGB 使 D 方向从两侧各 5/5 降至 0/5。E 正向相对两种错配的 X 均为 4/5 更好，有一例未改善。F 两个方向均为 5/5 更好。固定观测上下文后，错配相对原生的输出差在 D/E/F 间最大差约 0.0000041 µm，符合线性差分的公共候选项抵消。真实触觉的收益与单帧绝对零点是否准确需要分开看。

### 关键抓持

各格为绝对 X 误差（µm）/ ADD（mm），只用本帧 current。

|seed|偏移|粗选/终选|A|B|C|D|E|F0|F|G|
|---|---|---|---|---|---|---|---|---|---|---|
|1973000|−1|576/576|839.1/0.892|397.2/0.317|379.6/0.230|379.9/0.435|331.6/0.290|397.2/0.452|111.2/0.172|379.9/0.309|
|1973000|+1|411/2290|1182.7/1.122|3087.0/1.594|433.3/0.473|666.1/0.606|2758.7/1.292|3087.0/3.025|2413.6/2.352|666.1/1.099|
|1973001|−1|576/73|1023.0/1.050|581.1/0.509|442.4/0.486|437.6/0.470|389.4/0.416|581.1/0.611|169.4/0.214|437.6/0.433|
|1973001|+1|2290/2290|997.0/0.969|244.7/0.379|254.2/0.373|606.7/0.581|504.4/0.588|244.7/0.232|500.4/0.477|606.7/0.679|
|1973004|−1|576/576|980.2/0.995|538.2/0.335|534.1/0.336|608.0/0.629|513.9/0.316|538.2/0.562|327.3/0.362|608.0/0.394|
|1973004|+1|2389/2409|924.9/1.009|254.3/0.432|548.3/0.742|32.9/0.210|764.4/0.363|254.3/0.259|235.5/0.246|32.9/0.639|
|1973005|−1|73/73|927.3/0.971|370.1/0.495|347.7/0.327|315.4/0.361|68.6/0.472|370.1/0.415|90.4/0.141|315.4/0.477|
|1973005|+1|411/2290|1093.5/1.042|2997.7/1.520|344.0/0.402|611.7/0.561|2704.0/1.254|2997.7/2.946|2358.4/2.306|611.7/1.123|

1973001 正向 D 将固定先验 X 误差从 997.0 降到 606.7 µm，仍逊于原始 2290。2290 需要 +244.7 µm，但 E/F 分别输出 −259.7/−255.7 µm。1973000 和 1973005 正向粗选 411 错约 3 mm，F 即使方向正确也残留约 2.4 mm。C 通过换选 2290 获得更低误差。1973004 正向 E 输出 +510.1 µm，F 改为 −18.9 µm，D 则将 X 误差降到 32.9 µm。符号改善、幅度恢复和换选收益属于不同现象。

结果支持进一步研究受先验约束的残差读出，首要验证真实小误差下能否维持零点，同时不损失大偏移的双向收益。不能据此确认需要新 Encoder、历史表征或替换部署方案。探针原拟合幅度主要为 ±50、±300 µm，真实候选还有多轴误差。本轮只有首帧位姿指标，不能重判此前的闭环成功。

### 复现与归档

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
# 仅从已有记录汇总
python scripts/grasp_x_single_frame.py --report
# 复现单帧计算时指定不存在的新目录
python scripts/grasp_x_single_frame.py --output /tmp/grasp-x-single-frame-replay
```

缓存位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-single-frame-correction-v1/`。config.json 记录来源和设备，zero.csv 保存同 RGB 核对，records.csv 保存每个起点、输出、合法性与误差。by_frame.csv 和 summary.csv 分开记录第一名、Top-8 和错配条件，paired.csv 与 contrasts.csv 的差值按后项减前项，负误差差值表示改善。Kit 仅提供静态 CAD 渲染依赖，未加载物理任务。

## 单帧 X 残差的四项分解（grasp-x-residual-decomposition-v1）

沿用上一节的 217 抓持先验 P、四套冻结 Encoder 和各自原探针。正常回归 14 帧单列，扩大偏差实验按 0、−1、+1 mm 分别保留 6、5、6 帧。同一组内每个基础 seed 等权，跨档有重复。模型和探针均无更新。使用已有双侧 RGB、low、实测夹爪几何、reference 和 valid，调用原渲染器与 `Frame.delta`，396 个空间 token 顺序、输出尺度和符号保持不变。全部反事实渲染通过原合法性检查。

候选首字母给出 TCP 系 CAD 原点 X，次字母给出另五轴，T 表示该帧 GT。仅 PP 对应上轮 D，PT/TP/TT 都使用离线真值。每个 q 为同帧观测减候选渲染的 Memory 差投影。下文除增益、数量外单位均为 µm，r 为 GT 减先验的 X。124 个 PP 输出与 D 最大差 0，逐项加和与 q_PP−r 最大差 1.14×10⁻¹³。

- 渲染项为 q_TT，表示完整 GT 条件下实测与渲染差在 X 探针上的投影。
- 纯 X 项为 q_PT−q_TT−r，含幅度失真。
- 另五轴项为 q_TP−q_TT，测量 X 已准确时的串扰。
- 交互项为 q_PP−q_PT−q_TP+q_TT，表示串扰随 X 条件的变化。

### 误差分解与逐项移除

各项列依次为有符号均值 / 绝对均值 / 绝对中位数。最后一列按前四项顺序，分别在每帧从实际误差中只减去该项，再算 MAE。这是代数诊断，不能视作可部署校正或相加的贡献比例。

|偏移 mm|Encoder|渲染项|纯 X 项|另五轴项|交互项|PP 后 MAE|分别去掉一项后的 MAE|
|---|---|---|---|---|---|---|---|
|正常|current|0.04/0.19/0.13|-38.56/67.60/56.36|-233.76/273.67/277.69|59.91/68.76/63.44|281.79|281.78/214.19/32.90/341.27|
|正常|random71|-0.05/0.12/0.09|-19.70/46.97/42.08|-5.65/72.77/47.98|7.68/32.48/30.18|112.47|112.45/66.70/47.97/119.39|
|正常|random72|0.03/0.15/0.12|-16.81/52.97/44.09|70.23/73.84/39.34|-26.29/39.41/39.90|81.13|81.16/44.18/53.57/89.06|
|正常|random73|-0.06/0.21/0.13|-12.36/48.29/44.58|-67.62/115.58/110.37|-7.07/24.49/28.81|159.57|159.41/112.75/45.88/162.58|
|0|current|-0.29/0.33/0.34|-15.98/50.91/50.57|-191.76/247.47/257.87|48.42/49.42/26.02|229.96|229.83/200.95/32.16/276.61|
|0|random71|-0.30/0.31/0.38|-4.34/39.89/41.99|-0.72/79.65/65.52|14.54/25.21/27.33|106.67|106.46/68.10/31.02/118.43|
|0|random72|-0.27/0.34/0.29|-1.08/43.40/38.62|55.87/64.35/22.76|-9.53/17.98/13.00|87.22|87.30/46.36/36.86/96.54|
|0|random73|-0.21/0.22/0.17|-0.48/35.26/26.94|-60.62/109.46/108.50|3.87/20.03/18.42|140.52|140.36/106.09/35.63/144.04|
|−1|current|0.56/0.91/0.89|593.18/593.18/616.91|-42.95/75.67/81.81|-114.22/114.22/93.62|436.56|436.01/156.62/479.51/550.78|
|−1|random71|0.29/0.74/0.66|482.31/482.31/493.65|12.63/43.30/27.70|54.32/60.74/32.83|549.55|549.26/73.31/536.92/495.23|
|−1|random72|0.57/0.88/0.79|364.19/364.19/375.75|50.92/81.38/53.07|83.22/87.57/59.29|498.90|498.33/134.71/447.98/415.67|
|−1|random73|-0.28/0.53/0.45|482.02/482.02/465.84|-9.79/49.47/15.16|-20.61/69.65/74.02|451.33|451.61/83.51/461.13/471.94|
|+1|current|0.00/0.19/0.20|-321.19/321.19/368.65|-270.27/321.63/421.36|150.04/150.04/184.92|441.43|441.43/197.16/171.15/591.46|
|+1|random71|0.04/0.08/0.05|-414.67/414.67/405.01|24.79/68.76/48.70|-13.00/29.12/20.40|402.84|402.88/66.40/427.63/389.84|
|+1|random72|-0.03/0.19/0.15|-468.79/468.79/464.24|84.92/84.92/45.94|-51.29/51.29/37.70|435.19|435.15/33.95/520.11/383.90|
|+1|random73|-0.01/0.29/0.18|-474.39/474.39/468.13|-37.75/91.41/105.69|-17.75/48.03/38.96|529.89|529.88/107.14/492.14/512.14|

正常组 current 的纯 X 项与另五轴项 14/14 同向，交互与另五轴项 13/14 反向。单独扣掉另五轴项后 MAE 为 32.90，但真正把另五轴换成 GT 会同时移走交互项，PT 的 MAE 为 67.60。−1 mm 纯 X 欠修正，另五轴与交互合计平均补了 157.17，反而令 PP 优于 PT。+1 mm 则相反，另五轴与交互合计平均少推 120.23。两端扣掉交互项都使每帧变差。

同 seed 比较绝对误差，正常组 current 的串扰小于 random71/72/73 的次数分别仅 1/14、2/14、1/14。+1 mm 纯 X 项逐个对照均 6/6 更小，−1 mm 均 0/5 更小。−1 mm 总误差却分别 5/5、5/5、3/5 更小。正端纯 X 响应增强、负端减弱，未见稳定的全面收益。各 Encoder 配各自探针，不能单独估计训练的因果效应。

### 零点和方向

current 的 PT 直接用 GT 其余五轴；纯 X 响应另扣 TT。方向要求输出沿目标超过 1 µm，增益按帧取响应/r 后均值，仅对 |r|>50 的样本计算。TP、TT 的目标均为零。

|偏移 mm|帧数|先验 MAE|PP 方向正确|PT 方向正确|PT 后 MAE|纯 X 方向正确|纯 X 增益 (n)|TP 绝对均值|TT 绝对均值|
|---|---|---|---|---|---|---|---|---|---|
|正常|14|113.54|1|12|67.60|12|0.40 (11)|273.67|0.19|
|0|6|85.48|2|5|50.81|5|0.39 (4)|247.60|0.33|
|−1|5|954.95|5|5|593.74|5|0.38 (5)|75.80|0.91|
|+1|6|993.63|6|6|321.19|6|0.68 (6)|321.70|0.19|

上一轮相同 RGB 数学零点为 124/124 精确零。本轮完整 GT 渲染与真实 RGB 并不完全相同，正常、0、−1、+1 四组有效像素有任一通道变化的平均比例为 0.044%、0.029%、0.539%、0.053%。current 的 TT 最大绝对值为 1.71。此处只能约束仿真代理在该读出方向上的差异。

按上一轮 |r|≤50 分层，正常 3 帧的 PP、TP、PT、TT 平均绝对输出依次为 222.10、289.77、3.29、0.15，0 mm 两帧为 240.69、258.16、1.17、0.40。两组 PP 都没有缩小误差。实际 X 很接近正确时，另五轴不准仍会造成高幅误推。

<details>
<summary>current 逐 seed 分解，带符号，四舍五入前验证恒等式</summary>

|偏移 mm|seed|r|PP|渲染|纯 X|另五轴|交互|PP−r|
|---|---|---|---|---|---|---|---|---|
|正常|1972000|103.73|-233.22|-0.03|-99.94|-347.04|110.05|-336.95|
|正常|1972001|8.87|-235.46|0.14|-6.31|-248.49|10.32|-244.34|
|正常|1972003|134.53|-154.84|-0.09|-44.20|-277.08|31.99|-289.37|
|正常|1972004|-228.76|-9.94|0.12|183.09|97.55|-61.95|218.82|
|正常|1972006|37.56|-179.70|-0.04|-36.16|-257.60|76.54|-217.27|
|正常|1972007|62.24|-201.71|-0.04|-64.74|-313.84|114.67|-263.95|
|正常|1972008|107.90|-225.48|-0.50|-104.46|-340.31|111.89|-333.38|
|正常|1972009|125.62|-144.60|0.17|-35.55|-263.55|28.70|-270.22|
|正常|1972010|49.89|-251.13|-0.27|-55.42|-363.04|117.71|-301.03|
|正常|1972011|-162.34|104.76|0.21|20.15|181.81|64.94|267.10|
|正常|1972012|157.78|-151.88|0.77|-68.10|-291.13|48.81|-309.65|
|正常|1972013|138.57|-118.69|-0.07|-57.30|-242.73|42.84|-257.26|
|正常|1972014|130.38|-209.00|-0.03|-118.77|-328.84|108.26|-339.38|
|正常|1972015|141.37|-154.97|0.22|-52.16|-278.31|33.92|-296.34|
|0|1973000|182.92|-145.68|-0.33|-97.68|-355.18|124.59|-328.60|
|0|1973001|-3.14|-243.17|-0.69|3.64|-239.98|-2.99|-240.03|
|0|1973003|-143.21|-163.41|0.00|62.06|-98.91|16.65|-20.20|
|0|1973004|-74.68|136.36|-0.50|39.09|167.13|5.32|211.04|
|0|1973005|93.20|-232.75|-0.35|-89.29|-347.87|111.56|-325.95|
|0|1973007|15.74|-238.21|0.11|-13.72|-275.75|35.40|-253.95|
|−1|1973000|-839.12|-459.23|-0.89|479.55|-5.37|-93.39|379.90|
|−1|1973001|-1023.04|-585.48|1.23|616.91|-86.96|-93.62|437.56|
|−1|1973004|-980.20|-372.17|1.71|672.72|81.81|-148.21|608.03|
|−1|1973005|-927.35|-611.93|0.14|523.19|-168.45|-39.47|315.42|
|−1|1973007|-1005.01|-563.10|0.59|673.53|-35.78|-196.42|441.92|
|+1|1973000|1182.70|516.58|-0.19|-435.17|-442.10|211.33|-666.12|
|+1|1973001|997.02|390.27|0.08|-363.35|-450.08|206.60|-606.75|
|+1|1973003|747.83|638.58|0.27|-167.47|-14.74|72.69|-109.26|
|+1|1973004|924.92|891.98|0.20|-205.52|154.08|18.30|-32.93|
|+1|1973005|1093.45|481.76|-0.37|-373.95|-400.62|163.25|-611.70|
|+1|1973007|1015.86|394.07|0.02|-381.70|-468.17|228.06|-621.79|

</details>

### 三点响应曲线与参考点

在 1973000、1973001、1973004、1973005、1973007 各自的零偏移帧固定 low、夹爪和传感器条件，统一减相同 P 的渲染 Memory。依次输入三档原 RGB、同条件完整 GT 渲染、同条件仅改实测 X 的先验渲染。原 RGB 自带各次采集条件，前两者之差也可能含开度变化。用实测 X 算 w=(x₀−x₋)/(x₊−x₋)，中点偏差为 y₀−[(1−w)y₋+wy₊]。各列为负端到中点增益 / 中点到正端增益 / 有符号中点偏差，末列为配对中点偏差之差的绝对均值。

|Encoder|真实 RGB|完整 GT 渲染|仅 X 变化渲染|真实与完整 / 完整与仅 X|
|---|---|---|---|---|
|current|0.380/0.679/-149.907|0.377/0.679/-151.888|0.543/0.790/-123.044|9.20/59.52|
|random71|0.407/0.590/-91.293|0.404/0.589/-92.359|0.457/0.557/-49.673|3.30/42.69|
|random72|0.491/0.530/-19.677|0.489/0.530/-20.178|0.531/0.481/24.620|2.89/44.80|
|random73|0.457/0.514/-29.126|0.454/0.513/-30.688|0.526/0.503/11.419|2.91/59.43|

current 仅变 X 时 5/5 中点仍偏低，三点不能证明连续曲线形状。另五轴变化影响个别 seed，但无法独自解释不对称。剩余弯曲属于 X 到 CAD 图像再到 Encoder 与固定线性读出的复合响应，无法进一步单独归给网络或渲染器。

以原抓持点 g=(0,0,39.5) mm 重新评价同一 PP，局部所需量为 r 加上 [(R_T−R_P)g] 的 TCP X 分量，不改标签或预测。下表给出 current。

|偏移 mm|原点 / 抓持点所需绝对均值|力臂绝对均值|目标翻号数|PP 绝对均值|方向正确数 原点 / 抓持点|MAE 原点 / 抓持点|
|---|---|---|---|---|---|---|
|正常|113.54/46.08|83.31|5|169.67|1/6|281.79/198.48|
|0|85.48/51.04|86.68|2|193.26|2/4|229.96/174.44|
|−1|954.95/1007.16|52.22|0|518.38|5/5|436.56/488.78|
|+1|993.63/988.93|102.20|0|552.21|6/6|441.43/436.73|

正常组改用抓持点评价时 14/14 更近，但仍有 198.48 的误差，负端反而变差。力臂能解释部分方向差异，不能证明探针学到的是局部位移。综合零点、串扰和正负曲线，下一步优先验证**多自由度几何解耦**，先单独隔离其余自由度对 X 的影响。当前四角组合不能定位其中某一轴，也未验证新的闭环控制收益。

### 复现和归档

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
# 复算时使用不存在的新目录
python -u scripts/grasp_x_residual_decomposition.py --output /tmp/grasp-x-decomposition-replay
```

正式目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-residual-decomposition-v1/`。config.json 与 run.log 记录输入、先验及运行检查。by_seed.csv 保存四套逐帧四角、误差、分量和移除结果，components.csv、responses.csv、geometry.csv 含完整和近零分组，curves.csv、curve_summary.csv 含 60 条三点曲线及汇总。Kit 仅用于静态渲染依赖，没有创建物理环境、训练、调整倍率或修改默认定位。

## 固定先验处 X 残差的局部几何解耦（grasp-x-local-decoupling-v1）

复用上一节两批交接首帧，正常回归 14 个，抓姿偏移 0 / −1 / +1 mm 各 6 / 5 / 6 个。每档按基础 seed 等权，重复出现的 seed 保留配对。GT 只用于事后评价和明确标注的反事实。未训练、重标定、调参或执行物理控制。

- A 沿用 217 个独立训练抓持的标定先验 P。B 使用本帧原始归档的完整触觉定位结果（几何 Top-8、两轮精化和重排），允许六维变化。B 的 X 变化统一相对 P 报告。
- C 用已冻结 coef_um 读出实测减 P 渲染的空间 Memory 差 d。D 读出同一个 d 在其余五轴响应张成空间的正交补上的分量。实现利用投影对称性，先投影 w。每套 Encoder 用各自的配套探针。
- E 只沿局部 X 方向做最小二乘。F 先将 X 方向投影到其余五轴的正交补，再按该向量的平方范数求解。两者均乘标定的 X 标准差，未使用监督探针系数。C–F 均只向 P 的 TCP 系 CAD 原点 X 写入一次结果。
- 局部方向只在 P 处计算。由训练标定文件直接读取标准差，XYZ 为 129.763 / 66.495 / 103.851 µm，Rx/Ry/Rz 为 0.088372 / 0.150020 / 0.111443°。旋转左乘，平移不动。每帧 P 和六轴正负共 13 个渲染输入供四个 Encoder 共享，各自保持原 CPU 单张 float32 前向，去掉机器人 token。正负 50,688 维向量之差的一半为 J 的一列，对应一个标准差。线性代数用 float64，薄 SVD 数值秩容差为最大维数乘机器精度乘最大奇异值。没有构造稠密投影矩阵。
- 以下 X 输出与误差单位为 µm，方向需同向且输出超过 1 µm。逐帧增益仅在所需 X 修正绝对值大于 50 µm 时统计。所有候选的监督标签保持原 CAD 原点定义。

### 逐轴归因（仅 C 的离线反事实）

分别固定 X 为 GT（T）或先验（P），遍历 Y、Z、Rx、Ry、Rz 的全部 32 个子集。按 TCP 系 Log(R_T R_Pᵀ) 的子集分量左乘 Exp，完整端点直接复用原四元数。Shapley 值按从先验换到真值所消除的 q 分摊，和为 q_TP−q_TT 或 q_PP−q_PT。两两交互用其余轴不同子集上的二阶差分，按子集大小等权、同大小内等权。交互指数用于描述，不能再加到 Shapley 和中。对 39.5 mm 抓持点的旋转引起的 X 位移也做相同分摊，方向为 GT 减先验。

current 各轴为有符号均值 / 绝对均值。扣除 Ry 力臂列为该轴 Shapley 值减去几何力臂位移后的绝对均值，仅对比尺度与方向。

|组|X|Y|Z|Rx|Ry|Rz|合计绝对均值|力臂三轴绝对均值|扣除Ry力臂|最大二阶交互绝对均值|
|---|---|---|---|---|---|---|---|---|---|---|
|正常|T|-1.3/11.2|3.3/11.0|-158.0/171.8|-31.8/52.5|-45.9/49.4|273.7|0.017/83.309/0.006|42.5|y_rx 90.9|
|正常|P|12.1/15.7|6.9/10.0|-150.3/160.1|10.3/26.7|-52.9/54.1|214.2|0.017/83.309/0.006|56.6|y_rx 96.2|
|0|T|5.8/20.4|3.9/6.9|-135.1/168.3|-17.6/54.9|-48.8/48.8|247.5|0.015/86.687/0.009|35.7|y_rx 112.7|
|0|P|12.6/12.6|4.6/6.0|-129.8/151.6|23.5/35.9|-54.1/54.1|200.8|0.015/86.687/0.009|53.4|y_rx 134.4|
|−1|T|7.2/9.8|15.5/16.1|-9.9/16.9|-8.1/30.6|-47.5/47.5|75.7|0.007/52.224/0.001|54.0|rx_rz 46.7|
|−1|P|8.4/8.4|4.8/5.5|-139.0/139.0|2.6/2.8|-33.9/33.9|157.2|0.007/52.224/0.001|54.8|rx_rz 88.9|
|+1|T|-19.6/19.6|-15.8/16.2|-175.6/211.9|-5.0/70.5|-54.2/55.8|321.6|0.019/102.206/0.010|32.6|rx_rz 126.9|
|+1|P|15.9/15.9|4.3/6.1|-129.3/150.9|38.1/50.6|-49.2/49.2|197.0|0.019/102.206/0.010|52.6|y_rx 101.9|

正常组固定 GT X 时 Rx 在 13/14 帧占最大绝对贡献，固定先验 X 时为 12/14。仅将 Rx 从 GT 换回先验，其余四轴仍准确，在两种 X 条件下的平均绝对响应分别为 184.6、141.9。Y 与 Rx 的交互也大。−1 mm 固定 GT X 时转为 Rz 平均绝对贡献最大，不能把正常组结论外推到全部初值。

正常组旋转力臂几乎全部沿 Ry 贡献，Ry 的 Shapley 符号与它在两个 X 条件下都 14/14 一致。但直接从总串扰扣除 Ry 几何位移后，绝对均值仍分别为 195.5、144.9。Rx 的力臂位移平均绝对值约 0.017，解释不了它的触觉读出响应。力臂仅作量级对照，没有把它当作补偿项。

### 局部可辨识性

31 帧的 124 个 J 均为秩 6，N 均为秩 5。下表是矩阵描述量在这批帧上的均值和范围，跨档重复不增加独立抓持数。ρ 为去除五轴空间后 X 响应保留的范数比例。时间为 CPU 共享 13 个候选的合法检查及 RGB 渲染、每套 Encoder 的实测加候选编码、矩阵诊断和四种读出共同求解。归因和事后评价不计入。

|Encoder|ρ均值及范围|条件数均值及范围|与 X 的余弦 Y/Z/Rx/Ry/Rz|六轴范数均值|渲染/编码/求解 ms|
|---|---|---|---|---|---|
|current|0.230 [0.208,0.250]|16.029 [14.176,20.001]|0.024/0.047/-0.037/-0.973/0.007|0.034/0.057/0.022/0.078/0.033/0.047|502.65/35.84/4.85|
|random71|0.176 [0.167,0.185]|11.525 [10.855,12.701]|-0.067/0.075/-0.046/-0.984/0.005|2.858/2.671/1.449/2.804/2.756/2.345|502.65/34.57/4.21|
|random72|0.223 [0.200,0.240]|9.509 [8.578,11.617]|-0.053/0.031/-0.033/-0.975/0.002|5.819/5.818/3.085/6.330/5.527/6.462|502.65/34.48/4.14|
|random73|0.239 [0.216,0.255]|8.661 [7.848,10.787]|-0.036/0.021/-0.005/-0.971/-0.128|3.960/3.810/3.218/4.153/3.615/3.535|502.65/34.70/4.13|

current 的 X–Ry 余弦约 −0.973，ρ 仅 0.230。它的 ρ 在相同帧上总是高于 random71、random72，低于 random73，整矩阵条件数更高。局部线性无精确退化，仍容易放大特征误差。不同 Encoder 特征尺度不同，不能用范数大小判优。X–Rx 在 P 附近的余弦接近零，实际原探针却易受 Rx 干扰。两者衡量的分别是局部方向的相似性和固定权重对有限位姿变化的读出。

### 定位结果

31 帧 × 18 种输出共 558 项，局部缺失、不可求解、非法输出均为 0。1,984 个归因组合全部合法，PP 复用 P。原探针四角与上轮结果在 10⁻⁶ µm 内一致，全部 496 个分解的最大闭合差为 2.28×10⁻¹³ µm。以下为 A、B 和 current 的 C–F。方向列为正确数/样本数，A 无更新。X 和 ADD 改善均相对同帧 A。B 的归档首帧 init_ms 在正常、0、−1、+1 组平均为 730、765、767、757 ms，含历史在线处理，不能与本次 CPU 联合诊断直接比较。A 不需要检索或网络推理。

|组|方案|X偏差|X MAE|方向|修正幅度|增益|平移 mm|旋转 °|ADD mm|X好/平/差|ADD好|
|---|---|---|---|---|---|---|---|---|---|---|---|
|正常|A|-57.7|113.5|0/14|0.0|0.000|0.171|0.168|0.136|0/14/0|0|
|正常|B|657.0|657.0|12/14|714.7|4.791|0.722|1.301|0.419|0/0/14|0|
|正常|C|-212.4|281.8|1/14|169.7|-1.364|0.309|0.168|0.258|1/0/13|1|
|正常|D|-51.2|143.0|5/14|40.7|-0.184|0.195|0.168|0.161|3/0/11|3|
|正常|E|-38.3|92.1|8/14|85.8|0.297|0.158|0.168|0.128|8/0/6|8|
|正常|F|-119.5|160.3|2/14|61.8|-0.438|0.209|0.168|0.170|2/0/12|4|
|0|A|-11.8|85.5|0/6|0.0|0.000|0.145|0.168|0.110|0/6/0|0|
|0|B|609.0|609.0|3/6|620.8|1.617|0.748|1.433|0.400|0/0/6|0|
|0|C|-159.6|230.0|2/6|193.3|-0.995|0.262|0.168|0.218|1/0/5|0|
|0|D|6.2|121.4|1/6|41.1|-0.463|0.174|0.168|0.139|1/0/5|0|
|0|E|-21.6|101.8|4/6|92.8|-0.054|0.143|0.168|0.102|3/0/3|3|
|0|F|-60.3|119.7|2/6|60.1|-0.182|0.180|0.168|0.143|1/0/5|2|
|−1|A|954.9|954.9|0/5|0.0|0.000|0.959|0.122|0.992|0/5/0|0|
|−1|B|432.4|432.4|5/5|522.6|0.548|0.526|0.541|0.332|5/0/0|5|
|−1|C|436.6|436.6|5/5|518.4|0.544|0.445|0.122|0.477|5/0/0|5|
|−1|D|668.5|668.5|5/5|286.4|0.300|0.674|0.122|0.707|5/0/0|5|
|−1|E|914.6|914.6|5/5|40.4|0.043|0.919|0.122|0.952|5/0/0|5|
|−1|F|575.5|575.5|5/5|379.4|0.396|0.583|0.122|0.616|5/0/0|5|
|+1|A|-993.6|993.6|0/6|0.0|0.000|1.000|0.204|0.995|0/6/0|0|
|+1|B|-194.2|423.0|6/6|799.5|0.854|0.601|1.058|0.450|6/0/0|6|
|+1|C|-441.4|441.4|6/6|552.2|0.579|0.478|0.204|0.460|6/0/0|6|
|+1|D|-441.8|441.8|6/6|551.8|0.570|0.461|0.204|0.451|6/0/0|6|
|+1|E|-833.0|833.0|6/6|160.7|0.168|0.841|0.204|0.835|6/0/0|6|
|+1|F|-975.4|975.4|4/6|31.3|0.021|0.982|0.204|0.977|4/0/2|4|

### 固定 P 处读出的四项分解

沿用上一节分解，在四角替换候选渲染时始终使用 P 处求得的同一读出。下表为 current 的平均绝对误差项及带符号纯 X 增益。最后一列先合并另五轴与交互再取绝对值。

|组|方法|渲染|纯X|另五轴|交互|纯X增益|另五轴与交互合计绝对均值|
|---|---|---|---|---|---|---|---|
|正常|C|0.19|67.60|273.67|68.76|0.397|214.2|
|正常|D|0.22|151.37|60.64|68.07|-0.343|39.6|
|正常|E|0.10|42.49|121.71|64.52|1.222|117.7|
|正常|F|0.34|139.59|118.74|105.22|-0.263|28.3|
|0|C|0.33|50.91|247.47|49.42|0.388|200.8|
|0|D|0.29|109.75|55.31|51.96|-0.282|32.0|
|0|E|0.01|30.54|128.15|51.99|1.103|114.5|
|0|F|0.61|104.89|112.51|94.49|-0.190|24.0|
|−1|C|0.91|593.18|75.67|114.22|0.381|157.2|
|−1|D|0.86|599.16|97.74|56.33|0.374|68.7|
|−1|E|0.13|996.98|15.31|97.72|-0.044|82.4|
|−1|F|0.59|564.10|45.09|50.80|0.409|22.0|
|+1|C|0.19|321.19|321.63|150.04|0.684|197.0|
|+1|D|0.17|467.47|165.93|168.68|0.544|25.7|
|+1|E|0.08|829.15|48.14|85.37|0.152|133.5|
|+1|F|0.10|943.30|104.31|79.14|0.056|32.1|

正常组 D 相对 C 有 13/14 个 X 误差下降，但相对 A 仅 3/14。−1 mm 的 D 相对 C 全部恶化，+1 mm 有 4/6 改善但均值略差。D 在正常与 0 mm 的串扰下降，同时纯 X 增益变负。F 在自身局部基上精确满足 X 标定尺度和五轴零响应，换成实际观测后，相对 E 的 X 误差在负端 5/5 改善，正端 0/6 改善。由此不能把正交化直接视为有效解耦。

### 四套权重及近零回归

每格为 X MAE（µm）/ ADD（mm），按每档同 seed 比较。随机 Encoder 的 C/D 使用各自既有监督探针，E/F 不用其系数。

|Encoder|方法|正常|0|−1|+1|
|---|---|---|---|---|---|
|current|C|281.790/0.258|229.961/0.218|436.564/0.477|441.425/0.460|
|current|D|142.962/0.161|121.357/0.139|668.546/0.707|441.804/0.451|
|current|E|92.138/0.128|101.833/0.102|914.591/0.952|832.975/0.835|
|current|F|160.289/0.170|119.668/0.143|575.523/0.616|975.425/0.977|
|random71|C|112.468/0.138|106.672/0.114|549.551/0.589|402.837/0.410|
|random71|D|110.459/0.147|105.121/0.136|567.956/0.607|430.301/0.437|
|random71|E|72.611/0.126|85.771/0.096|1027.666/1.065|887.598/0.890|
|random71|F|135.393/0.149|106.199/0.121|853.279/0.891|1030.326/1.032|
|random72|C|81.128/0.141|87.222/0.124|498.897/0.539|435.187/0.441|
|random72|D|113.654/0.149|101.348/0.133|475.791/0.516|474.315/0.479|
|random72|E|70.260/0.127|76.734/0.095|986.420/1.024|915.622/0.917|
|random72|F|111.725/0.137|91.336/0.116|774.148/0.813|1029.321/1.030|
|random73|C|159.573/0.159|140.519/0.123|451.334/0.492|529.889/0.535|
|random73|D|118.139/0.142|93.449/0.116|537.027/0.577|490.030/0.495|
|random73|E|75.917/0.124|89.094/0.095|934.659/0.972|1004.172/1.005|
|random73|F|100.971/0.133|96.259/0.121|889.333/0.927|1004.818/1.006|

按原 |r|≤50 µm 子集单列平均绝对修正和相对 A 的 X 改善数。

|组|方案|修正幅度|X MAE|改善数|
|---|---|---|---|---|
|正常|A|0.0|32.1|0/3|
|正常|B|448.6|416.5|0/3|
|正常|C|222.1|254.2|0/3|
|正常|D|52.2|53.4|0/3|
|正常|E|84.5|116.6|0/3|
|正常|F|31.2|63.3|0/3|
|0|A|0.0|9.4|0/2|
|0|B|515.9|509.6|0/2|
|0|C|240.7|247.0|0/2|
|0|D|20.1|13.8|1/2|
|0|E|102.4|108.7|0/2|
|0|F|27.1|33.4|0/2|

正常组 E 的 X 与 ADD 平均优于 A，但近零子集 0/3 改善。0 mm 的 E 平均 ADD 较低而 X 较差。标定 X 步长约 130 µm，±1 mm 所需修正约为其 7–8 倍，E、F 的跨幅度表现不稳定。current 的 C 在两端保持双向收益，但正常组严重误推。random72 的 C 是本批兼顾各档的一个描述性参照，正常组 12/14 比先验好、两端 5/5 和 6/6 改善，0 mm 仍没有同时改善平均 X 和 ADD。未预设跨档权重，不能事后挑选 Encoder 或宣布统一最优方案。

下一步优先研究几何约束残差 Decoder，针对 Rx 及 Y–Rx 交互约束近零 X 响应，同时检查 X–Ry 近共线下的双向增益。现有证据不支持默认加入硬投影，也没有隔离出需要重新预训练的证据。单帧结果没有验证闭环插入收益或历史表征作用。

### 离线复算

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python -u scripts/grasp_x_local_decoupling.py --output /tmp/grasp-x-local-replay
```

输出目录须不存在。正式缓存位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-local-decoupling-v1/`。config.json 与 run.log 保留输入及实际运行记录。coalitions.csv 的五位掩码从低位到高位依次为 Y、Z、Rx、Ry、Rz，1 取 GT。shapley.csv、geometry.csv、results.csv、components.csv 及对应汇总保存逐 seed 分配与交互、完整余弦和奇异值、位姿和解耦误差。missing.csv 记录局部候选或不可辨识读出缺失，非法输出见 results.csv。Kit 仅用于静态 CAD 渲染依赖。没有把 GT 组合、投影或局部最小二乘接入默认估计器或 Actor。

## 固定先验上的多尺度 X 与选择性干扰监督（grasp-x-selective-supervision-v1）

只拟合 4 套冻结 Encoder × 6 种零截距 Ridge 读出。源 round_30 的 current 与 random71/72/73 沿用 memory-qualification 的构造和核验。没有更新 Encoder、Decoder、Actor、Critic 或历史探针。上轮 31 帧是反复研究过的诊断集，设计干扰轴时参考了其既有归因，未将其样本用于本轮拟合、缩放或 λ 选择。

### 数据和预先固定的对照

原首帧库的 48 个 train 和 8 个 validation 各自提供 low、双指位置、reference、valid。217 个标定抓持只提供已锁定的先验 P 和标准差，和 48/8 的传感器上下文分开。监督观测为 Render(P+δ)，参考为 Render(P)，两侧输入共享同帧条件。TCP 系平移，SO(3) 左乘增量围绕 CAD 原点。只取首帧空间 Memory 差的 396×128 个数，排除机器人 token。标签是 CAD 原点 δx（µm）。这里改变的是合成观测，参考始终为 P，H0 与历史 C 即使幅度一致也有不同的样本构造和选模协议。

| 头 | X 档位（µm） | 允许的非 X 扰动 | 不同训练输入 | 加权前设计行 |
|---|---|---|---:|---:|
| H0 | 0、±50、±300 | 无 | 240 | 2160 |
| H1 | H0 加 ±750、±1250 | 无 | 432 | 3888 |
| H2 | 同 H1 | Rx | 1728 | 3888 |
| H3 | 同 H1 | Y、Rx | 3024 | 3888 |
| H4 | 同 H1 | Y、Z、Rx、Rz | 3672 | 3888 |
| H5 | 同 H1 | 再加 Ry | 3888 | 3888 |

每个抓持有零扰动及四对镜像偏差，与每个有符号 X 档位完全交叉。使用上一节训练标准差的 0、0.5、1 倍，沿上下文轮换独立、联合和正负组合。通过将未参与的轴置零产生各组，保留重复行权重。H4→H5 只放开 Ry。上下文与 X 档位等权，没有枚举全部五轴笛卡尔积。

按 memory_delta_probe 的零截距对偶公式，组内只用 train 求整体特征范数 RMS。重复行合并后按出现次数分配权重，总和均为 240（沿用 H0 不重复行数），输入及标签同时乘权重平方根。编码沿用 CPU 单张 float32，Gram 矩阵与求解用 GPU float64。λ∈{10⁻⁶,10⁻⁴,10⁻²,1,100}，同分取较大值。系数包含原始缩放，不额外标定。

八个验证上下文各 64 条，共 512 条。每个上下文内纯 X（8 条）、近零 X 加干扰（0、±25，30 条）、多轴联合（±150、±350，16 条）、大偏差（±1000，10 条）各占 25%，再等权平均。±1000 没有进入训练，但用于选 λ，不能当作未见验证结果。先保存所有 24 个头，再用历史真实仿真交接帧，以同帧 RGB 减 P 渲染做一次 X 修正。没有使用 GT 或其他抓姿的 RGB 生成修正。GT 仅用于评价和单列的 32×2 组合归因。

### 验证选模与未训练幅度

每个验证上下文四类 MAE 等权。λ 仅由验证集决定。下表每格为 λ / 平衡 MAE（µm），最后四列为 current 的分项 MAE。

|训练|current|random71|random72|random73|纯 X|近零|联合|大偏差|
|---|---|---|---|---|---|---|---|---|
|H0|0.01/312.5|1e-06/398.7|1e-06/385.0|1e-06/398.1|356.2|33.5|85.5|774.7|
|H1|1e-06/125.9|0.01/99.6|1e-06/122.6|0.0001/109.1|0.2|96.0|141.6|266.0|
|H2|0.01/79.9|1.0/103.1|1.0/105.1|1.0/98.7|2.9|42.1|82.0|192.6|
|H3|1e-06/90.1|1.0/107.3|1.0/106.3|1.0/98.9|0.5|38.3|76.0|245.8|
|H4|1e-06/90.3|1e-06/99.6|1.0/94.4|1.0/95.3|0.7|27.2|56.9|276.4|
|H5|0.0001/49.0|1e-06/55.4|1e-06/59.1|0.0001/61.1|4.1|31.5|71.5|88.8|

### 归档首帧定位

A–F 直接复用上一节逐帧记录。A 保持先验，B 为原几何检索、两轮 Decoder 与排序，C 为历史探针，D 为投影探针，E/F 是单轴/投影局部最小二乘。以下使用 current。X 偏差为估计减真值，X 和输出幅度为 µm，平移、ADD 为 mm。输出沿所需修正方向超过 1 µm 计正确。增益在 |r|>50 µm 时先逐帧取输出/r 再平均。好、平、差都相对 A。

|组|方法|X偏差|X MAE|方向正确|输出绝对均值|增益|平移|转角 °|ADD|X好/平/差|ADD好|
|---|---|---|---|---|---|---|---|---|---|---|---|
|正常|A|-57.7|113.5|0/14|0.0|0.000|0.171|0.168|0.136|0/14/0|0|
|正常|B|657.0|657.0|12/14|714.7|4.791|0.722|1.301|0.419|0/0/14|0|
|正常|C|-212.4|281.8|1/14|169.7|-1.364|0.309|0.168|0.258|1/0/13|1|
|正常|D|-51.2|143.0|5/14|40.7|-0.184|0.195|0.168|0.161|3/0/11|3|
|正常|E|-38.3|92.1|8/14|85.8|0.297|0.158|0.168|0.128|8/0/6|8|
|正常|F|-119.5|160.3|2/14|61.8|-0.438|0.209|0.168|0.170|2/0/12|4|
|正常|H0|-45.0|102.9|8/14|38.9|0.160|0.161|0.168|0.124|8/0/6|8|
|正常|H1|-248.9|315.9|1/14|204.6|-1.674|0.341|0.168|0.290|1/0/13|1|
|正常|H2|-34.8|110.8|8/14|40.2|0.057|0.170|0.168|0.135|9/0/5|10|
|正常|H3|-58.3|136.1|6/14|41.5|-0.128|0.186|0.168|0.146|7/0/7|6|
|正常|H4|-41.7|89.1|8/14|50.0|0.216|0.151|0.168|0.118|8/0/6|10|
|正常|H5|14.7|54.6|13/14|94.3|0.853|0.135|0.168|0.124|10/0/4|10|
|0|A|-11.8|85.5|0/6|0.0|0.000|0.145|0.168|0.110|0/6/0|0|
|0|B|609.0|609.0|3/6|620.8|1.617|0.748|1.433|0.400|0/0/6|0|
|0|C|-159.6|230.0|2/6|193.3|-0.995|0.262|0.168|0.218|1/0/5|0|
|0|D|6.2|121.4|1/6|41.1|-0.463|0.174|0.168|0.139|1/0/5|0|
|0|E|-21.6|101.8|4/6|92.8|-0.054|0.143|0.168|0.102|3/0/3|3|
|0|F|-60.3|119.7|2/6|60.1|-0.182|0.180|0.168|0.143|1/0/5|2|
|0|H0|-17.3|91.8|3/6|39.8|0.001|0.139|0.168|0.095|2/0/4|4|
|0|H1|-200.1|254.5|2/6|217.8|-0.999|0.291|0.168|0.246|1/0/5|1|
|0|H2|-25.2|101.9|4/6|37.7|0.078|0.154|0.168|0.111|3/0/3|4|
|0|H3|-25.0|147.0|2/6|64.0|-0.487|0.181|0.168|0.128|1/0/5|2|
|0|H4|-13.1|79.3|4/6|39.5|0.171|0.131|0.168|0.091|3/0/3|5|
|0|H5|31.6|56.2|4/6|46.8|0.368|0.118|0.168|0.102|3/0/3|3|
|−1|A|954.9|954.9|0/5|0.0|0.000|0.959|0.122|0.992|0/5/0|0|
|−1|B|432.4|432.4|5/5|522.6|0.548|0.526|0.541|0.332|5/0/0|5|
|−1|C|436.6|436.6|5/5|518.4|0.544|0.445|0.122|0.477|5/0/0|5|
|−1|D|668.5|668.5|5/5|286.4|0.300|0.674|0.122|0.707|5/0/0|5|
|−1|E|914.6|914.6|5/5|40.4|0.043|0.919|0.122|0.952|5/0/0|5|
|−1|F|575.5|575.5|5/5|379.4|0.396|0.583|0.122|0.616|5/0/0|5|
|−1|H0|672.2|672.2|5/5|282.7|0.298|0.678|0.122|0.711|5/0/0|5|
|−1|H1|-135.5|145.8|5/5|1090.4|1.144|0.183|0.122|0.153|5/0/0|5|
|−1|H2|-270.8|270.8|5/5|1225.8|1.290|0.291|0.122|0.258|5/0/0|5|
|−1|H3|-358.7|358.7|5/5|1313.7|1.383|0.373|0.122|0.339|5/0/0|5|
|−1|H4|-304.5|304.5|5/5|1259.5|1.327|0.322|0.122|0.289|5/0/0|5|
|−1|H5|-156.4|156.4|5/5|1111.4|1.161|0.192|0.122|0.165|5/0/0|5|
|+1|A|-993.6|993.6|0/6|0.0|0.000|1.000|0.204|0.995|0/6/0|0|
|+1|B|-194.2|423.0|6/6|799.5|0.854|0.601|1.058|0.450|6/0/0|6|
|+1|C|-441.4|441.4|6/6|552.2|0.579|0.478|0.204|0.460|6/0/0|6|
|+1|D|-441.8|441.8|6/6|551.8|0.570|0.461|0.204|0.451|6/0/0|6|
|+1|E|-833.0|833.0|6/6|160.7|0.168|0.841|0.204|0.835|6/0/0|6|
|+1|F|-975.4|975.4|4/6|31.3|0.021|0.982|0.204|0.977|4/0/2|4|
|+1|H0|-734.3|734.3|6/6|259.3|0.269|0.743|0.204|0.737|6/0/0|6|
|+1|H1|-197.1|287.7|6/6|796.6|0.824|0.312|0.204|0.260|6/0/0|6|
|+1|H2|343.0|343.0|6/6|1336.7|1.362|0.359|0.204|0.358|6/0/0|6|
|+1|H3|450.6|450.6|6/6|1444.2|1.477|0.463|0.204|0.463|6/0/0|6|
|+1|H4|742.8|742.8|6/6|1736.4|1.776|0.751|0.204|0.752|5/0/1|6|
|+1|H5|132.8|138.7|6/6|1126.4|1.140|0.180|0.204|0.171|6/0/0|6|

### 近零回归

沿用 |r|≤50 µm。每格为输出绝对均值 / X MAE（µm），正常 3 帧与 0 mm 2 帧分别统计。

|组|方法|current|random71|random72|random73|
|---|---|---|---|---|---|
|正常|H0|40.6/72.7|28.9/61.0|28.7/60.8|39.0/56.2|
|正常|H1|244.6/276.7|38.5/70.6|106.8/113.9|98.7/130.8|
|正常|H2|35.7/48.3|125.1/157.2|121.5/142.7|114.1/146.2|
|正常|H3|50.0/81.9|122.8/154.9|108.3/136.8|102.1/134.2|
|正常|H4|28.5/60.6|28.6/50.3|55.5/87.6|87.4/119.5|
|正常|H5|68.4/61.4|79.8/69.1|54.4/53.2|43.2/38.9|
|0|H0|48.9/55.2|49.3/55.6|40.4/46.7|45.0/51.3|
|0|H1|306.6/312.9|80.5/86.8|154.4/160.7|149.4/155.7|
|0|H2|60.8/67.1|216.9/223.2|221.4/227.7|180.6/186.9|
|0|H3|102.3/108.6|208.9/215.2|210.4/216.7|171.0/177.3|
|0|H4|44.7/51.0|49.1/55.4|118.8/125.1|150.0/156.3|
|0|H5|33.0/26.7|70.5/64.2|68.5/62.2|41.2/47.5|

### 真实首帧的四项分解和精确 Shapley 归因

以下仅作 GT 事后诊断。current 各项为平均绝对值（µm），各项不能按绝对值相加。纯 X 增益为 (q_PT−q_TT)/r，仍排除 |r|≤50 µm。后三列以 X 已准确为条件（q_TP−q_TT），分别为 Rx / Ry / Y×Rx 的平均绝对 Shapley 值或二阶交互指数。固定先验 X 的另一组归因与全部有符号结果保存在 CSV。

|组|头|渲染|纯X|另五轴|交互|纯X增益|Rx|Ry|Y×Rx|
|---|---|---|---|---|---|---|---|---|---|
|正常|C|0.19|67.6|273.7|68.8|0.397|171.8|52.5|90.9|
|正常|H0|0.10|43.5|82.6|36.8|0.614|41.8|68.7|18.2|
|正常|H1|0.27|51.8|301.2|38.6|0.529|168.5|63.3|34.8|
|正常|H2|0.56|28.7|81.9|44.3|0.874|26.5|69.8|13.9|
|正常|H3|0.37|19.5|121.0|25.6|0.862|18.1|72.5|15.9|
|正常|H4|0.55|16.6|75.5|23.5|0.851|6.7|78.8|13.9|
|正常|H5|0.89|52.9|57.0|46.2|0.739|14.3|43.5|37.7|
|0|C|0.33|50.9|247.5|49.4|0.388|168.3|54.9|112.7|
|0|H0|0.10|41.1|94.1|44.3|0.499|38.4|82.0|12.3|
|0|H1|0.25|44.8|266.7|47.6|0.482|162.5|74.0|31.2|
|0|H2|0.56|24.1|95.4|35.2|0.786|28.6|81.4|12.7|
|0|H3|0.40|25.9|148.7|32.9|0.712|21.4|82.3|22.8|
|0|H4|0.51|16.2|82.7|33.3|0.819|4.1|88.8|11.3|
|0|H5|1.08|34.1|45.3|77.8|0.919|10.6|48.2|26.4|
|−1|C|0.91|593.2|75.7|114.2|0.381|16.9|30.6|24.9|
|−1|H0|0.39|701.2|62.1|91.1|0.267|43.7|11.4|14.1|
|−1|H1|1.01|56.3|76.2|193.7|0.951|32.5|45.2|47.4|
|−1|H2|0.85|275.6|81.0|94.6|1.294|24.8|48.8|43.6|
|−1|H3|1.81|351.9|94.9|123.0|1.375|49.9|58.7|55.8|
|−1|H4|2.62|264.0|68.8|41.6|1.283|31.4|43.0|46.4|
|−1|H5|4.69|161.8|159.3|147.5|1.153|44.2|119.2|29.8|
|+1|C|0.19|321.2|321.6|150.0|0.684|211.9|70.5|65.6|
|+1|H0|0.11|749.9|62.8|78.5|0.238|42.1|9.7|55.5|
|+1|H1|0.16|55.8|359.5|145.1|0.965|199.4|123.2|208.7|
|+1|H2|0.44|352.8|176.2|144.5|1.357|96.9|162.1|265.4|
|+1|H3|0.41|457.5|302.5|203.2|1.464|57.4|214.6|289.7|
|+1|H4|0.54|726.7|258.2|206.7|1.742|19.8|265.6|355.7|
|+1|H5|1.01|91.7|159.4|163.0|1.068|18.1|149.5|92.2|

### 逐组配对及 Encoder 对照

X MAE 单位 µm。后三项为 current 相对 71、72、73 的同 seed 绝对 X 误差更小次数。相同头和相同组比较，不跨档累计独立样本数。

|组|头|current|random71|random72|random73|胜71/72/73|
|---|---|---|---|---|---|---|
|正常|H0|102.9|93.9|96.4|85.1|2/3/2|
|正常|H1|315.9|131.1|203.2|171.5|1/1/2|
|正常|H2|110.8|196.9|221.4|181.9|14/13/13|
|正常|H3|136.1|191.5|210.4|176.7|12/12/11|
|正常|H4|89.1|92.0|129.2|152.2|9/11/14|
|正常|H5|54.6|64.2|58.0|82.8|7/7/10|
|0|H0|91.8|89.7|86.8|82.5|3/2/0|
|0|H1|254.5|119.1|187.2|152.1|1/1/1|
|0|H2|101.9|184.2|206.5|163.8|5/6/5|
|0|H3|147.0|180.9|197.4|160.6|4/5/4|
|0|H4|79.3|84.0|125.1|143.5|5/5/6|
|0|H5|56.2|55.0|82.2|79.1|2/5/4|
|−1|H0|672.2|976.5|915.9|981.7|5/5/5|
|−1|H1|145.8|79.8|136.7|100.8|1/2/1|
|−1|H2|270.8|172.9|176.7|86.0|0/1/1|
|−1|H3|358.7|204.2|197.5|121.4|0/0/0|
|−1|H4|304.5|271.8|166.5|125.3|0/0/0|
|−1|H5|156.4|81.1|88.6|178.7|2/1/2|
|+1|H0|734.3|985.0|930.9|953.4|6/6/6|
|+1|H1|287.7|155.3|274.4|231.8|1/3/0|
|+1|H2|343.0|123.6|177.0|166.3|0/2/2|
|+1|H3|450.6|145.9|154.9|141.5|0/2/0|
|+1|H4|742.8|787.9|114.0|115.7|6/0/0|
|+1|H5|138.7|178.4|117.0|166.2|5/4/4|

相邻监督方案的 current 配对变化。每格为新方案的 X MAE 减旧方案的 X MAE / 新方案逐帧改善数。

|对照|正常|0|−1|+1|
|---|---|---|---|---|
|H0→H1|+213.0 / 1|+162.6 / 1|-526.4 / 5|-446.6 / 6|
|H1→H2|-205.1 / 13|-152.6 / 5|+125.0 / 0|+55.3 / 3|
|H2→H3|+25.3 / 6|+45.1 / 0|+87.9 / 0|+107.6 / 1|
|H3→H4|-47.0 / 12|-67.7 / 6|-54.2 / 5|+292.2 / 1|
|H4→H5|-34.5 / 11|-23.1 / 5|-148.1 / 5|-604.1 / 6|
**新头相对 A 的 ADD 改善、持平、恶化数**

|方案|正常|0|−1|+1|
|---|---|---|---|---|
|H0|8/0/6|4/0/2|5/0/0|6/0/0|
|H1|1/0/13|1/0/5|5/0/0|6/0/0|
|H2|10/0/4|4/0/2|5/0/0|6/0/0|
|H3|6/0/8|2/0/4|5/0/0|6/0/0|
|H4|10/0/4|5/0/1|5/0/0|6/0/0|
|H5|10/0/4|3/0/3|5/0/0|6/0/0|

**三种抓姿均合法的五个基础 seed，正负两端同时正确或同时改善**

|头|双向正确|两端 X 均改善|两端 ADD 均改善|
|---|---|---|---|
|H0|5|5|5|
|H1|5|5|5|
|H2|5|5|5|
|H3|5|5|5|
|H4|5|5|5|
|H5|5|5|5|

### 归因与边界

5,768 个不同合成输入（train 5,256、validation 512）全部合法。120 个 λ 候选完成验证后锁定 24 个头。真实诊断新增 744 个定位结果，加上历史 558 个，31 个抓持条件每个 42 项，无非法输出。1,240 条四项分解的最大闭合差为 2.28×10⁻¹³ µm。旧归因表每个 Encoder 仅含 C，汇总时显式标记。首次汇总发现历史和新 seed 键分别为字符串与整数，已统一从保存的逐帧文件分组并检查每组完整性，未重复训练或推理。

CPU 单张测时，P 的合法检查和一次共享 RGB 渲染平均 38.53 ms。current、71、72、73 各自编码观测和 P 平均 5.97、5.24、5.06、5.00 ms，六个头同时点积分别 0.109、0.094、0.086、0.081 ms。四套共享渲染，无法从这次联合计时独立估计单个头的微秒级开销。输出合法复查、GT 归因和 ADD 不计入，非在线控制周期测量。

- **H0→H1**。扩大监督范围使 current 的两端纯 X 增益由 0.267/0.238 到 0.951/0.965，大幅度的 5/5、6/6 误差降低，但正常组 13/14 恶化。只扩大 X 范围无法保持零点。
- **H1→H2**。加入 Rx 使正常组 Rx 串扰从 168.5 降至 26.5 µm，另五轴总串扰从 301.2 降至 81.9，纯 X 增益从 0.529 升至 0.874。近零误推减少，但两端增益过大。**H2→H3** 加入 Y 和联合扰动后，正常组 Rx 项继续下降，Y×Rx 二阶交互却从 13.9 升至 15.9，四档 X MAE 均上升。**H3→H4** 增加 Z 和 Rz 改善正常、0 和负端，正端过冲进一步加重。
- **H4→H5**。加入 Ry 后 current 四档平均 X 误差均下降，负/正端纯 X 增益从 1.283/1.742 回到 1.153/1.068，实际增益 1.161/1.140。正常组 Ry 项降低，但纯 X 增益从 0.851 降至 0.739，Rx 与 Y×Rx 项反弹。负端 Ry 项从 43.0 升到 119.2。大偏差的收益不能解释为所有干扰均已消除。各头按同一协议独立选择 λ，差异反映监督方案和选模的共同作用。
- **统一方法的验收**。current H5 正常/0 的平均 X 与 ADD 均低于固定先验，但 0 mm 仅 3/6 改善。两档起始 |r|≤50 µm 的 3 和 2 帧无一改善，原 MAE 32.1 和 9.4 升至 61.4 和 26.7。±1 mm 两档所有合法帧 X 与 ADD 都优于 A 和 B，五对抓持全部双向正确，仍有过冲。1973001 正端所需 +997.0，输出 +991.9，误差 5.1 µm；1973004 正端仍有 336.2 µm。不能宣称所有目标通过。
- **表征与读出**。H5 正常组 current 的 Rx 项为 14.3，对照 27.3、30.4、14.9，另五轴总串扰 57.0，对照 112.6、75.4、54.1。负端 current 的总串扰 159.3 高于三个对照。验证集 current H5 最低，真实负端 H5 的 random71/72 均更准，正端 random72 也更准。没有稳定的训练表征优势。监督分布可显著改变同一线性读出的行为，现有数据没有单独证明线性容量不足。下一步优先在 H5 数据和冻结 Encoder 下做残差读出架构对照，重点检验能否守住近零并保留两端增益，暂不优先开展表征预训练。此处只给出建议。
- 31 帧与基础 seed 多次复用，不能视为独立泛化测试。比较的是历史物理观测上的单帧估计，不能推断闭环插入收益、时序 Memory 价值或真实硬件表现。工作权重和默认路径保持不变。

<details>
<summary>逐 seed 绝对 X 误差（µm），各档共享 seed 保留原编号</summary>


current

|偏移|seed|A|B|C|H0|H1|H2|H3|H4|H5|
|---|---|---|---|---|---|---|---|---|---|---|
|正常|1972000|103.7|412.4|337.0|135.2|381.0|103.7|184.2|125.4|32.3|
|正常|1972001|8.9|507.8|244.3|49.8|297.7|74.1|77.2|44.0|27.7|
|正常|1972003|134.5|717.7|289.4|79.4|346.6|77.2|167.3|88.1|24.9|
|正常|1972004|228.8|1091.7|218.8|212.9|212.8|362.9|284.5|155.8|165.5|
|正常|1972006|37.6|278.2|217.3|98.9|220.8|50.2|37.3|81.4|88.8|
|正常|1972007|62.2|569.1|264.0|76.2|295.2|105.2|94.5|120.3|76.2|
|正常|1972008|107.9|754.0|333.4|104.6|356.6|105.7|95.8|78.8|32.8|
|正常|1972009|125.6|727.4|270.2|62.4|335.2|80.2|116.5|50.7|19.1|
|正常|1972010|49.9|463.4|301.0|69.5|311.6|20.6|131.3|56.5|67.6|
|正常|1972011|162.3|815.5|267.1|192.4|255.6|169.3|260.1|175.8|123.2|
|正常|1972012|157.8|694.5|309.7|100.3|374.7|93.6|137.3|64.5|19.2|
|正常|1972013|138.6|722.3|257.3|72.3|320.2|109.5|95.6|68.0|2.1|
|正常|1972014|130.4|732.8|339.4|101.5|355.3|116.7|101.7|86.3|60.5|
|正常|1972015|141.4|710.9|296.3|84.8|358.8|82.3|122.1|51.6|24.7|
|0|1973000|182.9|675.5|328.6|121.1|385.3|160.3|178.5|98.6|42.9|
|0|1973001|3.1|519.0|240.0|46.0|300.5|53.1|125.4|47.3|31.7|
|0|1973003|143.2|1011.8|20.2|107.8|4.3|186.9|190.3|110.4|133.1|
|0|1973004|74.7|179.3|211.0|115.8|163.0|43.3|175.7|88.4|76.9|
|0|1973005|93.2|768.1|325.9|95.9|348.3|86.6|120.3|76.5|31.1|
|0|1973007|15.7|500.3|254.0|64.4|325.4|81.1|91.8|54.8|21.8|
|−1|1973000|839.1|379.6|379.9|555.4|149.2|375.3|456.5|451.1|63.2|
|−1|1973001|1023.0|442.4|437.6|735.1|106.5|278.2|311.8|254.7|243.4|
|−1|1973004|980.2|534.1|608.0|716.3|25.9|120.5|228.4|168.7|25.2|
|−1|1973005|927.3|347.7|315.4|629.6|258.9|346.3|488.6|402.8|216.0|
|−1|1973007|1005.0|458.0|441.9|724.7|188.7|233.9|308.3|245.4|234.2|
|+1|1973000|1182.7|433.3|666.1|930.6|339.5|310.3|439.3|695.7|164.6|
|+1|1973001|997.0|254.2|606.7|761.7|410.3|232.7|215.8|666.4|5.1|
|+1|1973003|747.8|686.5|109.3|457.0|93.1|465.8|603.4|935.2|154.3|
|+1|1973004|924.9|548.3|32.9|642.3|178.8|484.0|782.4|767.0|336.2|
|+1|1973005|1093.5|344.0|611.7|833.4|292.0|370.8|451.1|721.5|159.2|
|+1|1973007|1015.9|271.6|621.8|780.8|412.4|194.6|211.5|671.0|12.5|

random71

|偏移|seed|A|B|C|H0|H1|H2|H3|H4|H5|
|---|---|---|---|---|---|---|---|---|---|---|
|正常|1972000|103.7|412.4|136.8|127.3|153.1|267.0|260.6|120.4|59.2|
|正常|1972001|8.9|507.8|42.0|54.0|74.6|211.8|205.7|46.8|13.9|
|正常|1972003|134.5|717.7|62.3|68.1|99.9|165.0|154.6|86.4|142.6|
|正常|1972004|228.8|1091.7|433.3|207.1|410.4|375.0|381.0|167.2|114.3|
|正常|1972006|37.6|278.2|30.3|73.0|59.8|86.3|94.7|69.9|32.1|
|正常|1972007|62.2|569.1|94.5|69.9|92.4|212.8|201.5|111.4|165.0|
|正常|1972008|107.9|754.0|94.7|91.6|103.9|185.7|177.9|84.2|6.4|
|正常|1972009|125.6|727.4|49.1|54.2|76.8|139.5|133.1|59.2|9.0|
|正常|1972010|49.9|463.4|62.4|56.0|77.5|173.7|164.3|34.3|161.3|
|正常|1972011|162.3|815.5|230.0|196.8|246.6|226.6|235.7|179.5|58.1|
|正常|1972012|157.8|694.5|90.9|89.3|121.7|186.0|176.2|77.6|30.5|
|正常|1972013|138.6|722.3|76.0|66.3|104.2|177.3|165.4|88.3|55.5|
|正常|1972014|130.4|732.8|97.2|88.6|108.8|180.4|170.9|95.3|0.8|
|正常|1972015|141.4|710.9|75.1|72.8|105.6|169.2|158.8|67.1|49.5|
|0|1973000|182.9|675.5|108.1|112.0|134.7|203.6|197.6|112.1|25.7|
|0|1973001|3.1|519.0|43.6|45.3|75.8|212.5|204.7|51.5|81.9|
|0|1973003|143.2|1011.8|251.3|116.6|225.7|182.7|180.8|88.0|126.0|
|0|1973004|74.7|179.3|96.2|117.3|90.4|94.6|104.3|112.8|50.0|
|0|1973005|93.2|768.1|84.2|80.9|90.4|178.3|172.6|80.4|0.1|
|0|1973007|15.7|500.3|56.7|65.9|97.8|233.8|225.6|59.3|46.4|
|−1|1973000|839.1|379.6|516.5|863.5|33.2|147.6|193.6|423.7|54.2|
|−1|1973001|1023.0|442.4|535.3|1042.8|90.0|170.6|220.8|231.9|14.1|
|−1|1973004|980.2|534.1|695.3|1004.7|227.2|81.6|35.5|130.0|49.6|
|−1|1973005|927.3|347.7|486.7|950.3|23.9|242.5|293.2|357.2|225.3|
|−1|1973007|1005.0|458.0|514.0|1021.1|24.4|222.2|277.8|216.2|62.4|
|+1|1973000|1182.7|433.3|525.2|1177.9|152.5|14.8|30.6|726.6|263.5|
|+1|1973001|997.0|254.2|451.3|994.7|200.5|120.8|48.5|712.3|28.3|
|+1|1973003|747.8|686.5|169.9|727.5|163.0|239.1|340.8|962.1|260.8|
|+1|1973004|924.9|548.3|358.3|907.9|122.4|182.5|286.0|842.9|202.5|
|+1|1973005|1093.5|344.0|444.3|1085.1|76.1|47.8|104.9|798.5|254.1|
|+1|1973007|1015.9|271.6|468.0|1016.7|217.4|136.2|64.6|684.8|61.4|

random72

|偏移|seed|A|B|C|H0|H1|H2|H3|H4|H5|
|---|---|---|---|---|---|---|---|---|---|---|
|正常|1972000|103.7|412.4|81.4|125.6|232.7|278.9|264.4|167.3|86.6|
|正常|1972001|8.9|507.8|2.9|49.9|151.4|211.3|201.0|107.9|19.9|
|正常|1972003|134.5|717.7|31.5|77.1|202.2|208.7|191.0|87.8|14.7|
|正常|1972004|228.8|1091.7|477.7|220.1|516.4|459.6|458.2|345.8|124.6|
|正常|1972006|37.6|278.2|1.9|76.4|26.7|21.2|32.2|74.7|44.2|
|正常|1972007|62.2|569.1|17.1|71.5|153.4|226.4|209.1|119.7|81.3|
|正常|1972008|107.9|754.0|41.0|89.5|184.9|229.5|211.6|116.0|58.9|
|正常|1972009|125.6|727.4|27.1|54.5|176.8|184.8|171.7|69.9|37.0|
|正常|1972010|49.9|463.4|1.7|56.1|163.4|195.6|177.3|80.0|95.6|
|正常|1972011|162.3|815.5|276.8|211.0|246.2|200.1|209.4|213.6|87.5|
|正常|1972012|157.8|694.5|57.3|91.1|220.4|228.7|213.4|111.3|9.2|
|正常|1972013|138.6|722.3|29.3|65.8|177.8|213.8|197.9|102.4|115.6|
|正常|1972014|130.4|732.8|49.1|86.4|190.6|230.5|214.5|119.6|6.4|
|正常|1972015|141.4|710.9|41.3|74.5|202.3|209.9|194.0|92.2|30.2|
|0|1973000|182.9|675.5|81.2|114.3|228.7|250.9|236.4|135.0|55.2|
|0|1973001|3.1|519.0|2.7|36.2|152.2|220.6|210.1|117.8|87.0|
|0|1973003|143.2|1011.8|303.6|109.8|316.9|267.7|262.6|190.0|175.6|
|0|1973004|74.7|179.3|90.3|120.8|80.2|50.1|56.3|74.9|110.0|
|0|1973005|93.2|768.1|28.4|82.3|176.2|214.9|195.7|100.4|28.2|
|0|1973007|15.7|500.3|17.0|57.3|169.1|234.8|223.3|132.3|37.4|
|−1|1973000|839.1|379.6|457.2|768.0|84.5|91.0|141.6|142.1|22.1|
|−1|1973001|1023.0|442.4|480.0|1004.9|138.0|166.8|194.4|162.5|63.1|
|−1|1973004|980.2|534.1|690.6|949.7|344.2|216.5|162.4|85.5|54.3|
|−1|1973005|927.3|347.7|416.8|874.1|55.5|248.7|287.1|263.0|142.2|
|−1|1973007|1005.0|458.0|449.8|982.9|61.5|160.6|202.0|179.3|161.1|
|+1|1973000|1182.7|433.3|523.9|1116.4|370.0|189.5|119.7|28.2|187.7|
|+1|1973001|997.0|254.2|455.8|949.6|458.4|326.3|236.1|143.5|42.9|
|+1|1973003|747.8|686.5|230.5|674.4|18.3|72.5|181.6|183.4|149.7|
|+1|1973004|924.9|548.3|492.4|840.3|51.7|11.2|105.5|115.8|51.9|
|+1|1973005|1093.5|344.0|434.7|1034.5|280.8|120.6|36.6|55.2|195.2|
|+1|1973007|1015.9|271.6|473.8|970.5|467.3|341.8|250.2|157.7|74.2|

random73

|偏移|seed|A|B|C|H0|H1|H2|H3|H4|H5|
|---|---|---|---|---|---|---|---|---|---|---|
|正常|1972000|103.7|412.4|208.3|101.5|199.3|225.4|216.0|193.5|98.6|
|正常|1972001|8.9|507.8|129.0|47.9|150.0|177.5|168.0|142.3|67.2|
|正常|1972003|134.5|717.7|158.3|55.5|151.0|145.6|143.1|115.8|25.6|
|正常|1972004|228.8|1091.7|264.0|185.3|313.6|307.7|326.7|290.3|148.3|
|正常|1972006|37.6|278.2|115.4|93.2|124.1|124.1|105.3|105.0|32.8|
|正常|1972007|62.2|569.1|104.1|62.4|135.2|193.2|180.8|152.1|34.3|
|正常|1972008|107.9|754.0|137.6|81.1|163.6|189.7|182.8|156.7|98.0|
|正常|1972009|125.6|727.4|140.3|42.3|128.0|126.2|127.3|95.3|95.4|
|正常|1972010|49.9|463.4|134.3|27.6|118.3|137.1|129.2|111.4|16.5|
|正常|1972011|162.3|815.5|243.3|199.3|284.0|257.1|241.5|237.1|128.3|
|正常|1972012|157.8|694.5|184.7|79.8|170.5|162.3|160.9|131.9|136.5|
|正常|1972013|138.6|722.3|116.9|73.8|152.5|173.5|168.3|133.9|42.7|
|正常|1972014|130.4|732.8|127.9|78.4|157.1|183.3|180.8|151.0|129.0|
|正常|1972015|141.4|710.9|170.1|62.6|154.0|144.3|142.5|114.1|106.6|
|0|1973000|182.9|675.5|180.6|114.5|197.9|198.5|196.1|162.1|117.8|
|0|1973001|3.1|519.0|135.9|38.8|140.3|173.0|164.5|144.3|24.9|
|0|1973003|143.2|1011.8|114.1|91.1|105.7|103.6|129.2|119.7|61.0|
|0|1973004|74.7|179.3|135.2|115.5|142.9|127.3|112.2|119.6|120.4|
|0|1973005|93.2|768.1|131.7|71.3|154.7|179.5|171.7|147.2|80.4|
|0|1973007|15.7|500.3|145.6|63.8|171.0|200.7|190.2|168.4|70.2|
|−1|1973000|839.1|379.6|427.6|846.2|102.9|21.9|89.9|91.1|22.6|
|−1|1973001|1023.0|442.4|439.8|1061.0|95.5|41.1|95.5|117.2|234.5|
|−1|1973004|980.2|534.1|583.3|997.9|257.6|147.7|83.9|66.9|108.5|
|−1|1973005|927.3|347.7|377.0|956.5|25.4|123.7|189.9|200.4|303.9|
|−1|1973007|1005.0|458.0|429.0|1046.6|22.6|95.4|147.5|151.1|223.9|
|+1|1973000|1182.7|433.3|669.4|1151.5|309.2|173.8|74.6|23.5|137.1|
|+1|1973001|997.0|254.2|584.9|949.1|374.5|264.8|169.6|124.6|5.7|
|+1|1973003|747.8|686.5|288.7|704.6|26.0|113.3|225.9|220.3|244.3|
|+1|1973004|924.9|548.3|457.8|890.4|34.0|44.6|176.9|173.1|420.4|
|+1|1973005|1093.5|344.0|585.4|1057.0|271.3|127.1|25.7|19.3|138.5|
|+1|1973007|1015.9|271.6|593.1|967.6|376.0|274.2|176.0|133.5|51.1|

</details>


### 复现

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
out=/tmp/grasp-x-selective-replay  # 首次运行须不存在
python -u scripts/grasp_x_selective.py prepare --output "$out"
python -u scripts/grasp_x_selective.py fit --output "$out"
python -u scripts/grasp_x_selective.py evaluate --output "$out"
```

正式缓存位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-selective-supervision-v1/`。config.json、poses.csv、design.csv 与 invalid.json 保存训练条件、位姿索引、实际权重来源与非法项。四份特征缓存、selection.csv、validation.csv、locked.npz 分开记录合成输入、全网格、选定模型验证预测、最终系数与尺度。diagnostic 下 results、summary、paired 保存真实逐帧、汇总及配对（当前行减参考行），components、shapley 及各自汇总记录四角分解与逐轴贡献，responses.npz 保存每个新头的全部反事实输出。沿用上一节候选表，因历史标量投影无法反推出新读出结果，共享重渲染并核对旧投影。Kit 仅提供静态渲染依赖，未启动物理任务、PPO 或额外训练。

## 冻结 Memory 上的一次与二次核 X 读出（grasp-x-nonlinear-readout-v1）

本轮只拟合四个二次读出。沿用 217 个训练抓持标定的先验、原 H5 的 48 个训练和 8 个验证上下文、3,888/512 份 CAD 合成特征。396×128 个空间特征按原顺序展平，真实观测减先验渲染，同一 low，不含末尾机器人 token。每个 Encoder 用原训练尺度除特征，令 G 为归一化向量的内积矩阵。L 使用 G，Q 使用 G 加逐元素平方。两者均无常数项，零输入实测输出为零。先构核再两侧乘样本权重平方根 S，求解 (SKS + λI)α = Sy，预测用 kᵀSα。沿用 H5 总权重 240，在 1e−6、1e−4、1e−2、1、100 中按四类等权 MAE 最小选取，同分取较大 λ。L 校验后直接用原 H5 系数。四套 L 的 λ 全部复现，512 条预测最大绝对差 3.82×10⁻⁷ µm 以内。新物理采集前已锁定所有读出和顺序。

### 合成验证

表中误差为 µm。pure 是纯 X，near 为近零含干扰，mixed 是多轴组合，large 是 ±1000 µm。±500 µm 没有直接进入训练或验证。

|Encoder|读出|λ|pure|near|mixed|large|等权|
|---|---|---:|---:|---:|---:|---:|---:|
|固定先验|零更新|—|587.50|16.67|250.00|1000.00|463.54|
|current|L|1e−4|4.08|31.52|71.49|88.84|48.98|
|current|Q|1e−2|4.83|22.07|54.99|47.18|32.27|
|random71|L|1e−6|2.11|38.65|74.85|105.95|55.39|
|random71|Q|1e−2|4.97|20.87|61.54|72.98|40.09|
|random72|L|1e−6|1.95|43.33|74.05|116.89|59.05|
|random72|Q|1e−6|0.96|37.77|67.74|50.03|39.13|
|random73|L|1e−4|3.14|27.08|66.43|147.79|61.11|
|random73|Q|1e−4|1.81|22.88|66.72|73.40|41.20|

### 物理首帧协议

使用 RTX 4090 D，原 00015 孔口、`oracle-near-hole-inserted-from-zero-v1/round_30.pt`、bounded-reference 与原验收保护。按 0、−0.5、+0.5、−1、+1 mm 顺序，每档依次运行 1974000–1974031。偏移叠加在闭合前 TCP X 抓持点，其他随机抽样不变。每项在 reset 前建目录占用，失败或中断不重试。只调用 `collect(initial_only=True)`。B 用原几何 Top-8、两轮 Decoder、原排序，B_X 只取 B 的 X，其他轴同 A 固定先验。全部方法共用同一物理首帧。L/Q 各自仅需一次先验渲染、两个首帧编码和一次 X 更新，B 的检索只为独立基线。GT 只用于事后误差和历史四角分解。

真实所需修正 r 是同帧 TCP 系 Plug CAD 原点 X 减先验 X。预测 u 与 r 同向且 |u| > 1 µm 才计方向正确，增益 u/r 仅统计 |r| > 50 µm，过冲为 max(0, sign(r)·(u−r))。分层按 |r| 的 [0,50]、(50,250]、(250,750]、(750,∞) µm。分档以合法交接为分母，跨档先在同一 seed 内平均，再做等权统计。没有交接的样本只进物理尝试表，不补零。ADD 沿用同一组 16,384 点。

### 独立交接测试

160 次尝试得到 144 个合法物理仿真首帧。抓取阶段单独报错 0，稳定窗口失败 10，交接验收失败 6。原定位与各读出在合法帧均无非法输出。1974001、1974026 没有合法交接，1974031 仅 −0.5 mm 合法，1974027 缺 +1 mm，1974029 缺 −1 mm。其余 27 个基础 seed 五档齐全。每次策略动作数为 0。

|预设 mm|交接/尝试|稳定失败/交接失败|实测 r 均值±标准差 µm|范围 µm|A|B 与 B_X|L|Q|Q 对 L 改善/持平/恶化|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|29/32|3/0|−5±131|−316 至 189|108.1|499.9|72.2|85.7|11/0/18|
|−0.5|30/32|1/1|−551±204|−1382 至 −311|551.1|367.8|113.0|119.2|13/0/17|
|+0.5|29/32|2/1|503±122|213 至 689|503.1|365.8|132.2|126.8|13/0/16|
|−1|28/32|2/2|−1023±136|−1322 至 −830|1022.6|484.9|138.6|123.7|13/0/15|
|+1|28/32|2/2|981±158|493 至 1190|981.4|349.6|234.7|180.0|23/0/5|

上表为 X MAE（µm），L/Q 默认 current。1974027 的 −0.5 mm 实测为 −1382 µm，保留在指定档，L/Q 误差分别为 511/558 µm。中间预设档并不保证每帧都处于合成训练的幅度范围内。

|预设 mm|读出|有符号偏差 µm|绝对误差中位/P90/最大 µm|判号正确|增益|平均过冲 µm|平移 mm|旋转 °|ADD mm|X 改善数对 A / B|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|L|37.0|50/143/306|26/29|0.572|4.9|0.141|0.180|0.114|23 / 26|
|0|Q|16.5|81/156/255|20/29|0.231|0.4|0.149|0.180|0.110|20 / 25|
|−0.5|L|38.6|101/233/511|30/30|0.972|37.2|0.170|0.205|0.128|30 / 22|
|−0.5|Q|23.4|111/216/558|30/30|1.005|47.9|0.178|0.205|0.138|30 / 22|
|+0.5|L|108.3|103/263/372|29/29|1.272|120.2|0.182|0.173|0.166|28 / 28|
|+0.5|Q|80.4|113/238/303|29/29|1.195|103.6|0.179|0.173|0.161|28 / 22|
|−1|L|−70.9|120/250/339|28/28|1.075|104.7|0.193|0.157|0.174|28 / 28|
|−1|Q|56.1|102/273/355|28/28|0.949|33.8|0.173|0.157|0.149|28 / 28|
|+1|L|227.9|236/422/508|28/28|1.258|231.3|0.267|0.191|0.244|27 / 24|
|+1|Q|138.8|168/331/450|28/28|1.162|159.4|0.221|0.191|0.193|28 / 26|

30 个有数据的 seed 等权时，A、B、B_X、L、Q 的 X MAE 分别为 628.6、410.0、410.0、135.3、124.3 µm，ADD 分别为 0.630、0.382、0.430、0.163、0.148 mm。固定其他轴后直接使用 B 的 X，ADD 反而增大。L 和 Q 在每个 seed 的可用档平均 X 误差均优于 A 和 B。Q 比 L 好 17/30，平均降低 11.0 µm。−1 mm 虽有均值收益，只有 13/28 帧改善。+1 mm 的改善更常见。

|实际绝对偏差分层 µm|帧/seed|A MAE|B MAE|L MAE|Q MAE|L/Q 平均绝对修正 µm|
|---|---:|---:|---:|---:|---:|---:|
|0–50|5/5|8.6|603.1|22.4|6.6|19.5 / 9.5|
|50–250|25/23|122.2|510.2|77.7|96.6|79.2 / 52.5|
|250–750|57/30|515.2|368.7|120.0|121.1|571.0 / 563.6|
|>750|57/29|1013.0|415.1|187.7|154.6|1123.2 / 1023.2|

最小档 Q 对 L 五帧均改善，但对零更新只改善 2/5。50–250 µm 档 Q 平均增益从 L 的 0.689 降到 0.308，较小的输出同时压低了需要的纠偏。27 个完整 seed 上，current L/Q 分别在 27/27 个 seed 随实际 X 严格单调，中间及大偏移的正负两侧判号均为 27/27。每 seed 五点斜率均值±标准差为 1.139±0.047 和 1.050±0.040，中间两档 X MAE 为 118.1 和 120.4 µm，大偏移过冲为 169.4 和 96.9 µm。斜率只作描述，未校准预测。

### 历史 31 帧回归与四角归因

四种候选中，PP 是部署可计算的先验输入。PT、TP、TT 只用于原有事后反事实分解。L 的四角预测逐项复现历史 H5，差值均在 10⁻⁶ µm 以内。表中每格 L → Q，误差项为平均绝对值（µm），各项在有符号空间相加才等于最终误差。

|条件|X MAE|观测与渲染|纯 X 误差|五轴串扰|交互误差|纯 X 增益|
|---|---:|---:|---:|---:|---:|---:|
|正常 14|54.6 → 84.9|0.89 → 0.19|52.9 → 59.6|57.0 → 30.8|46.2 → 56.9|0.74 → 0.50|
|零 6|56.2 → 73.4|1.08 → 0.13|34.1 → 48.9|45.3 → 19.3|77.8 → 32.5|0.92 → 0.43|
|−1 mm 5|156.4 → 84.2|4.69 → 0.28|161.8 → 95.6|159.3 → 19.4|147.5 → 125.6|1.15 → 0.90|
|+1 mm 6|138.7 → 123.9|1.01 → 0.16|91.7 → 152.4|159.4 → 64.0|163.0 → 221.3|1.07 → 0.85|

历史近零五帧的 A/L/Q MAE 为 23.0/47.5/32.1 µm，L/Q 绝对修正均值 54.3/24.8 µm。Q 减少了五轴串扰，但交互项在正常回归和正侧变大，且正常纯 X 增益下降。无法认定已经统一解耦。

### Encoder 配对与成本

|Encoder|新数据 L/Q MAE µm|L/Q ADD mm|current 对该 Encoder 的 X 胜数 L/Q（30 seed）|完整五档单调 L/Q（27 seed）|
|---|---:|---:|---:|---:|
|current|135.3 / 124.3|0.163 / 0.148|—|27 / 27|
|random71|126.2 / 119.3|0.162 / 0.145|14 / 11|27 / 27|
|random72|152.5 / 145.1|0.188 / 0.171|19 / 20|26 / 27|
|random73|147.8 / 128.8|0.172 / 0.157|20 / 15|27 / 27|

四者平均都受益，current 没有稳定领先。相同监督配合随机特征也可获得较好的位移读出，现有对照无法分配特征、CAD 输入与监督各自的因果份额，也不能评价时序学习。仍无充分证据优先启动新表征预训练。

当前实现按 seed 等权，CPU 单帧先验渲染及合法性检查 38.03 ms，两次 CPU 编码共 5.94 ms。current L 的 CPU 点积 0.032 ms，Q 的 GPU 双精度核读出含传输和取回 1.856 ms，合计 44.01 和 45.83 ms。B 初始化在线实测 681.61 ms（含 Mask 与检索），B_X 复用 B。计时不含物理采集，设备和流程不同，不能直接外推到真机周期。每套编码器参数与 buffer 2,062,848 字节。L 系数 405,504 字节。Q 系数及尺度 31,112 字节，另依赖 3,888 行支持特征，原 float32 为 788,299,776 字节，当前 GPU float64 常驻 1,576,599,552 字节。Q 在大偏移过冲上的优势可量化，但中间档没有稳定改善，暂不建议以这项存储代价替换 L。

下一项建议仅验证 **current H5 线性读出加固定先验的闭环插入**，与原定位同 seed 比较。此次只确认静态首帧收益，没有测得插入成功率、失跟恢复或控制安全收益。

### 复现和归档

在 `pose2insert` 环境中，正式缓存是 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-nonlinear-readout-v1/`。直接执行 `python scripts/grasp_x_nonlinear.py report` 可从已有 CSV 重建汇总及连续响应图，不启动仿真。已有帧的离线读出使用下方 evaluate，依赖上轮 H5 缓存。以下记录当时执行顺序，plan 按当时已有清单查重。原始顺序以正式 manifest.json 为准，已有尝试目录会被跳过。仅 capture 启动物理，不能通过重建目录重复原批次。

```bash
conda activate pose2insert
f=scripts/grasp_x_nonlinear.py
out=~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-nonlinear-readout-v1
python -u "$f" fit
python -u "$f" plan
python -u "$f" capture >>"$out/capture.log" 2>&1
POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python -u "$f" evaluate
```

`grid.csv`、`validation.csv`、`locked.npz` 分别保留全网格、验证预测与读出参数和支持样本索引。各档各 seed 的 record.json、frame.npz 及 attempts.csv 记录尝试与交接。handoffs、results、summary、pairs、paired、seed_delta 保留物理分母、逐帧读出、分层统计及配对差值。components 和 component_means 为历史诊断，curves、curve_means 和 continuous.png 为完整五档响应，storage 为推理存储。默认权重和推理入口不变。

## 原孔口固定先验与 H5 单次 X 修正闭环（grasp-x-h5-closed-loop-v1）

**H5 在 87 次合法交接后全部完成插入。** 0 和 −1 mm 三组成功集合相同。+1 mm 的 29 个共同合法配对里，固定先验 A 有 2 次滑移，原触觉定位 B 有 1 次滑移，H5 组 L 没有滑移。任务差异集中在三个回合，定位差异则在两侧普遍出现。

### 权重、路径与预算

锁定原孔口 `oracle-near-hole-inserted-from-zero-v1/round_30.pt`、217 个独立训练抓持的标定先验和 `grasp-x-selective-supervision-v1/locked.npz` 的 current_H5。与上一节 current_L 的 50,688 个系数及 λ 逐项相同。物理启动前复核上一节 1974000 的五档归档首帧，修正最大差 2.28×10⁻¹³ µm 以内，float32 控制位姿完全相同。没有加载 Q 的支持特征，没有拟合、校准或模型更新。

- A 使用 fixed_prior。B 使用 tactile_initial_hold，仅首帧做 2,528 项 CAD 几何检索、Top-8 两轮精化和原几何排序。L 为实验专用 h5_initial_hold，绕过检索和原 Decoder。复用同权重 CPU current Encoder，实际 RGB 和先验渲染 RGB 使用相同本体状态，空间 token 按 396×128 原顺序以 float32 作差，转 float64 后与已含缩放的系数点乘。只将结果以 µm 转 m 写入 TCP 系 CAD 原点 X，其他轴保留先验。控制不读取 GT、seed 或预设偏移。
- 三组从首帧定位后保持手内变换，真实观测、本体、上一条 TCP 指令和因果历史逐帧更新。当前传感器复检非法按原规则失败，无回退、重定位或后续修正。Actor 的 18D 输入与 Plug→TCP 力臂使用同一接受位姿。归档重算最大输入差 2.75×10⁻⁵ 以内，动作、参考、力臂、物理时刻和保持检查通过。钩子实测每个动作一次在线 Encoder 历史输出，三组总数分别 21,775 / 22,047 / 22,185。L 每个合法回合另有两次 CPU 编码，A/B 无此额外编码。每个合法回合 Decoder 次数为 0 / 2 / 0。逐回合核对冻结参数和 buffer。
- 4090 D 上按历史清单查重并预锁 1975000–1975031。按 0、−1、+1 mm，每档 A、B、L 依次独立进程，组内 seed 递增。闭合前在原随机 TCP X 放置点叠加偏移，保留其他抽样、稳定窗口、原孔口快速未插入交接、PGS 32/16、bounded-reference、OSC、原奖励和保护。共 288 次一次性尝试，顺序与清单一致，66,007 个策略动作。无重试、补样或调参。正式成功要求安全到达自然第 255 步且 inserted。首次 inserted 是过程指标。

### 物理结果与配对推断

每格为成功/尝试、成功/合法交接。每档三组交接状态逐 seed 一致。

|预设 X|A 固定|B 原定位|L H5|每组稳定窗口失败 / 孔口验收失败|A / B / L 动作数|
|---|---|---|---|---:|---:|
|0 mm|30/32，30/30|30/32，30/30|30/32，30/30|1 / 1|7650 / 7650 / 7650|
|−1 mm|28/32，28/28|28/32，28/28|28/32，28/28|2 / 2|7140 / 7140 / 7140|
|+1 mm|27/32，27/29|28/32，28/29|29/32，29/29|0 / 3|6985 / 7257 / 7395|
|合计（描述性）|85/96，85/87|86/96，86/87|87/96，87/87|3 / 6|21775 / 22047 / 22185|

共 9 次稳定窗口失败、18 次孔口验收失败。单独抓取报错、定位非法、碰撞、过载、超时未插入和其他提前终止均为 0。三次交接后失败均为 grasp_slip。未交接基础 seed 在 0 mm 为 1975011、1975022，−1 mm 另有 1975018、1975028，+1 mm 另有 1975025。保留每次 reset 的具体报错。

0、−1 mm 两项比较的双方共同成功数分别为 30、28，无单方成功。+1 mm 的 L 对 A 为双方成功 27、仅 L 成功 2，L 对 B 为双方成功 28、仅 L 成功 1。所有共同合法对照均无仅对照成功或双方失败，合法性不一致为零。

预定主指标只用 ±1 mm。在各基础 seed 内平均可配对合法的符号，再对有数据的 30 个 seed 等权。L 相对 A 为 **+3.33 个百分点**，相对 B 为 **+1.67 个百分点**。按基础 seed 有放回抽样 20,000 次（随机种子 1975000），95% 百分位区间分别为 [0, 8.33]、[0, 5.00] 个百分点。三组共同合法口径相同。若含全部 32 个 seed 的交接失败，差为 +3.13 和 +1.56 个百分点。稀少且单侧的不一致使经验区间无法反映未见的反向失败，intervals.csv 同存保守的有界均值区间。不能宣称稳定优越、无回归或统计等效。

### 交接与控制初态

87 个共同合法的 seed × 偏移中，85 个三组初态和 RGB 全同。稳定抓持后手内位姿均相同。差异均在 +1 mm，未删除。

|seed|偏离另两组的分支|手内平移 µm / 旋转 °|X 差 µm|Fixture 平移 µm / 旋转 °|开度差 µm|RGB 变化通道值数 / 最大灰阶差|
|---|---|---:|---:|---:|---:|---:|
|1975020|B 相对 A、L|2.466 / 0.00400|−2.446|6.495 / 0.00464|−0.00559|252 / 6|
|1975026|A 相对 B、L|0.349 / 0.00107|+0.332|4.621 / 0.00157|+0.00838|41 / 4|

三个成功分歧回合均无交接差异。全部 261 个合法两两对照的原 Plug 指令和实发 TCP 动作从第 1 步就分化。之后物理状态各自演变。

### 首帧定位

每档使用各分支自己的实际交接 GT。X 为估计减 GT，时间从当前帧观测入队至 Actor 前，含 Mask、历史和合法性复检，不含物理采集。首帧计时包含冷启动。

|偏移|组|X 偏差 / MAE µm|平移 mm|旋转 °|ADD mm|耗时 ms|
|---|---|---:|---:|---:|---:|---:|
|0|A|4.4 / 113.9|0.181|0.197|0.137|14.5|
|0|B|498.2 / 563.3|0.673|1.124|0.463|677.5|
|0|L|50.2 / 90.4|0.162|0.197|0.133|93.8|
|−1|A|988.7 / 988.7|0.996|0.139|0.997|14.5|
|−1|B|458.3 / 458.3|0.528|0.542|0.336|678.4|
|−1|L|−88.7 / 124.9|0.183|0.139|0.165|61.5|
|+1|A|−995.0 / 995.0|1.006|0.196|1.013|14.5|
|+1|B|−82.2 / 381.1|0.530|0.907|0.412|678.4|
|+1|L|215.3 / 219.2|0.262|0.196|0.242|60.8|

|L 条件|所需 / 实发修正均值 µm|方向正确|平均增益 / 分母|过冲数 / 过冲时均幅 µm|相对先验 X 改善 / 持平 / 恶化|
|---|---:|---:|---:|---:|---:|
|0|−4.4 / 45.8|22/30|0.267 / 22|4 / 50.0|19 / 0 / 11|
|−1|−988.7 / −1077.4|28/28|1.093 / 28|23 / 130.0|28 / 0 / 0|
|+1|995.0 / 1210.3|29/29|1.234 / 29|28 / 225.0|29 / 0 / 0|

方向沿用 1 µm 死区，增益只用实际所需幅度 >50 µm 的帧。过冲为沿所需方向超过目标的距离。相对 B 的 X 改善数为 27/30、28/28、27/29，ADD 改善为 30/30、27/28、24/29。实际初始偏差 ≤50 µm 的 8 帧均在 0 档，先验 MAE 20.8 µm，L 为 56.5 µm，6 帧恶化，8 帧均完成插入。近零误修正仍然存在。

### 共同成功回合与连续物理指标

以下先在每档保留三组共同成功的相同 seed。每格为 A / B / L。首次步数从 1 开始，插入深度为最浅边缘深度。手内变化取相对首帧的单回合最大值，再跨 seed 平均。

|指标|0 mm（30）|−1 mm（28）|+1 mm（26）|
|---|---:|---:|---:|
|首次 inserted 步|161.9 / 163.5 / 163.8|160.8 / 162.7 / 162.1|165.3 / 163.0 / 161.5|
|最终横向 mm|0.601 / 0.596 / 0.615|0.569 / 0.596 / 0.612|0.619 / 0.598 / 0.599|
|最终绝对轴向 mm|0.445 / 0.534 / 0.470|0.299 / 0.515 / 0.443|0.616 / 0.630 / 0.425|
|最终旋转 °|1.668 / 1.607 / 1.697|1.638 / 1.561 / 1.632|1.679 / 1.611 / 1.685|
|深度 mm|24.889 / 24.799 / 24.863|25.043 / 24.822 / 24.891|24.715 / 24.703 / 24.908|
|合力峰值 N|0.415 / 0.430 / 0.424|0.392 / 0.393 / 0.416|0.535 / 0.398 / 0.380|
|法向载荷和峰值 N|0.376 / 0.380 / 0.374|0.341 / 0.342 / 0.362|0.488 / 0.355 / 0.327|
|手内平移最大变化 mm|0.467 / 0.568 / 0.453|0.686 / 0.496 / 0.471|0.377 / 0.492 / 0.533|
|手内旋转最大变化 °|0.748 / 0.864 / 0.710|1.017 / 0.763 / 0.742|0.622 / 0.755 / 0.817|

0 和 −1 mm 的共同合法集与上表相同。+1 mm 计入滑移后，三组各 29 例，末态横向为 0.614 / 0.603 / 0.600 mm，绝对轴向 1.810 / 1.266 / 0.420 mm，旋转 1.721 / 1.596 / 1.657°，深度 23.520 / 24.068 / 24.914 mm。合力峰值 0.603 / 0.430 / 0.383 N，法向和峰值 0.551 / 0.384 / 0.330 N，手内最大平移 0.450 / 0.495 / 0.513 mm，旋转 0.739 / 0.750 / 0.792°。首次 inserted 仅在达到的 27 / 28 / 29 例上平均，分别为 165.5 / 162.9 / 161.4 步。另按两两共同成功统计，+1 mm 的 L 相对 A 在 27 对中有 21 对合力峰值下降，平均降低 0.178 N。相对 B 在 28 对中有 13 对下降，平均降低 0.021 N。未观察到跨档一致的减载或加速。

### 逐回合证据

下表列出三例成功分歧和四例反向证据，每格均为对照 → L。输入为 Actor 第一维，指令为首步归一化 X。手内运动为 CAD 原点最大平移，未用它替代原抓持点保护判据。

|偏移与 seed|对照|X 有符号误差 µm|输入|Plug X|实发 TCP X|合力峰值 N|手内运动 mm|结果|
|---|---|---:|---:|---:|---:|---:|---:|---|
|+1 1975023|A|−1143 → 227|−5.79 → 3.34|0.0300 → 0.0131|0.0196 → 0.0044|1.159 → 0.275|1.227 → 0.249|47 步滑移 → 255 步成功|
|+1 1975024|A|−1126 → 151|−6.48 → 2.03|0.0263 → 0.0105|0.0129 → −0.0014|1.044 → 0.345|1.329 → 0.279|53 步滑移 → 255 步成功|
|+1 1975019|B|−549 → 203|−1.01 → 4.02|0.0223 → 0.0076|0.0117 → −0.0018|1.379 → 0.600|1.023 → 0.491|117 步滑移 → 255 步成功|
|−1 1975007|A|1079 → −141|8.11 → −0.02|0.0110 → 0.0260|0.0024 → 0.0161|0.327 → 0.879|0.417 → 0.313|均成功|
|0 1975005|B|643 → −81|3.89 → −0.92|0.0116 → 0.0207|0.0016 → 0.0092|0.584 → 0.982|0.400 → 0.319|均成功|
|+1 1975015|A|−657 → 642|−4.31 → 4.34|0.0272 → 0.0112|0.0163 → 0.0019|0.332 → 0.423|0.499 → 0.721|均成功|
|0 1975028|A|−18 → 98|−3.43 → −2.65|0.0215 → 0.0201|0.0115 → 0.0102|0.249 → 0.380|0.824 → 0.533|均成功|

1975019 的固定先验也能成功，X 误差大小不足以单独解释失效。1975015 只需 +657 µm，L 给出 +1299 µm。1975028 只需 +18 µm，L 给出 +116 µm。两例均见载荷升高，未导致正式失败。没有 L 失败且对照成功的案例。定位改善会改变控制动作，无法据此锁定单一轴或单一时刻为滑移原因。

H5 首帧保持支持了当前 87 个有效回合。扩大偏移后，主要可见的端到端损失仍来自抓持与交接。定位读出有继续研究的闭环依据，重点问题是近零误修正及正端过冲。这里只检验当前分布、冻结 Actor 和首帧保持，不能证明持续跟踪在其他任务无用，也无法单独确认 Encoder 的训练收益或 Actor 的适应上限。

### 入口与交付

```bash
conda activate pose2insert
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 POSE_DIAGNOSTIC_DEVICE=cpu
f=scripts/grasp_x_h5_closed_loop.py
# 以下两条是已执行的锁定与有界物理入口，正式清单已全部消费
python -u "$f" check
python -u "$f" evaluate
# 已有归档只执行这一条，不创建物理回合
python -u "$f" report
```

正式目录 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-h5-closed-loop-v1/`。manifest.json 锁定来源、配置、顺序、核验和主要比较。分批日志记录 EVAL_ATTEMPT，按档位/组/seed 目录保存 record.json 和 eval_*.npz，目录在 reset 前占用，已开始条目不重试。evaluation.csv、summary.csv、strata.csv 保留实际指标，pairs.csv、contrasts.csv、matched.csv、success_pairs.csv、success_deltas.csv 区分两两和三组共同分母，cluster.csv 与 intervals.csv 保留跨档配对结果。cases.csv 保存成功分歧、定位更准但峰值升高、过冲和近零恶化的逐对证据。未更换工作权重或默认推理路径，未训练、未引入额外感知或恢复分支。

## 插入期间的 H5 历史回放（grasp-x-h5-temporal-replay-v1）

复用上节全部合法交接。轨迹来源 A（固定）、B（原触觉）、L（H5）各 87 条，0 / −1 / +1 mm 各 30 / 28 / 29 条。各来源共用同一批基础 seed。每条有 n 个动作、n+1 个观测。只重放 [0,n) 的真实双侧图、当前夹爪、reference、valid 和 low（含实发上一 TCP 动作）。合计 66,007 个动作前观测。对齐动作、上一命令、物理时钟和子步数。动作后的末观测仅单独核对保护触发，绝不参与估计和误差统计。原 258 次成功和 3 次滑移均来自上节，新增物理尝试、动作和参数更新均为零。

### 先看运动，再看读出

以每条轨迹交接 GT 为零点。TCP 系平移差，旋转取 Log(Rₜ R₀ᵀ)，抓持点为 p + R·[0,0,39.5 mm]ᵀ。抓持点 ΔX 减 CAD 原点 ΔX 是旋转力臂项。ADD 沿用同一 16,384 点完整 CAD。下表是 L 来源，各轴为逐帧绝对变化的回合均值，峰值和末动作前值也先逐回合计算再平均。长度 µm，角度 °。

|偏移 mm|原点 XYZ|Rx / Ry / Rz|抓持点 XYZ|原点 X 峰值 / 末值|力臂 X|相对首帧 ADD 均值 / 峰值|
|---|---|---|---|---|---|---|
|0|134.4 / 77.4 / 14.1|.104 / .199 / .108|10.5 / 8.7 / 14.5|426.3 / 414.7|137.4|75.9 / 204.5|
|−1|146.6 / 63.7 / 13.4|.087 / .221 / .082|10.8 / 7.0 / 13.0|447.8 / 365.6|152.3|73.8 / 210.7|
|+1|152.5 / 71.9 / 10.8|.097 / .228 / .091|10.7 / 8.0 / 11.4|497.9 / 475.6|157.3|77.5 / 210.5|

抓持点接近静止时，CAD 原点仍有数百 µm 的运动。Ry 是平均绝对变化最大的旋转分量，力臂项大部分抵消原点 X 平移。单独重估 X 无法补上相应的旋转。

### 回放定义与配对

下文方法字母与轨迹来源分开。每帧只渲染训练集标定先验 P，按原规则复检。冻结 round_30 的 current Encoder，H5 与上轮 current_L 逐项核对。浮点 32 位空间 Memory 实测减渲染，取前 396×128 维，双精度乘已含尺度的 H5 权重。输出 µm，仅写入 P 的 TCP X。无 GT 初始化、递推、重定位或后验校准。

- A 保持该轨迹重算的 H5 首帧。B 无历史，lag=0。C 两支分别编码实际历史与逐帧先验渲染历史，独立回合缓存，同一 low 序列。原生 frame_tokens 后按 [max(0,t−29),t] 排列，history_memory 的 lag 从窗口长度减一倒数至零。
- D 与 C 共用当前 token 和参考序列，过去实测 RGB 改成当前 RGB，配各自历史 low 重编码。这可能造成分布外错配。E 等权平均 B 的同一因果窗口。缺帧或非法渲染留缺，受影响窗口不补值。
- 主要指标为每帧 (估计 Xₜ−估计 X₀)−(GT Xₜ−GT X₀) 的 MAE。方向要求真实相对位移绝对值 >50 µm，预测同号且幅度 >1 µm。斜率含截距，最大真实幅度 ≤50 µm 不报斜率与相关，常量预测不报相关。抖动为预测相邻步绝对差，步误差为预测与真实相邻增量之差的绝对值。静止诊断采用相邻 GT ADD ≤1 µm。上述口径只影响统计。
- 先汇总回合，再平均同一基础 seed 可用偏移，最后基础 seed 等权。主比较是 L 来源 C−B，负值有利于 C。按基础 seed 成对重采样 20,000 次，随机种子 20261216，报告百分位 95% 区间。运动分层 [0,50]、(50,250]、(250,750]、>750 µm 按同样顺序汇总有数据的回合。进度分块每 15 个动作，提前停止不补零。

### 动态误差与绝对定位

动态 X MAE（µm）。来源 A、B 的轨迹用于检查不同控制下的表现，三组来源中的方法 A 均保持自己重算的 H5 首帧。

|轨迹来源 / 偏移|A 保持|B 单帧|C 真实历史|D 重复当前|E 滑动平均|
|---|---:|---:|---:|---:|---:|
|L 0|134.36|128.94|128.94|128.93|131.23|
|L −1|146.63|170.68|170.70|170.73|165.36|
|L +1|152.52|199.16|198.97|198.94|191.94|
|L 跨档|146.56|167.08|167.02|167.01|163.93|
|A 跨档|161.19|170.85|170.92|170.92|169.16|
|B 跨档|155.60|171.58|171.57|171.56|168.74|

L 跨档，长度单位 µm。最大值列为回合最大绝对动态误差的均值。末值为最后动作前绝对定位误差的绝对值。ADD 是估计位姿对同帧 GT 的误差。

|方法|绝对 X MAE|动态 RMSE|最大值|末值|ADD|方向正确|斜率 / 相关|抖动 / 步误差 / 静止更新|ms/帧|
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
|A|183.49|210.46|462.84|357.19|190.91|0%|0 / 无定义|0 / 5.49 / 0|0.25|
|B|191.58|230.08|524.97|371.88|190.82|49.0%|.017 / .104|16.09 / 17.01 / 4.54|52.73|
|C|191.70|230.00|524.90|371.75|190.99|49.1%|.017 / .103|16.10 / 17.02 / 4.54|55.99|
|D|191.69|229.99|524.93|371.81|190.99|49.1%|.017 / .103|16.10 / 17.02 / 4.54|57.36|
|E|190.36|226.47|489.22|373.12|188.24|46.2%|−.002 / .070|1.86 / 5.96 / .81|52.73|

|L 配对|前者改善 / 恶化|平均差 µm|中位差|95% 区间|
|---|---:|---:|---:|---|
|C−B|21 / 9|−.0593|−.0514|[−.0970, −.0220]|
|B−A|4 / 26|20.521|20.548|[8.462, 31.445]|
|C−A|4 / 26|20.462|20.426|[8.416, 31.397]|
|C−D|14 / 16|.0078|.0005|[−.0002, .0165]|
|C−E|7 / 23|3.084|3.692|[1.729, 4.394]|

C−B 在来源 A、B 分别为 +.0705、−.0141 µm，方向不稳定。L 上 C 与 D 逐帧输出平均绝对差仅 .144 µm。C−B 的微小差值不能归给过去 RGB 内容。简单平均减少了抖动，但同一段 t≥29 上，预测相对位移与滞后 0 / 5 / 15 / 29 步 GT 的相关对 E 为 .087 / .096 / .108 / .103，对 C 为 .121 / .109 / .103 / .090。E 有滞后迹象，相关弱，无法可靠估计延迟。

|L 真实运动幅度 µm|有效 seed|A|B|C|D|E|
|---|---:|---:|---:|---:|---:|---:|
|≤50|30|11.23|35.99|36.01|35.99|28.27|
|50–250|30|135.51|163.74|163.63|163.64|163.34|
|250–750|28|373.34|386.09|385.95|385.95|389.25|
|>750|3|900.99|870.04|869.75|869.72|895.02|

各列仍为动态 X MAE。最大档 C 预测幅度仅 193.9 µm，样本很少。L 首次 inserted 动作前与下一观测的平均绝对 X 位移 129.85 → 134.85 µm，接触合力峰值动作前后为 160.06 → 191.14 µm。峰值前 5 步至后 5 步由 137.30 增至 225.67 µm。C 对抓持点 X 的动态 MAE 62.58 µm，保持只需 10.62 µm。C 输出与原点 X、抓持点 X、Y、Z、Rx、Ry、Rz 的平均回合内相关分别为 .103、.346、.028、.032、−.027、.085、.265。C 误差与 Ry 相关 −.924，而保持误差与 Ry 已达 −.998。原点运动和旋转强耦合，不能据此认定 Ry 因果串扰。

### 三例 +1 mm 滑移

各列为停机前 30 / 15 / 5 / 1 个动作时的原点真值变化与 C 预测变化（µm），保护值单列于动作后。载荷按随后动作的子步合力峰值对齐，不输入估计器。

|来源与 seed|GT|C|触发动作及判据|
|---|---|---|---|
|A 1975023|3 / −1 / −216 / −1011|0 / 0 / 708 / 835|47，旋转 2.065° > 2°|
|A 1975024|1 / −62 / −492 / −1313|13 / −140 / 35 / 618|53，旋转 2.0014° > 2°|
|B 1975019|−643 / −749 / −803 / −815|205 / 323 / 346 / 525|117，抓持点平移 601.1 > 600 µm|

最后动作前三例双侧有效域 RGB 相对首帧平均绝对变化 1.11 / .81 / 1.08 DN，C 均反向。前两例抓持点 X 仅 −25 / −40 µm，第三例点位移以 Z（−576 µm）为主。X 单轴读出没有可靠反映这些保护量。同 seed 来源 L 成功轨迹单列，动作分化后不能视作同一物理状态。离线估计无法证明避免滑移或提高成功率。

**研究判断。** 当前有实际运动，但单帧合成监督的 H5 对旋转伴随运动响应弱，直接迁移到历史 Memory 没有稳定实用增益。这不排除其他读出可利用历史。下一步优先在冻结特征上检验同时区分抓持点平移和旋转的动态读出，当前缺少直接启动历史预训练或 Touch2Trace 的依据。

### 复现与归档

在 pose2insert 环境下运行。motion 要求新目录，已有完整结果只执行 report。infer 分片只读静态 CAD 与归档，Kit 只提供 USD、光学代理和相关依赖，未创建物理环境。首次并行运行如下。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 POSE_DIAGNOSTIC_DEVICE=cpu
f=scripts/grasp_x_h5_temporal.py
python -u "$f" motion
for i in 0 1 2 3 4; do python -u "$f" infer --shard "$i" & done
wait
python -u "$f" report
```

缓存位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-x-h5-temporal-replay-v1/`。manifest.json 与 verified*.json 记录来源和冻结核对。motion、pred、errors 保留逐帧数组。episodes、summary、bins、strata、progress、events、pairs、contrasts、case_windows、protection 等 CSV 和 tracking、normal、slip_* 图对应时序、分层、配对及案例。261 条共 66,007 帧均有观测和合法先验。CPU CAD，RTX 4090 D 批量 FP32 编码，关闭 TF32。初查默认 GPU 配置有约 2.5 µm 首帧差，未采用该批结果。正式首帧统一复用原 CPU 读出，87 条 L 与实际 H5 输出差为零，控制位姿逐项一致。独立 GPU 首帧与 CPU 最大差 .0944 µm 以内，抽查原生 memory_at 的最大元素差 1.44×10⁻⁶ 以内。耗时为并发离线分片同步分段计时、共享成本分别计入；A 首帧成本摊入整个回合，全部轨迹首帧平均 64.63 ms。不能据此推断线上实时性。

## 以抓持点为中心的动态六维读出与历史融合（grasp-dynamic-pose-readout-v1）

### 数据、标签和预先固定的验证协议

沿用上节的 motion、pred 和 protection.csv，原物理来源固定先验 A、原触觉 B、H5 保持 L 各 87 条。按 0 / −1 / +1 mm 每来源 30 / 28 / 29 条。总计 261 条、66,007 个动作前观测，各自使用真实上一实发动作、low、双侧图、当前夹爪、reference 和 valid。没有 terminal observation 参与特征或评价。末动作后的保护值只引用上节的事件记录。静态 CAD 渲染按帧复检，共享缓存。无新增物理尝试、控制输出或网络参数更新。

- 用 20261216 置乱排序后的 30 个合法基础 seed 并分成五块。每次一块测试、下一块验证、另三块训练。同 seed 的完整轨迹、各档及各来源同折。只用来源 L 拟合和选 λ，所有来源均使用自身 seed 的折外模型。三次滑移均来自 A/B，未参与训练或选模。本批数据已用于历史诊断。
- 标签为 TCP 系抓持点 g=p+R·[0,0,39.5 mm]ᵀ 的 Δg（µm）和 ω=Log(Rₜ R₀ᵀ)（报告 °）。每回合只拟合索引 10,20,…,250，因果输入仍用完整窗口。对基础 seed、可用偏移、回合和采样点分层等权。验证及测试用所有动作前帧。零截距 Ridge 沿用 H5 总权重 240、λ 网格 1e−6 / 1e−4 / .01 / 1 / 100，每块除以折内训练加权均方范数的平方根。按验证集等效 µm 的六轴 MAE 均值选模（旋转弧度乘 39,500），直接 X 用 µm，同分取大 λ。多输出共用 λ，逐轴线性回归。
- 四套 Encoder 冻结。current 来自原 round_30，随机组复用历史 CPU manual_seed(71/72/73) 后构造 Encoder 的方式。无论哪一组，绝对位姿均从同一轨迹的 current H5 首帧出发。每个时刻独立预测累计运动，R̂ₜ=Exp(ω̂) R̂₀，p̂ₜ=p̂₀+Δĝ−(R̂ₜ−R̂₀)r，复合使用弧度。动态 ADD 比较同一 CAD 点在 TCP 系的预测与真实位移向量，绝对 ADD 比较当帧点位，两者均为完整 16,384 点均值。用真实首帧与真实运动核对刚体恒等式。替换真实动态量的结果独立保存为 oracles，保留 H5 初始误差。

### 方法与统计口径

表中方法字母与物理来源分开，下文的 L 方法指差分 Cat。每个层级使用同位置实测特征减固定先验渲染特征，再减本回合首帧的同样差值。保持 396×128 顺序，剔除机器人 token。

|方法|输入或干预|
|---|---|
|A / B|保持 H5 首帧 / 上节单帧 H5 的动态 X，其他分量为零|
|C / D / E|最终 Memory，分别用单帧、真实 ≤30 帧历史、历史 RGB 替换成当前 RGB。E 保留各时刻 low 和候选历史，存在错配，独立拟合|
|F|单帧特征与 D−E 特征差分块并联|
|G|过去 30 帧至当前的 21D low 相对首帧变化，包含已执行的上一 TCP 动作。G_body 仅前 15 维，G_command 仅后六维。按原 body 输入的固定物理尺度换算，超出回合起点取首帧。由原控制产生的状态与命令可能间接带有原策略的信息|
|H|仅用训练回合在同一进度的加权均值。遵守 25 个训练索引限制，首帧置零、档间线性插值，250 之后保持|
|I / I_history|与 C / D 同特征，直接监督 CAD 原点动态 X|
|C、D 的 rgb0 / low0|实测图固定为本回合首帧 / 两支 low 固定为首帧。两者仍按当帧传感器几何渲染，独立拟合|
|CNN / J|原 CNN 末块、加位置与侧别之前 / 单帧 spatial 后、temporal 之前。左右各 11×18，无空间池化|
|T1 / T2 / D|第一、第二个 ReadMemory 完整块之后和最终 LayerNorm 之后。另记各 cross 分支残差。repeat 为重复当前图独立读出，swap 为同一真实历史头换输入。CNN 与 J 当前帧在该干预中不变|
|K / L|J 在 lag 0、1、5、15、29 的通道拼接 / 当前 J 与当前减四个滞后 J 的差分拼接。负索引取首帧|
|M / N|J 与 D / J 与 C 并联。Jx2、Jx5 等维重复 J 控制额外维数与等效正则化。按位置通道拼接的线性核等于各块 Gram 之和，已核对显式拼接，无须缓存全量 Cat 张量|

所有方法保留同一首帧参考。空间 token 已融合 low，单帧方案也不能视为纯图像实验。只读 hook 不更改前向返回。当前 Encoder 中间层诊断只在冻结前向上读数。在预先指定 1975000 的 L 来源三档、索引 29 / 125 / 250，从原归一化 Q/K 及投影权重离线重建注意力分布。邻域指同侧 Chebyshev 距离 ≤1 的空间 token。

主指标为 L 来源折外动态 CAD 原点 X MAE。按回合、同 seed 可用档位、基础 seed 依次等权。区间用 30 个基础 seed 的配对差重采样 20,000 次（20261216），百分位 95%，未作多重比较校正。方向、斜率、相关、静止抖动和 X 运动分层沿用上节。其他轴响应斜率为逐回合带截距的预测对真值斜率，方向统计取真值及输出均超过等效 1 µm 才算有效同向，过小运动不报增益，常数预测不报相关。

### 主要结果

每行是折外 CAD 原点动态 X MAE（µm）。物理来源和回放方法各自独立命名。完整分档见 episodes_summary.csv。

|来源与偏移|A|B|C|D|E|F|G|H|J|K|L|M|N|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|L 0|134.36|128.94|69.51|69.04|69.40|66.51|85.27|73.31|68.15|65.48|75.79|66.00|66.26|
|L −1|146.63|170.68|85.88|84.86|85.66|96.55|117.01|106.40|89.03|112.91|120.65|85.30|86.14|
|L +1|152.52|199.16|67.40|66.59|67.06|62.66|93.98|82.27|68.58|63.87|80.65|68.00|68.75|
|L 跨档|146.56|167.08|73.72|73.00|73.51|74.53|99.44|87.76|74.35|80.57|92.72|72.68|73.26|
|A 跨档|161.19|170.85|97.75|97.63|97.51|96.06|128.48|120.56|96.29|101.67|111.43|100.59|100.68|
|B 跨档|155.60|171.58|84.69|83.99|84.53|82.93|93.85|81.82|83.85|90.68|100.38|85.98|86.54|

L 来源，MAE 按各轴分别计算，平移与 ADD 为 µm，旋转为 °。增益为三个旋转分量的回合响应斜率均值。

|读出|抓持点 XYZ|Rx / Ry / Rz|旋转增益 XYZ|动态 X|动态 ADD|绝对 ADD|
|---|---|---|---|---:|---:|---:|
|A|10.62 / 8.01 / 12.86|.096 / .219 / .093|0 / 0 / 0|146.56|76.52|190.91|
|B|62.61 / 8.01 / 12.86|.096 / .219 / .093|0 / 0 / 0|167.08|108.40|190.82|
|CNN|5.75 / 1.65 / 4.10|.026 / .111 / .027|.946 / .796 / .942|74.40|33.83|187.72|
|J|5.76 / 1.65 / 4.10|.026 / .111 / .027|.946 / .797 / .942|74.35|33.81|187.71|
|T1|5.78 / 1.65 / 4.10|.026 / .110 / .027|.947 / .798 / .943|73.66|33.59|187.48|
|T2|5.79 / 1.65 / 4.10|.026 / .110 / .027|.946 / .797 / .943|73.63|33.59|187.49|
|C|5.83 / 1.67 / 4.19|.026 / .110 / .028|.947 / .770 / .938|73.72|33.70|187.89|
|D|5.84 / 1.68 / 4.19|.026 / .109 / .028|.947 / .771 / .939|73.00|33.48|187.74|
|F|5.56 / 1.60 / 4.24|.026 / .111 / .028|.936 / .788 / .936|74.53|33.97|187.73|
|K|5.82 / 1.95 / 5.21|.029 / .120 / .034|.935 / .752 / .890|80.57|37.25|188.61|
|L|6.01 / 2.08 / 6.73|.031 / .137 / .035|.940 / .686 / .885|92.72|42.64|187.77|
|M|5.88 / 1.63 / 4.32|.026 / .109 / .028|.941 / .756 / .941|72.68|33.33|187.20|

D 的原点 XYZ MAE 73.00 / 19.26 / 4.34，动态测地误差 .124°，绝对平移 / 旋转 224.16 µm / .234°。X 方向正确 89.8%，相关 .849，末动作前误差 139.55 µm。按 |ΔX| ≤50 / 50–250 / 250–750 / >750 µm 分层，D 为 28.99 / 79.14 / 122.18 / 261.25，保持为 11.23 / 135.51 / 373.34 / 900.99（30 / 30 / 28 / 3 个 seed）。D 的相邻变化 22.83、静止误更新 8.04，高于 B 的 16.09 / 4.54。动态读出改善集中在有运动时，绝对 ADD 改善较小。

D 只保留平移 / 只保留旋转 / 二者一起，动态 X MAE 为 148.91 / 74.11 / 73.00。离线替换为真实平移 / 真实旋转 / 两者，保留 H5 初始化时为 150.82 / 10.64 / 0.077。旋转解释主要 X 运动。直接 X 的 I / I_history 为 75.64 / 75.57，X 差异区间含零；只写 X 后的动态 ADD 为 121.51 / 118.90。几何恢复的价值更多体现在完整刚体运动。监督、训练数据和目标均不同于合成单帧 H5，不能将全部改善归于坐标变换。

### 配对证据与历史干预

L 来源 30 个基础 seed，负数有利于前者。所有方法、轨迹来源和分档的配对见 pairs.csv 和 contrasts.csv。

|前者−后者|改善 / 恶化|均差 µm|中位差|95% 区间|
|---|---:|---:|---:|---|
|C−A|28 / 2|−72.84|−66.21|[−89.50, −56.69]|
|C−B|30 / 0|−93.36|−89.18|[−112.69, −75.34]|
|D−C|25 / 5|−.724|−.482|[−1.224, −.289]|
|D−E|27 / 3|−.515|−.204|[−.937, −.149]|
|F−C|17 / 13|.81|−1.74|[−5.06, 7.46]|
|D−G|23 / 7|−26.44|−21.51|[−42.25, −12.49]|
|D−H|19 / 11|−14.76|−9.85|[−30.94, −.53]|
|C−I|17 / 13|−1.92|−.01|[−5.98, 2.09]|
|D−I_history|21 / 9|−2.58|−.03|[−5.55, .03]|
|J−CNN|15 / 15|−.05|.04|[−.31, .21]|
|T1−J|24 / 6|−.70|−.68|[−1.04, −.37]|
|D−J|18 / 12|−1.36|−.75|[−4.60, 1.97]|
|K−D|13 / 17|7.57|3.09|[−1.68, 18.47]|
|L−D|6 / 24|19.72|12.72|[7.69, 33.61]|
|L−K|5 / 25|12.15|10.90|[6.47, 18.55]|
|M−N|26 / 4|−.576|−.254|[−1.035, −.194]|
|M−D|14 / 16|−.31|.25|[−2.80, 2.32]|
|M−Jx2|22 / 8|−.06|−.46|[−2.18, 2.25]|

- 保留实测触觉、固定 low，C / D 为 73.71 / 72.99。固定实测 RGB，C / D 恶化至 145.69 / 145.05，30/30 均变差。仅本体 / 仅历史命令分别 87.18 / 148.62。触觉有明显增量，但流程本身已可预测部分运动。来源 B 的 D 为 83.99，进度 H 为 81.82。不能宣称跨控制始终胜过进度。
- 来源 A / B 的 D−E 分别 +.113 / −.541。L 来源同头换过去 RGB 后，T1 / T2 / D 的 X 输出平均绝对变化 2.16 / 2.59 / 2.19，原输入对应 MAE 优势 .19 / .25 / .15。历史信号可测，实际增益弱。Jx2 / Jx5 为 72.74 / 75.17。复制特征改变有效正则化即可造成相近波动。K 在 0、+1 两档较好，但 −1 明显退化。局部旁路 M 相对 D 的均值优势未跨来源复现。
- 两层 cross 残差输出范数 280.01 / 238.65，真实历史替换造成的增量范数 .00149 / .00160。T1、T2、最终 Memory 的实测特征相对变化约 1.76 / 1.94 / 1.87 × 10⁻⁶，实测减参考后相对变化 .186% / .277% / .319%，余弦 .999995 / .999990 / .999987。FP32 取差，双精度求解。current 的动态历史差分范数均值约 .00042，C 约 .064。首条轨迹 t=29 的增量范数 .000027 与改用原生逐窗口计算的复算差 .000030 相当，t=45 为 .000652 对 .000035，微弱增量中存在数值敏感部分。
- 代表样本两层平均当前帧注意力 3.34% / 3.33%，过去约 96.7%，同侧约 49.9%，同侧 3×3 邻域约 2.05%。分配接近均匀不等于丢失信息。结合层间读出，没有看到 Cross-Attention 明显削弱几何可读性，亦未显示强历史增益。
- L 来源动态 X MAE（current / random71 / random72 / random73）在 C 为 73.72 / 76.59 / 83.26 / 77.07，D 为 73.00 / 75.64 / 79.43 / 74.61，F 为 74.53 / 77.21 / 81.96 / 76.20。D 中 current 分别赢 11 / 19 / 15 个 seed，三项区间都跨零。随机特征经监督也可读出几何信息，现有 Encoder 训练优势没有稳定确立。

### 滑移与研究边界

+1 mm 三次真实滑移，在距停止 30 / 15 / 5 / 1 个动作的观测比较 D。前两个是旋转保护，第三个是抓持点平移保护。数值取自主控动作之前，未给测试头提供真实初始位姿。

|来源与 seed|主要分量|真值|D 预测|
|---|---|---|---|
|A 1975023|Ry °|0 / 0 / −.19 / −1.42|−.01 / .01 / 2.41 / 1.12|
|A 1975024|Ry °|0 / −.04 / −.66 / −1.85|0 / .23 / .20 / −.65|
|B 1975019|抓持点 Z µm|−568 / −566 / −563 / −576|−107 / −128 / −115 / −146|

第一例反向，第二例末次方向转对但明显低估，第三例方向正确却只恢复约四分之一。windows.csv 同列保护量、随后动作载荷和各方法误差，匹配 L 成功轨迹按各自终点对齐，不能作同一状态的反事实推断。没有验证滑移预警或闭环收益。优先研究旋转与抓持点位移在强接触下的动态监督覆盖，暂不据此替换原生历史模块或启动历史预训练。

### 复现与保存

缓存位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-dynamic-pose-readout-v1/`。manifest.json、layers.json 固定协议；context 和 features 为可复用大缓存，weights、validation.csv、oof、curves 分别保存折内参数、选模、折外输出和几何曲线。各来源逐回合、分层、逐 seed、层响应和案例见 CSV。静态渲染只加载项目所需 Kit 依赖，无物理环境。已有完整归档仅运行 report。首次在 pose2insert 环境、空目标目录下运行以下命令。

```bash
set -e
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 POSE_DIAGNOSTIC_DEVICE=cpu
f=scripts/grasp_dynamic_pose.py
python -u "$f" lock
for i in 0 1 2 3 4; do python -u "$f" render --shard "$i" & done
wait
python -u "$f" features
python -u "$f" fit
python -u "$f" report
```

## 冻结动态位姿的融合与首帧归因（grasp-dynamic-pose-attribution-v1）

在 20beef8 归档基础上复用 context、空间特征、折分、折外预测、curves 和动作前真实运动。A 固定先验、B 原触觉、L 首帧 H5 是**原物理控制来源**，均 87 条。全部 261 条、66,007 个动作前状态，排除 terminal。主要评价为 L 来源绝对 ADD 和实体插入端位置。A/B 另列。没有 reset、物理动作、原网络更新、H5 更新或部署路径变更。

### 复现与方法

在原 pose2insert 环境和仓库根目录执行。正式目录与上一节并列，保留原归档。已有完整结果只需 report 重画图。extract 和 actor 用 headless Kit 加载既有模块，不建环境。特征为 CUDA FP32，Ridge 与点几何 FP64，Actor 按原单槽 FP32 复算。命令行各阶段使用相同环境。

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
a=scripts/grasp_dynamic_attribution.py
for s in lock extract fit fusion geometry actor coverage fusion_tables geometry_tables commands_tables report
do
    python -u "$a" "$s" || break
done
```

- 旧结果已有 CNN、J、完整块 T1/T2、最终 D、仅 X 的直接头和 current 原尺度 Cat。旧 cross 分支只存了响应统计，不能代替残差相加后的读出。此次被动读取两个 FF 入口 S2/S4，复算的 J、D 与缓存逐元素一致。P、Q、随机 J/K/L/M、Cat 固定输入、直接 XYZ 头均在本轮补齐。C/D 的六维预测完全沿用原折外结果。
- 原五折 18/6/6、训练索引 10:10:250、样本与权重、五档 λ 和验证等效 µm MAE 不变。直接 XYZ 分别使用 C/D 特征，以 XYZ 同单位 MAE 均值选 λ。仅训练独立零截距线性头。每块仍用本折训练加权均方范数的平方根缩放。原尺度为各块 Gram 求和，新尺度为其均值，验证和测试的原输入系数同除块数。各折同 λ 复核 J×2、J×5 与 J 的最大预测差为 0、7.28e−9 以内，复现旧 J 最大差 1.14e−13。等价后复用 J 预测。
- P 对每轨迹以 default_rng([20261217, 清单行号]) 生成每帧独立的四列随机排序，重排 K 的四个过去位置，训练验证测试同规则。Q 对实测和先验两支使用原生注意力，按 29、15、5、1、0 的先后顺序，超前截至本回合首帧且使用实际 lag。full 只统计 t≥29。固定图干预仅固定观测 RGB，固定 low 干预固定两支机器人输入，均沿用当帧实际传感器条件的先验渲染。
- 每条回合先汇总，再在同 seed 内平均可用档位，最后等权平均基础 seed。各档 30/28/29 个 seed，全档 30 个。差值均为前者减后者，同一分层按 seed 配对，20,000 次 bootstrap 百分位 95% 区间，随机种子 20261216。多项探索比较没有校正。既有轨迹已多次探索，不能当作新物理泛化。

### 融合与分层读出

下表为 L 来源折外动态原点 X MAE（µm），列内为所有动作前帧 / 共同满窗口帧。J 是 temporal 前空间 token，K 原顺序五帧拼接，L 为差分拼接，M、N 为 J 分别与历史、单帧 Memory 并联。单块两种尺度相同。

|方法|原块和|统一块均值|
|---|---:|---:|
|J|74.35 / 82.46|74.35 / 82.46|
|J×2|72.74 / 80.66|74.35 / 82.46|
|J×5|75.17 / 83.63|74.35 / 82.46|
|K|80.57 / 90.03|80.40 / 89.78|
|P 打乱|81.47 / 91.08|80.88 / 90.32|
|Q 五帧注意力|73.23 / 81.26|73.23 / 81.26|
|D 原生历史|73.00 / 81.00|73.00 / 81.00|
|C 单帧|73.72 / 81.82|73.72 / 81.82|
|L 差分|92.72 / 103.45|93.44 / 104.08|
|M|72.68 / 80.71|73.74 / 81.74|
|N|73.26 / 81.36|74.38 / 82.47|

CNN → J → S2 → T1 → S4 → T2 → 最终 D 的 X MAE 依次为 74.40 → 74.35 → 73.78 → 73.66 → 73.58 → 73.63 → 73.00 µm。两处注意力残差、两处 FF、末端 LayerNorm 前后的变化都很小。没有明显几何可读性衰减。直接 XYZ 用 C / D 特征时 X 为 73.72 / 73.00，原仅 X 目标为 75.64 / 75.57。共用 λ 的多输出回归仍是逐轴线性，不能把选模差异解释为学到了刚体约束。

|统一尺度|J|K|L 差分|M|
|---|---:|---:|---:|---:|
|current|74.35|80.40|93.44|73.74|
|current 固定 RGB|145.41|140.64|136.39|145.15|
|current 固定 low|74.35|80.40|93.44|73.73|
|random71|76.21|81.15|89.14|75.58|
|random72|83.17|79.99|90.55|79.50|
|random73|76.95|79.23|89.73|74.69|

统一尺度下配对 X MAE 差，单位 µm。原尺度、满窗口、按档和各轨迹来源的逐 seed 配对均保存在 fusion_pairs / fusion_ci。

|比较|改善 / 恶化|均差|中位差|95% 区间|
|---|---:|---:|---:|---:|
|K−Q|14 / 16|+7.17|+3.01|[−2.59,19.05]|
|K−P|17 / 13|−0.49|−2.12|[−5.10,4.75]|
|K−D|14 / 16|+7.40|+3.30|[−2.35,19.23]|
|L−K|5 / 25|+13.04|+15.39|[7.92,17.80]|
|M−N|25 / 5|−0.65|−0.67|[−1.01,−0.30]|
|M−D|15 / 15|+0.74|+0.02|[−2.50,3.87]|
|M−J×2|23 / 7|−0.62|−0.52|[−1.07,−0.18]|

同五帧 Q 的均值较好，K−Q 在零、负、正档为 −4.25、+24.15、+1.77。A/B 来源全档为 +2.76、+7.33，区间也跨零。Cat 的平均劣势仍在，未证实一致落后。顺序与无序的差异不确定，差分 Cat 明显更差。统一尺度后 M 相对 D 的微小领先消失。D−C 为 −0.72 [−1.22,−0.29]，S2−J 为 −0.57 [−0.88,−0.27]，J−CNN 为 −0.05 [−0.31,0.21]。历史提供小的条件增益，不能把特征读出差异解释成特定模块的独立训练收益。当前图像变化对读出很重要，固定 low 影响小，但渲染仍依赖当前传感器几何。current 与三套随机权重在四种融合下的 12 项 X 配对区间均包含零。没有稳定的训练优势证据。

### 初始化和运动的反事实分离

同一轨迹统一从本轨迹的 current H5 估计出发，首帧替换只用于几何重建。两位方法号第一位为初始化，第二位为动态量，顺序与下表一致。只有 11、12、13 不读取 GT 进行估计。Motion4 为真实 Δg 和左乘旋转，Init2–4 与所有单轴替换也只作离线反事实。保持相同的 C/D 折外预测，用 R̂ₜ=Exp(ω̂)R̂₀、p̂ₜ=p̂₀+Δĝ−(R̂ₜ−R̂₀)r，r=[0,0,39.5 mm]ᵀ。完整真值重建逐帧通过。固定 D 时，仅由首帧旋转误差经动态力臂传到 CAD 原点的位移差均值为 0.49 µm。这不包含首帧旋转误差本身对各表面点的影响。

L 来源折外绝对 ADD / 实体插入端中心误差（µm）。实体端点取原 64 点前导边缘的坐标均值。另报每个边缘点误差的均值和原 engagement 四个虚拟关键点的均值。后者使用 0.5 m 总跨度，最下点在 −250 mm，不能当作实际几何尖端。

|首帧|保持|单帧 C|原生历史 D|真实动态|
|---|---:|---:|---:|---:|
|H5|190.91 / 244.26|187.89 / 224.75|187.74 / 224.16|181.18 / 204.07|
|仅 X 真实|167.78 / 225.73|144.83 / 162.11|144.69 / 161.65|133.92 / 124.51|
|仅 X 保留 H5|164.16 / 214.77|153.60 / 170.72|153.43 / 170.02|145.96 / 145.96|
|完整真实|76.52 / 177.04|33.69 / 79.64|33.47 / 79.03|0 / 0|

对初始 Y、Z、Rx、Ry、Rz 分别只替换一轴，以及在 Init3 中分别留一轴不替换。旋转分量取 Log(R₀ R̂₀ᵀ) 的 TCP 分量，掩码后 Exp 左乘，CAD 原点不动。D 的仅替换一轴 ADD 依次 190.77、141.64、198.41、201.65、187.63 µm，留一轴则为 170.24、197.82、161.14、135.18、153.63 µm。仅替换 X 降 43.04，单独替换 Z 降 46.09，替换全部首帧降 154.27 [138.88,171.25]，而单独改用真实运动只降 6.56 [3.18,10.16]。单独修正 Rx、Ry 虽能改善角度，却可能破坏原有的平移和旋转误差抵消。各项不能累加。

每个材料点用齐次坐标直接计算三个仿射误差，逐帧核对 e_abs=e_init+e_motion 与平方恒等式。标准 ADD 仍取点误差范数均值。下表是平方量（µm²），交叉项为两倍点积。方向取全体点向量的余弦，零范数帧记 0。点积交叉项绝对值 ≤1e−7 µm² 记数值平局，帧计数用全点平均交叉项，无部署阈值。次数为描述计数，区间只按 seed 计算。

|L 来源|初始化平方|动态平方|交叉项|绝对平方|平均余弦|抵消 / 叠加帧|
|---|---:|---:|---:|---:|---:|---:|
|保持|41233|17093|−11687|46639|−0.109|13195 / 8903|
|C|41233|3797|−377|44653|0.041|10527 / 11571|
|D|41233|3725|−398|44559|0.039|10558 / 11540|

保持和 D 各有 87 个交接零运动帧。87 条 L 轨迹中平均交叉项为负的分别有 64、43 条。动态平方下降约 13368 µm²，同时交叉项增加约 11289 µm²。尤其 +1 mm 档，保持和 D 的交叉项分别为 −25050、−334 µm²。动态 ADD 76.52→33.48，30/30 个 seed 改善，绝对 ADD 仅降 3.17，配对区间跨零。下表为 13−11，负值有利于 D，单位 µm。

|控制来源与档位|seed 数|绝对 ADD 差 [95% 区间]|插入端差 [95% 区间]|
|---|---:|---:|---:|
|L 等权|30|−3.17 [−9.38,3.90]|−20.10 [−36.09,−2.68]|
|L 零|30|−11.92 [−20.36,−2.85]|−35.00 [−55.24,−13.73]|
|L 负|28|−16.20 [−26.00,−5.76]|−57.26 [−85.17,−29.23]|
|L 正|29|+19.49 [8.63,30.90]|+33.74 [5.35,63.65]|
|A 等权|30|−13.73 [−20.72,−6.08]|−39.66 [−57.69,−20.09]|
|B 等权|30|−7.85 [−15.06,0.02]|−30.61 [−53.61,−5.18]|

L 的绝对 ADD 与端点各 20 改善、10 恶化，中位差 −4.36、−27.06 µm。+1 mm 端点 16 改善、13 恶化，中位差 −4.09，均值受恶化较大的轨迹影响。全档前导边缘逐点均值 244.45→224.28，四虚拟点均值 873.57→647.62，Fixture 原点横向 208.45→185.96，轴向 104.72→105.85，旋转 0.3165°→0.2340°。D 相对 C 的 ADD 仅再降 0.15，端点降 0.58。

### 同帧控制及阶段分析

冻结 round_30 的同一 18D Actor，使用本回合原 low、参考误差、上一实发动作和物理时刻，调用 frozen_pose_source.policy 和 plug_to_tcp。批量 Actor 检查有一项输入差 0.000109，正式结果均使用原单槽路径，原输入和均值最大差 0，TCP 目标复算最大差 0.0074 µm / 0.000025°。相同实际参考下对比同帧 GT 命令，平移单位 µm，旋转单位毫度。输入是归一化 L2 距离，后 12 维完全相同。抖动为连续 TCP 命令增量之差的范数，剔除首帧无前值的项。

|方法|前六维 / 18D|Plug 平移|TCP 平移|TCP 旋转|TCP 平移抖动|
|---|---:|---:|---:|---:|---:|
|11|2.057|3.052|2.915|0.625|1.852|
|12|1.741|3.114|2.967|0.536|1.869|
|13|1.734|3.115|2.969|0.535|1.869|
|14|1.493|3.008|2.874|0.470|1.851|
|41|1.659|1.794|1.650|0.511|1.854|
|43|0.725|0.652|0.597|0.193|1.872|
|44|0|0|0|0|1.853|

L 的 13−11 输入差 −0.323 [−0.473,−0.163]，23 个 seed 改善，TCP 平移差 +0.054 [−0.254,0.356]，15 改善、15 恶化，抖动差 +0.017 [0.012,0.023]。13 用预测命令和真实力臂时偏差 2.971，换为自身力臂引入 0.021 的命令差，偏差主要随 Actor 输入改变。两项为向量差范数，不能直接相加。43−41 TCP 平移差 −1.053 [−1.250,−0.852]，30/30 改善，仅说明真实首帧下有改善空间。

按交接、前 30 帧、峰值动作 ±5、首次 inserted 动作及以前、其后、最后动作前分开，日志中的载荷和 inserted 属于该动作结果。13−11 端点差依次 0、+1.46、−21.71、+4.17、−63.40、−145.01 µm。按真实原点 |ΔX| 的 ≤50、(50,250]、(250,750]、>750 µm 分层，端点差 +3.50、+5.75、−107.17、−527.89，TCP 平移命令差 +0.028、+0.130、+0.068、+0.460。分层分别有 30、30、28、3 个 seed。较大运动下端点更准，未显示 TCP 平移命令一致改善。A、B 来源 13−11 输入差分别 −0.418、−0.382，TCP 平移差 −0.109 [−0.426,0.195]、+0.003 [−0.372,0.357]。全部命令仅同帧离线计算，没有改写历史或执行动作。

### 滑移与覆盖

标签空间按六轴等效 µm 欧氏距离，特征空间按 C、D 原动态向量的 L2 距离，比较折内 L 训练的 25 个采样进度。训练参考最近邻排除同 seed 全部样本。保留逐轴范围、邻帧步差、各自当步合力及失败前 30、15、5、1 步与训练最近邻距离的百分位。3 例均为 +1 mm。

- B 1975019 最后动作前抓持点 Z 为 −575.65 µm，训练范围 [−59.40,24.61]，D 仅 −145.89。四个时刻合力都超过折内训练采样上界 0.341 N，D 特征距离均超过训练参考最大值。
- A 1975023 最后动作前 Ry −1.423°，D +1.121°。失败前 30、15 步 D 距离约第 1 百分位，前 5 和 1 步超过训练最大值。最后动作合力为零，不能把当前载荷当成失配的唯一解释。
- A 1975024 最后动作前 Ry −1.848°，D −0.653°，训练下界 −1.661°。D 最近邻距离第 99.54 百分位，六轴运动距离第 99.85 百分位，当步载荷仍在训练范围内。支持末段覆盖有限，无法确定唯一原因或验证预警和恢复。


### 归档与结论边界

缓存目录 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-dynamic-pose-attribution-v1/`。manifest、equivalence 和 validation_* 记录继承配置、等价核验和折内选模。features、weights、oof 只保存新增量。geometry 和 commands 子目录保存逐帧几何量、控制输入、命令和目标。对应 CSV 及 fusion 按回合记录，后缀 _summary、_pairs、_ci 分别为分层均值、逐 seed 差和区间。slip 与 ranges 为滑移时刻及训练范围，七张 PNG 为研究图。绝对距离和运动距离用 µm，角度用度，平方量用 µm²，载荷用 N。raw_ 前缀为原块和，普通多块名为统一尺度。

唯一优先建议是抓持参考点约束的首帧六自由度定位。主要依据是同一 D 读出下完整首帧替换的改善远大于完整动态替换，并且首帧 X、Z 和旋转对端点与整体误差的影响不同。反事实只量化改善空间，未验证新定位器能达到这个精度。现有证据不足以优先替换时序注意力或启动新的表征预训练。仅完成离线归因，未执行下一项实验。

## 固定先验约束的首帧六维读出（grasp-initial-6d-readout-v1）

使用 43a26ee 的归档与坐标约定。只在 CAD 合成观测上拟合新的独立零截距线性头，所有模型选择在读取物理评价帧前锁定。没有更新四套 Encoder、原 Decoder、H5、动态 C/D、Actor 或 Critic，没有环境 reset、物理仿真或实发动作。原有数据均经过历史研究，本轮用于回归和跨抓姿检查，不能算新的独立物理测试。

### 协议与复现

在 pose2insert 环境及仓库根目录执行。正式目录在 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-6d-readout-v1/`。首次运行使用空目标位置，plan 拒绝覆盖。已有完整归档用三个 `*_stats` 及 report 即可。Kit 只为现有模块提供依赖，不建物理环境。三个渲染分片写入互斥的上下文行，可串行执行。帧、轨迹、命令依序使用各自缓存。

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
b=scripts/grasp_initial_6d.py
python -u "$b" plan
for i in 0 1 2; do python -u "$b" render --shard "$i" || break; done
for step in fit validation frames trajectory actor frames_stats trajectory_stats actor_stats report
do
    python -u "$b" "$step" || break
done
```

- 先验 P 复用已校验的 calibration.json，实际输入精度沿用 H5。由 training.csv 的 217 条独立首动作前记录计算抓持点统计，不重标定。抓持参考点 r 在物体局部为 [0,0,39.5 mm]ᵀ，g=p+Rr，ω=Log(R Rₚᵀ)。平移和旋转复合用 m、rad，读出和评价用 µm、度。Data-O 令 p=pₚ+v，Data-G 令 g=gₚ+v，均为左乘 Exp(ω)Rₚ。监督第二个字母 O/G 分别预测 Δp/Δg，后者用 p̂=pₚ+Δĝ−(R̂−Rₚ)r 还原。
- Data-O 直接按原设计行读取 H5 的 3,888 训练和 512 验证特征。Data-G 使用相同名义扰动重新渲染 3,888+512 个输入。均衡组另渲染 3,888 训练输入。新渲染无非法。每次固定同一上下文的 low、关节和传感器状态。四套冻结 Encoder 共享图片，CPU 单样本 FP32 前向，先减实测或合成观测与先验的前 396×128 空间 token，再转 FP64。没有用动态首帧恒为零的差分特征。
- 每个训练上下文每档九条，一条无非 X 干扰，另四对镜像样本。X 档为 0、±50、±300、±750、±1250 µm。均衡组对其余轴轮换独立轴、指定子集、三轴、全轴，符号种子 [20261218, 上下文序号]，幅度取训练 σ 的 0.5 或 1 倍。原点位置 σ 为 129.76/66.50/103.85 µm，抓持点为 54.75/7.54/103.78 µm。保留原 X 档位，均衡组 Y/Z 取抓持点尺度，Rx/Ry/Rz 取原 0.08837/0.15002/0.11144°。完整零扰动各 48 条。下表为名义扰动覆盖，正负各半，独立指仅该轴非零。

|轴|O/G 非零（独立）|均衡非零（独立）|覆盖训练上下文 O/G → 均衡|
|---|---:|---:|---:|
|X|3456 (384)|3456 (384)|48 → 48|
|Y|1728 (96)|1898 (20)|48 → 48|
|Z|864 (24)|1972 (18)|36 → 48|
|Rx|1728 (96)|1882 (18)|48 → 48|
|Ry|720 (24)|1894 (32)|32 → 48|
|Rz|864 (24)|1750 (20)|36 → 48|

最大轴间绝对相关由 0.129 降至 0.066。均衡组同时改变抓持点尺度、联合覆盖和各轴出现频次，独立样本在部分轴上减少，不能单独归因为覆盖增加。

48 个训练上下文、X 档位及档内样本等权，总权重 240。各 Encoder 和数据集仅用训练集加权均方特征范数的平方根定尺度，双精度求解，λ 为 1e−6、1e−4、.01、1、100。8 个验证上下文按 O/G 及 pure/near/mixed/large 四类交叉等权，以 16,384 点 CAD ADD 最小选模，同分取大 λ。H5Z、XYZ、H5five 分别固定旧 H5 X 并增加 Z、YZ、其余五轴，非 X 系数复用同一组原点解，按各自组合验证。OO、OG 即完整原点与抓持点头。多列 Ridge 共用 λ，不代表联合非线性解耦。

### 合成验证与参数化

current，距离单位 µm。

|方法|λ|O 验证 ADD|G 验证 ADD|共同 ADD|实体端点|角度 °|
|---|---:|---:|---:|---:|---:|---:|
|H5Z|1e−6|71.82|58.91|65.36|64.25|0.087|
|XYZ|.01|58.95|51.34|55.15|51.54|0.087|
|H5five|.01|46.41|42.52|44.47|51.54|0.052|
|OO|1e−6|43.84|45.78|44.81|60.18|0.102|
|OG|1e−6|43.84|45.79|44.82|60.18|0.102|
|GO|.01|78.81|88.68|83.74|88.82|0.046|
|GG|.01|78.80|88.68|83.74|88.82|0.046|
|GG-balanced|.01|85.54|43.28|64.41|80.68|0.085|

同一 λ 下，将 Δg_lin=Δp+ω×(Rₚr) 作为目标再一阶逆变换，与原点 Ridge 的验证预测最大 ADD 差小于 2e−8 µm。精确刚体与一阶标签的高阶项平均 0.041、最大 0.217 µm。固定原 H5 的 λ=1e−4，current 的 OO、OG、GO、GG、均衡共同验证 ADD 为 45.42、45.42、93.47、93.47、87.65。坐标替换本身很小，旋转中心及样本分布对验证结果的影响大得多。两种精确重建与一阶对应逆变换均核对真实标签恒等式。

验证集镜像非 X 干扰的响应以两端预测误差之差绝对值的一半计，先扣掉真实 CAD 位移。near 类 O / G 两种验证中心下，X 串扰 H5 为 21.47 / 39.53，OO 为 23.88 / 32.30，GG 为 27.84 / 34.04，均衡为 56.35 / 51.27 µm。增加联合样本并未普遍消除串扰。对应权重、各档验证、逐轴幅度和相关矩阵见 locked.npz、selection、validation、validation_centers、interference、coverage、correlations 和 equivalence。

### 物理归档与统计口径

主比较预先锁定五档归档 GG-balanced 减 H5 的绝对 ADD 与实体插入端中心误差。负数为改善。其余为机制或探索性对照。各方法使用同一交接首帧，历史 31、五档 144、原 L 来源 87 分别汇总。原 A/B 来源只作不同控制轨迹检查。沿用实际所需原点 X 的绝对值分层 ≤50、(50,250]、(250,750]、>750 µm，按方向的 excess 正值表示过冲。位姿误差为预测减真值，旋转取左乘 Log。实体端点是原 64 个前导边缘点的中心，edge 为逐点平均。先按回合汇总，再在同 seed 内平均可用偏移，最后按基础 seed 等权。95% 区间为 20,000 次配对 seed bootstrap 百分位（20261218），未校正多重比较。

### 首帧结果

五档共 144 帧、30 个基础 seed。距离均为 µm，角度为 SO(3) 测地误差。表中 XYZ 为原点逐轴 MAE。A、B 是定位方法名，和后文所述轨迹来源分开。

|方法|X|Y|Z|平移|抓持点|角度 °|ADD|端点|边缘|Fixture 横向 / 轴向|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A 固定|628.61|54.36|84.07|648.96|621.26|.187|630.35|648.96|649.00|636.29 / 84.20|
|B 原流程|410.01|276.20|152.69|572.52|310.76|1.039|381.94|572.60|573.48|540.27 / 150.14|
|C H5|135.32|54.36|84.07|189.93|153.46|.187|162.51|189.93|190.03|155.56 / 84.40|
|D H5Z|135.32|54.36|12.26|157.05|114.67|.187|126.11|157.05|157.19|155.71 / 11.62|
|E XYZ|135.32|38.68|11.94|148.78|130.47|.187|131.87|148.79|148.94|147.22 / 11.53|
|F H5five|135.32|38.68|11.94|148.78|109.66|.162|119.42|148.79|148.90|147.22 / 11.53|
|G OO|131.05|27.49|12.26|140.22|133.76|.225|128.33|140.23|140.48|138.82 / 11.74|
|H OG|131.06|27.40|12.33|140.22|133.78|.225|128.34|140.22|140.47|138.79 / 11.82|
|GO|229.57|39.09|13.26|241.05|214.85|.158|220.40|241.05|241.15|239.52 / 13.95|
|GG|229.56|39.10|13.27|241.06|214.86|.158|220.41|241.06|241.15|239.52 / 13.96|
|GG-balanced|122.99|28.50|7.24|134.97|85.00|.183|96.46|134.98|135.13|134.27 / 7.52|

|配对差|改善 / 平 / 恶化|均值|中位数|95% 区间|
|---|---:|---:|---:|---:|
|均衡 − H5，ADD|28 / 0 / 2|−66.05|−63.54|[−83.18, −49.71]|
|均衡 − H5，端点|25 / 0 / 5|−54.96|−52.52|[−73.39, −36.87]|
|H5Z − H5，ADD|29 / 0 / 1|−36.40|−36.48|[−46.74, −26.45]|
|XYZ − H5Z，ADD|7 / 0 / 23|5.76|8.32|[1.96, 9.17]|
|H5five − XYZ，ADD|26 / 0 / 4|−12.45|−10.82|[−17.54, −7.15]|
|OO − H5five，ADD|11 / 0 / 19|8.92|10.71|[0.06, 17.97]|
|OG − OO，ADD|15 / 0 / 15|0.007|−0.002|[−0.010, 0.025]|
|GG − GO，ADD|5 / 0 / 25|0.006|0.008|[−0.002, 0.013]|
|GO − OO，ADD|1 / 0 / 29|92.07|97.21|[76.61, 105.62]|
|均衡 − GG，ADD|30 / 0 / 0|−123.94|−129.10|[−132.71, −114.12]|

- 固定 λ=1e−4 时，精确 OG 与 OO 两个预测位姿间验证 ADD 平均 0.0755、最大 0.6444 µm，物理五档相对 GT 的 ADD 为 137.725 和 137.724。各自选模后同取 1e−6。改变监督坐标没有实质收益。GO 和 OO 还同时改变最优 λ，方向仅适用于该合成设计和 Encoder。GG 与均衡同取 .01，训练分布的影响明显。
- 保留 H5 X 仅加 Z 即能减少端点误差 32.88 [23.13,43.07]。H5five 相对 XYZ 同取 .01，旋转降低全表面误差，端点却相差仅 0.0024。固定为 1e−4 后两者 ADD 差变成 +8.78 [−6.35,24.35]。OO 比 H5five 的端点更好而 ADD 更差，二者非 X 轴的 λ 也不同。不能将全部差异归给保留 X 或增加旋转。
- 均衡原点有符号 XYZ 为 +35.37/−22.42/+1.94，抓持点 XYZ MAE 为 83.58/3.75/7.03。Rx/Ry/Rz MAE 从 H5 的 .075/.135/.075° 到 .037/.155/.053°，Ry 仍弱。+0.5 mm 档整体角误差 .173→.268°。五档先验渲染、两次 CPU 编码加线性读出与重建约 45.55 ms/帧，原流程 B 归档约 681.61 ms。未计离线评价与合法性复核，来源及设备调度不统一，不作实时加速结论。

|归档 / 偏移 mm|帧|ADD H5 → 均衡|端点 H5 → 均衡|
|---|---:|---:|---:|
|历史正常|14|123.88 → 30.79|135.28 → 56.95|
|历史 0|6|102.19 → 29.44|117.74 → 63.57|
|历史 −1|5|165.18 → 152.06|191.90 → 165.56|
|历史 +1|6|171.04 → 130.00|179.55 → 202.27|
|五档 0|29|114.02 → 38.09|141.35 → 77.00|
|五档 −0.5|30|128.49 → 68.65|169.89 → 112.17|
|五档 +0.5|29|166.41 → 92.75|181.56 → 112.24|
|五档 −1|28|173.77 → 126.08|192.77 → 129.40|
|五档 +1|28|244.07 → 163.57|266.69 → 242.11|
|L 合并偏移|87|181.17 → 110.60|204.04 → 150.86|

按真实所需 X 分层，五档四层的基础 seed 数为 5、23、30、29，可跨层重复。ADD 依次由 107.74/115.78/144.95/206.38 降至 14.03/42.09/82.26/142.36。≤50 µm 层的 X 修正绝对值 19.47→6.82，X MAE 22.45→7.35，样本很少。+1 mm 的均衡头 28/28 过冲，X MAE 234.72→240.23。−1 mm 有 6/28 欠修，平均欠 95.08，另 22 个过冲，整体 X MAE 138.56→122.07。方向判断沿用 1 µm 死区，增益仅在所需量超过 50 µm 时统计，不参与推理。

|五档 ADD|OO|OG|GO|GG|均衡|均衡端点|均衡角度 °|
|---|---:|---:|---:|---:|---:|---:|---:|
|current|128.33|128.34|220.40|220.41|96.46|134.98|.183|
|random71|118.76|118.76|124.64|124.64|95.05|181.88|.241|
|random72|119.19|119.18|111.39|111.39|74.78|123.34|.186|
|random73|121.57|121.57|100.19|100.19|82.37|134.12|.221|

均衡方案 current 相对三个随机初始化的 ADD 差依次 +1.41 [−2.08,4.78]、+21.68 [11.09,31.68]、+14.09 [3.96,23.70]，仅 11、8、9 个 seed 改善。角度优势未稳定转化为表面和端点优势。保留全部对照，不依物理结果改选 Encoder。

### 固定动态预测的几何与控制回放

沿用原五折 current 单帧 C 与历史 D 的折外预测，仅替换重建初始 pose。相对首帧预测的抓持点平移和左乘旋转保持不变。三种控制来源各 87 条，共 261 条、66,007 个动作前帧。保留提前失败，未使用末动作后观测。每个方法每帧按当前传感器条件复核合法性，所有 436 张输入的首帧输出及 33 组全程重建均无非法，未使用回退。A、L 轨迹缺少原定位 B 时，在其各自首帧按原 Top-8、两轮精化和重排重算。L 首帧 H5 与实际控制估计一致，逐帧 H5 三组 ADD 复现上轮结果。

|L 来源初始化|全程 ADD 保持 / C / D|端点 保持 / C / D|D 边缘|D 横向 / 轴向|D 角度 °|D 最后动作前 ADD|
|---|---:|---:|---:|---:|---:|---:|
|H5|190.91 / 187.89 / 187.74|244.26 / 224.75 / 224.16|224.28|185.96 / 105.85|.234|192.87|
|H5Z|151.00 / 143.75 / 143.59|211.85 / 188.28 / 187.64|187.82|185.88 / 15.34|.234|149.47|
|XYZ|163.01 / 149.53 / 149.36|213.44 / 178.86 / 178.18|178.38|175.39 / 16.90|.234|154.38|
|H5five|155.08 / 142.59 / 142.41|213.45 / 178.86 / 178.17|178.34|175.39 / 16.89|.210|148.36|
|OO|163.95 / 147.73 / 147.49|221.30 / 172.68 / 171.81|172.12|169.53 / 15.21|.254|151.29|
|GG|321.02 / 317.96 / 317.83|355.43 / 350.06 / 349.46|349.57|347.30 / 20.53|.197|325.84|
|均衡|134.85 / 120.19 / 119.98|215.38 / 177.62 / 176.92|177.06|175.85 / 10.72|.203|131.97|

均衡初始化加 D 相对保持，全程 ADD 差 −14.87 [−19.48,−10.52]，27/30 改善，端点差 −38.46 [−50.34,−26.64]，28/30 改善。H5 的 ADD 差仅 −3.17 [−9.51,3.76]。均衡初始化下动态 ADD 保持/C/D 为 76.52/33.70/33.47。D 相对 C 的绝对 ADD 差仅 −0.21 [−0.37,−0.06]。全表面和端点的最优组合不同。

|均衡初始化，来源 / 偏移|保持 → D 全程 ADD|保持 → D 端点|保持 → D 的 TCP 平移命令偏差|
|---|---:|---:|---:|
|L 0|83.16 → 53.11|180.26 → 116.54|1.617 → 0.800|
|L −1|168.36 → 138.80|248.63 → 164.98|2.604 → 1.811|
|L +1|157.23 → 173.72|215.72 → 250.64|1.755 → 1.680|
|A 各档|160.73 → 134.86|273.85 → 216.74|2.383 → 1.552|
|B 各档|147.35 → 127.44|240.35 → 193.15|2.228 → 1.483|

+1 mm 仍退化。H5 的保持→D 绝对 ADD 增加 19.49，均衡增加 16.49 [4.22,29.35]，均衡端点增加 34.92 [3.84,67.67]。该档均衡动态 ADD 77.50→30.86，但逐点初始与运动误差的平方分解交叉项从 −22,639 到 +32 µm²，原有误差抵消基本消失。交叉项只解释平方距离，不能直接相加两个 ADD。该档 TCP 平移差 −0.076 [−0.281,0.136]，仅 15/29 改善。

冻结 18D Actor 使用同帧实测本体、参考和上一实发命令，各估计同时用于 Actor 和 Plug→TCP 力臂。逐帧 GT 仅作诊断基准，已复核归档行为输入、输出和 TCP 目标，GT 输入与动作同上轮逐项相同。表中输入为归一化向量 L2，只有前六维变化。其余为相对 GT 的偏差，抖动为相邻 TCP 平移命令变化幅度，首帧不计。

|L 来源|输入|Plug 平移|TCP 平移|力臂|抖动|
|---|---:|---:|---:|---:|---:|
|H5 保持|2.057|3.052|2.915|244.25|1.852|
|H5 + D|1.734|3.115|2.969|224.16|1.869|
|H5Z + D|1.620|1.824|1.661|187.63|1.870|
|OO + D|1.623|1.636|1.559|171.80|1.869|
|GG + D|2.544|3.410|3.188|349.46|1.871|
|均衡保持|1.927|2.148|1.974|215.37|1.853|
|均衡 + C|1.488|1.534|1.409|177.62|1.870|
|均衡 + D|1.481|1.531|1.406|176.91|1.869|
|GT 首帧 + D，仅诊断|.726|.652|.597|79.03|1.872|

均衡 D 相对保持，TCP 平移偏差 −0.568 [−0.701,−0.434]，28/30 改善，抖动 +0.016 [0.012,0.022]。D 相对 C 仅 −0.0034 [−0.0074,0.0001]。实际控制未执行，不能推断接触、滑移或插入成功率。结果支持将先验约束首帧和抓持点动态重建作为后续模块化研究基础。优先检验 X 与 Ry 的可分辨性及正偏移过冲，暂不建议直接端到端训练。没有修改默认工作权重或部署路径。

各阶段 frames、trajectory、actor 的 CSV 保留逐回合结果，对应 `*_seeds`、`*_pairs`、`*_ci`、`*_summary` 保存逐 seed、差值、区间和均值，含三类数据、各方向和明确的来源字段。逐帧 NPZ 在 frames、trajectory、commands 中，复用的 H5 与 GT 原始动作详见上轮 commands。七张图为 coverage、pivots、first、response、encoders、motion、control。所有大文件留在实验缓存。

## 首帧抓持点 X 与 Ry 过冲归因（grasp-initial-x-ry-attribution-v1）

在 15f7aba 的缓存上完成。冻结全部模型和头，没有重拟合、选模、校准、门控、物理 reset、插入或线上修改。沿用已有 144 个五档首帧（30 个基础 seed）、87 个 L 来源首帧（30 个 seed）和 31 个历史诊断帧（20 个 seed）。三套分开，均为已研究归档。主方法为 current GG-balanced，保留 H5、OO、GG 和三个随机 Encoder 各自的均衡头。

### 复现

目标目录为 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-x-ry-attribution-v1/`。在仓库根目录执行。新目录从 plan 开始，已有完整归档只跑 tables 和 report。Kit 用于加载已有模块，没有创建物理环境。

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
t=scripts/grasp_initial_x_ry.py
python -u "$t" plan
python -u "$t" render --shard 0
python -u "$t" render --shard 1
python -u "$t" motion
python -u "$t" tables
python -u "$t" report
```

- 直接用上轮归档位姿，首帧目标从原始 TCP 左乘标签还原。合成和反事实复用每帧 low、关节、reference、valid 和原渲染器。相同先验 P 做参照，CPU FP32 两份 396×128 空间 Memory 先相减，再按原 FP64 系数读出。CNN 取位置编码前最后一块输出。最初单线程复算的 H5 X 曾与归档差 0.032 µm，已隔离该网格并按原线程配置重算。正式 144×7 项实测位姿复现通过，七维绝对容差 1e−10，未放宽。
- 物理归档分档先按回合，再对同 seed 可用偏移平均，最后基础 seed 等权。完整五档的斜率及不对称性只使用同一批 27 个 seed。合成先在上下文内汇总，再对 8 个验证上下文等权。配对区间按基础 seed 或验证上下文重采样 20,000 次，固定 20261218，取 2.5 和 97.5 百分位。差值为前者减后者，误差指标负值为改善。方向要求真实量和同向输出都超过 1 µm，增益只在真实修正绝对值超过 50 µm 时计算。过冲按实际方向投影超过所需量计算。均不用于推理。

### 原点误差的几何来源

物体局部 r=[0,0,0.0395] m，TCP 抓持点 g=p+Rr。以下 G 为抓持点 X 预测减真值，V 为 −(R̂−R)r 的 X 分量，O 为原点 X 误差。逐帧验证 O=G+V 和 O²=G²+V²+2GV。旋转用 Log(R̂ Rᵀ) 分三轴，枚举全部八个子集，按每个子集的精确刚体力臂变化计算 Shapley 值。小角度对照取 −ω×(Rr)。五档中 Ry 的平均绝对分摊为每档 66.34–167.55 µm，Rx、Rz 每档分别低于 0.015 和 0.073 µm。一阶总量与精确量单帧差最大 0.42 µm。Ry 主导旋转力臂，不能由此推断实际 Ry 运动主导原点误差。

|偏移 mm|n|G 均值 / MAE|V 均值 / MAE|O 均值 / MAE|同向 / 反向|抓持点 / 原点过冲|原点过冲中两项放大 / 仅力臂翻转|
|---|---:|---:|---:|---:|---:|---:|---:|
|0|29|3.54 / 14.67|27.96 / 66.32|31.50 / 68.64|11 / 18|15 / 5|1 / 3|
|−0.5|30|−52.36 / 52.36|79.26 / 93.85|26.91 / 97.05|11 / 19|30 / 19|11 / 0|
|+0.5|29|113.67 / 113.67|−157.49 / 167.58|−43.82 / 100.70|2 / 27|29 / 9|2 / 0|
|−1|28|−131.99 / 131.99|50.67 / 69.50|−81.32 / 122.07|11 / 17|28 / 22|11 / 0|
|+1|28|114.03 / 117.10|126.20 / 137.97|240.23 / 240.23|22 / 6|26 / 28|22 / 2|

距离单位 µm。两种过冲各自相对自身目标，最后一列统一投影到原点所需方向。+1 档另外 4 帧抓持点已过冲，力臂仅部分抵消。1974017、1974029 抓持点分别欠 19.47、23.54，力臂 +230.55、+414.90 导致原点过冲。−1 的抓持点偏差更一致，力臂多起抵消作用。±0.5 两侧抓持点均过冲，原点表现不同。≤50 µm 的五档子集仅 5 帧，G/V/O MAE 为 11.37/17.23/7.35，4 帧部分抵消。历史正常 14 帧对应 15.78/49.10/52.83。正常抓姿主要受力臂影响，不能把小的净误差视作两个分量都准。

|偏移 mm|G²|V²|2GV|O²|
|---|---:|---:|---:|---:|
|0|380|9347|−150|9576|
|−0.5|3180|31278|−9633|24825|
|+0.5|13499|35290|−35318|13470|
|−1|19385|10710|−11346|18750|
|+1|20007|35839|16943|72790|

表为逐帧计算后的均值（µm²），各列独立取整。跨归档 +1 的 G/V 有符号均值在 L 为 +124.37/+109.83，历史为 +86.02/+114.65。L 的 −1 为 −132.03/+30.11，历史为 −144.05/−16.35，历史负侧仅 5 帧。

27 个完整 seed 的负侧 / 正侧斜率以各自真实零档为锚，用实际目标差计算。中心偏差为零档预测减真值，中点非线性为零档预测减两端按真实 X 的线性插值。

|目标 / 半幅 mm|负侧 / 正侧|正减负 95% 区间|零档偏差 µm|中点非线性 µm|
|---|---:|---:|---:|---:|
|抓持点 0.5|1.108 / 1.220|[0.098,0.129]|2.14|−28.16|
|原点 0.5|1.051 / 0.862|[−0.245,−0.125]|21.47|48.04|
|抓持点 1|1.136 / 1.117|[−0.060,0.021]|2.14|9.30|
|原点 1|1.108 / 1.227|[0.051,0.193]|21.47|−56.04|

### 控制变量的合成响应

8 个验证上下文各取抓持点 X 为 0、±50、±150、±300、±500、±750、±1000、±1250 µm，Ry 为 0、±0.075、±0.15、±0.30、±0.45°。共 1,080 个抓持点网格状态，另 960 个固定原点 X 的非零 Ry 状态，两族共用 Ry=0 基准。保持抓持点 YZ 与其他旋转不变，精确计算原点。全部合法。下表真实 Ry=0，符号顺序为负 / 正。奇响应取正负预测差的一半，偶偏置取半和减零输入。

|幅度 µm|预测抓持点 X|预测 Ry °|预测原点 X|原点奇增益 / 偶偏置 µm|
|---|---:|---:|---:|---:|
|50|−50.95 / 52.88|−.001 / .002|−51.55 / 53.91|1.055 / 1.18|
|150|−109.06 / 110.93|−.121 / −.018|−192.35 / 98.46|.969 / −46.95|
|300|−299.09 / 301.79|−.003 / .010|−301.03 / 308.59|1.016 / 3.78|
|500|−527.77 / 599.52|−.023 / −.316|−543.55 / 381.63|.925 / −80.96|
|750|−748.96 / 751.39|−.000 / .003|−749.02 / 753.23|1.002 / 2.11|
|1000|−1113.02 / 1062.71|.030 / .135|−1092.43 / 1155.55|1.124 / 31.56|
|1250|−1249.83 / 1252.81|.009 / −.005|−1243.87 / 1249.21|.997 / 2.67|

纯 X 已产生强烈的档间非线性和虚假 Ry。纯 ±0.15° 时预测 Ry 为 −.050 / +.029°，虚假抓持点平移 +2.90 / −1.56 µm。+1000 µm 叠加 −.15 / +.15° 的原点误差交互项为 +37.91 / −28.31 µm，联合响应可放大也可抵消。不能用统一增益解释。

|读出|纯 X 诱发 Ry MAE °|纯 Ry 诱发抓持点 X MAE µm|纯 X 抓持点 MAE|原点交互绝对均值|物理五档抓持点 / 原点 MAE|
|---|---:|---:|---:|---:|---:|
|H5|固定 0|33.33|27.25|29.54|112.27 / 135.32|
|OO|.0775|6.39|43.24|39.35|132.17 / 131.05|
|GG|.0126|7.93|74.50|11.79|211.59 / 229.56|
|均衡 current|.0483|4.42|28.60|26.95|83.58 / 122.99|
|均衡 random71|.0822|4.02|18.95|39.63|45.28 / 170.12|
|均衡 random72|.0511|4.87|22.37|35.90|52.85 / 112.57|
|均衡 random73|.0590|2.74|26.19|41.78|61.52 / 121.44|

按 39.5 mm 力臂，.0483° 约对应 33 µm，反向串扰只有 4.42 µm。current 的纯 X 诱发 Ry 平均幅度在 8 个上下文内均低于三个随机对照，但在实际 +1 的纯 X 反事实为 .182°，随机为 .336/.162/.137°。物理抓持点精度也没有稳定训练优势。比较的是冻结 Encoder 与各自已锁定头的组合。

相对同 X、Ry=0 的配对，两族 960 对的 RGB 均存在变化。固定抓持点 X 时双侧 RGB RMS 变化 0.352/0.340 灰度级，CNN / 最终空间 Memory 相对 L2 为 2.69e−4 / 3.38e−5，预测抓持点 / 原点 X 平均绝对变化 7.83 / 21.29 µm。Ry 变化方向同向 91.8%，均值增益仅 .129。固定原点 X 改变 Ry 时对应 RGB 2.595/2.753，特征 2.21e−3 / 2.73e−4，预测抓持点 / 原点变化 170.31 / 151.39 µm，Ry 同向 60.5%，增益 .111。应保持不动的原点被明显误读。特征变化和方向响应说明存在可用线索，当前读出无法稳定分离，不能证明观测本身不可辨识。

### 同帧八角点反事实

对 144 帧分开，固定本条真实传感器条件，按相对 P 的抓持点平移与左乘旋转向量，用三个位选择抓持点 X、Ry、其余四轴取先验或实际值。每帧八种 GT 辅助位姿静态重渲染，1,152 个全部合法。对每个子集用预测减该子集自身的真实目标（抓持点 X、相对 P 的 Ry、原点 X），做完整容斥差分。另加实际观测预测减完整 GT 渲染预测。空集为零。3,024 行误差重建最大差 2.28e−13 以内。

原点 X 的逐项有符号均值，单位 µm。X 项包含纯 X 引起的预测旋转，Ry 项表示真实 Ry 单独变化的影响。二者与几何分解中的 G 和 V 不同。

|档位|纯 X|纯 Ry|其余|X×Ry|X×其余|Ry×其余|三阶|观测差|实测|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|21.22|4.66|13.68|0.92|−8.20|−2.86|1.97|0.11|31.50|
|−0.5|−39.71|39.38|9.46|3.56|11.20|−1.71|4.80|−0.07|26.91|
|+0.5|−49.27|2.89|23.80|−5.79|−16.46|−6.00|7.29|−0.27|−43.82|
|−1|−105.13|16.88|9.12|3.97|−8.60|0.13|2.11|0.19|−81.32|
|+1|235.70|20.48|21.47|1.27|−38.04|−4.39|3.59|0.15|240.23|

+1 档真实 X 单独变化，28/28 原点误差为正，抓持点预测偏高 110.20 µm，同时带出 +.182° 假 Ry。纯 X 项按帧扣除后原点 MAE 240.23→97.92，25/28 改善，均差 −142.30 [−179.96,−102.83]。仅扣除 X×Ry 项后为 238.95，扣除所有含真实 Ry 的项后为 219.27，后者仅 10/28 改善，差 −20.95 [−73.23,25.53]。该档 X×Ry 项绝对均值 20.07，X×其余四轴为 50.02。实际与完整 GT 渲染的读出差绝对均值仅 0.36，五档均小于 0.78。不能把有符号均值或绝对值之和当作贡献占比，也不能将扣项作为恢复算法。0 档去除所有含真实 Ry 的项后 MAE 从 68.64 降至 35.37，归因随抓姿明显变化。

### 训练覆盖

沿用上轮 training.csv 的 217 个抓持和 design.npz，六轴欧氏最近邻按标定抓持点 σ（54.75/7.54/103.78 µm，.08837/.15002/.11144°）固定标准化，另算抓持点 X 与 Ry 子空间。±1 mm 均在 750 和 1250 µm 之间。−1 / +1 到均衡训练集的平均六轴距离 3.88 / 3.96，二维距离 3.70 / 3.76。实际 Ry 均值 −.0312 / −.0316°，标准差 .156 / .196°，7/28 与 11/28 超过合成训练 Ry 范围。大偏移存在覆盖缺口，距离不能独自解释正负差异。

验证 O/G 的抓持点 Y 标准差 72.60 / 42.59 µm，OO 训练 54.19，均衡训练 4.09，五档物理仅 9.22。OO 和均衡头在上轮共同验证 ADD 为 44.81 / 64.41，物理为 128.33 / 96.46。验证干扰分布更接近原训练设计的部分维度。五档对 OO、均衡的平均最近邻距离分别为 2.28、3.17，简单按距离也不能预测完整 ADD 排序。尺度、联合覆盖与特征到位姿的映射均可能影响结果，本轮不重拟合，无法确定改变某个采样因素后的净收益。

### L 来源首帧替换与动态回放

87 条、22,185 个动作前状态。A 用原均衡头，B 仅将抓持点 X 取 GT，C 仅去掉 Log(R̂ R_GTᵀ) 的 TCP Ry 误差并按 Exp 恢复，保留预测抓持点，D 同时修正两项，E 用完整真实首帧。所有旋转替换后重新计算原点。B–E 仅为理想化归因。分别保持或叠加同一条锁定的五折折外历史运动 D，不重算动态输入。原估计和完整 GT 端点直接复用。同帧冻结 Actor 和映射保留原机器人、参考和上一实发命令，逐帧 GT 作诊断参照，核对了原输入、目标和 GT 命令。

全档按基础 seed 平均。每格为保持 / 加动态 D，距离 µm，Actor 为归一化输入 L2。

|首帧|绝对 ADD|端点|Actor|TCP 平移|
|---|---:|---:|---:|---:|
|A 原始|134.85 / 119.98|215.38 / 176.92|1.927 / 1.481|1.974 / 1.406|
|B 仅抓持点 X|82.60 / 56.89|186.99 / 131.73|1.743 / 1.197|1.594 / 0.891|
|C 仅 Ry|132.00 / 106.40|207.64 / 137.91|1.865 / 1.141|2.085 / 1.276|
|D 两项|79.48 / 40.61|177.95 / 89.60|1.676 / 0.840|1.714 / 0.767|
|E 完整 GT|76.52 / 33.47|177.04 / 79.03|1.659 / 0.726|1.649 / 0.597|

+1 mm，29 个 seed。Δ 为叠加动态相对各自保持，负数为改善。

|首帧|ADD 保持 / 动态|Δ ADD [95% 区间]|改善 / 恶化|端点 保持 / 动态|TCP 平移 保持 / 动态|
|---|---:|---:|---:|---:|---:|
|A|157.23 / 173.72|+16.49 [4.22,29.35]|11 / 18|215.72 / 250.64|1.755 / 1.680|
|B|80.00 / 66.09|−13.92 [−26.07,−0.65]|22 / 7|184.22 / 156.34|1.498 / 0.933|
|C|147.62 / 142.73|−4.88 [−13.06,3.55]|19 / 10|197.54 / 168.90|1.966 / 1.442|
|D|78.77 / 39.04|−39.74 [−45.39,−34.17]|29 / 0|180.84 / 87.04|1.801 / 0.779|
|E|77.50 / 30.86|−46.64 [−53.62,−39.84]|29 / 0|181.66 / 72.82|1.754 / 0.565|

+1 档动态 ADD 都由 77.50 降至约 30.86 µm。原始保持 / 动态的逐点平方交叉项 −22,639 / +32 µm²，两项同时替换则为 −1,600 / +11。原始保持时的误差抵消使更新后的绝对精度退化。仅修正抓持点 X 恢复了平均 ADD 收益，仅修正 Ry 的 ADD 差区间跨零，但端点改善 28.64 [8.66,48.25] µm。两项一起修正后端点与 TCP 平移偏差分别降低 93.80 和 1.022 µm。没有执行这些反事实动作，不能据此推断插入成功率。

**下一步只建议做等预算的合成监督分布对照。** 优先检验连续抓持点 X 与独立正负 Ry 在训练档之间的联合覆盖，保留纯 X 时 Ry=0 的约束。证据支持检验档间泛化和虚假旋转，尚不能认定只改采样即可消除过冲。未启动下一轮。

归档中 physical、counts、near、curves、asymmetry 分别记录物理分解、过冲分类、近零、完整配对响应及正负差。grid、parity、ambiguity、response 记录合成网格与对照，factorial 记录八角点及移除各项后的 MAE。coverage、distribution、correlations 记录最近邻、分布与相关。motion 保存逐回合与逐帧重建和控制结果。带 seeds、pairs、ci 的表保留配对单位、差值及区间。六张图为 lever、curves、response、interaction、coverage、motion。正式表只读取 samples 下的 152 份数据和 motion 下的 87 份轨迹。

## 首帧六维连续 X 监督与 Ry 独立扰动

`grasp-initial-continuous-supervision-v1` 在相同预算下比较了 6 种合成监督。仅改变首帧独立线性头的训练分布。**连续 X 覆盖是主要收益来源**。单独重新分配 Ry 没有改善五档 ADD，扩大 Ry 后真实旋转响应增强，纯平移误报和部分姿态误差也变大。

### 冻结协议与复现

- 复用 `grasp-initial-6d-readout-v1` 的 217 抓持先验、48 个训练和 8 个验证上下文、GG-balanced（A）特征、参数与验证记录。抓持点在 CAD 坐标 (0,0,39.5) mm，TCP 系左乘旋转，精确恢复原点。四套冻结 Encoder 共用图像，取 396×128 空间 token 的观测减先验渲染，float32 差分。零截距六输出 Ridge 沿用训练特征整体尺度、CUDA float64 求解和总权重 240。每个上下文等权，9 个有符号位置等权，每位置 9 行等权，按整数位置分配权重。每组 3,888 行，未剔除或补样。A 在每个上下文抽一个非零位置逐元素验证缓存，新拟合 5×4 套，每套 5 个 λ。
- 设计种子 20261219。A/C/E 用 0、±50、±300、±750、±1250 µm。B/D/F 共用按 0、175、525、1000、1250 分界、每区分 48 层独立乱序取点的镜像表，无 ±500 或 ±1000 锚点。非零绝对幅度数 4→192，含零最大相邻间隔 500→17.25 µm，连续幅度 3.56–1247.10 µm。两种有符号均值及中位数都为零，标准差 701.98→669.11，绝对均值 522.22→516.81，P5/P95 从 ±1250 变为 ±1137.72，四分位点从 ±300 变为 ±435.44。连续组同时改变了档内分布和二阶矩。
- A/B 按原表分配 Ry。C/D 在每上下文 36 对镜像中置换绝对幅度（含零），独立抽符号，拒绝会新增重复纯 X 的排列，保留 Y、Z、Rx、Rz 逐行值和各位置唯一纯 X。E/F 只将 C/D 非零 Ry 加倍。各组 48 条全零、每个非零有符号位置 48 条纯 X，Ry 正负各 947 条。Ry 标准差 0.08462°→0.16924°，非零幅度约 0.075/0.15°→0.15/0.30°。置换前后 X–Ry 线性相关都近零，Ry 与其余轴最大绝对相关 0.066→0.036，镜像约束仍在，不能声称统计独立。
- 主分析 λ=0.01。另一套在 1e−6、1e−4、0.01、1、100 中按原 O/G 各 512 个验证样本、中心与四类别等权 ADD 选模，同分取较大 λ。物理归档读取前锁定两套结果，稠密诊断不参与拟合或选模。current A–F 验证 ADD 依次 64.41、64.75、63.85、65.02、72.89、70.18 µm，仅 F 选模变化到 1e−6，验证 66.11，稠密原点 MAE 16.72→20.63，五档 ADD 61.14→68.13，+1 原点 MAE 130.99→146.08。验证排序与实际定位有差异。
- 独立目录 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-continuous-supervision-v1/`。归档 `manifest.json`、`design.npz`、samples/distribution/slots/correlations、train/grid、validation/selection、`locked.npz`、frames/motion 分片、curve/parity/cross、physical/counts/factorial/lever、ideal 及各组 units/means/pairs/ci 表和四图。大文件不入 Git。用已有归档只需 report，再汇总用 tables 和 report。下列完整命令仅针对新目录，复用原依赖与前序缓存。Kit 仅加载既有离线渲染和模型依赖，无物理场景步进。

```bash
conda activate pose2insert
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 POSE_DIAGNOSTIC_DEVICE=cpu
s=scripts/grasp_initial_continuous.py
python "$s" plan
for i in {0..5}; do python "$s" train_inputs --shard "$i"; done
python "$s" fit
for i in {0..3}; do python "$s" grid --shard "$i"; done
for i in {0..3}; do python "$s" frames --shard "$i"; done
python "$s" motion
python "$s" tables
python "$s" report
```

### 冻结 current，统一 λ 的结果

除角度（°）、增益和次数，距离均为 µm。每个验证上下文复用 255 个交叉状态，另有 100 个半步错位纯 X（−1237.5 至 1237.5，每 25 一点）。零点共享，共 2,840 个输入，无非法。稠密 101 点含零，旧锚点单列 8 个非零位置。各上下文先分别算指标再等权，最大列是各上下文最大值的均值。单调违反指原点响应相邻步非递增，分母每上下文 100。

|组|抓持点 X MAE|原点 X MAE / RMSE / P95 / 最大|旧锚点 MAE|单调违反|虚假 Ry MAE|+500 / +1000 的 Ry|纯 Ry 增益|跨 X 固定抓持点时 Ry 增益|
|---|---:|---|---:|---:|---:|---|---:|---:|
|A|48.81|63.89 / 82.10 / 177.12 / 213.09|3.96|15.38|0.0774|−0.316 / +0.135|0.252|0.129|
|B|15.02|13.21 / 16.37 / 30.38 / 38.32|16.17|2.13|0.0081|−0.014 / −0.015|0.231|0.080|
|C|48.88|65.54 / 84.39 / 182.91 / 221.87|3.85|17.00|0.0807|−0.327 / +0.134|0.292|0.134|
|D|14.99|13.27 / 16.24 / 30.03 / 37.29|16.24|1.00|0.0076|−0.006 / −0.014|0.273|0.080|
|E|48.84|118.96 / 165.18 / 372.66 / 487.99|9.12|29.13|0.1650|−0.673 / +0.259|0.590|0.322|
|F|15.22|16.72 / 20.28 / 37.41 / 51.44|18.12|7.63|0.0243|−0.031 / −0.054|0.600|0.242|

真实 Ry=−0.15/+0.15° 时，A 读出 −0.050/+0.029°，B −0.047/+0.029°，D −0.053/+0.036°，F −0.111/+0.068°。D→F 的纯 Ry 虚假抓持点 X 从 6.74 降到 4.72，固定 CAD 原点改变旋转时原点 X 平均绝对变化 145.37→123.93，但 X×Ry 联合原点交互绝对值 25.33→60.12。增益以同 X 的零 Ry 预测为基准，真实旋转仍低估。B 降低虚假旋转的同时响应也弱，不能判为已解耦。

### 三套已分析过的物理归档

下表中五档 144 帧来自 30 个基础 seed，L 来源 87 帧来自另 30 个，历史 31 帧来自 20 个。每个 seed 内先平均可用条件，再按 seed 等权。原点和抓持点分别相对固定先验计算真实目标，方向分母及输出均用 1 µm 死区，增益只取目标绝对值 >50 µm。原始先验 / H5 / OO 在五档的 ADD 为 630.35 / 162.51 / 128.33，实体端点 648.96 / 189.93 / 140.23。所有新头和保留基线初始估计均通过合法性检查。A 的全部首帧、反事实和旧网格与既有预测核对通过。

|组|五档抓持点 XYZ MAE|原点 XYZ MAE|Rx/Ry/Rz MAE|SO(3)|ADD / 端点|Fixture 横向 / 轴向|L 首帧 ADD|历史 ADD|
|---|---|---|---|---:|---|---|---:|---:|
|A|83.58/3.75/7.03|122.99/28.50/7.24|.037/.155/.053|.183|96.46 / 134.98|134.27 / 7.52|110.60|51.91|
|B|37.48/3.31/6.61|87.98/29.72/6.70|.039/.119/.035|.142|59.29 / 99.25|98.47 / 6.78|59.07|40.07|
|C|83.68/3.74/6.97|128.48/28.21/7.17|.037/.167/.052|.193|97.99 / 140.10|139.49 / 7.49|112.05|54.05|
|D|37.45/3.31/6.54|92.10/29.65/6.61|.039/.125/.035|.145|60.48 / 102.57|101.81 / 6.74|60.25|41.70|
|E|83.08/3.68/7.01|174.06/28.47/7.35|.037/.256/.051|.278|109.71 / 184.01|183.34 / 7.69|121.53|57.45|
|F|37.16/3.32/6.57|92.83/30.01/6.57|.040/.127/.035|.148|61.14 / 104.87|104.12 / 6.83|62.68|37.43|

|抓姿（mm）|帧数|A→B 原点 MAE|A→B ADD|A→B 抓持点 X 有符号误差|A→B 旋转力臂 X 有符号误差|
|---|---:|---:|---:|---:|---:|
|−1|28|122.07→93.47|126.08→70.14|−131.99→−38.39|+50.67→+39.53|
|−0.5|30|97.05→99.29|68.65→56.76|−52.36→−19.56|+79.26→+64.24|
|0|29|68.64→70.63|38.09→37.66|+3.54→+5.07|+27.96→+18.55|
|+0.5|29|100.70→73.74|92.75→51.97|+113.67→+35.94|−157.49→+11.79|
|+1|28|240.23→103.83|163.57→78.47|+114.03→+59.41|+126.20→+31.54|

+1 时原点过冲从 28/28 降至 23/28，过冲者平均 240.23→118.56，抓持点仍 26/28，平均 124.46→64.57。−1 时原点 22→16 次、抓持点 28→23 次，两误差项反向从 17 降至 12 帧，平均有符号误差接近零仍有 93.47 MAE。五档原点方向正确率 98%→96%，增益 0.985→0.970。近零（所需原点 X 修正绝对值 ≤50 µm）五档 5 帧，先验 / A / B 的 X MAE 为 8.59 / 7.35 / 32.71。历史 5 帧 A→B 为 22.20→48.56，L 8 帧为 28.09→20.78。近零回归仍不稳定。Z 的 B−A 为 −0.54 [−1.39, +0.26]，原点 Y、Rx 有小幅代价。

五档 144×8 个反事实逐行验证了误差重建。+1 原点有符号纯 X 项 A→B 为 +235.70→+81.02，其中抓持点 +110.20→+68.09，力臂 +125.50→+12.93。B 的纯 Ry、其余四轴、X×Ry、X×其余、Ry×其余、三阶、实际观测与 GT 渲染差依次 +20.51、+16.08、+0.69、−28.51、−4.90、+6.03、+0.03。各项带符号相加得到 +90.95，不能用绝对值占比解释。这里的 GT 仅作事后诊断。

### 受控差值与随机 Encoder

差值为前者减后者。区间为配对单位上 20,000 次有放回重采样的 95% 百分位区间，种子 20261219，未作多重比较校正。合成独立单位为 8 个上下文，物理按基础 seed。完整逐对差值、均值、中位数、改善/持平/恶化数、区间见各 `*_pairs.csv` 和 `*_ci.csv`。首行稠密原点区间 [−51.33,−49.82]，虚假 Ry [−.0693,−.0691]，均 8/8 改善。交互行用括号内两个方案差再作差。

|对比|稠密原点|虚假 Ry|五档 ADD [95% CI]|ADD 改善数 / 30|+1 原点 [95% CI]|
|---|---:|---:|---|---:|---|
|B−A|−50.68|−.0692|−37.17 [−43.37,−30.85]|30|−136.40 [−155.82,−116.09]|
|D−C|−52.27|−.0731|−37.51 [−43.94,−30.93]|30|−144.57 [−161.69,−125.22]|
|F−E|−102.24|−.1407|−48.57 [−56.79,−39.91]|30|−227.66 [−254.44,−192.97]|
|C−A|+1.65|+.0034|+1.53 [1.02,2.00]|3|+11.81 [6.33,17.37]|
|D−B|+0.06|−.0005|+1.19 [0.46,1.95]|7|+3.63 [−0.55,7.66]|
|E−C|+53.42|+.0843|+11.72 [8.69,14.34]|2|+106.62 [88.12,124.17]|
|F−D|+3.45|+.0167|+0.66 [−1.72,3.29]|16|+23.52 [11.69,34.58]|
|(D−C)−(B−A)|−1.59|−.0039|−0.34 [−1.01,0.34]|19|−8.17 [−13.98,−2.68]|
|(F−E)−(D−C)|−49.97|−.0675|−11.06 [−14.23,−7.77]|25|−83.09 [−103.28,−60.83]|

|B，统一 λ|稠密原点 / 虚假 Ry|纯 Ry 增益|五档抓持点 X / 原点 X|ADD / 端点|独立选模 ADD|
|---|---|---:|---|---|---:|
|current|13.21 / .0081|.231|37.48 / 87.98|59.29 / 99.25|59.29|
|random71|12.39 / .0073|.330|32.23 / 87.91|57.04 / 102.94|56.85|
|random72|13.06 / .0057|.327|30.07 / 89.51|55.79 / 104.00|63.73|
|random73|10.76 / .0082|.364|33.15 / 86.51|56.51 / 100.71|63.34|

统一 λ 时 current 在 B 的五档 ADD 仅分别赢 10、7、8 个 seed，端点赢 21、18、16 个。独立选模改变部分排序，不能推出稳定的 Encoder 训练优势。离散与连续只各锁定一次设计，Bootstrap 不包含设计种子的变异。

### 与已锁定的动态 D 组合

复用 L 来源 87 条、22,185 个动作前状态和原五折折外历史预测，首帧监督组 D 与动态读出 D 独立。仅替换初始刚体重建，保持原历史、渲染参考及冻结 18D Actor。复核真实行为输入和控制目标，原 A 的 ADD、动态 ADD、Actor 输入及 TCP 平移偏差与上轮一致。以下 +1 mm 共 29 个 seed，箭头表示同一首帧方案保持→叠加动态 D。最后两列为同一时刻相对 GT 控制的偏差。

|首帧|全程绝对 ADD|实体端点|ADD 改善数|Actor 输入 L2|TCP 平移|
|---|---|---|---:|---|---|
|A|157.23→173.72|215.72→250.64|11|1.945→1.966|1.755→1.680|
|B|100.04→84.35|179.30→133.26|23|1.776→1.228|1.639→1.001|
|C|158.74→176.81|219.68→259.58|11|1.973→2.041|1.760→1.710|
|D|100.67→86.12|180.15→137.16|22|1.775→1.252|1.634→1.020|
|E|183.10→212.13|270.59→346.60|8|2.331→2.741|1.877→2.066|
|F|104.44→91.22|189.50→150.03|22|1.832→1.334|1.672→1.083|

A 的 ADD 配对差 +16.49 [4.54,29.55]。B 为 −15.69 [−25.06,−5.20]，端点 −46.04 [−70.70,−18.58]。B 动态 ADD 77.50→30.87，旋转测地误差 0.320→0.201°。按相同 CAD 点的平方误差分解（µm²），初始项 8649，运动项 17563→3123，交叉项 −10367→−531。A 初始项 37102，交叉项 −22639→+32，保持时更强的误差抵消掩盖了动态精度收益。B 的 TCP 旋转偏差 0.000505→0.000329°，相邻平移变化 1.859→1.876，旋转变化 0.000105→0.000147°。TCP 偏差改善未同时减少抖动。旧 GT 替换上界保留在 ideal.csv，完整 GT 首帧加动态 D 在此档 ADD 30.86，仅为诊断。

全部偏移按 seed 等权，B 绝对 ADD 97.78→71.73、端点 191.10→127.51，TCP 平移偏差 1.720→0.972。几何和控制反事实均来自原动作后的固定观测。没有执行反事实命令，没有新增物理数据或闭环成功率结论。冻结网络、原 H5、动态头、工作权重及默认路径均未改动。

**结论与边界**　连续覆盖降低了档间失真（剔除零点的 100 个位置原点 MAE 64.53→13.34），代价是旧锚点精度降低。单纯置换不保证去相关，每个有符号位置有非零 Ry 的上下文从 48 变为 45–48。较大 Ry 范围缓解旋转低估，但未同时解决交互、近零和过冲。数据支持下一步在 B 的连续监督上固定分布，单独比较线性与非线性残差读出对真实旋转及近零的影响。当前没有同分布下的容量对照，不能将残差归因于线性容量上限，也不足以优先启动 Encoder 预训练。未开展后续实验。

## 历史分支交接索引

原 AGENTS 中的阶段记录按以下位置归档。各实验的完整表格和命令沿用上文，按实验名或小节标题检索。历史交接原文可在 [08283b3 的 AGENTS.md](https://github.com/hakaqaq/pose2insert/blob/08283b35a163693dbdb162184f6d401796821182/AGENTS.md) 逐项追溯。以下路径以各节的缓存根目录为准，记录的是当时的执行情况。

|研究段|原记录所在位置及易混淆的复现信息|
|---|---|
|硬件、渲染与几何|从“AutoMate 00015 单组资产”到“固定 in-hand 位姿库与 Top-8 检索”。`--insert` 对齐与 `--touch` 孔沿轻触为不同前奏。`--observe` 刚性深度与 `--observe-rgb --enable_cameras` 光学代理分开。100 对 CAD 采样、00015 的 SDF、Powell 局部 RGB 基准及几何 Mask 评分分别保留。|
|首帧与时序|“真实 reset 首帧感知训练”下的固定四例、48/8/8、冻结评分和 RGB 重排，继而是 12/4/4 的阶段 B。保留 `expanded_best.pt`、`sequence-pose/temporal_best.pt` 及追加监督的 `stability_temporal_best.pt`，不将四例拟合纳入新测试。|
|早期联合 PPO|阶段 C 单环境 `--joint-ppo` 的 check/train/evaluate 与 continue/continue-eval 分开。原四例沿用旧滑移定义，续训用抓持点，40 轮 10,240 步。轻触前奏验收、IndustReal 的 1,000 点 SDF/SAPU 移植、SBC disabled、混合奖励及孔口固定初态依次见对应小节。混合 v2 第 4 轮中断，保留第 3 轮和已采集 rollout。|
|采集与执行|parallel-infra、旧四环境长训（已停止清理）、fast-reset-parallel、64 槽长训各自归档。`fast-reset-parallel-v1/batched64-v1/joint.pt` 指向 `round_107.pt`。差分 `progress-sdf-sapu-v1` 暂停在第 11 轮。历史 Leaky PLAI 用 `--execution-mode leaky`。见首节 Nominal 对照、近目标课程、GT 策略、35082/51010 求解器与力臂诊断及 `oracle-easy-v1/reference-memory-v1/`。仅记录力的诊断续行不能外推到正式保护。|
|Bridge 消融|“Bridge 纯 PPO 的探索和装配位姿进展”中 B 显式用 `--reward-profile pose-progress`，A 用 sdf-progress。B 的 `--bridge-budget-50 --resume --rollouts 50` 已完成，20/50 轮均 2/8，独立保留旧评估。当时其他 progress 实验仍按原 20 轮预算。后续 `oracle-bridge-critic-success10-v1/round_10.pt`、Actor epoch/minibatch、181D、Plug-centric、joint-alignment、feedback-response 与 18D、47D 的方案及命令见相应节。47D 补评留在 `baseline175_eval05/`。|
|18D 保存与分支|第一次 20,666 动作在第 5 轮保存时中断，`oracle-bridge-task-relative18-interrupted5-v1/` 的五份动作归档与日志单列，只能恢复第零轮。另起运行十轮 41,352 动作，完整逐轮保存，核对用 `scripts/check_task_relative_save.py`。其后 18D budget50 实际在 30 轮停止，勿与前述 50 轮 B 混淆。18D Bridge 在线联合到 35、原孔口末帧联合到 58。GT 从零分支的 29–30 轮接续原 28 轮，评估结果见“原孔口 18D 在线预测与冻结感知适应”。|
|冻结 B 与 Decoder|18D 目录下的 perception-ablation、pose-stage-diagnostic、rgb-consistent-retrieval、decoder-supervised、decoder-root-cause、grasp-prior-hybrid、signed-grasp、decoder-x 系列及 matched 系列均有独立记录。历史匹配监督见 `decoder-matched-supervision-v1/frozen-x-fit/` 和 frozen-x-schedule。自参照漂移解释需看固定 λ=100 的对照。UniTac2Pose 本地 480/1,920 步、冻结精化路线、Memory 探针和 signed-x 配对与更新审计见“同组真实观测与共享候选的 X 交叉响应”下各节。区别实际 AdamW 轨迹归因与假设移除损失。|
|原孔口故障与抓姿研究|依次查冻结适应、近裁面审计、单次拒绝、离线重定位、单次重定位及持续更新必要性。离线审计当时的建议已有后续物理记录。之后从固定先验、抓姿 X 泛化、可读性、残差分解、局部解耦到 H5、动态与首帧六维的记录按末尾章节顺序延续。一次与二次核小节所建议的 H5 闭环已完成。X–Ry 归因的 8×255=2,040 个合成状态是最近交叉网格的旧部分。|

## 连续监督原任务与完成范围

此处保留用户指定的 `grasp-initial-continuous-supervision-v1` 操作范围，**十二项均已执行并停止**。详细数值、图名、命令与数据目录见[同次实验记录](#首帧六维连续-x-监督与-ry-独立扰动)。这里不产生新的采样或执行预算。

|项|锁定要求与交付位置|
|---|---|
|1 固定条件|复用 217 抓持先验、48/8 上下文、current 与随机 71/72/73、原传感器及 CAD 渲染。实测减固定先验渲染，396×128 空间特征，抓持点六维零截距 Ridge、精确刚体恢复。每上下文 81 样本、每组 3,888，按上下文及有符号采样位置等权，保持原监督总权重。|
|2 六组|A 沿用原 GG-balanced 及缓存。B 只连续 X，C 只重排 Ry，D 同时改变两项，E/F 只放大 C/D 的 Ry。共享上下文、图像处理和 Y、Z、Rx、Rz 逐行扰动，六组均执行四套 Encoder。|
|3 连续 X|原 0、±50、±300、±750、±1250 µm 与连续 0 加四对幅度对照。B/D/F 共用预锁分层随机表，在 0–175、175–525、525–1000、1000–1250 µm 每区间跨 48 个上下文分层，每上下文每区间一幅度、正负镜像，每位置九行同 X。保留全零和纯 X，不另加 500、1000 锚点。分布均值、标准差、分位数、幅度数和间距见 distribution。|
|4 Ry|A/B 不动。C/D 每位置留一纯 X，其余 36 对在每上下文内置换 Ry 绝对幅度（含零），独立赋符号、保持镜像、边缘分布和正负平衡，排除新增重复纯 X。E/F 仅放大非零 Ry 两倍，尺度只来自训练标定。绕抓持点旋转，精确恢复原点。按 slots、correlations、samples 核对条件覆盖、相关及纯扰动数。训练非法取共同有效行、不补样，本次无排除。|
|5 选模|原有设备、精度、特征维数及仅用训练集的归一化。按整数位置分配权重。统一 λ=0.01 与独立五档 λ 的 O/G 两中心四类别等权 ADD 选模并列。全部模型在物理评价前锁定。|
|6 连续响应|8 个验证上下文另用不参与拟合或选模的 ±1250 µm 域内 25 µm 半步错位点加零。分别输出抓持点 X、Ry、恢复原点 X、有符号误差、局部斜率、奇增益、偶偏置。dense、curve、parity 区分全域、旧档与档间，记录 MAE、RMSE、P95、最大、单调违反、各区间过冲和欠修正。|
|7 交叉解耦|复用原 X–Ry 全网格及固定抓持点 X、固定原点 X 两类几何歧义对照。检查双向虚假响应、实际 Ry 方向和增益、原点保持及联合非线性交互。单列 +500、+1000 µm 的旧 −0.316°、+0.135° 及真实 ±0.15° 响应。仅压低假旋转不能证明解耦。见 cross、response。|
|8 已有物理首帧|五档 144、L 87、历史 31 分开。保留先验、H5、OO、原均衡组。physical、frames、near、counts 记录抓持点和原点 XYZ、旋转各轴与测地误差、ADD、实体端点、Fixture 横轴向、方向增益、两种过冲次数及幅度、非法数。逐 seed 检查 ≤50 µm、+1 过冲、−1 抵消和力臂分解。|
|9 八组合归因|五档 144 帧复用抓持点 X、Ry、其余四轴的全部子集。factorial、lever_means 分离单项、X×Ry、其余交互、观测与渲染差，核对 +1 档原 +235.70 µm 的纯 X 项及平移和旋转来源。GT 限事后诊断。|
|10 动态与控制|四套 Encoder 中仅 current 做六种初始化的保持与锁定五折动态 D。L 的 87 条、22,185 个动作前状态，沿用参考与重建。motion 记录绝对/动态 ADD、端点、旋转、平方分解、Actor 输入、TCP 平移旋转命令偏差及相邻抖动。单查 +1 档，ideal 保留上轮 GT 理想参照。所有命令离线。|
|11 受控比较|连续 B−A、D−C、F−E，重排 C−A、D−B，扩围 E−C、F−D，另算两个差中差。四项主指标是稠密原点 X MAE、虚假 Ry MAE、五档 ADD、+1 原点 X MAE。合成按上下文、物理按基础 seed 配对，保留均值、中位数、改善/恶化、95% Bootstrap 区间和逐对数据。|
|12 表征与结论|相同监督比较四套 Encoder 的连续位置、虚假与真实 Ry、抓持点、原点、ADD 及端点。交付连续响应、交叉热力图、逐 seed 配对及动态对照图，分别回答档间失真、虚假旋转、Ry 重排及扩围、过冲与近零、Z 等轴保持、动态退化、Encoder 训练价值、容量限制及是否需新训练。|

只拟合独立六维 Ridge。未更新 Encoder、原 Decoder、H5、Actor、Critic 或动态头，未新增网络、比例校准、阈值、门控或部署变更，未启动物理仿真、PPO、Touch2Trace 或后续模型实验。归档复用不构成新独立测试。

## 首帧非线性六维读出（grasp-initial-nonlinear-6d-v1）

**完整二次核没有改善当前主对照。** 固定连续 B 的数据、冻结表征和几何后，current 在五档归档的 ADD 从 59.29 上升到 65.52 µm。验证集独立选模可以大幅增强合成旋转响应，同时带来更大的纯 X 虚假 Ry，且没有改善归档 ADD。以下首帧字母只用于本节。A 是上节连续 B 的线性 L，B 是完整二次 Q。物理来源 L 仍指历史 H5 控制，动态 D 仍指先前锁定的五折预测。

### 数据、拟合与复现

在 `34173ab` 基础上用 `scripts/grasp_initial_nonlinear.py` 进行。固定先验来自原 217 个独立训练抓持。每个训练上下文先拼接原 6D 的 banks[4400+ii] 与连续监督分片 extra，再用 index[1] 恢复 B 的 81 行，保留重复设计权重。核对 episode、slot、六轴标签和精确刚体逆变换。48 个上下文，9 个位置各 9 行，共 3,888 行，等权，总权重 240。另 8 个验证上下文，O/G 各 512 行。训练、验证和 8×355 个诊断输入均复用归档，未重新采样或标定。物理归档没有保存所需的完整差分特征，沿用原静态渲染和冻结单帧编码，用实际同帧条件恢复。全部线性预测与对应归档逐帧复核，包括八组合。

同一 low，实测减固定先验渲染的空间 Memory 以 FP32 原序作差，排除机器人 token，396×128 展平。抓持点位移用 µm，TCP 左乘旋转向量用度训练。恢复时转米和弧度，R̂ = Exp(ω̂)R₀，p̂ = p₀ + Δĝ − (R̂−R₀)r，r = (0,0,0.0395) m。全程没有比例校准、门控、截断、真值回退或网络更新。

- 令 w 为和为一的样本权重，S = diag(√(240w))，z 为特征除以训练加权均方范数的平方根。内积矩阵 G = zzᵀ，L 核为 G，Q 核为 G + G⊙G。无截距、无显式二阶展开。以 d = ΣwᵢKᵢᵢ 统一尺度，原核对照 d = 1。归档系数为 S(SK S/d + λI)⁻¹SY/d，预测直接左乘未除 d 的交叉核。尺度只来自训练数据。CUDA FP64，零差分六轴输出严格为零。
- 每套 Encoder 先用线性核复核，再拟合 Q。固定 λ=0.01 的 current 验证最大差 4.78×10⁻¹¹ µm、1.21×10⁻¹³° 以内。四套固定及独立选模的最大差 1.99×10⁻⁷ µm、1.53×10⁻⁹° 以内。推理沿用已核对的线性原始系数。独立选模按 O/G 中心、pure/near/mixed/large 四类等权完整 ADD，同分取大 λ。原核和归一核分别选。读取物理评价前锁定。
- 按 SK S/d 的特征值 s 计算有效自由度 Σs/(s+λ)。Qdf 仅根据训练谱求解，匹配对应 L 在 0.01 的自由度。current 的 L、归一 Q、原 Q 核迹为 3888、3888、9552.65，加权迹为 240、240、589.67。加权特征值中位数分别为 2.82e−6、2.65e−5、6.52e−5，P95 为 .00153、.00508、.01248，最大为 101.71、84.72、208.15。统一迹后谱形仍不同。各 Encoder 原加权全谱在同名 npz，归一时除对应 divisor，分位数在 spectrum.csv，逐 λ 的自由度在 scores.csv。
- current、random71、72、73 的 L 选 λ 依次为 .01、1e−4、1e−6、1e−6，归一 Q 为 1e−4、1e−6、1e−6、1e−6，原 Q 为 1e−4、1e−4、1e−6、1e−6。Qdf 匹配 λ 依次为 .032744、.024781、.024518、.023340。

主对照为 current 固定 λ、统一尺度的完整 Q 减 L。每个物理来源内先按回合，再按同 seed 可用偏移，最后按独立 seed 等权。合成按上下文等权。95% 区间为配对单位有放回 20,000 次的百分位区间，随机种子 20261219，未校正多重比较。三套物理仿真数据均已多次使用，仅为诊断归档。合成验证的选模和诊断也共享上下文。各表距离为 µm，角度为度。

|主指标|L|Q|均差 [95% 区间]|中位差|改善 / 持平 / 恶化|
|---|---:|---:|---|---:|---|
|五档 ADD|59.29|65.52|+6.23 [3.64,8.53]|+7.25|5 / 0 / 25|
|实体插入端中心|99.25|100.90|+1.64 [−1.93,4.56]|+2.67|13 / 0 / 17|
|跨 X 抓持点固定 Ry 增益|.07949|.07826|−.00123 [−.00152,−.00090]|−.00128|0 / 0 / 8|
|同上配对响应 MAE|.22419|.22461|+.00042 [.00039,.00045]|+.00044|0 / 0 / 8|
|稠密纯 X 虚假 Ry MAE|.00813|.00795|−.00018 [−.00037,.00003]|−.00019|6 / 0 / 2|

|current|λ|有效自由度|验证 ADD|稠密原点 X / 虚假 Ry|跨 X 增益|五档 ADD / 端点|
|---|---:|---:|---:|---|---:|---|
|A，L 亦为 Lsel|.01|119.89|64.75|13.21 / .00813|.07949|59.29 / 99.25|
|B，归一 Q|.01|202.89|65.49|13.15 / .00795|.07826|65.52 / 100.90|
|Qdf|.032744|119.89|71.71|17.56 / .00546|.03322|68.49 / 107.27|
|Qsel|1e−4|1323.75|57.49|9.39 / .01498|.64117|61.99 / 110.66|
|Qraw|.01|300.54|63.20|10.35 / .00918|.14174|62.24 / 96.23|
|Qrawsel|1e−4|1749.87|55.06|9.61 / .01546|.74124|63.79 / 114.41|

Qdf 的五档 ADD 差 +9.20 [6.65,11.49]，1/30 改善。Qsel 对 Lsel 为 +2.70 [−5.73,11.30]，15/30 改善，端点差 +11.40 [−13.14,37.39]。Qraw 的端点差 −3.02 [−6.41,.69]。选模时同时改变了正则化强度与有效自由度，不能把这些变化都归因于多项式阶数。

### 稠密响应与旋转辨识

每个上下文沿用 100 个错位 X 加零和 255 个交叉状态，零点共享，全部合法。下表最大值为各上下文最大值的均值。过冲和欠修正按有符号目标方向统计，次数为上下文均值，幅度为对应单侧误差在全网格上的均值。增益为单侧各非零位置预测除目标的平均，偶偏置取镜像均值减零点的绝对值。

|位置与读出|MAE / RMSE / P95 / 最大|非递增次数 / 100|正 / 负增益|偶偏置|过冲次数 / 幅度|欠修正次数 / 幅度|
|---|---|---:|---|---:|---|---|
|抓持点 L|15.02 / 18.01 / 31.72 / 42.16|1.50|1.031 / 1.025|4.76|55.50 / 8.16|44.50 / 6.86|
|抓持点 Q|14.14 / 17.03 / 29.80 / 36.58|0|1.033 / 1.027|4.50|51.75 / 7.35|48.25 / 6.79|
|原点 L|13.21 / 16.37 / 30.38 / 38.32|2.125|1.013 / 1.007|7.28|50.63 / 6.97|49.38 / 6.24|
|原点 Q|13.15 / 16.13 / 30.63 / 35.97|.125|1.020 / 1.009|7.53|51.88 / 6.77|48.13 / 6.38|

每个 X 使用同位置 Ry=0 的预测作基准。响应为预测 Ry 减基准，误差为响应减真实 r，增益为响应除 r。等权正负成对时平均增益等于对称响应斜率。G 固定抓持点 X，O 固定 CAD 原点 X，纯 Ry 取 G 的 X=0。跨 X 含全部 15 个位置。上节约 .080 的归档值为 .0794897092。下表均为 L→Q，前两档在训练幅度内，后两档仅检查外推。

|绝对 Ry|纯 Ry 增益|G 增益|G 响应 MAE|G 正 / 负方向正确率 %|O 增益|O 响应 MAE|
|---|---|---|---|---|---|---|
|.075|.251→.192|.0753→.0761|.06935→.06929|93.3/85.8→93.3/94.2|.0680→.0450|.06990→.07163|
|.15|.254→.205|.0799→.0789|.13802→.13817|96.7/100→96.7/100|.0433→.0310|.14351→.14536|
|.30|.231→.185|.0842→.0808|.27474→.27575|100/100→100/100|.0526→.0432|.28423→.28705|
|.45|.186→.155|.0785→.0772|.41466→.41524|100/100→100/100|.0539→.0462|.42574→.42921|

纯 Ry 增益 .23072→.18437，MAE .19120→.20114，方向均全对，虚假抓持点 X 7.17→9.28。G 有符号响应误差 −.00117→−.00063，正负方向正确率 97.50/96.46%→97.50/98.54%，跨位置增益标准差 .05175→.04299，零点绝对偏置 .00874→.00779。旋转引起的抓持点 X 变化误差 8.14→7.62，原点 X MAE 155.19→156.10。O 对应增益 .05445→.04133，位置标准差 .05515→.05727，抓持点变化误差 35.78→36.65，原点 MAE 147.77→149.83。O 中已扣除保持原点所需的真实抓持点运动。

G 排除 X=0 后，Ry 和原点交互绝对值分别 .03534→.02519、18.41→11.35。+1000 µm 位置增益 .053→.104，−500 µm 则 .096→.091，整体没有稳定增强。Qsel 在纯 Ry 达 .900，跨 X 训练范围内 / 外增益 .658 / .624，跨 X MAE .09242，但位置标准差升到 .167，稠密虚假 Ry 升到 .01498，原点单调违反达 8.625 次。方向正确、响应更一致与真实幅度恢复应分开判断。

### 归档首帧、近零与反事实

五档 160 次交接尝试中有 144 个合法帧（30 个 seed），L 来源 96 次中有 87 个合法帧（30 个 seed），历史 31 帧由正常 14 与扩大 X 后 17 帧组成（20 个 seed）。沿用原分母，未新增或重试。262 帧每帧 33 个读出及 3 个历史基线，共 9,432 个结果，非有限、姿态非法及当前条件渲染非法均为零，先验和八组合渲染无失败。ADD 用 16,384 个同序 CAD 点，端点用实体插入端中心。

|归档|抓持点 XYZ MAE|原点 XYZ MAE|Rx/Ry/Rz MAE|SO(3)|ADD / 端点|Fixture 横向 / 轴向|抓持点 / 原点过冲次数（过冲者平均幅度）|
|---|---|---|---|---:|---|---|---|
|五档 L|37.48/3.31/6.61|87.98/29.72/6.70|.0394/.1186/.0346|.1415|59.29/99.25|98.47/6.78|121 (41.73) / 77 (87.27)|
|五档 Q|47.70/3.19/8.35|86.76/31.63/8.40|.0419/.1168/.0421|.1450|65.52/100.90|99.89/8.43|131 (51.36) / 82 (89.12)|
|L 来源 L|40.38/2.47/6.98|85.03/25.49/7.02|.0348/.1138/.0308|.1311|59.07/93.03|92.02/6.93|65 (48.84) / 43 (89.82)|
|L 来源 Q|48.90/2.34/8.95|84.48/28.65/9.05|.0386/.1121/.0422|.1378|66.14/96.09|94.71/8.89|73 (57.11) / 45 (91.32)|
|历史 L|27.26/2.32/4.91|62.82/16.09/4.72|.0213/.0902/.0278|.1020|40.07/67.71|67.12/5.04|26 (36.97) / 10 (84.21)|
|历史 Q|30.16/1.97/8.03|69.38/17.36/7.95|.0227/.0917/.0337|.1061|46.45/74.94|73.71/7.79|26 (41.92) / 11 (80.09)|

先验 / H5 / GG-balanced 在五档的 ADD 为 630.35 / 162.51 / 96.46，在 L 来源为 701.75 / 181.17 / 110.60，在历史为 296.20 / 129.06 / 51.91。本次归档中的 GG 指 GG-balanced。历史正常 14 帧 L→Q 的 ADD 为 30.52→35.51。

|偏移 mm|帧|ADD L→Q|端点 L→Q|抓持点 X 有符号误差 L→Q|旋转力臂 X 有符号误差 L→Q|
|---|---:|---|---|---|---|
|−1|28|70.14→74.98|104.04→96.17|−38.39→−61.23|+39.53→+56.56|
|−.5|30|56.76→55.05|110.57→102.56|−19.56→−32.92|+64.24→+74.83|
|0|29|37.66→39.72|78.22→80.80|+5.07→+5.26|+18.55→+17.94|
|+.5|29|51.97→58.94|83.07→87.34|+35.94→+45.23|+11.79→+15.74|
|+1|28|78.47→97.32|108.36→124.79|+59.41→+79.92|+31.54→+36.45|

+1 的 ADD 差 +18.85 [13.28,24.87]，原点过冲从 23 到 27 次，过冲者均值 118.56→122.82。抓持点过冲从 26 到 27 次，幅度 64.57→82.93。−1 的原点 X MAE 从 93.47 降到 81.03，抓持点 MAE 却从 51.84 升到 65.38，力臂绝对误差 65.46→65.69，两项反向从 12 到 17 帧，存在较强抵消。逐帧验证原点误差等于抓持点误差加旋转力臂误差。

八组合以抓持点 X、Ry、其余四轴为三个因素，GT 仅用于离线反事实和评价。对误差做子集反演，并加观测与完整 GT 渲染的差，逐行验证重建。在 +1 档原点 X 上，各项为有符号均值。

|方案|纯 X（抓持点 + 力臂）|纯 Ry|其余|X×Ry|X×其余|Ry×其余|三阶|观测差|合计|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|L|81.02 (68.09 + 12.93)|20.51|16.08|.69|−28.51|−4.90|6.03|.03|90.95|
|Q|96.39 (87.34 + 9.04)|18.92|14.50|2.11|−16.23|−1.46|2.08|.06|116.36|
|Qsel|73.27 (60.18 + 13.09)|14.70|48.81|−.74|−21.48|−9.12|11.59|.28|117.32|

五档绝对纯 X 诱发 Ry 项为 .01418→.01319，纯 Ry 的旋转误差项 .10649→.11187。Qsel 的纯 Ry 误差项仅 .02245，但纯 X 虚假旋转项达 .03929，其他四轴引起的 Ry 有符号项从 L 的 .01366 上升到 .08493。理想网格的响应没有稳定迁移到联合扰动。

对抓持点和 CAD 原点分别按同帧真实所需 X 修正划分。下表计数按帧与未修正先验比较，均值按 seed 等权。小幅取 (50,250]，边界及数值持平用 1e−8 µm 浮点容差。

|五档条件|帧 / seed|修正前 MAE|绝对更新 L→Q|修正后 MAE L→Q|改善 / 恶化 L→Q|
|---|---|---:|---|---|---|
|原点 ≤50|5 / 5|8.59|35.69→39.24|32.71→36.27|1/4→1/4|
|抓持点 ≤50|13 / 13|21.97|28.18→31.46|7.82→10.90|11/2→8/5|
|原点小幅|25 / 23|122.22|83.15→85.35|74.79→78.36|21/4→21/4|
|抓持点小幅|16 / 16|71.20|83.40→83.41|18.73→20.57|16/0→16/0|

完全相同输入的归档零差分和显式零向量都无更新。稠密网格近零原点 MAE 3.84→8.62，小幅 12.48→14.71。O 验证原点 X=0 且有其他扰动的 80 行，绝对更新 53.82→61.55，均恶化。G 验证抓持点 X=0 且有其他扰动时 7.76→8.26。历史及 L 来源原点近零分别为 48.56→52.32、20.78→21.43。其他划分、计数、更新和逐单位差值见 synthetic_near 和 physical_near 系列表。

### 输出归因、动态定位与 Actor

仅在抓持点平移和旋转向量中换轴，再做精确刚体恢复。所有混合方案均为预定诊断，未按结果选部署方案。下游只用 L 来源的 87 条轨迹和 22,185 个动作前状态，核对每条 seed 属于对应测试折，按原五折动态 D 复合初始位姿。保持和动态均在同帧重算冻结 18D Actor、Plug→TCP 映射。归档行为输入和策略均值最大差为零，TCP 目标平移 / 旋转复算最大差 .00740 µm / .0000248° 以内。没有执行反事实命令或更新动作历史。

|初始方案|Q 覆盖轴|五档 ADD / 端点|保持→动态绝对 ADD|保持→动态端点|保持→动态 TCP 平移偏差|
|---|---|---|---|---|---|
|A|无|59.29 / 99.25|97.78→71.73|191.10→127.51|1.720→.972|
|B|全部|65.52 / 100.90|101.23→78.51|188.36→130.29|1.701→1.019|
|C|抓持点 X|65.87 / 102.13|102.56→78.91|192.37→132.03|1.745→1.023|
|D|Ry|58.24 / 96.56|96.08→70.19|186.66→123.65|1.685→.943|
|E|抓持点 X 和 Ry|64.57 / 98.90|100.95→77.51|187.89→128.24|1.711→.997|
|F|三旋转|58.80 / 98.06|96.16→70.81|186.92→125.33|1.678→.965|
|G|三平移|66.22 / 102.48|102.77→79.32|192.60→132.38|1.742→1.024|
|Qsel|全部，验证选模|61.99 / 110.66|103.09→79.53|209.79→154.20|1.646→1.008|

C 的五档 ADD 差 +6.58 [3.78,9.04]，G 为 +6.93 [4.16,9.34]，主要代价出在平移，尤其抓持点 X。单换 Ry 的 D 为 −1.05 [−1.83,−.26]，21/30 改善，端点 −2.69 [−4.86,−.41]。其中 −1 档 ADD 降 4.97，+1 档升 .79。物理 Ry MAE 差仅 −.00182 [−.00589,.00255]，不能把位姿均值的改善解释为稳定的真实旋转恢复。

|方案|动态 ADD|SO(3)|初始 / 运动 / 交叉平方项 µm²|18D 输入 L2|TCP 旋转偏差|相邻平移 / 旋转变化|
|---|---:|---:|---|---:|---:|---|
|A 保持|76.52|.30866|5926 / 17093 / −5045|1.793|.000526|1.853 / .000105|
|A 加动态|33.47|.18923|5926 / 3724 / −526|1.158|.000328|1.870 / .000145|
|B 保持|76.52|.30877|7314 / 17093 / −6107|1.784|.000529|1.853 / .000105|
|B 加动态|33.47|.19290|7314 / 3724 / −586|1.186|.000346|1.870 / .000145|
|仅 Ry 加动态|33.47|.18726|5712 / 3724 / −637|1.134|.000325|1.870 / .000145|

完整 Q 自身加动态后绝对 ADD 降 22.72，27/30 改善。与 L 同加动态相比，Q 的绝对 ADD 差 +6.79 [3.79,9.85]，仅 6/30 改善，端点差 +2.79 [−.95,6.50]，TCP 平移差 +.0477 [.0224,.0732]。Qsel 加动态的 ADD 差 +7.80 [.20,15.65]。仅换 Ry 加动态相对 A 加动态，三项差分别为 −1.54 [−2.66,−.40]、−3.86 [−6.79,−.81]、−.0282 [−.0457,−.0094]。这是同观测回放的条件差，尚无闭环成功率证据。

### Encoder 与成本

|Encoder|稠密原点 X L→Q|虚假 Ry L→Q|纯 / 跨 X 增益 L→Q|五档 ADD L→Q|端点 L→Q|独立选模 ADD L→Q|
|---|---|---|---|---|---|---|
|current|13.21→13.15|.00813→.00795|.231/.079→.184/.078|59.29→65.52|99.25→100.90|59.29→61.99|
|random71|12.39→11.59|.00731→.00764|.330/.077→.293/.088|57.04→61.47|102.94→101.73|56.85→57.86|
|random72|13.06→12.20|.00574→.00623|.327/.067→.252/.078|55.79→58.42|104.00→102.32|63.73→60.38|
|random73|10.76→9.36|.00821→.00776|.364/.116→.275/.111|56.51→61.52|100.71→100.62|63.34→59.11|

固定 λ 下，current 的 Q 五档 ADD 仅分别赢 9、5、11 个 seed。以 current 的 Q−L 减去对应随机 Encoder 的 Q−L，ADD 交互差分别为 +1.81 [−.39,4.23]、+3.61 [1.64,5.62]、+1.22 [−1.17,3.88]。端点均有交叠，未发现非线性条件下稳定的预训练优势。未据此改选 Encoder。

4090 D 上独立进程，首条 L 归档首帧，均使用 CPU 静态 CAD 与 current Encoder，CUDA FP64 读出。读出含差分向量传输及结果返回。完整定位含 low、先验合法性和渲染、两次编码、读出、刚体恢复及输出复检。排除读取归档与打包时间。首次加载为新进程测量，未清系统页缓存。预热 5 次，稳定 50 次，均使用同一观测。以下时间单位为 ms。

|项目|L|Q|
|---|---:|---:|
|系数 / 尺度 / 支持向量|304128 / 0 / 0|23328 / 1 / 3888|
|实际读出存储（字节，含 Q 的 FP32 支持库）|2433290|788487044|
|Kit 及依赖 / Encoder 与渲染器 / 读出加载|1743 / 383 / 9.64|1791 / 381 / 382.88|
|进程最终 / 峰值 RSS，MiB|1804 / 1804|1913 / 3934|
|PyTorch GPU 加载 / 推理峰值，MiB|2.32 / 11.22|1504.18 / 1513.14|
|首次读出 / 完整|15.993 / 90.41|43.400 / 118.18|
|预热中位读出 / 完整|.190 / 65.72|1.863 / 66.89|
|稳定中位读出 / 完整|.192 / 64.08|1.862 / 65.94|
|稳定 P95 读出 / 完整|.205 / 66.14|1.868 / 67.82|

CPU RSS 含 Kit 等共享开销，GPU 为 PyTorch 分配器口径，支持向量驻留 FP64。单帧测量不证明硬件实时性。完整 Q 成本更高，也未给出一致精度收益。暂保留连续 B 线性参照。仅 Ry 混合的局部收益和弱正则条件下的合成响应支持继续讨论轻量、分轴的残差 Decoder 对照，不能推出神经网络有效、所有非线性无效或 Encoder 是唯一瓶颈。尚未批准或启动后续实验。

### 归档与使用

本次目录在 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-nonlinear-6d-v1/`。直接读 manifest.json、locked.json、reproduction.csv、spectrum.csv、scores.csv 及各 *_means.csv、*_ci.csv。每套 Encoder 的 .npy 为有序 B 支持库，.npz 为线性权重、二次系数、训练特征尺度与谱。独立计时包 current_L.npz、current_Q.npz 中的 Q 还需 current.npy。训练和物理缓存分开，任何旧文件均未替换。

- curve、parity、dense、cross、ry、positions、joint 保存响应、逐位置斜率和配对指标。dense.png、rotation_G.png、rotation_O.png、heat_G.png、heat_O.png 分别给出连续响应、各 X 的预测曲线及二维配对响应和误差。
- physical、counts、factorial、pure_lever、motion 及 frames/、motion/ 保存逐帧与逐轨迹数据。近零见 *_near_*，计算开销见 timing_L/Q.csv 和 cost_L/Q.json。配对表 *_pairs.csv 保存逐 seed 或逐上下文差值。*_ci.csv 的 lower/equal/higher 是数值下降/相等/上升次数，增益须结合目标 1 解释。
- 查五档主比较筛选 frames_pairs.csv 中 arm=five、group=all、encoder=current、contrast=B-A。动态主比较为 motion_pairs.csv 的 all、B-A_D。与混合 D 的差别见 D-A_D。标签中下划线末尾 D 才表示动态方法。

已有归档无需重跑。以下为新目录复现流程，fit 拒绝覆盖并执行恢复及拟合，grid 写入诊断预测，synthetic、physical_stats、motion_stats 和 plot 写表或图。frames 使用归档和静态渲染，motion 只计算同帧命令，costL/Q 各启动独立进程。使用原有离线 Kit 入口，确认各 Kit 阶段打印 COMPLETE。首次 motion 因提前导入优化器导致两套 SciPy 混用，在读取模型前中断。将 brentq 导入限于核拟合后完成，环境不变。

```bash
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
f=scripts/grasp_initial_nonlinear.py
for stage in fit grid synthetic frames physical_stats motion motion_stats costL costQ plot; do
    python -u "$f" "$stage" || break
done
```

复核四套读出的验证 ADD、混合轴索引、历史 B 的特征顺序与预测、三套逐 seed ADD 和端点配对、五折归属及行为命令重放均通过。没有更新 Encoder、原 Decoder、H5、动态头、Actor、Critic、工作权重或部署路径。没有物理步进、PPO、神经网络训练或 Touch2Trace。

## 首帧 Ry 正则化与多轴串扰（grasp-initial-ry-regularization-v1）

2026-12-16 在 `05a0814` 上接续。只拟合单列 Ry Ridge，问题是能否增强实际旋转反馈，同时保住连续 B 的平移和整体定位。实验入口 [grasp_initial_ry_regularization.py](scripts/grasp_initial_ry_regularization.py)。本节用 µm 和度，ADD 为 16,384 个同序 CAD 点的平均距离，端点为实体插入端中心。

### 控制、匹配与选模

- 直接加载上一节按共享缓存 index 恢复的有序支持库和标签。217 抓持标定的固定先验不变。连续 B 共 48×9×9=3,888 行，每行权重 240/3,888。四套 Encoder 分别用当前减固定先验渲染的 396×128 空间 Memory，不含机器人 token。验证为另外 8 个上下文，O/G 各 512。2,840 个诊断输入复用这 8 个上下文，未加入验证打分或训练。
- 每个 Encoder 固定各自连续 B 线性 λ=.01 的抓持点 Δg 和左乘旋转向量 ω 的 Rx、Rz。只换 ωy，再由 `R̂=Exp(ω̂)R_prior`、`p̂=g_prior+Δĝ−R̂r` 恢复。A 令 ωy=0，仍有其余五项更新。B/D 为 L 的 .01/.0001，C/E 为 Q 的 .01/.0001。B、C 对应上节 A、混合 D。current 的 E 只复用上节 Qsel 的 Ry。随机 Encoder 的 E 同样固定 .0001，与其上节 Qsel 不同。
- 沿用训练行平方范数均值开根号归一化。L 用内积 G，Q 用 G+G⊙G，再除训练加权平均对角线。交叉核同尺度。无常数项。复用已有系数，其余仅对 Ry 双精度求解。七个 λ 为 10 的 −6 至 0 次幂。加权训练谱 s 的收缩为 s/(s+λ)，总和为有效自由度。Qm 匹配 B，Lm 匹配 E，四套均可达。current 的 Qm 为 .0327438351，Lm 为 .0000150379。
- 每核分别最小化 Ry 坐标 MAE 或重建后的完整 ADD，中心等权、每中心 pure / near / mixed / large 等权，并列取较大 λ。A、匹配点不参选。原六轴联动的历史 ADD 选择单列保留。先写 manifest，冻结系数、匹配和 locked.json，再评价网格、物理归档和反事实。物理全曲线仅作探索，未重选方案。
- 四套 Ry 专用选择均为 λ=1。固定五轴的 ADD 选择按 L/Q 为 current 1/1、random71 1/1、random72 .1/1、random73 .001/1e−6。上轮 current 六轴一起变时为 .01/.0001。验证中每中心 320/512 的 Ry 为零，类别等权后占 67.5%。current 选出的 L0/Q0 对应 Ry MAE .03148/.03111，A 为 .02813。验证偏好接近零的更新，不能据此认定真实旋转可读。
- 按合成上下文或基础 seed 配对，同 seed 先等权平均可用偏移，各来源独立汇总。百分位 Bootstrap 20,000 次，种子 20261219。区间为逐项 95%，未做多重比较校正。全部物理数据为历史反复使用的仿真归档，不能视作新的独立测试或实物证据。

### current 正则化曲线与谱方向

下表训练、验证均为 Ry MAE，验证 ADD 按上述八层等权。G 固定抓持点 X，纯为 G 的 X=0。虚假 Ry 用稠密纯 X 的 101 点。离散为每个上下文各 X 平均增益的总体标准差，交互为非零 X、Ry 上相对两个单项的混合差绝对均值。

|组|λ|df|训练|验证|验证ADD|纯增益|G增益|虚假Ry|离散|交互|
|---|---|---|---|---|---|---|---|---|---|---|
|L6|1e-06|2366.38|0.01338|0.15554|79.34|0.98052|0.89425|0.02471|0.14245|0.05063|
|L5|1e-05|1470.78|0.02152|0.16153|80.53|0.96714|0.82116|0.02171|0.14894|0.05829|
|D|0.0001|744.80|0.03186|0.14749|76.54|0.87569|0.59241|0.01974|0.14494|0.07445|
|L3|0.001|312.83|0.04602|0.09919|68.86|0.60405|0.27381|0.01345|0.12216|0.07581|
|B|0.01|119.89|0.05554|0.05750|64.75|0.23072|0.07949|0.00813|0.05175|0.03534|
|L1|0.1|44.16|0.05748|0.04271|63.92|0.05623|0.01616|0.00371|0.01279|0.00977|
|L0|1|16.45|0.05737|0.03148|63.49|0.01048|0.00248|0.00150|0.00243|0.00198|
|Lm|1.504e-05|1323.75|0.02306|0.16029|80.10|0.95846|0.79431|0.02154|0.14810|0.06076|
|Q6|1e-06|3337.60|0.00270|0.24736|95.04|0.98421|0.92339|0.01686|0.11401|0.04383|
|Q5|1e-05|2452.67|0.00950|0.17027|76.97|0.98446|0.84578|0.01593|0.14090|0.05844|
|E|0.0001|1323.75|0.02171|0.14068|71.72|0.89974|0.64117|0.01498|0.16715|0.07235|
|Q3|0.001|547.53|0.03975|0.12135|71.01|0.58915|0.30657|0.01117|0.12602|0.06644|
|C|0.01|202.89|0.05397|0.06327|65.15|0.18437|0.07826|0.00795|0.04299|0.02519|
|Q1|0.1|72.27|0.05721|0.04149|63.73|0.03416|0.01376|0.00334|0.00843|0.00498|
|Q0|1|24.71|0.05727|0.03111|63.47|0.00519|0.00195|0.00165|0.00129|0.00080|
|Qm|0.03274|119.89|0.05649|0.05022|64.21|0.08006|0.03322|0.00546|0.01926|0.01126|
|A|—|0.00|—|0.02813|63.50|0.00000|0.00000|0.00000|0.00000|0.00000|

对同一加权 Gram 补算特征向量并核对归档谱。L/Q 的 25%、50%、75% 和最大特征值分别为 (2.82e−7, 2.82e−6, 3.26e−5, 101.71) / (5.38e−6, 2.65e−5, 1.49e−4, 84.72)。投影为 Uᵀ√W y，按轴用平方和归一。s<.01 时 Ry 能量占 93.75% / 92.66%，抓持点 X 仅 .092% / .079%，Z 仅 .298% / .212%。s<.0001 仍有 28.90% / 15.26% 的 Ry 能量。训练拟合 Ry 能量相对标签能量（投影能量乘收缩平方求和）从 B 的 5.14% 到 D 的 52.80%，C 的 6.12% 到 E 的 65.79%。小谱值方向同时携带可用响应和干扰，X/Z 只比较标签投影。各方向投影与收缩见 spectrum_*.npz，按谱段的自由度、拟合和残差能量见 spectral_bands.csv。

### 偏置、响应与定位

X 为 0、±50/150/300/500/750/1000/1250。以各位置 Ry=0 为 bias，response 为减去 bias 的预测增量，逐点验证 `pred−r = bias+(response−r)`。下表为 G 所有位置的增益、扣偏 MAE 和原始 MAE，方向正确率按正/负真实旋转分别统计。最后两列为固定 CAD 原点 X 的 O 增益与不应发生的原点 X 运动绝对均值。逐 X 偏置见 positions.csv，逐点带符号数据见 cross.csv。

|组|G增益|扣偏MAE|原始MAE|绝对偏置均值|正确(+)|正确(−)|O增益|O虚动|
|---|---|---|---|---|---|---|---|---|
|A|0.00000|0.24375|0.24375|0.00000|0.00000|0.00000|0.00000|156.70|
|B|0.07949|0.22419|0.22419|0.00874|0.97500|0.96458|0.05445|146.19|
|C|0.07826|0.22461|0.22461|0.00779|0.97500|0.98542|0.04133|146.29|
|D|0.59241|0.10490|0.10501|0.01585|1.00000|0.99583|0.45652|82.40|
|E|0.64117|0.09242|0.09105|0.01705|0.99583|0.99583|0.42248|83.83|
|Qm|0.03322|0.23561|0.23561|0.00559|0.98333|0.97917|0.01787|152.16|
|Lm|0.79431|0.06754|0.06707|0.01815|1.00000|0.99792|0.64062|59.38|
|L0|0.00248|0.24314|0.24314|0.00134|0.98542|0.95208|0.00182|156.34|
|Q0|0.00195|0.24327|0.24327|0.00136|0.98333|0.98125|-0.00005|156.63|

G 按绝对幅度分层，每格为增益 / 扣偏 MAE / 原始 MAE。前两档为训练范围内，后两档为外推。

|Ry|±.075|±.15|±.30|±.45|
|---|---|---|---|---|
|B|0.0753 / 0.0694 / 0.0694|0.0799 / 0.1380 / 0.1380|0.0842 / 0.2747 / 0.2747|0.0785 / 0.4147 / 0.4147|
|C|0.0761 / 0.0693 / 0.0693|0.0789 / 0.1382 / 0.1382|0.0808 / 0.2758 / 0.2758|0.0772 / 0.4152 / 0.4152|
|D|0.6181 / 0.0319 / 0.0323|0.6190 / 0.0586 / 0.0576|0.5915 / 0.1226 / 0.1236|0.5410 / 0.2065 / 0.2065|
|E|0.6520 / 0.0310 / 0.0280|0.6646 / 0.0520 / 0.0508|0.6413 / 0.1097 / 0.1084|0.6068 / 0.1769 / 0.1769|

按 B→D→E 的顺序，跨位置增益增加 .51292 [.50792,.51697] 和 .04876 [.04587,.05222]，第一步占 B→E 增量的 91.3%。反过来，C−B 为 −.00123，E−C 为 +.56291。交互 +.04999 [.04738,.05313]，比例随分解顺序变化。匹配自由度后 Qm−B 为 −.04627，E−Lm 为 −.15313。Q 在这两个匹配点都有更低的纯 X 假旋转和验证 Ry MAE，也付出真实响应降低的代价。同弱 λ 下 E 的 G 增益高于 D，但 O 增益更低、G 离散更大。不能将扣偏后的增益当作多轴绝对精度。

### 三套历史物理归档

五档 160 次尝试有 144 个合法交接帧（30 个基础 seed），L 来源 96 次有 87 个（30 个 seed），历史 31 帧（20 个 seed）。沿用全部可用帧，未重试或补样。四套各 17 方案共 17,816 个结果，无非法位姿或渲染，反事实输入均有效。逐帧断言五个固定输出与全线性完全相同，刚体正逆变换闭合。Ry 指相对先验的左乘向量坐标误差，区别于 frames_means 中 ry 的相对 GT 旋转对数分量。RMSE 与 P95 以 seed 等权分配到各帧。Fixture 横向和轴向分列。

|five|有符号Ry|RyMAE|RMSE|P95|SO(3)|CAD原点XYZ|抓持点XYZ|X力臂MAE|ADD|端点|横向|轴向|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|0.03243|0.13512|0.19448|0.37140|0.1553|97.21/29.73/6.73|37.48/3.31/6.61|93.12|61.49|107.25|106.57|6.77|
|B|0.05224|0.11857|0.18686|0.37538|0.1415|87.98/29.72/6.70|37.48/3.31/6.61|81.71|59.29|99.25|98.47|6.78|
|C|0.06263|0.11675|0.18451|0.37395|0.1395|84.61/29.72/6.68|37.48/3.31/6.61|80.45|58.24|96.56|95.75|6.81|
|D|0.02377|0.11615|0.16728|0.36427|0.1400|79.63/29.71/6.66|37.48/3.31/6.61|80.07|56.38|92.59|91.86|6.63|
|E|0.11241|0.14609|0.22116|0.52715|0.1687|107.70/29.69/6.63|37.48/3.31/6.61|100.71|64.96|119.61|119.04|6.97|
|Qm|0.04842|0.12281|0.18872|0.38075|0.1449|88.68/29.73/6.70|37.48/3.31/6.61|84.63|59.12|99.64|98.90|6.79|
|Lm|0.02590|0.13831|0.19540|0.43262|0.1606|93.62/29.71/6.69|37.48/3.31/6.61|95.34|60.32|105.64|105.01|6.59|
|L0|0.03444|0.13293|0.19343|0.37563|0.1534|95.71/29.73/6.72|37.48/3.31/6.61|91.61|61.06|105.89|105.18|6.77|
|Q0|0.03596|0.13136|0.19258|0.37360|0.1522|94.29/29.73/6.72|37.48/3.31/6.61|90.53|60.59|104.60|103.87|6.77|

|L|有符号Ry|RyMAE|RMSE|P95|SO(3)|CAD原点XYZ|抓持点XYZ|X力臂MAE|ADD|端点|横向|轴向|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|0.01804|0.12668|0.16743|0.35561|0.1434|92.17/25.50/6.99|40.38/2.47/6.98|87.31|61.30|99.72|98.74|6.98|
|B|0.03256|0.11377|0.15669|0.35970|0.1311|85.03/25.49/7.02|40.38/2.47/6.98|78.41|59.07|93.03|92.02|6.93|
|C|0.04679|0.11212|0.15750|0.35765|0.1298|80.04/25.49/7.03|40.38/2.47/6.98|77.28|57.55|89.04|88.02|6.92|
|D|0.03378|0.12441|0.19099|0.48097|0.1470|99.08/25.48/7.09|40.38/2.47/6.98|85.75|65.60|109.64|108.97|6.71|
|E|0.15070|0.17317|0.26484|0.60204|0.1908|130.92/25.46/7.26|40.38/2.47/6.98|119.37|74.42|139.71|138.96|6.86|
|Qm|0.03095|0.11516|0.15977|0.35173|0.1334|83.84/25.49/7.00|40.38/2.47/6.98|79.37|58.60|91.95|90.80|6.95|
|Lm|0.05597|0.14854|0.22851|0.60206|0.1691|115.42/25.48/7.12|40.38/2.47/6.98|102.39|71.31|125.96|125.43|6.68|
|L0|0.02025|0.12429|0.16625|0.35427|0.1415|90.76/25.50/6.99|40.38/2.47/6.98|85.66|60.86|98.36|97.33|6.98|
|Q0|0.02177|0.12321|0.16569|0.35355|0.1405|89.49/25.50/6.99|40.38/2.47/6.98|84.92|60.46|97.23|96.16|6.98|

|history|有符号Ry|RyMAE|RMSE|P95|SO(3)|CAD原点XYZ|抓持点XYZ|X力臂MAE|ADD|端点|横向|轴向|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|-0.04594|0.12169|0.13370|0.25779|0.1317|83.62/16.10/4.82|27.26/2.32/4.91|83.88|46.49|87.07|86.74|5.07|
|B|-0.01663|0.09019|0.10872|0.20024|0.1020|62.82/16.09/4.72|27.26/2.32/4.91|62.16|40.07|67.71|67.12|5.04|
|C|-0.00885|0.09166|0.11346|0.23400|0.1033|63.38/16.09/4.68|27.26/2.32/4.91|63.18|40.66|68.46|67.79|5.07|
|D|0.01700|0.07872|0.11082|0.21436|0.0942|54.35/16.07/4.79|27.26/2.32/4.91|54.26|37.40|60.09|59.30|5.03|
|E|0.12535|0.13615|0.21413|0.62060|0.1494|99.67/16.05/4.53|27.26/2.32/4.91|93.86|53.17|104.33|103.96|5.38|
|Qm|-0.02401|0.10323|0.12199|0.22494|0.1146|71.77/16.09/4.72|27.26/2.32/4.91|71.15|43.07|76.00|75.51|5.07|
|Lm|0.03023|0.09767|0.14123|0.25919|0.1124|65.57/16.06/4.76|27.26/2.32/4.91|67.33|41.21|70.95|70.25|5.08|
|L0|-0.04163|0.11747|0.13056|0.25299|0.1277|80.76/16.10/4.80|27.26/2.32/4.91|80.97|45.55|84.30|83.94|5.06|
|Q0|-0.03932|0.11601|0.12992|0.25568|0.1263|79.75/16.10/4.79|27.26/2.32/4.91|79.96|45.20|83.28|82.91|5.06|

五档配对差为前者减后者。每格依次为均值、中位数、95% 区间、改善/持平/恶化 seed 数。

|对照|RyMAE|ADD|端点|
|---|---|---|---|
|B-A|-0.01655，-0.02358 [-0.02392,-0.00876] 22/0/8|-2.20，-2.23 [-3.85,-0.43] 21/0/9|-8.00，-9.41 [-12.78,-3.07] 20/0/10|
|C-A|-0.01837，-0.01863 [-0.02765,-0.00910] 20/0/10|-3.25，-2.09 [-5.27,-1.16] 20/0/10|-10.69，-6.87 [-16.72,-4.61] 20/0/10|
|D-B|-0.00242，-0.00017 [-0.03256,0.02923] 15/0/15|-2.91，-3.56 [-9.77,4.77] 21/0/9|-6.66，-7.01 [-25.05,13.73] 20/0/10|
|E-C|0.02934，0.01093 [-0.00817,0.07009] 13/0/17|6.72，1.99 [-1.59,15.74] 11/0/19|23.04，4.38 [-1.10,49.21] 13/0/17|
|C-B|-0.00182，-0.00243 [-0.00589,0.00255] 20/0/10|-1.05，-0.81 [-1.83,-0.26] 21/0/9|-2.69，-2.84 [-4.86,-0.41] 20/0/10|
|E-D|0.02994，0.02005 [-0.00263,0.06462] 11/0/19|8.58，3.98 [0.66,16.79] 11/0/19|27.01，13.85 [4.36,50.81] 9/0/21|
|Qm-B|0.00424，0.00549 [0.00133,0.00699] 7/0/23|-0.17，-0.04 [-0.90,0.57] 15/0/15|0.39，1.60 [-1.72,2.45] 13/0/17|
|E-Lm|0.00778，-0.00280 [-0.02825,0.04445] 16/0/14|4.64，2.87 [-4.29,13.25] 12/0/18|13.97，7.16 [-10.56,38.31] 11/0/19|

A 只保持 Ry 先验，B、C 在五档上均优于 A。E 的 Ry 和 ADD 均值比 A 差，E−A 的 ADD 区间 [−4.75,12.32]。D 的五档 ADD 均值有改善，但配对区间跨零，L 来源也没有复制。原点 X 有符号误差严格等于抓持点 X 误差加旋转力臂误差。令抵消量为两项绝对值之和减原点绝对误差。B→D 原点改善 8.35，其中力臂 MAE 减少 1.64，抵消量增加 6.70。B→C 改善 3.37，其中力臂减少 1.26，抵消增加 2.12。该分解只针对 X，不能按比例分摊完整 ADD。+1 mm 下 E 的 Ry MAE 比 B 低（.12095 对 .14978），ADD 却从 78.47 升至 89.23。

下表每格为过冲帧数 / 过冲时平均超出量。抓持点在各方法相同。正负指原归档偏移组，过冲按各帧实际目标方向判定。原点近零以目标绝对值≤50 筛选，列出更新前后 MAE 和恶化帧数。

|five|minus(28)|minus_half(30)|plus_half(29)|plus(28)|原点近零|
|---|---|---|---|---|---|
|抓持点|23/54.92|23/31.72|29/35.94|26/64.57|—|
|A|19/96.92|19/70.96|15/105.28|20/125.33|8.59→58.98 (4/5)|
|B|16/80.79|16/51.20|17/103.60|23/118.56|8.59→32.71 (4/5)|
|C|16/53.93|14/38.75|19/96.12|25/111.91|8.59→35.28 (4/5)|
|D|19/57.94|15/53.77|15/83.02|24/103.05|8.59→33.57 (5/5)|
|E|9/82.91|3/51.72|21/105.58|27/133.63|8.59→41.52 (4/5)|
|Qm|16/78.34|16/52.32|14/122.60|21/124.37|8.59→40.68 (4/5)|
|Lm|14/90.72|10/92.81|16/67.88|23/120.09|8.59→29.15 (5/5)|
|L0|19/93.50|18/71.57|15/106.30|20/125.99|8.59→53.09 (4/5)|
|Q0|19/90.09|18/65.64|15/106.96|20/125.54|8.59→50.24 (4/5)|

|L|minus(28)|plus(29)|原点近零|
|---|---|---|---|
|抓持点|22/56.02|25/66.30|—|
|A|20/97.13|23/101.00|20.78→25.85 (4/8)|
|B|16/87.81|23/105.45|20.78→20.78 (3/8)|
|C|15/56.71|23/107.49|20.78→21.79 (3/8)|
|D|17/77.37|22/98.05|20.78→41.98 (6/8)|
|E|8/60.82|25/130.75|20.78→65.21 (7/8)|
|Qm|17/77.80|23/101.15|20.78→20.14 (3/8)|
|Lm|16/73.23|23/116.05|20.78→45.51 (5/8)|
|L0|20/93.70|23/101.11|20.78→23.81 (5/8)|
|Q0|19/94.42|23/100.40|20.78→22.16 (4/8)|

|history|minus(5)|plus(6)|原点近零|
|---|---|---|---|
|抓持点|4/84.83|5/68.03|—|
|A|4/148.58|3/102.58|23.04→76.44 (4/5)|
|B|4/114.58|5/69.02|23.04→48.56 (4/5)|
|C|4/75.33|5/76.86|23.04→51.04 (4/5)|
|D|3/72.50|4/70.26|23.04→19.24 (3/5)|
|E|0/—|5/104.88|23.04→52.32 (4/5)|
|Qm|4/109.66|5/68.28|23.04→56.92 (4/5)|
|Lm|3/37.95|4/66.03|23.04→24.49 (4/5)|
|L0|4/145.03|3/103.67|23.04→71.68 (4/5)|
|Q0|4/141.30|3/104.06|23.04→68.95 (4/5)|

五档抓持点 X 近零 13 帧，从 21.97 到 7.82，2 帧恶化。原点近零只有 5 帧，各方案均有误修正。+1 mm 原点过冲频次未因弱正则而下降。

另作描述性检查，从 physical.csv 取 |true_ry|≤.075°（最小非零训练幅度附近），同 seed 先平均绝对误差，恶化按原始帧计。此分层未用于选模、门控或任何更新。每格为修正后 Ry MAE / 相对 A 恶化帧数。

|来源|seed / 帧|A 先验|B|C|D|E|
|---|---|---|---|---|---|---|
|五档|16 / 48|.04269|.02582 / 13|.03446 / 19|.09688 / 31|.18978 / 37|
|L|18 / 35|.03940|.03783 / 16|.04582 / 14|.12513 / 21|.22356 / 28|
|历史|6 / 7|.05458|.03245 / 1|.03463 / 2|.10592 / 2|.17803 / 5|

五档 B/C/D/E 的平均绝对更新为 .03128/.04833/.11554/.21703°。弱正则对真实小旋转容易过度修正。

### 多轴干扰归因

相同传感器条件下沿用原八组合，核对并复用已归档的相应 Ry 预测。为未存预测和新增子集做静态渲染与冻结编码。每帧给定实际抓持点 X，遍历 Y、Z、Rx、Ry、Rz 的 32 个子集，其中 4 个与八组合重合。GT 只用于离线子集和评价。逐行检查两个恒等式。

1. 观测误差 = 去掉 Ry 的渲染预测 + (完整渲染预测 − 去掉 Ry 的渲染预测 − 真实 Ry) + (观测预测 − 完整渲染预测)。
2. 每个子集以该子集自身的 Ry 为真值。纯 X 偏置加五项精确 Shapley 值还原完整渲染误差。对绝对误差另做一遍，得到对 MAE 的带符号贡献。第一表为各量绝对值均值，不能直接相加。X 条件差指有、无实际抓持点 X 时，在其余四轴均存在时 Ry 响应的差。

|组|纯X|非Ry偏置|纯Ry误差|有效响应|有效响应误差|X条件差|完整GT渲染误差|观测差|观测误差|
|---|---|---|---|---|---|---|---|---|---|
|A|0.00000|0.00000|0.13512|0.00000|0.13512|0.00000|0.13512|0.00000|0.13512|
|B|0.01418|0.02909|0.10649|0.00711|0.12861|0.01532|0.11861|0.00047|0.11857|
|C|0.01319|0.03709|0.11187|0.00838|0.12709|0.01424|0.11678|0.00043|0.11675|
|D|0.03039|0.09741|0.02346|0.04906|0.08856|0.05034|0.11622|0.00324|0.11615|
|E|0.03929|0.14026|0.02245|0.05995|0.07787|0.05420|0.14553|0.00289|0.14609|
|Qm|0.00757|0.02201|0.12537|0.00365|0.13169|0.00605|0.12282|0.00020|0.12281|
|Lm|0.03706|0.12611|0.03452|0.06105|0.07943|0.05206|0.13800|0.00471|0.13831|
|L0|0.00178|0.00340|0.13392|0.00023|0.13494|0.00082|0.13293|0.00002|0.13293|
|Q0|0.00203|0.00610|0.13451|0.00024|0.13491|0.00047|0.13136|0.00002|0.13136|

每格依次为有符号误差 Shapley 的绝对均值 / 对绝对误差的 Shapley 均值。后者负值表示平均抵消。

|组|Y|Z|Rx|Ry|Rz|
|---|---|---|---|---|---|
|B|0.00709 / 0.00125|0.00966 / 0.00118|0.00998 / 0.00338|0.12794 / 0.09732|0.00907 / 0.00129|
|C|0.00768 / 0.00108|0.00900 / 0.00177|0.01852 / 0.00681|0.12685 / 0.09352|0.01337 / 0.00041|
|D|0.02282 / 0.00364|0.05573 / 0.02577|0.04031 / 0.01804|0.07995 / 0.03525|0.03006 / 0.00313|
|E|0.02436 / 0.00684|0.04037 / 0.01792|0.07807 / 0.05423|0.06991 / 0.02276|0.06449 / 0.00450|

- 弱正则使 B→D、C→E 的有效响应误差降低 .04005、.04922，但非 Ry 偏置绝对均值增加 .06831、.10316。E 的有符号三项为 +.08591、+.02613、+.00037，合计 +.11241。观测与渲染差小，主要问题已在多轴渲染中出现。
- 对弱 Q，Rx 的 MAE 贡献增幅最大，E−C 为 +.04742 [.03107,.06439]，Z 为 +.01615，Rz 为 +.00409 [−.01519,.02318]。去掉 Ry 后再单独移除 Rx，偏置 MAE 降 .03043。弱 L 的主要新增项是 Z，D−B 为 +.02459 [.00773,.04655]，Rx 为 +.01466。结论依赖核、正则和条件集合。
- X 给定时最强纯二阶项为 Rx×Rz，平均绝对值 B→D 为 .01806→.06776，C→E 为 .02316→.15339。E 的 Z×Rx、Rx×Ry 为 .04147、.03853。按 k 阶差额除以 k−1 分配的 Shapley 交互指数中，E 的 Rx×Rz 仍最大（.15972）。Rz 干扰大但常有抵消。在完整 E 渲染上直接移除 Rz 使 MAE 增 .04316，移除 Z 或 Rx 则降 .01837 或 .00721。不能把最大交互或单一移除结果等同为唯一因果来源。

### Encoder 对照

每套都用自身的连续 B 其余五轴，完整 ADD/端点的跨 Encoder 差异也包含这五轴的影响。匹配在每个 Encoder 内进行，无跨 Encoder 统一自由度的假设。

|Encoder|组|df|G增益|虚假Ry|非Ry偏置|五档Ry|五档ADD|端点|
|---|---|---|---|---|---|---|---|---|
|current|D|744.80|0.59241|0.01974|0.09741|0.11615|56.38|92.59|
|current|B|119.89|0.07949|0.00813|0.02909|0.11857|59.29|99.25|
|current|Lm|1323.75|0.79431|0.02154|0.12611|0.13831|60.32|105.64|
|current|E|1323.75|0.64117|0.01498|0.14026|0.14609|64.96|119.61|
|current|C|202.89|0.07826|0.00795|0.03709|0.11675|58.24|96.56|
|current|Qm|119.89|0.03322|0.00546|0.02201|0.12281|59.12|99.64|
|random71|D|995.15|0.62713|0.02016|0.08894|0.11504|54.93|98.00|
|random71|B|152.00|0.07746|0.00731|0.03159|0.11802|57.04|102.94|
|random71|Lm|1609.88|0.79241|0.02221|0.10715|0.12566|56.70|103.67|
|random71|E|1609.88|0.63924|0.01551|0.09506|0.12103|57.56|105.83|
|random71|C|232.21|0.08809|0.00764|0.03285|0.11730|56.23|101.23|
|random71|Qm|152.00|0.04693|0.00623|0.02141|0.12224|56.84|103.20|
|random72|D|1045.03|0.60666|0.01755|0.07793|0.11644|55.19|101.78|
|random72|B|157.15|0.06737|0.00574|0.02183|0.12494|55.79|104.00|
|random72|Lm|1611.36|0.75656|0.01897|0.09368|0.12221|56.90|106.37|
|random72|E|1611.36|0.62953|0.01531|0.09752|0.12445|56.51|106.67|
|random72|C|238.13|0.07813|0.00623|0.02218|0.12240|55.18|102.36|
|random72|Qm|157.15|0.04027|0.00512|0.01637|0.12667|55.78|104.02|
|random73|D|1172.61|0.71216|0.01851|0.08266|0.11548|54.61|96.10|
|random73|B|180.18|0.11599|0.00821|0.02479|0.12175|56.51|100.71|
|random73|Lm|1834.79|0.84438|0.01943|0.09464|0.11909|56.55|100.77|
|random73|E|1834.79|0.70303|0.01567|0.08483|0.11981|53.96|96.29|
|random73|C|270.33|0.11082|0.00776|0.02667|0.12262|55.89|99.45|
|random73|Qm|180.18|0.06061|0.00633|0.01955|0.12539|56.69|101.28|

同 λ 的自由度不同。四套均有弱正则释放真实响应、同自由度 Q 的 G 增益低于 L 的现象。E 的 G 增益 current 与 random71 接近，但非 Ry 偏置分别为 .14026 和 .09506。random73 同弱 λ 下 D 的增益超过 E。current 在强正则下端点常较小，但 ADD、Ry 和多轴串扰未稳定占优。没有按物理数据重选 Encoder。

### 冻结动态 D 与同帧控制

L 来源 87 条轨迹，22,185 个动作前状态。保持和叠加原五折折外历史动态 D 分别复合各首帧结果。此处动态 D 与线性 Ry 方案 D 含义独立。沿用实测本体、参考和上一实发动作。Actor 列为相对同帧 GT 的 18D 归一输入 L2，TCP 为命令偏差，抖动为相邻命令变化幅度（首帧除外）。交叉项单位 µm²。归档行为输入、策略输出和 TCP 目标通过历史重放检查。命令仅计算，未执行或写回。

|hold|绝对ADD|动态ADD|端点|SO(3)|Actor|TCP平移|TCP旋转|平移抖动|旋转抖动|交叉项|
|---|---|---|---|---|---|---|---|---|---|---|
|A|99.54|76.52|196.27|0.31656|1.84174|1.76218|0.0005349|1.8533927|0.0001052|-4953.10|
|B|97.78|76.52|191.10|0.30866|1.79346|1.72003|0.0005261|1.8531808|0.0001051|-5045.05|
|C|96.08|76.52|186.66|0.30534|1.76306|1.68456|0.0005209|1.8529847|0.0001051|-5366.06|
|D|104.38|76.52|208.03|0.32857|1.92857|1.80530|0.0005511|1.8533146|0.0001052|-4570.64|
|E|103.45|76.52|209.06|0.33387|1.94945|1.64663|0.0005441|1.8518402|0.0001049|-7808.19|
|Qm|97.42|76.52|190.46|0.30999|1.79452|1.72428|0.0005271|1.8532160|0.0001052|-5032.01|
|Lm|107.32|76.52|216.08|0.33881|1.99790|1.81714|0.0005607|1.8530257|0.0001051|-5371.74|
|L0|99.14|76.52|195.13|0.31509|1.83207|1.75400|0.0005332|1.8533627|0.0001052|-5015.31|
|Q0|98.81|76.52|194.27|0.31435|1.82582|1.74805|0.0005321|1.8533408|0.0001052|-5055.18|

|dynamic|绝对ADD|动态ADD|端点|SO(3)|Actor|TCP平移|TCP旋转|平移抖动|旋转抖动|交叉项|
|---|---|---|---|---|---|---|---|---|---|---|
|A|74.30|33.48|134.86|0.20046|1.22528|1.02846|0.0003412|1.8704767|0.0001448|-300.44|
|B|71.73|33.47|127.51|0.18923|1.15794|0.97170|0.0003284|1.8700155|0.0001447|-526.04|
|C|70.19|33.47|123.65|0.18726|1.13380|0.94348|0.0003254|1.8696910|0.0001447|-637.39|
|D|74.62|33.47|134.65|0.19611|1.21178|1.01064|0.0003381|1.8700325|0.0001447|-1510.61|
|E|81.73|33.47|159.29|0.23292|1.43388|1.00057|0.0003773|1.8678304|0.0001441|-1674.51|
|Qm|71.51|33.47|127.25|0.19183|1.16403|0.98027|0.0003306|1.8701154|0.0001447|-464.44|
|Lm|79.50|33.47|148.01|0.21306|1.32582|1.06607|0.0003591|1.8694465|0.0001445|-1783.50|
|L0|73.89|33.48|133.68|0.19900|1.21553|1.02017|0.0003395|1.8704230|0.0001448|-325.67|
|Q0|73.53|33.47|132.76|0.19832|1.20908|1.01480|0.0003385|1.8703880|0.0001448|-343.06|

分档每格为叠加动态 D 后的 ADD / 端点 / TCP 平移偏差。

|组|0mm|−1mm|+1mm|
|---|---|---|---|
|A|54.520 / 123.465 / 0.844|85.722 / 148.285 / 1.288|83.592 / 131.561 / 0.992|
|B|50.775 / 112.557 / 0.767|80.935 / 135.345 / 1.182|84.355 / 133.258 / 1.001|
|C|51.433 / 114.261 / 0.784|75.549 / 123.255 / 1.096|84.223 / 131.576 / 0.981|
|D|47.476 / 102.329 / 0.697|87.335 / 153.615 / 1.219|89.302 / 145.334 / 1.149|
|E|56.068 / 122.762 / 0.777|98.504 / 208.109 / 1.247|92.449 / 149.994 / 1.015|
|Qm|52.675 / 118.018 / 0.811|79.517 / 132.250 / 1.178|83.122 / 129.907 / 0.986|
|Lm|48.824 / 106.066 / 0.702|93.024 / 170.569 / 1.292|96.176 / 163.086 / 1.229|
|L0|54.050 / 122.019 / 0.833|84.924 / 146.138 / 1.274|83.576 / 131.529 / 0.992|
|Q0|53.984 / 121.801 / 0.832|84.030 / 143.771 / 1.257|83.414 / 131.225 / 0.992|

动态 ADD 均约 33.47，新增差异主要来自初始化及其与运动误差的交叉项。B−A 全程 ADD −2.58 [−3.88,−1.43]。C−B 为 −1.54 [−2.66,−.40]，21/30 改善，TCP 平移 −.0282 [−.0457,−.0094]。主要收益来自 −1 mm，0 mm 反而略差。D−B 为 +2.89 [−4.77,11.03]，E−C 为 +11.54 [5.11,18.57]。E 的负交叉项更大仍不能挽回初始化退化。没有依据外推插入成功率。

### 判断

在同一数据上，增强 Ry 读出的主要因素是降低正则化。二次核在弱 λ 下对固定抓持点的识别有局部收益，未表现出独立、稳定的整体优势。独立 Ry 有研究价值，但未找到同时具备高增益、低多轴干扰、近零稳定和跨来源定位收益的方案。分轴正则可作为下一步轻量残差 Decoder 的实验因素。应继续用固定五轴、零增量、同数据 Ridge 及多轴偏置作为对照，尚无依据宣称神经网络会更优或更换部署。

### 归档与复现边界

远端目录 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-ry-regularization-v1/`。可直接读 manifest.json、locked.json、scores.csv、curves.csv。各 Encoder 的 npz 为单轴系数及验证预测，仍依赖上一节有序特征与五轴系数。validation、overall、dense、frames、effects、motion 的 `*_units.csv`、`*_pairs.csv`、`*_ci.csv` 保存独立单位值、逐对差、均值中位数、低/平/高数量和区间。response_means 分中心和幅度，distribution 为分位数与分档过冲，near 为逐帧近零，physical 为几何分解，attribution 为逐子集归因汇总，frames/ 和 motion/ 为逐帧及逐轨迹数组。图见 regularization.png、tradeoff.png、spectrum.png、crosstalk.png 和 paired.png。

以下仅记录新目录的复现顺序，已有结果不需要重跑。fit 要求目标目录不存在，其他阶段除 validate 都会写文件。静态 Kit 阶段须核对进程正常结束及完整输出。没有物理步进、采集、神经网络训练、PPO、Touch2Trace、默认部署或工作权重改动。

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
f=scripts/grasp_initial_ry_regularization.py
for stage in fit grid synthetic validation_stats; do
    python -u "$f" "$stage" || exit 1
done
for shard in 0 1 2 3; do
    python -u "$f" frames --shard "$shard" || exit 1
done
for stage in motion motion_stats physical_stats validate plot; do
    python -u "$f" "$stage" || exit 1
done
```

## 首帧 Ry 配对监督（grasp-initial-ry-paired-supervision-v1）

2026-12-16 从 `a4a9031` 接续。入口 [grasp_initial_ry_paired.py](scripts/grasp_initial_ry_paired.py)。上一轮脚本的归档评价函数增加可选参数，让本轮共享相同的几何、静态渲染、统计、归因和命令重放实现，旧入口保持原默认行为。距离为 µm，角度为度。

### 固定项与对照

复用 217 个训练抓持的先验、48 个训练上下文、8 个验证上下文和每套 Encoder 的连续 B 线性 λ=.01 五轴输出。输入是同一 low 下当前观测减固定先验渲染的 396×128 空间 Memory，FP32 作差，不含机器人 token。只在抓持点平移和 TCP 左乘旋转向量空间替换 Ry，精确恢复 CAD 原点。A 保持 Ry 先验，B/C 为上一轮 λ=.01 线性/归一二次核，D/E 为 λ=.0001 线性/归一二次核，L3 为旧 λ=.001 线性。在设计前已用原系数复核四套验证预测、网格预测及三套物理归档的位姿与 current 关键评价。旧模型没有重新拟合或选模。

每个新方案名的后缀 2、3、4 分别表示 λ=.01、.001、.0001。主比较为每个 λ 下 current 的 S3−S0。S0 分别对 B、L3、D 检查采样变化。S1−S0、S3−S2 检查响应项，S2−S0、S3−S1 检查背景项。所有设计和配对写入 manifest 后再做静态渲染和拟合。四套 Encoder 各 12 个新头，共 48 个，没有验证择优、物理选模或增补 λ。

### 432 个几何单元与差分损失

- 训练种子 20261220。直接复用连续 B 的每个上下文 9 个带符号 X 位置。每个位置固定关节、开度、机器人状态、reference 和 valid，做背景 3 × Ry 3 的全交叉。每格 Ry 为 −a、0、+a，a 为原标定 σ 的 0.5 或 1 倍（.07500975° 或 .15001950°）。每个位置档两幅度各 24 个上下文，每个上下文各占 4 或 5 档。正负零各 1,296 行。旧 B 非零 Ry 为 1,894 行，新 S0 为 2,592 行，采样效果包含幅度频率和联合覆盖的改变，不能拆成纯配对结构效应。
- 每格第一组为零背景，第二组为 Y/Z/Rx/Rz 全扰动，第三组为单轴或双轴。在每个 X 档和 Ry 幅度的 24 格中，全扰动使用 16 种符号组合加 8 种平衡半分式组合，两种 Ry 幅度互补。稀疏背景按四轴分别取 ±.5σ、±1σ 共 16 组，再取 Rx×Rz 和 Y×Rx 各 4 种符号组合。全体 864 个非零背景中，两个指定乘积各有正 252、负 252、零 360。各轴正负和两档幅度等频。此设计未穷举所有扰动幅度组合。
- 48×9×9=3,888 个样本。每格逐行核对几何固定条件和正逆变换。432 条零背景且 Ry 为零的特征与连续 B 有序缓存逐元素一致。四个损失共用同一训练数组，按各 Encoder 的整套原始特征行均方范数开根号归一化，CUDA 双精度零截距求解。
- 令每格九个样本的误差矩阵为 E，行为背景，列为 −a、0、+a。绝对项为 ‖E‖²/9。响应项为 ‖Ev‖²/3，v=(−1,0,1)ᵀ/√2。背景项为 ‖HE‖²/6，H 是三背景上两条正交单位 Helmert 对比，等价于去掉每列的背景均值后取平方和再除以 6。三个分母是独立方向数。S0 只用绝对项，S1 加响应，S2 加背景，S3 全用。开启项等权平均，每格乘 240/432，外加 λ‖w‖²。
- 先显式构造差分算子 T，再以 TᵀT 的 Cholesky 因子等价压回九行。逐头核对原损失与压缩后目标相等及正规方程残差。每格 TᵀT 迹为 1，S1/S2/S3 的非对角 Frobenius 范数分别 .20412/.11785/.15713，不能化成逐样本加权 MSE。可视为在对比方向上重加权。相对 S0，响应和背景子空间的交集在 S3 权重为 11/6，两者均不含的方向只有 1/3。没有新增输入、独立标签或模型参数，均为 50,688 个系数。

加权特征 Gram 的迹会随目标改变。有效自由度按 ∑s/(s+λ) 计算。下表为 current，秩按 s>1e−10 计。各套完整谱在对应的 `*_S*.npz`，逐项训练残差见 fit.csv。

|组|迹|秩|中位谱值|P99|最大值|df(.01/.001/.0001)|
|---|---|---|---|---|---|---|
|S0|240.00|3840|1.84e-06|0.05679|101.70805|116.66/297.71/686.99|
|S1|120.22|3840|1.58e-06|0.02996|50.85616|95.36/264.82/651.59|
|S2|142.42|3840|1.75e-06|0.04758|53.63869|111.17/289.37/675.12|
|S3|95.09|3840|1.7e-06|0.03232|35.76053|98.96/272.04/662.54|

四组对比方向的尺度不同，同 λ 并未匹配有效自由度。配对项的收益包含对误差方向及相对正则强度的共同改变，未增加匹配拟合。

### 合成验证与响应

原验证 O/G 各 512，每中心 pure/near/mixed/large 分别 64/240/128/80，各类权重 1/4。每中心 Ry 负/零/正分别 96/320/96，原协议实际权重 16.25%/67.50%/16.25%。新协议保留 O/G 等权，三符号各 1/3，每符号内 8 个上下文各 1/8，每上下文每中心 12/40/12 个样本。两种协议只评价。下表的正负零列为各符号 Ry MAE。

|组|原Ry|原ADD|等权Ry|等权ADD|负|零|正|
|---|---|---|---|---|---|---|---|
|A|0.02813|63.50|0.06251|60.74|0.09376|0.00000|0.09376|
|B|0.05750|64.75|0.08168|62.16|0.09051|0.04911|0.10541|
|C|0.06327|65.15|0.08757|62.79|0.08929|0.05137|0.12205|
|D|0.14749|76.54|0.15297|72.23|0.12929|0.15966|0.16996|
|E|0.14068|71.72|0.13694|65.09|0.11287|0.15283|0.14514|
|L3|0.09919|68.86|0.11313|65.36|0.09850|0.10007|0.14082|
|S0_2|0.05150|64.45|0.07341|61.23|0.06593|0.04212|0.11217|
|S1_2|0.07900|67.05|0.09346|63.69|0.07324|0.08127|0.12586|
|S2_2|0.04054|63.74|0.06658|60.59|0.07260|0.02464|0.10251|
|S3_2|0.06234|65.52|0.07919|61.93|0.06631|0.05933|0.11193|
|S0_3|0.09398|67.96|0.10460|64.57|0.07536|0.10510|0.13334|
|S1_3|0.13156|73.51|0.13552|69.87|0.10086|0.15733|0.14837|
|S2_3|0.06901|65.45|0.08492|62.21|0.06442|0.07006|0.12028|
|S3_3|0.11153|70.47|0.11783|66.92|0.08634|0.13013|0.13704|
|S0_4|0.12251|69.85|0.12327|65.39|0.09211|0.14105|0.13665|
|S1_4|0.13208|70.50|0.12997|66.20|0.10086|0.15194|0.13712|
|S2_4|0.11194|68.82|0.11781|65.05|0.08832|0.12598|0.13914|
|S3_4|0.13517|71.59|0.13549|67.51|0.10475|0.15608|0.14565|

2,840 个历史诊断输入完全排除在拟合与选模之外，沿用验证的 8 个上下文。纯 Ry 为抓持点 X=0，G/O 分别固定抓持点 X 和 CAD 原点 X。每个位置以 Ry=0 的输出为偏置，增益按扣偏增量除真实 Ry 求均值。原始与扣偏两种 MAE 分列。方向按正负分别计，离散为跨位置增益标准差，交互是两项非零时的混合差绝对均值。虚假 Ry 在 101 点稠密纯 X 上计。

|组|纯增益|G增益|O增益|G原始MAE|G偏置绝对均值|G扣偏MAE|G正/负正确率|G离散|G交互|虚假Ry|
|---|---|---|---|---|---|---|---|---|---|---|
|A|0.0000|0.0000|0.0000|0.24375|0.00000|0.24375|0.000/0.000|0.0000|0.0000|0.00000|
|B|0.2307|0.0795|0.0545|0.22419|0.00874|0.22419|0.975/0.965|0.0518|0.0353|0.00813|
|C|0.1844|0.0783|0.0413|0.22461|0.00779|0.22461|0.975/0.985|0.0430|0.0252|0.00795|
|D|0.8757|0.5924|0.4565|0.10501|0.01585|0.10490|1.000/0.996|0.1449|0.0745|0.01974|
|E|0.8997|0.6412|0.4225|0.09105|0.01705|0.09242|0.996/0.996|0.1672|0.0723|0.01498|
|L3|0.6041|0.2738|0.1929|0.17717|0.01405|0.17717|0.990/0.985|0.1222|0.0758|0.01345|
|S0_2|0.3476|0.1064|0.0762|0.21761|0.00979|0.21761|1.000/0.979|0.0763|0.0556|0.01001|
|S1_2|0.5772|0.2078|0.1550|0.19254|0.02329|0.19226|1.000/0.983|0.1261|0.0870|0.02509|
|S2_2|0.2225|0.0634|0.0470|0.22817|0.00748|0.22817|1.000/0.975|0.0500|0.0370|0.00758|
|S3_2|0.4768|0.1570|0.1190|0.20490|0.02046|0.20490|1.000/0.977|0.1059|0.0756|0.02143|
|S0_3|0.7795|0.3578|0.2341|0.15694|0.01458|0.15692|1.000/0.990|0.1484|0.0997|0.01599|
|S1_3|0.9317|0.5432|0.3690|0.11503|0.02777|0.11266|1.000/0.994|0.1747|0.0971|0.03121|
|S2_3|0.5891|0.2326|0.1542|0.18739|0.01332|0.18739|1.000/0.985|0.1188|0.0834|0.01279|
|S3_3|0.8587|0.4489|0.3064|0.13633|0.03007|0.13484|1.000/0.992|0.1676|0.0999|0.03005|
|S0_4|0.9922|0.7158|0.4782|0.07848|0.01779|0.07939|1.000/0.994|0.1432|0.0831|0.02256|
|S1_4|1.0185|0.8383|0.5743|0.05909|0.02336|0.06275|1.000/0.998|0.1381|0.0719|0.03186|
|S2_4|0.8911|0.5466|0.3497|0.11447|0.01389|0.11422|1.000/0.992|0.1427|0.0910|0.01840|
|S3_4|1.0021|0.7676|0.5091|0.06968|0.02157|0.07105|1.000/0.998|0.1463|0.0775|0.03011|

G 训练范围内为 ±.075°、±.15°，外推为 ±.30°、±.45°。每格为增益 / 原始 MAE / 扣偏 MAE。逐幅度、O 和纯旋转的结果见 response_means.csv，逐位置、逐点见 positions 和 cross 表。

|组|范围内|外推|
|---|---|---|
|S0_2|0.1047/0.1005/0.1005|0.1080/0.3347/0.3347|
|S1_2|0.2017/0.0900/0.0895|0.2139/0.2951/0.2951|
|S2_2|0.0624/0.1054/0.1054|0.0644/0.3510/0.3510|
|S3_2|0.1529/0.0951/0.0950|0.1612/0.3147/0.3147|
|S0_3|0.3594/0.0717/0.0716|0.3563/0.2422/0.2422|
|S1_3|0.5417/0.0568/0.0521|0.5448/0.1733/0.1733|
|S2_3|0.2342/0.0859/0.0859|0.2310/0.2889/0.2889|
|S3_3|0.4484/0.0648/0.0618|0.4493/0.2079/0.2079|
|S0_4|0.7482/0.0336/0.0346|0.6834/0.1234/0.1241|
|S1_4|0.8720/0.0288/0.0312|0.8045/0.0894/0.0943|
|S2_4|0.5684/0.0494/0.0489|0.5248/0.1795/0.1795|
|S3_4|0.7982/0.0328/0.0323|0.7371/0.1066/0.1098|

S0 相对旧线性的跨 X 增益在三档 λ 分别增加 .02690/.08403/.12341。S3 相对 S0 增加 .05065/.09106/.05182，8 个上下文均升高，稠密虚假 Ry 同时增加 .01142/.01407/.00755°。等权验证 Ry MAE 则增加 .00578/.01323/.01222°。弱正则下 S3 的 O 增益从 .478 提高到 .509，但 O 扣偏 MAE 从 .14313° 升至 .14553°。

### 多轴敏感性

沿用五档 144 帧的原八组合与给定真实抓持点 X 的条件 32 子集，四个重合状态逐项核对。上一轮未保存全部反事实的空间 Memory，本轮用原传感器条件重新静态渲染和冻结编码。GT 仅在独立反事实与评价中使用。每帧核对观测 Ry 误差等于非 Ry 偏置、完整背景下的响应误差和观测减完整渲染之和。误差博弈按每个子集自身的真实 Ry 定义。分别对有符号误差和绝对误差做精确 Shapley 分摊，保留纯 X 项并验证总和。

下表前两列分别为保留 X 去掉 Ry 的总偏置，以及在 X 基础上新增 Y/Z/Rx/Rz 后的变化。每格为有符号均值 / 绝对均值。交互指条件 X 下只加 Rx、Rz 的二阶混合差。全子集交互、纯 X、观测差和其他项在 effects_means.csv。

|组|非Ry偏置|四轴变化|有效响应|响应误差|Rx×Rz|
|---|---|---|---|---|---|
|A|0.00000/0.00000|0.00000/0.00000|0.00000/0.00000|0.03243/0.13512|0.00000/0.00000|
|B|0.02096/0.02909|0.00788/0.02181|-0.00107/0.00711|0.03136/0.12861|-0.01492/0.01806|
|C|0.03110/0.03709|0.01899/0.03024|-0.00088/0.00838|0.03155/0.12709|-0.01158/0.02316|
|D|0.00044/0.09741|0.01829/0.09251|-0.00926/0.04906|0.02317/0.08856|-0.04424/0.06776|
|E|0.08591/0.14026|0.06713/0.12519|-0.00630/0.05995|0.02613/0.07787|-0.07043/0.15339|
|L3|0.01905/0.05344|0.01534/0.04864|-0.00315/0.02455|0.02929/0.11202|-0.02578/0.04084|
|S0_2|0.02254/0.02705|0.00430/0.01745|-0.00107/0.00864|0.03136/0.12719|-0.01621/0.01895|
|S1_2|0.04425/0.05448|0.00783/0.03579|-0.00268/0.01774|0.02975/0.11865|-0.03584/0.03986|
|S2_2|0.01600/0.01822|0.00255/0.00970|-0.00064/0.00512|0.03179/0.13045|-0.00796/0.00958|
|S3_2|0.03823/0.04513|0.00623/0.02478|-0.00194/0.01331|0.03049/0.12285|-0.02097/0.02469|
|S0_3|0.02857/0.06100|0.00788/0.05159|-0.00348/0.03039|0.02895/0.10598|-0.02718/0.04387|
|S1_3|0.04860/0.09475|0.01229/0.08113|-0.00697/0.04984|0.02546/0.08729|-0.04955/0.07325|
|S2_3|0.02454/0.04050|0.00476/0.03192|-0.00208/0.01958|0.03035/0.11635|-0.01566/0.02627|
|S3_3|0.04657/0.07764|0.00954/0.06270|-0.00538/0.04045|0.02706/0.09580|-0.03335/0.05334|
|S0_4|0.02214/0.11690|0.00917/0.10401|-0.01051/0.06317|0.02192/0.07769|-0.04376/0.07443|
|S1_4|0.03210/0.13924|0.01197/0.12334|-0.01500/0.08246|0.01743/0.06499|-0.05510/0.09046|
|S2_4|0.01447/0.08673|0.00422/0.07693|-0.00773/0.04854|0.02470/0.08896|-0.03229/0.05398|
|S3_4|0.02414/0.12349|0.00721/0.10986|-0.01288/0.07373|0.01955/0.06897|-0.04664/0.07707|

每格为有符号误差的 Shapley 均值 / 其绝对值均值 / 绝对误差的 Shapley 均值。第三项反映对最终渲染 MAE 的平均净影响，可以为负。

|组|Z|Rx|Rz|
|---|---|---|---|
|A|0.00000/0.00000/0.00000|0.00000/0.00000/0.00000|0.00000/0.00000/0.00000|
|B|0.00213/0.00966/0.00118|0.00437/0.00998/0.00338|0.00064/0.00907/0.00129|
|C|0.00314/0.00900/0.00177|0.01318/0.01852/0.00681|0.00223/0.01337/0.00041|
|D|0.01897/0.05573/0.02577|0.00396/0.04031/0.01804|-0.00381/0.03006/0.00313|
|E|0.02255/0.04037/0.01792|0.05763/0.07807/0.05423|-0.00624/0.06449/0.00450|
|L3|0.00857/0.02979/0.01059|0.00714/0.02046/0.00737|-0.00111/0.01983/0.00201|
|S0_2|-0.00076/0.00925/0.00053|0.00579/0.00991/0.00285|-0.00067/0.00880/0.00095|
|S1_2|-0.00446/0.01900/0.00077|0.01381/0.02233/0.00865|-0.00144/0.01927/0.00146|
|S2_2|-0.00051/0.00522/0.00015|0.00327/0.00524/0.00134|-0.00011/0.00477/0.00069|
|S3_2|-0.00245/0.01330/0.00034|0.00972/0.01457/0.00541|-0.00083/0.01265/0.00077|
|S0_3|0.00465/0.03163/0.01047|0.00767/0.01803/0.00661|-0.00380/0.02323/-0.00140|
|S1_3|0.00417/0.05098/0.01717|0.01913/0.03140/0.01555|-0.01086/0.03779/-0.00126|
|S2_3|0.00291/0.01971/0.00571|0.00434/0.01078/0.00342|-0.00186/0.01438/-0.00115|
|S3_3|0.00427/0.03999/0.01318|0.01259/0.02190/0.01011|-0.00648/0.02870/-0.00115|
|S0_4|0.01885/0.06916/0.02956|-0.00366/0.03169/0.01027|-0.00564/0.03896/0.00735|
|S1_4|0.02034/0.08850/0.04141|0.00078/0.03705/0.01301|-0.01093/0.04691/0.00852|
|S2_4|0.01353/0.05126/0.02070|-0.00439/0.02337/0.00708|-0.00372/0.02924/0.00393|
|S3_4|0.01904/0.07793/0.03437|-0.00333/0.03233/0.01007|-0.00812/0.04073/0.00778|

三档 S3−S0 的有效响应误差下降 .00434/.01017/.00872°，非 Ry 偏置却增加 .01807/.01663/.00659°，Rx×Rz 也增加 .00575/.00947/.00264°。只加响应项的 S1 在弱正则下使 G 增益从 .716 提高到 .838，但 Rx×Rz 从 .07443° 升至 .09046°。

弱正则下 S2−S0 的非 Ry 偏置下降 .03017° [−.03701,−.02462]，Rx×Rz 下降 .02046° [−.02326,−.01763]。同时有效响应绝对值 .06317→.04854°，响应误差增加 .01126° [.00739,.01542]。其中一部分是整体收缩。可用预设点做近似等响应诊断，S1_3 与 S2_4 的 G 增益为 .543 和 .547，五档响应幅度 .04984 和 .04854°，响应误差 .08729 和 .08896°。S2_4 的非 Ry 偏置 .08673 对 .09475°，Rx×Rz .05398 对 .07325°，稠密虚假 Ry .01840 对 .03121°。说明在相近响应下存在降低干扰的例子。此处 λ 和目标同时变化，只作描述，不能推出同等有效正则下的独立优势。

### 历史仿真归档首帧

五档 160 次尝试中 144 个合法交接，30 个基础 seed。L 来源 96 次中 87 个合法交接，30 个 seed。历史诊断 31 帧，20 个 seed。全部沿用，未重试。三套分开汇总。这些数据已在历史研究中反复使用，不能作为新的独立测试或硬件证据。同一 seed 先平均可用偏移，再对 seed 等权。RMSE 和 P95 把每个 seed 的权重均分到各帧。Ry 是相对先验的左乘向量坐标误差，测地角另算。ADD 用 16,384 个 CAD 点，端点用实体插入端中心，边缘用前导边缘 64 点。力臂列为原点 X 的旋转贡献 MAE，抵消量是两项绝对值之和减去原点 X 绝对误差。

262 帧 × 四套 × 18 个新旧方案，共 18,864 个定位结果。刚体往返及有限值检查通过，非法位姿和非法渲染均为零。反事实无渲染失败。所有新旧方案固定五轴逐项相等，旧预测、定位、归因和冻结控制均复核通过。

|five|Ry有符号|RyMAE|RMSE|P95|SO(3)|抓持点XYZ|CAD原点XYZ|ADD|端点|边缘|力臂|抵消|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|0.03243|0.13512|0.19448|0.37140|0.1553|37.48/3.31/6.61|97.21/29.73/6.73|61.49|107.25|107.37|93.12|33.39|
|B|0.05224|0.11857|0.18686|0.37538|0.1415|37.48/3.31/6.61|87.98/29.72/6.70|59.29|99.25|99.36|81.71|31.21|
|C|0.06263|0.11675|0.18451|0.37395|0.1395|37.48/3.31/6.61|84.61/29.72/6.68|58.24|96.56|96.67|80.45|33.33|
|D|0.02377|0.11615|0.16728|0.36427|0.1400|37.48/3.31/6.61|79.63/29.71/6.66|56.38|92.59|92.70|80.07|37.91|
|E|0.11241|0.14609|0.22116|0.52715|0.1687|37.48/3.31/6.61|107.70/29.69/6.63|64.96|119.61|119.72|100.71|30.49|
|L3|0.04828|0.10728|0.16650|0.31156|0.1326|37.48/3.31/6.61|77.10/29.72/6.66|56.15|90.28|90.38|73.94|34.33|
|S0_2|0.05381|0.11804|0.18533|0.37622|0.1399|37.48/3.31/6.61|91.27/29.72/6.70|60.43|101.65|101.75|81.34|27.55|
|S1_2|0.07377|0.11534|0.18345|0.40768|0.1369|37.48/3.31/6.61|92.70/29.72/6.68|61.45|103.53|103.62|79.49|24.27|
|S2_2|0.04772|0.12422|0.18942|0.38304|0.1452|37.48/3.31/6.61|92.53/29.73/6.71|60.69|103.00|103.10|85.60|30.55|
|S3_2|0.06854|0.11675|0.18616|0.40270|0.1382|37.48/3.31/6.61|92.26/29.72/6.69|60.95|102.54|102.63|80.45|25.67|
|S0_3|0.05758|0.09826|0.15900|0.32537|0.1248|37.48/3.31/6.61|81.99/29.71/6.65|58.36|95.06|95.14|67.71|23.21|
|S1_3|0.07406|0.10962|0.16660|0.41845|0.1354|37.48/3.31/6.61|89.51/29.70/6.59|60.67|102.61|102.70|75.56|23.54|
|S2_3|0.05489|0.10536|0.16948|0.34236|0.1294|37.48/3.31/6.61|84.52/29.72/6.68|58.72|96.38|96.47|72.60|25.57|
|S3_3|0.07361|0.10589|0.16409|0.36004|0.1307|37.48/3.31/6.61|85.28/29.71/6.63|59.70|99.26|99.35|72.98|25.18|
|S0_4|0.04471|0.10930|0.16990|0.41451|0.1367|37.48/3.31/6.61|90.24/29.70/6.57|61.80|103.40|103.50|75.34|22.59|
|S1_4|0.05031|0.12806|0.20145|0.47309|0.1553|37.48/3.31/6.61|101.61/29.70/6.51|65.67|114.64|114.75|88.28|24.15|
|S2_4|0.03965|0.09871|0.15322|0.38308|0.1253|37.48/3.31/6.61|83.42/29.71/6.62|58.76|95.77|95.85|68.03|22.09|
|S3_4|0.04438|0.11519|0.18500|0.41385|0.1432|37.48/3.31/6.61|93.85/29.70/6.53|63.02|106.81|106.91|79.41|23.04|

|L|Ry有符号|RyMAE|RMSE|P95|SO(3)|抓持点XYZ|CAD原点XYZ|ADD|端点|边缘|力臂|抵消|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|0.01804|0.12668|0.16743|0.35561|0.1434|40.38/2.47/6.98|92.17/25.50/6.99|61.30|99.72|99.84|87.31|35.52|
|B|0.03256|0.11377|0.15669|0.35970|0.1311|40.38/2.47/6.98|85.03/25.49/7.02|59.07|93.03|93.13|78.41|33.76|
|C|0.04679|0.11212|0.15750|0.35765|0.1298|40.38/2.47/6.98|80.04/25.49/7.03|57.55|89.04|89.14|77.28|37.61|
|D|0.03378|0.12441|0.19099|0.48097|0.1470|40.38/2.47/6.98|99.08/25.48/7.09|65.60|109.64|109.74|85.75|27.05|
|E|0.15070|0.17317|0.26484|0.60204|0.1908|40.38/2.47/6.98|130.92/25.46/7.26|74.42|139.71|139.84|119.37|28.83|
|L3|0.03414|0.10925|0.15089|0.33953|0.1296|40.38/2.47/6.98|83.25/25.49/7.06|59.11|92.82|92.92|75.30|32.42|
|S0_2|0.03960|0.11053|0.15472|0.35023|0.1278|40.38/2.47/6.98|87.63/25.49/7.03|60.15|95.45|95.54|76.18|28.92|
|S1_2|0.05689|0.11038|0.15415|0.33386|0.1287|40.38/2.47/6.98|90.42/25.49/7.07|61.67|99.16|99.25|76.08|26.04|
|S2_2|0.03182|0.11462|0.15812|0.34719|0.1319|40.38/2.47/6.98|88.32/25.49/7.02|60.23|95.92|96.02|79.00|31.05|
|S3_2|0.04933|0.11000|0.15247|0.32618|0.1278|40.38/2.47/6.98|88.67/25.49/7.06|60.75|96.74|96.84|75.81|27.52|
|S0_3|0.05297|0.10524|0.14625|0.34546|0.1252|40.38/2.47/6.98|93.05/25.48/7.06|62.82|101.67|101.75|72.54|19.86|
|S1_3|0.07793|0.13823|0.18826|0.36445|0.1551|40.38/2.47/6.98|112.13/25.48/7.06|69.50|120.59|120.69|95.29|23.53|
|S2_3|0.04384|0.10312|0.14466|0.33159|0.1224|40.38/2.47/6.98|87.40/25.49/7.05|60.79|96.36|96.45|71.07|24.04|
|S3_3|0.06788|0.12154|0.16577|0.35292|0.1397|40.38/2.47/6.98|102.87/25.48/7.08|66.27|111.05|111.13|83.78|21.28|
|S0_4|0.06348|0.15808|0.22352|0.50132|0.1773|40.38/2.47/6.98|132.98/25.48/7.03|78.30|142.11|142.22|108.97|16.36|
|S1_4|0.07437|0.19125|0.28549|0.68670|0.2105|40.38/2.47/6.98|153.45/25.47/6.90|85.78|162.51|162.64|131.84|18.76|
|S2_4|0.04762|0.13198|0.18500|0.38775|0.1515|40.38/2.47/6.98|115.45/25.48/7.04|71.48|124.04|124.13|90.97|15.89|
|S3_4|0.06290|0.17581|0.26089|0.61145|0.1950|40.38/2.47/6.98|143.45/25.48/6.94|82.17|152.36|152.49|121.20|18.12|

|history|Ry有符号|RyMAE|RMSE|P95|SO(3)|抓持点XYZ|CAD原点XYZ|ADD|端点|边缘|力臂|抵消|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|-0.04594|0.12169|0.13370|0.25779|0.1317|27.26/2.32/4.91|83.62/16.10/4.82|46.49|87.07|87.18|83.88|27.52|
|B|-0.01663|0.09019|0.10872|0.20024|0.1020|27.26/2.32/4.91|62.82/16.09/4.72|40.07|67.71|67.79|62.16|26.61|
|C|-0.00885|0.09166|0.11346|0.23400|0.1033|27.26/2.32/4.91|63.38/16.09/4.68|40.66|68.46|68.54|63.18|27.06|
|D|0.01700|0.07872|0.11082|0.21436|0.0942|27.26/2.32/4.91|54.35/16.07/4.79|37.40|60.09|60.16|54.26|27.17|
|E|0.12535|0.13615|0.21413|0.62060|0.1494|27.26/2.32/4.91|99.67/16.05/4.53|53.17|104.33|104.43|93.86|21.45|
|L3|-0.00128|0.07384|0.09242|0.17857|0.0882|27.26/2.32/4.91|49.08/16.08/4.76|35.47|55.27|55.34|50.90|29.07|
|S0_2|-0.02003|0.09135|0.10900|0.20042|0.1033|27.26/2.32/4.91|65.49/16.09/4.75|41.08|70.46|70.53|62.96|24.73|
|S1_2|0.00457|0.07521|0.10055|0.23113|0.0897|27.26/2.32/4.91|55.10/16.08/4.70|38.71|62.39|62.45|51.84|24.00|
|S2_2|-0.02741|0.10103|0.11717|0.20837|0.1122|27.26/2.32/4.91|71.09/16.09/4.76|42.75|75.43|75.51|69.63|25.80|
|S3_2|-0.00129|0.07973|0.10455|0.23935|0.0939|27.26/2.32/4.91|57.71/16.08/4.68|39.46|64.44|64.50|54.95|24.51|
|S0_3|0.00283|0.05589|0.07690|0.14371|0.0737|27.26/2.32/4.91|42.37/16.07/4.79|35.18|51.13|51.19|38.52|23.42|
|S1_3|0.02940|0.07131|0.09425|0.22319|0.0865|27.26/2.32/4.91|57.39/16.06/4.79|38.87|62.94|63.00|49.16|19.04|
|S2_3|-0.00816|0.06903|0.08729|0.15857|0.0840|27.26/2.32/4.91|51.05/16.08/4.75|37.08|57.85|57.91|47.58|23.79|
|S3_3|0.02432|0.06052|0.08487|0.18875|0.0784|27.26/2.32/4.91|49.43/16.06/4.74|37.01|56.42|56.48|41.73|19.56|
|S0_4|0.04142|0.08404|0.12329|0.23622|0.1005|27.26/2.32/4.91|72.49/16.04/4.88|44.52|76.47|76.53|57.94|12.71|
|S1_4|0.05356|0.11074|0.15790|0.25049|0.1258|27.26/2.32/4.91|86.13/16.03/4.91|49.11|90.20|90.29|76.35|17.48|
|S2_4|0.01656|0.06052|0.09148|0.25089|0.0773|27.26/2.32/4.91|55.87/16.06/4.85|39.24|60.93|60.98|41.73|13.11|
|S3_4|0.04229|0.09494|0.14078|0.25525|0.1117|27.26/2.32/4.91|78.86/16.04/4.89|46.57|82.56|82.64|65.46|13.87|

以下按实际 Ry 绝对幅度分层，近零 ≤.075°，中间 (.075,.15]°，大幅 >.15°。每格为 Ry MAE。近零恶化帧数相对 A，+1 mm 的原点过冲为次数 / 过冲条件下平均超出量，正方向按实际目标判定。

|five|近零|中间|大幅|近零更新|近零恶化|+1过冲|
|---|---|---|---|---|---|---|
|A|0.04269|0.11264|0.27121|0.00000|0/48|20/28 / 125.33|
|B|0.02582|0.08139|0.26111|0.03128|13/48|23/28 / 118.56|
|C|0.03446|0.06948|0.25675|0.04833|19/48|25/28 / 111.91|
|D|0.09688|0.09143|0.17909|0.11554|31/48|24/28 / 103.05|
|E|0.18978|0.12409|0.14982|0.21703|37/48|27/28 / 133.63|
|L3|0.04353|0.07288|0.22197|0.06512|22/48|25/28 / 108.54|
|S0_2|0.02869|0.08061|0.25675|0.02998|15/48|25/28 / 115.99|
|S1_2|0.04301|0.06888|0.24353|0.05931|23/48|27/28 / 123.33|
|S2_2|0.03215|0.09266|0.26391|0.02032|13/48|24/28 / 113.74|
|S3_2|0.03532|0.07075|0.25237|0.04935|21/48|26/28 / 120.43|
|S0_3|0.03747|0.06904|0.20135|0.06776|24/48|27/28 / 117.12|
|S1_3|0.07247|0.08876|0.19068|0.10660|29/48|26/28 / 137.60|
|S2_3|0.02777|0.07322|0.22744|0.04587|18/48|26/28 / 114.04|
|S3_3|0.05799|0.07927|0.20168|0.08858|27/48|26/28 / 131.40|
|S0_4|0.08692|0.10786|0.14930|0.11984|33/48|25/28 / 127.47|
|S1_4|0.10997|0.13672|0.15924|0.14300|38/48|24/28 / 138.95|
|S2_4|0.05694|0.08731|0.16671|0.08909|28/48|26/28 / 111.20|
|S3_4|0.09281|0.12026|0.15203|0.12644|33/48|25/28 / 125.91|

|L|近零|中间|大幅|近零更新|近零恶化|+1过冲|
|---|---|---|---|---|---|---|
|A|0.03940|0.12000|0.26091|0.00000|0/35|23/29 / 101.00|
|B|0.03783|0.10313|0.24522|0.03894|16/35|23/29 / 105.45|
|C|0.04582|0.09485|0.24184|0.05961|14/35|23/29 / 107.49|
|D|0.12513|0.10561|0.17889|0.13360|21/35|22/29 / 98.05|
|E|0.22356|0.11971|0.22773|0.24935|28/35|25/29 / 130.75|
|L3|0.07542|0.08619|0.20739|0.08368|20/35|22/29 / 103.08|
|S0_2|0.03798|0.09133|0.24694|0.04290|11/35|23/29 / 116.51|
|S1_2|0.06907|0.07945|0.23181|0.08900|18/35|25/29 / 116.86|
|S2_2|0.03215|0.10346|0.25224|0.02638|10/35|23/29 / 109.96|
|S3_2|0.05232|0.08368|0.23857|0.06773|18/35|24/29 / 114.99|
|S0_3|0.08253|0.07221|0.20136|0.09816|23/35|24/29 / 124.84|
|S1_3|0.14970|0.10572|0.19867|0.16951|28/35|24/29 / 141.51|
|S2_3|0.05470|0.07808|0.22123|0.06580|15/35|25/29 / 109.31|
|S3_3|0.11589|0.09263|0.19950|0.13545|23/35|24/29 / 131.36|
|S0_4|0.19424|0.12633|0.16528|0.19903|31/35|24/29 / 138.71|
|S1_4|0.24385|0.16589|0.17284|0.25251|29/35|23/29 / 153.75|
|S2_4|0.14937|0.09850|0.17188|0.15140|27/35|24/29 / 122.30|
|S3_4|0.22051|0.14856|0.17089|0.22388|30/35|23/29 / 141.98|

|history|近零|中间|大幅|近零更新|近零恶化|+1过冲|
|---|---|---|---|---|---|---|
|A|0.05458|0.11362|0.19809|0.00000|0/7|3/6 / 102.58|
|B|0.03245|0.08633|0.16833|0.05016|1/7|5/6 / 69.02|
|C|0.03463|0.08654|0.17530|0.05646|2/7|5/6 / 76.86|
|D|0.10592|0.07007|0.12796|0.13105|2/7|4/6 / 70.26|
|E|0.17803|0.15377|0.14711|0.23261|5/7|5/6 / 104.88|
|L3|0.06073|0.07062|0.12017|0.08904|2/7|4/6 / 82.79|
|S0_2|0.03387|0.08594|0.17048|0.04363|1/7|5/6 / 76.26|
|S1_2|0.05243|0.06543|0.14634|0.08861|1/7|6/6 / 81.31|
|S2_2|0.03581|0.09438|0.18276|0.02880|1/7|5/6 / 70.03|
|S3_2|0.03755|0.06966|0.16150|0.07140|1/7|6/6 / 74.07|
|S0_3|0.05439|0.05445|0.09226|0.10434|3/7|5/6 / 96.40|
|S1_3|0.10883|0.06161|0.09930|0.16341|4/7|5/6 / 129.38|
|S2_3|0.03362|0.06662|0.12955|0.07284|2/7|5/6 / 81.76|
|S3_3|0.08607|0.05330|0.09036|0.14020|3/7|5/6 / 119.10|
|S0_4|0.17078|0.05390|0.12668|0.22536|6/7|5/6 / 134.16|
|S1_4|0.21102|0.07651|0.16062|0.26560|7/7|5/6 / 158.20|
|S2_4|0.11451|0.04087|0.10219|0.16909|3/7|5/6 / 113.51|
|S3_4|0.18744|0.06403|0.14199|0.24201|7/7|5/6 / 148.19|

以下为五档配对差，前者减后者。各格依次为均值、中位数、95% 区间、改善/持平/恶化的基础 seed 数。合成按上下文配对，物理按基础 seed 配对，百分位 Bootstrap 20,000 次，种子 20261219。区间逐项给出，未作多重比较校正。其余来源、幅度、偏移、Encoder 与诊断指标见对应 *_pairs 和 *_ci 表。

|比较|RyMAE|ADD|端点|
|---|---|---|---|
|S3_2-S0_2|-0.00129，0.00291 [-0.00712,0.00441] 11/0/19|0.51，1.00 [-0.47,1.51] 12/0/18|0.89，2.57 [-1.95,3.74] 12/0/18|
|S3_3-S0_3|0.00763，0.00504 [0.00052,0.01514] 10/0/20|1.34，1.08 [0.01,2.96] 10/0/20|4.21，2.85 [0.64,8.53] 8/0/22|
|S3_4-S0_4|0.00589，0.00270 [-0.00138,0.01488] 10/0/20|1.21，-0.55 [-0.33,3.42] 17/0/13|3.41，-0.51 [-0.66,9.15] 18/0/12|
|S0_2-B|-0.00053，-0.00157 [-0.00389,0.00311] 18/0/12|1.14，1.56 [0.33,1.92] 9/0/21|2.40，3.22 [0.13,4.51] 9/0/21|
|S0_3-L3|-0.00902，-0.01245 [-0.01458,-0.00314] 20/0/10|2.21，3.10 [0.70,3.69] 9/0/21|4.78，5.61 [0.91,8.57] 10/0/20|
|S0_4-D|-0.00685，-0.01393 [-0.02255,0.00940] 19/0/11|5.43，5.63 [1.70,9.13] 8/0/22|10.80，10.68 [0.32,20.91] 10/0/20|
|S1_2-S0_2|-0.00270，-0.00119 [-0.01058,0.00507] 17/0/13|1.02，0.60 [-0.40,2.58] 12/0/18|1.88，1.21 [-2.21,6.31] 13/0/17|
|S1_3-S0_3|0.01136，0.00628 [-0.00155,0.02533] 11/0/19|2.31，1.28 [-0.35,5.43] 9/0/21|7.55，5.57 [0.02,16.05] 7/0/23|
|S1_4-S0_4|0.01876，0.00933 [0.00822,0.03223] 7/0/23|3.86，1.25 [1.29,7.33] 10/0/20|11.24，4.39 [4.56,20.18] 9/0/21|
|S2_2-S0_2|0.00618，0.00751 [0.00349,0.00868] 4/0/26|0.25，0.26 [-0.32,0.75] 8/0/22|1.35，1.87 [-0.21,2.76] 6/0/24|
|S2_3-S0_3|0.00710，0.01427 [-0.00204,0.01544] 11/0/19|0.36，0.40 [-1.64,2.21] 13/0/17|1.33，1.46 [-4.09,6.35] 10/0/20|
|S2_4-S0_4|-0.01059，-0.01361 [-0.02212,0.00141] 21/0/9|-3.04，-3.33 [-5.54,-0.78] 21/0/9|-7.63，-7.97 [-14.64,-0.76] 22/0/8|

主对照 S3−S0 在三个 λ 下的五档 ADD 均值均升高。弱正则差 +1.21，但中位数 −.55，17/30 改善，存在少数较大退化。L 来源三档均升高，历史仅强正则均值降低。采样设计本身也未稳定改善整体精度。λ=.001 下 S0 相对旧 L3，Ry MAE 降 .00902°，力臂 MAE 降 6.23，但抵消量减少 11.12，原点 X MAE 升 4.89，ADD 升 2.21。

弱正则下只加背景一致性 S2 相对 S0，三套 ADD 差分别 −3.04 [−5.54,−.78]、−6.83 [−9.76,−4.15]、−5.28 [−9.33,−1.39]。五档力臂 MAE 降 7.31，抵消量减少 .50。近零 48 帧覆盖 16 个 seed，全部 seed 的平均 Ry 误差均下降，差 −.02998° [−.03872,−.02179]。仍有 28 帧比保持 Ry 先验差，+1 mm 原点过冲 26/28。S2_4 在三套的 ADD 均高于原 D。

### Encoder 与同帧动态回放

下表按每套 Encoder 自己的固定五轴汇总五档，不能将跨 Encoder 完整 ADD 差异全部归给 Ry。格中依次为 G 增益 / 非 Ry 偏置绝对均值 / Ry MAE / ADD / 端点。

|组|current|random71|random72|random73|
|---|---|---|---|---|
|S0_2|0.1064/0.0271/0.1180/60.43/101.65|0.1139/0.0377/0.1185/57.84/104.37|0.1053/0.0193/0.1242/56.24/104.53|0.1818/0.0202/0.1181/56.36/99.08|
|S1_2|0.2078/0.0545/0.1153/61.45/103.53|0.2078/0.0710/0.1232/60.03/109.98|0.1889/0.0411/0.1186/56.29/103.79|0.3148/0.0389/0.1077/55.44/95.72|
|S2_2|0.0634/0.0182/0.1242/60.69/103.00|0.0685/0.0245/0.1236/57.89/105.25|0.0624/0.0118/0.1286/56.66/105.97|0.1082/0.0130/0.1246/57.38/102.33|
|S3_2|0.1570/0.0451/0.1167/60.95/102.54|0.1591/0.0561/0.1195/58.78/106.77|0.1435/0.0308/0.1214/56.13/103.73|0.2429/0.0309/0.1138/55.96/97.52|
|S0_3|0.3578/0.0610/0.0983/58.36/95.06|0.3987/0.0628/0.1040/55.82/98.42|0.3961/0.0513/0.1149/55.99/102.69|0.5501/0.0509/0.1022/53.89/91.81|
|S1_3|0.5432/0.0948/0.1096/60.67/102.61|0.5679/0.1029/0.1239/60.00/110.04|0.5605/0.0889/0.1270/59.99/112.58|0.7244/0.0724/0.1010/54.38/92.58|
|S2_3|0.2326/0.0405/0.1054/58.72/96.38|0.2651/0.0422/0.1077/56.08/99.36|0.2592/0.0334/0.1193/55.91/103.39|0.3853/0.0362/0.1080/54.74/94.45|
|S3_3|0.4489/0.0776/0.1059/59.70/99.26|0.4785/0.0834/0.1151/58.17/104.77|0.4669/0.0690/0.1182/57.62/106.42|0.6345/0.0626/0.1015/54.18/92.22|
|S0_4|0.7158/0.1169/0.1093/61.80/103.40|0.7720/0.1059/0.1082/57.16/101.05|0.7795/0.1062/0.1270/61.68/116.29|0.8590/0.0864/0.1075/56.93/99.61|
|S1_4|0.8383/0.1392/0.1281/65.67/114.64|0.8631/0.1285/0.1224/61.00/111.13|0.8703/0.1399/0.1519/68.37/134.09|0.9292/0.1038/0.1139/59.80/106.76|
|S2_4|0.5466/0.0867/0.0987/58.76/95.77|0.6114/0.0834/0.1030/55.60/97.19|0.6190/0.0805/0.1164/58.15/106.97|0.7195/0.0704/0.1036/55.71/96.10|
|S3_4|0.7676/0.1235/0.1152/63.02/106.81|0.8030/0.1147/0.1135/59.02/105.45|0.8093/0.1197/0.1369/64.64/123.83|0.8848/0.0953/0.1111/58.42/102.85|

S2_4 相对 S0_4 的五档 ADD 在四套上均降低。S2_4 的 current 五档 Ry MAE 为 .09871°，低于三个随机 Encoder，但 ADD 58.76 高于三个随机对照，增益 .547 也低于随机的 .611–.720。current 未稳定占优。

仅 current。L 来源 87 条轨迹的 22,185 个动作前状态。逐条读取锁定的五折折外动态 D。以下分别为首帧保持和加动态 D。Actor 为同帧相对 GT 的归一输入 L2，命令偏差及相邻变化均按平移 / 旋转排列，旋转列换为微度。相邻变化不计首帧。无动作执行或历史写回。

|hold|ADD|端点|测地角|Actor|Plug偏差|TCP偏差|Plug抖动|TCP抖动|
|---|---|---|---|---|---|---|---|---|
|A|99.54|196.27|0.31656|1.84174|1.9307/534.88|1.7622/534.88|1.8582/105.18|1.8534/105.18|
|B|97.78|191.10|0.30866|1.79346|1.8853/526.13|1.7200/526.13|1.8580/105.15|1.8532/105.15|
|C|96.08|186.66|0.30534|1.76306|1.8450/520.90|1.6846/520.90|1.8578/105.12|1.8530/105.12|
|D|104.38|208.03|0.32857|1.92857|1.9777/551.10|1.8053/551.10|1.8581/105.16|1.8533/105.16|
|E|103.45|209.06|0.33387|1.94945|1.8087/544.14|1.6466/544.14|1.8566/104.93|1.8518/104.93|
|S0_2|97.80|190.46|0.30402|1.77830|1.8669/522.39|1.6995/522.39|1.8579/105.13|1.8531/105.13|
|S1_2|97.88|190.26|0.30150|1.76997|1.8364/519.16|1.6686/519.16|1.8577/105.10|1.8528/105.10|
|S2_2|98.23|191.97|0.30777|1.79605|1.8872/526.03|1.7195/526.03|1.8580/105.15|1.8532/105.15|
|S3_2|97.69|189.89|0.30217|1.76974|1.8459/519.98|1.6786/519.98|1.8578/105.11|1.8529/105.11|
|S0_3|99.43|193.86|0.30253|1.79032|1.8711/524.36|1.7013/524.36|1.8577/105.11|1.8529/105.11|
|S1_3|103.00|203.50|0.31684|1.87586|1.8926/535.90|1.7190/535.90|1.8575/105.06|1.8527/105.06|
|S2_3|98.42|191.62|0.30192|1.77838|1.8692/522.81|1.7011/522.81|1.8578/105.12|1.8530/105.12|
|S3_3|101.11|198.29|0.30906|1.82896|1.8750/529.20|1.7033/529.20|1.8576/105.08|1.8528/105.08|
|S0_4|111.35|223.93|0.33828|2.03204|2.0544/563.52|1.8671/563.52|1.8579/105.10|1.8530/105.10|
|S1_4|117.46|239.93|0.36222|2.17610|2.1537/588.22|1.9605/588.22|1.8579/105.09|1.8531/105.09|
|S2_4|106.68|212.44|0.32387|1.93727|1.9972/548.75|1.8161/548.75|1.8580/105.13|1.8532/105.13|
|S3_4|115.03|233.67|0.35348|2.12163|2.1242/579.66|1.9332/579.66|1.8580/105.11|1.8532/105.11|

|dynamic|ADD|端点|测地角|Actor|Plug偏差|TCP偏差|Plug抖动|TCP抖动|
|---|---|---|---|---|---|---|---|---|
|A|74.30|134.86|0.20046|1.22528|1.1295/341.19|1.0285/341.19|1.8833/144.80|1.8705/144.80|
|B|71.73|127.51|0.18923|1.15794|1.0712/328.42|0.9717/328.42|1.8828/144.74|1.8700/144.74|
|C|70.19|123.65|0.18726|1.13380|1.0391/325.41|0.9435/325.41|1.8824/144.67|1.8697/144.67|
|D|74.62|134.65|0.19611|1.21178|1.1264/338.09|1.0106/338.09|1.8828/144.68|1.8700/144.68|
|E|81.73|159.29|0.23292|1.43388|1.1181/377.30|1.0006/377.30|1.8804/144.05|1.8678/144.05|
|S0_2|72.51|128.81|0.18611|1.15665|1.0685/328.32|0.9668/328.32|1.8826/144.70|1.8699/144.70|
|S1_2|72.31|127.95|0.18278|1.14348|1.0376/325.30|0.9336/325.30|1.8822/144.61|1.8694/144.61|
|S2_2|72.89|130.21|0.19029|1.17489|1.0857/331.75|0.9846/331.75|1.8828/144.74|1.8701/144.74|
|S3_2|72.02|127.19|0.18307|1.13991|1.0419/324.83|0.9395/324.83|1.8824/144.66|1.8696/144.66|
|S0_3|72.55|127.93|0.17856|1.13378|1.0583/322.39|0.9469/322.39|1.8821/144.61|1.8694/144.61|
|S1_3|76.89|139.99|0.19742|1.24450|1.1183/343.29|0.9994/343.29|1.8815/144.44|1.8688/144.44|
|S2_3|71.86|126.45|0.17894|1.12654|1.0523/321.67|0.9461/321.67|1.8824/144.67|1.8697/144.67|
|S3_3|74.33|132.64|0.18633|1.17750|1.0737/330.61|0.9593/330.61|1.8817/144.52|1.8690/144.52|
|S0_4|84.43|158.27|0.21342|1.37582|1.2755/362.83|1.1327/362.83|1.8819/144.44|1.8693/144.44|
|S1_4|91.28|176.63|0.24211|1.54392|1.3967/395.47|1.2453/395.47|1.8817/144.30|1.8691/144.30|
|S2_4|78.76|143.54|0.19485|1.25404|1.1842/341.89|1.0536/341.89|1.8823/144.57|1.8696/144.57|
|S3_4|87.89|167.36|0.22867|1.46212|1.3412/379.95|1.1947/379.95|1.8820/144.39|1.8693/144.39|

加动态 D 后，S3−S0 的全程 ADD 依 λ 从大到小为 −.49 [−1.57,.62]、+1.78 [−.13,3.84]、+3.46 [.37,7.09]。强正则时 TCP 平移偏差有小幅收益，差 −.0273 [−.0406,−.0137]。弱正则的 S2−S0 则降低 ADD 5.67 [3.30,8.27]（24/30 改善），TCP 平移降低 .0791 [.0447,.1166]。此时 S2 全程 ADD 78.76，旧 D 为 74.62，旧 C 为 70.19。更好的响应或某项命令偏差不保证完整定位变好，未验证控制成功率。

### 结论与归档

合成交叉增益同时受采样与响应监督影响。独立背景一致性对较弱正则下的串扰、近零误修正和定位有价值，但牺牲部分真实响应。等权合并未达到同时改善的目标。线性头在本设计中存在明显权衡，尚不能把原因唯一归于容量。下一阶段轻量残差 Decoder 可保留绝对 Ry 作为基础，保留背景一致性作为独立消融，正负配对先作为响应诊断和可单独检验的辅助项。对比应继续固定五轴，保留等数据线性头、零更新和近零检验。没有据此选择部署模型。

归档位于远端 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-ry-paired-supervision-v1/`。直接读取 manifest.json、design.npz、locked.json、summary.csv、spectra.csv、fit.csv、strata.csv。训练特征按上下文保存，权重按 Encoder 和损失保存。各阶段 `*_units.csv`、`*_pairs.csv` 和 `*_ci.csv` 保存逐独立单位值、差值和区间。amplitude.csv 保留近零逐帧结果。逐子集与控制数组在 frames/ 和 motion/。tradeoff.png、current.png、spectrum.png 分别展示四套跨位置响应与干扰、current 的多指标取舍及加权训练谱。

在仓库根目录和 pose2insert 环境中，以下仅记录新目录的复现顺序。reproduce 只读历史结果并核对，plan 要求新目录，其他阶段会写归档，静态 Kit 阶段还要核对 COMPLETE。已有结果无需重跑。实际执行中 L 首帧齐备后即可离线处理 motion。无物理步进、神经网络训练、动态头拟合、PPO、Touch2Trace、权重发布或部署修改。

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
f=scripts/grasp_initial_ry_paired.py
for stage in reproduce plan train_inputs fit grid synthetic; do
    python -u "$f" "$stage" || exit 1
done
for shard in 0 1 2 3; do
    python -u "$f" frames --shard "$shard" || exit 1
done
for stage in motion motion_stats physical_stats report; do
    python -u "$f" "$stage" || exit 1
done
```

## 首帧 Ry 神经残差读出（grasp-initial-ry-neural-decoder-v1）

2026-12-16 从 `4582c5e` 接续。独立入口 [grasp_initial_ry_neural.py](scripts/grasp_initial_ry_neural.py)。角度用度，距离用 µm。上节 S2_4 的历史保持 ADD 以 motion_means.csv 为准，106.68331，加动态 D 后 78.76238。上节 README 数据正确，先前对话中保持值 105.12 有误。

### 预设对照与预算

- 复用 217 个抓持标定的先验、连续 B 的完整线性系数以及配对监督的 3,888 个有序观测。每个 Encoder 都使用自己的连续 B。只换左乘旋转向量 Ry，抓持点 XYZ、Rx、Rz 原样保留，最后精确恢复 CAD 原点。A/B/C/D/E/L3 和 S0、S2 的 .01/.001/.0001 三档完全复用已归档系数，不重拟合、不择优。S0_2 至 S0_4 等后缀表示 10 的负二至负四次方。
- 48 个训练上下文 × 9 个连续 X 位置，每个几何单元为背景 3 × Ry 状态 3。训练只读上节 train/，核对 episode、slot、同单元固定轴、9 点几何往返以及与原连续 B 重合的 432 条零背景零 Ry 特征。没有重新采样或生成训练图。8 个验证上下文与训练互斥，2,840 个历史网格输入与验证共享上下文，但不参与选模。
- 原始 F 为实测与固定先验渲染的空间 Memory 差，396×128，不取机器人 token。B 用未归一的 F 和历史 CUDA FP64 系数。新增分支只除以该 Encoder 训练数组全部元素的一个 RMS。标签用同一个训练 Ry RMS 0.09683717°。网络为共享无偏置 128→8、保留全部位置展平、无偏置 3168→32→1，两层激活。末层零初始化，其余为 PyTorch Linear 默认初始化。每个头 102,432 个可训练参数，初始严格等于 B，零输入恒零。
- N0/N2 用 Identity，N1/N3 用 SiLU。训练误差写作分支输出加 (B−真实值)/标签 RMS。差在 FP64 形成后转 FP32（折回角度最大转换误差约 1.14×10⁻⁸°），推理时分支转 FP64 乘标签 RMS 再加 B。N0/N1 用上节 S0 均值，N2/N3 用 S2 均值。每单元中绝对平方和除以 9，按背景做单位正交 Helmert 对比的平方和除以 6，两项各一半。应用于最终预测。逐套对照旧差分算子核对数据项（上节总权重 240 除回均值）。没有正负 Ry 辅助损失。没有其他归一化层、池化、额外状态、门控、截断或后处理。
- 四套 Encoder × N0–N3 × 三个独立初始化 71/72/73。初始化与 Encoder 编号无关。同一个初始化复用相同的初始张量和每轮完整单元排列。每批 24 个单元、216 条观测，18 批 × 120 轮，每头 2,160 步，共 103,680 步。CUDA FP32，关闭 TF32、无混合精度。AdamW 学习率 .001、weight_decay .0001、其余默认，无调度或早停。AdamW 衰减与 Ridge λ 不等价。
- 验证仍用 O/G 各 512。旧协议中心和四个类别等权，负/零/正实际权重为 16.25%/67.50%/16.25%。新协议中心、三符号和每符号下 8 个上下文分别等权，每中心负/零/正各 96/320/96。主结果用第 120 轮，次要结果 best 为每个头按等权合成验证 Ry MAE 独立取最小轮次，并列取早。主对照预设为 current 在五档的 N3−N2 完整 ADD。所有 48 个头锁定后才开始新物理归档评价。
- 逐帧先计算各自几何指标，同一基础 seed 先平均可用偏移，再平均三个初始化的指标，最后对 seed 等权。没有混合三个头的预测。合成按上下文同理。20,000 次配对百分位 Bootstrap，种子 20261219。训练初始化不增加物理样本数，区间不覆盖额外训练随机性，逐项区间未做多重比较校正。所有物理数据均为反复使用的历史仿真归档，不能视为新独立测试或硬件证据。

### 优化与非线性检查

下表为 current 三初始化等权。损失在标签归一化空间中，梯度按各 batch 更新前的层权重梯度范数求均值，参数变化为每轮首尾差的范数。epochs.csv 有 5,760 行，记录每轮上述指标、激活前后均值/标准差和绝对值大于 1 的比例、残差幅度、训练验证差距及两套验证的完整 ADD 和 Ry 指标。

|组|轮|绝对MSE|背景MSE|训练MAE|等权验证MAE|零旋转MAE|等权ADD|验证残差幅度|
|---|---|---|---|---|---|---|---|---|
|N0|1|0.87958|0.02060|0.07306|0.08136|0.04925|62.00|0.00262|
|N0|10|0.77603|0.03873|0.06911|0.07047|0.04062|60.11|0.05966|
|N0|30|0.63898|0.11709|0.06126|0.08193|0.06934|58.90|0.07476|
|N0|120|0.37051|0.15720|0.04617|0.08071|0.06466|55.90|0.08681|
|N1|1|0.87925|0.02032|0.07305|0.08114|0.04905|61.95|0.00282|
|N1|10|0.76202|0.03387|0.06810|0.07179|0.04478|60.41|0.05831|
|N1|30|0.51359|0.15133|0.05372|0.09526|0.09890|63.71|0.10633|
|N1|120|0.26757|0.12734|0.03777|0.13728|0.12464|72.20|0.15621|
|N2|1|0.87931|0.02035|0.07304|0.08099|0.04865|61.96|0.00278|
|N2|10|0.81862|0.01657|0.07090|0.07147|0.04021|60.77|0.05009|
|N2|30|0.64255|0.05585|0.06210|0.07645|0.06032|59.02|0.06293|
|N2|120|0.39494|0.07921|0.04755|0.07430|0.06259|57.10|0.06644|
|N3|1|0.87904|0.01942|0.07304|0.08098|0.04885|61.99|0.00306|
|N3|10|0.82624|0.00972|0.07075|0.06958|0.03434|60.34|0.04951|
|N3|30|0.57004|0.05018|0.05762|0.08330|0.06273|62.30|0.08839|
|N3|120|0.28410|0.06158|0.03920|0.12133|0.10245|68.22|0.14520|

每个头的验证选中轮次按 71/72/73 排列。下表同时报告固定 120 轮的结果和次要验证选模结果。

|组|最优轮|旧协议MAE|旧协议ADD|等权MAE|等权ADD|负/零/正MAE|最优轮等权MAE|
|---|---|---|---|---|---|---|---|
|N0|7/7/10|0.07478|60.11|0.08071|55.90|0.09002/0.06466/0.08745|0.06863|
|N1|6/19/12|0.12126|73.76|0.13728|72.20|0.14485/0.12464/0.14235|0.06759|
|N2|5/48/52|0.06654|61.69|0.07430|57.10|0.07792/0.06259/0.08239|0.06661|
|N3|15/7/16|0.10249|70.38|0.12133|68.22|0.13070/0.10245/0.13085|0.06549|

48 个头的最优轮分布在 5–62 轮。N3 的训练 MAE 从第 10 轮的 .07075 降到 .03920，等权验证 MAE 却从 .06958 升至 .12133。N1 同样有明显过拟合。选择较早轮次时，N3 的跨 X 增益也从 .692 降至 .145。

缩放 F 仅作诊断。齐次性偏差为残差头 |h(cF)−c h(F)| 的平均值，B 线性部分恰好相消。局部斜率为 ±.075° 对称差分，非对称性为正负预测平均值减同 X 零点后的绝对值均值。空间敏感度按原始 F 上残差梯度的通道 L2 范数计算，在 8×355 个输入和三初始化上平均。两侧各 11×18。梯度不能证明空间位置的因果贡献。

|组|第一层激活前/后SD|第二层激活前/后SD|半幅偏差|双幅偏差|局部斜率|非对称性|第0侧占比|前40位置占比|
|---|---|---|---|---|---|---|---|---|
|N0|0.350/0.350|0.204/0.204|0.00000|0.00000|0.68563|0.01733|0.4947|0.3423|
|N1|1.542/0.946|14.364/1.976|0.02529|0.05305|0.89435|0.01874|0.5128|0.3603|
|N2|0.345/0.345|0.189/0.189|0.00000|0.00000|0.56824|0.01307|0.4930|0.3358|
|N3|1.030/0.586|3.964/1.547|0.03859|0.07417|0.70538|0.01572|0.4934|0.3637|

两层 SiLU 都接收了非微小输入。N3 的双幅偏差约占成比例残差的 35%，N0/N2 齐次性检查为零。非线性被实际使用。

### 合成响应

G 固定抓持点 X，O 固定 CAD 原点 X，纯为 G 的 X=0。原始误差直接比较预测与真实 Ry。响应误差先扣除同一 X 的零旋转偏置。虚假 Ry 用 101 点稠密纯 X 的绝对均值。离散为 G 各位置平均增益的标准差，交互为非零 X、Ry 的二阶混合差绝对均值。

|组|纯增益|G增益|O增益|G原始MAE|G扣偏MAE|G零偏绝对值|G正/负正确率|离散|交互|虚假Ry|
|---|---|---|---|---|---|---|---|---|---|---|
|A|0.0000|0.0000|0.0000|0.24375|0.24375|0.00000|0.000/0.000|0.0000|0.0000|0.00000|
|B|0.2307|0.0795|0.0545|0.22419|0.22419|0.00874|0.975/0.965|0.0518|0.0353|0.00813|
|C|0.1844|0.0783|0.0413|0.22461|0.22461|0.00779|0.975/0.985|0.0430|0.0252|0.00795|
|D|0.8757|0.5924|0.4565|0.10501|0.10490|0.01585|1.000/0.996|0.1449|0.0745|0.01974|
|E|0.8997|0.6412|0.4225|0.09105|0.09242|0.01705|0.996/0.996|0.1672|0.0723|0.01498|
|L3|0.6041|0.2738|0.1929|0.17717|0.17717|0.01405|0.990/0.985|0.1222|0.0758|0.01345|
|S0_2|0.3476|0.1064|0.0762|0.21761|0.21761|0.00979|1.000/0.979|0.0763|0.0556|0.01001|
|S0_3|0.7795|0.3578|0.2341|0.15694|0.15692|0.01458|1.000/0.990|0.1484|0.0997|0.01599|
|S0_4|0.9922|0.7158|0.4782|0.07848|0.07939|0.01779|1.000/0.994|0.1432|0.0831|0.02256|
|S2_2|0.2225|0.0634|0.0470|0.22817|0.22817|0.00748|1.000/0.975|0.0500|0.0370|0.00758|
|S2_3|0.5891|0.2326|0.1542|0.18739|0.18739|0.01332|1.000/0.985|0.1188|0.0834|0.01279|
|S2_4|0.8911|0.5466|0.3497|0.11447|0.11422|0.01389|1.000/0.992|0.1427|0.0910|0.01840|
|N0|1.0329|0.6455|0.5336|0.09751|0.09739|0.02489|1.000/0.985|0.1651|0.0925|0.03226|
|N1|1.0385|0.8674|0.7261|0.05255|0.05376|0.02454|0.998/0.997|0.1229|0.0657|0.02835|
|N2|0.9202|0.5300|0.4154|0.12131|0.12082|0.02381|1.000/0.992|0.1550|0.0913|0.02919|
|N3|1.0098|0.6916|0.5543|0.08249|0.08194|0.02385|0.998/0.997|0.1597|0.0852|0.02714|
|best_N0|0.3991|0.1394|0.1096|0.20907|0.20907|0.01683|0.990/0.968|0.0868|0.0589|0.01864|
|best_N1|0.5350|0.2401|0.1903|0.18525|0.18504|0.01511|0.996/0.985|0.1279|0.0709|0.01633|
|best_N2|0.5513|0.2482|0.1935|0.18397|0.18382|0.01514|0.993/0.972|0.1088|0.0682|0.01853|
|best_N3|0.4281|0.1450|0.1076|0.20815|0.20815|0.01127|0.994/0.981|0.0930|0.0658|0.01312|

范围内为 ±.075°、±.15°，外推为 ±.30°、±.45°。每格为增益 / 扣偏 MAE / 原始 MAE。逐幅度、X、上下文和初始化见 response、positions、local 与 cross 表。

|组|G范围内|G外推|O范围内|O外推|
|---|---|---|---|---|
|N0|0.6772/0.0442/0.0441|0.6139/0.1506/0.1510|0.5668/0.0632/0.0609|0.5004/0.1923/0.1909|
|N1|0.8975/0.0269/0.0279|0.8373/0.0806/0.0772|0.7529/0.0486/0.0445|0.6994/0.1268/0.1244|
|N2|0.5591/0.0518/0.0528|0.5008/0.1898/0.1898|0.4473/0.0703/0.0677|0.3836/0.2342/0.2342|
|N3|0.7015/0.0396/0.0400|0.6817/0.1243/0.1250|0.5617/0.0596/0.0584|0.5468/0.1745/0.1736|
|N0_71|0.6204/0.0495/0.0482|0.5888/0.1583/0.1584|0.4847/0.0653/0.0652|0.4489/0.2103/0.2090|
|N0_72|0.7261/0.0407/0.0433|0.6309/0.1457/0.1464|0.6209/0.0641/0.0595|0.5355/0.1792/0.1784|
|N0_73|0.6852/0.0425/0.0407|0.6219/0.1477/0.1481|0.5947/0.0600/0.0579|0.5167/0.1873/0.1853|
|N1_71|0.8867/0.0278/0.0298|0.8297/0.0854/0.0820|0.6917/0.0504/0.0487|0.6524/0.1420/0.1410|
|N1_72|0.8767/0.0270/0.0292|0.8451/0.0759/0.0741|0.7275/0.0521/0.0482|0.7093/0.1278/0.1251|
|N1_73|0.9290/0.0260/0.0246|0.8372/0.0805/0.0756|0.8394/0.0433/0.0367|0.7365/0.1105/0.1072|
|N2_71|0.5251/0.0552/0.0554|0.4807/0.1971/0.1971|0.3912/0.0724/0.0709|0.3370/0.2511/0.2511|
|N2_72|0.5900/0.0485/0.0514|0.5110/0.1863/0.1863|0.5053/0.0669/0.0646|0.4269/0.2181/0.2181|
|N2_73|0.5622/0.0518/0.0516|0.5107/0.1860/0.1860|0.4454/0.0718/0.0677|0.3867/0.2335/0.2334|
|N3_71|0.7223/0.0377/0.0399|0.6941/0.1214/0.1233|0.4971/0.0668/0.0669|0.4870/0.1991/0.1979|
|N3_72|0.6770/0.0407/0.0428|0.6574/0.1299/0.1299|0.5632/0.0602/0.0601|0.5524/0.1724/0.1715|
|N3_73|0.7054/0.0403/0.0373|0.6936/0.1216/0.1218|0.6249/0.0518/0.0483|0.6011/0.1519/0.1513|

N1−N0 的 G 增益 +.22184 [.20909,.23749]，N3−N2 为 +.16168 [.15658,.16883]，八个上下文同向。交互 (N3−N2)−(N1−N0) 为 −.06016 [−.06941,−.05209]。N3 在稠密纯 X 上的虚假旋转低于 N2，但两者均高于原 B。

### 三套归档首帧

五档 160 次尝试有 144 个合法交接（30 个基础 seed），L 来源 96 次有 87 个合法交接（30 个 seed），历史诊断 31 帧（20 个 seed）。三套独立汇总，不补样。重用历史实测 RGB 和该帧机器人、传感器条件，按原静态路径得到先验和离线干预特征。GT 只参与标签、独立反事实和评价。

37,728 个定位结果（262 帧 × 4 套 × 36 项）中非法位姿、非法渲染均为 0。五档 20,736 组归因通过重合子集与误差分解检查。近零 48 帧的组别和基础 seed 集合与原档一致。五个固定输出逐元素相等。12 项旧读出的验证预测、网格、三套首帧关键误差及归因均通过复现检查。相同 RGB 的空间差分和最终 Ry 均严格为零。

表中 Ry 为相对先验的左乘旋转向量坐标误差，SO(3) 为完整姿态测地角。RMSE 与绝对误差 P95 按基础 seed 等权分配到各帧计算，神经头三次分别算后等权平均。ADD 使用 16,384 个同序 CAD 点，另报实体插入端中心和前导边缘 64 点。力臂为旋转引起的原点 X 误差绝对值均值，抵消量为抓持点 X 和力臂两项绝对值之和减原点 X 绝对误差。

|five|有符号Ry|RyMAE|RMSE|P95|SO(3)|抓持点XYZ|CAD原点XYZ|ADD|端点|边缘|力臂|抵消|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|0.03243|0.13512|0.19448|0.37140|0.1553|37.48/3.31/6.61|97.21/29.73/6.73|61.49|107.25|107.37|93.12|33.39|
|B|0.05224|0.11857|0.18686|0.37538|0.1415|37.48/3.31/6.61|87.98/29.72/6.70|59.29|99.25|99.36|81.71|31.21|
|C|0.06263|0.11675|0.18451|0.37395|0.1395|37.48/3.31/6.61|84.61/29.72/6.68|58.24|96.56|96.67|80.45|33.33|
|D|0.02377|0.11615|0.16728|0.36427|0.1400|37.48/3.31/6.61|79.63/29.71/6.66|56.38|92.59|92.70|80.07|37.91|
|E|0.11241|0.14609|0.22116|0.52715|0.1687|37.48/3.31/6.61|107.70/29.69/6.63|64.96|119.61|119.72|100.71|30.49|
|L3|0.04828|0.10728|0.16650|0.31156|0.1326|37.48/3.31/6.61|77.10/29.72/6.66|56.15|90.28|90.38|73.94|34.33|
|S0_2|0.05381|0.11804|0.18533|0.37622|0.1399|37.48/3.31/6.61|91.27/29.72/6.70|60.43|101.65|101.75|81.34|27.55|
|S0_3|0.05758|0.09826|0.15900|0.32537|0.1248|37.48/3.31/6.61|81.99/29.71/6.65|58.36|95.06|95.14|67.71|23.21|
|S0_4|0.04471|0.10930|0.16990|0.41451|0.1367|37.48/3.31/6.61|90.24/29.70/6.57|61.80|103.40|103.50|75.34|22.59|
|S2_2|0.04772|0.12422|0.18942|0.38304|0.1452|37.48/3.31/6.61|92.53/29.73/6.71|60.69|103.00|103.10|85.60|30.55|
|S2_3|0.05489|0.10536|0.16948|0.34236|0.1294|37.48/3.31/6.61|84.52/29.72/6.68|58.72|96.38|96.47|72.60|25.57|
|S2_4|0.03965|0.09871|0.15322|0.38308|0.1253|37.48/3.31/6.61|83.42/29.71/6.62|58.76|95.77|95.85|68.03|22.09|
|N0|0.01276|0.11454|0.16617|0.39576|0.1398|37.48/3.31/6.61|87.60/29.72/6.70|59.48|99.58|99.69|78.95|28.83|
|N1|0.06258|0.12067|0.17830|0.39309|0.1438|37.48/3.31/6.61|95.93/29.70/6.54|62.88|107.43|107.53|83.17|24.72|
|N2|0.01624|0.11041|0.16095|0.38262|0.1353|37.48/3.31/6.61|83.86/29.72/6.71|58.00|95.72|95.82|76.10|29.73|
|N3|0.03739|0.10365|0.15334|0.32908|0.1295|37.48/3.31/6.61|89.22/29.70/6.59|61.19|101.43|101.52|71.44|19.70|
|best_N0|0.06175|0.12026|0.18686|0.38223|0.1419|37.48/3.31/6.61|88.15/29.72/6.67|59.43|99.41|99.51|82.87|32.21|
|best_N1|0.06352|0.12208|0.18900|0.37676|0.1429|37.48/3.31/6.61|93.00/29.72/6.67|61.13|103.39|103.49|84.13|28.61|
|best_N2|0.04911|0.10830|0.16966|0.35269|0.1324|37.48/3.31/6.61|87.32/29.72/6.70|59.54|98.74|98.83|74.63|24.80|
|best_N3|0.05286|0.12026|0.18556|0.36335|0.1416|37.48/3.31/6.61|92.25/29.72/6.69|60.78|102.71|102.80|82.87|28.11|

|L|有符号Ry|RyMAE|RMSE|P95|SO(3)|抓持点XYZ|CAD原点XYZ|ADD|端点|边缘|力臂|抵消|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|0.01804|0.12668|0.16743|0.35561|0.1434|40.38/2.47/6.98|92.17/25.50/6.99|61.30|99.72|99.84|87.31|35.52|
|B|0.03256|0.11377|0.15669|0.35970|0.1311|40.38/2.47/6.98|85.03/25.49/7.02|59.07|93.03|93.13|78.41|33.76|
|C|0.04679|0.11212|0.15750|0.35765|0.1298|40.38/2.47/6.98|80.04/25.49/7.03|57.55|89.04|89.14|77.28|37.61|
|D|0.03378|0.12441|0.19099|0.48097|0.1470|40.38/2.47/6.98|99.08/25.48/7.09|65.60|109.64|109.74|85.75|27.05|
|E|0.15070|0.17317|0.26484|0.60204|0.1908|40.38/2.47/6.98|130.92/25.46/7.26|74.42|139.71|139.84|119.37|28.83|
|L3|0.03414|0.10925|0.15089|0.33953|0.1296|40.38/2.47/6.98|83.25/25.49/7.06|59.11|92.82|92.92|75.30|32.42|
|S0_2|0.03960|0.11053|0.15472|0.35023|0.1278|40.38/2.47/6.98|87.63/25.49/7.03|60.15|95.45|95.54|76.18|28.92|
|S0_3|0.05297|0.10524|0.14625|0.34546|0.1252|40.38/2.47/6.98|93.05/25.48/7.06|62.82|101.67|101.75|72.54|19.86|
|S0_4|0.06348|0.15808|0.22352|0.50132|0.1773|40.38/2.47/6.98|132.98/25.48/7.03|78.30|142.11|142.22|108.97|16.36|
|S2_2|0.03182|0.11462|0.15812|0.34719|0.1319|40.38/2.47/6.98|88.32/25.49/7.02|60.23|95.92|96.02|79.00|31.05|
|S2_3|0.04384|0.10312|0.14466|0.33159|0.1224|40.38/2.47/6.98|87.40/25.49/7.05|60.79|96.36|96.45|71.07|24.04|
|S2_4|0.04762|0.13198|0.18500|0.38775|0.1515|40.38/2.47/6.98|115.45/25.48/7.04|71.48|124.04|124.13|90.97|15.89|
|N0|0.01121|0.14318|0.19725|0.42386|0.1624|40.38/2.47/6.98|116.52/25.49/7.01|71.41|125.31|125.43|98.70|22.55|
|N1|0.05856|0.12091|0.16034|0.33874|0.1395|40.38/2.47/6.98|103.38/25.49/7.10|66.46|111.30|111.39|83.34|20.34|
|N2|0.00754|0.13268|0.18166|0.40706|0.1524|40.38/2.47/6.98|106.47/25.49/7.03|67.87|115.62|115.74|91.45|25.36|
|N3|0.03324|0.11026|0.14537|0.31312|0.1299|40.38/2.47/6.98|100.85/25.49/7.10|66.07|109.19|109.27|76.00|15.53|
|best_N0|0.03531|0.11316|0.15396|0.34113|0.1306|40.38/2.47/6.98|87.08/25.49/7.03|59.93|95.13|95.23|77.99|31.28|
|best_N1|0.04858|0.11156|0.15783|0.36984|0.1283|40.38/2.47/6.98|89.36/25.49/7.05|60.99|96.69|96.79|76.89|27.91|
|best_N2|0.03349|0.11103|0.15251|0.34741|0.1303|40.38/2.47/6.98|92.65/25.49/7.05|62.49|101.44|101.53|76.52|24.25|
|best_N3|0.03533|0.10821|0.15147|0.34796|0.1258|40.38/2.47/6.98|86.80/25.49/7.04|60.19|94.76|94.86|74.58|28.15|

|history|有符号Ry|RyMAE|RMSE|P95|SO(3)|抓持点XYZ|CAD原点XYZ|ADD|端点|边缘|力臂|抵消|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A|-0.04594|0.12169|0.13370|0.25779|0.1317|27.26/2.32/4.91|83.62/16.10/4.82|46.49|87.07|87.18|83.88|27.52|
|B|-0.01663|0.09019|0.10872|0.20024|0.1020|27.26/2.32/4.91|62.82/16.09/4.72|40.07|67.71|67.79|62.16|26.61|
|C|-0.00885|0.09166|0.11346|0.23400|0.1033|27.26/2.32/4.91|63.38/16.09/4.68|40.66|68.46|68.54|63.18|27.06|
|D|0.01700|0.07872|0.11082|0.21436|0.0942|27.26/2.32/4.91|54.35/16.07/4.79|37.40|60.09|60.16|54.26|27.17|
|E|0.12535|0.13615|0.21413|0.62060|0.1494|27.26/2.32/4.91|99.67/16.05/4.53|53.17|104.33|104.43|93.86|21.45|
|L3|-0.00128|0.07384|0.09242|0.17857|0.0882|27.26/2.32/4.91|49.08/16.08/4.76|35.47|55.27|55.34|50.90|29.07|
|S0_2|-0.02003|0.09135|0.10900|0.20042|0.1033|27.26/2.32/4.91|65.49/16.09/4.75|41.08|70.46|70.53|62.96|24.73|
|S0_3|0.00283|0.05589|0.07690|0.14371|0.0737|27.26/2.32/4.91|42.37/16.07/4.79|35.18|51.13|51.19|38.52|23.42|
|S0_4|0.04142|0.08404|0.12329|0.23622|0.1005|27.26/2.32/4.91|72.49/16.04/4.88|44.52|76.47|76.53|57.94|12.71|
|S2_2|-0.02741|0.10103|0.11717|0.20837|0.1122|27.26/2.32/4.91|71.09/16.09/4.76|42.75|75.43|75.51|69.63|25.80|
|S2_3|-0.00816|0.06903|0.08729|0.15857|0.0840|27.26/2.32/4.91|51.05/16.08/4.75|37.08|57.85|57.91|47.58|23.79|
|S2_4|0.01656|0.06052|0.09148|0.25089|0.0773|27.26/2.32/4.91|55.87/16.06/4.85|39.24|60.93|60.98|41.73|13.11|
|N0|-0.00841|0.08001|0.10705|0.21522|0.0973|27.26/2.32/4.91|59.26/16.07/4.89|39.87|66.30|66.38|55.16|23.16|
|N1|0.02040|0.08204|0.10289|0.23049|0.0982|27.26/2.32/4.91|64.36/16.07/4.91|42.03|70.20|70.27|56.55|19.46|
|N2|-0.00939|0.07472|0.10006|0.22775|0.0919|27.26/2.32/4.91|54.86/16.07/4.86|38.62|62.53|62.60|51.50|23.91|
|N3|0.00489|0.07161|0.09444|0.17308|0.0888|27.26/2.32/4.91|63.03/16.06/4.94|42.02|68.57|68.63|49.36|13.60|
|best_N0|-0.01129|0.08580|0.10463|0.20605|0.0981|27.26/2.32/4.91|59.14/16.09/4.72|39.12|64.82|64.89|59.14|27.26|
|best_N1|-0.00455|0.08179|0.10231|0.19029|0.0940|27.26/2.32/4.91|59.07/16.08/4.75|39.11|63.94|64.01|56.37|24.56|
|best_N2|-0.00808|0.07917|0.09791|0.18646|0.0927|27.26/2.32/4.91|57.36/16.08/4.76|38.77|63.22|63.29|54.57|24.46|
|best_N3|-0.01715|0.08753|0.10436|0.18734|0.0993|27.26/2.32/4.91|62.07/16.09/4.77|39.60|66.87|66.94|60.33|25.52|

以下为五档主结果的各初始化。近零子集沿用 |真实 Ry|≤.075° 的 48 帧，16 个 seed。恶化相对保持先验 Ry。过冲是 +1 mm 档 28 帧的 CAD 原点 X 过冲次数和过冲时平均幅度。抓持点 X 更新逐项固定，过冲均为 26/28。

|模型|G增益|RyMAE|ADD|端点|近零MAE|近零更新|恶化帧数|过冲帧数|幅度|
|---|---|---|---|---|---|---|---|---|---|
|A|0.0000|0.13512|61.49|107.25|0.04269|0.00000|0|20|125.33|
|B|0.0795|0.11857|59.29|99.25|0.02582|0.03128|13|23|118.56|
|C|0.0783|0.11675|58.24|96.56|0.03446|0.04833|19|25|111.91|
|D|0.5924|0.11615|56.38|92.59|0.09688|0.11554|31|24|103.05|
|E|0.6412|0.14609|64.96|119.61|0.18978|0.21703|37|27|133.63|
|L3|0.2738|0.10728|56.15|90.28|0.04353|0.06512|22|25|108.54|
|S0_2|0.1064|0.11804|60.43|101.65|0.02869|0.02998|15|25|115.99|
|S0_3|0.3578|0.09826|58.36|95.06|0.03747|0.06776|24|27|117.12|
|S0_4|0.7158|0.10930|61.80|103.40|0.08692|0.11984|33|25|127.47|
|S2_2|0.0634|0.12422|60.69|103.00|0.03215|0.02032|13|24|113.74|
|S2_3|0.2326|0.10536|58.72|96.38|0.02777|0.04587|18|26|114.04|
|S2_4|0.5466|0.09871|58.76|95.77|0.05694|0.08909|28|26|111.20|
|N0_71|0.6046|0.11176|60.38|101.44|0.06818|0.08093|26|24|122.17|
|N0_72|0.6785|0.11409|59.81|99.62|0.08600|0.08742|31|21|122.61|
|N0_73|0.6535|0.11776|58.24|97.70|0.07882|0.08558|27|24|97.40|
|N1_71|0.8582|0.13179|64.17|110.76|0.08962|0.09383|30|22|134.51|
|N1_72|0.8609|0.11190|58.98|97.84|0.08188|0.09955|29|25|119.61|
|N1_73|0.8831|0.11833|65.48|113.70|0.08199|0.09817|34|26|139.17|
|N2_71|0.5029|0.10528|57.83|94.54|0.05313|0.07918|26|22|100.35|
|N2_72|0.5505|0.11207|58.20|96.33|0.07150|0.07215|29|23|97.59|
|N2_73|0.5365|0.11387|57.95|96.31|0.06731|0.06767|26|24|90.68|
|N3_71|0.7082|0.09739|60.53|98.58|0.06243|0.06949|26|26|137.64|
|N3_72|0.6672|0.11385|62.72|106.65|0.07508|0.08059|32|25|127.69|
|N3_73|0.6995|0.09971|60.32|99.08|0.07942|0.07474|34|26|108.25|

五档配对差为前者减后者。每格为均值，中位数 [95% 区间] 改善/持平/恶化基础 seed 数。interaction 为 (N3−N2)−(N1−N0)。初始化配对使用相同初始化和批次顺序。

|比较|ADD|RyMAE|端点|近零MAE|
|---|---|---|---|---|
|N1-N0|3.40，1.88 [-2.06,9.13] 13/0/17|0.00614，-0.00483 [-0.01474,0.02939] 17/0/13|7.85，5.92 [-5.89,22.42] 13/0/17|0.00683，-0.00127 [-0.01285,0.03027] 9/0/7|
|N3-N2|3.20，4.46 [-1.06,7.22] 8/0/22|-0.00676，-0.01010 [-0.02404,0.01082] 18/0/12|5.71，8.11 [-5.64,16.49] 9/0/21|0.00833，0.00229 [-0.01057,0.02854] 7/0/9|
|N2-N0|-1.48，-0.95 [-2.71,-0.29] 21/0/9|-0.00413，-0.00429 [-0.00946,0.00156] 19/0/11|-3.86，-2.04 [-7.34,-0.25] 22/0/8|-0.01369，-0.01201 [-0.02060,-0.00765] 14/0/2|
|N3-N1|-1.69，0.01 [-4.55,0.77] 15/0/15|-0.01702，-0.00981 [-0.02814,-0.00761] 21/0/9|-6.00，-0.89 [-13.46,0.53] 16/0/14|-0.01218，-0.00746 [-0.03073,0.00309] 9/0/7|
|interaction|-0.20，2.21 [-3.36,2.58] 10/0/20|-0.01289，-0.00456 [-0.02559,-0.00179] 18/0/12|-2.14，5.06 [-10.92,5.67] 11/0/19|0.00151，0.00104 [-0.01316,0.01544] 8/0/8|
|N3_71-N2_71|2.70，4.09 [-2.37,7.47] 8/0/22|-0.00789，-0.00779 [-0.02934,0.01307] 18/0/12|4.04，9.63 [-10.22,17.13] 9/0/21|0.00930，-0.00157 [-0.01576,0.03945] 9/0/7|
|N3_72-N2_72|4.52，2.08 [0.30,9.18] 9/0/21|0.00178，-0.00743 [-0.01541,0.02157] 18/0/12|10.32，4.02 [-0.24,22.31] 11/0/19|0.00358，0.00157 [-0.01737,0.02556] 7/0/9|
|N3_73-N2_73|2.37，1.85 [-3.06,7.36] 14/0/16|-0.01416，-0.01316 [-0.03577,0.00706] 17/0/13|2.76，5.20 [-11.66,16.28] 14/0/16|0.01212，0.00434 [-0.01747,0.04213] 7/0/9|
|N2-B|-1.29，0.82 [-7.65,5.44] 15/0/15|-0.00816，0.00074 [-0.03393,0.01786] 15/0/15|-3.53，4.74 [-20.51,14.52] 13/0/17|0.03816，0.02160 [0.02080,0.05731] 1/0/15|
|N3-B|1.90，5.15 [-4.89,7.77] 9/0/21|-0.01492，0.00443 [-0.04251,0.00980] 14/0/16|2.18，10.15 [-17.27,18.81] 10/0/20|0.04649，0.04562 [0.03197,0.06181] 0/0/16|
|N3-C|2.95，7.70 [-4.11,8.89] 8/0/22|-0.01310，0.00191 [-0.04114,0.01136] 15/0/15|4.87，15.94 [-15.24,21.58] 9/0/21|0.03785，0.03813 [0.01807,0.05832] 2/0/14|
|best_N3-N3|-0.41，-3.28 [-6.12,5.89] 17/0/13|0.01661，0.00806 [-0.00708,0.04271] 12/0/18|1.27，-4.01 [-14.79,19.30] 17/0/13|-0.03942，-0.03769 [-0.05721,-0.02309] 13/0/3|

同数据解析 Ridge 的配对差如下。后缀只标出解析模型的正则强度，并未为 AdamW 指定等效 λ。解析头直接回归，网络对冻结连续 B 学习残差，包含不同的参数化、初始化和优化路径。

|比较|ADD|RyMAE|端点|近零MAE|
|---|---|---|---|---|
|N0-S0_2|-0.96，0.06 [-8.27,6.92] 15/0/15|-0.00351，0.00755 [-0.03418,0.02696] 14/0/16|-2.07，1.53 [-22.09,19.22] 14/0/16|0.04898，0.04121 [0.03013,0.06984] 0/0/16|
|N0-S0_3|1.12，0.52 [-2.96,5.39] 14/0/16|0.01628，0.02541 [-0.00294,0.03477] 7/0/23|4.53，7.61 [-6.88,16.01] 12/0/18|0.04019，0.02857 [0.02411,0.05806] 1/0/15|
|N0-S0_4|-2.32，-1.55 [-5.45,0.56] 22/0/8|0.00523，0.00646 [-0.00923,0.01865] 12/0/18|-3.81，-4.43 [-12.50,4.32] 18/0/12|-0.00926，-0.01165 [-0.02284,0.00447] 9/0/7|
|N1-S0_2|2.44，2.21 [-3.86,8.49] 10/0/20|0.00263，0.01277 [-0.02396,0.02733] 11/0/19|5.78，7.61 [-11.68,22.38] 9/0/21|0.05581，0.04951 [0.03583,0.08048] 0/0/16|
|N1-S0_3|4.52，2.92 [0.03,9.20] 7/0/23|0.02241，0.02091 [0.00292,0.04171] 6/0/24|12.38，10.34 [0.02,24.80] 6/0/24|0.04702，0.02681 [0.02436,0.07786] 1/0/15|
|N1-S0_4|1.07，-2.02 [-5.94,8.13] 16/0/14|0.01137，0.00888 [-0.01738,0.04117] 12/0/18|4.03，1.49 [-14.12,22.27] 14/0/16|-0.00243，-0.00633 [-0.03149,0.03138] 9/0/7|
|N2-S2_2|-2.69，-1.77 [-9.40,4.64] 17/0/13|-0.01382，-0.00808 [-0.04082,0.01326] 17/0/13|-7.28，-2.99 [-25.21,12.18] 18/0/12|0.03183，0.01385 [0.01136,0.05487] 3/0/13|
|N2-S2_3|-0.72，0.44 [-5.43,4.27] 14/0/16|0.00505，0.01204 [-0.01537,0.02543] 9/0/21|-0.66，3.30 [-13.43,12.70] 12/0/18|0.03621，0.03418 [0.02233,0.05132] 1/0/15|
|N2-S2_4|-0.77，-0.59 [-2.55,0.98] 21/0/9|0.01170，0.01276 [0.00283,0.02007] 8/0/22|-0.04，-0.56 [-5.00,4.83] 16/0/14|0.00703，0.00957 [-0.00281,0.01602] 3/0/13|
|N3-S2_2|0.50，3.29 [-6.36,6.68] 13/0/17|-0.02057，-0.00807 [-0.04878,0.00470] 17/0/13|-1.57，3.07 [-21.07,15.80] 14/0/16|0.04017，0.03918 [0.02258,0.05829] 2/0/14|
|N3-S2_3|2.47，5.76 [-2.81,6.93] 6/0/24|-0.00171，0.01351 [-0.02449,0.01777] 12/0/18|5.05，16.04 [-10.46,17.85] 7/0/23|0.04454，0.03505 [0.02918,0.06363] 0/0/16|
|N3-S2_4|2.43，2.75 [-2.19,6.73] 10/0/20|0.00494，0.00694 [-0.01415,0.02335] 12/0/18|5.67，8.39 [-6.59,17.12] 11/0/19|0.01537，0.00736 [-0.00679,0.03996] 6/0/10|

初始化稳定性。每格为三次初始化的样本标准差 / 最差值，增益列报标准差 / 最小值。

|组|G增益|RyMAE|ADD|端点|近零MAE|
|---|---|---|---|---|---|
|N0|0.03759/0.60460|0.00302/0.11776|1.11/60.38|1.87/101.44|0.00897/0.08600|
|N1|0.01367/0.85820|0.01015/0.13179|3.43/65.48|8.43/113.70|0.00444/0.08962|
|N2|0.02445/0.50292|0.00453/0.11387|0.19/58.20|1.03/96.33|0.00963/0.07150|
|N3|0.02161/0.66719|0.00891/0.11385|1.33/62.72|4.52/106.65|0.00883/0.07942|

主比较 N3−N2 的五档 ADD 均值差 +3.20 µm，三个初始化方向一致，区间跨零，未见定位收益。最差初始化 72 的 N3 为 62.72 µm。L 来源差 −1.80 [−8.64,4.40]，历史差 +3.40 [−1.65,7.95]。N3 的五档均值也未超过同数据三档 S2。N2 相对 S2_3 略低 .72 µm，但近零误差更大，且 L 来源从 60.79 升到 67.87 µm。没有稳定超过解析 Ridge 的证据。

五档抓持点 X MAE 固定 37.48 µm。N2→N3 的力臂 MAE 降低 4.67 µm，同时与抓持点误差的抵消量减少 10.03 [4.54,15.22] µm，故原点 X MAE 增加 5.36 µm。该恒等分解只针对原点 X。+1 mm 档过冲由每次 22/23/24 帧变成 26/25/26 帧，三次条件均值从 96.21 增至 124.53 µm。近零 N3 比原 B 高 .04649° [.03197,.06181]，16 个基础 seed 全部恶化。近零保持先验为 .04269°。

### 多轴串扰与冻结表征

逐帧复用八组合与给定实际抓持点 X 的条件 32 子集，四个重合状态严格核对。带符号误差为非 Ry 总偏置 + 有效响应误差 + 观测减完整 GT 渲染的差。保留纯 X 项并以精确 Shapley 分配其余五轴。各项绝对均值不直接相加。Z、Rx、Rz 是有符号误差 Shapley 值的绝对均值。Rx×Rz 为条件 X 下两轴的纯二阶差额绝对均值。

|组|非Ry偏置|有效响应幅度|有效响应误差|Z|Rx|Rz|Rx×Rz|观测差|
|---|---|---|---|---|---|---|---|---|
|A|0.00000|0.00000|0.13512|0.00000|0.00000|0.00000|0.00000|0.00000|
|B|0.02909|0.00711|0.12861|0.00966|0.00998|0.00907|0.01806|0.00047|
|C|0.03709|0.00838|0.12709|0.00900|0.01852|0.01337|0.02316|0.00043|
|D|0.09741|0.04906|0.08856|0.05573|0.04031|0.03006|0.06776|0.00324|
|E|0.14026|0.05995|0.07787|0.04037|0.07807|0.06449|0.15339|0.00289|
|L3|0.05344|0.02455|0.11202|0.02979|0.02046|0.01983|0.04084|0.00147|
|S0_2|0.02705|0.00864|0.12719|0.00925|0.00991|0.00880|0.01895|0.00056|
|S0_3|0.06100|0.03039|0.10598|0.03163|0.01803|0.02323|0.04387|0.00205|
|S0_4|0.11690|0.06317|0.07769|0.06916|0.03169|0.03896|0.07443|0.00427|
|S2_2|0.01822|0.00512|0.13045|0.00522|0.00524|0.00477|0.00958|0.00032|
|S2_3|0.04050|0.01958|0.11635|0.01971|0.01078|0.01438|0.02627|0.00130|
|S2_4|0.08673|0.04854|0.08896|0.05126|0.02337|0.02924|0.05398|0.00322|
|N0|0.09181|0.06095|0.07971|0.06198|0.03199|0.03148|0.05651|0.00352|
|N1|0.10594|0.05893|0.08006|0.06306|0.05835|0.05361|0.10305|0.00281|
|N2|0.07823|0.04890|0.08871|0.05179|0.02443|0.02471|0.04698|0.00284|
|N3|0.08718|0.05982|0.07823|0.05882|0.03877|0.03833|0.06834|0.00274|
|best_N0|0.03946|0.01249|0.12327|0.01688|0.01498|0.01297|0.02341|0.00081|
|best_N1|0.04035|0.01250|0.12323|0.01473|0.01892|0.01538|0.02923|0.00069|
|best_N2|0.04384|0.02340|0.11260|0.02448|0.01485|0.01447|0.02747|0.00130|
|best_N3|0.02719|0.01079|0.12480|0.01239|0.01127|0.00920|0.01755|0.00062|

同样的背景一致性监督下，N3 相对 N2 使完整扰动中的响应误差降低 .01048° [−.01799,−.00443]。但非 Ry 偏置增加 .00895° [−.00978,.02607]。Rx、Rz 干扰分别增加 .01434°、.01362°，Rx×Rz 增加 .02136° [.01060,.03414]。Z 干扰增加 .00703° [−.00345,.01811]。稠密纯 X 上虚假旋转减小不代表联合扰动已解耦。

只改变背景损失，N2−N0、N3−N1 分别把非 Ry 偏置压低 .01358° 和 .01877°，也压低 G 网格增益。N2 的实际响应变弱，N3 对 N1 的有效响应幅度却基本保持（.05893→.05982°），Rx×Rz 减少 .03471° [−.05301,−.02059]。背景监督在 SiLU 上有选择性收益，仍未消除取舍。

每格为 G 增益 / 非 Ry 偏置 / 五档 Ry MAE / ADD / 端点。各套的固定五轴来自各自的 B，跨 Encoder 六维差异包含五轴差异。

|模型|current|random71|random72|random73|
|---|---|---|---|---|
|B|0.0795/0.0291/0.1186/59.29/99.25|0.0775/0.0316/0.1180/57.04/102.94|0.0674/0.0218/0.1249/55.79/104.00|0.1160/0.0248/0.1217/56.51/100.71|
|C|0.0783/0.0371/0.1167/58.24/96.56|0.0881/0.0329/0.1173/56.23/101.23|0.0781/0.0222/0.1224/55.18/102.36|0.1108/0.0267/0.1226/55.89/99.45|
|S0_2|0.1064/0.0271/0.1180/60.43/101.65|0.1139/0.0377/0.1185/57.84/104.37|0.1053/0.0193/0.1242/56.24/104.53|0.1818/0.0202/0.1181/56.36/99.08|
|S0_3|0.3578/0.0610/0.0983/58.36/95.06|0.3987/0.0628/0.1040/55.82/98.42|0.3961/0.0513/0.1149/55.99/102.69|0.5501/0.0509/0.1022/53.89/91.81|
|S0_4|0.7158/0.1169/0.1093/61.80/103.40|0.7720/0.1059/0.1082/57.16/101.05|0.7795/0.1062/0.1270/61.68/116.29|0.8590/0.0864/0.1075/56.93/99.61|
|S2_2|0.0634/0.0182/0.1242/60.69/103.00|0.0685/0.0245/0.1236/57.89/105.25|0.0624/0.0118/0.1286/56.66/105.97|0.1082/0.0130/0.1246/57.38/102.33|
|S2_3|0.2326/0.0405/0.1054/58.72/96.38|0.2651/0.0422/0.1077/56.08/99.36|0.2592/0.0334/0.1193/55.91/103.39|0.3853/0.0362/0.1080/54.74/94.45|
|S2_4|0.5466/0.0867/0.0987/58.76/95.77|0.6114/0.0834/0.1030/55.60/97.19|0.6190/0.0805/0.1164/58.15/106.97|0.7195/0.0704/0.1036/55.71/96.10|
|N0|0.6455/0.0918/0.1145/59.48/99.58|0.6980/0.0877/0.1152/57.16/102.50|0.6674/0.1049/0.1335/59.32/112.10|0.7782/0.0782/0.1134/55.12/96.75|
|N1|0.8674/0.1059/0.1207/62.88/107.43|0.7534/0.1138/0.1377/61.23/114.19|0.7712/0.1019/0.1306/60.31/113.78|0.8151/0.0900/0.1187/56.96/100.95|
|N2|0.5300/0.0782/0.1104/58.00/95.72|0.5564/0.0758/0.1084/55.86/98.75|0.5300/0.0804/0.1277/56.93/106.45|0.6409/0.0691/0.1134/54.98/95.86|
|N3|0.6916/0.0872/0.1037/61.19/101.43|0.6636/0.0964/0.1274/59.23/108.81|0.6468/0.0904/0.1274/58.59/110.20|0.7269/0.0765/0.1126/55.15/96.96|

N3 下 current 的五档 Ry MAE 低于三套随机 Encoder，完整 ADD 却高于三者。random73 的 G 增益也高于 current，L 来源 ADD 更低。训练表征没有稳定的整体优势。四套的 N3 相对 N2 都提高 G 增益，五档 ADD 均值都增大。没有按这些结果重新选择 Encoder。

### 锁定动态 D 与控制反事实

只对 current 在 L 来源 87 条轨迹、22,185 个动作前观测复合已锁定的五折折外历史 D。对第 120 轮各初始化逐帧单独计算。复用同帧本体、参考和上一实发命令。保持与加动态两种模式下估计均同时作用于冻结 18D Actor 和 Plug→TCP 力臂。命令只离线计算，无动作执行、历史写回或闭环成功率结论。

首条回放初次改变 Actor 批次排列时，B 的一个 TCP 平移偏差与历史相差 .00002736 µm，触发原 .00001 µm 检查，未写入任何轨迹结果。保留原阈值，用旧零增量 A 恢复历史批次前缀 A/B/C。第一条 B、C、S2_4 的位姿、Actor 输入偏差、TCP 平移偏差和 ADD 与上节逐帧一致。87 条轨迹全部完成。B、C 和六组配对 Ridge 的各档与合并结果，保持和加动态两种模式下的 ADD、端点、旋转、Actor 输入、Plug 平移、TCP 平移与旋转及 TCP 抖动均通过历史容差检查。

表中 Actor 为相对同帧 GT 的归一化输入 L2，命令偏差和相邻命令抖动各为平移 µm / 旋转微度。抖动首帧不计。

|hold|ADD|端点|测地角|Actor|Plug偏差|TCP偏差|Plug抖动|TCP抖动|
|---|---|---|---|---|---|---|---|---|
|B|97.78|191.10|0.30866|1.79346|1.8853/526.13|1.7200/526.13|1.8580/105.15|1.8532/105.15|
|C|96.08|186.66|0.30534|1.76306|1.8450/520.90|1.6846/520.90|1.8578/105.12|1.8530/105.12|
|S0_2|97.80|190.46|0.30402|1.77830|1.8669/522.39|1.6995/522.39|1.8579/105.13|1.8531/105.13|
|S0_3|99.43|193.86|0.30253|1.79032|1.8711/524.36|1.7013/524.36|1.8577/105.11|1.8529/105.11|
|S0_4|111.35|223.93|0.33828|2.03204|2.0544/563.52|1.8671/563.52|1.8579/105.10|1.8530/105.10|
|S2_2|98.23|191.97|0.30777|1.79605|1.8872/526.03|1.7195/526.03|1.8580/105.15|1.8532/105.15|
|S2_3|98.42|191.62|0.30192|1.77838|1.8692/522.81|1.7011/522.81|1.8578/105.12|1.8530/105.12|
|S2_4|106.68|212.44|0.32387|1.93727|1.9972/548.75|1.8161/548.75|1.8580/105.13|1.8532/105.13|
|N0|108.63|218.96|0.33864|2.01225|2.0737/566.03|1.8923/566.03|1.8586/105.20|1.8537/105.20|
|N1|99.86|194.59|0.30346|1.79580|1.8503/523.15|1.6796/523.15|1.8577/105.08|1.8529/105.08|
|N2|106.63|214.02|0.33387|1.97486|2.0531/559.69|1.8758/559.69|1.8586/105.21|1.8537/105.21|
|N3|101.44|198.21|0.30507|1.81882|1.9106/529.15|1.7379/529.15|1.8581/105.14|1.8533/105.14|
|N0_71|107.70|216.36|0.33438|1.98784|2.0611/562.81|1.8807/562.81|1.8586/105.21|1.8537/105.21|
|N0_72|109.09|219.58|0.33650|2.00858|2.0600/562.75|1.8751/562.75|1.8584/105.19|1.8536/105.19|
|N0_73|109.09|220.94|0.34504|2.04032|2.0999/572.54|1.9211/572.54|1.8586/105.21|1.8538/105.21|
|N1_71|100.19|195.26|0.30427|1.80188|1.8553/522.99|1.6820/522.99|1.8580/105.10|1.8531/105.10|
|N1_72|98.65|192.46|0.30504|1.78864|1.8707/524.76|1.7065/524.76|1.8579/105.11|1.8531/105.11|
|N1_73|100.72|196.06|0.30108|1.79688|1.8248/521.69|1.6505/521.69|1.8574/105.03|1.8526/105.03|
|N2_71|104.20|207.74|0.32689|1.92467|2.0091/551.43|1.8371/551.43|1.8585/105.20|1.8536/105.20|
|N2_72|107.86|216.78|0.33518|1.99140|2.0590/559.85|1.8771/559.85|1.8585/105.20|1.8536/105.20|
|N2_73|107.83|217.52|0.33953|2.00851|2.0913/567.78|1.9132/567.78|1.8588/105.24|1.8539/105.24|
|N3_71|100.64|195.23|0.29777|1.78525|1.8662/522.48|1.6917/522.48|1.8580/105.13|1.8532/105.13|
|N3_72|102.05|200.26|0.30956|1.83879|1.8984/530.47|1.7244/530.47|1.8578/105.09|1.8530/105.09|
|N3_73|101.64|199.15|0.30789|1.83242|1.9672/534.48|1.7976/534.48|1.8585/105.19|1.8536/105.19|

|dynamic|ADD|端点|测地角|Actor|Plug偏差|TCP偏差|Plug抖动|TCP抖动|
|---|---|---|---|---|---|---|---|---|
|B|71.73|127.51|0.18923|1.15794|1.0712/328.42|0.9717/328.42|1.8828/144.74|1.8700/144.74|
|C|70.19|123.65|0.18726|1.13380|1.0391/325.41|0.9435/325.41|1.8824/144.67|1.8697/144.67|
|S0_2|72.51|128.81|0.18611|1.15665|1.0685/328.32|0.9668/328.32|1.8826/144.70|1.8699/144.70|
|S0_3|72.55|127.93|0.17856|1.13378|1.0583/322.39|0.9469/322.39|1.8821/144.61|1.8694/144.61|
|S0_4|84.43|158.27|0.21342|1.37582|1.2755/362.83|1.1327/362.83|1.8819/144.44|1.8693/144.44|
|S2_2|72.89|130.21|0.19029|1.17489|1.0857/331.75|0.9846/331.75|1.8828/144.74|1.8701/144.74|
|S2_3|71.86|126.45|0.17894|1.12654|1.0523/321.67|0.9461/321.67|1.8824/144.67|1.8697/144.67|
|S2_4|78.76|143.54|0.19485|1.25404|1.1842/341.89|1.0536/341.89|1.8823/144.57|1.8696/144.57|
|N0|79.39|146.34|0.20471|1.29467|1.2202/350.60|1.0918/350.60|1.8831/144.72|1.8704/144.72|
|N1|74.25|131.50|0.18317|1.16416|1.0499/328.20|0.9362/328.20|1.8823/144.57|1.8696/144.57|
|N2|76.38|138.53|0.19663|1.23432|1.1747/339.19|1.0518/339.19|1.8833/144.76|1.8705/144.76|
|N3|73.84|129.51|0.17491|1.13233|1.0698/319.50|0.9511/319.50|1.8829/144.72|1.8701/144.72|
|N0_71|78.59|144.03|0.20026|1.27114|1.2011/346.24|1.0734/346.24|1.8833/144.74|1.8706/144.74|
|N0_72|80.86|149.58|0.20476|1.30982|1.2274/351.50|1.0953/351.50|1.8829/144.68|1.8702/144.68|
|N0_73|78.72|145.41|0.20912|1.30305|1.2323/354.05|1.1067/354.05|1.8831/144.73|1.8704/144.73|
|N1_71|75.93|135.07|0.18743|1.19268|1.0612/333.73|0.9506/333.73|1.8827/144.59|1.8699/144.59|
|N1_72|70.54|123.28|0.17827|1.11042|1.0295/318.06|0.9185/318.06|1.8827/144.65|1.8699/144.65|
|N1_73|76.29|136.14|0.18382|1.18937|1.0592/332.81|0.9395/332.81|1.8816/144.49|1.8689/144.49|
|N2_71|73.58|131.44|0.18950|1.17985|1.1242/329.70|1.0062/329.70|1.8832/144.75|1.8705/144.75|
|N2_72|78.52|143.58|0.19968|1.26682|1.1970/343.36|1.0692/343.36|1.8830/144.71|1.8702/144.71|
|N2_73|77.05|140.58|0.20072|1.25629|1.2029/344.52|1.0800/344.52|1.8836/144.83|1.8708/144.83|
|N3_71|74.10|129.09|0.16941|1.11531|1.0461/315.26|0.9272/315.26|1.8828/144.71|1.8701/144.71|
|N3_72|74.78|132.78|0.18335|1.17063|1.0737/326.85|0.9513/326.85|1.8823/144.60|1.8696/144.60|
|N3_73|72.65|126.66|0.17196|1.11104|1.0896/316.38|0.9747/316.38|1.8835/144.84|1.8707/144.84|

|加动态D|ADD|端点|TCP平移|
|---|---|---|---|
|N1-N0|-5.13，-3.41 [-11.26,0.56] 19/0/11|-14.85，-9.25 [-31.12,0.22] 21/0/9|-0.1556，-0.0910 [-0.2496,-0.0732] 23/0/7|
|N3-N2|-2.54，0.99 [-8.11,2.36] 12/0/18|-9.02，3.33 [-24.00,4.08] 12/0/18|-0.1008，-0.0151 [-0.1855,-0.0300] 16/0/14|
|N2-N0|-3.01，-2.41 [-4.19,-1.90] 26/0/4|-7.81，-6.93 [-10.91,-4.86] 26/0/4|-0.0400，-0.0371 [-0.0597,-0.0209] 23/0/7|
|N3-N1|-0.41，1.51 [-2.88,1.90] 13/0/17|-1.99，3.04 [-8.56,4.28] 12/0/18|0.0149，0.0251 [-0.0107,0.0388] 11/0/19|
|interaction|2.59，5.04 [0.01,5.00] 9/0/21|5.82，12.24 [-1.02,12.20] 9/0/21|0.0548，0.0846 [0.0235,0.0851] 7/0/23|
|N3-B|2.11，5.34 [-3.58,6.97] 8/0/22|2.00，12.57 [-12.96,14.82] 10/0/20|-0.0206，0.0138 [-0.1178,0.0509] 14/0/16|
|N3-C|3.66，6.97 [-2.56,8.80] 8/0/22|5.86，19.25 [-10.60,19.38] 8/0/22|0.0076，0.0662 [-0.1027,0.0855] 10/0/20|
|N2-B|4.66，3.18 [-2.36,11.76] 11/0/19|11.03，7.55 [-7.70,30.20] 11/0/19|0.0801，0.0608 [-0.0233,0.1816] 10/0/20|

N3 相比 N2，加动态后 TCP 平移命令偏差减少 .10076 µm，95% 区间 [−.18553,−.02995]。Actor 输入偏差差值 −.102 [−.228,.008]。全程 ADD 仅 12/30 个基础 seed 改善，均值差 −2.54 µm，中位数差 +.99 µm。相对原 B，N3 的旋转测地角均值从 .18923° 降到 .17491°，但 ADD 和端点均值分别多 2.11 和 2.00 µm，TCP 偏差及抖动差的区间均包含零。不能推断实际控制成功率提高。

### 成本、限制和复现

48 个最终头文件合计 19,785,108 字节，单个约 .412 MB，含尺度与训练元数据。单头纯参数 409,728 字节。另保存各自验证最优轮副本。逐头时间含每轮评估、日志计算及中断续跑临时保存，合计 95.88 s。训练阶段墙钟约 100 s。峰值按 PyTorch CUDA allocated 计，含驻留数据和验证计算，不是纯参数量，也不包括先前单独准备特征时的峰值。

current 同一 L 来源首帧，首次、预热 5 次、稳定 50 次。CPU 计先验渲染（含合法性）与双路冻结编码，CUDA 计特征传输、B 双精度读出、FP32 分支及返回同步。各头共用同帧 F 和 B，新增分支逐一串行计时。下表为稳定均值，不含在线控制、刚体恢复和后续合法性检查。

|组|训练秒|峰值MB|CAD毫秒|编码毫秒|B毫秒|残差毫秒|读出合计毫秒|
|---|---|---|---|---|---|---|---|
|N0|1.914|1200.916|38.5268|5.8712|0.1970|0.1132|0.3103|
|N1|1.958|1226.336|38.5268|5.8712|0.1970|0.0911|0.2881|
|N2|2.029|1200.916|38.5268|5.8712|0.1970|0.0774|0.2744|
|N3|2.109|1228.796|38.5268|5.8712|0.1970|0.0851|0.2821|

首次计时共用进程，先执行的头负担 CUDA 初始化开销，不能用冷启动列比较架构。Kit 记录 CPU 为 powersave，绝对时延仅适用于该机本次环境。

结论是 SiLU 相对于同参数化 Identity 对旋转响应有独立贡献，背景一致性也能抑制部分串扰。但两者组合在固定末轮存在过拟合，未同时突破近零、交互、正向过冲和六维几何误差的限制。按验证选轮可降低部分误修正，同时丢失大部分响应。现有证据不足以扩展到全六轴或替换工作模型。保留绝对监督和背景一致性对照，继续区分真实响应、近零偏置和误差抵消。

归档在远端 `~/.cache/pose_while_inserting/joint-ppo/tactile-near-hole-frozen-perception-v1/grasp-initial-ry-neural-decoder-v1/`。直接读 manifest.json、orders.npy、locked.json、reproduction.csv、epochs.csv、summary.csv、stability.csv、cost.csv、training.csv 和各阶段的 `*_units.csv`、`*_pairs.csv`、`*_ci.csv`。后缀 _71/_72/_73 是训练初始化，N0–N3 无后缀为单元内等权平均。lower/tie/higher 为差小于零/等于零/大于零的单位数。small_ry.csv 为近零逐项结果。runs/ 保存头与日志，frames/、motion/ 和 grid/ 为独立计算结果。learning.png、sensitivity.png、tradeoff.png 为优化曲线、梯度图与多轴取舍。加载新头仍需要上节的冻结特征路径及连续 B 系数。

下列顺序仅供新目录复现。在已有 pose2insert 环境和仓库根目录执行。plan 要求新目录且只用归档的验证特征复核，train 拟合新头，后续阶段均写归档。每个 Kit 阶段还须检查 COMPLETE。本次在锁定全部模型后并行处理独立的评价工作，L 来源首帧齐备后开始 motion。已有归档无需重跑。没有更新原 Encoder、PoseDecoder、H5、连续 B、动态 D、Actor、Critic 或工作权重。未启动物理步进、PPO、Touch2Trace 或修改在线推理。

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
f=scripts/grasp_initial_ry_neural.py
for stage in plan train grid synthetic learning; do
    python -u "$f" "$stage" || exit 1
done
for shard in 0 1 2 3; do
    python -u "$f" frames --shard "$shard" || exit 1
done
for stage in physical_stats motion motion_stats report cost; do
    python -u "$f" "$stage" || exit 1
done
```

## 位姿与插入重新整合（joint-pose-insertion-reintegration-v1）

2026-12-16，从 `e2a0519` 接续。论文主线回到显式手内位姿连接感知与控制。目标同时包含准确六维定位和实际插入成功。本轮在 4090 D 上做独立分支的可微模块整合、梯度连通性检查和冻结物理闭环。按用户后续最小验证要求缩减，原计划 8 个基础 seed、96 次尝试未启动。查重后预锁 **1 个新基础 seed 1976000、3 种偏移、4 个方案，合计 12 次**。不补样，不重试，不从历史失败中选例。未授权正式训练。下文“物理”指真实步进 Isaac Sim，未验证硬件。

### 继承的训练能力与模型来源

- 单环境阶段已有联合更新和独立价值函数。IndustReal 分支 `5841005` 引入 SDF/SAPU 奖励，Nominal `fef79ae` 热启动四个网络。物理奖励的 1,000 个点与辅助 SDF 和 Critic 共用的 64 个有序查询点独立。并行物理环境、因果缓存、最长 8 步 TBPTT、GAE、tanh 高斯、PPO 比例裁剪、KL 停更、分开的更新日程、整批与首批概率检查已有实现。
- 18D 输入源于 `e624298`。严格 Bridge 的 oracle-bridge-task-relative18-v1 第 10 轮及其 budget50 续训第 30 轮、触觉 Bridge 累计第 35 轮、原孔口联合累计第 58 轮都未作为本轮权重。第 58 轮的 GT 与预测各 0/4，均滑移。旧脚本 `scripts/train_inserted_joint.sh` 默认从 Bridge 继承，未运行。近期冻结感知适应的 40 轮分支也未加载。
- 统一加载 `$J/oracle-near-hole-inserted-from-zero-v1/round_30.pt`（`5cd4757`）。原 Actor、Critic 从零训练，原感知冻结，训练时 privileged_actor 为真。校验 `task_checkpoint.validate_round`、冻结适应 manifest 及原 H5 先验。评估显式传入 predicted，关闭 oracle_control。Actor 输入仅包含同帧装配误差、控制参考误差和上一实发 TCP 命令，各 6 维。同一个接受位姿用于装配误差和 Plug→TCP 力臂，不拼接 Memory。Critic 保留原特权路径。
- 保留 `first_frame_pose.Encoder`、`sequence_pose.memory_at`、`joint_ppo.collect`、`plug_action.plug_to_tcp` 和 `ppo_env`。只在显式 memory 模式下调用新的在线回调。原候选检索、PoseDecoder、H5、工作权重和默认部署均保持。新代码见 [memory_pose.py](source/pose_while_inserting/pose_while_inserting/memory_pose.py)、[joint_reintegration.py](scripts/joint_reintegration.py) 和 [绘图入口](scripts/joint_reintegration_plots.py)。

### 前向、回放与数值路径

A 为 `2f9a4fc` 的 H5，仅首帧修正 CAD 原点 X，后续保持。B 为 `08283b3` 的连续监督 `locked.npz[current_B_fixed]` 首帧六维保持。C、D 在 B 上分别复用 `20beef8` 的单帧和 30 帧原生历史动态读出。没有使用任何独立 Ry 变体。所有方案均有同一 217 抓持标定先验。B 保持期间也更新两条历史并复检几何。C 只使用当前帧 Memory 与首帧锚点。D 的观测和渲染各用一个独立缓存，仅访问本回合过去和当前的真实信息，每次 reset 新建。三者每帧用实际左右关节、开度、本体、参考深度和 valid 条件重渲染固定先验。保持与动态方案对接受位姿都在实际传感器条件下复检。无阈值放大、补偿、重定位、GT 回退或按定位误差控制。

1. 两支参数共享。21D low 包括关节、Fixture 下 TCP、开度和上一条实发动作。取融合后的 396×128 空间 token，移除最后的机器人 token。首帧 B 按原 CPU 路径用 functional_call 读取同一套参数，复制操作保留反传。动态部分沿用 CUDA。差分先按 FP32 计算，再以 FP64 无偏置 Linear 读取。旧矩阵 50,688×6 转置为 6×50,688，已含训练尺度。各头 304,128 个系数。没有随机重初始化或拟合。
2. 令 Zₜ=M观测,ₜ−M渲染,ₜ。B 读首帧差分，C/D 读各自 Zₜ−Z₀，首帧动态量严格为零。历史验证只用各轨迹所属测试折。新闭环分别取五份 C 和五份 D 的有效 coef_blocks 等权均值。线性性给出 F mean(Wᵢ)=mean(F Wᵢ)，不平均旋转矩阵或位姿，不按测试结果挑折。
3. 抓持点 r=(0,0,.0395) m。头输出平移 µm、旋转度，进入刚体计算前转米、弧度。R=Exp(ω)R₀，p=p₀+Δg−(R−R₀)r。首次基准为先验，动态基准始终为预测首帧，无逐帧累计。几何恢复使用可微四元数，控制和辅助损失使用 FP32 米制 xyz 与 wxyz。固定 CAD 光线投射不求导。

![D 的前向和诊断反传](assets/joint-pose-insertion-reintegration-v1/architecture.png)

### 缩减后的复现范围

按 30 个基础 seed 重汇总原连续 B 的 physical.csv（五档 144 帧）及 motion.csv（L 来源 87 条轨迹、22,185 个动作前状态）。首帧 ADD 59.28931 µm，实体插入端 99.25463 µm，SO(3) 0.14148°。B 加折外 D 全程 ADD 71.72789 µm，实体端点 127.50768 µm，TCP 平移命令偏差 .97170 µm。**以上均为旧表复算。** 未对全部历史图像重新渲染、编码和调用 Actor。

新实现独立检查五档各一帧（1974000）和五折各一条 L 轨迹（0/−1/+1/0/−1 mm，1975000/01/04/05/07）。每条检查 t=0、7、29、30、首次非零合力和首次 inserted 动作后的观测、254，共 35 个时刻。核对上下文原图、low、上一实发动作、reset、当前重渲染 RGB、历史批次特征、折外输出和精确刚体恢复。再对 D 核对原归档的 18D 输入、确定性 Plug 动作、TCP 命令、ADD 与端点。两帧流式检查确认 B/C/D 首帧位姿相同。相同 RGB 时差分和更新为零。

首帧六维坐标最大数值差 8.09×10⁻¹²。历史 CUDA 分批路径的 70 个 C/D 特征逐元素一致，折外六轴最大数值差 1.32×10⁻¹³。平均系数和平均输出差不超过 1.14×10⁻¹³。原生逐帧与历史批处理的空间差分最大差 2.86×10⁻⁶，平移分量最大差 .0138 µm，旋转分量最大差 .000601°，恢复原点单轴最大差 .4052 µm。原精度检查保留。

### 反向路径

五条 L 轨迹各取首帧、短历史、完整窗口、接触后和插入后五个时刻。独立副本重建以对应时刻结束的至多 8 步片段，在每个片段内按当前参数重算首帧及 Z₀。每次只对末端观测的损失求导。窗口外的中间状态不连图，首帧是直接计算依赖，长轨迹后段仍向首帧头和共享 Encoder 反传。t=0 动态头输入为零，应有零梯度。静态渲染可缓存；学习分支使用 PyTorch，不能直接把 NumPy、SciPy 或旧无梯度前缀的 pose 作为训练锚点。

复用 joint_ppo.ppo_loss、Actor.logprob、first_frame_training.terms、FixtureSDF.pose_loss 和独立价值函数。原归档来自确定性 H5，没有新策略的真实随机行为和优势。按预测位姿对应的高斯分布独立抽取未压缩动作（seed 20261216），旧概率固定，诊断优势取 +1，保留 tanh 雅可比，不使用映射后的 TCP 动作。重复计算最大 |Δlog p| 为零。这仅检查连通性，未验证真实 rollout 的概率重放或更新。Critic 用即时奖励作诊断目标检查梯度隔离，不是价值拟合。

Frozen 冻结感知，Stop 在策略输入处 detach 并保留几何梯度，Joint 全连通。375 条时刻、模式、模块记录均符合预期，无非有限值或意外断梯度。Pose 为米制 CAD 原点 Huber 加 2,000 倍四元数旋转损失，SDF 列含 .5 权重。辅助尺度与 Critic 距离尺度分开。以下是 Joint 的参数梯度 L2 范数均值，平移和旋转列为各自原始损失。余弦仅统计两个方向均非零的时刻。负余弦表示局部冲突。

|模块|PPO|平移|旋转|Pose|SDF|Value|PPO×Pose均值(负向)|PPO×SDF均值(负向)|
|---|---|---|---|---|---|---|---|---|
|encoder|0.48145|0.22493|0.00015925|0.48016|0.055809|0|-0.0143 (15/25)|+0.0001 (14/25)|
|initial|0.019765|0.004195|3.9686e-06|0.010903|0.00083584|0|-0.0951 (14/25)|-0.0438 (12/25)|
|dynamic|0.002289|0.00088783|8.3579e-07|0.0024239|0.00024386|0|-0.0213 (10/20)|+0.0607 (7/20)|
|actor|433.44|0|0|0|0|0|—|—|
|critic|0|0|0|0|0|215.2|—|—|

存在局部反向梯度，平均余弦接近零。符号依赖抽取的策略样本及人为固定的优势方向。25 个时刻仅来自 5 条旧轨迹，不能推出正式 PPO 中存在系统性梯度冲突。

![分模块梯度范数和分阶段余弦](assets/joint-pose-insertion-reintegration-v1/gradients.png)

### 新 seed 冻结物理结果

顺序为 0、−1、+1 mm，各档 A→B→C→D。在闭合前修改原 X 放置点，保留随机流、抓取、重力、原孔口合法未插入交接、PGS、OSC、动作尺度、载荷、滑移与碰撞保护。单进程顺序执行，每次 reset 前独占建立目录。没有试跑 seed，未修改奖励或成功判据。安全到第 255 个动作最后子步仍 inserted 才计成功。首次 inserted 单列，GT 仅参与评价、Critic、监督和原有物理规则。

按回合先平均动作前已接受的预测，再等权平均可用偏移。配对差仅取共同有值的偏移，成功差以全部尝试为分母。独立基础 seed 数为 1，不做跨 seed 区间或显著性结论。末动作后观测不计定位，手内滑移另含终观测。距离为 µm，角度为度。完整 CAD ADD 使用 16,384 个同序点，动态 ADD 比较各点相对自身首帧的位移向量。端点为实体插入端中心。

|组|尝试成功|合法后成功|动作数|首帧ADD|全程ADD|动态ADD|端点|SO(3)|非法定位|非法渲染|
|---|---|---|---|---|---|---|---|---|---|---|
|A|3/3|3/3|765|190.37|171.66|81.29|222.78|0.25259|0|0|
|B|3/3|3/3|765|78.35|82.08|82.63|175.64|0.26010|0|0|
|C|3/3|3/3|765|78.35|61.49|33.08|137.12|0.19349|0|0|
|D|3/3|3/3|765|78.35|59.25|39.45|132.08|0.18568|0|0|

|组|CAD原点XYZ|抓持点XYZ|Rx/Ry/Rz|接触前/后ADD|接触前/后动态ADD|预测/GT相邻ADD|相邻角变化|相邻误差变化|
|---|---|---|---|---|---|---|---|---|
|A|167.50/91.80/75.08|123.40/11.62/74.30|0.11672/0.18164/0.08606|190.96/162.93|3.75/114.79|0.00/6.64|0.00000|6.64|
|B|125.25/106.88/18.61|15.93/13.53/18.57|0.13547/0.17928/0.08983|80.65/84.05|13.39/121.52|0.00/5.17|0.00000|5.17|
|C|101.01/84.15/3.31|14.50/7.01/3.54|0.11135/0.13486/0.05736|74.23/54.41|7.84/46.37|9.89/6.23|0.03740|7.95|
|D|88.46/87.18/3.19|13.88/6.98/3.36|0.11581/0.11754/0.05447|77.27/50.83|4.89/55.58|10.84/7.04|0.04092|8.25|

接触以第一次出现非零 Plug–Socket 合力的动作划分，执行该动作之后得到的观测开始归入接触后。相邻 ADD 包含真实运动，另报相邻误差向量的 CAD 平均变化。首帧保持必然没有预测抖动。

![四组定位与末帧插入](assets/joint-pose-insertion-reintegration-v1/comparison.png)

终态距离单位 mm，姿态单位度。深度取末动作实体前导边缘最小深度。峰值为动作内物理子步峰值再取全回合最大值。手内相对运动取动作边界与交接之差的最大值，不能替代更密的子步保护。TCP 变化为相邻实发命令平移向量与旋转向量变化的平均范数（µm / 度）。

|偏移|组|结果|首次inserted|深度|终态平移/旋转|合力峰值N|法向和峰值N|手内抓持点/转角|TCP变化|首帧ADD|全程ADD|动态ADD|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|zero|A|success|161|24.943|0.6908/1.1330|0.228|0.178|0.0570/0.5789|1.8517/0.0001|125.77|116.32|80.40|
|zero|B|success|159|24.999|0.6420/1.1790|0.359|0.352|0.0602/0.7192|1.8560/0.0001|85.11|83.86|85.82|
|zero|C|success|161|25.046|0.6337/1.2918|0.385|0.298|0.0718/0.6554|1.8660/0.0002|85.11|64.94|49.90|
|zero|D|success|160|25.012|0.6646/1.2589|0.306|0.278|0.0633/0.5266|1.8608/0.0001|85.11|58.74|60.32|
|minus|A|success|161|24.962|0.6778/1.0704|0.284|0.230|0.0594/0.5479|1.8525/0.0001|121.54|116.60|73.87|
|minus|B|success|160|25.006|0.6162/1.0665|0.327|0.288|0.0652/0.6428|1.8523/0.0001|62.66|77.84|75.48|
|minus|C|success|160|25.073|0.6169/0.9754|0.326|0.328|0.0642/0.5005|1.8639/0.0001|62.66|54.76|16.10|
|minus|D|success|161|25.050|0.6304/1.2061|0.290|0.226|0.0661/0.5569|1.8660/0.0002|62.66|56.57|22.48|
|plus|A|success|161|25.026|0.5739/1.1595|0.339|0.275|0.0623/0.8752|1.8605/0.0001|323.79|282.07|89.58|
|plus|B|success|160|24.996|0.6502/1.2259|0.335|0.308|0.0706/0.6261|1.8524/0.0001|87.28|84.54|86.60|
|plus|C|success|161|25.068|0.6347/1.2125|0.297|0.254|0.0712/0.7196|1.8611/0.0001|87.28|64.76|33.25|
|plus|D|success|161|25.088|0.6338/1.2761|0.367|0.367|0.0765/0.7593|1.8752/0.0002|87.28|62.45|35.56|

全部 12 次合法未插入交接，均安全完成 255 步并在自然末帧 inserted，共 3,060 个动作。无保护失败、手部碰撞终止、过载或滑移终止。首个 inserted 在第 159–161 步，不能据此提前记成功。末帧前导边缘深度 24.943–25.088 mm。合力最大 .385 N。最大手内抓持点位移 .0765 mm、转角 .8752°。全部实发映射、历史上一动作、同帧 18D 输入和策略输出通过原核验。

各档 B/C/D 的首帧手内位姿、Fixture 初态、RGB 及首条实发命令相同，C−B 和 D−C 的首次 TCP 命令差均在索引 1，RGB 首次不同在索引 2 或 3。两侧偏移下 A 与 B 初态相同。正常抓姿下 A 与 B 的初态已有差异，手内平移差 .01003 mm、转角差 .01972°，装配初态平移差 .01446 mm、转角差 .01189°，首帧 1,508 个 RGB 通道值不同。按原始配对保留，未强制对齐。A 与其他头在首个动作已分化。

下表为相同 seed、相同偏移的实际轨迹指标差，再对共同偏移求均值。B−A 检查首帧，C−B 检查动态估计，D−C 比较原生历史和单帧，D−A 为整合对照。D 与 C 也有各自的折外学习系数，分化后访问的状态不同，闭环差异不能单独识别历史信息的因果增量。

|比较|共同合法|成功率差|首帧ADD|全程ADD|动态ADD|端点|SO(3)|终态平移mm|峰值N|
|---|---|---|---|---|---|---|---|---|---|
|B-A|3|0.0000|-112.02|-89.58|1.35|-47.14|0.0075|-0.0114|0.0567|
|C-B|3|0.0000|0.00|-20.59|-49.55|-38.52|-0.0666|-0.0077|-0.0044|
|D-C|3|0.0000|0.00|-2.23|6.37|-5.05|-0.0078|0.0145|-0.0150|
|D-A|3|0.0000|-112.02|-112.41|-41.83|-90.71|-0.0669|-0.0045|0.0373|

- B 相比 A 的初始与全程 ADD 在三个偏移均下降，+1 mm 的全程 ADD 从 282.07 降到 84.54 µm，贡献最大。正常抓姿的端点误差却增加 30.60 µm，B 的平均旋转误差也没有改善。
- C 相比 B 在三个偏移均降低全程 ADD 和动态 ADD。平均接触后动态 ADD 从 121.52 降至 46.37 µm。预测出现相邻帧波动，实发 TCP 平移命令平均变化从 1.8536 升到 1.8637 µm。
- D 相比 C 的绝对 ADD 差依次为 −6.20、+1.81、−2.31 µm，动态 ADD 差为 +10.42、+6.37、+2.31 µm。D 的接触前动态误差较小，接触后更大。绝对误差、动态误差和终态装配误差的变化方向不同，不支持“历史稳定改善运动估计”。
- D 相比 A 的平均全程 ADD 降低 65.5%，端点降低 90.71 µm。终态装配平移均值 .6475→.6429 mm，转角 1.1210→1.2470°。没有观察到成功率差，不能据此主张等效、策略学习收益或普遍优势。时序图第一行各列单独取纵轴范围，保留真实抓持点 X 偏移。

![D 的抓持点与左乘旋转向量时序](assets/joint-pose-insertion-reintegration-v1/trajectory.png)

### 计算成本与联合训练边界

单环境实测，毫秒。感知与策略总耗时为历史 forward_ms（含采集与 Actor，不含后续物理推进），P95 按回合计算再平均。B–D 的分项为 t>0 的同步时间，A 使用原 H5 入口且仅在首帧计算 H5，无逐帧双路分解。显存为各回合 PyTorch 峰值 allocated 的均值，所有头同时驻留，不含 Kit、图形和物理引擎的进程外分配。A–D 无独立冷启动对照。

|组|采集|总耗时|P95|先验渲染|编码|读出|合法检查|峰值MB|回合秒|
|---|---|---|---|---|---|---|---|---|---|
|A|19.119|37.385|41.871|—|—|—|—|108.966|53.378|
|B|19.464|80.689|86.926|39.559|7.519|0.031|1.905|115.478|64.544|
|C|19.340|75.763|81.484|39.237|2.767|0.383|1.885|95.733|63.263|
|D|19.104|79.817|84.460|38.937|7.425|0.390|1.871|115.478|63.721|

![在线耗时分解](assets/joint-pose-insertion-reintegration-v1/cost.png)

D 的平均观测和前向耗时 79.82 ms，其中双路定位约 48.63 ms，CPU 先验渲染占定位时间约 80%。其余部分包括真实触觉图生成、掩码和 Actor 等。物理运行期间 nvidia-smi 观察到整卡占用约 5,539 MiB，不能当作并行训练显存峰值。每动作 5 个 240 Hz 仿真子步，仿真时间与墙钟不同，当前串行实现尚不满足 48 Hz 实时。64 槽若逐个执行这一路 CPU 渲染，仅该项就约 2.49 秒一批。先验证渲染合批、双流缓存与在线/重放数值一致，再评估训练吞吐和显存。不能直接按单环境显存线性外推。

- 现有 `fast_parallel`、`parallel_scene` 和 `parallel_update` 已有环境调度、合批、因果前缀、GAE、概率重放与独立 Critic。原 `task_checkpoint` 能原子发布模型、两套 Adam、随机状态、各槽 seed 及累计训练进度。本轮未把新分支接入 optimizer、64 槽联合采集和训练 checkpoint 恢复。正式训练仍需扩展双分支合批、头的状态字典、优化器参数组、参数版本边界与 reset 处理。旧 Decoder 动量不能直接赋给新头。
- 几何和 SDF 损失继续读取恢复后的 CAD 原点与四元数，不直接作用于 µm / 度输出。策略回放要重新计算 pose、装配误差与分布。不得把归档 actor_input 当作 Joint 输入或使用 TCP 实发动作计算概率。真实随机 rollout 必须另验整批与首次 minibatch 的 |Δlog p| < .001，不能用本轮的合成概率结果替代。
- 后续如获授权，三组从同一份权重、第一步优化器状态、采样流、动作预算、初态和更新日程出发。Frozen 仅更新 Actor 和 Critic。Stop 另用几何损失更新感知，切断策略至位姿的梯度。Joint 开通此路径并保留相同几何监督。均用预测控制，各组按独立训练重复、留出基础 seed 与共同偏移比较成功率、合法率、保护失败、全程与阶段 ADD、动态 ADD、端点、旋转及计算成本。固定观测回放辅助区分感知变化与状态访问差异。新物理 seed 不用于调参，不把成功率和精度压成一个分数。

### 归档与复现

`J=$HOME/.cache/pose_while_inserting/joint-ppo`。本轮归档 `$J/joint-pose-insertion-reintegration-v1`。可直接读 manifest.json、locked.npz、initial_check.csv、replay.csv、archive.json、gradients.csv、episodes.csv、pairs.csv、seed_pairs.csv、summary.csv、times.csv、curves/ 和图的 PDF/PNG。各偏移/方案/seed 子目录有 record.json、eval_SEED.npz 和 B–D 的 timing.json。pairs 中 first_rgb、first_online_pose、first_actor_input 与 first_executed_tcp_action 等前缀检查列使用从零起算的首次不同时刻，历史字段后缀 _first_diff 从 1 起算，首次 inserted 步数从 1 起。监控连接曾中断，原进程继续执行，未重启物理实验。

以下为历史执行顺序，**本清单已消费，勿重跑**。仓库根目录，Conda pose2insert。plan 要求不存在的独立目录，check、gradients、smoke 为离线验证，physical 才实际 reset 和控制，report 和绘图会写统计文件。复现物理实验必须另行授权、锁定新清单。图的 Git 副本位于 assets/joint-pose-insertion-reintegration-v1。

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
f=scripts/joint_reintegration.py
out=$HOME/.cache/pose_while_inserting/joint-ppo/joint-pose-insertion-reintegration-v1
python -u "$f" plan || exit 1
for stage in check gradients smoke physical report; do
    python -u "$f" "$stage" > "$out/$stage.log" 2>&1 || exit 1
    if [ "$stage" = physical ]; then
        grep -qx BATCH_COMPLETE "$out/$stage.log" || exit 1
    else
        grep -qx COMPLETE "$out/$stage.log" || exit 1
    fi
done
python scripts/joint_reintegration_plots.py
```

## Memory 六维估计器的单次真实 PPO 更新（joint-memory-ppo-update-v1）

2026-12-16，接续 `c5648c8`，RTX 4090 D，已有 pose2insert 环境。**真实采样、概率重放、GAE、三组各一次 Adam 更新及恢复均已完成。** 这是一次更新机制检查。闭环成功只属于更新前的随机策略。更新后只在同一批固定观测上计算，未执行任何新命令。

### 来源及一次性预算

沿用上一节 D。统一源为 `$J/oracle-near-hole-inserted-from-zero-v1/round_30.pt`，包括 current Encoder、18D Actor、Critic、log-std、已有两套 Adam 的有效状态与随机流。原训练为 GT，本轮明确关闭特权控制。双侧 RGB、21D low、CNN、空间 Transformer、两层 Cross-Attention 和末端 LayerNorm 不变。共享 Encoder 的观测与 CAD 参考各有独立的 30 帧缓存。由锁定文件核对 217 抓持先验、连续监督 current_B_fixed 与历史 D 五折有效系数均值。在线每帧按真实条件静态渲染先验和复检接受位姿。首帧 CPU 差分与 CUDA 历史差分的数值路径、396×128 输入、无偏置 FP64 线性头和 39.5 mm 精确刚体恢复沿用上一节。动态预测始终相对本回合首帧。

[单次实验入口](scripts/joint_memory_update.py) 复用 [场景与双流](scripts/joint_reintegration.py)、[采集和损失](source/pose_while_inserting/pose_while_inserting/joint_ppo.py)、[片段重放](source/pose_while_inserting/pose_while_inserting/memory_pose.py)、parallel_update.critic_backward 和 task_checkpoint.save_round。新 memory_rollout 只启用完整原孔口单环境随机采集。Actor 使用同刻预测装配误差、参考误差和上一实发 TCP 动作。相同预测用于力臂。无 GT 控制、人工校准、跟踪回退、动作空间或任务变更。

查重 219 份清单和历史表后锁定 1977000，按 0、−1、+1 mm 各 reset 一次，每次上限 255 步。继承源 slot 0 探索 RNG 并连续推进，六维标准差 0.14850–0.15009。逐个核对 510 个 pre-tanh 样本及随机状态。采集一次，三个副本共享全部数据。

|X mm|交接|动作|首次 inserted 步|末帧结果|回合奖励和|合力峰值 N|采集 s|
|---|---|---:|---:|---|---:|---:|---:|
|0|合法|255|190|成功|23.295|0.407|66.03|
|−1|失败|0|—|short grasp window|—|—|1.46|
|+1|合法|255|185|成功|24.076|1.387|65.29|

全部尝试 2/3，合法交接后 2/2。−1 mm 未通过抓持稳定窗口，未重试。两个合法回合均在第 255 步自然末帧安全 inserted，terminated 为真，truncated 为假，bootstrap 为零。没有本轮截断样本。原始触觉、参考、valid、关节、实发动作、行为分布、标签、奖励、价值和末帧均保留。前奏与末观测不进训练。一个基础 seed，无独立测试或显著性推断。

### 重放、更新协议与数值检查

- 原 gae 逐回合计算，γ=.99，λ=.95，510 条一起标准化。原始优势均值 .277305、标准差 .826582。原 NumPy 随机状态打乱 8 步片段。全批超过预锁的 256 动作要求。沿用 update_schedule 的首个 Actor 组 32 段，含一段 7 步尾段，实际 255 条。Critic 同序首 8 段 64 条。三个副本使用完全相同的下标。没有补齐、额外 epoch 或 KL 跳过。源 schedule 保留原 4 遍字段，实际每组仅各一次 step。
- 完整检查调用 check_terminal_rollout，核对行为位姿、上一实发动作、物理子步、价值、终止、回报及标准化。另从 RGB 及归档的逐帧先验渲染 RGB 分别重建三次完整轨迹。梯度阶段按片段重新计算首帧和 Z₀、最多 29 帧前缀及当前窗口。固定渲染可复用，特征缓存仅在同回合、同一版本有效。reset 清空，更新后从 RGB 全部重建。保留原标签 SDF 与 Critic 共用的 64 点定义。
- 初次核对发现冷启动 TorchScript 四元数运算及片段起点 CNN 合批会引入误差。使用同槽预热、在线单帧前缀和首帧缓存，训练时对感知片段与 Joint 的 18D 构造用 PyTorch 重入式 activation checkpoint。前向匹配采集时的 eval 计算，反向重建带梯度的当前参数图。重算时浮点运算顺序可能变化。ppo_loss 的输入由刚重算的预测位姿构造，归档 actor_input 仅作对照。概率采用原 Plug 高斯 pre 和 tanh 雅可比。
- 三组的 510 帧逐槽及首批重建，位姿、18D 输入、Actor 均值、log-prob 最大绝对差均为 0，ratio 均为 1。原整批矩阵计算 log-prob 最大差 1.90735e−6，两处原阈值均严格 <.001。首批 KL=0，比例裁剪占比 0，PPO clip=.2，target KL=.01，停更界限 .015。
- Frozen 冻结感知，Stop 截断策略至位姿且保留几何监督，Joint 开放策略梯度。实测首批 Policy .212836，平移 .00317230，旋转乘 2000 后 .00638643，SDF 乘 .5 后 .00094051，独立 Critic MSE .336477。预测在米制 CAD 原点和 wxyz 上受监督。分别求各损失梯度，再独立反传组合损失。三组均通过检查后，从同一初态载入未裁剪梯度执行更新。
- 沿用 Adam 感知 1e−6、Actor 3e−5、Critic 3e−4，梯度范数上限均为 1。新头加入原感知组，按 Actor 参数顺序重映射 Adam ID，逐张量验证原动量。感知组初始状态为空。三个副本 Actor 830→831，Critic 8372→8373。Frozen 感知 Adam 仍空，Stop 和 Joint 各 65 个感知参数张量均走 1 步。三组裁剪前 Actor、Critic 梯度分别逐位相同，Critic 更新后权重相同。

### 梯度及实际更新

下表为 Joint 的 L2 范数和余弦。Pose 含加权旋转，SDF 已乘 .5。跨模块绝对梯度受单位和参数量影响。完整分项、相对范数、两两余弦及每组裁剪前后值见归档。

|模块|Policy|Pose|SDF|Policy×Pose|Policy×SDF|总梯度裁剪前 / 后|
|---|---:|---:|---:|---:|---:|---|
|CNN|.063594|.287595|.032667|−.718|−.764|.276525 / .031051|
|Spatial|.008528|.033593|.003992|−.813|−.862|.030849 / .003464|
|Cross 1|.005126|.019651|.002367|−.814|−.869|.017967 / .002018|
|Cross 2|.004334|.016340|.001966|−.814|−.868|.014888 / .001672|
|末层 LN|.002150|.008721|.001040|−.753|−.833|.008202 / .000921|
|首帧头|.000469|.005105|.000391|−.217|−.620|.005330 / .000598|
|动态头|.001034|.004024|.000460|−.321|−.389|.004249 / .000477|
|Actor|8.901054|0|0|—|—|8.901054 / .999507|
|Critic|0|0|0|—|—|7.853179 / 1.000000|

|实际参数变化 L2|Frozen|Stop|Joint|Joint 与 Stop 更新向量之差 L2|
|---|---:|---:|---:|---:|
|CNN|0|3.049e−4|3.047e−4|1.235e−4|
|Spatial|0|3.583e−4|3.576e−4|1.399e−4|
|Cross 1|0|3.437e−4|3.414e−4|1.333e−4|
|Cross 2|0|3.399e−4|3.375e−4|1.286e−4|
|末层 LN|0|1.124e−5|1.123e−5|3.936e−6|
|首帧头|0|3.410e−4|3.403e−4|5.509e−5|
|动态头|0|3.145e−4|3.110e−4|1.211e−4|
|Actor|.00323756|.00323696|.00323711|4.924e−7|
|Critic|.0246733|.0246733|.0246733|0|

两头相对参数变化仅 1.60e−8、1.51e−8。两层时序模块的相对策略梯度约 1.87e−4、1.58e−4，空间 Transformer 为 3.41e−4，CNN 为 3.66e−3。梯度可达，单批大小无法判定历史的独立贡献。Joint 全局范数 8.90544，Actor 占平方和 99.90%，共同缩至约 11.23%。Stop 为 8.90691，Frozen 为 8.90105。裁剪系数不同可影响各组 Actor 的 Adam 更新，不能按该比例推断有效学习速度。

独立计算的策略梯度与 Joint 减 Stop 的裁剪前感知梯度，余弦最低 .99999867。两头残差相对策略梯度为 1.77e−7 和 9.30e−8。额外诊断中，Cross 1/2 相对策略梯度的残差 .001628/.001511 高于初拟的 .001 一致性检查。这里涉及从两个较大梯度作差和 FP32 分开反传。保留原始结果，另以组合梯度为分母分别为 .000465/.000440。判读采用组合梯度残差和方向一致性，无法声称反传逐位一致。上述梯度检查与原 PPO 概率判据分开。Stop 策略对全部感知模块的梯度为 0。

|阶段|策略 / Critic 样本|Cross 1、2 的 Policy×Pose|首帧、动态头的 Policy×Pose|
|---|---|---|---|
|首帧|2 / 1|+.607、+.638|+.516、无定义|
|接触前|69 / 31|+.776、+.805|−.229、+.451|
|接触后未首次插入|114 / 24|−.786、−.781|−.229、−.186|
|首次插入后|70 / 8|+.256、+.224|+.610、+.409|

阶段从首次 net_N>0、首次 inserted 的动作后观测起算。首帧动态差分为零。阶段余弦由该阶段平均梯度计算。整批方向冲突集中在接触后尚未首次插入阶段，未推断长期冲突。Critic 对感知和策略梯度均为零。

### 同批固定观测回放

两个合法偏移各自汇总后等权。距离 µm、旋转 °。独立恢复模型和 Adam、随机状态，验证 510 帧的重建和传感器几何，每组非法数为零。

|版本|首帧 ADD|全程 ADD|动态 ADD|插入端|抓持点 XYZ MAE|SO(3)|
|---|---:|---:|---:|---:|---|---:|
|更新前|43.349|51.611|38.888|110.216|14.216 / 6.725 / 8.585|.171534|
|Frozen|43.349|51.611|38.888|110.216|14.216 / 6.725 / 8.585|.171534|
|Stop|43.346|51.510|38.821|109.944|14.228 / 6.723 / 8.585|.171168|
|Joint|43.339|51.523|38.827|109.972|14.238 / 6.723 / 8.582|.171188|

|版本|18D 变化|高斯均值变化|tanh 均值命令变化|TCP 平移 µm / 旋转 °|KL 旧到新|
|---|---:|---:|---:|---|---:|
|Frozen|0|.002010|.001717|1.317 / .0001623|.00014613|
|Stop|.004153|.002009|.001716|1.316 / .0001625|.00014618|
|Joint|.003761|.002009|.001716|1.316 / .0001625|.00014615|

变化为同帧向量差的平均 L2。控制比较使用各自 tanh(μ) 和同帧估计力臂。Joint 逐帧 ADD 变化范围 −.659 至 +.345 µm，TCP 平移变化最大 2.897 µm，KL 最大 .000608。Joint 全程 ADD 高于 Stop .013 µm。没有明显同批漂移，无法判断更新后闭环、跨 seed 泛化或多步训练稳定性。

### 成本与后续时序接口

- 3 次物理尝试合计 132.78 s，不含 Kit 启动和归档。每动作先验渲染 39.81 ms，双路 CUDA Encoder 7.58 ms，动态头和刚体恢复 .458 ms，合法检查 1.91 ms，首帧初始化摊销 .092 ms，定位合计 49.85 ms。PyTorch 采集峰值约 95.6 MB，不含仿真器外部分配。
- 全批历史重放含原行为检查每组 3.71–4.14 s。Joint 首批前向含检查 3.59 s，组合反向 8.44 s，额外分损失与阶段诊断 36.38 s，Critic 含诊断约 7.1 ms。三组策略 Adam 17.94 / 2.04 / 1.39 ms，价值 Adam .310 / .181 / .169 ms，首次调用含冷启动。PyTorch 梯度阶段峰值分别 345 / 1720 / 1710 MB。未测并行。主要瓶颈为在线 CAD、片段双路前缀与重算。
- `Encoder.frame_tokens` 保留单帧空间输出 [B,397,128]。时序替换边界为 `history_memory`，输入 [B,T,397,128]、lag、有效掩码，输出当前 [B,397,128] 与最后一个机器人 token。头只用 396 个空间位置。所有替代都需保持观测/参考独立、同回合因果、按参数版本清缓存。当前只验证整回合采集与更新后从头重放，禁止本入口中途切换权重。连续多批训练需保存 episode 首帧、原始有效历史、参考及上一实发命令，跨更新以新参数重建前缀并验证非终止 bootstrap。

|待比较的时序结构|历史及接口约束|
|---|---|
|Single Frame|T=1，保留当前帧投影和独立首帧锚点|
|原 Cross-Attention|当前 query 读取最多 30 帧空间及机器人 token，现有双缓存|
|Temporal CNN|每位置沿时间作因果卷积，缓存有效感受野和边界掩码|
|Causal Transformer|限制窗口和未来可见性，返回当前帧所有位置，按版本重建 KV|
|Factorized Temporal-Spatial Attention|位置内时序、帧内空间分开，保留位置次序、历史掩码和当前帧输出|

消融应锁定相同首帧初始化路径和首帧质量，逐样本检查首帧等价。动态 Z₀ 使用各自时序模块的首帧输出，不能混用不同表征。还须区分原 D 系数对原特征的适配与时序能力，控制读出初始化、训练预算及独立重复，联合报告 Pose 和 Insert。多轮训练前还需验证跨参数版本、截断、合批概率、KL 停更与真实闭环稳定性。本轮没有实现替代结构、调学习率、调损失、调裁剪或启动并行。

### 使用与归档

`J=$HOME/.cache/pose_while_inserting/joint-ppo`，本轮在 `$J/joint-memory-ppo-update-v1`。大文件仅存远端。直接读 manifest.json、collect.log、各偏移 record.json、rollout_1977000.npz、合法回合 behavior.npz 和 gae.npz、full.json、*_pre.json、*_gradients.csv、*_grad.pt、identity.json、*_updates.csv、changes.csv、fixed.csv 和逐帧 NPZ。gradients.log 中保留第一次 Joint 输入核对失败，修复后同一数据的结果见 joint_backward.log。早期 Adam 索引检查产物 preflight_sparse_ids.pt 不作起点。根目录 round_30.pt 是适配后的共同初态，三个子目录 frozen、stop、joint 各有 round_31.pt、joint.pt 链接与 cost.json。31 表示新增一次诊断更新，未跑完整第 31 轮。保留累计历史，单槽 next_seeds 为空，未安排后续采集。旧 PoseDecoder 权重保留在源文件，本轮 decoder 键存 MemoryPose。

在已有 pose2insert 环境下只读复查可执行 `python scripts/joint_memory_update.py verify`。历史执行顺序为 plan、collect、replay、gradients、update、report，各阶段均写归档。项目根目录设置 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2`，各阶段通过 `python -u scripts/joint_memory_update.py STAGE` 执行，日志重定向到实验目录同名 .log。plan 需要新目录，collect 会执行物理动作，update 会实际修改独立副本，report 加载 Kit 仅作固定观测计算。**清单与更新次数已消费完毕，不重跑。**

## 触觉时序编码器离线消融（tactile-temporal-encoder-ablation-v1）

### 问题、论文与数据

在首帧定位固定的条件下，比较动态估计器能否利用早于当前时刻的触觉。结合两类证据，分别考察同预算训练后的折外误差，以及同一模型在去掉过去 RGB 内容或打乱其顺序后发生的变化。后者也受输入分布改变的影响。

- [Blind Precise Assembly 原文](https://arxiv.org/pdf/2610.23849) 的时序卷积处理本体和动作历史，图 7、图 10 与附录用模式探针、单帧对照和历史表征干预检查信息。这里把时间卷积迁移到两个触觉面各自的空间位置，不加模式标签或接触损失。
- [Touch2Trace 原文](https://arxiv.org/html/2609.15921v1) 的因果策略与附录 G 表 9 考察了帧堆叠。其 60 Hz、15 帧是特定线缆任务的结果。策略对照还涉及生成方式等变化，不能由此断定因果注意力优于卷积。本实验沿用本项目连续 30 帧，只改变动态融合模块，未复现两篇论文的控制训练。

原 H5 闭环共 288 次尝试，9 次稳定窗口失败、18 次孔口验收失败，261 条合法轨迹。来源 L 为 H5，A 为固定先验，B 为旧触觉控制。各 87 条，动作前观测分别为 22,185、21,775、22,047。下文用“来源”区分采集策略与架构字母。30 个有轨迹的基础 seed，复用 grasp-dynamic-pose-readout-v1 原五折，按 seed 同时锁住来源、偏移和全部窗口。每折 18 个训练、6 个验证、6 个测试 seed，训练和选模只用 L。其余来源只进入同折测试。三个滑移失败的实际长度 117、47、53，训练、选模均不使用这些失败轨迹。末动作后的 GT 单列。原轨迹已多次用于研究。

### 统一计算路径与训练协议

只读原孔口 oracle-near-hole-inserted-from-zero-v1/round_30.pt 的冻结空间编码与 18D Actor。复用每帧真实条件下的固定先验 CAD 渲染，两个分支使用各自图像和同帧 21 维机器人状态。原 current_J 缓存只有去掉首帧锚点后的 396 个空间位置。补存融合后的双路 397×128 FP32 张量，261 条轨迹逐项重建 current_J，最大差 0。首帧统一经原冻结时序模块和连续监督 locked.npz 中 current_B_fixed 完整计算，固定先验来自 217 个训练抓持。每个动态分支独立计算自己的 Z₀。时刻 t 的两路输出各为 397×128，Z 为观测减渲染。对 Zₜ − Z₀ 只保留前 396 个位置，展平后通过各自独立的 50,688→6 无偏置线性层。首帧动态量为零。

|架构|动态表征|
|---|---|
|A Single Frame|与 B 相同的映射，仅保留当前帧和零时滞。无中间历史，另有统一首帧和自身锚点。|
|B Global Cross-Attention|直接调用原 Encoder.history_memory。两层当前 Query 读取加时滞编码的全部有效 token，含机器人 token。重新初始化并参与训练。|
|C Temporal CNN|各位置共享五层核宽 2、步长 2 的因果卷积，右端点对齐，感受野 32，最多使用 30 帧。左补零，每层屏蔽无效位置，保留残差和末端逐位置前馈。|
|D Causal Transformer|每位置独立的两层因果自注意力。第一层为各时刻生成只读其前缀的状态，第二层只计算所需的末端输出。|
|E Factorized|先对每位置执行因果时间注意力，再在当前时刻对 397 个位置做空间注意力。没有全时空平方注意力。|
|H 历史参照|原时序权重加原严格折外动态 D 头，配合同一连续 B 首帧。H 不参加重新训练架构排名。|

新模型共用初始化 seed 71。线性层与卷积 Xavier uniform、零偏置，LayerNorm 初始单位缩放，时滞嵌入标准差 0.02，动态头零初始化。每个训练回合取原索引 10、20、…、250，索引为从 0 开始的动作前时刻，保留真实连续前缀。TCP 系抓持点位移按 µm 计，左乘旋转向量按弧度乘 39,500 µm。六维 MSE 按 seed 和其可用偏移等权。动态输入与监督分别除以该折 L 训练样本冻结空间差分变化的整体 RMS 和六维等效距离的整体 RMS，推理恢复物理单位。旋转左乘首帧，CAD 原点位移为抓持点位移减去旋转变化作用于 39.5 mm 力臂的位移，无逐帧累计。

每折五种架构同样本、同序，预锁 4 轮，批量 16，保留短末批。AdamW 学习率 0.0002，权重衰减 0.001，梯度范数上限 1，CUDA FP32，禁用 TF32。各折每架构分别 332、332、328、320、328 步。每两轮在完整验证轨迹上计算六维等效 MAE，seed 等权，低者优先，同分取较早轮。主表为该选择，统一第 4 轮另列。仅一个初始化、两次验证，结果反映短预算适配和架构的共同影响。

### 评价口径

- 每个窗口独立于其他 episode，最长 30 帧，短前缀左填充并屏蔽。主模型另做四项干预。repeat 只把过去观测 RGB 换成当前，shuffle 仅在有效过去帧内置乱观测 RGB，二者保留当前帧及原时间槽的机器人状态。rgb0 连当前观测也换成首帧，low0 只固定双路进入 Encoder 的机器人输入。改变图像与状态的配对后，从 Spatial Transformer 之前重新融合。先验、渲染条件及 Actor 的本体状态保持真实。Memory 相对变化用整幅张量的 Frobenius 范数比。
- 分期只读既往事件。首帧单列，接触前截至首次正合力动作的输入，之后至首次 inserted 动作的输入为接触段，再后为已插入段。动态 ADD 是同一批 16,384 个 CAD 点相对于各自首帧的运动误差，全程 ADD 比较同帧绝对位置。以实际 CAD 原点 X 变化幅度 50、250、750 µm 分层。相邻 GT ADD ≤1 µm 时统计静止误更新。相邻项跳过首帧。逐轴增益为回合内带截距斜率，方向判据沿用等效 1 µm 死区，原点 X 仅评估真实幅度大于 50 µm 的时刻。另报六维等效幅度大于 50 µm 时预测在真实方向上的投影比和方向正确率。
- 用原逐帧关节、参考面和有效域做几何合法性检查。保留未修正提案。离线 Actor 使用同帧实际参考和上一实发动作，装配误差及 Plug→TCP 力臂同用预测位姿。对照同帧 GT 位姿，重放原行为输入、均值和 TCP 目标作校验。命令不执行、不写回，不从这些轨迹作 PPO 更新。
- 先回合内平均，再对同 seed 可用偏移平均，最后独立 seed 等权。各来源分开。主指标为 L 全程及接触段动态 ADD。对预定 8 个架构差及 5 个真实历史减 repeat 差按基础 seed 配对，有放回抽样 20,000 次，随机种子 20261216，95% 百分位区间。区间逐项给出，未校正多重比较，不涵盖重新初始化或重训不确定性。

### 训练与推理开销

五折合计每架构 1,640 步，共 8,200 次更新。下表依次列出五折选中轮次。4090 D 上按原始双路空间输出计单样本，A 只取当前帧。首帧锚点已缓存，10 次预热和 50 次同步计时。包括动态时序模块与头，不含取图、CAD、空间网络、刚体恢复、Actor 或物理步进。FLOPs 为主要矩阵、卷积和稠密注意力乘加估算，乘加计 2，不计归一化、激活和访存。显存分别为含 L 空间缓存的训练分配峰值，以及单次推理相对常驻张量的分配增量。

|架构|选中轮次|参数（含动态头）|GFLOPs|训练含验证 s|训练 GiB|推理 MiB|中位 / P95 ms|
|---|---|---:|---:|---:|---:|---:|---:|
|A|4 2 4 4 4|573,696|0.740|22.9|8.83|4.49|0.396 / 0.412|
|B|4 2 4 2 4|573,696|13.118|381.7|10.90|73.28|4.337 / 4.349|
|C|4 2 2 2 4|569,216|1.770|176.2|10.81|43.42|0.511 / 0.525|
|D|4 2 4 4 4|573,184|9.095|162.1|12.65|118.53|1.257 / 1.267|
|E|4 2 4 4 4|573,440|6.980|131.8|12.41|118.53|1.121 / 1.125|

A 沿用原生嵌入表，仅第 0 行被读取，表中计入其余未访问的 3,712 个存储参数。各头均为 304,128 个参数。B–E 总量最大相差 4,480。短前缀核对屏蔽区任意填充值不改变输出，同时与无填充计算对照。B 在 11,910 个键上做全局读取，参数相近时仍有明显的时延代价。

### 五折结果

**历史内容有可利用的信息。独立重训后，还没有足够证据替换现有 Encoder。** D 在重复当前帧时下降最多，实际接触段动态 ADD 最低的新架构是 B。新模型都没有超过历史 H 的 L 全程动态 ADD、绝对 ADD、插入端和 TCP 平移精度。H 使用既有权重和解析读出，不能把差距归因给架构本身。

L 来源，30 个基础 seed。首帧 87 个输入，所有方法 ADD 59.07 µm，动态 ADD 为 0。接触前 5,449 帧，接触至首次 inserted 为 8,597 帧，之后 8,052 帧。表中“末轮”列是固定第 4 轮，其余均用验证选择，长度误差单位 µm，SO(3) 单位 °。

|架构|动态 ADD|末轮动态 ADD|接触前|接触段|末轮接触段|已插入|绝对 ADD|插入端|SO(3)|TCP 平移|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A|45.10|46.56|3.93|49.27|52.07|67.39|76.73|134.01|.201|1.045|
|B|45.49|46.24|4.35|48.88|51.06|68.34|76.93|132.12|.199|1.065|
|C|52.11|52.16|23.78|56.41|55.60|66.35|77.69|138.83|.201|1.065|
|D|45.39|46.95|4.19|49.07|51.68|68.40|76.48|133.60|.200|1.106|
|E|44.87|47.19|4.32|49.16|52.75|66.68|76.66|132.30|.199|1.073|
|H|33.47|—|5.25|34.20|—|50.90|71.73|127.51|.189|.972|

![五折训练和折外结果](assets/tactile-temporal-encoder-ablation-v1/screen.png)

L 全程，各轴绝对误差、六维运动投影增益、方向正确率、静止误更新、相邻预测及误差变化。后面三列按同一点云 ADD 计。H 静止误更新和帧间变化较大，动态总误差较小。D 相对平滑，但 TCP 平移偏差相对 A 增加 0.061 µm，逐项区间 [0.010, 0.120]。

|架构|原点 XYZ µm|抓持点 XYZ µm|Rx / Ry / Rz °|增益|方向 %|静止 µm|相邻预测 µm|相邻误差 µm|
|---|---|---|---|---:|---:|---:|---:|---:|
|A|122.61 / 32.90 / 11.53|44.21 / 9.63 / 11.22|.042 / .176 / .049|.780|96.07|1.79|10.31|9.10|
|B|119.20 / 33.94 / 12.79|45.41 / 9.83 / 12.58|.043 / .172 / .050|.762|96.00|1.67|9.65|8.68|
|C|124.15 / 40.01 / 11.23|42.91 / 9.31 / 10.98|.053 / .169 / .053|.792|96.38|2.36|9.86|9.28|
|D|120.63 / 34.97 / 13.72|43.24 / 8.45 / 13.69|.046 / .173 / .049|.803|96.19|1.51|8.65|7.72|
|E|119.72 / 34.44 / 13.22|45.32 / 9.06 / 13.21|.046 / .173 / .050|.796|96.18|1.61|9.12|8.23|
|H|116.65 / 34.01 / 8.51|42.68 / 3.02 / 8.34|.047 / .166 / .042|.881|98.49|3.69|12.25|10.49|

按实际原点 X 运动分层的 L 动态 ADD（µm）。C 的短板集中在小运动和接触前。卷积的锚点是仅一帧有效的前缀，随后有效时间槽增加，即使运动小也可能改变特征。这里没有另外做前缀长度消融，不能判定唯一原因。大于 750 µm 仅 3 个 seed。

|幅度 µm|帧 / seed|A|B|C|D|E|H|
|---|---:|---:|---:|---:|---:|---:|---:|
|≤50|9758 / 30|15.61|15.91|30.85|15.94|16.36|13.86|
|50–250|7383 / 30|49.63|49.41|51.62|49.77|49.09|37.51|
|250–750|4893 / 28|78.39|78.66|76.22|78.92|77.17|55.04|
|>750|151 / 3|278.93|285.60|262.28|281.92|273.17|115.91|

### 主要配对与历史信息

L 来源，列为左减右的动态 ADD 均值和区间，单位 µm。负值有利于左侧。两列均有 30 个配对基础 seed。完整中位数、三向计数以及逐 seed 差见 paired.csv 和 differences.csv。

|对照|全程 [95%]|接触段 [95%]|接触段改善 / 持平 / 恶化|
|---|---|---|---|
|B−A|+0.39 [−0.79, 1.75]|−0.39 [−1.49, 0.69]|17 / 0 / 13|
|C−A|+7.02 [4.16, 9.86]|+7.14 [3.49, 11.00]|8 / 0 / 22|
|D−A|+0.30 [−1.42, 2.26]|−0.20 [−2.56, 2.21]|18 / 0 / 12|
|E−A|−0.23 [−1.70, 1.39]|−0.12 [−2.38, 2.23]|17 / 0 / 13|
|C−B|+6.63 [3.79, 9.51]|+7.53 [3.65, 11.64]|7 / 0 / 23|
|D−B|−0.09 [−2.05, 2.02]|+0.18 [−2.20, 2.59]|12 / 0 / 18|
|E−B|−0.62 [−2.24, 1.07]|+0.27 [−1.67, 2.28]|15 / 0 / 15|
|E−D|−0.52 [−2.38, 1.07]|+0.09 [−2.34, 2.35]|14 / 0 / 16|
|A 真实−repeat|0 [0, 0]|0 [0, 0]|0 / 30 / 0|
|B 真实−repeat|−0.44 [−0.66, −0.23]|−0.98 [−1.45, −0.53]|25 / 0 / 5|
|C 真实−repeat|+0.05 [−0.21, 0.31]|+0.02 [−0.65, 0.75]|18 / 0 / 12|
|D 真实−repeat|−1.47 [−2.20, −0.75]|−3.04 [−4.25, −1.89]|26 / 0 / 4|
|E 真实−repeat|−0.86 [−1.35, −0.37]|−1.48 [−2.37, −0.58]|25 / 0 / 5|

![均值及配对区间](assets/tactile-temporal-encoder-ablation-v1/pairs.png)

L 接触段，以下 Δ 改为**干预减真实**。前四列为 repeat 对差分 Memory、六维等效运动、插入端和 TCP 命令的影响。后面三列为其他干预的动态 ADD 变化。除百分比外均为 µm。

|架构|差分相对变化 %|运动变化|端点 Δ|TCP 变化|shuffle Δ|rgb0 Δ|low0 Δ|
|---|---:|---:|---:|---:|---:|---:|---:|
|A|0|0|0|0|0|19.028|−.0007|
|B|1.14|12.72|1.64|.065|.0005|19.791|−.0001|
|C|9.94|16.38|.55|.102|.739|20.415|.0011|
|D|12.59|31.92|6.41|.194|.121|19.872|−.0005|
|E|10.81|24.80|3.80|.155|−.004|19.195|−.0006|

固定观测为首帧连当前触觉也去掉了，影响明显大于仅重复过去。B 对顺序变化很不敏感，D 对历史内容变化的响应更大，但相对 A、B 的架构优势没有得到确认。C 对乱序最敏感，却未从真实历史相对 repeat 获益。low0 仍保留每帧渲染条件和 Actor 实际状态，不能推断机器人输入在联合训练中无用。E 在验证选模时全程均值最低，统一末轮则为 B，排名依赖训练时点。

![接触期输入干预](assets/tactile-temporal-encoder-ablation-v1/inputs.png)

### 跨来源、命令和异常诊断

另外两套来源按原测试折分别统计。各格为全程动态 ADD / 接触段动态 ADD / 绝对 ADD / 插入端 / TCP 平移偏差（µm）。采集策略之间的轨迹会分化，不直接对齐来自不同来源的相同步号。

|架构|固定先验控制 A，接触段 8,567 帧|旧触觉控制 B，接触段 7,532 帧|
|---|---|---|
|A|52.41 / 61.58 / 87.90 / 160.38 / 1.17|46.15 / 50.34 / 79.67 / 138.38 / 1.03|
|B|51.90 / 58.79 / 87.60 / 158.02 / 1.16|46.40 / 49.19 / 80.23 / 137.09 / 1.07|
|C|59.98 / 67.10 / 88.29 / 164.33 / 1.18|53.93 / 55.16 / 80.76 / 142.17 / 1.05|
|D|52.18 / 60.27 / 87.06 / 158.39 / 1.18|46.97 / 51.24 / 80.40 / 140.06 / 1.11|
|E|52.47 / 61.73 / 88.45 / 160.39 / 1.18|45.58 / 50.17 / 79.33 / 136.21 / 1.04|
|H|43.67 / 52.87 / 82.95 / 154.93 / 1.05|38.83 / 42.51 / 78.17 / 140.65 / 1.03|

架构 B 在三套来源的接触段动态 ADD 均为新模型最低。相对单帧 A，来源 A 差 −2.79 [−5.50, −0.55] µm，来源 B 差 −1.16 [−3.24, 0.58] µm。D 在来源 A、B 使用真实历史相对 repeat 的接触段收益分别为 3.43、4.09 µm。

L 来源全程命令偏差，旋转列单位 10⁻³ °，平移列和力臂单位 µm。力臂项保持同一预测 Plug 指令，只将力臂换为同帧 GT，计算 TCP 平移差。

|架构|18D L2|Plug 平移 / 旋转|TCP 平移 / 旋转|相邻 TCP 平移 / 旋转|力臂向量误差|力臂项|
|---|---:|---:|---:|---:|---:|---:|
|A|1.221|1.141 / .329|1.045 / .329|1.867 / .138|134.01|.0121|
|B|1.205|1.164 / .329|1.065 / .329|1.868 / .137|132.11|.0119|
|C|1.244|1.187 / .360|1.065 / .360|1.861 / .134|138.82|.0127|
|D|1.213|1.204 / .334|1.106 / .334|1.862 / .132|133.60|.0122|
|E|1.206|1.170 / .331|1.073 / .331|1.864 / .133|132.29|.0120|
|H|1.158|1.071 / .328|.972 / .328|1.870 / .145|127.50|.0114|

三个 +1 mm 失败案例。表中取停止前 30 / 15 / 5 / 1 个动作的输入，按此顺序列出 GT。末列是最后一次动作前 A / B / C / D / E / H 的动态 ADD，单位 µm。slips.csv 共 372 行，保留 12 个时刻各 31 个方案的六轴真值和预测、CAD 运动、方向余弦、真实和干预命令变化、合力及终止标签。

|seed|抓持点运动 µm|手内转角 °|原点运动 µm|最后动作前动态 ADD|
|---|---|---|---|---|
|1975019|592 / 589 / 584 / 594|.795 / .937 / 1.008 / 1.029|865 / 946 / 990 / 1013|820 / 723 / 799 / 919 / 790 / 960|
|1975023|.65 / .56 / 418 / 149|.006 / .003 / .345 / 1.899|4 / 3 / 465 / 1215|558 / 508 / 488 / 554 / 570 / 756|
|1975024|.37 / 47 / 62 / 176|.004 / .236 / 1.029 / 1.890|3 / 70 / 576 / 1319|461 / 442 / 430 / 480 / 532 / 396|

- 1975019 来自旧触觉控制，四个时刻均处于接触段，合力峰值 1.38 N，末动作后抓持点位移 601.1 µm。最后动作前新模型只估出 105–153 µm 且旋转方向余弦全负。B 动态误差虽较低，仍漏掉大幅滑移。
- 1975023、1975024 来自固定先验控制，峰值 1.16、1.04 N。接触后先有受阻和位移，末动作后分别为 132.1 µm / 2.065°、135.9 µm / 2.001°，主要是旋转越限。C 末动作前两例均比 A 误差低，但转角仅估出 .41° 和 .48°。D 在 1975023 真历史相对 repeat 从 608 降至 554 µm，在 1975024 从 464 升到 480 µm。三例无法支持滑移分类或防止失败的主张。

![三例提前终止前的运动幅度](assets/tactile-temporal-encoder-ablation-v1/slips.png)

**联合优化建议。** 保留原时序模块、连续 B 首帧和已有动态 D 作为当前工程起点，正式比较时区分历史折外头与既有五折平均初始化。若只增加一个时序挑战组，优先逐位置因果 Transformer，理由是接触段对过去内容的稳定响应和较低的静止误更新，同时要明确检验其命令偏差。现有数据不足以证明历史不可替代、顺序建模已充分或任何新架构改善插入。不同策略须重新采样，训练和闭环验证均未在本轮启动。

### 归档、数值检查与复现

远端 `$HOME/.cache/pose_while_inserting/joint-ppo/tactile-temporal-encoder-ablation-v1`。直接读取 manifest.json、cost.json、training.csv、summary.csv、folds.csv、seeds.csv、trajectories.csv、paired.csv、differences.csv、slips.csv、numeric.csv。space 按原轨迹名保存双路空间特征和独立首帧结果，0A 至 4E 内有 best.pt、final.pt、epochs.json 和 done.json。oof 中每条轨迹一个 NPZ，tags 的 31 行为五组各五种输入与末轮真实输入，加 H 真实输入。命令原数组另附同帧 GT、原行为两行。delta6 是抓持点动态量及左乘旋转向量，dp 是对应 CAD 原点运动。分层统计包含各轴动态增益、方向及 MAE、静止和相邻变化、控制偏差。无法计算的统计量留 NaN。不同阶段和运动档只包括实际有覆盖的回合。统计文件保留在远端，四张图随代码提交。

核对 261 条的首帧和零增量，A 重复及乱序的动态输出、命令不变。全部方法和输入条件合计 2,046,217 个逐帧提案检查，非法 0，其中包括首帧及重复方案。87 条 L 的连续 B 首帧、H 全程位姿、绝对和动态 ADD 及插入端与历史连续监督归档逐帧一致，位姿容差 10⁻¹⁰，距离容差 10⁻⁵ µm。

首次评估加载 SciPy 顺序冲突、NPZ 字段重名的日志为 import-error.log 和 archive-key-error.log。修正导入和字段后，batch-replay.log 完成前 202 条，1975019 来源 B 的 +1 mm 原行为输入有 1/2,106 个分量的批计算差 0.00010896，超过原检查。改为按历史单槽重放核对行为，保持原容差，从该轨迹接续至 eval.log 的 COMPLETE 和 SUMMARY。前 202 条已通过行为检查。所有新位姿和 GT 命令始终使用统一批路径。与历史单槽归档对照，261 条 GT 的 TCP 平移最大差 0.000241 µm 以内，87 条 L 的 H 最大差 0.000194 µm 以内。未重新拟合、重采或删除失败。

以下为新目录复现顺序。只读结果无需再跑。前三步按原 headless Kit 离线入口加载依赖，须检查 COMPLETE，无场景步进。cache 和 evaluate 会跳过已落盘的轨迹，train 会跳过已完成模型，report 重写表格和图。运行时须使用原 H5、连续监督、动态读出、动态归因、系统整合与原孔口 checkpoint 的实际缓存。没有修改工作权重或部署路径。

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python -u scripts/tactile_temporal.py cache
python -u scripts/tactile_temporal.py train
python -u scripts/tactile_temporal_eval.py evaluate
python -u scripts/tactile_temporal_eval.py report
```

## 显式六维 Memory 的连续两批联合更新（joint-memory-ppo-multibatch-v1）

2026-12-16，接续 `888754f`。本轮检验单环境连续随机采样、回合内切换参数、两次真实 PPO 更新以及更新后的独立确定性插入。Pose 和 Insert 分开记账。只用一个独立评价基础 seed，不做总体显著性推断。

### 起点与控制变量

统一加载 `$J/joint-memory-ppo-update-v1/round_30.pt`。这是原孔口从零第 30 轮适配成预测控制的共同初态，累计 123,760 动作。核对连续监督 current_B_fixed、217 个训练抓持的先验和 D 五折有效系数均值。没有加载单次更新后的 31、历史失败的 58 或时序消融模型。双侧 RGB、21 维本体及上一实发指令、CNN、空间 Transformer、两层 Cross-Attention 和 30 帧因果窗口不变。实际观测与固定先验 CAD 的空间差分排除机器人 token。首帧与相对首帧的动态头均为 FP64 无偏置线性层，抓持点位移和 TCP 左乘旋转按 39.5 mm 力臂恢复。18D Actor 只接收预测装配误差、参考误差、上一实发 TCP 动作。Plug→TCP 与 Actor 共用接受位姿，未调用旧 PoseDecoder、GT 控制或回退。

两组恢复相同归一化、log-std、两套 Adam 和随机流。Stop 在构造实时 Actor 输入前对位姿截断策略梯度，Joint 保留该路径。两组都通过平移、旋转和 Fixture SDF 更新双头与共享 Encoder，Critic 独立。沿用几何权重 1、旋转系数 2000、SDF 权重 0.5，感知、Actor、Critic 学习率依次为 1e−6、3e−5、3e−4。γ=0.99，GAE λ=0.95，PPO clip=0.2，目标 KL=0.01，停更线 0.015。感知与 Actor 全局范数裁剪到 1，Critic 单独裁剪到 1。保留源 update_schedule，按本轮预算每批只用第一次打乱后的前 32 和前 8 个 TBPTT 片段，各执行一次 Adam。片段最长 8，名义 256/64，回合或截断短尾保留，不能补齐或多跑 epoch。

[实验入口](scripts/joint_memory_multibatch.py) 只在显式 Memory 随机采集分支使用 [collect 的回合内回调](source/pose_while_inserting/pose_while_inserting/joint_ppo.py)。[单次更新共用代码](scripts/joint_memory_update.py) 按 update_start 选取本批新动作。复用原始 Plug pre-tanh、分布、GAE、PPO 损失、critic_backward 和原子 checkpoint。每个训练片段按当前参数从真实 RGB 和参考渲染重算首帧及锚点，前缀仅作因果历史，保留可微依赖。损失使用现场重建的 18D 输入。存档输入用于核对。

### 边界与真实随机采集

查重 221 份记录并预锁训练 1978000、1978001，独立评价 1978002，各按 0、−1、+1 mm 排序。Stop 与 Joint 独立进程各自实采。回合中途到达 320 时只在第一批副本置 truncated，用旧 Critic 的下一状态价值 bootstrap，截断 GAE。原回合保留同一个已采观测、物理时钟、参考、保护、奖励和实发历史。更新后清空两路特征缓存，按新参数从首帧及有效前缀重建。另从首帧按各帧实际传感器条件重渲染并完整回放，逐项核对 RGB、首帧、差分锚点、两路有效缓存和当前位姿。重新计算新 Critic 价值、Actor 输入和动作分布后才抽样。第二批末在抽取下一动作前停止。两个批次的 terminated 自然终止均以零 bootstrap 结算。

两组各只消耗训练 seed 1978000 的三次合法交接。0 和 −1 mm 均在第 255 步自然末帧成功。+1 mm 各执行 130 个动作即满 640，单列为预算截断，不计成败。第二个训练 seed 未启动。第一批为 255+65，第二批为同一 −1 mm 回合余下 190 个动作加 +1 mm 的 130 个。边界物理 tick 1695，动作前状态 t=65 与上一动作后观测相同。原奖励、保护、参考及动作历史延续，未推进额外物理步或补采。两组以旧 Critic 的 3.786762 结算第一批，同状态新 Critic 为 3.810471。末批截断的 Stop / Joint bootstrap 为 3.076347 / 3.273157。边界两次独立完整回放的位姿最大差均为 0。首帧锚点变化 L2 分别为 8.205e−5、8.380e−5。

|组与批次|采集版本|新动作|实际策略 / 价值样本|整批最大 log-prob 差|原始优势均值 / 标准差|更新前 KL|
|---|---:|---:|---:|---:|---:|---:|
|Stop 1|30|320|248 / 63|2.146e−6|0.1743 / 0.6408|0|
|Joint 1|30|320|248 / 63|2.146e−6|0.1743 / 0.6408|0|
|Stop 2|31|320|248 / 58|1.788e−6|0.2492 / 0.6676|1.42e−14|
|Joint 2|31|320|248 / 58|1.431e−6|0.2720 / 0.7244|1.42e−14|

整批列用批矩阵复核。另按在线单槽从原始输入重算整批和首个 minibatch，位姿、18D 输入、均值、log-prob 的最大绝对差均为 0，ratio 均为 1，概率裁剪比例 0。阈值沿用严格小于 0.001。原探索流逐项重现 pre-tanh 样本及末 RNG，GAE 与独立逆序回报递推、批内标准化一致。每批更新前检查 KL，未触发停更。每组两次原子发布和恢复，累计动作 123760 → 124080 → 124400，感知、Actor、Critic 的 Adam 步数依次从 0 / 830 / 8372 到 1 / 831 / 8373 和 2 / 832 / 8374。31、32 表示本次各增加一个 minibatch。活跃回合继续使用同进程实例，独立重载核对模型、优化器、配置及随机状态。未做进程崩溃后物理场景恢复。

### 梯度和实际更新

下表按实际策略 minibatch 的动作前状态分阶段。首帧单列，首次正接触合力和首次 inserted 均从其后观测生效。余弦在所有感知参数拼接后计算，含本体、侧别与时间编码。Pose 合并原加权平移和旋转。Stop 对感知的策略梯度严格为 0，相关余弦无定义。

|Joint 阶段|批 1 / 2 样本|Policy 与 Pose|Policy 与 SDF|Pose 与 SDF|
|---|---:|---:|---:|---:|
|首帧|2 / 1|−.711 / +.269|−.675 / +.794|+.977 / +.564|
|接触前|100 / 29|−.880 / +.445|−.897 / +.764|+.960 / +.757|
|接触至首次 inserted|91 / 168|−.682 / −.244|−.439 / −.229|+.907 / +.683|
|首次 inserted 后|55 / 50|+.930 / −.212|+.921 / −.312|+.985 / +.927|
|整体|248 / 248|−.449 / −.301|−.433 / −.487|+.942 / +.658|

接触段整体冲突再次出现。分模块看，CNN 的 Policy 与 Pose 余弦为 −.685 / −.244，两层时序模块为 −.195 / −.292 和 −.101 / −.327。首帧头为 −.280 / +.243，动态头为 −.254 / +.123。两批的头部符号翻转，不宜推断所有感知参数始终反向。

|模块|Joint 策略梯度 L2 批 1 / 2|Stop 实际 Adam 变化 L2 批 1 / 2|Joint 实际 Adam 变化 L2 批 1 / 2|
|---|---:|---:|---:|
|CNN|.0337 / .0138|3.04e−4 / 2.30e−4|3.04e−4 / 2.31e−4|
|空间 Transformer|.00224 / .00145|3.55e−4 / 2.72e−4|3.55e−4 / 2.76e−4|
|Cross-Attention 1|.00134 / .00103|3.38e−4 / 2.63e−4|3.38e−4 / 2.67e−4|
|Cross-Attention 2|.00111 / .000908|3.36e−4 / 2.65e−4|3.36e−4 / 2.71e−4|
|LayerNorm|6.88e−4 / 5.02e−4|1.12e−5 / 8.48e−6|1.12e−5 / 8.53e−6|
|首帧头|3.19e−4 / 7.31e−4|2.90e−4 / 2.79e−4|3.13e−4 / 2.74e−4|
|动态头|2.21e−4 / 2.14e−4|2.87e−4 / 2.13e−4|2.97e−4 / 2.33e−4|
|Actor|8.45 / 3.73|.00320 / .00445|.00320 / .00476|
|Critic|0 / 0|.0239 / .0334|.0239 / .0313|

Stop 两批联合范数 8.451、4.168，Actor 占平方和 99.94%、98.39%。Joint 为 8.450、3.771，Actor 占 99.95%、98.07%。Joint 感知梯度与 Actor 一起乘以约 0.118、0.265。Critic 独立裁剪。全局裁剪由 Actor 主导，Adam 有动量和自适应尺度，不能按上述比例推断参数变化。保留分模块、分损失相对梯度、裁剪前后范数、原始梯度和实际参数增量，未改动优化策略。

独立采集的第一批 320 条观测及控制前缀、GAE 和片段顺序一致。未裁剪时 Actor 和 Critic 梯度分别逐项相同。Joint 减 Stop 的各感知模块梯度与单独 Policy 反传的余弦最低 .9999938，残差对总梯度之比最大 4.92e−4。第一次更新后两组首帧头和动态头的参数差 L2 分别 1.330e−4、8.844e−5。因共用裁剪，Actor 更新相差 2.22e−7，Critic 更新完全一致。旧、新参数在边界同一观测的位姿差 ADD 为 Stop 0.314、Joint 0.317 µm。两组在 t=65 的控制首次分化，t=66 的实测触觉和真值已不同。第二批分别使用本组 round_31，更新差异包含不同状态、优势和动量历史。训练 −1 mm 的两组全程 ADD 分别 113.59 / 114.82 µm，+1 mm 的 130 步前缀 61.36 / 61.17 µm，未和完整回合混合统计。

### 独立确定性闭环与固定观测回放

分三个进程，各自从对应 checkpoint 恢复并全冻结，加载同一个独立基础 seed 1978002。每组三次均通过未插入交接，均在第 255 动作自然末帧满足 inserted，全部尝试和合法交接后均 3/3。共 2295 个实际动作，非法定位、非法渲染及保护失败均为 0。首次 inserted 仅记时。下表按 0、−1、+1 mm 顺序列出三次结果。深度取实体前导边缘最小深度，合力峰值取 net_N，区别于日志 EPISODE 的唇边力 lip_N。

|模型|首次 inserted 步|末深度 mm|末装配平移 mm|末装配角 °|接触合力峰值 N|最大抓持点滑移 mm|最大转动 °|
|---|---|---|---|---|---|---|---|
|初始|160 / 159 / 159|25.08 / 25.15 / 25.10|.704 / .698 / .669|1.540 / 1.564 / 1.784|.424 / .499 / .482|.048 / .111 / .041|.645 / .878 / .563|
|Stop|160 / 158 / 160|25.07 / 25.15 / 25.05|.555 / .674 / .690|1.575 / 1.490 / 1.773|.856 / .726 / .830|.204 / .232 / .232|.752 / .962 / .660|
|Joint|160 / 159 / 160|25.03 / 25.15 / 25.10|.726 / .725 / .663|1.810 / 1.848 / 1.606|.806 / .675 / .739|.229 / .124 / .210|.582 / .881 / .685|

先在动作前帧内计算，再按回合均值、同 seed 三偏移等权。位置为 µm，旋转为度。动态 ADD 对每个 CAD 点减去首帧误差。接触前含首帧，接触后始于首次正合力后的观测。静止误更新为相邻 GT ADD ≤1 µm 时的预测帧差，括号列出三回合对应帧对总数。抖动为全部相邻预测 ADD。TCP 列为相邻实发命令变化。

|模型|首帧 ADD|全程 ADD|动态 ADD|端中心|SO(3)|接触前 / 后 ADD|静止误更新|抖动|TCP µm / °|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|初始|87.161|92.113|29.713|213.034|.3354|92.73 / 92.01|2.272 (328)|10.786|1.886 / .000144|
|Stop|87.107|110.458|61.467|252.116|.3776|92.78 / 113.35|2.613 (196)|17.185|1.914 / .000161|
|Joint|87.099|90.337|29.399|208.940|.3296|92.71 / 89.93|2.423 (197)|13.137|1.907 / .000157|

|模型|抓持点 XYZ MAE|CAD 原点 XYZ MAE|三偏移绝对 ADD|三偏移动态 ADD|
|---|---|---|---|---|
|初始|23.18 / 3.47 / 11.17|208.17 / 25.93 / 12.50|66.68 / 101.52 / 108.15|30.14 / 35.01 / 23.98|
|Stop|21.66 / 6.84 / 19.16|220.57 / 87.82 / 20.65|54.67 / 169.60 / 107.10|31.31 / 117.50 / 35.59|
|Joint|22.70 / 3.36 / 11.62|204.40 / 24.27 / 11.92|58.15 / 106.93 / 105.93|27.55 / 28.57 / 32.07|

三组每档的初始真值、触觉和参考相同，首个控制就不同，下一帧状态分化。以下将五份权重分别回放在初始模型的 765 个动作前状态，保留原历史，不执行新命令。原模型逐项重现在线位姿、输入与动作均值。各列相对初始模型计算控制变化，KL 为原分布到新分布的均值。所有静态复检合法。

|固定观测|全程 ADD|动态 ADD|端中心|18D 输入差 L2|pre-tanh 均值差 L2|TCP 命令差 µm / °|KL|
|---|---:|---:|---:|---:|---:|---:|---:|
|初始|92.113|29.713|213.034|0|0|0 / 0|0|
|Stop 1|92.084|29.697|213.027|.00233|.00228|1.486 / .00030|.000212|
|Joint 1|92.076|29.695|213.018|.00218|.00228|1.486 / .00030|.000212|
|Stop 2|92.048|29.691|213.027|.00383|.00454|2.901 / .00047|.000849|
|Joint 2|92.035|29.691|213.001|.00384|.00448|2.830 / .00056|.000820|

两组固定观测全程 ADD 均变化不到 0.1 µm。Stop 在 −1 mm 闭环的动态误差明显增大，接触后绝对 ADD 达 182.01 µm，而在初始同档固定轨迹的全程 ADD 仅从 101.52 到 101.66 µm。闭环变化包含策略访问状态差异，不能只归因于权重导致的定位漂移。Joint 保住插入能力，三档平均合力峰值由 .468 升至 .740 N，抓持点最大滑移均值由 .067 升至 .188 mm，抖动也上升。一次独立 seed 无法推断成功率提升、稳定优势或长期安全裕度。

训练 / 评价每个动作前状态，先验 CAD 渲染分别 40.51 / 40.44 ms，双路 Encoder 7.57 / 7.62 ms，动态读出及重建 .46 / .45 ms，合法性复检 1.92 / 1.94 ms，含首帧摊销合计 50.56 / 50.53 ms。主要在线感知开销为 CAD。评价三组各三次采集共约 597 s。

### 计算与交接

单环境 RTX 4090 D，训练采集本身 Stop 164.82 s，Joint 166.02 s，含交接及观测，扣除中途更新、重建和独立复核。在线重建分别 86.6 / 88.6 ms，独立 66 帧全前缀重渲染和回放约 2.97 s。四批每批检查 GAE 和整批重放 2.31–2.48 s，策略及辅助前向 3.19–3.48 s，合并反向 8.02–8.95 s，分阶段拆损失的额外反向 25.85–36.56 s。两套 Adam 合计首步 20.34–20.75 ms，第二步 1.11–1.53 ms。采集与整批检查的 PyTorch 峰值分配约 179–202 MB，更新阶段约 1.74–1.75 GB，不含 Kit 等框架外显存。

后续需要在独立环境状态下验证并行前缀和不同步 reset、合批与单槽概率一致性、活跃回合切换权重的开销、多个 minibatch 后的 KL 停更和长周期漂移。完整分损失反传成本应与常规 PPO 分开预算。此次没有测试多环境吞吐量、额外裁剪方式或新 Encoder。不能按单槽峰值直接推算并行上限。

归档根目录 `J=$HOME/.cache/pose_while_inserting/joint-ppo`，`Y=$J/joint-memory-ppo-multibatch-v1`。大文件留在远端，默认部署路径、原始权重、奖励及判据未改。直接读 `$Y/manifest.json`、各进程日志、`{stop,joint}/run.json`、`evaluation/{initial,stop,joint}/run.json`。每次抓持有 attempt.json、record.json、rollout_*.npz、behavior.npz、timing.json，跨批次保留 cut 副本、boundary.json、rebuild.json 与 rebuild.npz。训练组各存 round_31.pt、round_32.pt 和 joint.pt 链接，batch1、batch2 各存 GAE、整批与片段检查、逐阶段梯度、原始梯度张量、优化器更新与耗时。根目录 adam、boundaries、prefix、first_update、changes、gradients、conflict、costs、episodes、fixed、times 各 CSV 和 curves/ 提供复查入口。

已执行顺序为项目根目录下在 pose2insert 中设置 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2`，通过 `python -u scripts/joint_memory_multibatch.py` 依次传入 `plan`、`train stop`、`train joint`、`eval initial`、`eval stop`、`eval joint`、`report`。plan 独占创建目录，train 启动真实物理采集并更新独立模型，eval 启动独立冻结物理评价，report 加载 Kit 做固定观测和静态复检并写统计。**上述预算已结算，查结果直接读归档，不重跑这些命令。**

## 感知、Actor 与闭环轨迹归因（joint-memory-pose-policy-attribution-v1）

2026-12-16 采集，12-17 核验，接续 `876867a`。**旧轨迹上，Stop 的 −1 mm 异常跟随接触后的物理状态。固定输入时命令变化主要来自 Actor。新闭环的力、滑移和成功率对两者的组合都敏感。** 没有训练、PPO 更新或奖励修改。下文物理结果均指 Isaac Sim。

### 模型、身份与证据范围

统一目录 `J=$HOME/.cache/pose_while_inserting/joint-ppo`。P 是共享 Encoder、双路 30 帧历史、首帧与动态六维头和固定先验，A 是含 log-std 的完整 18D Actor。恢复值对应以下文件。

|记号|相对 J 的文件|
|---|---|
|P0、A0|`joint-memory-ppo-update-v1/round_30.pt`|
|PS、AS|`joint-memory-ppo-multibatch-v1/stop/round_32.pt`|
|PJ、AJ|`joint-memory-ppo-multibatch-v1/joint/round_32.pt`|

模型全冻结，使用原来的实际双侧 RGB、21D low、校准、参考、实发动作历史。Actor 输入为预测装配误差、参考误差和上一实发 TCP 动作，Plug→TCP 力臂与 Actor 使用同一接受位姿。GT 只进入原有评价、奖励、保护和特权价值路径。混合权重只在评估进程内加载，不写出新 checkpoint。每次重置独立历史，每组检查模型和优化器状态未改变。未使用单次诊断更新的 31、历史失败的 58 或离线时序消融权重。

### 既有 1978002 的交叉感知回放

9 条固定轨迹各 255 个动作前状态。对每套 P 从原始触觉与逐帧同条件固定先验渲染 **RGB** 重新计算首帧、动态锚点、观测及参考历史。没有复用其他模型的特征。27 次感知回放、81 次同帧控制计算。原组合重放 2295 帧的位姿、18D 输入、动作均值与原 Plug 命令逐项一致。独立重建力臂与 TCP 的最大归一化命令差 7.92e−9，原阈值 2e−6。候选全部合法，未执行或写回反事实动作。

|原物理轨迹|P0 ADD µm|PS ADD µm|PJ ADD µm|PJ−PS µm|
|---|---:|---:|---:|---:|
|初始|92.1130|92.0481|92.0347|−.0134|
|Stop|110.5580|110.4580|110.4532|−.0048|
|Joint|90.4439|90.3458|90.3367|−.0092|

三档等权。PJ 对 PS 在三个来源的均值略低，按单条轨迹只改善 6/9，三个 0 mm 均略高。九条平均 ADD、动态 ADD、端中心差分别为 −0.0091、−0.0018、−0.0130 µm。只涉及一个已使用过的基础 seed，没有支持实际感知优势的充分证据。

![固定观测 ADD 交叉矩阵](assets/joint-memory-pose-policy-attribution-v1/01_add.png)

令 M(s,p) 表示固定来源 s 用模型 p 的回合误差。基准格为 M(0,0)，模型差取 M(0,p)−M(0,0)，轨迹差取 M(s,0)−M(0,0)，余项为 M(s,p)−M(s,0)−M(0,p)+M(0,0)。另存平衡 3×3 总均值、行列离均差及剩余交互。轨迹差包含接触、滑移、闭环反馈及物理差异，不能单独归于 Actor。交互不再分摊。

|ADD 相对初始，µm|合计|模型|轨迹|交互|
|---|---:|---:|---:|---:|
|Stop 三档|+18.345|−.065|+18.445|−.035|
|Joint 三档|−1.776|−.078|−1.669|−.029|
|Stop −1 mm|+68.088|+.140|+68.050|−.103|
|Joint −1 mm|+5.414|+.118|+5.349|−.053|

### −1 mm 异常的时序证据

三个感知模型回放 Stop 的 −1 mm 分别为 **169.567 / 169.604 / 169.597 µm**。在初始同档轨迹，PS 为 101.656 µm，P0 为 101.516 µm。以下为各来源用其自身权重。前帧为首次正合力动作及此前的动作前观测，接触段从其后观测至首次 inserted 动作，之后从下一观测开始。峰值窗口为峰值动作前后各 5 个动作，峰前均值不含峰值动作。位姿单位为 µm。

|来源|接触前 ADD|接触段 ADD / 动态 ADD|首次 inserted 后 ADD|峰前 / 峰附近 ADD|接触段 Rx / Ry MAE °|抓持点 Z MAE，接触段|
|---|---:|---:|---:|---:|---:|---:|
|初始|93.59|124.57 / 52.24|75.27|93.84 / 115.62|.061 / .491|5.43|
|Stop|94.16|233.60 / 174.41|117.12|81.39 / 127.89|.399 / .704|48.20|
|Joint|94.21|102.87 / 20.90|116.91|93.45 / 103.74|.042 / .421|6.55|

|来源|首次接触 / 峰值 / 首次 inserted 动作|有接触的动作数|net / lip 峰值 N|峰前 Plug Z / TCP 横向 µm|峰值动作前→后抓持点位移 mm|末帧 Fixture 横向 / 轴向 mm|
|---|---|---:|---:|---:|---:|---:|
|初始|37 / 39 / 159|154|.499 / .463|−391.11 / 6.38|.0545→.1107|.676 / .174|
|Stop|36 / 39 / 158|202|.726 / .674|−395.60 / 3.51|.1319→.2317|.651 / .176|
|Joint|36 / 38 / 159|219|.675 / .609|−398.03 / 3.87|.0388→.1240|.708 / .156|

Stop 第 39 个动作 TCP Z 指令 −390.05 µm，实际 Plug 原点 Fixture Z 只从 19.272 降到 19.239 mm，初始同序动作从 19.243 降到 19.029 mm。第 40 个动作后 Stop 手内转角约 .554°，初始 .217°，Joint .313°。第 90 个动作后 Stop 抓持点 Z 相对交接为 −49.9 µm，Rx 为 +.477°。接触受阻、夹内位移与旋转变化伴随持续估计困难。动力学分化后不同来源的同一步号不代表同一状态，无法凭三条轨迹唯一识别哪个接触事件导致误差。

![1978002 的 −1 mm 时序](assets/joint-memory-pose-policy-attribution-v1/03_minus.png)

### 同帧交叉控制

以下变化统一相对同一帧 P0+A0，先按回合再等权平均。平移与旋转分别取命令差的向量范数，Z 为有符号差，沿负 Z 推进。KL 为基准高斯到对应 pre-tanh 高斯。原 0.99 饱和阈值下 Plug、TCP 饱和及力臂映射缩放均为 0。动作为每步目标增量，不代表实际物体运动。

|P+A|18D 输入差|均值差|Plug 平移 µm|TCP 平移 µm|TCP Z µm|TCP 横向 µm|旋转 °|KL|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|P0+A0|0|0|0|0|0|0|0|0|
|P0+AS|0|0.0045524|3.1148|2.9063|-2.4114|1.5871|0.00046682|0.0008512|
|P0+AJ|0|0.0044852|3.0047|2.8365|-2.4151|1.4502|0.00056105|0.00082195|
|PS+A0|0.0039351|5.9034e-06|0.0043511|0.0042008|0.0017469|0.0023104|7.4983e-07|1.104e-09|
|PS+AS|0.0039351|0.0045503|3.1133|2.9049|-2.4096|1.5871|0.00046671|0.00085083|
|PS+AJ|0.0039351|0.0044832|3.0031|2.835|-2.4133|1.4502|0.00056096|0.00082158|
|PJ+A0|0.004021|5.9886e-06|0.0044033|0.0042649|0.0019182|0.0023981|7.8176e-07|1.1317e-09|
|PJ+AS|0.004021|0.0045502|3.1132|2.9048|-2.4095|1.5871|0.00046673|0.00085082|
|PJ+AJ|0.004021|0.004483|3.003|2.8349|-2.4132|1.4503|0.00056098|0.00082157|

仅替换 AJ 使接触前 Plug Z 平均再推进 5.159 µm，AS 为 5.139 µm，单换 PJ、PS 的变化均小于 .001 µm。峰前 5 动作，单换 AJ / AS 分别再推进 4.889 / 4.867 µm。相邻 TCP 平移变化从基准 1.888 µm 到单换 AJ 的 1.909 µm，单换 PJ 为 1.888 µm。**对固定状态的控制差，Actor 参数变化占主导。** 真实力必须另看闭环。逐帧向量先作差再取范数，不能把范数直接相加当成联合效应。

![九种组合的固定观测控制变化](assets/joint-memory-pose-policy-attribution-v1/02_control.png)

### 接触、夹内运动与实际奖励

按 [ppo_env.py](source/pose_while_inserting/pose_while_inserting/ppo_env.py) 的 Plug–Socket 接触视图，net_N 是各物理子步法向合向量加摩擦合向量后取模，再取本动作峰值。lip_N 为各接触点法向力绝对值之和的子步峰值，非独立孔沿区域筛选。两种峰值未必同一子步。首次正合力从 1 起计。active_actions 为有正合力的动作数，span_actions 为首末正合力之间的动作跨度（含端点）。动作频率 48 Hz，每动作至多 5 个 240 Hz 子步。旧 −1 mm 覆盖正合力的动作窗口合计约 3.21 / 4.21 / 4.56 s。没有连续子步力，不能恢复精确接触时长或冲量。

滑移以交接手内抓持点 g=p+R(0,0,.0395 m) 到当前 g 的欧氏距离衡量，转角为相对交接朝向的 SO(3) 测地距离。报告可见观测序列的峰值，含动作后末观测。保护在每物理子步检查 0.60 mm、2°，单列触发原因。几何预测只用执行过的动作前帧，包括完整 CAD、插入端、抓持点与原点 XYZ、左乘旋转分量、测地误差、静止时 GT 相邻 ADD ≤1 µm 的预测变化、全部相邻预测和同点误差变化。

原协议选用 [AlignmentReward](source/pose_while_inserting/pose_while_inserting/blind_00015.py)。逐动作复核归档回报等于 SAPU 加权 SDF 分数变化、三项装配代价进展及 Capture、首次联合对齐、末步成功事件之和。总和误差 ≤1e−9，不重复加入 dense_reward 和其他日志量。三档旧轨迹的平均回合累计值如下。

|来源|SDF 进展|轴向|横向|旋转|Capture / 对齐 / 成功|总回报|峰值 N|最大位移 mm|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|初始|.415|13.093|−.224|−.216|1 / 0 / 10|24.067|.468|.067|
|Stop|.429|13.083|−.182|−.210|1 / 0 / 10|24.120|.804|.222|
|Joint|.411|13.090|−.232|−.267|1 / 0 / 10|24.002|.740|.188|

回报主要追踪装配进展和末帧成功，保护失败会提前终止。安全范围内的合力峰值和手内滑移没有独立代价。旧 Stop 以更高峰值和滑移换得的回报仍略高，说明相似回报不保证相近接触质量。未改变奖励。

### 四个新 seed 的独立冻结闭环

检查 223 份清单、reset 和历史表后锁定 1979000–1979003。A、B、C、D、E 各用独立单环境进程，组内按 seed 递增，再按 0、−1、+1 mm 顺序一次性尝试。原孔口任务、未插入合法交接、重力、保护、OSC、动作尺度与自然第 255 动作末帧 inserted 判据不变。共 60 次、13,634 个实际动作，全部合法交接，50 次成功，9 次滑移保护，1 次到时未插入。无重试、补样、非法定位、非法渲染、过载或手部碰撞。

|组|组合|全部 / 合法后成功|0 / −1 / +1 成功数（各 4 次）|首帧 / 全程 / 动态 ADD µm|端中心 µm|合力峰值 N|抓持点峰值 mm|手内转角峰值 °|末平移 mm / 旋转 °|回报|
|---|---|---|---|---|---:|---:|---:|---:|---|---:|
|A 初始|P0+A0|11/12，11/12|3 / 4 / 4|64.42 / 93.91 / 54.31|161.54|.791|.266|.897|2.155 / 1.325|22.69|
|B Stop|PS+AS|9/12，9/12|4 / 2 / 3|64.16 / 113.69 / 74.49|208.63|.861|.300|.944|4.350 / 1.426|19.79|
|C Joint|PJ+AJ|9/12，9/12|2 / 4 / 3|64.21 / 89.38 / 49.82|161.28|.822|.272|.911|5.260 / 1.272|19.40|
|D 单换感知|PJ+A0|9/12，9/12|3 / 3 / 3|64.28 / 114.85 / 79.59|228.17|.741|.248|1.108|3.517 / 1.453|20.21|
|E 单换 Actor|P0+AJ|12/12，12/12|4 / 4 / 4|64.42 / 84.56 / 50.97|162.64|.814|.238|.763|.676 / 1.318|24.29|

![五组定位与接触质量](assets/joint-memory-pose-policy-attribution-v1/04_closed.png)

每个条件内 10 个组间配对，共 120 对。90 对交接时手内真值和 RGB 一致，30 对在动作前就有差异，最大交接真值 ADD 差 .977 µm。差异涉及 1979001 的 ±1、1979002 三档和 1979003 的 0 mm。全部配对的首个 pre-tanh 均值与 TCP 命令均已分化。A 与 E 所有 12 对交接的真值、RGB、位姿估计与 Actor 输入一致，首次命令不同。详见 prefixes.csv，字段为首个不相等的零基下标，未分化时记共同长度。保留全部条件，不能将物理结果当成完全相同初态下的确定性因果效应。

主要定位指标包含各次实际执行前缀。失败回合可能少经历后续难定位状态。另作事后长度敏感性核对，按各 seed 和偏移的五组共同最短长度统计，每组 1826 个动作前帧。A/B/C/D/E 的等权 ADD 为 79.91 / 87.62 / 85.58 / 81.23 / 77.05 µm，端中心 133.10 / 149.35 / 145.98 / 144.49 / 134.94 µm。C−B 的 ADD 从 −24.31 缩小到 −2.05 µm，C−A 从 −4.53 变成 +5.67 µm。该检查仅控制统计时长，轨迹仍访问不同物理状态。

<details>
<summary>逐 seed 和逐偏移结果、最差案例及全部失败</summary>

每格为成功数 / 全程 ADD µm / 合力峰值 N / 抓持点最大位移 mm，各指标按回合均值汇总。seed 行各 3 次，偏移行各 4 次。

|条件|A|B|C|D|E|
|---|---|---|---|---|---|
|1979000|3 / 83.01 / 0.507 / 0.074|3 / 87.41 / 0.501 / 0.071|3 / 86.59 / 0.576 / 0.085|3 / 85.23 / 0.406 / 0.071|3 / 86.19 / 0.726 / 0.094|
|1979001|3 / 135.17 / 1.118 / 0.444|1 / 124.85 / 1.414 / 0.495|1 / 117.73 / 1.297 / 0.532|2 / 172.49 / 1.040 / 0.408|3 / 103.85 / 1.101 / 0.385|
|1979002|2 / 120.23 / 1.258 / 0.484|2 / 206.54 / 1.231 / 0.581|2 / 115.30 / 1.106 / 0.425|1 / 164.97 / 1.241 / 0.449|3 / 111.70 / 1.149 / 0.430|
|1979003|3 / 37.23 / 0.281 / 0.062|3 / 35.95 / 0.301 / 0.054|3 / 37.91 / 0.308 / 0.047|3 / 36.70 / 0.276 / 0.063|3 / 36.49 / 0.281 / 0.042|
|0 mm|3 / 119.77 / 0.742 / 0.319|4 / 59.02 / 0.857 / 0.297|2 / 61.52 / 0.781 / 0.295|3 / 110.60 / 0.804 / 0.254|4 / 50.13 / 0.755 / 0.209|
|−1 mm|4 / 70.87 / 0.825 / 0.227|2 / 88.19 / 0.927 / 0.326|4 / 86.61 / 0.760 / 0.251|3 / 81.04 / 0.644 / 0.225|4 / 80.78 / 0.908 / 0.264|
|+1 mm|4 / 91.08 / 0.805 / 0.253|3 / 193.86 / 0.800 / 0.277|3 / 120.02 / 0.924 / 0.270|3 / 152.90 / 0.775 / 0.264|4 / 122.77 / 0.780 / 0.240|


最差全程 ADD 为 B 的 1979002 +1 mm，439.01 µm，仍然成功插入。最大合力峰值为 B 的 1979001 −1 mm，1.529 N。最大抓持点位移为 C 的 1979001 0 mm，.6006 mm。各指标分组最差见 worst.csv。

|组|seed|偏移 mm|终止动作|结果|峰值位移 mm / 转角 °|
|---|---|---:|---:|---|---|
|A|1979002|0|98|滑移保护|0.54112 / 2.143|
|B|1979001|−1|52|滑移保护|0.58605 / 2.161|
|B|1979001|+1|121|滑移保护|0.43666 / 2.033|
|B|1979002|−1|48|滑移保护|0.60002 / 0.612|
|C|1979001|0|56|滑移保护|0.60058 / 0.765|
|C|1979001|+1|45|滑移保护|0.45742 / 2.149|
|C|1979002|0|46|滑移保护|0.47051 / 2.040|
|D|1979001|0|255|到时未插入|0.43236 / 1.556|
|D|1979002|−1|114|滑移保护|0.40435 / 2.082|
|D|1979002|+1|49|滑移保护|0.50498 / 2.027|

</details>

### 配对归因

同一 seed 与偏移内作差，交互使用四个完整格。先对同 seed 的配对偏移等权，再对 4 个 seed 等权。以下均为行名方向的原量纲差，成功为百分点。括号是改善 / 持平 / 恶化 seed 数，误差、力和滑移降低为改善。交互的计数仅描述符号。

|对照|全程 ADD µm|端中心 µm|峰值 N|滑移 mm|末平移 mm|末转角 °|成功百分点|
|---|---|---|---|---|---|---|---|
|D-A|+20.940 (1/0/3)|+66.630 (1/0/3)|-0.050 (4/0/0)|-0.018 (3/0/1)|+1.361 (1/0/3)|+0.127 (1/0/3)|-16.7 (0/2/2)|
|E-A|-9.350 (3/0/1)|+1.092 (2/0/2)|+0.023 (2/0/2)|-0.028 (3/0/1)|-1.480 (3/0/1)|-0.007 (2/0/2)|+8.3 (1/3/0)|
|C-E|+4.823 (0/0/4)|-1.352 (2/0/2)|+0.007 (2/0/2)|+0.034 (2/0/2)|+4.584 (2/0/2)|-0.046 (2/0/2)|-25.0 (0/2/2)|
|C-D|-25.466 (2/0/2)|-66.890 (3/0/1)|+0.081 (1/0/3)|+0.024 (2/0/2)|+1.743 (3/0/1)|-0.181 (4/0/0)|+0.0 (1/2/1)|
|C-D-E+A|-16.117 (3/0/1)|-67.982 (3/0/1)|+0.057 (2/0/2)|+0.053 (1/0/3)|+3.223 (1/0/3)|-0.174 (4/0/0)|-8.3 (0/3/1)|
|C-B|-24.307 (3/0/1)|-47.342 (3/0/1)|-0.040 (2/0/2)|-0.028 (2/0/2)|+0.910 (3/0/1)|-0.154 (3/0/1)|+0.0 (0/4/0)|

![闭环配对差及交互项](assets/joint-memory-pose-policy-attribution-v1/05_contrasts.png)

- **感知和轨迹。** C 与 B 每个 seed 的成功数都相同，失败的偏移不同。ADD 差的 seed 中位数为 −3.97 µm，1979002 为 −91.24 µm，该 seed 的 B 在 +1 mm 成功但误差很大。结合固定观测和共同长度核对，无法从全程均值推断 PJ 本身显著优于 PS。
- **仅换 Actor。** 固定 P0 时 E 比 A 多成功一次，增量全部来自 1979002。换 AJ 后，合力峰值在 P0 和 PJ 下平均分别增加 .023 和 .081 N，前者两个 seed 上升、两个下降，后者三个上升。抓持点位移分别变化 −.028 和 +.024 mm。命令推进变强提供了一个可能的受力机制，但不足以解释所有滑移和峰值差异。
- **仅换感知。** 固定 A0 时 D 比 A 在四个 seed 的峰值力都更小，手内转角峰值都更大，少成功两次。固定 AJ 时 C 比 E 各 seed 的 ADD 都更高，少成功三次，平均滑移增加 .034 mm。不同 Actor 下的方向不一致。没有单换 PS 或 AS 的新闭环，无法独立识别 Stop 的两项闭环贡献。
- **交互。** ADD 和端中心误差出现负交互，同时合力峰值、滑移和末平移误差出现正交互，成功率交互为 −8.3 个百分点。没有观察到各项一致改善的协同。四个独立 seed 只作机制检查，多项对照不作总体显著性推断，不能据此选部署组合。权重交叉也不能代替独立训练。
- **联合训练判断。** 上轮两批接触阶段 Policy 与 Pose 梯度余弦为 −.682 / −.244，Actor 占联合梯度平方和 99.95% / 98.07%。本轮完全冻结，不能判定梯度冲突处理或裁剪修改是否有益。已有连续更新和固定观测复核能力，仍需在扩展前验证并行跨批次重建与长程稳定性。后续如获授权，Frozen、Stop、Joint 应从同一起点独立 on-policy 采样，预先规定成功、保护终止、接触质量和位姿漂移的检查规则，并保留固定状态及相同观察长度的对照。本轮没有启动后续训练。

### 归档和复核

在 rlc123 的实际仓库中使用原 pose2insert 环境和 RTX 4090 D。原始数据和日志约 1.6 GiB，留在工作站。以下仅核验已有归档，不采集、不写入模型。

```bash
cd /home/rlc123/pose_while_inserting
source ~/anaconda3/etc/profile.d/conda.sh
conda activate pose2insert
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
Z=$HOME/.cache/pose_while_inserting/joint-ppo/joint-memory-pose-policy-attribution-v1
cat "$Z/queue.log" "$Z/checks.csv"
python -u scripts/joint_memory_attribution_results.py verify
```

- `manifest.json` 固定模型路径、场景、偏移、尝试顺序及比较。`history/<来源>_<偏移>/` 下 physical.npz、各 P 和 P+A 的 npz 保存逐帧结果，原始输入在上一轮 evaluation 目录。checks.csv、replay.csv、effects.csv、historical.csv 分别给出同模型检查、分阶段几何、归因、接触及回报。commands.csv、command_means.csv、command_effects.csv 给出同帧控制与交叉差。
- A 至 E 各目录含 run.json 和逐次尝试的 attempt.json、record.json、timing.json、rollout_<seed>.npz、behavior.npz。原 record 的 arm 为继承的历史动态分支 D，实验分组以 model、所在目录与 episodes.csv 的 arm 为准。`closed/` 保存逐帧派生量。prefixes.csv 记录初态和首次分化。episodes.csv、arms.csv、pairs.csv、seeds.csv、contrasts.csv、worst.csv 保留全部尝试、分组、逐偏移配对、逐 seed、汇总差和最差值。
- 已执行的写入入口为 [joint_memory_attribution.py](scripts/joint_memory_attribution.py) 的 plan（独占新目录）、replay（离线重放），再用 [joint_memory_attribution_results.py](scripts/joint_memory_attribution_results.py) 的 offline 核对并写 offline_ok.json。前者的 physical 加 A 至 E 单个组名**实际启动物理采集**，各自独立进程。后者的 closed 和 figures 生成统计和图，可能重写派生结果。各阶段用 `python -u`，标准输出与错误分别合并至 replay.log、offline.log、各组名.log、closed.log、figures.log，由 queue.log 记录闭环顺序。五图同步到仓库同名 assets 子目录。全部预算已消费，不重跑队列。

## joint-memory-ppo-controlled-training-v1

2026-12-17 至 18 日，单环境 Isaac Sim 受控持续训练，RTX 4090 D，pose2insert。**原始和七个完整末轮模型在六个独立评价 seed 的 144 次尝试全部插入。Joint 在可配对重复上比 Stop 的闭环 ADD 低 7.71 µm，但接触力峰值高 0.066 N。固定相同观测后 ADD 仅差 0.041 µm。** 插入成功率已饱和，更新后各组闭环几何精度均低于初始模型。暂不据此放大训练或替换部署。

### 初始化与训练控制

使用 `$HOME/.cache/pose_while_inserting/joint-ppo/joint-memory-ppo-update-v1/round_30.pt`（I）。逐项核对原孔口从零第 30 轮 Encoder、Actor、Critic、两套 Adam 对应状态、随机状态和累计记录。起点累计 123,760 动作，Actor 和 Critic 已更新 830 和 8,372 步。恢复原归一化与 log-std，感知组起点无 Adam 动量。核对 217 抓持先验、连续 B 的 current_B_fixed 和 D 五折有效系数平均。未加载 31、32、58 轮或时序消融权重。

双侧 RGB、21 维本体和实发动作历史与同帧先验 CAD 渲染分别经过共享 CNN、空间 Transformer 和两层 Cross-Attention。双路独立保留 30 帧，396×128 空间差分排除机器人 token，动态头再减本回合首帧差分。无偏置双头输出抓持点平移和 TCP 左乘旋转向量，按 39.5 mm 力臂精确重建。18D Actor 由预测装配误差、参考误差和上次实发 TCP 动作构成，Plug→TCP 使用同一预测。GT 仅参与原监督、Critic、奖励、保护和评价。未改部署、奖励、成功或保护规则。

- F 冻结感知参数、buffer 和优化器状态，保持在线估计。S 仅以 Pose 和 SDF 更新感知，在 Actor 前截断策略到位姿的梯度。J 另允许 PPO 经显式预测位姿回传。三组独立更新 Actor 和 Critic，单环境各自重新采集。
- 感知、Actor、Critic 学习率依次为 1e−6、3e−5、3e−4。几何权重 1、旋转系数 2000、SDF 权重 0.5。γ=0.99，GAE λ=0.95，clip=0.2，target KL=0.01。Actor 与感知联合全局裁剪至 1，Critic 单独至 1。策略和价值各 4 epoch，名义 minibatch 为 256/64。TBPTT 片段最长 8，保留短尾，批内打乱一次。KL 超过 0.015 时不执行该策略步和剩余策略步，价值更新继续。
- 训练 seed 1980000–1980011 每四个一组，组内每个 seed 的 0、−1、+1 mm 顺序按重复和 seed 序号循环移位。恢复 RNG 后按重复指定探索流 621001–621003，每批打乱流为 632001 + 10×(重复号−1) + 批号−1。同重复匹配随机条件，实际回合分界允许变化。执行顺序 F1、S1、J1、S2、J2、F2、J3、F3、S3。评价先 I 再按相同顺序取完整末轮，独立进程、确定性预测控制，1980012–1980017 每个按 0、−1、+1 mm。
- 行为分布、采样的原始 Plug 动作、旧 log-prob、GAE 和价值目标固定。非终止批边界以更新前 Critic bootstrap。每次访问片段用当前权重从原始前缀重算双路观测、首帧和锚点，保留首帧梯度。跨批不重置物理、奖励、保护、参考或实发历史。25 次跨批延续中 17 次重建感知，8 次冻结保留，均核对原始输入重放。

### 预算和实际更新

每次训练最多 12 次尝试、4 批各 480 动作。表中平移和旋转列为滑移保护终止数。截断不计成败。策略步按批列出，Critic 每完整批 32 步。

|运行|尝试|合法|成功|平移|旋转|预算截断|动作|策略步|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|F1|12|9|6|1|2|0|1719|8/8/5|
|S1|12|9|5|0|4|0|1648|8/8/8|
|J1|9|9|7|0|1|1|1920|8/8/7/8|
|S2|11|11|6|1|3|1|1920|5/8/8/6|
|J2|10|10|6|1|2|1|1920|5/8/8/8|
|F2|11|11|6|1|3|1|1920|5/8/8/8|
|J3|8|8|7|0|0|1|1920|8/7/8/8|
|F3|8|8|7|0|0|1|1920|8/7/8/8|
|S3|8|8|6|0|1|1|1920|8/7/8/8|

89 次尝试，83 次合法，56 次成功，20 次滑移保护，7 次预算截断。F1 和 S1 的 1980003 三档均未通过交接，12 次用尽，各完成三批，剩余 279 和 208 动作只存档。未追加尝试或用 round_33 替换末轮。共采集 16,807/17,280 动作，16,320 条进入 34 个完整批次。策略和价值分别使用 61,059 和 65,280 个样本次，实际执行 254 和 1,088 步，9 批触发策略 KL 停更。整批 log-prob 最大误差 2.38×10⁻⁶，逐步重建及首 minibatch 为 0，均严格小于 0.001。后续访问允许 ratio 改变。F/S/J 批均 KL 0.00405/0.00395/0.00422，样本裁剪率 5.16/5.26/5.37%。各批的实际次数、损失及裁剪见 batches.csv 与 batch*/policy.csv。

![训练损失、KL 与概率裁剪](assets/joint-memory-ppo-controlled-training-v1/01_training.png)

### 冻结闭环与配对差值

评价 I 18/18、F 36/36、S 36/36、J 54/54，合计 144/180 个预算名额，其余 36 个对应缺失的两个末轮。全部合法且第 255 个动作自然末帧 inserted，滑移、碰撞、过载、超时均为零。36,720 个实发动作。每个条件下模型间初始 GT 与 RGB 相同，首动作已有控制差异。全程和共同最短前缀均为 255，二者 ADD 相同。按回合、同 seed 的三档、独立 seed 和训练重复等权，连续帧不独立。下表 I 只计一次，**F/S/J 均限共同重复 2、3**。J1 另列。误差和抖动用 µm，旋转用度。静止指相邻 GT ADD ≤1 µm，此时的预测变化为静止误更新。

|组|首帧 ADD|全程 ADD|动态 ADD|插入端|SO(3)|接触 ADD|动作 30–70 ADD|静止误更新|相邻预测变化|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|I|56.98|66.85|29.78|105.40|0.146|60.34|56.37|2.94|9.81|
|F|56.98|96.34|63.96|190.86|0.276|91.35|68.72|2.99|15.47|
|S|54.57|89.70|59.96|177.25|0.257|82.21|55.25|2.82|14.34|
|J|54.52|81.99|52.82|152.74|0.222|81.13|61.23|2.84|17.12|

|组|抓持点 XYZ MAE µm|CAD 原点 XYZ MAE µm|Rx/Ry/Rz MAE °|相邻误差变化 µm|
|---|---|---|---|---:|
|I|47.41/2.46/5.74|93.91/29.10/5.76|0.039/0.127/0.027|8.01|
|F|48.44/3.57/7.59|179.30/34.88/7.59|0.047/0.257/0.033|13.02|
|S|44.59/2.88/6.24|167.84/31.21/6.22|0.042/0.241/0.030|12.07|
|J|45.20/3.26/7.75|140.95/34.04/7.78|0.046/0.201/0.036|14.62|

|组|首次 inserted 步|深度 mm|末平移 mm|末旋转 °|合力峰值 N|30–70 峰值 N|最大抓持点位移 mm|最大手内旋转 °|累计奖励|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|I|162.33|24.91|0.755|1.77|0.344|0.115|0.078|0.789|23.961|
|F|162.42|24.50|1.073|3.50|0.499|0.315|0.134|1.218|22.986|
|S|156.75|24.80|0.828|3.38|0.399|0.068|0.081|1.188|23.216|
|J|161.83|24.55|1.021|3.05|0.465|0.219|0.110|1.071|23.185|

峰值和最大运动均先取回合极值再平均。只读保护检查记录训练 84,007、评价 183,600 个物理子步。接触峰值为合力幅值，不能当冲量。各组 Capture、联合对齐、末步奖励分别为 1、0、10。按 I/F/S/J，SDF 进展 0.411/0.355/0.370/0.346，轴向 13.002/12.819/12.965/12.849，横向 −0.164/−0.205/−0.185/−0.210，旋转 −0.288/−0.983/−0.934/−0.800。成功相同仍有明显接触质量差异。

|ADD 差 µm|重复 2|重复 3|平均|六个评价 seed 中改善数|
|---|---:|---:|---:|---:|
|J−S 主对照|−13.88|−1.54|−7.71|4|
|J−F|−30.96|+2.25|−14.35|6|
|S−F|−17.07|+3.79|−6.64|5|

J−S 按 1980012 至 1980017 为 +3.08、+2.26、−16.10、−15.31、−7.71、−12.49 µm，中位数 −10.10。按 0、−1、+1 mm 为 −13.54、−15.66、+6.07 µm。插入端 −24.51 µm，接触至首次 inserted 的 ADD 仅 −1.08 µm（三好三差），抓持点最大位移 +0.029 mm，手内旋转 −0.117°。合力峰值 +0.066 N，两次分别 +0.196 和 −0.065 N。J1 单独为 ADD 86.55、动态 51.51、插入端 165.08 µm、峰值 0.324 N。overall.csv 中 J 三重复 ADD 83.51 µm，较 I 高 16.66 µm。共同重复上 F/S/J 较 I 分别高 29.50/22.86/15.15 µm。成功率无区分力，不能据此推断普遍优势。

![全部尝试和成功分母](assets/joint-memory-ppo-controlled-training-v1/03_outcomes.png)
![物理子步极值分布](assets/joint-memory-ppo-controlled-training-v1/04_contact.png)
![各末轮的定位与装配表现](assets/joint-memory-ppo-controlled-training-v1/07_pose_insert.png)

### 固定观测与历史干预

预锁两批实验的 1978002 初始 0 mm 正常、Stop −1 mm 受阻，以及归因实验的 C 1979001 0 mm 平移滑移、D 1979002 −1 mm 旋转滑移。四条旧轨迹来自三个基础 seed。按同 seed 内轨迹等权后再对 seed 等权。I 和 34 个批末 checkpoint 各自从原始前缀及归档参考图重建两路 Memory、首帧和动态轨迹，重算 Actor 输入和力臂。未执行反事实命令，未写回历史或据此选模。

|组|首帧 ADD|全程 ADD|动态 ADD|插入端|仅感知 ΔTCP|仅 Actor ΔTCP|同时 ΔTCP|相对 I 的策略 KL|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|I|65.40|106.701|86.131|211.457|0|0|0|0|
|F|65.40|106.701|86.131|211.457|0|42.824|42.824|0.1564|
|S|64.02|106.122|85.906|211.360|0.031|45.508|45.507|0.1517|
|J|63.97|106.081|85.949|211.293|0.031|53.037|53.037|0.1391|

长度均为 µm，ΔTCP 为相对 I 的同帧平移命令差范数。KL 跨四批衡量对初始策略的偏离，不能套用单批停更线。F 的固定定位完全不变，但闭环 ADD 高出 29.50 µm。S 的持续几何监督带来约 0.58 µm 固定观测收益，J 在其上仅再降 0.041 µm，动态 ADD 还略高。实测命令变化主要来自 Actor。闭环定位变化与访问到的运动和接触状态相关。不同轨迹及模块相互作用的具体份额无法通过两张表相减识别。

只对 I 和完整末轮额外干预过去实测 RGB。在空间 Transformer 前组合图像与对应时刻的本体 token。固定当前帧、原实发历史和各帧 CAD，重复当前图或在有效过去内做一次固定乱序（种子 642311 加案例索引的独立组合）。接触至首次 inserted 的动态 ADD 如下。

|组|真实 µm|重复当前 µm|打乱过去 µm|
|---|---:|---:|---:|
|I、F|148.5966|148.6341|148.5961|
|S|148.2782|148.2965|148.2781|
|J|148.3988|148.4236|148.3983|

J 的重复代价为 0.025 µm，乱序变化不足 0.001 µm。平移滑移案例接触期约 420 µm 真实抓持点运动只响应约 284 µm，旋转案例约 1.00° 只响应约 0.55°，各组均有欠响应。干预改变输入分布，无法据此排除历史信息。未观察到联合训练提高顺序利用或滑移辨识的充分证据。

![固定观测回放](assets/joint-memory-ppo-controlled-training-v1/02_fixed.png)
![真实历史与两种干预对照](assets/joint-memory-ppo-controlled-training-v1/06_history.png)

### 梯度、风险与下一步判断

每个完整批记录分模块实际 Adam 变化和裁剪。第 1、4 批首次策略访问按首帧、接触前、接触至首次 inserted 和其后记录各损失范数、相对范数和夹角。F1、S1 无第 4 批。F 冻结感知，S 无感知策略梯度，零范数的余弦无定义。J 接触期策略梯度平均 L2 在 CNN、空间 Transformer、两层 Cross-Attention、最终归一化、首帧头、动态头和 Actor 依次为 0.0488、0.00387、0.00249、0.00213、0.00119、0.000855、0.000582 和 14.93。策略梯度能到达两个头和时序模块。下表为 J 接触期整个感知参数向量上的余弦。

|重复|第 1 批 Policy/Pose|第 4 批 Policy/Pose|第 1 批 Policy/SDF|第 4 批 Policy/SDF|
|---|---:|---:|---:|---:|
|1|−0.331|+0.554|−0.417|+0.607|
|2|+0.030|−0.041|+0.013|−0.742|
|3|+0.141|+0.165|+0.177|+0.180|

六次中两次出现负余弦，发生批次不固定。F/S/J 批均全局裁剪乘数 0.093/0.081/0.102，Actor 占裁剪前平方范数 100/99.52/98.55%。共同裁剪压缩了感知梯度，但 Adam 的实际步长还受动量与二阶矩影响。不能认定裁剪造成退化。当前更直接的风险是控制变化后的接触与手内运动加大、成功率饱和和独立训练重复不足。有限样本无法给奖励、优化器、感知与数据覆盖做因果排序。建议先解决评价区分度和控制稳定性问题，再决定是否扩大训练。未修改优化或奖励机制。

![分阶段梯度与实际参数变化](assets/joint-memory-ppo-controlled-training-v1/05_gradients.png)

### 归档和只读核验

独立缓存保存在 rlc123，原始数据和权重不进 Git。进入仓库、激活 pose2insert 后可只读检查。

```bash
H=$HOME/.cache/pose_while_inserting/joint-ppo/joint-memory-ppo-controlled-training-v1
cat "$H/counts.csv" "$H/paired_rep.csv"
tail -4 "$H/report-recovery.log"
POSE_DIAGNOSTIC_DEVICE=cpu python scripts/joint_memory_controlled_results.py verify
```

- [实验入口](scripts/joint_memory_controlled.py) 的 plan 独占写入 manifest.json，锁定场景、模型、随机流、清单、固定轨迹及主要对照。[队列](scripts/joint_memory_controlled.sh) 调用 train 和 eval 会启动真实仿真，已结算，勿重跑。复用 [单次更新的片段重放](scripts/joint_memory_update.py) 和 [跨批状态管理](scripts/joint_memory_multibatch.py)。各运行目录有完整 round_*.pt、探索状态、batch*/ 的 GAE、顺序、概率、诊断、参数变化和调度。尝试目录保留 attempt.json，合法交接后另有原始 rollout、behavior、record、substeps 等。评价在 evaluation/ 下。
- [离线处理](scripts/joint_memory_controlled_results.py) 的 closed、replay、report 写入派生数据，figures 单独重绘。closed/ 和 fixed/ 保存逐帧数组。training、batches、boundaries、changes、gradients 表对应训练，episodes、counts、phases、prefixes、by_run、by_seed_run、by_offset_run、paired_* 和 contrasts 表对应独立评价，fixed*、commands*、interventions* 对应固定回放。均在缓存根目录，扩展名 .csv。只读 verify 返回 VERIFIED 89 34 8 144 1020，末项为含阶段的固定回放记录数。
- S1 写完 RUN_OK 与 done.json 后 Kit 退出挂起。核验后仅清理已完成进程，从未执行的 J1 接续。队列新增退出保护，仅两标记齐全且超过 120 秒时清理，评价 I 触发一次。见 recovery.log 与 queue.log。初次 report 导入 pxr 失败，已通过原 Kit 加载依赖，仅接续离线统计与制图。以 closed.log、replay.log、report-recovery.log 和原始归档为准。无重复采集、补样、额外优化或在线部署变更。

## joint-memory-ppo-controlled-attribution-v1

2026-12-18，在 `306335b` 基线上解释上节持续 PPO 的归档结果。只读既有仿真数据。所有替换都在固定观测上计算，不执行控制、不写回历史。没有新物理采集、网络训练、PPO 更新、改奖励或部署。**J−S 全程 ADD 的改善集中在首次 inserted 后。首次插入之前未见跨重复的稳定优势。**

### 样本、版本与评价

- 输入根目录为 `$HOME/.cache/pose_while_inserting/joint-ppo/joint-memory-ppo-controlled-training-v1`。I 读取其清单指定的 `../joint-memory-ppo-update-v1/round_30.pt`。F、S、J 为各训练分支实际存在的 round_34。主比较限重复 2、3。J1 只与 I 单列，F1/S1 的 round_33 仅用于优化记录核对。保留 144 回合、36,720 个动作前状态、183,600 个子步和 34 个批末 checkpoint。每个实际模型在 1980012–1980017 三档各 18 回合。均已用于上节，不能再次称为独立新测试。
- 同一重复内交叉 I、F、S、J 轨迹与感知。读实际双侧触觉 RGB、当帧条件下保存的 CAD 先验渲染 RGB、关节、本体、参考及上一实发 TCP 命令。按本模型参数从首帧重新建立起点、差分锚点和两路独立因果历史。CPU 首帧、CUDA 空间和时序算子、30 帧窗口、双头与刚体恢复均沿用原路径。仅缓存固定形状的单槽 CUDA 调用，短历史不补帧。每套独立重算的权重与原 replay_segment 做整轨对照。各末轮 F 仍独立前向，中间轮 F 在逐张量核验后复用 I 的同轨迹输出。逐帧按原左右关节、参考和有效域重新检查提案。反事实 Actor 输入和力臂共用同一预测，GT 只用于事后评价。
- 配对先算回合差，同一 seed 三档等权，再在每个 seed 内等权合并重复 2、3。区间为六个基础 seed 上的 20,000 次配对百分位 Bootstrap，随机种子 20261216。统计表 rep=0 表示共同重复均值，1 为 J1 单列。负、零、正计数按 ±1e−10 容差区分。只有误差指标下降可直接读为改善。区间不包含训练随机性，不校正多重比较，不能把本组反复分析的条件、连续帧或共享初态作独立样本。
- 每个动作的估计只读其执行前状态，力与奖励属于该动作的后果。首次正合力及首次 inserted 从下一观测开始生效。首帧、最后一个动作前是快照，分别包含在相应分段。首次 inserted 不更改第 255 动作末子步成功条件。

### 定位优势出现在哪里

下表的均值差为两条轨迹分别在自身阶段上求均值后作差。时间贡献先按每条轨迹的阶段误差和除以 255，再作差，单位 µm。阶段时长不同，两个量可能异号。事件三个区间和固定四个窗口各自完整划分全程。

|阶段|S / J 帧数|S / J ADD|S / J 动态 ADD|S / J 端中心|J−S 均值差|对全程贡献|
|---|---:|---:|---:|---:|---:|---:|
|首帧快照|1|54.57 / 54.52|0 / 0|73.35 / 73.40|−0.04|不重复计|
|接触前|61.86 / 56.89|55.52 / 55.02|5.02 / 4.21|75.97 / 74.65|−0.50|−1.085|
|接触至首次 inserted|94.89 / 104.94|82.21 / 81.13|55.65 / 54.72|157.80 / 149.79|−1.08|+1.925|
|首次 inserted 后|98.25 / 93.17|117.81 / 99.33|97.09 / 78.84|257.67 / 203.19|−18.48|−8.551|
|末动作前快照|1|135.97 / 117.64|118.43 / 95.07|306.72 / 251.10|−18.33|不重复计|
|1–29|29|55.39 / 55.03|4.06 / 3.85|75.65 / 74.74|−0.36|−0.041|
|30–70|41|55.25 / 61.23|9.99 / 19.56|75.24 / 91.26|+5.98|+0.962|
|71–150|80|83.42 / 80.38|57.76 / 53.94|162.25 / 148.35|−3.04|−0.953|
|151–255|105|117.43 / 98.78|96.58 / 78.47|256.57 / 201.64|−18.65|−7.679|

- 各自截至首次 inserted，S/J 为 71.85/71.18 µm，差 −0.67 [−6.61, +5.03]，中位数 +0.28，3 好 3 差。两次重复分别 +2.56、−3.90。接触段差 −1.08 [−10.60, +7.74]。首次 inserted 后差 −18.48 [−27.14, −9.81]，两次分别 −38.57、+1.61。合并后六个评价 seed 均改善，训练重复方向仍不一致。
- 另按每对共同步号划分。在两者均尚未首次 inserted 的前缀，均值差 −0.53 [−6.50, +4.93]。同为未插入、仅一方已首次插入、双方都已首次插入三段的全程贡献为 −0.381、−0.632、−6.698 µm。最后一段约占净降幅的 87%。相同步号不意味着相同物理状态。
- 30–70 步 J 比 S 的平均正接触时长多 0.128 s、峰值高 0.151 N，抓持点位移多 6.27 µm，手内转角多 0.061°。重复 2 的 J 比 S 提前 11.06 步接触，横向命令幅值多 17.56 µm，轴向推进指令反而少 14.42 µm，峰值差 +0.299 N，ADD 差 +11.70 µm。重复 3 峰值只差 +0.003 N，ADD 差 +0.27 µm。早期损失主要伴随重复 2 更早、更重的接触，不能只用轴向命令大小解释。
- +1 mm 档接触至首次 inserted 时，J−S 的 ADD 差 +17.03，动态差 +7.26，时间贡献 +11.12。首次 inserted 后均值差 −3.70，仅贡献 −2.97。定义同序 CAD 点的抵消量为首帧 ADD + 动态 ADD − 全程 ADD，来自向量范数的三角不等式。此档 S/J 的抵消量 36.24/28.71，首帧差 +0.018、动态差 −1.479，少抵消 7.530 µm，精确合成 +6.068 µm。不能将更多误差抵消等同于更准确的几何估计。

![事件和固定窗口对全程误差的贡献](assets/joint-memory-ppo-controlled-attribution-v1/03_stages.png)

### 实测运动、载荷和奖励

[fr3.py](source/pose_while_inserting/pose_while_inserting/fr3.py) 选取抓持场景的 1/240 s 物理步长，原策略每动作 5 子步，逐次核对 tick。按 [ppo_env.py](source/pose_while_inserting/pose_while_inserting/ppo_env.py) 和 [原子步记录](scripts/joint_memory_controlled.py)，net_N 是 Plug–Socket 法向与摩擦合向量的模，lip_N 是法向绝对值之和。对各回合全部子步含零值取分位数、极值和正合力持续时间。Σ net_N / 240 是合力幅值时间积分，不是矢量净冲量。手内运动取动作前相对交接的抓持点位移和 SO(3) 角。子步抓持点取相对交接的三轴位移及范数，旋转是相对交接的测地角。子步装配误差为 Fixture 下有符号 Z、XY 范数及角度，另与手内旋转区分。

|组|峰值 / P95 / P99 N|接触 s|积分 N·s|平均抓持点位移 µm|手内转角 / 绝对 Ry °|真实 CAD 运动 µm|动态误差 / 运动|
|---|---|---:|---:|---:|---:|---:|---:|
|I|.344 / .175 / .228|3.498|.327|19.19|.269 / .197|67.69|.450|
|F|.499 / .219 / .309|4.100|.445|32.19|.593 / .558|157.72|.397|
|S|.399 / .186 / .234|3.948|.414|25.69|.566 / .532|148.18|.396|
|J|.465 / .208 / .298|4.004|.456|29.80|.463 / .395|122.90|.447|

- 真实 CAD 运动是同点相对首帧的平均距离，末列先取回合动态 ADD 与回合真实运动之比再等权平均。I→F 的绝对 Rx/Ry/Rz 从 .092/.197/.103° 变为 .091/.558/.107°。运动增量主要是 Ry。另用抓持点平移与 39.5 mm × 旋转弧度的平方和开根分层，≥250 µm 的帧比例从 28.56% 增至 68.29%。动态 ADD 从 29.78 增至 63.96 µm，同时抵消量增加 4.67 µm，首帧相同，最终全程 ADD 增加 29.50 µm。运动分布变化明显，不能由总误差上升推断单位运动估计能力下降。
- J 相对 S 的合力积分多 .0417 N·s [.0317, .0598]，六个 seed 都更高。峰值差 +.066 N [−.027, +.172]，方向三正三负。J 手内平均转角更小但平移更大。载荷、手内运动与定位难度相关，不能用合力峰值替代运动大小或全部接触质量。
- 推进取 Fixture −Z。I/F/S/J 的 Plug 轴向命令均值 202.54/209.46/208.99/209.31 µm，真实 Plug 原点推进 101.97/100.54/101.69/100.77 µm。命令是有界参考前的目标增量，差额包含参考约束、跟踪、接触和手内运动，不能直接解读为滑移。首次正接触之前五动作，四组命令为 333.46/369.59/367.87/370.39 µm。
- 按 [AlignmentReward](source/pose_while_inserting/pose_while_inserting/blind_00015.py) 核对逐动作七项和，绝对误差 ≤1e−9。I/F/S/J 总回报 23.961/22.986/23.216/23.185。SDF 进展 .411/.355/.370/.346，轴向 13.002/12.819/12.965/12.849，横向 −.164/−.205/−.185/−.210，旋转 −.288/−.983/−.934/−.800。Capture、联合对齐、成功均为 1/0/10，无 pose_progress_blocked。旋转项分别解释 F/S/J 相对 I 回报降幅约 71%、87%、66%。回报会通过装配几何间接反映接触后果，但未直接计入保护以内的峰值、受力时长或滑移。仅凭同一回报下降不能辨识是哪种接触造成。

![接触与运动的逐 seed 对照](assets/joint-memory-ppo-controlled-attribution-v1/05_motion.png)
![奖励与末端装配质量](assets/joint-memory-ppo-controlled-attribution-v1/07_reward.png)

### 优化记录及预算控制

逐 checkpoint 校验 round、来源、原更新调度、Adam 计数和有限动量，按批末张量差复算参数变化，与原分模块统计对照。F 的 Encoder 和双头逐张量等于 I，感知 Adam 仍空。34 个批的实际策略步合计 254，价值步 1,088。第 2 次重复的最后一批 S 的第 7 次访问 KL=.01644，超过原 .015 阈值，跳过该步和余下策略步。价值步不受影响。

|重复与分支|逐批策略步|末轮累计新增|Actor Adam 计数|Critic Adam 计数|
|---|---|---:|---:|---:|
|F2、J2|5 / 8 / 8 / 8|29|859|8500|
|S2|5 / 8 / 8 / 6|27|857|8500|
|F3、S3、J3|8 / 7 / 8 / 8|31|861|8500|
|J1（单列）|8 / 8 / 7 / 8|31|861|8500|

J2/S2 在前三批均累计更新 21 步，第 3 批的 Actor 参数变化 L2 已分别为 .07258/.03497，第 4 批为 .07879/.03028。对应感知模块第 4 批为 .00290/.00365。J3/S3 第 3 批均累计 23 步。优化器步数相同不保证训练访问状态、优势和动量相同。不能将第 4 批的全部差异归结为多两次更新。

### 感知和轨迹的交叉回放

144 回合对角线的预测、18D 输入、动作均值及 Plug 命令逐项一致，TCP 归一化命令最大差 5.96×10⁻⁸，满足既有 2×10⁻⁶ 容差。F 与 I 同输入定位逐项相同。无非法提案。504 个同条件模型对沿用上节初态与分化检查，首帧真值、图像一致，首动作即有差异。下表行是原轨迹，列是离线感知；每格为全程 ADD / 动态 ADD，单位 µm。

|轨迹|I|F|S|J|
|---|---:|---:|---:|---:|
|I|66.847 / 29.784|66.847 / 29.784|64.581 / 29.840|64.485 / 29.849|
|F|96.345 / 63.957|96.345 / 63.957|95.196 / 64.591|95.087 / 64.620|
|S|91.204 / 59.561|91.204 / 59.561|89.705 / 59.957|89.746 / 60.021|
|J|84.127 / 52.844|84.127 / 52.844|81.880 / 52.795|81.994 / 52.820|

J 在 I、F 来源比 S 分别低 0.096、0.109 µm，在 S、J 来源分别高 0.042、0.114 µm。相对于 I，S、J 的全程定位有小幅改善，四行动态误差没有一致下降。单列 J1，I 轨迹用 I/J1 为 66.847/66.719，J1 轨迹用 I/J1 为 86.660/86.546 µm。没有可配对的 F1、S1 末轮。

![交叉回放矩阵](assets/joint-memory-ppo-controlled-attribution-v1/01_matrix.png)

设 A 为左组，B 为右组，M(轨迹, 感知) 是同一指标。以 B 为基准，感知项为 M(B,A)−M(B,B)，轨迹项为 M(A,B)−M(B,B)，交互为 M(A,A)−M(A,B)−M(B,A)+M(B,B)。反向重新用 A 为基准计算 B−A。Shapley 取各项正向与反向取负的均值，相当于各分一半交互。表中反向列保持 B−A 的原符号，交互在交换后不变。逐动作、回合、区间和时间贡献均验算加和。轨迹项包含状态访问、闭环反馈及物理过程，不等于仅更换 Actor 的闭环因果效应。

|对照|总差|感知|轨迹|交互|反向感知 / 轨迹|Shapley 感知 / 轨迹|
|---|---:|---:|---:|---:|---:|---:|
|J−S|−7.711|+0.042|−7.825|+0.073|−0.114 / +7.752|+0.078 / −7.789|
|J−F|−14.351|−1.258|−12.217|−0.875|+2.133 / +13.093|−1.696 / −12.655|
|J−I|+15.147|−2.362|+17.281|+0.229|+2.133 / −17.509|−2.248 / +17.395|
|S−I|+22.858|−2.266|+24.357|+0.767|+1.499 / −25.124|−1.883 / +24.741|
|F−I|+29.498|0|+29.498|0|0 / −29.498|0 / +29.498|

|J−S|均值 [95% 配对区间]|中位数|改善 / 持平 / 恶化|Shapley 感知 / 轨迹|
|---|---|---:|---|---:|
|重复 2|−13.884 [−24.736, −2.503]|−19.416|4 / 0 / 2|+0.819 / −14.704|
|重复 3|−1.537 [−3.329, +0.139]|−1.289|5 / 0 / 1|−0.663 / −0.874|
|共同平均|−7.711 [−13.704, −1.314]|−10.098|4 / 0 / 2|+0.078 / −7.789|

- 按 1980012 至 1980017，J−S 的感知 Shapley 为 −.024、+.085、+.083、+.131、+.118、+.075，轨迹为 +3.102、+2.179、−16.186、−15.439、−7.826、−12.562。感知均值区间 [+.034, +.112]，轨迹 [−13.815, −1.330]。两次训练的感知差方向相反，合并评价 seed 的窄区间不能说明跨训练稳定。按 0、−1、+1 mm 的感知 / 轨迹分别为 +.019 / −13.556、−.140 / −15.524、+.355 / +5.713。+1 mm 总差重复 2 为 +13.185，重复 3 为 −1.049。
- J−S 截至首次 inserted 的感知 / 轨迹为 +.043 / −.712，插入后为 +.130 / −18.610，30–70 动作为 −.073 / +6.058。阶段变化也主要跟随轨迹。
- 在完全相同的末轮 S、J 轨迹改用各自 round_33 感知，总差 −7.626，Shapley 感知 +.037、轨迹 −7.663，感知项两次分别 +.434 和 −.360。等步数下仍缺乏一致感知优势。此项没有 round_33 控制产生的物理轨迹，不能反推其成功率或受力。

![正向三项分解和配对区间](assets/joint-memory-ppo-controlled-attribution-v1/02_attribution.png)

### 控制反事实和漂移

分别在每个重复四种来源、六个 seed 和三档的全部同帧输入上换右组的感知、Actor 或两者。保留原始上一实发动作及参考，均值指 pre-tanh 高斯均值。旋转用度，轴向推进取负 Z，横向为 XY 范数。变化先做向量差再取范数，推进和横向幅值增量另保留符号。KL 从 I 到候选。图中单独固定 I 轨迹，表中使用四来源等权。

|同时替换|18D L2|均值 L2|Plug 平移差 µm|TCP 平移差 µm|TCP 旋转差 °|推进增量 µm|横向幅值增量 µm|KL 相对 I|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|J−S|.02084|.02986|17.530|22.798|.00889|−8.494|+3.521|.06127|
|J−I|.05408|.03949|23.766|30.373|.00946|+11.937|+8.769|.06127|
|S−I|.05306|.03916|23.255|25.238|.00825|+20.430|+5.248|.06513|
|F−I|0|.04071|19.403|24.012|.01298|+16.146|+3.782|.06777|

- S→J 仅感知、仅 Actor、同时替换的 TCP 平移差分别为 .0213、22.799、22.798 µm。命令向量二阶差范数 .0032 µm。J、S 相邻 TCP 平移变化为 2.074、2.073 µm。重复 2、3 的同时替换差为 37.683、7.913 µm。I→J 仅感知、仅 Actor 分别 .059、30.364 µm。Actor 主导同帧命令变化，不能由此计算真实力变化中 Actor 所占百分比。
- 第 30–70 步 J 比 I 轴向多推进 29.87 µm，横向幅值多 24.06 µm，旋转幅值多 .01046°。比 S 轴向少推进 11.23 µm，横向幅值多 9.52 µm。向 Fixture 轴心的横向投影在固定状态较 S 高 2.43 µm，但各自真实轨迹低 3.65 µm。这个投影用事后真值测量。不能笼统归因为横向纠偏不足或轴向越快接触越重。

|I 的 18 条轨迹上相对 I 的 TCP 平移差 µm|第 1 批|第 2 批|第 3 批|第 4 批|末轮仅换感知|
|---|---:|---:|---:|---:|---:|
|F|9.737|17.978|24.703|24.794|0|
|S|9.715|18.580|22.564|26.262|.055|
|J|9.716|20.002|25.097|31.664|.057|

首批已有命令漂移，第二批开始出现组间分化。第 3 批相同步数下重复 2 的 S/J 为 16.609/19.005，重复 3 为 28.519/31.190 µm。末轮 J 相对 I 的累计 KL 为 .06484，不能与同批行为策略的 KL 停更阈值比较。上节四条旧诊断轨迹与本节 18 条 I 轨迹的分布不同。

![固定输入的控制命令](assets/joint-memory-ppo-controlled-attribution-v1/04_commands.png)
![按 checkpoint 追踪控制漂移](assets/joint-memory-ppo-controlled-attribution-v1/06_drift.png)

### 研究判断、归档与复算

首要候选为独立降低 Actor 更新幅度，保持其他条件不变，检查同帧控制漂移、接触积分、手内旋转、首次插入前定位和末步成功。其次提高评价难度与覆盖，解决成功率饱和。第三考虑连续接触质量奖励。其后依次为历史表征、分开裁剪、感知学习率、梯度协调。后四项没有本轮独立干预证据，不能由梯度大小直接推断净收益。上述方向均未执行。

输出根目录为 `$HOME/.cache/pose_while_inserting/joint-ppo/joint-memory-ppo-controlled-attribution-v1`。原始轨迹和 checkpoint 留在输入目录。核查归档后无需重放。激活 pose2insert 后在仓库根目录只读核验可用下列命令。

```bash
export POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python scripts/joint_memory_controlled_analysis.py verify
```

- [交叉回放](scripts/joint_memory_controlled_attribution.py) 的 plan 独占创建目录并锁定 manifest，replay 只通过历史 headless Kit 入口加载依赖、执行冻结前向和静态几何复检。没有创建物理场景。已通过与原单槽路径、全部对角线、冻结模型及 Adam 状态的核对。archive、optimization、checks 三表和 replay.log 记录范围及检查结果。frames/ 下按来源和清单序号保存 P 与 P+A 逐帧数组，F2 表示第二重复末轮，F23 表示第二重复第三批。
- [统计入口](scripts/joint_memory_controlled_analysis.py) 的 physical 和 mechanics 可先从已有归档独立写入子步与几何复算。process 可选，仅处理已完成回放。summary 汇总完整结果。以上各入口通过 `python -u 脚本名 阶段名` 执行，写入派生文件。physical/ 保留动作与子步，effects/ 保存逐动作恒等式各项。CSV 包括 physical、bands、association、mechanics、matched、geometry、matrix、controls、drift、effects 及相应的 seed、offset、mean 和 stats 表。控制向量分解的 shapley_t 对应 Actor，定位分解的 shapley_t 对应轨迹。physical 的 unit 以 39.5 mm 等效运动为分母，mechanics 的 unit 使用实际 CAD 运动。这里的 until 包含首次 inserted 动作前观测。CPU 按 16,384 点重新计算 36,720 帧绝对和动态 ADD，逐项与历史数据核对。
- [制图脚本](scripts/joint_memory_controlled_figures.py) 只重绘七图。全部派生数据留在远端缓存，七图同步到仓库同名 assets 目录。复查统计的 `verify` 不写文件。没有新增物理预算。

## joint-memory-ppo-actor-lr-v1

2026-12-18 完成探索性初筛。**降低 Actor 学习率后，Stop 和 Joint 的参数漂移、同帧 TCP 漂移和接触合力积分都下降。Joint 在低学习率下插入前的端点误差较小，但全程定位、接触载荷及末帧装配误差均高于 Stop。** 只有一个训练重复，不据此替换工作模型。

### 预算与执行核验

从 b379e24 和缓存 joint-memory-ppo-update-v1/round_30.pt 独立初始化。保留原双路 30 帧历史、共享 Encoder、217 抓持标定先验、连续 B 首帧头、五折平均动态 D 头、刚体恢复、18D 预测控制与独立 Critic。S 截断预测位姿到策略的梯度，J 允许通过。H 和 L 的 Actor 学习率分别为 3e−5、1e−5。低学习率副本同步修改 config、update_schedule 和 Adam Actor 参数组，逐项核对其余状态、动量、步数、归一化、log_std 和随机状态。恢复时 Actor/Critic 累计 830/8372 次更新，已有 123760 个动作。32 帧预检的预测、Actor 输入、均值与标准差一致。

- 按用户在评价前锁定的 scope.json 执行。原 12 分支、6 评价 seed 清单保留。中间的 78 次方案未执行。最终只训练第一套 S1H、J1H、J1L、S1L。重复 2、3 共八个分支保留在 deferred，未启动。训练 seed 1981000–1981005 各 0、−1、+1 mm，最多 18 次尝试。恢复后四组共用探索流种子 651001 和按批洗牌种子 662001–662004，各自单环境真实 on-policy 采集。
- 保留感知与 Critic 学习率 1e−6、3e−4，平移、旋转、SDF 权重 1、2000、0.5，γ 0.99、GAE 0.95、PPO clip 0.2、target KL 0.01、全局裁剪 1、TBPTT 8、四轮复用、策略及 Critic 名义批量 256、64。四组各 4×480 动作，16 份批末 checkpoint 均通过恢复检查。整批 log-prob 复算最大差 3.10e−6，首 minibatch 与跨批实时重建差均为零，保持严格小于 0.001。仅 S-H 第三批触发 KL 停更，0.01522 超过 0.015，其余组完成全部优化步。Critic 每组 128 步。
- 评价仅使用 I 与四个 round_34，取原清单前四个基础 seed 1981018–1981021，各三档。五模型均为 **7/12 全尝试成功，7/7 合法交接成功**。1981019 三档均未通过短抓持交接，1981020 仅 −1 mm 合法，另两档 XY 越界，另两个 seed 三档均合法。25 次拒绝全部保留。统计时屏蔽零动作交接诊断中的力、角度和奖励占位值，保留原 episodes.csv。35 个合法回合均到 255 动作自然末帧 inserted，无保护失败、超时或补样。共有 8925 个动作和 44625 个物理子步。共同初态及首帧 RGB 核对一致。
- 各 seed 内可用偏移等权，再对 seed 等权。成功率使用四个 seed，连续量只有三个。前缀保留首次触发 inserted 的动作前观测。下表统一截到五模型最早事件，成对差值按各自共同前缀，交互用四组共同前缀。合力积分为子步合力幅值之和乘 1/240 s，不能当作矢量净冲量。

|组|训练成功/拒绝/滑移/预算截断|策略步|Actor 改变量 L2|Encoder / 首帧头 / 动态头 L2|应用步 KL|平均裁剪乘数|同帧 TCP 漂移 µm|30–70 步漂移 µm|
|---|---|---:|---:|---|---:|---:|---:|---:|
|S-H|6/3/2/1|30|.11183|.01086 / .00683 / .00599|.00321|.102|17.09|23.30|
|J-H|6/5/3/1|32|.10717|.01271 / .00702 / .00584|.00388|.081|29.19|46.19|
|S-L|6/3/1/1|32|.03826|.01159 / .00714 / .00683|.00061|.098|14.04|24.60|
|J-L|7/3/1/1|32|.03630|.01191 / .00641 / .00516|.00112|.078|21.76|40.33|

Actor 改变量下降 65.8% 和 66.1%。只换感知的 TCP 漂移依表序为 0.046、0.065、0.045、0.074 µm，只换 Actor 为 17.11、29.21、14.06、21.77 µm。主要变化来自 Actor。较小步幅未普遍改善 30–70 步，S-L 仍高于 S-H。Actor 占策略侧梯度平方范数的 95.6%–99.8%。四批首个 minibatch 接触段 Policy 与 Pose 梯度余弦在 J-H 为 −.175、−.588、−.016、+.740，J-L 为 −.175、−.358、−.699、−.085。单条训练路径不足以分离采样、裁剪和梯度冲突的影响。

### 固定观测与实际闭环

|组|首帧 ADD|全程 ADD|动态 ADD|接触 ADD|30–70 ADD|插入前端点|全程端点|SO(3) °|固定 I 轨迹 ADD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|I|70.58|66.92|32.45|65.94|66.04|106.53|100.32|.153|66.92|
|S-H|71.66|89.12|48.01|81.63|69.80|115.67|159.74|.264|68.82|
|J-H|72.57|78.19|54.06|83.59|91.22|143.89|133.41|.215|69.90|
|S-L|71.71|65.15|28.52|62.42|66.74|102.20|91.69|.147|68.71|
|J-L|73.21|75.00|46.48|68.92|69.72|92.39|105.84|.161|70.64|

长度单位 µm。固定 I 使用全部七条合法轨迹，依原实发历史回放 I 与 16 份 checkpoint，不写回命令。所有在线对角线一致。末轮交叉回放以 Stop 为参考，J−S 全程 ADD 的感知、轨迹、交互项在高学习率为 +0.73、−11.75、+0.09 µm，在低学习率为 +1.93、+7.79、+0.13 µm。低学习率插入前端点差分为 +0.32、−10.36、+0.23 µm。Joint 的前缀收益主要随访问轨迹变化，固定输入未见独立感知优势。这是归档分解，不能识别替换模块后的真实闭环因果效应。

|组|积分 N·s|峰值 / P95 N|最大抓持点移动 mm|最大手内旋转 / 平均绝对 Ry °|首次 inserted 步|深度 mm|末帧平移 mm / 旋转 °|累计奖励|
|---|---:|---|---:|---|---:|---:|---|---:|
|I|.324|.363 / .172|.062|.717 / .168|161.9|25.016|.671 / 1.338|24.13|
|S-H|.380|.648 / .169|.146|.898 / .270|154.8|25.011|.700 / 1.308|24.12|
|J-H|.557|.821 / .313|.205|.890 / .249|161.1|24.829|.822 / 2.537|23.46|
|S-L|.256|.293 / .137|.050|.615 / .162|151.3|25.112|.640 / .890|24.38|
|J-L|.361|.315 / .167|.066|.900 / .313|155.2|24.835|.821 / 1.959|23.72|

|配对差|插入前端点 µm，95% 区间|积分 N·s，95% 区间|全程 ADD µm|
|---|---|---|---:|
|J-L − S-L|−9.81 [−56.92, 19.68]|+.105 [.074, .139]|+9.85|
|J-L − J-H|−50.51 [−127.40, −7.81]|−.196 [−.333, −.118]|−3.19|
|S-L − S-H|−13.47 [−58.97, 32.81]|−.124 [−.204, −.060]|−23.97|
|J-H − S-H|+24.78 [−32.58, 121.98]|+.177 [.071, .348]|−10.93|
|低减高的 J−S 交互|−38.03 [−114.78, 49.77]|−.072 [−.274, .068]|+20.78|

区间为评价 seed 级 20000 次配对 Bootstrap，仅描述该训练重复。低学习率降低两组接触积分和抓持点位移，改善最终装配旋转。J 的最大手内旋转与 Ry 并未随之下降。S-L 在这批合法闭环的若干指标优于 I，但同观测精度较差，无法支持综合优越性或部署替换。训练重复、交接缺失、成功率饱和与不同 KL 停更步数均限制解释。

[参数与命令](assets/joint-memory-ppo-actor-lr-v1/01_drift.png) · [定位与插入](assets/joint-memory-ppo-actor-lr-v1/02_task.png) · [接触与手内运动](assets/joint-memory-ppo-actor-lr-v1/03_contact.png) · [固定回放与闭环分解](assets/joint-memory-ppo-actor-lr-v1/04_fixed.png)

归档位于 `~/.cache/pose_while_inserting/joint-ppo/joint-memory-ppo-actor-lr-v1/`。只读复核用 `python scripts/joint_memory_actor_lr_results.py verify`。清单与预检见 manifest、scope、preflight。各训练目录留存优化器、原始 rollout 与 checkpoint。evaluation、closed、frames 保留实际轨迹、子步与交叉结果。batches、parameters、gradients、train_contact、outcomes、stages、paired、fixed、drift、effects 等 CSV 保留逐批、逐条件及统计结果。[入口](scripts/joint_memory_actor_lr.py) 的 plan 和 preflight 写缓存，train 和 eval 及队列会启动物理过程，预算已结算，禁止重启。[分析](scripts/joint_memory_actor_lr_results.py) 的 collect、replay、report 与[制图](scripts/joint_memory_actor_lr_figures.py)会写派生文件。

## tactile-encoder-representation-probe-v1

2026-12-18 冻结表征诊断。**旧 128D 本体 token z 对触觉有响应，在特定阶段能补充接触信息。保留各空间位置再压到相同维数，能读出更准确的六维几何。** 历史 RGB 对动态估计有小幅增益，当前触觉帧贡献大得多。上述结论针对线性读出，未执行新策略或物理采集。

### 数据、表征与探针

- Actor 初筛完成并释放 GPU 后才启动。只读 grasp-x-h5-closed-loop-v1 的 A 固定先验、B 原触觉、L H5 三个来源各 87 条，共 261 条、66007 个动作前状态。沿用 grasp-dynamic-pose-readout-v1 五折，30 个基础 seed 分成每折 18/6/6，同 seed 的偏移、来源和历史不跨折。拟合与选模只用 L。主表 L 折外 87 条，迁移分别列 A 85 条、B 86 条。其余 3 条滑移轨迹共 217 帧只作案例。档案重复使用，不属于新独立测试。
- current 来自 oracle-near-hole-inserted-from-zero-v1/round_30.pt。另按原定义固定 random71/72/73。四套 Encoder 只做 eval 和无梯度前向。原 context 提供双侧 RGB、CAD 先验图和真实机器人状态。时序消融的 space 是 current 在 Spatial Transformer 之后、历史融合之前的 [T,2,397,128]，第二维区分观测及渲染。复用这层并核对完整前向。原动态缓存只有去锚点的 396 token 差分，无法恢复原始 z 或两路绝对 Memory。新提取逐轨迹对照旧单帧、完整历史和重复当前 RGB 三路差分。临时特征逐 Encoder 释放，提取及拟合 3503 s，结果约 4 GB。原 headless Kit 入口加载可选 isaaclab_assets 和 isaaclab_tasks 时提示 SciPy _lazywhere 兼容问题，本次未创建环境，离线张量核对及五折覆盖通过。未更改环境。
- A–F 的 obs 使用实测分支，diff 为实测减同帧 CAD。A 是双侧 RGB 展平 72576 维，B 是 CNN 特征，C 是空间层前 396 个 token，D 是最终历史 Memory 前 396 个 token，B–D 各 50688 维。E 是 [history_memory](source/pose_while_inserting/pose_while_inserting/first_frame_pose.py) 返回的最后一个本体 token z，F 是 396 个空间 token 的均值。D1/E1/F1 将同一个时序模块的窗口限制为单帧。G 是归一化 21 维机器人输入，H 是 t/255。I18 为归档行为策略当时的装配误差、控制参考误差与上一实发动作。旧 [Actor](source/pose_while_inserting/pose_while_inserting/joint_ppo.py) 的部分模式拼接 z 和显式几何等输入，当前 task-relative-18 不直接使用 z。
- 每条 L 轨迹选零基 t=1,11,…,241，共 25 个时刻，训练与验证的时点均可评价未来 10 步。按 seed、偏移、时刻等权，训练总权重 240。各块在训练折加权中心化和整体 RMS 缩放。动态特征先减本回合首帧，零截距，严格零首帧更新。双精度 Ridge。原维及训练折前 128 主方向并列，动态用未中心化加权 SVD，原始 128 维直接比较。G、H、I18 等低维基线保持原维。每个任务独立从 1e−6、1e−4、0.01、1、100 按 L 验证误差选取，平分取较大值。触觉干预不重新拟合。
- 绝对位姿相对固定先验，动态相对本回合首帧，变化相对前一帧，未来从 t 到 t+h。标签为 TCP 系抓持点平移与左乘旋转向量。下文六维误差为平移 µm 与旋转弧度乘 39500 µm 合并的六维残差范数，**不能与完整 CAD ADD 直接对比**。另存抓持点、旋转、轴误差与刚体恢复原点误差。t 时刻仅能对齐上一已完成动作的 net_N 峰值及是否大于零，作为载荷与接触代理，首帧缺失。不能解释成瞬时力。接触按未截断线性分数平方误差选模，另报回合内 AUROC 和 0.5 阈值平衡准确率。AUROC 只对阶段内两类均出现的回合定义。
- 严格按动作前历史计算，检查上一实发动作、21D 输入、reset、GT 对齐及全部首帧零增量。未来标签要求 t+h 小于本轨迹动作数，不读未来命令，不跨终止。按回合、同 seed 可用偏移和独立 seed 聚合。20000 次配对 Bootstrap，区间描述 seed 变化，未校正多重比较。86 组输入，136 种维度组合，含干预共 332 组逐帧预测。另存零运动及恒速度基线。未拟合滑移分类器。

### L 来源折外结果

|表征|绝对误差 obs / diff|动态误差 obs / diff|128D 绝对 obs / diff|128D 动态 obs / diff|接触 AUROC obs / diff|
|---|---|---|---|---|---|
|A 双侧 RGB|97.87 / 98.84|79.03 / 79.93|135.23 / 131.62|102.35 / 102.55|.734 / .780|
|B CNN|105.27 / 105.61|91.98 / 90.38|128.84 / 129.94|104.75 / 105.76|.803 / .823|
|C 空间层|98.73 / 105.64|84.88 / 90.27|118.05 / 129.60|102.65 / 105.59|.939 / .824|
|D 历史空间|114.14 / 106.05|93.07 / 89.99|119.32 / 129.07|98.95 / 105.04|.941 / .828|
|E 本体 z|261.21 / 241.74|150.82 / 156.25|同原维|同原维|.935 / .897|
|F 空间均值|4107.13 / 261.40|586.65 / 164.66|同原维|同原维|.922 / .686|
|G 本体输入|242.51|151.15|21D|21D|.963|
|H 时间|750.88|173.21|1D|1D|.966|

全程 D 差分抓持点误差 22.32 µm、SO(3) 0.1474°，动态为 8.53 µm、0.1293°。E 原始为 164.54 µm、0.2726°，动态为 22.20 µm、0.2150°。原始 RGB 线性探针在此分布下也很强，不能将高维读出成功全部归因于 Encoder 训练。迁移至 A/B 来源时，D 差分的绝对误差为 119.69/102.07，动态为 106.64/84.58。E 原始的绝对误差为 694.96/518.00，动态为 244.92/216.34。

**短历史核查**　F 原始的全程误差异常大。训练和验证未覆盖 t=0，前 29 帧只覆盖三个时点。首帧 F 绝对误差 216855 µm，前 29 帧均值 34640 µm，训练时点对应的折外均值 186.57 µm。保留全部结果，看到异常后追加按历史长度及取样位置切片，未改模型或选模协议。历史满 30 帧时 D 原维、D 的 128 维、E、F 的绝对误差分别为 99.23、119.88、163.84、189.23 µm。相对相同维度的 D，E 增加 43.96 [25.90,61.95]，F 增加 69.35 [49.37,88.91] µm。因此短历史外推和聚合方式都影响结果。此处的首帧属于探针外推，线上系统另有独立首帧头。

**CAD 与历史**　D 的 diff 相对 obs 绝对误差 −8.09 [−14.09,−1.64]，动态 −3.08 [−10.36,3.76] µm。满窗时绝对误差变为 107.98 对 99.23，差分的优势依赖历史长度、层和任务。D 差分相对 D1 差分的动态变化全程 −0.29 [−0.83,0.14]，接触至首次插入 −0.65 [−1.50,0.03] µm。D 差分在接触前、接触至首次插入、首次插入后分别为 18.03、98.36、126.31 µm。插入前整体 68.81，对应 D1 为 69.08 µm。

|保持本体与 CAD 的输入干预|实测特征相对变化|绝对预测变化 µm|动态误差 µm|
|---|---:|---:|---:|
|A 固定实测为首帧|.013992|183.73|200.31|
|B 同上|.003157|188.57|200.31|
|C 同上|.000946|163.08|182.62|
|D 同上|.000346|160.22|178.95|
|E 同上|约 .000010|73.82|173.74|
|F 同上|约 .000019|167.68|620.18|

相对变化为每条轨迹特征变化 Frobenius 范数除以原范数后汇总。把过去实测 RGB 全部替换成当前 RGB，保持每帧原本体和 CAD，再做空间与历史融合。相对真实历史，D 差分的动态误差增加 0.22 [0.14,0.30] µm，E 原始增加 0.82 [0.42,1.22] µm。固定全部实测 RGB 为首帧时对应增加 108.67 和 22.92 µm。z 确有可读触觉信息，绝对特征变化小，不能只看特征范数判断。干预引入分布偏移，与单帧重新拟合的比较应分开。

**训练与随机初始化**　current、random71、random72、random73 在 D 差分上的绝对误差为 106.05、107.34、113.03、111.95 µm，动态为 89.99、90.89、92.12、91.64 µm。current 相对三套随机初始化的动态差区间均跨零。D 原始动态则为 93.07、88.06、89.89、89.24 µm。D 差分接触 AUROC 为 .828、.757、.750、.744。不同任务与层的排序不一致，无法认定 current 普遍优于随机 Encoder。

### z 的额外信息与旧 Actor 的解释边界

|输入|动态误差|接触 AUROC 全程 / 接触至插入|全程载荷 MAE N|未来 1 / 5 / 10 步误差 µm|
|---|---:|---|---:|---|
|I18|155.38|.971 / .682|.0237|19.37 / 46.53 / 71.06|
|I18 + z|141.08|.945 / .731|.0361|19.38 / 46.45 / 70.96|
|I18 + z 差分|122.29|.963 / .599|.0278|19.50 / 46.86 / 71.30|
|I18 + G|148.83|.972 / .706|.0286|19.38 / 46.46 / 70.97|
|I18 + G + z|137.19|.953 / .729|.0331|19.38 / 46.44 / 70.96|
|D 差分|89.99|.828 / .587|.0483|19.70 / 48.30 / 74.41|
|零运动|200.31|—|—|19.41 / 47.44 / 73.39|
|最近折外估计速度外推|—|—|—|44.73 / 189.75 / 367.01|

- 全程仅时间就有 .966 AUROC，接触至首次 inserted 降至 .575。单类阶段不补零。该阶段有 24 个可配对 seed，I18 加 z 的 AUROC 提升 .0487 [.0177,.0827]，再控制 G 后仍有 +.0227 [.0069,.0410]。但全程加入 z 的 AUROC 下降 .0258，载荷 MAE 增加 .0124 N。固定首帧 RGB 使 E 的全程 AUROC 只变化 −.00064，不能将其接触分数都归于触觉。
- I18 加 z 后动态误差降低 14.30 [5.21,22.78] µm，加差分 z 降低 33.09 [24.64,42.29] µm。I18 加 z 的未来 5 步变化只有 −.082 µm，接触段为 −.098 [−.197,.003] µm。最后两帧的 D 差分折外动态估计构成速度外推，噪声随预测步数放大。对刚发生的一步运动，D 差分的抓持点与旋转误差为 4.00 µm、.02747°，零运动为 3.84 µm、.02711°。这些数据不支持用 z 稳定预测未来滑移。
- 三条滑移案例按失败前 30、15、5、1 动作列出有效标签。1975019、1975023、1975024 最后动作前的 D 差分动态误差依次为 2082、1894、1290 µm，零运动为 925、1318、1315 µm，E 原始为 949、1124、985 µm。失败前 15 动作预测随后 5 步，D 差分误差为 44、55、367 µm，零运动为 35、55、360 µm。没有把失败后的状态补为目标。
- 旧 z 混合了本体、触觉及任务进度。独立几何可读性、早期历史外推和输入尺度都是旧策略难以精密纠偏的候选解释。旧 175D Actor 还接收显式几何，历史任务分布、归一化和优化也有差异。线性探针没有隔离旧 PPO 的因果失败原因。保留显式位姿控制，未改部署。

[各层](assets/tactile-encoder-representation-probe-v1/01_layers.png) · [Encoder 对比](assets/tactile-encoder-representation-probe-v1/02_encoder.png) · [历史干预](assets/tactile-encoder-representation-probe-v1/03_history.png) · [Actor 额外信息](assets/tactile-encoder-representation-probe-v1/04_actor.png) · [未来预测](assets/tactile-encoder-representation-probe-v1/05_prediction.png) · [满窗与接触阶段](assets/tactile-encoder-representation-probe-v1/06_controls.png)

归档位于 `~/.cache/pose_while_inserting/joint-ppo/tactile-encoder-representation-probe-v1/`。只读检查用 `python scripts/tactile_probe.py audit` 与 `python scripts/tactile_probe_results.py verify`。已复核五折选模、有效掩码、首帧零更新、各输出有限性及从逐帧数组独立重算 L 动态主值。[特征与拟合](scripts/tactile_probe.py) 的 lock 写新清单，run 会加载冻结 Encoder 并拟合探针。逐帧预测、targets、validation、shifts 保存在缓存。[统计](scripts/tactile_probe_results.py) 的 report 重写 episodes、seeds、summary、paired、sensitivity、slips 等 CSV，[制图](scripts/tactile_probe_figures.py)重写 PNG、PDF。未使用这些结果选择控制器或调整训练。

## tactile-encoder-domain-robustness-v1（按用户要求暂停）

2026-12-18，远端与 GitHub 起点均为 512006d。**无运行进程，不自动续跑。** 暂停时每条轨迹约 18.4 秒，仅剩余 249 条扰动前向就约需 76 分钟，超过用户给定的 30 分钟界限。已取消后处理。下一阶段关注持续位姿估计对精密插入的作用，未启动新实验。

### 已完成与未完成

- 新归档 `~/.cache/pose_while_inserting/joint-ppo/tactile-encoder-domain-robustness-v1/`，只读 manifest.json、locked.json、nominal.json、paused.json、fit.log、clean.log、shift.log。以 paused.json 的完成索引为准，pid 与 after.pid 为历史值。只运行了冻结网络前向和解析读出。未创建物理环境、执行 PPO 或更改任何工作权重。
- 复用表征探针 261 条轨迹、66007 个动作前状态、原五折 18/6/6 个 seed。上轮只保存预测与验证误差。本轮用同一 L 支持集、归一化、训练折 PCA、Ridge 网格和选模协议，逐项确认所选正则与原归档一致。readouts 保存 27 类输入各五折共 135 个文件，包含折号、缩放、中心、适用时的主方向与谱、选定正则、原维和降维的有效系数与截距。系数已吸收预处理。完整配置共 51 种。
- A 双侧 RGB、B CNN、C 空间层、D 单帧 Memory、E 历史 Memory、F 历史本体 token，I 为原同帧 18D，IF 为 18D 拼 F。数字前缀 71/72/73 为冻结随机 Encoder。D、E、F 分别对应上节的 D1、D、E。obs 与 diff 分别是观测及观测减名义 CAD。原维与可用的 128 维对照独立保留。主比较、方向及随机数见 manifest。真实历史始终局限于回合内当前及过去 29 帧。
- 首次名义复算发现 GPU FP32 的 RGB 除法与旧 CPU 路径有末位差。逐值复核 0–255 DN，改为双精度除法再转 FP32，仅重建 A 的名义读出，原诊断保留在 rounding-check。此时尚未计算任何扰动。全体名义结果 clean/ 与上一轮逐帧比较，14 列最大绝对数值差 1.91e−6，通过 atol 和 rtol 各 1e−6 的检查。14 列为相对先验的六维标签预测、相对首帧的六维变化、上一动作接触分数及载荷。
- 每条轨迹在所有网络间共享扰动，左右独立。固定偏移半径 0.25/0.50 px，随机方向，双线性边界复制。各通道以 ws-rgb/no_contact.npz 为背景中心，加减 5%/10% 增益。每侧亮度加减 3/8 DN。各帧独立高斯噪声 σ=1/2 DN。归一化 5×5 高斯模糊 σ=0.3/0.6 px，边界复制。两强度共享方向或标准噪声。实测图限幅到 [0,255]，保留小数。延迟 1/2 策略周期，首帧保持，仅触觉异步。双路保留当前真实本体及历史实发动作，CAD 仅算一次并共享，各条件使用各自的首帧动态锚点。这些强度无硬件标定依据。
- shift/ 已完整保存清单前 12 条 L 来源轨迹，3060 个动作前状态，每条含 12 个扰动条件、51 种配置的预测、锚点变化、特征能量、像素统计及无效域计数。12 份文件通过 ZIP 完整性检查。停止信号在第 12 条原子发布后发出，后台进程忽略中断信号后定向终止，未留下半写文件。未保存的在途计算不计完成。尚余 L 75 条、A/B 各 87 条。未启动阶段几何汇总、滑移分析、配对统计和绘图，未形成鲁棒性结论。
- [读出与前向](scripts/tactile_domain.py) 按轨迹临时写入再原子发布。只有再次获授权才可在 pose2insert、原离线环境变量下运行 `python -u scripts/tactile_domain.py shift`，它跳过已存文件，从清单索引 38（L、zero、1975013）接续。不要重新执行 fit 或 clean。后续[统计](scripts/tactile_domain_results.py) 的 metrics、report、verify 与[制图](scripts/tactile_domain_figures.py)尚未进行全量运行验证，需等 261 条全部完成。verify 只读，其余阶段写派生结果。不要用旧队列或 PID 自动启动。
- 单独按用户的磁盘清理要求，已在本轮首次数据核对后移除 grasp-dynamic-pose-readout-v1 和 grasp-dynamic-pose-attribution-v1 的 features 子目录内可重建的 .npy 和完成标记，共约 373.94 GiB。保留统计、模型、原轨迹、CAD context、空间缓存与全部本轮结果。本轮接续不依赖这些数组。旧实验若需要这些特征（包括上一轮探针 audit 和重新提取时的缓存对照），须先另获授权按原顺序重建；历史已存结果仍可直接读。动态读出入口已避免仅凭 stats.json 误认特征存在。

## precise-insertion-offline-diagnosis-v1

**研究主线转向精密插入控制。** 评价实际插入、装配精度、接触质量与控制稳定性。历史触觉、CAD、持续六维估计、联合优化是待验证的方法。以下均来自历史 Isaac Sim 冻结闭环，未新增物理尝试、训练、网络前向或反事实动作。基线 1c56d06。域偏移实验继续暂停。

### 同一回合的普通成功与精密成功

沿用 [ppo_env](source/pose_while_inserting/pose_while_inserting/ppo_env.py) 和 [engagement](source/pose_while_inserting/pose_while_inserting/reward_00015.py)。无保护失败且第 255 动作自然末子步 inserted 才算普通成功。世界系 Plug 相对目标高度 < 3 mm，沿轴四个关键点的距离和 < 150 mm。绕自身轴转动不改变这些轴上点。世界高度和倾斜 Fixture 的 Z 不同。精密成功额外要求同一末帧的横向范数、轴向绝对值、SO(3) 角度均严格小于各档门限。P1 为 0.50 mm、1.00 mm、2°，P2 为 0.25 mm、0.50 mm、1°，P3 为 0.15 mm、0.20 mm、0.25°。仅作研究描述，不代表制造公差，不改变环境判定。

|独立协议与基础 seed 数|普通成功 / 全尝试|普通 / 合法|末帧 P1 / 全尝试|P1 / 合法|曾进 P1 / 合法|曾退出 / 曾进|末帧已离开 / 曾进|最长 P1 连续保持|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|O 冻结架构整合，1|12/12|12/12|1/12|1/12|4/12|4/4|3/4|缺子步|
|M 两批更新，1|9/9|9/9|1/9|1/9|3/9|2/3|2/3|缺子步|
|A 模块交叉，4|50/60|50/60|1/60|1/60|6/60|6/6|5/6|缺子步|
|T 持续训练，6|144/144|144/144|0/144|0/144|4/144|4/4|4/4|20.83 ms|
|L 学习率初筛，4|35/60|35/35|0/60|0/35|2/35|2/2|2/2|4.17 ms|

P2、P3 在各自可观测时刻均无进入，末帧成功均为 0。T 和 L 的末 24 子步连续达标及带普通成功约束的保持成功各档均为 0。O、M、A 的进入与退出只按动作终点观察，期间可能漏检，缺失子步不作插值。历史严格成功还要求几何连续 0.1 秒、无保护失败、资格时点双指法向力分别超过 0.05 N，缺完整逐子步指载荷，不能完整重放。几何保持单列。

仅清点 285 次原始尝试，260 条有动作，64,634 个实际动作。核对 T 与 controlled-attribution 的 144 个条件一致，后者和 A 对 M 的离线复算不再纳入。对每条轨迹的 GT 及实发 TCP 合并查重。T、L 有 183,600 和 44,625 个 240 Hz 子步。A 保留 9 次滑移保护和 1 次到时未插入。按同 seed、偏移在五模型取共同完整动作前缀，平均 151.7 步，A/B/C/D/E 的平均前缀峰值依次 0.787/0.836/0.822/0.735/0.815 N。末动作不完整的部分留在各自全轨迹。L 有 25 次交接失败，按失败计入全尝试，连续量不填零。无自然末帧的回合单列最后实测状态。

![普通成功和精密成功](assets/precise-insertion-offline-diagnosis-v1/success.png)

### 首次 inserted 后发生了什么

用动作前后真实 T_F_TCP 与手内 T_TCP_P 相乘，在该任务 CAD 目标系计算 X、Y、带符号 Z 和 log(R) 分量，旋转角取向量范数。正 Z 还需向下推进，插入深度用实体前缘最小深度。T、L 容差优先用物理子步直接记录的横向、轴向和角度。分量只在动作边界可得。下表是 T 全 144 回合的描述均值，覆盖各模型，不把回合当独立 seed。接触始于首个 Plug–Socket 合力非零动作。首次 inserted 平均第 159.4 步。

|事件或窗口|XY mm|Z mm|三维 mm|SO(3) °|轴向推进命令 µm/步|窗口内峰力均值 N|
|---|---:|---:|---:|---:|---:|---:|
|接触前|0.369|20.420|20.430|1.272|431.0|0|
|接触至首次 inserted 含当步|0.505|8.032|8.053|2.319|235.9|0.392|
|首次 inserted|0.562|3.078|3.130|2.723|104.8|0.100|
|其后第 25 步|0.598|1.853|1.948|2.839|53.5|0.170|
|其后第 50 步|0.615|1.152|1.310|2.954|27.4|0.149|
|末 50 步|0.635|0.840|1.074|3.014|17.2|0.229|
|末 25 步|0.644|0.681|0.957|3.048|12.1|0.190|
|末 10 步|0.648|0.618|0.915|3.068|10.1|0.173|
|自然末帧|0.648|0.588|0.896|3.089|9.3|0.157|

首次到末帧，深度从 22.22 到 24.71 mm。全部三维平移变好，横向、旋转却各有 130/144 变差。初始、接触前最后一步、首次 inserted 和末帧的平均旋转为 1.047°、1.650°、2.723°、3.089°。偏转在接触前已开始，接触至首次插入增量最大。末帧 Rx、Ry、Rz 绝对值均值 1.518°、1.202°、1.943°，分别在 57、18、69 条中为最大分量。Y 全负、Rz 全正，107 条的 |Y| 大于 |X|。P1 的 XY、Z、角度分别卡住 136、15、131 条，允许重叠。按 P3 归一后 141 条由旋转限制。L 的 35 条全卡在 P1 横向，12 条也超角度，不能指定所有模型都受同一轴限制。

以同一时刻三项误差与门限比的最大值衡量联合偏离，低于 1 才同时达标。T 的 P1 逐轨迹最小值均值 1.447，末帧 1.605，103 条从最佳到末帧上升超过 0.10。4 条进入 P1 的都是初始化模型，最长 5 个子步，全部又离开。三维平移的均值最低点按逐回合取最小为 0.891 mm，末帧 0.896 mm，只有 21 条差超过 0.01 mm。最佳时刻只作回顾，不拼接各轴最小值，也不能当作在线停止策略。

![六轴时序](assets/precise-insertion-offline-diagnosis-v1/axes.png)
![事件对齐](assets/precise-insertion-offline-diagnosis-v1/event.png)
![末帧与联合容差](assets/precise-insertion-offline-diagnosis-v1/tolerance.png)

### 指令、实际运动和接触

按 [Plug→TCP](source/pose_while_inserting/pose_while_inserting/plug_action.py) 审核动作。原始动作乘实际可行比例后按 0.8 mm、0.5° 缩放。实发 TCP 平移为 Plug 增量加力臂 r 减 Exp(ω)r，保留有界控制参考。用动作前误差反号与有效 Plug 指令、真实增量分别比方向。实测旋转增量为 log(R后 R前ᵀ)。这检验的是命令分量，不是绝对 TCP 目标或独立干预。

T 首次 inserted 后，按 X/Y/Z/Rx/Ry/Rz 排列，指向目标的指令占比为 14.85/0.70/100/17.30/60.16/0.31%，物体实际运动朝向目标为 58.30/33.23/98.35/41.26/55.16/41.05%。6 轴指令相邻反号比例均低于 2%，实际 Y 和 Rz 反号约 38.5% 和 46.0%，包括微小运动。轴向命令累计推进 3.552 mm，实测 2.490 mm。T、L 子步均无穿过目标 Z 的证据。末帧仍有平均 4.23 µm 横向和 0.00308° 旋转指令，末 25 步 TCP 相邻平移、旋转变化均值 0.377 µm、0.000079°。存在减速，未验证到位制动和保持。逐轴近区按 P3 相应尺度，近零再取其 10%，属于诊断分箱。插入后 Y、Z 没有近零样本，无法推断零点控制律。

首次至末帧的当步合力峰值、抓持点位移和手内转角分别有 126、91、124 条增大。后段平均峰力 0.286 N，低于接触至首次 inserted 的 0.392 N，不能将载荷描述为单调上升。滑移量取距交接的 39.5 mm 抓持点位移，转角相对交接。合力积分按每子步模长除以 240 后累加，不作矢量冲量。耦合、接触约束、控制参考、执行跟踪和感知偏差的份额无法由指令相关性独立识别。

![纠偏与减速](assets/precise-insertion-offline-diagnosis-v1/response.png)
![接触及手内运动](assets/precise-insertion-offline-diagnosis-v1/contact.png)

### 持续估计及联合优化的闭环证据

O 只有 1976000 一个基础 seed、每组 3 个偏移。手内估计 ADD 为动作前全程指标，以下其余误差均为真实装配。每组普通成功 3/3，只有 A 的 +1 mm 末帧达 P1。

|O|估计 ADD µm|首次 inserted 三维 mm / 旋转 °|末帧 XY / Z / 三维 mm|末帧旋转 °|峰力 N|最大抓持位移 mm|
|---|---:|---:|---:|---:|---:|---:|
|A H5 保持|171.66|3.104 / 0.852|0.532 / 0.370 / 0.648|1.121|0.284|0.0596|
|B 六维保持|82.08|3.087 / 0.760|0.532 / 0.349 / 0.636|1.157|0.340|0.0653|
|C 单帧动态|61.49|3.100 / 0.813|0.560 / 0.285 / 0.629|1.160|0.336|0.0691|
|D 历史动态|59.25|3.086 / 0.884|0.570 / 0.296 / 0.643|1.247|0.321|0.0686|

B−A 的三维差 −0.011 mm，旋转 +0.036°。C−B 的 Z 改善 0.064 mm，横向变差 0.028 mm，三维只改善 0.008 mm。D−C 峰力小 0.015 N，三维和旋转反增 0.014 mm、0.087°。持续估计对几何估计有益，装配净收益和历史的独立价值仍待多 seed 验证。

以下先在基础 seed 内等权平均可用配对偏移，再平均对应训练重复，最后等权统计 seed。T 只用完整重复 2、3 比较 F/S/J，I 独列。J1 单列三维 0.571 mm、角度 3.078°。L 为单次训练，1981019 无合法交接，1981020 仅 −1 mm，连续量有效 3 个 seed。H 和 L 对应 Actor 学习率 3e−5 和 1e−5。各协议只在表内同一段比较。

|协议与模型|XY mm|Z mm|三维 mm|旋转 °|平均峰力 N|合力积分 N s|最大抓持位移 mm|最大手内转角 °|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|T I|0.626|0.415|0.755|1.767|0.344|0.327|0.078|0.789|
|T Frozen|0.689|0.780|1.073|3.504|0.499|0.445|0.134|1.218|
|T Stop|0.658|0.487|0.828|3.382|0.399|0.414|0.081|1.188|
|T Joint|0.696|0.721|1.021|3.046|0.465|0.456|0.110|1.071|
|L I|0.576|0.333|0.671|1.338|0.363|0.324|0.062|0.717|
|L S-H|0.602|0.330|0.700|1.308|0.648|0.380|0.146|0.898|
|L S-L|0.579|0.248|0.640|0.890|0.293|0.256|0.050|0.615|
|L J-H|0.664|0.467|0.822|2.537|0.821|0.557|0.205|0.890|
|L J-L|0.655|0.482|0.821|1.959|0.315|0.361|0.066|0.901|

T 的 J−S 手内 ADD −7.71 µm，末帧实际三维 +0.194 mm，6 个 seed 均变差。旋转 −0.336°，4 个 seed 改善，合力积分 +0.0417 N s。L 降低 Actor 学习率后两组峰力、积分、抓持点位移及装配角度下降，但 J 的三维差仅 −0.001 mm，手内转角未降。J-L 对 S-L 三维 +0.181 mm，旋转 +1.069°。暂无 Joint 综合优于 Stop 或产生精密成功的证据。非独立轨迹不扩大样本量，20,000 次配对 Bootstrap 只反映已有评价 seed，不能补足训练重复。M 仅 Stop 的 0 mm 末帧达 P1。A 仅原模型 1979000 的 0 mm 达 P1。均为冻结物理结果，不含同观测替换模型的推演。

### 奖励解释与待验证问题

按 [AlignmentReward](source/pose_while_inserting/pose_while_inserting/blind_00015.py) 和 [分轴 Huber 代价](source/pose_while_inserting/pose_while_inserting/bridge_00015.py) 核对。轴向、横向、旋转分别按 0.20 mm、0.15 mm、0.25° 归一，奖励是 0.1 倍代价下降，穿透过高的边阻断。T 无阻断。原联合对齐要求 −0.20 < Z < 0.80 mm、XY < 0.18 mm、角度 < 0.30°，连续 5 个安全子步并满足指载荷要求，仅首次给分。

|T 均值|SDF 进展|轴向|横向|旋转|捕获|联合对齐|成功|合计|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|接触前|0.095|5.772|−0.069|−0.242|1|0|0|6.556|
|接触至首次 inserted|0.196|5.898|−0.052|−0.429|0|0|0|5.613|
|首次 inserted 后|0.081|1.245|−0.058|−0.146|0|0|10|11.122|
|末 25 步，已含于上行|0.004|0.110|−0.008|−0.030|0|0|10|10.076|
|全程|0.372|12.920|−0.179|−0.817|1|0|10|23.29|

完成普通插入可得 +10，首次 inserted 本身不立即支付。连续代价能区分精度，但保持不动没有额外进展，亦无直接制动、持续保持、低力或低滑移项。若只看未阻断几何项，T 从末帧精确到零的平均剩余代价对应 +1.812 分，不含其他项或可达性假设。曾进 P1 的 4 条从首次进入所在动作结束至末帧，全都退出且除 +10 外仍获正进展 0.037–0.250 分。这里没有同状态停止对照，不能断言继续推进优于保持。接触恶化只能经姿态、进展或失败等间接反映。

![奖励与装配](assets/precise-insertion-offline-diagnosis-v1/reward.png)

优先单独验证末段同时对齐与保持的奖励，保留普通成功、保护和原对照，同时报告装配精度、24 子步保持及力与滑移。另做匹配多 seed 的持续定位开关、到位减速和执行跟踪闭环对照，才能区别感知、策略与接触动力学。这里只提出假设，未改奖励或开启新实验。

### 离线复算入口

远端 pose2insert 使用 Python 3.11.18、NumPy 1.26.4、SciPy 1.17.1、Matplotlib 3.11.2。下列脚本只写派生文件和图，不调用仿真。已有结果优先只读查表。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2
python scripts/precise_insertion.py
python scripts/precise_insertion_stats.py
python scripts/precise_insertion_figures.py
```

- 输出在 `~/.cache/pose_while_inserting/joint-ppo/precise-insertion-offline-diagnosis-v1/`。audit.json 给出五套原始路径与复算误差。逐动作末点和子步的最大数值差 6.69e−5 以内（分别以 mm、度计），奖励求和最大差 1.78e−15。每个回合均核对实发动作历史、杠杆、关键点、原成功和时间对齐。
- counts.csv 保存全尝试及合法分母，episodes.csv 记录每次尝试、最小值及其时刻和同刻最佳联合状态。stages.csv 保留各阶段、共同完整前缀和尾窗。axis.csv 包括指令对负误差回归斜率、近零偏置、方向、反号及运动差。对应 *_seed 和 *_mean 先后按偏移和 seed 聚合。paired_offsets、paired_seed、paired 保留同条件相减、重复和评价 seed 区间。空值和 NaN 均表示不适用或缺失。
- frames/*.npz 中 err 有初始加各动作后状态。第 i 个命令对应 err[i] 至 err[i+1]。geo 是动作后 XY、Z、角度，sample_geo 按实际归档最高频率保存，sample_time 为相对秒。net_N 为各动作内峰力，force_time 为每动作合力幅值积分，无子步时缺失。仅脚本、图与文档提交 Git。

## precise-insertion-oracle-diagnosis-v1

**在现有原孔口协议中，给出每一帧完全准确的手内位姿也没有带来可靠的精密到位。** 另一份只在局部 Bridge 任务上验证的 Actor 有严格成功记录。两个结论对应不同的初始状态、策略权重与终止条件。

### 原孔口 GT 归档与权重

基线 34668c0。在远端 pose2insert 中只用 CPU，复用 [原装配评价](scripts/precise_insertion.py) 及前节 P1/P2/P3 定义，未启动仿真、学习或恢复任务。只读历史物理 GT 和实发控制，未计算 Encoder。以下相对路径从 `~/.cache/pose_while_inserting/joint-ppo/` 开始。

- `oracle-near-hole-inserted-from-zero-v1/round_30.pt` 的 SHA-256 为 `a7f7d8fdeb9f272efbfcbe5cb6e5e78ecc6cfe32c0f503992d9228307a84a158`，与 frozen-perception 清单一致。新版 `joint-memory-ppo-update-v1/round_30.pt` 整文件为 `fd192629c730330b46f3b65355f8041d7819a358415b9708a245638ea832223c`，封装不同，Actor 全部权重和 log_std 逐张量相同。独立 Bridge `oracle-bridge-task-relative18-v1/round_10.pt` 为 `890fbb45c45b4ecdd8014216f6245b099961361e967f8afb3581f0f20844ff2a`。
- `tactile-near-hole-frozen-perception-v1/test/source_gt` 是历史留出 seed 1971430–1971445。1971441、1971442 短抓持稳定窗口失败，保留全尝试分母。另有 `regression/gt` 的 21001–21004。原孔口的 `after` 同四条，逐帧初态、手内 GT、关节及 TCP、动作、目标、时间、载荷、奖励一致，仅计一次。Bridge eval10 与 perception-ablation/gt 的七条合法轨迹同样重复。
- 确定性 18D Actor、bounded-reference、Plug-centric、原孔口未插入交接、自然第 255 动作末子步 inserted。逐动作核对 GT 来源、在线位姿、18D 输入和旧权重前向。4,590 个原孔口动作中使用的手内位姿与真值完全一致。含 Bridge GT 在内，CPU 复算 tanh 动作最大差 1.79e−7。无 GT 替换新控制的操作。

|来源|普通成功 / 全部|普通 / 合法|末帧 P1 / 合法|曾进 P1 / 合法|末帧 P2、P3|曾进 P2、P3|
|---|---:|---:|---:|---:|---:|---:|
|历史留出|14/16|14/14|0/14|1/14|均 0|均 0|
|历史回归|4/4|4/4|1/4|1/4|均 0|均 0|

留出 1971434 曾进入后退出。回归 21002 末帧 XY 0.4976 mm，Z +0.4599 mm，旋转 1.8627°。仅按动作终点判断进入，不能把连续动作样本换算为连续 24 子步保持。未观测部分保持未知。

|末帧有符号均值|X mm|Y mm|Z mm|Rx °|Ry °|Rz °|三维 mm|SO(3) °|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|留出|−0.237|−0.548|+0.368|−0.910|−0.153|+1.022|0.711|1.529|
|回归|−0.170|−0.529|+0.355|−0.797|−0.178|+0.942|0.673|1.342|

留出初始 Z 为 26.382–26.466 mm，XY 0.057–0.546 mm，角度 0.591–1.486°。初始 9 条 Y 正、5 条 Rz 负。末帧 Y 全负，Rz 全正，回归也如此。留出 14 条末帧全超 P1 横向上限，另 3 条超角度上限。末帧六轴绝对误差均值依次 0.237、0.548、0.368 mm，0.910、0.522、1.022°。

|留出事件|XY mm|Z mm|SO(3) °|Y mm|Rz °|
|---|---:|---:|---:|---:|---:|
|交接|0.340|26.423|1.062|+0.103|+0.123|
|接触前最后一步|0.507|14.186|1.084|−0.334|+0.419|
|首次 inserted|0.562|3.066|1.327|−0.491|+0.793|
|之后第 25 步|0.581|1.707|1.406|−0.475|+0.898|
|之后第 50 步|0.570|0.906|1.448|−0.500|+0.980|
|自然末帧|0.603|0.368|1.529|−0.548|+1.022|

接触定义为首个合力非零动作。接触前的 SO(3) 仅 6/14 净增加，只有 1971431 每步都增大。首次 inserted 平均第 162.1 步。此后横向、角度各有 12/14 净恶化，10/14 同时恶化。回归对应 3/4、4/4。轴向仍明显改善。计数单位为独立 seed，测试和回归不混合。

### 命令、控制参考、跟踪与手内运动

[CAD 定义](source/pose_while_inserting/pose_while_inserting/automate_00015.py) 的目标是 Fixture 系单位变换。姿态数组按 xyz、wxyz 读入。用装配误差向量 e(T,H) 表示 TCP 位姿 T 与手内变换 H 乘积的平移和 SO(3) 对数，单位 mm 和度。物理控制旋转为 F 系左乘。逐帧检查矩阵真值、TCP 数组、Critic 和 Actor 的几何输入。上一实发动作为 TCP 命令。旋转增量先用刚体关系复合，再对相邻状态的对数坐标做差，避免直接相加原始旋转向量。

动作 t 的实测 TCP 为 T，上一目标减实测的位置和旋转残差分别按向量模长限制到 0.10 mm 与 0.10° 得到基座 C。核验 [执行逻辑](source/pose_while_inserting/pose_while_inserting/ppo_env.py) 和 [力臂映射](source/pose_while_inserting/pose_while_inserting/plug_action.py)。在基座朝向下计算力臂，实际 TCP 目标为 D。依次比较 e(T,H)、e(C,H)、e(D,H)、e(T下一帧,H)、e(T下一帧,H下一帧)。这五个状态之差精确区分参考、命令、跟踪和手内变化。留出组 14 个回合先各自逐步求和再取均值。

|分解项|Y mm|Rz °|
|---|---:|---:|
|原始 Plug 命令缩放后之和，所有 α=1|−1.948|+0.858|
|参考残差含旋转力臂|−10.156|+2.288|
|Actor 对基座的实际目标增量|−1.948|+0.861|
|每步目标相对当前实测的理论纠偏量合计|−12.104|+3.149|
|实际跟踪相对该目标的差|+11.379|−2.290|
|实测 TCP 在每步手内位姿固定时的贡献|−0.724|+0.859|
|手内变化附加量|+0.073|+0.040|
|装配实际净变化|−0.651|+0.899|

行间包含小计。每步目标相对实测含重复携带的残差，不能当作运动路程。相邻指令目标都用当步同一抓姿换算，目标步进累计为 Y −0.810 mm、Rz +0.861°。实际 TCP 原点 Y 反而移动 +0.429 mm。按每步实测 TCP 最短旋转弧积分 ω×r，其中绕 X 的力臂贡献 −1.153 mm，绕 Z 约 +0.00004 mm。手内变化部分抵消了负 Y。Rz 增量主要来自刚性 TCP 运动。首次 inserted 后有效目标对 Y、Rz 指向零的比例仅 0% 和 3.05%，物体实测分别 34.10% 和 41.04%。这说明偏差已在指令及力臂耦合中出现，无法从闭环记录唯一确定学习目标、跟踪或接触约束各自的因果作用。

![GT 控制下装配偏差和实测运动分解](assets/precise-insertion-oracle-diagnosis-v1/oracle.png)

### Bridge、几何伺服与到位后保持

以下均为局部任务，严格成功要求 P3 几何约束连续 24 个物理步，确认时双指法向力各 >0.05 N，无保护失败，成功在该物理子步终止。历史成功后另固定成功瞬间实测 TCP，原 OSC 执行 240 子步，保持段不计入策略。按归档成功事件、可用 settled_ticks 及 hold 汇总复核，不插值。表中顺序是 XY mm、带符号 Z mm、角度 °。

|归档与控制|实际交接均值|策略终态均值|严格成功 / 尝试|成功后整秒几何保持|
|---|---:|---:|---:|---:|
|Bridge round_10 GT|0.134 / 0.447 / 0.207|0.038 / −0.028 / 0.167|7/8|6/7|
|同一 Actor 旧触觉递推|0.134 / 0.451 / 0.207|0.484 / 0.059 / 1.315|0/8|无成功|
|oracle-bridge-pgs-v1/align|0.135 / 0.448 / 0.207|0.028 / 0.086 / 0.038|7/8|7/7|
|oracle-near-goal-pgs-v1/align|0.411 / 1.559 / 0.460|0.008 / 0.086 / 0.007|5/8|5/5|
|同目录 easy_hold，旧 easy 第 5 轮|0.038 / 0.415 / 0.048|0.073 / 0.154 / 0.078|7/8|7/7|

Bridge GT 实际起点 Z 0.369–0.541 mm，XY 0.011–0.223 mm，角度 0.026–0.367°。36081 交接失败。36090 虽严格成功，后续锁 TCP 的角度峰值 0.25188°，曾超界。旧触觉组七条合法全部超时，不能外推至新感知。easy_hold 来自小误差成功邻域。侧壁组验收剩余 1–2 mm，要求 0.05–0.50 N 连续五子步接触。两组 align 是 [alignment_command](source/pose_while_inserting/pose_while_inserting/joint_ppo.py) 直接使用 GT 的几何伺服。按 0.35 倍位置和角度误差纠偏，平移限 0.10 mm、旋转限 0.12°，XY <0.15 mm 且角度 <0.25° 才推进 Z，轴向限 0.08 mm，并绕 CAD 原点补偿力臂、反解参考基座。它与学习策略分开评价。

**持续训练的 144 条轨迹进入 Bridge 的数量为 0。** 按物理交接验收范围而非仅采样范围检查。成功邻域 Z 0.30–0.60 mm、XY ≤0.08 mm、角度 ≤0.10°。其余三类 Z 0.30–0.70 mm、XY ≤0.29 mm、角度 ≤0.46°，以 XY ≥0.15 mm、角度 ≥0.25° 区分横向、旋转、联合。183,600 个子步逐点核对，106/144 进入宽轴向带，同刻横向满足宽限仅 3/144，同刻角度满足宽限为 0，轴向带内全局最小角度仍为 0.666°。连最宽外包范围都没进入，不能认定可直接切换。这里只筛几何必要条件，不等价于完成物理 reset 或安全验收。原孔口 GT 留出也在所有已记录动作边界均未进入。

### 后续最小闭环设计，未授权执行

- A 的原孔口 GT 问题已有直接证据，不重复消费旧清单。若将来需外部复核，单独用相同第 30 轮、原孔口交接和第 255 步判据，在新 seed 完整记录 GT、指载荷及子步，不与 Bridge 合并。
- B 优先单独从原 Bridge 四类分布交接。建议四类各预锁 2 个新基础 seed，四组匹配共 32 次尝试，单环境、分组独立进程，平衡执行次序，失败保留，不重试。首帧、控制前缀、首次分化和接触条件逐 seed 核对。此规模只用于机制验证。
- 统一冻结 Bridge round_10 的 18D Actor。G 用逐帧 GT。H 用原孔口 current Encoder 与连续 B 六维首帧保持。C 和 D 同一首帧分别加原五折平均单帧动态头和 30 帧历史动态头。动态更新相对本回合首帧，各自重建参考与观测锚点。Actor 与力臂严格使用同一个实际接受位姿。预测组无 GT 回退，先核对 Bridge 观测及 CAD 有效性，失败按原规则计入。
- 主对照 C−H、D−H 检验持续定位，D−C 检验历史，D−G 描述与真值差距。严格成功按全部与合法分母列示。逐子步保留 P3 最长保持、首次达标时间、终态六轴误差、峰力及模长积分、抓持点位移和手内旋转。成功后的固定 TCP 一秒保持独立列示，未成功不填零。比较全轨迹及共同前缀，以基础 seed 配对，按类别报告。该设计只能检验局部能力，另需研究原孔口如何先进入局部范围。

[CPU 分析入口](scripts/precise_oracle.py) 为 `CUDA_VISIBLE_DEVICES="" python scripts/precise_oracle.py`，仅更新派生文件与图。现有归档 `~/.cache/pose_while_inserting/joint-ppo/precise-insertion-oracle-diagnosis-v1/` 可直接读取 checks.json、duplicates.csv、episodes.csv、stages.csv、motion.csv、frames、historical.csv、bridge_motion.csv、bridge_reach.csv 以及分来源均值表。缺失连续保持不补零。

## near-hole-online-pose-ablation-v1

2026-12-18 从 `676ac81` 完成原孔口冻结闭环初筛。问题是持续估计在完整插入中带来了什么实际收益。**在三组都合法的条件下，持续估计减少了真实末帧的轴向误差。成功率已饱和，横向对齐和接触质量未同步改善。30 帧历史方案未显示超出单帧动态的稳定收益。**

### 锁定设计与交接

沿用 `scripts/joint_reintegration.py` 单环境冻结闭环、AutoMate 00015、倾斜 Fixture、原随机抓姿与悬空孔口、原 OSC、限幅参考、保护、奖励和第 255 动作安全自然末帧 inserted。4090 D 上的 Isaac Sim 仿真，无实物试验。原孔口 `oracle-near-hole-inserted-from-zero-v1/round_30.pt` 的 Encoder、18D Actor、Critic 全部冻结，哈希 `a7f7d8fdeb9f272efbfcbe5cb6e5e78ecc6cfe32c0f503992d9228307a84a158`。各回合检查参数与 buffer 未变。Actor 与 Plug→TCP 映射均用同一在线预测。GT 只用于原物理检查、监督记录、奖励和评价。无 PPO、课程、Bridge、默认部署或权重变更。

三组共用 217 个标定的先验和 `current_B_fixed`。B 只保持手内位姿，仍随 TCP 测量更新装配误差。C、D 用各自历史动态实验的五折有效系数等权平均，在实测与 CAD 参考的 Memory 差分上减去首帧锚点，分别使用当前帧或最多 30 帧真实因果历史，按原抓持点几何从首帧恢复。首帧动态量严格为零。D−C 比较包含相应的配套读出差异。

锁定前查重 235 份历史清单和记录。1982000–1982003 各覆盖 0、−1、+1 mm，组内顺序按 seed 和偏移循环 BCD、CDB、DBC。36 次全部消费，无重试或补样。26 个合法回合均完整执行，合计 6,630 个动作及 33,150 个 240 Hz 子步。10 次交接失败均未执行策略动作。

|组|全部尝试|合法交接后|0 mm|−1 mm|+1 mm|首次 inserted 步 / 秒|末帧 P1 / P2 / P3 成功数|
|---|---:|---:|---:|---:|---:|---:|---:|
|B 保持|8/12|8/8|2/4|3/4|3/4|160.00 / 3.333|0 / 0 / 0|
|C 单帧动态|9/12|9/9|3/4|3/4|3/4|160.22 / 3.338|0 / 0 / 0|
|D 历史动态|9/12|9/9|3/4|3/4|3/4|160.33 / 3.340|0 / 0 / 0|

- 1982002 三档三组都因实际孔口 X 为 −0.516 至 −0.518 mm，越过 ±0.50 mm 交接门限而失败。1982000 零偏移 B 在 reset IK 后抓持漂移或速度检查失败。**不能将这一次差额归给持续估计。** 滑移保护、碰撞、过载、超时失败和非法定位均为 0。首次 inserted 为首次满足的动作末时刻，从交接起算。P1/P2/P3 只作辅助，沿用上一节诊断口径，末帧最小横向误差已达 0.509 mm，超过最宽的 P1 横向门限。
- 同条件抓取放置参数全部相同。三组共同合法的 8 个条件中物理交接、关节、本体、双侧 RGB、参考与有效域、首帧预测、Actor 输入、Plug 和 TCP 首动作均逐值相同，动作从第 2 步分化。额外的 1982000 零偏移 D/C 初始 Plug 在 Fixture 内相差 4.33 µm，RGB 有 62 个通道值不同，首帧预测平移差 1.59 µm，首条动作已不同。保留此对，同时给出严格一致子集。
- 对 26 条合法轨迹各自的原始首帧分别重放 B/C/D，78 次均与该帧在线预测逐值一致。逐动作复核 Actor 输入、策略均值、Plug→TCP 力臂、上一实发动作和目标，输入最大绝对差 5.46×10⁻⁵，满足原检查。逐子步核对时钟、峰值和每动作末装配 GT。分化后的同一步不能当成同一物理观测。

![全尝试、合法分母与各组实际物理表现](assets/near-hole-online-pose-ablation-v1/outcomes.png)

### 匹配后的实际插入

先在回合内汇总，再对同 seed 下的可配对偏移等权，最后对基础 seed 等权。全部尝试包括 4 个 seed，连续指标只有 3 个有效 seed。下表为三组共同合法且首帧完全一致的 8 组条件，每组 8 个回合。XY 为横向模长，Z 带符号，3D 为同一末帧误差向量的模长，均取真实 Plug 对目标。力积分为子步合力幅值之和除以 240，不能解释为矢量净冲量。手内运动取每回合抓持参考点位移、手内旋转相对初态的子步最大值，再按上述单位汇总。

|组|首次步|XY mm|Z mm|3D mm|SO(3) °|峰值 N|积分 N·s|抓持点 µm|手内转角 °|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|B|160.00|0.633|+0.459|0.783|1.782|0.288|0.261|62.1|0.757|
|C|160.11|0.639|+0.367|0.740|1.742|0.259|0.265|61.1|0.788|
|D|160.33|0.656|+0.370|0.758|1.803|0.293|0.271|66.0|0.818|

按每个对照的全部共同合法条件计算。末行另限首帧一致。单位分别为 µm、度、N 和 N·s。实际装配与感知误差分列。

|对照|条件数|末帧 XY|末帧 Z|末帧 3D|末帧角度|峰值|积分|抓持点|手内转角|ADD|动态 ADD|端点预测|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|C−B|8|+5.7|−92.3|−43.9|−0.040|−0.030|+0.0033|−1.0|+0.031|−8.45|−44.56|−14.62|
|D−B|8|+22.9|−89.2|−25.5|+0.021|+0.004|+0.0094|+3.9|+0.061|−6.67|−40.65|−9.65|
|D−C|9|+12.0|−4.4|+9.7|+0.015|+0.032|+0.0026|+4.1|+0.001|+2.25|+4.37|+5.98|
|D−C 首帧一致|8|+17.2|+3.1|+18.3|+0.061|+0.034|+0.0061|+5.0|+0.030|+1.78|+3.91|+4.97|

按 1982000、1982001、1982003 顺序，C−B 的末帧 3D 差为 −51.8、−18.4、−61.3 µm，D−B 为 +3.9、−21.8、−58.7 µm，D−C 的全部配对为 +30.0、−3.5、+2.6 µm。C、D 相对 B 的末帧 Z 在三个 seed 均减小。D−B 的 XY 和接触积分却在三个 seed 均增加。C 的峰值较低，未见积分同步减少。三组首次插入时间均接近 3.34 s。

![逐基础 seed 的成对变化](assets/near-hole-online-pose-ablation-v1/contrasts.png)

### 感知变化与偏移效应

下表仍取共同 8 对。每格依次为完整 CAD ADD / 相对首帧的动态 ADD / 实体插入端中心预测误差，单位 µm。动作前感知只使用当时已获得的观测。首次非零合力所在动作的动作前帧仍属接触前，首次 inserted 所在动作的动作前帧仍属插入前。三组首帧 ADD 同为 69.73 µm。

|组|接触前|接触至首次 inserted|首次 inserted 后|全程|
|---|---:|---:|---:|---:|
|B|70.42 / 2.57 / 146.05|71.07 / 69.85 / 135.45|121.09 / 134.26 / 265.12|90.97 / 75.60 / 190.36|
|C|71.40 / 4.56 / 149.30|79.31 / 32.41 / 168.49|96.62 / 48.60 / 210.34|82.52 / 31.04 / 175.73|
|D|71.35 / 4.37 / 149.20|78.42 / 36.21 / 167.43|100.52 / 53.75 / 220.55|84.30 / 34.95 / 180.71|

两种更新都更准确地跟踪了接触后的相对运动，但在接触至首次插入阶段，绝对 ADD 和端点误差都更大。全程绝对 ADD 的收益主要出现在首次 inserted 后。动态 ADD 去除首帧误差，闭环还改变后续接触和手内运动，单凭动态精度不能推出更好的实际入孔。

按偏移列出三组共同条件，格内为 B / C / D。零偏移只有 2 个共同 seed，另两档各 3 个。

|偏移 mm|全程 ADD µm|末帧 XY mm|末帧 Z mm|末帧 °|积分 N·s|
|---|---:|---:|---:|---:|---:|
|0|85.1 / 67.6 / 64.5|.609 / .600 / .636|.409 / .324 / .295|1.646 / 1.662 / 1.702|.208 / .265 / .235|
|−1|85.2 / 56.9 / 62.2|.619 / .641 / .665|.481 / .392 / .382|1.824 / 1.828 / 1.821|.281 / .271 / .265|
|+1|101.9 / 121.0 / 123.9|.644 / .651 / .645|.446 / .337 / .356|1.766 / 1.691 / 1.772|.266 / .255 / .289|

−1 mm 下 C、D 的全程 ADD 改善最大。+1 mm 下两组的动态 ADD 从 77.16 分别降至 34.67、40.52 µm，但全程绝对 ADD 和端点误差更差，真实轴向残差却仍然减小。不同误差不呈简单对应关系。这批数据只支持初筛，不能据此认定历史信息无效或更换部署。图中分组均值使用各自全部合法回合，含额外的零偏移 C、D 轨迹。

![分阶段和偏移下的估计误差](assets/near-hole-online-pose-ablation-v1/pose.png)

**后续建议，仅讨论。** 优先独立控制合法交接时的 Plug–Socket 横向偏移与小角度倾斜，记录采样值与落地值，避免把交接拒绝当成策略失败。随后细分正负抓持 X，尤其是 +1 mm 邻域。再单独改变指面摩擦或预载，检查较大真实手内运动下持续跟踪的收益。当前筛查没有操纵摩擦或证明其作用。未启动随机化、课程或训练。

### 归档和复核

- 远端 `~/.cache/pose_while_inserting/joint-ppo/near-hole-online-pose-ablation-v1/` 下的 `manifest.json` 固定权重、协议、顺序和查重来源。`zero|minus|plus/组/seed/` 下保留原始 `eval_<seed>.npz`、`record.json`、`timing.json` 和 `substeps.npz`。失败保留记录和实际空序列。物理采集由 `scripts/near_hole_online_pose.py` 的 plan、physical 入口执行，已锁定且消费完毕，禁止重复启动。
- 直接读取 `episodes.csv`、`summary.csv`、`summary_matched.csv`、`paired.csv`、`seed*.csv`、`contrasts_{all,exact}.csv`、`curves/`、`figures/`。exact 按首帧一致限制。分组计数的分母按尝试、合法交接分别给出。无动作的回合不填造物理或定位值。CSV 中末帧 XY、Z、position、slip 单位为 mm，转角为度，ADD 与 tip 为 µm。
- 如需从归档复算，在已有 pose2insert 环境和仓库根目录使用 `POSE_DIAGNOSTIC_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python scripts/near_hole_online_results.py`。沿用原分析 Kit、冻结 CUDA 模型和静态参考渲染，不创建物理回合。以日志中 12 个 CHECKED 与独立的 COMPLETE 行确认通过，不能仅凭 Kit 退出码。此操作重写派生表和曲线。随后 `python scripts/near_hole_online_plots.py` 从表格重写归档及仓库图。旧实验缓存、工作权重与默认部署保持不变。
