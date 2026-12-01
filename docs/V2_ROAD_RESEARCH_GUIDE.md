# DriveSense-X 道路感知研究与演示指南

## 用一个路口问题串起项目

公交车遮住斑马线行人时，系统需要区分三件事。检测器这一帧有没有可用框，跟踪器可否延续同一身份，以及计算能否在该帧截止前完成。当前框缺失时，历史还能给出短时二维预测。行人重新出现时，当前真实观测才有资格参与身份确认。

计算机科学的主线是状态估计、缺失观测下的时序学习、身份关联和有截止时间的资源分配。智慧交通的主线是路口混行、遮挡、新出现目标和弱势道路参与者的可观测性。两条主线用同一帧、同一标注分母和同一时限对齐。

## 不加载模型的演示

~~~powershell
python -B -m drivesense.v2.road_demo --format markdown
~~~

合成用例运行现有 V1 全量和 V2 按需追踪器，共用 RGB、检测框、外观编码和脚本时钟。轨迹 ID、crop 决策、Kalman 证据和事件来自代码实际执行。八帧包含遮挡、重现、缺检、预算限制、一次晚到与一次丢弃。两组各有六帧及时完成，实际发起的合成 crop 分别为 11 和 5。这些是固定测试输入下的动作计数，真实设备耗时和道路识别效果均为 `SERVER_VALIDATION_PENDING`。

面试中先用其中一帧说明当前检测和历史预测的差别，再解释离线标注为什么能判断缺检。接着给出可证伪的研究假设，即按需策略在固定预算或明确质量护栏下减少真实外观计算，同时保持遮挡重现及行人身份质量。

## 实验按问题推进

| 要回答的问题 | 首个独立对照 | 看什么 |
| --- | --- | --- |
| 同一固定检测器下，按需计算减少了什么 | 相同编码器和 matcher 的 full、heuristic selective 与 equal-cap random/value 对照 | 每个计划输入的实际 crop，首见与遮挡回归，确认率，后续真机及时率 |
| 是否值得让运动参与候选恢复 | 原 Kalman、残差 shadow、相同 matcher 的软证据与有限恢复 | 先看一步中心误差、预测椭圆的覆盖及面积，再看候选召回与误恢复 |
| 最终完整配置能否按时给出道路证据 | `paced-v1` 与 `paced-v2`，只在开发集拆掉有解释力的模块 | 同一真实配置的计划帧、及时、逾期、丢弃，关联和道路切片指标 |

道路切片优先看行人、合理可标注的骑行者、小目标、标注确认的遮挡重现、混行、密度以及夜间属性。骑行者以独立类别统计。覆盖不足保留在报告分母内。大型车辆交叠是二维遮挡代理。真实前融合车侧与路侧预测、坐标、时间和许可齐备后，车路协同才有独立的 3D 验证条件。

## 固定输入的配对道路评测

在获批的服务器实验产生两份审计轨迹后，用同一份 BDD MOT 原始标注生成比较。

~~~bash
python -m drivesense.v2.road_compare \
  --baseline "$RUN/paired/paced-v1.tracks.jsonl" \
  --candidate "$RUN/paired/paced-v2.tracks.jsonl" \
  --ground-truth "$MOT_LABELS" \
  --output "$RUN/paired-road.json" --service-episodes
~~~

命令核对开发或最终分区、检测器和编码器工件、完整同序 RGB 列表、5 Hz 原生注释时基、共用帧实际检测输出，以及 paced 计划时钟。涉及丢帧的情况保留计划帧，并记录没有可比的当前检测一侧。缓存实验采用同一共享缓存，单列为缓存回放。软件、平台、设备字段和精度相同仍需结合服务器运行环境确认同卡与同负载。

`drivesense-road-audit-v2` 为 GT 切片提供样本摘要与逐序列分母，并将模型自身的资源压力标记留在诊断区。`localized_delivery` 允许将位置已确认但身份归因存在并列的样本计入定位完成。`confirmed` 要求 P0 唯一归因。身份不连续和恢复率分别使用对应的 GT 切片报告，查看有效标注数量、支持类数量和两组的绝对计数。时限比率和 crop 使用计划输入作分母。序列重采样得出 candidate 减 baseline 的 95% 区间。只有一个支持序列时仅报告描述性差值。所有区间以对照证据为准，解释时先看支持序列数和护栏。

路口事件层将首见、明确遮挡后重现和未标记间隔后的重现分别建组。从 GT 起点比较指定时限内检测、定位、唯一身份及原 ID 恢复。可见期提前结束、帧标注未知或片段终止时，报告保留右删失。缺少可靠旧 ID 与匹配歧义各有独立计数。`hit` 为共同 GT 起点分母上的已验证比例。回放时限使用原运行轨迹记下的完成时刻，排除额外离线分析和演示渲染。要核对单个遮挡事件，可用 `python -m drivesense.v2.road_episodes --include-episodes` 导出逐事件证据。

## 缺失外观时的关联对照

使用相同固定检测器，以 `mine-temporal --role development --observation-policy selective` 生成独立工件。在同一批候选上分开观察当前外观、有无有效历史、竞争身份和几何回退。Brier、NLL、校准分箱、同帧竞争及留存图上的匹配结果各自报告。原始可见性窗口使用另一套拟合和去重分母。

~~~bash
python -m drivesense.v2.temporal_audit --input "$RUN/temporal-development.npz" --policy "$POLICY" \
  --checkpoint "legacy=$RUN/temporal-selective-distribution/last.pt" \
  --checkpoint "independent=$RUN/temporal-mask/last.pt" --output "$RUN/temporal-audit.json"
~~~

## 让路口目标优先获得有限计算

`vru_reserve` 默认关闭。开启后，已有预算内为行人或原模型能独立识别的骑行者保留少量 crop。只有疑似重现、历史尚未建立或同类竞争明显的目标有资格。名额由已校验的耗时表与总上限约束。调度完成后再读时钟，已耗完预算时缩减或撤下待发动作。日志逐项保留优先原因、边际分数、估计耗时与取消。自行车检测仍按自行车计数。

用 `crops-value` 与 `crops-value-road-reserve` 配对，随机两组作为相同名额的独立对照。共同检测输入、真实硬件、总预算和价值模型需要随工件核对。先用 `capture-cost` 采集外观编码的分阶段成本，以每档至少 20 个独立语料帧估 p95，保留外部调度和输出预算。最后再比较完整 paced 结果和其他类别退化。

## 运动分布开发审计

同一固定输入先生成与拟合、校准序列无交集的 `mine-motion --role development` 工件。用已训练的残差 checkpoint 进行离线审计。

~~~bash
python -m drivesense.v2.motion_audit \
  --input "$RUN/motion-development.npz" --policy "$POLICY" \
  --checkpoint "$RUN/motion.json" --output "$RUN/motion-development-audit.json"
~~~

比较原 Kalman、校准前残差及交付 checkpoint，报告像素及按框尺度归一的中心误差、概率负对数似然，以及 50%、90%、95% 椭圆覆盖与面积。标注缺失、身份不可信及隐藏目标导致的删失另计。结果只对应预关联的一步二维中心预测。正式身份收益需用 soft/recovery 对照确认。

## 项目讲述顺序

1. 给出一段斑马线遮挡时间线，展示当前观测、已见轨迹预测和时限状态。
2. 说明输入因果顺序。先走固定检测，按过去的可信状态生成候选，再决定给谁取 crop，最后用真实当前外观和历史做匹配。
3. 展示同分母的失败记录。把缺框、未确认、身份不连续和晚到分别呈现。
4. 讲清当前证据层级。代码、合成演示和本地测试已具备。真实数据效果、GPU 性能和独立车路结果继续列为 `SERVER_VALIDATION_PENDING`。

[实验协议](V2_0_EXPERIMENT_PROTOCOL.md) · [服务器执行 Prompt](V2_0_SERVER_EXECUTION_PROMPT.md) · [车路协同门禁](V2_0_COOPERATIVE_PERCEPTION_FEASIBILITY.md)
