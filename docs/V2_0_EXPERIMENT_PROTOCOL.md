# DriveSense-X V2.0 实验协议

主矩阵为 [experiments.v2.json](../configs/experiments.v2.json)，协议 `drivesense-v2-research-v1`。基础驱动配置 [mot.v2.example.json](../configs/mot.v2.example.json) 使用一个固定后端。现有 Frozen Core 7 组和 refinement 5 组仍由历史矩阵解析。所有确认性指标当前为 `SERVER_VALIDATION_PENDING`。

| 研究问题 | 报告所需的固定对照 | 门禁与停止规则 |
| --- | --- | --- |
| 原检测器、DINO、D1 | 现有固定 detector，四格全量/按需与启发/Attention，D1 rank 与 BCE、三记忆容量/暂存组 | 缓存和最终评价须同一 detector SHA、映射、置信、精度及 encoder。类表与实际观察一起审计，特别列 rider 覆盖。 |
| T1-A | `v1-attention`、`temporal-selective-distribution`、`temporal-mask`、`temporal-relations`、`temporal-window` | 相同 train 分区、固定 detector、模型容量及计划优化预算。用真实 selective replay 训练。逐项报告缺 q、有无有效历史、门控、AssA/IDF1 和同 ID 恢复。 |
| T1-B | `motion-kf-shadow`、`motion-learned-shadow`、`motion-soft`、`motion-recovery` | 保留不规则间隔、校准集切分和图像尺度。报 ADE/FDE、概率覆盖、区间面积、新候选真边、错误复活。过宽或较高误复活时回到 soft 或 KF。 |
| T1-C | `v1-heuristic`、`crops-full`、`crops-random`、`crops-value` | 固定资源上限和同设备成本表。随机与价值策略有相同可用预算，实际 crop 数另报，并在资源匹配的运行点作比较。追踪获批动作、真实执行、未提取和限流原因。 |
| 行人与骑行者的有界外观优先 | `crops-value` 与 `crops-value-road-reserve`，再用对应两组随机分配 | 保持 detector、encoder、模型、成本表、时限和总上限相同。仅增加一份已有预算内的可选优先名额。比较首见、遮挡重现、同 ID 恢复、其他类别及整体资源。 |
| 道路语义与事件 | `road-events`、`road-context-sidecar`、`road-context-feedback` | 同帧或有效配准及第三方训练分区门禁。冻结语义实验可比较上下文关闭、可用与置乱/作废；严格封存用经审查的训练来源。道路反馈有害时回到只读层。 |
| 集成 | `paced-v1`、`paced-v2`，开发集追加已选模块的单开关拆解 | 同 detector、encoder、相同输入帧率与计划 deadline。集成 matcher 或记忆发生语义变化后重新挖样和拟合价值。若最终配置使用道路反馈，paced 配置也启用 live 道路头。 |
| T3 独立车路 | 车端、及时全接收、等实际字节的确定排序、包过期/丢失与无路侧输入 | 先通过 [双侧预测门禁](V2_0_COOPERATIVE_PERCEPTION_FEASIBILITY.md)。合成、实测通信及配置模拟分别登记。 |

## 分区与封存

训练索引覆盖训练序列。运动校准默认在训练角色内部锁定与拟合序列不重叠的 held-out 子集，开发集用于决策，最终集只运行冻结的 case。可选择开发角色的独立校准子集，之后整开发角色运行会被拒绝，需要事先改用不同、明确的评估清单。道路关键帧与 MOT 通过同一视频身份隔离，原生标注切片对所有策略使用同一分母。

至少预注册种子 19、37、73，记录随机调度、权重训练与挖样使用的 seed。先抽检稳定性，再使用序列级配对置信区间。例如报告每个已选 case 的 AssA、IDF1、IDSW 和首现/重现，并在增强收益未超过开发门槛、困难类别受损或时限恶化时退出。正式冻结前指定保护类别、身份最小收益量、允许的尾延迟和身份误关联阈值。所有负结果和失败原因保留。

有节拍分别报 offered/planned、已完成、及时、逾期、丢弃和未完成。缓存吞吐只能解释回放 pipeline。真实端到端证据来自运行同一完整配置实际前向时的结果，质量指标和效率指标来自同一对应运行。正式运行禁用渲染，诊断 trace 的计量另列。有额外语义模型时必须醒目标明 live / precomputed，并记录测量阶段。

最终封存保留模型、数据、原始注释、协议、input hash、代码摘要、缓存与模型权重。V2 新事件不得与旧协议混表。出现工件缺失、回退覆盖或配置未生效时保存独立失败条目。禁止由合成结果推断道路收益。

当前离线道路审计使用 `drivesense-road-audit-v2`，写入 V2 final seal。运行时事件流和 P0 `bdd-mot-visible-events-v2` 延续既有版本。用配对分析核对完整共用帧、固定检测器、原始 GT 和计划时钟。开发运动审计隔离拟合和校准数据，输出一步概率误差与覆盖。命令与合成演示见 [道路研究指南](V2_ROAD_RESEARCH_GUIDE.md)。

`drivesense-road-service-episodes-v1` 也写入封存。事件起点由原始标注定义，分别报告首见、明确遮挡后重现和有可见间隔的重现。以共同计划输入跟踪检测、定位、唯一确认和同 ID 找回，保留无历史 ID、歧义和右删失。有节拍以起点的计划到达到及时帧记录的完成时刻计算服务时延。离线和缓存重放只给出帧差。
