# DriveSense-X 冻结核心版服务器执行说明

**SERVER_VALIDATION_PENDING**　这是以后经单独授权在 Ubuntu 24.04 / RTX A6000 上执行的说明。本轮仅交付 Windows 轻量验证。服务器任务以批准的 Git SHA、允许使用的数据和权重，以及用户另行许可的任务范围为准。

## S0 与 S1 · 环境和真实输入

按 [服务器交接](SERVER_HANDOFF.md) 在隔离目录检出指定 SHA，确认干净状态、所分配的 GPU UUID、空闲资源、依赖及已有任务。项目使用 V1.2 已锁定的软件与已有 BDD100K 数据格式。安装和模型权重加载只在获准的服务器执行。

验证 BDD 原始 MOT 图像和标注完整性，然后保留 train、development 和 final 序列策略。在授权的一小组输入上验证候选的真实前向、类别映射和权重摘要。固定参考配置的 RF-DETR Small 和替代配置的 YOLO 都是候选，优先级由开发证据决定。复用已存在且有合法来源的 DINO ViT 权重；选择一个编码器后，对所有配对 case 保持权重与预处理一致。使用 `drivesense.validation --list` 查看既有门禁。实际 CUDA 门禁仅在获得许可后执行。

~~~bash
test "$(git rev-parse HEAD)" = "$DRIVESENSE_COMMIT"
test -z "$(git status --porcelain)"
python -m drivesense experiment-plan \
  --config configs/mot.core.example.json --matrix configs/experiments.core.json \
  --output artifacts/core/preview
~~~

预览只解析配置。跟踪序列与标注属于 BDD100K MOT 2020 原生采样。避免按目录复制裁切验证集以凑指标，数据门禁仍要求原始完整分区。

## S2 · 单编码器与单 Attention 训练

保留 `train-appearance` 的 DINO 领域适配入口。如果已有可用权重，先确认其训练分区和编码器身份。模型训练另外授权后才可开始。不需要训练全部编码器或时序架构。

优先训练一个自主 Cross-Attention 关联模型。先在开发集选择可用固定检测器。若选 YOLO，用同一权重、类别映射、置信度过滤、预处理和精度，在 train 与 val 单独生成 Cache V2，固定同一外观编码器和投影。执行 `build-association --temporal-slots 6` 和 `train-temporal`，开发挖样只能使用 development 序列，final 仅用于冻结后的评估。四个质量 case 共用验证缓存，两个 Attention case 共用一个关联 checkpoint。记录数据角色、检测器和缓存摘要、投影、编码器和关联 checkpoint 的身份。

当前 `CacheReader` 和 Cache V2 已支持固定 RF-DETR，但 `detector_frames` 限制 YOLO，挖样产物还使用 `yolo-cache` 来源标签。若 RF-DETR 胜出且需要同源训练，先另行批准最小兼容调整，再运行原入口。范围为明确允许固定 RF-DETR，保留 Cache V2 契约、原生 MOT/帧内容校验及既有身份分配，按实际后端写来源标签并验证兼容。若只能使用 YOLO 训练、RF-DETR 评价，单列跨检测器限制并尽量跑同 YOLO 的匹配开发对照，避免把类别、置信度和候选分布差异误归于 Attention 或外观策略。缓存或权重门禁失败时保留记录，继续运行不受影响的对照。 [P0 兼容审查](P0_EVENT_EVALUATION_CORRECTION.md#检测器与关联训练的一致性) · [关联训练](TEMPORAL_ATTENTION_ASSOCIATION.md)

## S3 与 S4 · 开发对照

按 [冻结核心协议](FINAL_SCOPE_IMPLEMENTATION.md) 预先定义主要类别、首次可见指标、身份指标容许差、截止时间和最低有意义的计算收益。先运行同缓存的质量对照，再运行有节拍固定检测对照。ByteTrack 可继续按 V1.1 入口作为共用检测输入的质量参考。历史 E0–E16 配置仍可按需使用。

~~~bash
export CORE_MATRIX=configs/experiments.core.json
export CORE_CONFIG=configs/mot.core.example.json
export MOT_VAL="$BDD_ROOT/images/track/val"
export MOT_LABELS="$BDD_ROOT/labels/box_track_20/val"
export POLICY=artifacts/server/sequence-policy.json
export CORE_CACHE=artifacts/core/reference-val.cache.jsonl

python -m drivesense cache-detections --config "$CORE_CONFIG" \
  --source "$MOT_VAL" --source-kind mot --output "$CORE_CACHE"

python -m drivesense run-experiments --matrix "$CORE_MATRIX" --config "$CORE_CONFIG" \
  --source "$MOT_VAL" --source-kind mot --ground-truth "$MOT_LABELS" \
  --split-policy "$POLICY" --evaluation-role development \
  --cache "$CORE_CACHE" --cache-pin "$CORE_CACHE.pin.json" \
  --case quality-full-heuristic --case quality-selective-heuristic \
  --case quality-full-attention --case quality-selective-attention --output artifacts/core/quality-dev

python -m drivesense run-experiments --matrix "$CORE_MATRIX" --config "$CORE_CONFIG" \
  --source "$MOT_VAL" --source-kind mot --ground-truth "$MOT_LABELS" \
  --split-policy "$POLICY" --evaluation-role development \
  --case paced-reference-full --case paced-reference-selective \
  --case paced-alternate-full --output artifacts/core/paced-dev
~~~

比较同一设备上的冷启动和预热状态。记录每组计划、处理、及时、超时、丢弃的分母与真实 crop 覆盖率。按类别、序列与标注支持的场景报告事件，并做序列级配对差异。处理成本与 BDD 标注帧数须分别解释。缓存回放用于质量对照，不能使用其 FPS 论证检测实时性。若固定检测有足够余量，就停止扩张。只有固定方案确实碰到资源上限时才对照已有周期或一个路由策略，保留无切换、失败和超时的证据。

### 研究问题与已有 case

| 研究证据 | 最小执行路径 |
| --- | --- |
| 1　固定检测器可靠性 | 用 `paced-reference-full` 和 `paced-alternate-full` 检查真实前向、事件覆盖和时限。用对应的 E10 已有检测候选或 `evaluate-detection` 在合规的独立检测集报告 AP。E10 的 MOT 运行提供跟踪指标，AP 由独立检测入口计算。 |
| 2　DINO 能否区分道路身份 | 先用 `eval-reid` 在 development 身份样本检查同类近邻的检索，复用所选 DINO E11 case（例如 `E11-dinov3-projection`）。再以同缓存比较既有 IoU-only 控制，可用 `E4-iou` 作为模板，明确设 `detector-control` 并移除外观/关联权重。报告 AssA、IDF1、同 ID 恢复及同类误配。IoU 控制和视觉启发式的门控、代价均有差异，追踪差值反映整个视觉关联配置；检索单独提供表征证据。 |
| 3　多样性记忆是否有独立收益 | 只有将记忆作为独立贡献时，复用 `E3-latest` 与 `E3-diversity`，保持同检测缓存、DINO、容量设置、全量策略及启发式匹配，再看恢复、身份及成本。`latest` 以单条最近记忆为其策略语义。 |
| 4　Cross-Attention 是否优于启发式 | 核心四个 `quality-*` case。全量与按需各自比较关联器，使用同一检测器、序列、DINO 和其它跟踪设置。用 `E0-bytetrack` 作同缓存参考。 |
| 5　按需外观是否真实减少成本 | `paced-reference-full` 对 `paced-reference-selective`；当前两组均为启发式。报告真模型的实际 crop、资源限流、时限和尾时延。 |
| 6　Attention 与按需是否冲突 | 比较核心四组的配对差异。跟踪按需和全量的关联收益是否改变，对缺查询/有效历史子组、遮挡重现与身份交换给共同分母。 |
| 7　完整候选的真实效率 | 若 Attention 入选最终系统，基于已有 `paced-reference-*` 配置用同一个关联 checkpoint 加入实测配对，保持固定检测、同一 DINO、5 Hz/200 ms 基准及相同安全限额。按最终选择的完整配置实际运行。最终结果需关联同一次运行的质量与效率。 |
| 8　困难场景中的失效 | 用 v2 事件报告与对应形态的实际输出按下面的原始标签分组。对照同序列和事件分母，结合 TrackEval、原始 trace 和失败样本。 |

### BDD100K 困难场景与共同分母

- 用原始标签预注册同帧合格对象数、同类 GT 框重叠和相对图像面积阈值；把密集/重叠、小目标的可见数和序列数写入共同分母。各候选模型都使用这些标签定义的同一分组。
- 从原始身份与遮挡属性区分首次可见、明确标注遮挡后重现、无明确遮挡证据的可见性间隔。保留首帧左删失、窗口不足、歧义、超时和丢帧。分别汇报框覆盖、关联/轨迹确认状态、输出定位与身份恢复。
- 单列行人与其它可由原始标注和实际检测类支持的弱势参与者。主动验证 `rider` 在真权重和映射中的独立可用性；COCO 映射本身无独立 rider。`bicycle`、`motorcycle` 与 `rider` 分别记数，缺少 rider 输出时披露覆盖缺口，报告有资格的共同面板和其余 GT 分母。
- 昼夜、道路或路口等标签只在原始标注实际可用且与时间粒度匹配时分组；缺属性单列。分母、组界、时间窗口和阈值在开发集冻结，按序列报告差异和失败。二维运动只解释图像观测。

### 条件研究任务

先验证既有启发式与 Attention，按开发证据优先审查 P1-A，只有独立瓶颈才重开 P1-B 或 P1-C。以下均为待审候选。

| 候选 | 开启条件与研究问题 | 指标与退出条件 |
| --- | --- | --- |
| P1-A　不完整视觉观测下的时序关联 | 按需策略明显降低身份质量，且主要差异指向实际推理缺查询及训练分布。记录无当前外观的比例、有效历史 token 数、门控前可行参考对及几何排除比例、有/无外观关联错误。经批准可复用真实调度、候选、记忆和限流重采样，保持无查询样本的真实路径。事后随机遮盖无法复现整条路径。 | 对比同预算的 AssA、IDF1、遮挡恢复、身份交换和资源。几何门控或数据噪声解释主要退化时、或同配对无法复现收益时停止。 |
| P1-B　运动预测辅助计算分配 | 现有 Kalman、运动状态和轨迹预测接口已足以分析残差。只有当前运动信息确实不足，且因果的图像平面残差提供独立信息时申请测试一个额外因素。保持已有预测模型入口，按需单独授权选一个模型。 | 报告重现同 ID、错误刷新/漏刷新、额外 crop 与延迟。同时间预算无独立收益时停止。像素轨迹不支持真实速度、碰撞风险或驾驶行为推断。 |
| P1-C　可学习的目标级资源分配 | 固定全画面检测，先运行真实启发式调度。反复出现优先级错误、资源浪费或身份退化且可由训练角色构造可信监督时，再提出一个轻量打分方案。 | 同预算比较真实 crop/时延及难例身份和首次发现，保留完整分母。监督不足、限时或质量收益不成立即回到原规则。 |

**决策顺序。** 先过 S0/S1 的数据、检测类别与真实模型门禁，按开发集选可与训练共同使用的固定检测器和编码器。S2 训练一个关联模型，S3 完成四组质量与必要记忆对照，S4 验证实际时限并决定最终完整候选。固定系统达不到已定约束才开既有路由对照。若出现条件问题，先记录证据并提出独立申请。S5 在最终结果可见之前封存并跑一次，保留所有负结果、失败与退出记录。

## S5 · 单次封存与交付

经用户确认开发结论后，才对预登记的一组候选和必要对照进行一次最终确认。所有最终 case 必须使用同一个封存。核心封存绑定原始图像、选中序列的真值、实现和 `bdd-mot-visible-events-v2` 事件协议，以及已有的模型、分区和缓存摘要。旧版事件及旧封存留在对应历史 SHA。本版拒绝对旧封存或无协议的最终轨迹评分。开发原始轨迹可另存后重算 v2；跨方案比较均使用 v2，不能混入 v1 成品。记录尝试，禁止用最终结果重新选路由或阈值。下面演示一个不使用缓存的最终 case；如果选择缓存质量 case，两条命令都要加同一 `--cache` 与 `--cache-pin`。

~~~bash
python -m drivesense experiment-plan --matrix "$CORE_MATRIX" --config "$CORE_CONFIG" \
  --source "$MOT_VAL" --ground-truth "$MOT_LABELS" --split-policy "$POLICY" \
  --case "$FROZEN_CASE" --seal-final --output artifacts/core/final-plan

python -m drivesense run-experiments --matrix "$CORE_MATRIX" --config "$CORE_CONFIG" \
  --source "$MOT_VAL" --source-kind mot --ground-truth "$MOT_LABELS" \
  --split-policy "$POLICY" --evaluation-role final --case "$FROZEN_CASE" \
  --final-seal artifacts/core/final-plan/final-seal.json --output artifacts/core/final
~~~

交付包括选定模型、范围、实际 GPU 证据、门禁日志、失败尝试、指标表和局限。独立车路设计见 [可行性门禁](V2X_FEASIBILITY.md)，不进入本版执行计划。
