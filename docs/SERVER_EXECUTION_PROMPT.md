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

用训练分区的固定 YOLO Cache V2 和同一编码器执行 `build-association --temporal-slots 6`。该入口接受现有 YOLO MOT 缓存。评测缓存另行生成，四组必须共用。由这批候选通过 `train-temporal` 训练一个 cross-attention 模型，contextual 变体留作历史对照。新候选带修正后的 association feature schema，保留 split hash、编码器 SHA、输入缓存与 checkpoint SHA。匹配器训练、恢复和使用说明见 [时序注意力关联](TEMPORAL_ATTENTION_ASSOCIATION.md)。如果缓存或权重门禁失败，保留失败记录并完成未受影响的启发式对照。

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

## S5 · 单次封存与交付

经用户确认开发结论后，才对预登记的一组候选和必要对照进行一次最终确认。所有最终 case 必须使用同一个封存。核心封存绑定原始图像、选中序列的真值、实现和事件协议，以及已有的模型、分区和缓存摘要。记录尝试，禁止用最终结果重新选路由或阈值。下面演示一个不使用缓存的最终 case；如果选择缓存质量 case，两条命令都要加同一 `--cache` 与 `--cache-pin`。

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
