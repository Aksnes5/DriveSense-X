# DriveSense-X V2.0 服务器执行 Prompt

收到独立授权后，才从用户确认的固定 SHA 开始。预算、可用卡、数据许可、允许的模型和任务时段均以授权为准。记录运行目录、提交、设备、随机种子、数据和模型摘要，保护其他任务。无授权时输出预览或阻塞原因。当前状态 `SERVER_VALIDATION_PENDING`。

## S0–S1 环境和输入

用 `git checkout --detach "$APPROVED_SHA"` 固定代码，核对 `git rev-parse HEAD`、干净工作区和批准设备。根据既有 [服务器验证门禁](SERVER_VALIDATION_GATES.md) 完成依赖与数据校验、独立 train/development/final、固定本地检测器和合法 DINO smoke。批准依赖和权重参考 [现有入口](SERVER_EXECUTION_PROMPT.md)。准备 `CORE`（V2 示例的本地路径工作副本）、`POLICY`、`PREP` 和官方 `MOT_TRAIN`、`MOT_VAL`、`MOT_LABELS`。确认 RF-DETR 或 YOLO 的权重、类别、候选过滤、投影及精度完全匹配。将每个实验和失败场景写入独立输出目录。

~~~bash
python -m drivesense experiment-plan --config "$CORE" --matrix configs/experiments.v2.json --output "$RUN/preview"
python -m drivesense cache-detections --config "$CORE" --source "$MOT_TRAIN" --source-kind mot --output "$TRAIN_CACHE"
python -m drivesense cache-detections --config "$CORE" --source "$MOT_VAL" --source-kind mot --output "$VAL_CACHE"
~~~

## S2 时序、运动与价值训练

按原 BDD 入口生成 `"$PREP/reid-train.jsonl"`，并准备列举在 policy 中的开发索引。建议先用同源 V1 四格与 D1 辨识是否有独立收益。运行下列子任务前核对授权、输出路径、缓存 pin 和角色。对 train 内拟合与校准子集准备经预注册的 Bash 数组 `FIT_SEQUENCES`、`CAL_SEQUENCES`，每个元素是交替的 `--sequence` 和序列 ID，明确非空、无交集。

~~~bash
TRAIN_COMMON=(--root "$BDD_ROOT" --index "$PREP/reid-train.jsonl" --policy "$POLICY"
  --detector-config "$CORE" --detection-cache "$TRAIN_CACHE" --cache-pin "$TRAIN_CACHE.pin.json"
  --role train --observation-policy selective)

python -m drivesense.v2 mine-temporal "${TRAIN_COMMON[@]}" --output "$RUN/temporal-train.npz"
python -m drivesense.v2 train-temporal --input "$RUN/temporal-train.npz" --policy "$POLICY" \
  --mask-mode legacy --device "$DEVICE" --output "$RUN/temporal-selective-distribution"
python -m drivesense.v2 train-temporal --input "$RUN/temporal-train.npz" --policy "$POLICY" \
  --mask-mode independent --device "$DEVICE" --output "$RUN/temporal-mask"
python -m drivesense.v2 train-temporal --input "$RUN/temporal-train.npz" --policy "$POLICY" \
  --mask-mode independent --local-relations --device "$DEVICE" --output "$RUN/temporal-relations"
python -m drivesense.v2 train-temporal --input "$RUN/temporal-train.npz" --policy "$POLICY" \
  --mask-mode independent --local-relations --window-weight 0.15 --device "$DEVICE" --output "$RUN/temporal-window"

python -m drivesense.v2 mine-motion "${TRAIN_COMMON[@]}" "${FIT_SEQUENCES[@]}" --output "$RUN/motion-fit.npz"
python -m drivesense.v2 mine-motion "${TRAIN_COMMON[@]}" "${CAL_SEQUENCES[@]}" --output "$RUN/motion-cal.npz"
python -m drivesense.v2 train-motion --policy "$POLICY" --input "$RUN/motion-fit.npz" \
  --calibration "$RUN/motion-cal.npz" --calibration-role train --output "$RUN/motion.json"

python -m drivesense.v2 mine-value "${TRAIN_COMMON[@]}" --output "$RUN/value-train.jsonl"
python -m drivesense.v2 train-value --input "$RUN/value-train.jsonl" --policy "$POLICY" --output "$RUN/value.json"
~~~

种子、λ、β、覆盖和正则从开发计划确定。为联合候选复制工作配置，先启用已经选定的 V2 temporal 和有资格的运动层，价值调度置 baseline，再从同一固定检测器重新挖 value 后拟合。开启语义反馈的运动训练配置须有有效 Road provider。T1-C 主入口学习单帧增量，长时只能使用另设的滚动干预实验。

## S3 道路验证和开发矩阵

授权道路数据后，以同一 policy 建 BDD drivable 索引。`BACKBONE_MANIFEST` 锁定本地 safetensors、预处理、DINO 尺寸和许可；预训练来源不清的模型只进入探索试验。`road_head` 与 `road_backbone` 都设置后才启用 live，`road_replay` 单独用于经验证的预计算质量回放。

~~~bash
python -m drivesense.v2.road index --root "$BDD_ROOT" --video-policy "$POLICY" --output "$RUN/road-index.json"
python -m drivesense.v2.road extract-patches --root "$BDD_ROOT" --index "$RUN/road-index.json" \
  --backbone-manifest "$BACKBONE_MANIFEST" --device "$DEVICE" --output "$RUN/road-patches.json"
python -m drivesense.v2.road train-head --root "$BDD_ROOT" --index "$RUN/road-index.json" \
  --feature-manifest "$RUN/road-patches.json" --output "$RUN/road-head.json"
python -m drivesense.v2.road export-context --head "$RUN/road-head.json" \
  --backbone-manifest "$BACKBONE_MANIFEST" --source "$MOT_VAL" --policy "$POLICY" \
  --role development --device "$DEVICE" --output "$RUN/road-context-dev.json"

python -m drivesense run-experiments --config "$CORE" --matrix "$V2_MATRIX" \
  --case v1-attention --case temporal-selective-distribution --case temporal-mask \
  --source "$MOT_VAL" --source-kind mot --ground-truth "$MOT_LABELS" \
  --cache "$VAL_CACHE" --cache-pin "$VAL_CACHE.pin.json" --split-policy "$POLICY" \
  --evaluation-role development --output "$RUN/dev-temporal"
~~~

## S4–S5 真机时限与封存

用真实设备和完全一致的 encoder/batch 制备成本表。`capture-cost` 从固定检测缓存挑选不同原始帧，以同步墙钟计量裁剪、传输、前向与编码回传/归一化。预热排除在每档至少 20 个测量帧外。该表的 `encoder_pipeline_only` 范围明确排除数据读取、排队、检测、关联与输出日志。为未覆盖工作设置和验证 `v2.reserve_ms`，再以正式 paced 对照计量完整系统。原始采集工件和 p95 表各自封存，合成表无法作为正式输入。

~~~bash
python -m drivesense.v2 capture-cost --config "$CORE" --source "$MOT_VAL" --source-kind mot \
  --cache "$VAL_CACHE" --cache-pin "$VAL_CACHE.pin.json" --split-policy "$POLICY" \
  --role development --bins 1 2 4 8 --samples-per-bin 20 --output "$RUN/raw-cost.json"
python -m drivesense.v2 profile-cost --config "$CORE" --kind measured \
  --measurements "$RUN/raw-cost.json" --output "$RUN/cost-profile.json"
python -m drivesense run-experiments --config "$CORE" --matrix "$V2_MATRIX" \
  --case paced-v1 --case paced-v2 --source "$MOT_VAL" --source-kind mot --ground-truth "$MOT_LABELS" \
  --split-policy "$POLICY" --evaluation-role development --output "$RUN/dev-paced"
python -m drivesense.v2.road_episodes --tracks "$RUN/dev-paced/paced-v2.tracks.jsonl" \
  --ground-truth "$MOT_LABELS" --output "$RUN/dev-paced/episodes-v2.json" --include-episodes
~~~

在开发集作同序列对照、部署质量与资源护栏审查。按 [实验协议](V2_0_EXPERIMENT_PROTOCOL.md) 封存最终矩阵和评估工件。先以 `experiment-plan --seal-final` 结合确定的 case、policy、原始 source 和 GT 写 seal，再用 `run-experiments --evaluation-role final --final-seal "$SEAL"` 执行相同 case，并保留失败、错误与负结果。缓存 case 同时提交 cache 和 cache pin。T3 实验完全独立，先审双侧预测、时间、坐标与 [许可](V2_0_COOPERATIVE_PERCEPTION_FEASIBILITY.md)。结束后回传日志、协议、SHA、失败阶段和原始分母，等待后续授权。
