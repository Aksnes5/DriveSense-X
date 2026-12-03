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

跨帧对照使用完整的共同见证。下面以 2 帧和权重 1 为预注册示例。分支在第一帧只改变指定 crop，余下帧使用同一个基线调度规则。开发集与训练集使用相同规则、不同固定缓存和不同序列。对同一原始身份出现多个可信旧 ID 的情况单独剪除并记录。发布前检查序列尾部、无可信未来观测以及实际支持比例。

~~~bash
python -m drivesense.v2 mine-value "${TRAIN_COMMON[@]}" --rollout-frames 2 \
  --output "$RUN/value-rollout-train.jsonl"
python -m drivesense.v2 train-value --input "$RUN/value-rollout-train.jsonl" --policy "$POLICY" \
  --complete-rollouts-only --output "$RUN/value-rollout-immediate.json"
python -m drivesense.v2 train-value --input "$RUN/value-rollout-train.jsonl" --policy "$POLICY" \
  --future-weight 1 --complete-rollouts-only --output "$RUN/value-rollout.json"
python -m drivesense.v2 mine-value --root "$BDD_ROOT" --index "$PREP/reid-dev.jsonl" --policy "$POLICY" \
  --detector-config "$CORE" --detection-cache "$VAL_CACHE" --cache-pin "$VAL_CACHE.pin.json" \
  --role development --observation-policy selective --rollout-frames 2 --output "$RUN/value-rollout-dev.jsonl"
python -m drivesense.v2.value_audit --input "$RUN/value-rollout-dev.jsonl" --policy "$POLICY" \
  --checkpoint "immediate=$RUN/value-rollout-immediate.json" \
  --checkpoint "rollout=$RUN/value-rollout.json" --future-weight 1 --output "$RUN/value-rollout-audit.json"
~~~

同步更新实际实验矩阵的权重路径。先比较 `crops-value-matched-immediate` 与 `crops-value-rollout`，搜索和预留保持一致。再单独比较 `crops-value` 和 `crops-value-beam`。如需研究道路名额，在两个臂同时使用相同的已注册预留并检查全部类别护栏。真实时限收益只能用完整 paced 运行验证，编码前重选与撤销分别计入日志。

在同一 value checkpoint 上追加 `crops-value-factorized`，并用 `crops-value-factorized-road-reserve` 作保留名额时的同条件比较。仅统计已完整求解且确实发出的可选 crop 为确认生效。分别保留所有截断、没有可选搜索与未发出的事件。选择一个开发预算后，在同一快照重复完整分配，检查模型估值提高是否确实少犯身份错误。跨帧 checkpoint 沿用训练时的 horizon，并使用与设备和编码器匹配的测量成本表。下面的 `60` 与 `8` 是实验配置示例，正式使用已登记的运行值。此命令属于有成本约束的离线回放，其输出不计入真实 FPS 与时限证据。

~~~bash
python -m drivesense.v2.crop_plan_audit --root "$BDD_ROOT" --index "$PREP/reid-dev.jsonl" --policy "$POLICY" \
  --detector-config "$CORE" --detection-cache "$VAL_CACHE" --cache-pin "$VAL_CACHE.pin.json" \
  --role development --observation-policy selective --checkpoint "$RUN/value.json" --cost-profile "$RUN/cost-profile.json" \
  --planning-ms 60 --reserve-ms 8 --max-crops 8 --rollout-frames 2 \
  --output "$RUN/value-plan-dev.json" --frame-witness "$RUN/value-plan-dev.jsonl"
~~~

先完成 S4 的设备成本采集再执行这项审计。模型签名含匹配器、运动和道路反馈。整组回放复用同一份单 crop 外观以控制分支输入。真实批处理需要另行验证。候选选择、身份评分和拟合只用各自登记的序列，校验整份验证缓存时仍核验其中原始帧的完整性。无额外道路名额的整组回放用于独立比较搜索器，有名额的护栏从后续有节拍或缓存对照读取。若同样实际 crop 数且分配不同的样本不足，报告支持量并保留既有策略。

## S3 道路验证和开发矩阵

授权道路数据后，以同一 policy 建 BDD drivable 索引。`BACKBONE_MANIFEST` 锁定本地 safetensors、预处理、DINO 尺寸和许可；预训练来源不清的模型只进入探索试验。`road_head` 与 `road_backbone` 都设置后才启用 live，`road_replay` 单独用于经验证的预计算质量回放。

~~~bash
python -m drivesense.v2.road index --root "$BDD_ROOT" --video-policy "$POLICY" --output "$RUN/road-index.json"
python -m drivesense.v2.road extract-patches --root "$BDD_ROOT" --index "$RUN/road-index.json" \
  --backbone-manifest "$BACKBONE_MANIFEST" --device "$DEVICE" --output "$RUN/road-patches.json"
python -m drivesense.v2.road train-head --root "$BDD_ROOT" --index "$RUN/road-index.json" \
  --feature-manifest "$RUN/road-patches.json" --output "$RUN/road-head.json"
python -m drivesense.v2.road extract-patches --root "$BDD_ROOT" --index "$RUN/road-index.json" \
  --role development --video-policy "$POLICY" --backbone-manifest "$BACKBONE_MANIFEST" \
  --device "$DEVICE" --output "$RUN/road-dev-patches.json"
python -m drivesense.v2.road_semantic_audit --root "$BDD_ROOT" --index "$RUN/road-index.json" \
  --policy "$POLICY" --feature-manifest "$RUN/road-dev-patches.json" --head "$RUN/road-head.json" \
  --output "$RUN/road-semantic-dev.json"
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

审计模式将 paced V2 工作配置的 `v2.trace` 设为真并在独立目录运行。保持真实相同的成本表和源。窗口从编码前最后一次预算检查到记录中的结果完成。trace 自身的测量开销随报告注明。运营点研究只使用开发序列，每个运行在根 `seed` 与 `v2.seed` 同时配置登记种子。先授时并确认 CPU/GPU 执行记录、可用卡和实验负载一致。

~~~bash
python -m drivesense.v2.deadline_audit --tracks "$RUN/traced/paced-v2.tracks.jsonl" \
  --cost-profile "$RUN/cost-profile.json" --output "$RUN/deadline-budget-audit.json" --include-frames
python -m drivesense.v2.road_frontier --study "$RUN/road-study.json" \
  --ground-truth "$MOT_LABELS" --output "$RUN/road-operating-frontier.json"
~~~

`road-study.json` 使用协议 `drivesense-road-operating-study-v1`。注册 `seeds`、`reference`、`candidates`、`primary`、`protections` 和 `timely_max_loss_pp`。每个参考或候选对象有 `name` 和 `runs`，每个运行记 `seed`、`tracks` 与 `sha256`。终点可从 `cohort=reappeared_after_annotated_occlusion`、`stratum=class:pedestrian`、`metric=same_id_recovery`、`horizon_ms=400` 开始，再登记最低有效事件数和序列数。保护项还要写 `max_loss_pp`。用注册的开发集选择运营点，最终集终点和配置随后封存。

启动 paced 质量对照前写明选用的候选、预算、种子、终点、类别护栏与退出门槛。每个 seed 用独立输出目录运行。结束后，按这份登记把实际发出的轨迹路径和 `sha256sum` 补入运营点研究清单。轨迹相对清单文件定位。若 `class:rider` 在当前固定 detector 下缺乏实际覆盖，在保护项报告证据不足。保留该结果，并按事前门槛判断是否有资格选用该配置。

## 道路服务诊断顺序

用 `REF_TRACKS`、`CAND_TRACKS` 指向同一次已登记对照中的两份轨迹。对实际 crop 审计需要该 V2 配置启用 `v2.trace=true`。同一诊断比较中的各 V2 候选均使用相同的记录设置。停步条件、服务窗口和保护类别使用开发集事先登记的值。下例采用 400 ms。

~~~bash
python -m drivesense.v2.road_compare --baseline "$REF_TRACKS" --candidate "$CAND_TRACKS" \
  --ground-truth "$MOT_LABELS" --output "$RUN/paired-road.json" --service-episodes
python -m drivesense.v2.road_episodes --tracks "$REF_TRACKS" --ground-truth "$MOT_LABELS" \
  --output "$RUN/reference-episodes.json" --include-episodes
python -m drivesense.v2.road_episodes --tracks "$CAND_TRACKS" --ground-truth "$MOT_LABELS" \
  --output "$RUN/candidate-episodes.json" --include-episodes
python -m drivesense.v2.road_service_curve --baseline "$RUN/reference-episodes.json" \
  --candidate "$RUN/candidate-episodes.json" --paired-report "$RUN/paired-road.json" \
  --unit service_ms --kind reappeared_after_annotated_occlusion --stratum all --stratum class:pedestrian \
  --output "$RUN/pedestrian-service-curve.json"
python -m drivesense.v2.road_failure_audit --reference "$REF_TRACKS" --candidate "$CAND_TRACKS" \
  --ground-truth "$MOT_LABELS" --horizon-ms 400 --output "$RUN/service-failure-400ms.json" --include-episodes
python -m drivesense.v2.road_crop_audit --tracks "$CAND_TRACKS" --ground-truth "$MOT_LABELS" \
  --role development --horizon-frames 5 --output "$RUN/candidate-road-crops.json" --include-objects
~~~

在相同 GT 事件起点上核对服务、失败和不确定性，随后回看真实编码动作与延迟诊断。服务曲线和失效归因均以首个未观察到的计划输入时刻划定随访边界。历史事件表与登记的运营点门禁仍使用已观察末帧的自身截止时间。crop 审计统计实际执行量和物体帧。若参照臂同样有 V2 trace，则用相同参数另跑一次 crop 审计，通过轨迹摘要、标注总体摘要和逐物体帧键联查。对归因歧义、低支持、小目标与骑行者覆盖继续保留独立记录。最后只对入选完整策略披露同一次有节拍运行的质量和效率。

## 道路外观等待与结论稳定性

在开发集使用下列匹配缓存对照。两组都打开 `v2.trace` 并记录原始检测行，使用相同总 crop 上限、同一个 factorized 后缀求解器、同一个价值 checkpoint、同样一个道路名额以及同一成本表。等待组若没有实际发出的优先推进，会记录实验未生效。推进标记表示同级顺序变化，随后用配对外观审计核对真实分配。配置示例沿用一个共同预算。先用开发数据确定是否有足够的连续竞争。重新登记有节拍的两组时固定 trace、输入与硬件，只让等待开关不同。缓存质量回放及其等待帧数和真正按时交付分别保存。

~~~bash
python -m drivesense run-experiments --config "$CORE" --matrix "$V2_MATRIX" \
  --case crops-road-wait-static --case crops-road-wait-aged --source "$MOT_VAL" --source-kind mot \
  --ground-truth "$MOT_LABELS" --cache "$VAL_CACHE" --cache-pin "$VAL_CACHE.pin.json" \
  --split-policy "$POLICY" --evaluation-role development --output "$RUN/wait-cached"

WAIT_REF="$RUN/wait-cached/crops-road-wait-static.tracks.jsonl"
WAIT_AGED="$RUN/wait-cached/crops-road-wait-aged.tracks.jsonl"
python -m drivesense.v2.road_wait_trace --tracks "$WAIT_AGED" --output "$RUN/wait-state.json" --include-frames
python -m drivesense.v2.road_crop_wait --baseline "$WAIT_REF" --candidate "$WAIT_AGED" \
  --ground-truth "$MOT_LABELS" --horizon-frames 5 --output "$RUN/crop-wait.json" --include-windows --require-wait-only-change
~~~

`road_wait_trace` 从等待组的追踪记录复核相邻原生帧、实际编码和已匹配轨迹之间的状态变化。`road_crop_wait` 独立从两个输出文件配对可审计标注窗口。`--require-wait-only-change` 验证两组的模型摘要、成本表、硬上限、各阶段配置和 trace 一致，并记录受控配置摘要。比较共同资格分母下的首次可验证外观、连续漏分配和实际提取。跨过未知、丢帧或等价归因之后的实际 crop 可以记录，等待上界仍无法由它证明。另报告类别支持及晚到时执行的成本。

如果配对轨迹显示等待改变了实际编码对象，用同一快照的离线干预区分当帧和记忆传到后续的身份变化。下面沿用待审矩阵的 `max_features=4`、一个预留名额及 `reserve_ms=8`。`--budget 60:60` 给两臂提供相同的规划及派发前余量。若要检查预算收缩，事前另登记 `--budget 60:40`，或多次传入 `--budget` 以原生帧序号循环取值。每一种登记使用独立文件名。`CORE` 中的 crop 策略维持训练用的 `baseline`，matcher 和反馈项必须与价值 checkpoint 对应。

若服务器只有可信检测缓存，可复制 `CORE` 作为回放配置并把 `detector.weights` 设为 `null`。使用原来的 cache pin，其余检测字段和精度沿用缓存配置。回放仍需原始图像和匹配的外观权重。

在查看身份回放结果前保存 `wait-effect-plan.json` 与 SHA-256。计划根字段为 `protocol`、`scope`、`comparison`、`primary`、`diagnostics`、`bootstrap`。合成演示命令 `python -m drivesense.v2.road_wait_lab --evidence-dir "$RUN/wait-lab" --with-reports` 可生成完整的计划结构例子。实际登记使用协议 `drivesense-road-wait-effect-plan-v1` 和 `scope.role=development`，填写已登记的 `policy_sha256` 与排序后的开发 `sequences`。若回放参数没有选择 `--sequence`，填写 policy 中全部开发序列。

`comparison` 填回放实际参数。上例为 `reference_policy=static`、`rollout_frames=2`、`max_features=4`、`vru_reserve=1`、`vru_wait_cap=3`、`vru_wait_max_gap_seconds=0.25`、`reserve_ms=8`、`optimizer=factorized`、`expansion_limit=4096`。`budgets` 为 `[{"planning_ms":60,"dispatch_ms":60}]`，`seed` 取 `v2.seed`，`minimum_iou=0.5`、`identity_margin=0.1` 沿用回放默认值。对实际文件用 SHA-256 计算 `detection_cache_sha256`、`cache_pin_sha256`、`index_sha256`、`appearance_sha256`、`checkpoint_sha256`、`cost_profile_sha256`，分别对应缓存、缓存 pin、开发外观索引、外观 `.pt`、价值模型、成本表。终点填写 `offset`、`category`、`cohort`、`min_pairs`、`min_sequences`、`min_discordant`。可登记两帧后 `pedestrian` 的 `redetected_after_shared_input_gap` 为主终点，适用的 `rider` 或全部可信行人作为诊断。`bootstrap` 填 `seed` 与 `replicates`，按序列抽样。

这组示例的 `road_context_sha256` 填 `null`。若已登记独立道路上下文，先构造与回放一致的对象 `{"manifest_sha256": …, "model_sha256": …, "artifacts": {…}}`。预计算侧文件的摘要写到 `manifest_sha256`，live 配置使用 `null`。`artifacts` 使用回放启用的 `road_head`、`road_backbone` 或 `road_replay` 文件摘要。对该对象使用 `drivesense.datasets.common.json_line` 的 UTF-8 字节计算 `road_context_sha256`。

原标注诊断另外填写 `comparison.annotation_context_sha256`。它绑定参与评估的原始标注文件，可由下列只读命令生成。示例使用 policy 中全部开发序列。如果登记了 `--sequence` 子集，生成摘要和回放时都使用这份子集。公开示例 `annotation-scenes/wait-effect-plan.json` 给出完整字段，实际参数以当次计划为准。

~~~bash
python - "$POLICY" "$MOT_LABELS" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path

from drivesense.datasets.common import json_line
from drivesense.datasets.partitions import load_policy
from drivesense.v2.road_wait_context import AnnotationContext

policy_file, labels_dir = map(Path, sys.argv[1:])
scope = load_policy(policy_file)["development"]
annotation = AnnotationContext.from_directory(labels_dir, scope)
print(sha256(json_line(annotation.manifest).encode("utf-8")).hexdigest())
PY
~~~

在终点填 `annotation_slice`，例如 `reappeared_after_annotated_occlusion`、`dense`、`small`、`same_class_overlap` 或原标注中的 `timeofday:night`。原标注遮挡重现的主终点可用 `category=pedestrian`、`cohort=all`、`offset=2`。`cohort=redetected_after_shared_input_gap` 则只在计划明确需要前一帧没有可信检测时加入。骑行者单列 `category=rider`。使用 detector-only 旧计划时沿用旧版的回放和复核参数，历史记录继续可读。

~~~bash
WAIT_EFFECT_PLAN="$RUN/wait-effect-plan.json"
WAIT_EFFECT_PLAN_SHA=$(sha256sum "$WAIT_EFFECT_PLAN" | cut -d ' ' -f1)
# 在运行身份回放并查看结果前，将该摘要保存到实验登记记录。
python -m drivesense.v2.road_wait_intervention --root "$BDD_ROOT" --index "$PREP/reid-dev.jsonl" \
  --policy "$POLICY" --detector-config "$CORE" --detection-cache "$VAL_CACHE" --cache-pin "$VAL_CACHE.pin.json" \
  --role development --checkpoint "$RUN/value.json" --cost-profile "$RUN/cost-profile.json" \
  --reference static --budget 60:60 --reserve-ms 8 --max-crops 4 --vru-reserve 1 \
  --effect-plan "$WAIT_EFFECT_PLAN" --effect-plan-sha256 "$WAIT_EFFECT_PLAN_SHA" --annotation-context \
  --rollout-frames 2 --output "$RUN/wait-identity-dev.json" --frame-witness "$RUN/wait-identity-dev.jsonl"
python -m drivesense.v2.road_wait_effect --plan "$WAIT_EFFECT_PLAN" --plan-sha256 "$WAIT_EFFECT_PLAN_SHA" \
  --split-policy "$POLICY" --report "$RUN/wait-identity-dev.json" --frame-witness "$RUN/wait-identity-dev.jsonl" \
  --ground-truth "$MOT_LABELS" --detection-cache "$VAL_CACHE" --appearance-index "$PREP/reid-dev.jsonl" \
  --output "$RUN/wait-effect-dev.json" --markdown "$RUN/wait-effect-dev.md" \
  --casebook-dir "$RUN/wait-effect-dev-cases" --case-endpoint 0 --cases-per-group 2 \
  --path-audit-dir "$RUN/wait-effect-dev-paths" --path-endpoint all
~~~

`--effect-plan` 在进入逐帧回放前校验计划的分区、资源、身份判定阈值和工件摘要，并将摘要写入报告和见证。分析结果通过 `plan_bound_before_replay` 标明这项门禁。历史报告可供离线诊断，实验日志继续提供实际登记时间。

复核时保留原检测缓存、原标注文件和已登记的开发外观索引。分析核验缓存中的原生帧签名、RGB 摘要和有序检测框，再用这三份工件复算检测框与标注的可信关联。外观索引固定一对一关联的输入顺序。档案中保存 `cache_proposal_supervision_reverified`，复核阶段无需加载视觉模型。核对 `annotation_support.observed_common` 和 `annotation_support.changed_equal_work`，分别读可见标注数、可信检测关联数和带前驱的原 ID 配对数。若某类别在共用窗口有标注但无可信检测关联，以该缺口和原分母报告。预算差异、终点超出序列、原生缺帧、标签未知和所选属性未知分别计数。正式检测覆盖和按时交付另见原标注事件流程。

核对 `effective_input_changed`、各偏移步的共同身份机会、等 crop 数下原 ID 的净增减和逐序列支持量，再读具体的编码、写入和身份判定。首次出现、误检、无可信检测和跟踪确认时限从现有独立事件报告读取。候选排序依赖参考历史时，可以预注册 `--reference bounded-wait` 重复诊断。证据稀少、两组都退化或出现反例，均以原分母保留。预算表和固定单 crop 编码使该复现适于解释机制。在整体部署决策中另跑对应配置的真实有节拍质量与资源对照。

案例目录同时生成中文 `casebook.md` 和可独立核对的 `casebook.json`。编号 `0` 使用预登记主终点，`1` 起按计划中 `diagnostics` 的顺序选择。对骑行者或重叠行人重复调用离线分析时，指定对应编号及一组新的输出路径，复用同一见证和原始输入。案例按固定摘要优先选不同序列，每组均保存抽样前的完整分母。归档时同时保留聚合结果、案例、计划摘要及见证。缺少可信检测关联、缺少可核对前驱、待确认和接回不同 ID 分别解读。如果检测缓存声明使用 COCO 映射，单列 rider 不在该映射中的覆盖限制。逐帧来源时间可用于定位视频，真实服务延迟和资源开销仍使用有节拍对照。

独立复核时检出生成案例的同一代码提交。复用原命令的输入与选择参数，将 `--casebook-dir` 换为 `--check-casebook-dir`，将 `--path-audit-dir` 换为 `--check-path-audit-dir`，省去 `--output` 和 `--markdown`。只复核一项时保留对应的复核参数与终点设置。命令重新核验原始数据并比对现有 JSON 内容与 Markdown 字节，成功时案例返回 `casebook_status=VERIFIED`。此操作只读。

全量身份轨迹统计使用 `--path-audit-dir`。选择 `--path-endpoint all` 时，同一次读取与核对生成全部登记终点的子报告，并在 `index.md` 列出入口。每个终点单独使用自己的配对分母。只需主终点时可用 `--path-endpoint 0`，只需一个诊断时用登记编号。复核原报告时保留相同编号或 `all`，将输出选项换为 `--check-path-audit-dir` 并省去聚合输出路径。成功返回 `path_audit_status=VERIFIED`。建议在核对整体方向和支持量后先比较途中确认及再次确认，再查看首次编码变化与身份差异的先后，最后回到个例检查实际动作。统计使用原生帧偏移。真实处理时延、GPU 开销及部署结论由有节拍对照验证。

等待策略若在少数序列获益而在其他序列退化，汇总和序列均权会提供不同的解释。优先查看主终点各序列的净增减、删取序列后的方向和剩余支持，同时保留逐目标实际提取、未知身份分母和原始反例。如果证据不足或对序列取舍敏感，记录当前诊断状态，原始配对实验证据和候选停止规则继续适用。

在跑上述有节拍对照前保存 `wait-sensitivity-plan.json` 及其摘要。计划协议为 `drivesense-road-service-sensitivity-plan-v1`。根字段为 `protocol`、`scope`、`unit`、`primary`、`sensitivity`。`scope` 包含 `role` 与 `split_policy_sha256`，最终角色还需 `final_seal_sha256`。`unit` 选择 `service_ms` 或 `frames`。每个终点写 `cohort`、`stratum`、`metric`、`horizon`、`max_loss_pp`、`min_informative_episodes` 和 `min_sequences`。以重现后 400 ms 内恢复行人原 ID 为一个可登记主终点，预先选少量不同服务窗口作敏感性诊断。摘要核验内容和分区，登记时间由保存的实验记录证明。

~~~bash
python -m drivesense.v2.road_sensitivity --plan "$RUN/wait-sensitivity-plan.json" \
  --plan-sha256 "$WAIT_SENS_SHA" --baseline "$RUN/reference-episodes.json" --candidate "$RUN/candidate-episodes.json" \
  --paired-report "$RUN/paired-road.json" --output "$RUN/wait-sensitivity.json"
~~~

如果主结论对单个序列敏感、保守界限跨过损失阈值或保护切片缺乏支持，保留结果与相关失败样例。若要生成逐帧案例，对同一份有节拍日志准备两个带 `--include-objects` 的 crop 工件。服务曲线包括 `all` 分层、与失效报告相同的 400 ms 时间点和案例涉及的事件类型。筛选实例只改变展示内容。

~~~bash
python -m drivesense.v2.road_casebook --failure "$RUN/service-failure-400ms.json" \
  --service-curve "$RUN/pedestrian-service-curve.json" --paired-report "$RUN/paired-road.json" \
  --baseline-episodes "$RUN/reference-episodes.json" --candidate-episodes "$RUN/candidate-episodes.json" \
  --source-origin recorded --kind reappeared_after_annotated_occlusion --output "$RUN/casebook.md"
~~~

加入 `--baseline-crops` 和 `--candidate-crops` 可将实际外观提取一并列出。合成工件使用 `--source-origin synthetic`，并保留来源标签。真实数据与性能仍为 `SERVER_VALIDATION_PENDING`。
