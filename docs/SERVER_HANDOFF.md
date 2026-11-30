# Ubuntu 24.04 和 RTX A6000 服务器交接

当前交付以冻结单车核心方案为准。先读 [本版执行说明](SERVER_EXECUTION_PROMPT.md)、[算法精细化及产物契约](ALGORITHM_DEEP_REFINEMENT_REPORT.md) 与 [事件 v2 历史兼容说明](P0_EVENT_EVALUATION_CORRECTION.md)，按单独批准的验证范围选择任务。下文保留 V1.2 环境与历史实验参考。所有真实数据、GPU 与性能验证仍为 `SERVER_VALIDATION_PENDING`。

## 检出交付版本

在新的服务器项目目录中执行。将 `RELEASE_SHA` 设置为交付报告里的完整提交 SHA，再检查当前提交。

~~~bash
git clone https://github.com/Aksnes5/DriveSense-X.git
cd DriveSense-X
RELEASE_SHA='<完整交付 SHA>'
git checkout --detach "$RELEASE_SHA"
git rev-parse HEAD
~~~

## 创建运行环境

下列命令从 DriveSense-X 仓库根目录运行。将数据和模型放在服务器的数据盘或挂载盘。先检查空闲磁盘、A6000 使用情况和正在运行的任务。以独立虚拟环境安装依赖，并将分阶段日志保留在本地。长任务可在 tmux 中运行。

~~~bash
nvidia-smi
df -h .
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-a6000.txt
python -m pip check
python -m drivesense doctor --require-cuda
~~~

若服务器驱动不支持所列 CUDA wheel，先确认 PyTorch 提供的兼容组合，再通过独立环境调整。记录最终 `pip freeze` 与 `nvidia-smi` 输出。配置路径相对于配置文件。 [PyTorch 历史 wheel 矩阵](https://pytorch.org/get-started/previous-versions/) · [ORT CUDA 依赖](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## 上游和可选运行环境

从全新克隆按 `upstream.lock.json` 获取固定版本源码。下面的获取命令校验 SHA-256，并保留许可与来源记录。如果服务器已有匹配的上游归档，可将它们放在 `third_party/source-archives` 并使用 `python -m drivesense.baselines sources --archives third_party/source-archives` 离线获取。两种方式的安装路径相同。

~~~bash
python -m drivesense.baselines sources
python -m pip install ./third_party/sources/trackeval
python -m pip install ./third_party/sources/boxmot
python -m pip check
python -m pip freeze > requirements-resolved.server.txt
~~~

QDTrack 使用单独的 Python 3.10 环境，安装组合见[上游审查](UPSTREAM_AUDIT.md)。在主环境运行 QDTrack 包装器，指定旧环境的 Python 路径。DINOv2 可在包含 `transformers==4.55.4` 的专用外观环境运行。若同一个环境中的 BoxMOT 和 Transformers 对 Hugging Face Hub 依赖冲突，保留各自环境并用 ONNX 外观模型进行运行时交接。OSNet 可选安装 `torchreid==0.2.5`、`gdown`、`tensorboard`、`h5py` 和 `imageio`。运行 ONNX Runtime 时按机器选用 `onnxruntime==1.22.1` 或 `onnxruntime-gpu==1.22.0`。TensorRT 路径使用服务器已兼容安装的后端。

## 数据获取和准备

~~~bash
DATA="$PWD/data/bdd100k"
ARCHIVES="$DATA/archives"
RAW="$DATA/raw/bdd100k"
PREP="$DATA/prepared"
SOURCES="$DATA/bdd100k.sources.local.json"
mkdir -p "$ARCHIVES" "$PREP" artifacts weights
cp -n configs/bdd100k.sources.example.json "$SOURCES"
df -h "$DATA"
python -m drivesense.datasets plan --profile all --sources "$SOURCES" --archives "$ARCHIVES"
~~~

默认配置列出历史链接。DET 使用关键帧与 Detection 2020 标注，MOT 使用 5 Hz 帧与 MOT 2020 标注。可用 `mot-train` 或 `mot-val` 单独选择追踪切分。历史标注链接失效时，通过提供方授权途径取得数据，并把 ZIP 放进 `$ARCHIVES`，或更新本地配置中的 `url`。配置的 `file` 对应 ZIP 的真实文件名。重新打包时使用该包对应的 `md5`、`sha256` 或 `size_bytes`。带签名的 URL 留在本地。 [下载说明](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [数据许可](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) · [MOT 标注问题](https://github.com/bdd100k/bdd100k/issues/369) · [DET 标注问题](https://github.com/bdd100k/bdd100k/discussions/371)

~~~
# 在准备好链接后运行，也可换为 mot、mot-train 或 mot-val。
PROFILE=det
python -m drivesense.datasets download --profile "$PROFILE" --sources "$SOURCES" --archives "$ARCHIVES"
python -m drivesense.datasets unpack --profile "$PROFILE" --sources "$SOURCES" --archives "$ARCHIVES" --root "$RAW"
~~~

重跑相同的下载命令会从 `.part` 续传。服务端不支持 Range 时，可使用 `--restart-partial` 重启未完成的包。已手动下载 ZIP 时可先运行 `verify-archives` 再 `unpack`。数据已解压时直接运行 `verify`。完整 DET 和 MOT 都已解压再执行下面的 `--task all`。只准备一个任务时使用 `--task det` 或 `--task mot`。仅有 MOT 训练或验证集时加上 `--splits train` 或 `--splits val`。

~~~bash
python -m drivesense.datasets verify --root "$RAW" --task all --output "$PREP/bdd100k-2020.manifest.json"
POLICY="$PREP/sequence-policy.json"
python -m drivesense make-sequence-policy --root "$RAW" --output "$POLICY"
python -m drivesense.datasets convert-yolo --root "$RAW" --output "$PREP/yolo-bdd100k" --split-policy "$POLICY"
python -m drivesense.datasets export-reid --root "$RAW" --output "$PREP/reid-train.jsonl"
python -m drivesense.learning index-val --root "$RAW" --output "$PREP/reid-dev.jsonl" \
  --split-policy "$POLICY" --evaluation-role development
~~~

如需逐张解码检查，`verify` 加 `--decode-images`。YOLO 默认使用硬链接，跨文件系统时可选 `--image-mode copy` 或 `--image-mode symlink`。

## 从冒烟验证到正式实验

将本地检测权重放到 `weights/`。从 `configs/mot.adaptive.example.json` 创建 `configs/mot.local.json` 作为几何冒烟配置。正式外观实验使用 `configs/mot.trained.example.json` 并设置已训练的外观 checkpoint。

~~~bash
bash scripts/server-smoke.sh configs/mot.local.json /data/example-road.mp4 artifacts/smoke-run
python -m drivesense cache-detections --config configs/mot.local.json \
  --source-kind mot --source "$RAW/images/track/val" --output artifacts/mot-val.detections.jsonl
bash scripts/benchmark.sh configs/mot.local.json "$RAW" artifacts/mot-val.detections.jsonl \
  "$POLICY" artifacts/first-baseline E0-bytetrack
~~~

缓存输出同时生成 `.pin.json`。回放环境缺少检测权重时，清空对应权重路径并用 `--cache-pin` 提供可信副本。V1 缓存需要重新生成。先按[验证门禁](SERVER_VALIDATION_GATES.md)执行 S0–S5 中获授权的阶段，再按[训练协议](TRAINING_PROTOCOL.md)、[实验矩阵](EXPERIMENT_MATRIX.md)和[评测协议](EVALUATION_PROTOCOL.md)完成验证。 [服务器 Agent 执行提示](SERVER_EXECUTION_PROMPT.md)

## V1.2 profile

Use the verified V1.2 Git SHA and `requirements-v1_2-a6000.txt` on an isolated Python environment. Obtain RF-DETR through the lock and use separately authorized weights. Use `configs/server.v1_2.stages.example.json` as a dry-run and resumable execution plan. It covers the automated core E10–E16 pipeline and leaves optional prototype work, learned routing fit and evaluation sealing as explicit commands. [Execution prompt](SERVER_EXECUTION_PROMPT.md) · [Validation gates](V1_2_SERVER_VALIDATION_GATES.md)
