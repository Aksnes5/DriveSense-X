# BDD100K 服务器准备说明

在 Ubuntu 服务器的 DriveSense 仓库根目录执行。将下面的路径改成数据盘上的实际目录。目录应能同时容纳 ZIP 和解压文件。YOLO 默认用硬链接复用原图，原始目录与 YOLO 目录需位于同一文件系统。

~~~bash
DATA="$PWD/data/bdd100k"
ARCHIVES="$DATA/archives"
RAW="$DATA/raw/bdd100k"
PREP="$DATA/prepared"
SOURCES="$DATA/bdd100k.sources.local.json"
mkdir -p "$ARCHIVES" "$PREP"
cp -n configs/bdd100k.sources.example.json "$SOURCES"
df -h "$DATA"
python3 --version
curl --version
~~~

## 核对来源和许可

默认配置列出历史下载地址。DET 使用 100K 关键帧和 Detection 2020 标注。MOT 使用 5 Hz 追踪帧和 MOT 2020 标注。可用 `mot-train` 或 `mot-val` 单独选择所需切分。官方项目的下载入口曾报告中断，特别是 2020 标注包。地址失效时，将配置中的 `url` 换成数据提供方授权的直链，或通过提供方的登录界面下载 ZIP 后放入 `$ARCHIVES`。配置中的 `file` 对应本地真实文件名。若使用重新打包的 ZIP，将 `md5`、`sha256` 和 `size_bytes` 改成该包的校验值。带签名的 URL 留在本地配置。先阅读发布方的数据许可。 [BDD100K 发布说明](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [数据许可](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) · [MOT 标注下载问题](https://github.com/bdd100k/bdd100k/issues/369) · [DET 标注下载问题](https://github.com/bdd100k/bdd100k/discussions/371)

## 下载、校验和解压

用相同配置和目录重跑 `download` 即可从 `.part` 续传。来源确认正确但服务器拒绝 Range 时，可用 `--restart-partial` 重新获取未完成的文件。已手动下载全部 ZIP 时，从 `verify-archives` 开始即可。已有解压好的原始目录时，直接执行下一节的 `verify`。

~~~bash
PROFILE=det
python3 -m drivesense.datasets plan \
  --profile "$PROFILE" --sources "$SOURCES" --archives "$ARCHIVES"
python3 -m drivesense.datasets download \
  --profile "$PROFILE" --sources "$SOURCES" --archives "$ARCHIVES"
python3 -m drivesense.datasets unpack \
  --profile "$PROFILE" --sources "$SOURCES" --archives "$ARCHIVES" --root "$RAW"
~~~

将 `PROFILE` 改为 `mot` 后重复执行即可准备追踪训练和验证集。对手动导入的 ZIP，可运行下列命令检查完整 ZIP CRC 与已配置的发布方校验值。下载命令已执行同样的检查。

~~~bash
python3 -m drivesense.datasets verify-archives \
  --profile "$PROFILE" --sources "$SOURCES" --archives "$ARCHIVES" \
  > "$PREP/bdd100k-$PROFILE-archives.json"
~~~

## 检查数据并生成训练输入

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install Pillow

# DET 和 MOT 都已解压后执行。只准备其中一种时使用 --task det 或 --task mot。
.venv/bin/python -m drivesense.datasets verify \
  --root "$RAW" --task all --output "$PREP/bdd100k-2020.manifest.json"

.venv/bin/python -m drivesense.datasets convert-yolo \
  --root "$RAW" --output "$PREP/yolo-bdd100k"

.venv/bin/python -m drivesense.datasets export-reid \
  --root "$RAW" --output "$PREP/reid-train.jsonl"
~~~

使用 `mot-train` 或 `mot-val` 时，`verify` 可指定 `--task mot --splits train` 或 `--task mot --splits val`。用 `--decode-images` 检查全部已标注图像的解码。跨文件系统转换 YOLO 数据时，可加 `--image-mode copy` 或 `--image-mode symlink`。

检测交接入口为 `$PREP/yolo-bdd100k/data.yaml`。外观学习入口为 `$PREP/reid-train.jsonl`，其中图片路径相对于 `$RAW`。保留准备目录中的 manifest 和原始目录中的 ZIP 校验记录。MOT 评测使用原始验证标注，相关类别和坐标规则见[数据协议](DATASET_PROTOCOL.md)。
