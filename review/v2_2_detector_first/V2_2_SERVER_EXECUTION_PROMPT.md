# DriveSense-X V2.2 服务器执行 Prompt

当前 `PENDING_SERVER_ASSET_AND_ENVIRONMENT_VERIFICATION`。以下是待独立授权的服务器任务。本轮本地审查未连接服务器、未核查现场资产、未运行正式实验。取得明确的预检或正式运行授权后，仅执行被授权的步骤。保持原 Phase 0B 输出、缓存、封存和最终留出集原样。

## 资产与静态绑定

在干净的 Linux 研究 checkout 检出批准的完整 SHA，并使用其已建 Python 环境。准备下列变量，均使用绝对路径。工作目录为该 checkout 根目录。

| 变量 | 要求 |
| --- | --- |
| `APPROVED_SHA` | 批准的独立研究分支完整代码提交 |
| `RUN`、`HANDOFF` | 互不包含的新私有目录，位于服务器研究盘，`RUN` 与 `HANDOFF` 在初次调用前均不存在 |
| `YOLO11N` | 冻结 `yolo11n.pt`，SHA-256 以矩阵为准 |
| `POLICY` | Phase 0B 固定的 BDD100K 划分策略 JSON |
| `MOT_IMAGES`、`MOT_GT` | `images/track/val` 及规范化 MOT 逐序列 GT 根目录 |
| `DET_SUBSET` | 原 DET 开发切片，含 `images/` 和 `det_val_dev_only.json`，恰好 100 个开发关键帧 |
| `TRACKEVAL_ROOT`、`TRACKEVAL_ZIP` | 矩阵固定版本的真实 Git checkout，或用矩阵固定的本地 ZIP 证明解压源码内容一致 |
| `GPU_INDEX` | 已获准的 A6000 编号，确保 Torch 与 Watchdog 使用同一可见编号 |

保持现存资产的访问权限。如找不到 DET 切片，只可在新的受控目录中用 `scripts/phase0b/prepare_det_dev_subset.py --images-dir ... --annotations ... --split-policy "$POLICY" --video-map ... --output-dir ...` 从既有规范化 GT 与有依据的视频映射重建。未映射图像应阻断，成品须与机器矩阵中的 GT 摘要及精确图像集合检查相符。若需补装依赖或恢复缺失的模型与数据，记录缺失和原始来源，等待对应资产授权。

```bash
set -euo pipefail
git switch --detach "$APPROVED_SHA"
export PYTHONPATH="$TRACKEVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
binding=(
  --expected-code-sha "$APPROVED_SHA" --output-dir "$RUN"
  --weights "$YOLO11N" --split-policy "$POLICY"
  --mot-images "$MOT_IMAGES" --mot-gt "$MOT_GT" --det-subset "$DET_SUBSET"
  --trackeval-root "$TRACKEVAL_ROOT" --device "cuda:$GPU_INDEX"
)
if [[ -n "${TRACKEVAL_ZIP:-}" ]]; then
  binding+=(--trackeval-archive "$TRACKEVAL_ZIP")
fi
python scripts/phase0b/prepare_v2_2_detector_first.py bind "${binding[@]}"
python scripts/phase0b/server_env_check.py --expected-sha "$APPROVED_SHA" \
  --output-dir "$RUN" --output "$RUN/audits/env.json" --require-gpu-deps \
  --device "cuda:$GPU_INDEX" --gpu-index "$GPU_INDEX"
```

核对 `resolved_assets.json`、`audits/preflight_cli_and_ab_audit.json` 与 `audits/env.json`。绑定逐个读取已批准开发图像的文件内容用于摘要，将 MOT 执行范围限制到 100 条开发序列和 20,030 帧，DET 来源只含固定 100 帧。TrackEval 和 PyCOCOTools 必须可用，且 TrackEval 从已验证的源码导入。观察预检任务的存储与 GPU 占用。共享资源不足时留存诊断并等待批准的空闲窗口。绑定只生成配置、证据和九个 Watchdog 任务的 DAG。四个任务使用 GPU，两种 DET 评分均重用各臂已有缓存。使用本入口和新 DAG，以免重新启动旧 Phase 0B 全矩阵。

## 正式执行、恢复与交接

只有取得正式执行授权且预检通过后，才运行下列命令。保持 GPU 排他合作保护及 1,800 秒巡检。保持相同软件环境、设备、资产和输出目录续跑。经诊断确认属于可恢复失败时追加 `--retry-failed`，并保留失败、阻塞和状态记录。

```bash
python scripts/phase0b/prepare_v2_2_detector_first.py bind "${binding[@]}" --check
python scripts/phase0b/watchdog.py --dag "$RUN/dag.json" --state-dir "$RUN/watchdog" \
  --device "cuda:$GPU_INDEX" --gpu-index "$GPU_INDEX" --min-free-mib 4096 \
  --full-inspection-seconds 1800 --external-recheck-seconds 1800
python scripts/phase0b/prepare_v2_2_detector_first.py package \
  --output-dir "$RUN" --handoff-dir "$HANDOFF"
```

Watchdog 终止时仍保留所有状态及错误日志。在 `set -e` 下，Watchdog 返回非零会在打包前退出。检查 `watchdog/` 的状态、回执、资源和诊断文件后，若任务均已终止且未生成结论文件，运行 `python scripts/phase0b/prepare_v2_2_detector_first.py summarize --output-dir "$RUN"` 生成带缺失原因的 `INCONCLUSIVE` 摘要，再以相同命令做私有打包。若启动或资产错误造成预检证据缺失，回传该错误与已有日志。

交接应包含代码 SHA、输入摘要、SKU 与环境、系统时间和运行资源、每项任务状态及准确缺失原因、A0/A1 的官方聚合和序列等权对照、DET 的 AP 与操作点，以及 `V2_2_DEVELOPMENT_SUMMARY.json`；任何公开发布需要单独审查。分列离线活体运行、同步后的 detector wall time、显存及 crop，明确 GPU kernel 时间和有节拍端到端时延暂缺。开发集结论只用于决定保留 A0、继续调查 A1、或判断证据不足。A2/A3、B1/B2、最终留出集及任何新训练继续等待单独批准。
