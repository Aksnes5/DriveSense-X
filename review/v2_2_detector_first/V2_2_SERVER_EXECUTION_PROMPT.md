# DriveSense-X V2.2 服务器执行 Prompt

当前只交付本地验收和执行入口。取得明确授权后，分阶段运行。保留 Phase 0B、最终留出集和历史 Seal。全量阶段只包含 A0 640 与 A1 960，共用锁定的 YOLO11n 权重和零外观 AdaptiveTracker IoU。

## 1. 环境和资产预检

在干净的 Linux checkout 检出获批的完整 `APPROVED_SHA`。激活批准的 venv。所有目录变量均为绝对路径。准备矩阵固定的 `YOLO11N`、`POLICY`、`MOT_IMAGES`（`images/track/val`）、`MOT_GT`、`DET_SUBSET`（含 `images/` 和 `det_val_dev_only.json`）、`TRACKEVAL_ROOT`、获准的 `GPU_INDEX`。若 TrackEval 是本地解压源码，还需 `TRACKEVAL_ZIP`。使用新建运行目录 `RUN` 和 `SMOKE` 的尚不存在的路径，另准备各自互不包含的私有交接路径 `SMOKE_HANDOFF`、`RUN_HANDOFF`。

```bash
set -euo pipefail
git switch --detach "$APPROVED_SHA"
export PYTHONPATH="$TRACKEVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
V22=scripts/phase0b/prepare_v2_2_detector_first.py
LAUNCH=scripts/phase0b/launch_phase0b_linux.sh
binding=(
  --expected-code-sha "$APPROVED_SHA" --output-dir "$RUN"
  --weights "$YOLO11N" --split-policy "$POLICY"
  --mot-images "$MOT_IMAGES" --mot-gt "$MOT_GT" --det-subset "$DET_SUBSET"
  --trackeval-root "$TRACKEVAL_ROOT" --device "cuda:$GPU_INDEX"
)
if [[ -n "${TRACKEVAL_ZIP:-}" ]]; then binding+=(--trackeval-archive "$TRACKEVAL_ZIP"); fi
python "$V22" bind "${binding[@]}"
python scripts/phase0b/server_env_check.py --expected-sha "$APPROVED_SHA" \
  --output-dir "$RUN" --output "$RUN/audits/env.json" --require-gpu-deps \
  --device "cuda:$GPU_INDEX" --gpu-index "$GPU_INDEX"
```

缺资产或环境门禁失败时保留错误回执，等待批准的资产或 GPU 窗口。绑定验证固定模型、TrackEval、完整开发数据、解码帧及时间摘要。Worker 再次核验 SHA、绑定、CUDA 和版本锁。当前矩阵要求 Ultralytics 8.3.203、pycocotools 2.0.10。该阶段没有正式模型推理。

## 2. 经授权的小规模真实 GPU smoke

```bash
python "$V22" prepare-smoke --expected-code-sha "$APPROVED_SHA" \
  --formal-dir "$RUN" --output-dir "$SMOKE"
bash "$LAUNCH" --v22 "$APPROVED_SHA" "$SMOKE" --handoff-dir "$SMOKE_HANDOFF"
bash "$LAUNCH" --v22 --status "$SMOKE"
```

检查 `$SMOKE/V2_2_RUN_COMPLETION.json` 和 `$SMOKE/V2_2_DEVELOPMENT_SUMMARY.json`。必须同时得到 `COMPLETED`、Watchdog 退出码 0、`PACKAGED` 和 `smoke_evidence_complete: true`。第一次真实向前传播要分别观测到 `[1,3,640,640]` 与 `[1,3,960,960]`，同时检查模型、映射、置信度、NMS、图像尺寸、letterbox、原图坐标、实际计时、进程显存和零外观。两臂需经正式 TrackEval、官方全类别及单行人 AP、验收器及回执。这个阶段在单独目录执行，固定小样本用于接口验证。任何失败都阻断全量，smoke 数字排除在正式筛选之外。

## 3. 经另行授权的正式两臂

```bash
bash "$LAUNCH" --v22 "$APPROVED_SHA" "$RUN" \
  --smoke-dir "$SMOKE" --handoff-dir "$RUN_HANDOFF"
bash "$LAUNCH" --v22 --status "$RUN"
python "$V22" verify-package --handoff-dir "$RUN_HANDOFF"
```

launcher 复用有 linger 的 systemd user 服务或 setsid/nohup，flock 保护单运行实例。Watchdog 使用批准的 GPU、300 秒轻巡检、1800 秒完整巡检及外部阻塞复检。沿用环境、输入、设备和运行目录续跑。诊断确认允许修复后可追加 `--retry-failed`，同时指定新的私有交接目录，保留先前交接。原退出码、工程状态、科学结论和交接状态独立记录。包括科研负结果和失败在内的合法终态自动综合，`verify-package` 在 Windows 也可复算正式筛选。交接经审查后再公开，模型、原图、缓存、完整轨迹和进程日志保留在服务器。
