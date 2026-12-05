# V2.4 服务器最小执行说明

取得另行授权后使用获批的完整 SHA、干净 checkout 和已有 venv。保持 final 封存。B0/B1 流程只使用 CPU 及固定 640 检测缓存。

## 1. 先 dry-run

所有目录变量使用服务器绝对路径。准备原 640 Cache V2、pin、开发 policy、BDD100K MOT val 图像与标注、固定 TrackEval 及冻结 B0 基础配置。运行目录和私有 registry 分离，保留原 registry 及密钥。

```bash
V24=scripts/phase0b/v24_benchmark.py
export PYTHONPATH="$TRACKEVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
args=(--source "$MOT_VAL" --policy "$POLICY" --base "$B0_BASE" --gt "$MOT_GT"
      --trackeval-root "$TRACKEVAL_ROOT" --registry "$REGISTRY" --run "$RUN"
      --historical-cache "$MOT640_CACHE" --historical-pin "$MOT640_PIN" --producer "$APPROVED_SHA")
if [[ -n "${TRACKEVAL_ARCHIVE:-}" ]]; then args+=(--trackeval-archive "$TRACKEVAL_ARCHIVE"); fi
python "$V24" run "${args[@]}"
```

若已有可信开发分片，改传 `--cache-index` 与 `--cache-index-sha256`。检查 `reuse-dry-run.json`，私有缓存未核验或不兼容时暂停。若只变更统计或评价，使用 `--producers` 保留未变更阶段的原 SHA，键为阶段名或任务 ID。缺失的阶段只在匹配的 checkout 上执行。

## 2. 获批后只计算缺失阶段

```bash
python "$V24" run "${args[@]}" --execute-cpu --handoff "$HANDOFF"
```

需要退出会话时交给既有 systemd 用户服务或 setsid/nohup 启动约定。保留 registry 单实例锁及 Watchdog，重新运行使用同一 registry 和新的交接目录。从 `V2_4_RUN_SUMMARY.json` 查看失败和科学状态。负结果和正式小型证据保留，完整预测与私有资产留在服务器，发布前独立审查。

本协议不执行 B2、新检测、外观提取、训练或 final。冻结 V2.2 仍使用原提交和独立 smoke 门禁。
