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

若已有可信开发分片，改传 `--cache-index` 与 `--cache-index-sha256`。检查 `reuse-dry-run.json`，私有缓存未核验或不兼容时暂停。切换控制器版本或只变更部分阶段时，使用 `--producers` 保留可复用阶段的原 SHA，键为阶段名或任务 ID。缺失的阶段只在匹配的 checkout 上执行。若中断发生在回执写入后，dry-run 仍可能列出该阶段，获批执行时先补录原回执再决定是否计算。

## 2. 获批后只计算缺失阶段

```bash
python "$V24" run "${args[@]}" --execute-cpu --handoff "$HANDOFF"
```

需要退出会话时交给既有 systemd 用户服务或 setsid/nohup 启动约定。中断后使用同一 `RUN`、registry 和密钥重试，交接目录使用新路径。若旧 Watchdog 子进程仍在运行，等待其退出后再恢复。已经写出并通过验证的原始回执由登记流程补录，查看 `V2_4_RUN_SUMMARY.json` 中的 `recovered_from_prior_waves`、失败和科学状态。负结果保留，完整预测与私有资产留在服务器。

## 3. 在接收端离线复查交接

通过可信渠道保存并传递 `HANDOFF_MANIFEST.json` 的 SHA-256。接收端使用同一获批 checkout，传入独立取得的摘要核验。

```bash
python "$V24" verify-handoff --handoff "$HANDOFF" --expected-manifest-sha256 "$HANDOFF_MANIFEST_SHA256"
```

完整交接复算预登记的 B0/B1 裁决，部分交接保留 `INCONCLUSIVE` 和已有诊断。只提供交接目录时仍可核对完整性和计算一致性。私有 Watchdog 密钥及大工件的认证和校验在服务器登记时完成。发布交接包前独立审查路径、诊断内容和分发权限。

本协议不执行 B2、新检测、外观提取、训练或 final。冻结 V2.2 仍使用原提交和独立 smoke 门禁。
