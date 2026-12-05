# DriveSense-X V2.3 服务器交接

以下步骤只在取得对应授权后执行。先检出批准的 V2.3 SHA，使用准备好的 Python 环境。保留原有历史目录、回执、负结果、Seal 和其它项目 GPU 配额。

## 1. 先生成复用 dry-run

```bash
R=review/v2_3_incremental_reuse
python scripts/phase0b/v23_reuse.py --request "$REQUEST" \
  --inventory "$R/HISTORICAL_ARTIFACT_INVENTORY.json" --asset-root "$ASSETS" \
  --catalog "$TRUSTED_CATALOG" --catalog-sha256 "$TRUSTED_CATALOG_SHA256" \
  --output "$NEW_RUN/reuse.json"
```

尚无可信新格式索引时省略两个 catalog 参数。读取每项复用、CPU 重评、CPU 统计、CPU 重放、缺失输入和 GPU 首次计算清单。原始私有资产的字节一致仅进入下一道兼容性门禁。正式计算需另行批准。每个保留阶段可继续使用独立历史 checkout。索引与声明格式见 [兼容性协议](ARTIFACT_REUSE_COMPATIBILITY_SPEC.md)。

## 2. 无需运行检测器的历史 640 核验

```bash
S=scripts/phase0b/v23_sequences.py
python "$S" bind --config "$FIXED_640" --source "$MOT_VAL" \
  --policy "$POLICY" --output "$NEW_RUN/scope.json"
python "$S" verify-historical-640 --config "$FIXED_640" --source "$MOT_VAL" \
  --policy "$POLICY" --binding "$NEW_RUN/scope.json" \
  --cache "$HISTORICAL_CACHE" --pin "$HISTORICAL_PIN" --output "$NEW_RUN/historical-640.json"
```

通过后，在新的输出路径重复核验并加 `--shards-dir "$DEV_SHARDS"`，仅派生开发缓存分片。优先使用已经合法存在的分片。若源是未来对称采集的 live 轨迹，使用 `extract-live --live ... --live-sha256 ...` 离线取出原检测。采集模式由 `run-experiments --capture-mot-detections` 显式启用，保持 V2.2 冻结 live 口径独立。

## 3. 只执行批准的增量

B0/B1 从条件实验矩阵用已验证的基础配置生成结果配置。对每臂运行 `v23_sequences.py schedule`，提供 `--binding`、`--source`、`--policy`、该臂 `--config`、`--cache-dir "$DEV_SHARDS"`、新 `--shards-dir` 和 `--output "$DAG"`。有有效完成回执的序列从 DAG 排除。损坏片使用新修复目录，原数据留档。以合并入口检查完整开发序列、每序列缓存摘要和输出文件，再用 `python -m drivesense evaluate-mot` 对完整预测做官方聚合。重新统计复用已有配对 Bootstrap，离线绘图和诊断不占 GPU。

获批的 DAG 继续使用已有 Watchdog。Linux 持久运行沿用用户服务或 setsid/nohup 与 flock，保持同一虚拟环境、300 秒轻巡检、1800 秒完整巡检和外部占用复检。单运行目录使用单锁。以受信的私有交接目录保留原回执、状态、故障诊断、正式评价和统计。V2.2 正式 live 实验仍使用原 SHA 与持久化入口。更强检测器、未核实资产、最终留出集和训练继续等待单独批准。
