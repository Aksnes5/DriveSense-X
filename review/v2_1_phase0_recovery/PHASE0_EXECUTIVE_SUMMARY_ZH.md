# DriveSense-X V2.1 — Phase 0A 阶段执行总结（中文）

## 1. 本阶段定位与核心原则

本轮 **Phase 0A** 是在独立终审基础上，针对已确认的工程缺陷、实验口径问题和基线缺口进行的**定点修复与服务器 Phase 0B 诊断准备**。本轮严格遵守以下边界：

- **代码基线**：基于服务器实际有效提交 `454f8a4bbf1275e0fa6af3874a6c264409747136` 建立独立分支 `research/v2.1-phase0-recovery`；已审查远程 `main`（`c7a91c2`，仅新增约 1,505 行 `road_wait_path*.py`），因属窄触发支线且不在本轮主线范围内，**未机械合并 `main`**。
- **科研诚实边界**：本机为 Windows 轻薄本（无 GPU、无 `torch`、无 `trackeval`），所有修复仅完成了合成与逻辑级本地回归测试；**本阶段不宣称真实数据 HOTA 已恢复**，所有 PyTorch/TrackEval/A6000 真实实验均明确标记为 `SERVER_VALIDATION_PENDING`，交由 Ubuntu A6000 服务器在 Phase 0B（仅限 `development` 分区）验证。
- **历史资产零破坏**：未改动任何历史实验结果、`final-seal.json`、旧 `.pt` 权重或 `research_handoff/v2_server_20261203/`；所有新增配置项在默认状态下保持历史行为和 `case_identity` SHA-256 完全兼容。

---

## 2. 本轮已完成的核心代码修复（P0-1 至 P0-7 & P1）

1. **P0-1 加权 BCE 概率偏移修复（`drivesense/learning/calibration.py` 等）**：
   - 独立复核确认：D1 历史训练集正负样本比为 `37,453 : 2,547`（`pos_weight ≈ 0.0680`），V2 temporal 约为 `0.061`，训练用加权 BCE 会使 logit 系统性下移约 `2.7–2.8`，导致真实匹配（如真实后验 `p = 0.72`）在 `legacy_raw` 下跌至 `p ≈ 0.136`（`cost = 0.864 > 0.65`）而被匈牙利匹配错误拒绝。
   - 新增统一校准模块，支持 `legacy_raw`、`weighted_bce_prior_correction`、`temperature_scaling`、`affine_logit_calibration` 四种显式模式；**严禁按模型名称猜权重**，历史 `.pt` 通过绑定 `checkpoint_sha256` 的独立 sidecar 加载（不改写原 `.pt`），严禁使用 `final` 分区拟合校准参数，内置极端 logit 数值保护与防双重校准守卫；对含 ranking/window 辅助损失的模型显式标记 `exact_posterior_guarantee = False`。
2. **P0-2 真实 Selective 激活诊断与硬门禁（`tracker.py` / `runtime.py` / `gates.py`）**：
   - 完整统计在线匹配对数、接收/拒绝/新建轨迹率及全部 4 个 query/history 切片（`missing_with_history` 等），自动标记低样本切片（`< 30`）；当 V2 temporal 启用但 `missing_query_pairs == 0` 且门禁要求 `v2_missing_query_activated: true` 时，直接抛出 `MECHANISM_NOT_ACTIVATED`，彻底杜绝“名义测试 selective、实际跑 full”的假阳性实验。
3. **P0-3 同资源强基线与自动 Pareto 前沿分析（`scheduling.py` / `pareto.py` 等）**：
   - 正式新增 `run_profile = "no-appearance"`（强校验零 encoder、零 crops）；新增轻量因果 `uncertainty` 调度策略；打通 `v2.crop_random_count` 等量随机对照接口；新建 `drivesense/v2/pareto.py`，自动区分 `causal_online` 与 `offline_diagnostic_replay`，判定 `PARETO_FRONTIER` / `DOMINATED_BY`，并输出跨平台 LF 换行 CSV 与 JSON。
4. **P0-4 道路语义显式标签契约与通道重排（`road.py` / `road_semantic_audit.py`）**：
   - 显式注册 `bdd100k-drivable-2020` 与 `bdd100k-drivable-2018` 两种 schema，拒绝未知 schema 静默猜测，保留 `255` ignore 像素；新增 `permute_road_head` 与 `remap_confusion_matrix`。
   - 对历史 `road-semantic-dev.json` 真实混淆矩阵精确重算表明：若服务器原始 PNG 确为 2018 编码，历史“0.8716 可行驶区域 IoU”实际混入了 82.1% 背景像素，还原后真实 `background IoU = 0.9005`、`direct IoU = 0.3364`、`alternative IoU = 0.2397`、**合并 `drivable IoU = 0.6486`**、**2 类可行驶均值 mIoU = 0.2880**。最终定性仍待服务器运行 `scripts/phase0b/verify_road_masks_readonly.py` 核实原始 PNG 像素与调色板。
5. **P0-5 完整 TrackEval 指标体系与历史重导出（`evaluation.py` / `mot_summary.py`）**：
   - 扩展 `evaluate_mot` 输出 `LocA`、`TP`、`FP`、`FN`、`Frag`、`GT_Dets`、`IDTP/IDFP/IDFN`、`per_sequence` 及显式 `summary`（严格区分 `HOTA_HUMAN`、`HOTA_VEHICLE`、`HOTA_BIKE`、`HOTA_CLASS_MACRO`、`HOTA_DETECTION_WEIGHTED`）；修复 `mot_ground_truth` 中 `id=None` 群体/干扰框碰撞为同一 ID 的隐患；新增 `mot_summary.py` 支持历史 `.mot.json` 无损重导出（缺失字段保持 `null`，不伪造 `0`）。
6. **P0-6 检测缓存审计与 Oracle 诊断工具（`cache_audit.py` / `oracle_diagnostic.py`）**：
   - `cache_audit.py` 在 CPU 上严格区分一对一真实召回（`standard_detector_recall_at_iou`、`high_conf_true_recall`）、多对一覆盖率、低置信度召回增益与不可当召回使用的 `high_conf_count_to_gt_ratio_NOT_RECALL`，按类别/尺度/遮挡/置信度分箱/连续漏检长度分层统计。
   - `oracle_diagnostic.py` 显式标记 `DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT = True`，提供 GT 框+真实追踪器、真实检测+Oracle 身份两套上限诊断。
7. **P0-7 条件运动校准接口（`motion.py`）**：
   - 新增按 `(age, scale)` 分层的有限样本条件校准接口 `calibrate_conditional_motion`，低样本层自动回退全局尺度，联合汇报覆盖率与椭圆面积并显式记录序列时间相关性对可交换性假设的限制。
8. **P1 `road-wait` 全调用链复核**：
   - 通过端到端合成测试证实：`road-wait` **并非语法死代码**，但其真实触发窗口极窄（仅在“已确认 VRU 轨迹尚无外观记忆 + 唯一前驱 + 连续帧 + 同层级配额被挤占”时生效；而 `reobservation_candidate` 一旦匹配成功 `misses` 立即归零，无法跨帧累积等待）。已在 Phase 0B 默认配置中关闭，同时保留历史源码与测试完整。

---

## 3. 本地验证结果

- **全量单元测试 (`python -m pytest -q`)**：**572 passed, 0 failed, 4 skipped**（18 subtests passed，耗时 42.02s；同时顺手修复了 `tests/test_server_fixes.py` 在 Windows 下的路径分隔符断言）。4 个 skipped 均为依赖本机未安装的 `torch`（3 个）与 `trackeval`（1 个）的集成测试。
- **静态与接口校验**：162 个 Python 文件 AST 全部通过；18 个 JSON 配置全部解析通过；11 个 CLI 入口 `--help` 全部正常退出。

---

## 4. 下一步：服务器 Phase 0B（开发集诊断与裁决）

已将完整可执行配置（`configs/phase0b/`）、脚本（`scripts/phase0b/`）、机器可读 DAG（`phase0b_execution_plan.json`）与可直接复制执行的服务器提示词（`PHASE0B_SERVER_EXECUTION_PROMPT.md`）打包推送至分支 `research/v2.1-phase0-recovery`。

服务器在 `development` 分区执行 **E00 → E06**（约 55 分钟，含 1800s 超时与 5 分钟心跳巡检，全程不碰 `final`）后，将直接回答三个决定方案 C 命运的核心问题：
1. **校准恢复幅度（E03/E04）**：消除加权 BCE 偏移并真正激活 selective 缺失查询后，学习型关联能否显著恢复并进入 `causal_online` Pareto 前沿？
2. **检测器瓶颈占比（E01B）**：`HUMAN` 真实高置信度 Recall 与连续漏检长度到底有多严峻？
3. **运动不确定性价值（E02/E05）**：轻量因果 `uncertainty` 调度 + 校准概率运动恢复，相对 `no-appearance` 与 `selective-heuristic` 的净收益是多少？
