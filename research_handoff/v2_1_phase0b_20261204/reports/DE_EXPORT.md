# DriveSense-X V2.1 Phase 0B — A–G 全量科研结果导出

- 生成日期：2026-12-04（服务器本地时区 UTC+8）
- 代码基线：`3727cce57639c401a827cde60954463ea6835ee3`（分支 `research/v2.1-phase0-recovery`）
- 数据范围：BDD100K MOT development split，100 个序列，20,030 帧；final split 未运行
- 评估器：TrackEval 1.0.dev1，pinned commit `12c8791b303e0a0b50f753af204249e622d0281a`
- E08 裁决：`SCIENTIFIC_FAIL`；Phase 1 决策：`OPTION_C_PARTIAL_SUPPORT`
- 科学门禁：G1 PASS / G2 PASS / G3 FAIL / G4 INCONCLUSIVE / G5 INCONCLUSIVE / G6 INCONCLUSIVE
- 本文件只读取既有实验工件，不重新训练、不重新推理、不改变门禁。

> **范围警告**：所有 28 臂均为 `cache_replay` 离线逐帧/事件诊断，不是 5 Hz、150 ms 的 paced A6000 实时服务；`encoded_crops` 是外观编码器调用量，不是端到端时延。Phase 0B 明确不声明 paced deadline 已达标。

---

## A. 全部 28 个实验臂横向比较

所有臂共用同一检测输入：YOLO11n COCO，输入 640，detector confidence 0.10，权重 SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。HUMAN / VEHICLE 为 TrackEval superclass 聚合；FP/FN 为 HUMAN superclass 的官方计数；`det-wtd` 为 `cls_comb_det_av`。

| # | 实验臂 | 关联/调度 | HUMAN HOTA | AssA | DetA | IDF1 | IDSW | FP | FN | VEH HOTA | det-wtd HOTA | encoded crops | coverage |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `e02-cap12-uncertainty` | heuristic / uncertainty | 0.1839 | 0.2222 | 0.1541 | 0.1799 | 1,747 | 702 | 20,429 | 0.3424 | 0.3269 | 31,511 | 0.496 |
| 2 | `e02-cap2-uncertainty` | heuristic / uncertainty | 0.1792 | 0.2114 | 0.1541 | 0.1753 | 1,773 | 699 | 20,430 | 0.3419 | 0.3262 | 20,315 | 0.320 |
| 3 | `e02-cap4-uncertainty` | heuristic / uncertainty | 0.1843 | 0.2231 | 0.1543 | 0.1804 | 1,747 | 706 | 20,424 | 0.3422 | 0.3268 | 28,066 | 0.442 |
| 4 | `e02-cap6-uncertainty` | heuristic / uncertainty | 0.1839 | 0.2225 | 0.1541 | 0.1800 | 1,746 | 704 | 20,429 | 0.3425 | 0.3270 | 30,621 | 0.482 |
| 5 | `e02-fixed-count4-random` | heuristic / ambiguity | 0.1798 | 0.2131 | 0.1541 | 0.1738 | 1,763 | 700 | 20,432 | 0.3417 | 0.3260 | 50,812 | 0.800 |
| 6 | `e02-full-heuristic` | heuristic / full | 0.1843 | 0.2233 | 0.1542 | 0.1803 | 1,744 | 700 | 20,428 | 0.3432 | 0.3277 | 63,515 | 1.000 |
| 7 | `e02-historical-value` | heuristic / ambiguity | 0.1843 | 0.2231 | 0.1543 | 0.1800 | 1,750 | 703 | 20,428 | 0.3427 | 0.3273 | 41,019 | 0.646 |
| 8 | `e02-no-appearance-heuristic` | heuristic / no appearance / ambiguity | 0.1713 | 0.1938 | 0.1538 | 0.1645 | 1,792 | 699 | 20,445 | 0.3354 | 0.3197 | 0 | 0.000 |
| 9 | `e02-no-appearance-iou` | IoU / no appearance / ambiguity | 0.1917 | 0.2440 | 0.1526 | 0.1889 | 1,529 | 665 | 20,456 | 0.3496 | 0.3341 | 0 | 0.000 |
| 10 | `e02-selective-ambiguity-heuristic` | heuristic / ambiguity | 0.1842 | 0.2233 | 0.1541 | 0.1809 | 1,732 | 702 | 20,428 | 0.3427 | 0.3272 | 27,427 | 0.432 |
| 11 | `e02-uncertainty-heuristic` | heuristic / uncertainty | 0.1839 | 0.2222 | 0.1541 | 0.1799 | 1,747 | 702 | 20,429 | 0.3424 | 0.3269 | 31,512 | 0.496 |
| 12 | `e03-d1-bce-full-corrected` | learned + prior calibration / full | 0.1820 | 0.2180 | 0.1542 | 0.1775 | 1,745 | 748 | 20,423 | 0.3425 | 0.3269 | 63,515 | 1.000 |
| 13 | `e03-d1-bce-full-raw` | learned raw / full | 0.1677 | 0.1844 | 0.1554 | 0.1570 | 2,119 | 818 | 20,403 | 0.3357 | 0.3197 | 63,515 | 1.000 |
| 14 | `e03-d1-bce-selective-corrected` | learned + prior calibration / ambiguity | 0.1798 | 0.2127 | 0.1544 | 0.1771 | 1,750 | 747 | 20,413 | 0.3433 | 0.3275 | 27,772 | 0.437 |
| 15 | `e03-d1-bce-selective-raw` | learned raw / ambiguity | 0.1252 | 0.1039 | 0.1552 | 0.1080 | 3,015 | 960 | 20,386 | 0.2680 | 0.2548 | 46,789 | 0.737 |
| 16 | `e03-d1-rank-full-corrected` | learned + prior calibration / full | 0.1768 | 0.2055 | 0.1548 | 0.1684 | 1,870 | 779 | 20,404 | 0.3419 | 0.3260 | 63,515 | 1.000 |
| 17 | `e03-d1-rank-full-raw` | learned raw / full | 0.1598 | 0.1682 | 0.1547 | 0.1468 | 2,312 | 905 | 20,390 | 0.3361 | 0.3195 | 63,515 | 1.000 |
| 18 | `e03-d1-rank-selective-corrected` | learned + prior calibration / ambiguity | 0.1586 | 0.1658 | 0.1548 | 0.1466 | 2,460 | 913 | 20,377 | 0.3191 | 0.3039 | 36,416 | 0.573 |
| 19 | `e03-d1-rank-selective-raw` | learned raw / ambiguity | 0.1242 | 0.1025 | 0.1552 | 0.1067 | 3,083 | 989 | 20,382 | 0.2627 | 0.2498 | 52,301 | 0.823 |
| 20 | `e04-v2-window-full-corrected` | learned + V2 window (corrected) / full | 0.1832 | 0.2210 | 0.1539 | 0.1795 | 1,639 | 702 | 20,423 | 0.3433 | 0.3278 | 63,515 | 1.000 |
| 21 | `e04-v2-window-full-raw` | learned + V2 window (raw) / full | 0.1657 | 0.1808 | 0.1545 | 0.1550 | 1,971 | 817 | 20,412 | 0.3282 | 0.3127 | 63,515 | 1.000 |
| 22 | `e04-v2-window-selective-corrected` | learned + V2 window (corrected) / ambiguity | 0.1843 | 0.2239 | 0.1538 | 0.1802 | 1,651 | 698 | 20,429 | 0.3432 | 0.3277 | 27,432 | 0.432 |
| 23 | `e04-v2-window-selective-raw` | learned + V2 window (raw) / ambiguity | 0.1673 | 0.1841 | 0.1545 | 0.1563 | 1,953 | 800 | 20,415 | 0.3280 | 0.3127 | 29,643 | 0.467 |
| 24 | `e05-ambiguity-kalman` | heuristic + Kalman (control) / ambiguity | 0.1842 | 0.2233 | 0.1541 | 0.1809 | 1,732 | 702 | 20,428 | 0.3427 | 0.3272 | 27,427 | 0.432 |
| 25 | `e05-ambiguity-motion-recovery` | heuristic + motion recovery / ambiguity | 0.1894 | 0.2368 | 0.1535 | 0.1871 | 1,687 | 715 | 20,439 | 0.3436 | 0.3284 | 27,438 | 0.432 |
| 26 | `e05-full-motion-recovery` | heuristic + motion recovery / full | 0.1894 | 0.2364 | 0.1537 | 0.1873 | 1,684 | 718 | 20,433 | 0.3441 | 0.3289 | 63,515 | 1.000 |
| 27 | `e05-uncertainty-kalman` | heuristic + Kalman (control) / uncertainty | 0.1839 | 0.2222 | 0.1541 | 0.1799 | 1,747 | 702 | 20,429 | 0.3424 | 0.3269 | 31,512 | 0.496 |
| 28 | `e05-uncertainty-motion-recovery` | heuristic + motion recovery / uncertainty | 0.1902 | 0.2384 | 0.1537 | 0.1880 | 1,684 | 718 | 20,434 | 0.3433 | 0.3282 | 31,464 | 0.495 |

机器可读完整表（含每类指标、runtime、config 路径）：
`exports/ARMS_28.csv`、`exports/ARMS_28.json`。

### A 的核心观察

1. **最强合法因果在线臂是零外观的 `e02-no-appearance-iou`**：HUMAN HOTA 0.1917、AssA 0.2440、IDF1 0.1889、IDSW 1,529，0 个 encoded crops；VEH HOTA 0.3496、detection-weighted HOTA 0.3341 也是全表最高。它在 HOTA/VEH HOTA/crops 三目标下支配全部其他臂，因此 Pareto 前沿只有它一个点。
2. **最佳“使用外观”的臂是 `e05-uncertainty-motion-recovery`**：HOTA 0.1902、AssA 0.2384，但需要 31,464 crops；仍低于零外观 IoU 臂。
3. **外观调度臂高度聚集在 HOTA 0.179–0.184**：cap2/4/6/12、selective、uncertainty、full、historical-value 均在 0.1792–0.1843；其中 cap2 只需 20,315 crops（HOTA 0.1792），full 需 63,515 crops（0.1843），边际收益很小。
4. **固定数量随机臂效率最差**：`e02-fixed-count4-random` 使用 50,812 crops 仅得 HOTA 0.1798。
5. **学习匹配 raw 分数不可用**：D1 BCE/rank 与 V2 window 的 raw 臂 HOTA 0.1242–0.1677，IDSW 显著升高；经 prior calibration 后恢复到 0.1586–0.1843。calibration 是“修复分数尺度”，不是超过 heuristic。
6. **运动恢复是唯一稳定为正的外观相关机制**：两个 motion-recovery 臂相对同预算 Kalman 控制均提高 AssA/IDF1，但增益约 0.005–0.008 HOTA，且仍不能弥补与零外观 IoU 臂的差距。

**解释边界**：`e02-no-appearance-iou` 的优势是观测事实，不是已证明的因果机制；它可能与 COCO 检测器域偏移下外观特征噪声、heuristic 关联阈值、或 IoU 关联的保守匹配有关。本阶段没有做新的消融来分离这些原因。

---

## B. G1 根因诊断：观测天花板

### B.1 BDD DET 官方 AP（E07，dev-only 100 帧）

E07 在 100 个 development keyframes 上以官方 pycocotools 评估（`official_pycocotools_used=true`，`FILTERED_CACHE_NOT_STANDARD_AP=false`）；共 1,840 个 GT 框，其中 car 1,051、pedestrian 128、traffic sign 338、traffic light 243。**这是 dev 子集，不是完整 BDD val，不能与公开 leaderboard 数字直接比较。**

| 指标 | 数值 |
|---|---:|
| overall AP50 | 0.1967 |
| overall mAP50-95 | 0.1209 |
| AP small / medium / large | 0.0121 / 0.1251 / 0.4263 |
| AR100 | 0.2004 |
| pedestrian AP50 (128 GT) | 0.4195 |
| car AP50 (1,051 GT) | 0.4894 |
| rider AP50 (8 GT) | 0.0000 |
| truck AP50 (41 GT) | 0.2273 |
| bus AP50 (22 GT) | 0.3006 |
| traffic light AP50 (243 GT) | 0.1167 |
| traffic sign AP50 (338 GT) | 0.0000 |

E07 三个任务（`E07_0_prepare_det_dev_subset`、`E07A_det_raw_cache`、`E07B_det_standard_ap`）最终均为 `SCIENTIFIC_PASS`，attempts=1；最初 3 次 `INSUFFICIENT_VERIFIED_DET_DEV_COVERAGE` 的失败回执保留在 `watchdog/failure_diagnostics/`。根因是 `det_val.json` 使用了旧版 `video -> frames[].objects` 结构；已规范化为 `name/videoName/labels` 并记录新旧 SHA（见 `audits/det_val_format_normalization.json`）。该规范化只改标签容器格式，不改 GT 内容。

### B.2 Oracle 诊断（官方 TrackEval，同一 development split）

| 诊断臂 | 含义 | HUMAN HOTA | AssA | DetA | IDF1 | IDSW | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A_real_det_real_tracker | 真实检测 + 真实跟踪 | 0.1037 | 0.0790 | 0.1425 | 0.0838 | 2,841 | 886 | 20,692 |
| B_gt_boxes_real_tracker | GT 框 + 真实跟踪 | 0.3243 | 0.1287 | 0.8235 | 0.2233 | 15,919 | 26 | 26 |
| C1_real_det_oracle_id_keep_fp | 真实检测 + oracle ID，保留 FP | 0.2510 | 0.4654 | 0.1365 | 0.2858 | 0 | 392 | 21,204 |
| C2_real_det_oracle_id_drop_fp | 真实检测 + oracle ID，丢弃 FP | 0.2524 | 0.4702 | 0.1366 | 0.2894 | 0 | 14 | 21,204 |

**G1 path_b 的关键量**：C1 − A = 0.25095 − 0.10368 = **0.14727 HOTA**，远高于门禁阈值 0.040。

**G1 path_a**：human detector recall = 0.4041，低于阈值 0.55；pedestrian AP50 = 0.4195，高于阈值 0.40。`require_both_present=true`，因此 path_a 失败（失败在 recall）。G1 最终 PASS 是由 path_b 支撑的。

### B.3 道路事件失败归因（E08，`e02-full-heuristic`，100 序列）

| 归因 | 计数 |
|---|---:|
| detector miss | 18,492 |
| association failure | 12,540 |
| reappearance wrong ID | 3,239 |
| track localization failure | 54 |
| first-visible episodes | 3,881 |
| 0 帧内确认 | 1,701（43.8%） |

### B.4 G1 能证明与不能证明什么

- **能证明**：在该 dev split 上，检测器对 HUMAN 的召回只有约 40%，YOLO11n COCO 的 pedestrian AP50 0.42、small AP 0.012，检测端是主要瓶颈之一；同时，把关联替换为 oracle ID（C1）可带来 0.147 HOTA 的巨大提升，说明关联端仍有显著 headroom。
- **不能证明**：A 不是 E02 的最强臂，而是诊断配置（heuristic、`max_features=0`、`min_conf=0.45`）；C1−A 不能直接解释为“部署系统可再涨 0.147”。B 显示即使 GT 框输入，AssA 仍只有 0.129、IDSW 15,919，说明关联质量本身也差，但该诊断同样不等价于 E02 的最佳配置。
- E07 的 100 帧 dev 子集 car 占 57%，不能外推为完整 BDD DET 能力。

---

## C. G2 Attention 对照：校准恢复了分数尺度，但没有超过 heuristic

6 个严格配对（同预算、同序列、同检测缓存）的 raw→corrected 结果。Δ 为 TrackEval aggregate delta；CI 为 2,000 次 sequence-equal-weight paired bootstrap（seed 19）的 95% 区间。

| 对照对 | raw HOTA | corrected HOTA | ΔHOTA (agg) | ΔHOTA CI95 | ΔAssA (agg) | ΔAssA CI95 | ΔIDF1 (agg) | ΔIDF1 CI95 |
|---|---:|---:|---:|---|---:|---|---:|---|
| D1 BCE / full | 0.1677 | 0.1820 | 0.01430 | 0.00520..0.01144 | 0.03369 | 0.01048..0.02318 | 0.02047 | 0.00854..0.01875 |
| D1 BCE / selective | 0.1252 | 0.1798 | 0.05452 | 0.01892..0.03850 | 0.10881 | 0.03385..0.07049 | 0.06908 | 0.02948..0.05923 |
| D1 rank / full | 0.1598 | 0.1768 | 0.01704 | 0.00490..0.01142 | 0.03734 | 0.00858..0.02037 | 0.02159 | 0.00729..0.01788 |
| D1 rank / selective | 0.1242 | 0.1586 | 0.03441 | 0.01051..0.02506 | 0.06336 | 0.01765..0.03911 | 0.03994 | 0.01550..0.03806 |
| V2 window / full | 0.1657 | 0.1832 | 0.01746 | 0.00375..0.01013 | 0.04023 | 0.00701..0.01636 | 0.02456 | 0.00661..0.01790 |
| V2 window / selective | 0.1673 | 0.1843 | 0.01702 | 0.00321..0.00949 | 0.03978 | 0.00596..0.01579 | 0.02395 | 0.00456..0.01552 |

- 6/6 对的 ΔHOTA 与 ΔAssA 均为正，且 HOTA/AssA 的 CI95 low 均 > 0；guardrails 全部通过（DetA、FP、TP、FN、VEH HOTA、det-weighted HOTA 均未越界）。G2 子claim `calibration_improves_attention_over_raw = true`。
- 但 `calibrated_attention_beats_heuristic = false`，`calibrated_arms_beating_heuristic = []`。最佳 corrected 臂 `e04-v2-window-selective-corrected` HOTA 0.18432，与 `e02-full-heuristic` 的 0.18430 实质相同（差 0.00001），不构成显著优势；多数 corrected 臂仍低于 heuristic。
- 结论：prior calibration 修复了 learned matcher 的严重分数尺度错位（raw AssA 可低至 0.1025），但 learned attention 没有提供超越手工 heuristic 的关联质量。G2 PASS 只支持“校准有效”，不支持“attention 优于 heuristic”。

---

## D. G3 失败根因：selective temporal 未进入因果在线前沿

目标臂 `e04-v2-window-selective-corrected`，full 参照 `e02-full-heuristic`，no-appearance 参照 `e02-no-appearance-heuristic`。

| 门禁条件 | 阈值 | 实测 | 判定 |
|---|---:|---:|---|
| crop ratio vs full | ≤ 0.65 | 27,432 / 63,515 = 0.4319 | PASS |
| missing-query pairs | ≥ 200 | 35,866 | PASS |
| missing-with-history pairs | ≥ 100 | 35,821 | PASS |
| 必需切片齐全 | 4 类 | present+history 20,102；present w/o history 615；missing+history 35,821；missing w/o history 45 | PASS |
| bootstrap CI95 low vs no-appearance | > 0 | 0.001143 | PASS |
| quality guardrails | 全部通过 | violations = [] | PASS |
| **on causal online frontier** | **true** | **false** | **FAIL** |

目标臂指标：HOTA 0.18432、AssA 0.22391、DetA 0.15379、IDF1 0.18021、IDSW 1,651、FP 698、FN 20,429、27,432 crops。相对 no-appearance-heuristic 的 aggregate Δ：HOTA +0.01303、AssA +0.03007、IDF1 +0.01576、det-weighted HOTA +0.00800；HOTA CI95 low 0.001143 > 0。

**失败的唯一原因是 `on_causal_online_frontier=false`**：在冻结的三目标（HOTA_HUMAN、HOTA_VEHICLE、encoded_crops）Pareto 定义下，`e04-v2-window-selective-corrected` 被 `e02-no-appearance-iou` 单独支配（0 crops、HOTA 0.1917、VEH 0.3496）。它不是被预算或置信区间否定的；crop ratio、支持量、CI、guardrails 全部通过。

**科学含义**：selective temporal 在“相对 no-appearance heuristic”的意义上确有增益，但在“相对最强零外观 IoU 臂”的资源-质量前沿上没有位置。G3 FAIL 不是实现错误，也不是支持量不足；它否定了在该设计下把 selective temporal 作为 Phase 1 资源调度核心贡献的资格。不能据此推断 temporal 信号在所有配置下无价值，但当前证据不足以支持其部署价值。

---

## E. G4 外观特征价值：子claim 为真，但因缺少 equal-count random 而 INCONCLUSIVE

| 子claim | 阈值/要求 | 实测 | 状态 |
|---|---|---|---|
| appearance_has_value | full − no-appearance-heuristic HOTA ≥ 0.010 | +0.01302 (HUMAN)；det-weighted +0.00803 | true |
| causal_selective_has_resource_efficiency | crop ratio ≤ 0.60 且 ≥ 0.90 full gain | 0.4319；selective 增益约等于 full gain | true |
| selective_beats_evaluated_equal_count_random | 必须有已评估的 equal-count random 对照 | 缺失；`fixed-count4-random` 被门禁明确禁止作为 equal-count 证明 | **UNPROVEN / INCONCLUSIVE** |
| zero_appearance_verified | true | true | true |

`efficient_winners`：`e02-cap12-uncertainty`、`e02-cap6-uncertainty`、`e02-no-appearance-iou`、`e02-selective-ambiguity-heuristic`、`e02-uncertainty-heuristic`。

**关键混杂（必须与 G4 结论一起读）**：G4 的 no-appearance 参照被冻结为较弱的 `e02-no-appearance-heuristic`（HOTA 0.1713），而不是全表最强的零外观臂 `e02-no-appearance-iou`（HOTA 0.1917）。因此“appearance has value”只在“相对 heuristic 关联”的意义上成立；相对最强零外观基线，所有使用外观的臂都更低。G4 的 PASS 子claim不能改写为“外观特征总体有价值”。

`fixed-count4-random` 确实有 50,812 crops / HOTA 0.1798 的实测结果，但门禁禁止把它当作 equal-count random 证据；因此不能补写该子claim。G4 最终 INCONCLUSIVE 是证据缺失，不是负面结果。

---

## F. G5 运动恢复：G5A 通过，G5B 缺证据，整体 INCONCLUSIVE

### F.1 G5A 配对结果（motion recovery vs 同预算 Kalman 控制）

| 对照 | HOTA raw→treat | AssA raw→treat | ΔAssA (agg) / CI95 | IDF1 raw→treat | ΔIDF1 (agg) / CI95 | IDSW raw→treat | FP raw→treat | VEH HOTA raw→treat |
|---|---|---|---|---|---|---|---|---|
| ambiguity | 0.1842→0.1894 | 0.2233→0.2368 | 0.01350 / 0.00207..0.00904 | 0.1809→0.1871 | 0.00625 / 0.00133..0.00536 | 1,732→1,687 | 702→715 | 0.3427→0.3436 |
| uncertainty | 0.1839→0.1902 | 0.2222→0.2384 | 0.01615 / 0.00169..0.01184 | 0.1799→0.1880 | 0.00817 / -0.00052..0.00667 | 1,747→1,684 | 702→718 | 0.3424→0.3433 |

| 对照 | aux candidates generated | aux matched committed | FP 相对增加 | VEH HOTA 变化 | guardrails |
|---|---:|---:|---:|---:|---|
| ambiguity | 9,838 | 612 | +13/702 = +1.85% | +0.00093 | PASS |
| uncertainty | 9,697 | 791 | +16/702 = +2.28% | +0.00094 | PASS |

（`aux_candidates_generated` / `aux_matched_committed` 为各臂自己的 runtime 计数；full-motion 臂为 9,637 / 840。）

- G5A 阈值：aux generated ≥ 50、matched committed ≥ 20、AssA 或 IDF1 至少一个有正 CI、FP 相对增加 ≤ 3%、VEH HOTA 下降 ≤ 0.003、TP/FN/DetA 约束、false-revival guard。两对全部通过。
- AssA 增益 +0.0135 / +0.0162，CI95 low 分别为 0.00207 / 0.00169；IDF1 增益 +0.00625 / +0.00817。uncertainty 对的 IDF1 CI low 为 −0.00052（跨零），但 AssA CI low > 0，满足“任一指标正 CI”的条件。
- 机理解释：motion recovery 主要通过恢复断轨、减少 IDSW（−45 / −63）提高 AssA，代价是少量 FP；增益稳定但幅度小。

### F.2 G5B 与总体

G5B（held-out conditional motion calibration，nominal level 0.9、coverage 提升、ellipse area ratio ≤ 1.25）没有被 Phase 0B 验证为可用证据：`coverage_improved=null`、`mean_ellipse_area_ratio=null`，裁决 `INCONCLUSIVE`，理由为 “Missing verified held-out conditional motion calibration audit”。G5 要求 G5A 与 G5B 同时通过，因此总体 `INCONCLUSIVE`，不能宣称 probabilistic motion 已完整支持。

**注意**：`e05-full-motion-recovery`（HOTA 0.1894、63,515 crops）与 `e05-uncertainty-motion-recovery`（0.1902、31,464 crops）接近；全量外观并未带来额外收益，进一步说明外观开销的边际价值很低。

---

## G. 当前最强合法实验臂与 Phase 1 判断

### G.1 最强臂

| 类别 | 实验臂 | HUMAN HOTA | AssA | IDF1 | IDSW | FP | FN | VEH HOTA | det-wtd HOTA | crops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 总体最强 / 零外观 | `e02-no-appearance-iou` | **0.1917** | **0.2440** | **0.1889** | **1,529** | 665 | 20,456 | **0.3496** | **0.3341** | **0** |
| 最强使用外观 | `e05-uncertainty-motion-recovery` | 0.1902 | 0.2384 | 0.1880 | 1,684 | 718 | 20,434 | 0.3433 | 0.3282 | 31,464 |
| 最强低预算外观 | `e02-cap2-uncertainty` | 0.1792 | 0.2114 | 0.1753 | 1,773 | 699 | 20,430 | 0.3419 | 0.3262 | 20,315 |
| 最强 selective temporal | `e04-v2-window-selective-corrected` | 0.1843 | 0.2239 | 0.1802 | 1,651 | 698 | 20,429 | — | — | 27,432 |

### G.2 Pareto 与门禁含义

- 冻结 Pareto 前沿（HOTA_HUMAN ↑、HOTA_VEHICLE ↑、encoded_crops ↓）只有 `e02-no-appearance-iou` 一个点；E08 的 `frontier_causal_online` 与该导出一致。
- Phase 1 决策 `OPTION_C_PARTIAL_SUPPORT`；独立标志：`CALIBRATED_ASSOCIATION_SUPPORTED=true`、`MOTION_RECOVERY_SUPPORTED=true`，而 `SELECTIVE_TEMPORAL_SUPPORTED=false`、`RESOURCE_SCHEDULING_SUPPORTED=false`、`CONDITIONAL_MOTION_SUPPORTED=false`、`ROAD_SEMANTICS_SCHEMA_CONFIRMED_NON_BLOCKING=false`、`DETECTOR_REMEDIATION_REQUIRED=false`。
- `DETECTOR_REMEDIATION_REQUIRED=false` 是因为 G1 由 path_b 通过，不代表检测器足够强；E07 的 pedestrian AP50 0.42、AR100 0.20、small AP 0.012 与 G1 path_a recall 0.404 都表明检测端仍是主要瓶颈。
- **不得把本导出解释为 Phase 1 授权**：E08 明确 `advisory_only_not_phase1_training_authorization=true`；本轮也未修改门禁、未补跑 final、未开发新算法。

---

## 证据与缺失清单

**本导出的直接证据**
- `exports/ARMS_28.csv` / `ARMS_28.json` / `BEST_ARMS.json` / `PARETO_RESOURCE_QUALITY.json`
- `audits/e08_scientific_adjudication.json`（含 G1–G6、paired statistics、road event diagnostics、Pareto）
- `audits/e07_bdd_det_ap.json`
- `e06_oracle/*.mot.json` 与 `oracle_summary.json`
- `arms/<arm>/results.json`、`*.mot.json`、`*.tracks.runtime.json`、`*.config.json`
- `watchdog/watchdog_state.json`、`watchdog/failure_diagnostics/`（原始失败回执）
- `configs/`（bound config、门禁、矩阵、overrides）
- `phase0b_run_summary.json`、`HANDOFF_MANIFEST.json`、`checksums.sha256`

**明确缺失 / 未评估**
- equal-count random closed-loop 评估：缺失（G4 因此 INCONCLUSIVE）
- G5B held-out conditional motion calibration：缺失（G5 因此 INCONCLUSIVE）
- paced 5 Hz / 150 ms A6000 deadline service：Phase 0B 明确 deferred，未测
- 完整 BDD DET val AP：只做了 100 帧 strict dev 子集
- KITTI / 外部有效性：Phase 2 deferred
- FP/FN 之外的 TrackEval per-alpha 原始数组未导出为独立文件；HOTA/AssA/DetA/IDF1 为官方聚合值

**不可上传资产**：模型权重、完整数据集、缓存、tracks JSONL、逐帧事件、sidecar NPZ、视频、凭证均留在服务器；本 Git 交接只含小型 JSON/CSV/Markdown 证据。
