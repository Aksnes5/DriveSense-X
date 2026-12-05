# Phase 0B 开发集的探索性复核

离线读取紧凑包的九份官方逐序列 TrackEval 工件，复算七对 HUMAN 和 VEHICLE 对照，配对均保留全部 100 条开发序列。Bootstrap 用 2000 次与种子 19。全集 TrackEval 差值与序列等权区间是两个估计量。以下均为开发证据，原始裁决保留。 [逐序列差及原文件摘要](HISTORICAL_PAIRED_EVIDENCE.json)

| 处理 vs 对照 | HUMAN 官方 HOTA Δ | HUMAN 序列胜／平／负 | VEHICLE 官方 HOTA Δ | VEHICLE 胜／平／负 |
| --- | ---: | ---: | ---: | ---: |
| 零外观 IoU vs 零外观 heuristic | +0.020371 | 31／59／10 | +0.014219 | 86／4／10 |
| 全外观 heuristic vs 零外观 IoU | −0.007354 | 15／59／26 | −0.006411 | 23／3／74 |
| uncertainty motion recovery vs 零外观 IoU | −0.001422 | 18／58／24 | −0.006304 | 31／1／68 |
| ambiguity motion recovery vs 零外观 IoU | −0.002280 | 17／58／25 | −0.006015 | 26／2／72 |
| BCE full 校准后 vs 校准前 | +0.014296 | 38／62／0 | +0.006890 | 86／6／8 |
| BCE full 校准后 vs 零外观 IoU | −0.009672 | 16／54／30 | −0.007079 | 27／2／71 |
| E04 selective corrected vs 零外观 IoU | −0.007340 | 18／58／24 | −0.006434 | 26／2／72 |

IoU 相对弱 heuristic 的 HUMAN 改善集中度较高。前五条贡献人类所有正差的 60.6%，但逐一删掉任一条的等权均值仍为正，范围为 +0.00848 至 +0.01148，原序列等权 95% 区间为 [+0.00498, +0.01925]。车辆收益分布更广，前五只占正差 21.2%，区间 [+0.01131, +0.01768]。IoU 的优势主要表现在 AssA。HUMAN AssA 增加 0.05016、DetA 减少 0.00128，VEHICLE 对应增加 0.04407、减少 0.00324，IDSW 分别减少 263 和 2227。HUMAN HOTA 差与序列 HUMAN 真值量的 Spearman ρ 为 +0.304。它提示观察分母的作用，无法证明场景因果。

历史 E05 motion 的两个臂均有局部胜出，但不同检测后策略、外观和关联条件同时变化。紧凑包缺少对应 Kalman 控制逐序列工件，无法判定收益集中在哪类序列，也无法离线完整复核历史 G5A。与 IoU 同集横比只提供性能参照。校准后的 BCE 在 16 条 HUMAN 和 27 条 VEHICLE 序列高于 IoU，正例可用于开发错误剖析，仍缺对应道路属性和原始错误轨迹去解释局部原因。校准对未校准的结果在原问题上有支持。

历史因果 Pareto 唯一前沿仍是零外观 IoU，HUMAN HOTA 0.191658、VEHICLE HOTA 0.349627、编码框 0。全外观 BCE 校准改善与 E04 工作量下降均保留为条件性证据。crop 只代表编码工作量。原始轨迹、私有缓存、其它七组严格逐序列控制及实时计时继续按相应历史缺档展示，重解析不触发重跑。

复现入口为 `python scripts/phase0b/v24_history.py --handoff research_handoff/v2_1_phase0b_20261204 --output <新文件>`。
