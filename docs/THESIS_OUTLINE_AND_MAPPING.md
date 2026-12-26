# DriveSense-X — 毕业论文架构与代码/实验资产全映射手册

本手册用于将 **DriveSense-X** 的源码、真实 RTX A6000 实验结果、交通流与车路协同模块以及本地交互可视化系统，无缝映射为一篇结构完整、理论与工程并重的 **计算机科学与技术本科毕业设计（论文）**，同时保持对外 MSc 申请与科研技术报告的完全通用性。

---

## 一、推荐毕业论文题目（中英文通用）

- **中文题目**：*面向资源受限道路场景的不确定性驱动多目标追踪与交通感知系统设计与实现*
- **English Title**: *Uncertainty-Driven Resource-Constrained Road Multi-Object Tracking and Cooperative Traffic Perception System*

---

## 二、逐章结构与仓库资产精确映射

| 论文章节 | 核心内容与论点 | 对应源码 / 测试 | 对应实验数据与论文图表 |
| :--- | :--- | :--- | :--- |
| **第 1 章 绪论** | • 城市道路感知中的算力–精度–实时性矛盾；<br>• 单车视角遮挡与下游交通状态估计的脱节；<br>• 论文主要贡献与全文章节安排。 | [README.md](../README.md)<br>[docs/ARCHITECTURE.md](ARCHITECTURE.md) | 系统总架构图（5 层解耦：数据/检测 → 校准与运动 → 按需追踪与实时调度 → 交通流与车路协同 → 交互演示台） |
| **第 2 章 相关工作与理论基础** | • 目标检测与领域适配（YOLO11 / RT-DETR）；<br>• 多目标追踪（ByteTrack / OC-SORT / BoT-SORT）与外观重识别（DINOv2）；<br>• 类别不平衡加权 BCE 的概率偏移；<br>• 宏观交通流理论（Edie 定义、基本图、LWR 激波）与车路协同融合（协方差交集）。 | [drivesense/baselines/native.py](../drivesense/baselines/native.py)<br>[drivesense/learning/calibration.py](../drivesense/learning/calibration.py)<br>[drivesense/smart_transport/](../drivesense/smart_transport/) | 三大主流基线算法对比表 + 核心公式推导（$\ell_{\text{cal}} = \ell_{\text{raw}} - \log w_+$、Edie $(q,k,v_s)$、CI 融合） |
| **第 3 章 道路检测器上限分析与解析先验校准** | • 严格 `train / dev / final` 分区防泄漏治理；<br>• BDD100K 领域微调消除 `rider` 漏检与小目标瓶颈（AP50 `+24.48 pp`）与弱检测器下“外观退化相变”实证；<br>• 零重训加权 BCE 解析先验偏移校正（`G2` 6/6 严格 A/B 对全通过）。 | [drivesense/detectors.py](../drivesense/detectors.py)<br>[drivesense/v2/det_eval.py](../drivesense/v2/det_eval.py)<br>[drivesense/learning/calibration.py](../drivesense/learning/calibration.py)<br>[tests/test_calibration.py](../tests/) | [fig1_detector_phase_transition.png](paper/figures/fig1_detector_phase_transition.png)<br>[fig3_calibration_and_motion.png](paper/figures/fig3_calibration_and_motion.png)<br>[calibration_ablation.tex](paper/tables/calibration_ablation.tex) |
| **第 4 章 不确定性驱动的按需特征调度与条件运动恢复** | • 融合几何歧义、运动不确定性与记忆时效的因果优先级调度；<br>• 因果分数累加器等比例随机对照（`random_rate`），构建公平的精度–算力 Pareto 前沿；<br>• `age × scale` 条件共形运动校准（90% 椭圆覆盖率 `64.3% → 89.9%`，遮挡切片 `36.7% → 81.7%`）；<br>• 紧实时截止时间（`25 / 33.3 / 50 ms`）下的实机延迟分析。 | [drivesense/tracking/scheduling.py](../drivesense/tracking/scheduling.py)<br>[drivesense/v2/motion.py](../drivesense/v2/motion.py)<br>[drivesense/v2/binding.py](../drivesense/v2/binding.py)<br>[scripts/v3_showcase/run_a6000_suite.py](../scripts/v3_showcase/run_a6000_suite.py) | [fig2_pareto_frontier.png](paper/figures/fig2_pareto_frontier.png)<br>[fig4_tight_deadline_realtime.png](paper/figures/fig4_tight_deadline_realtime.png)<br>[main_benchmark.tex](paper/tables/main_benchmark.tex) |
| **第 5 章 下游交通流状态估计与带宽受限车路协同感知** | • 图像脚点到道路物理平面投影 + Edie 宏观状态估计与 Wardrop 检验；<br>• 感知失败（漏检、紧预算丢帧、IDSW）向宏观密度/流量与计数膨胀的误差传播；<br>• 信号交叉口 IDM 跟驰 + 公交遮挡锥体光线投射 + 延迟补偿协方差交集（400ms RMSE `-75.6%`）；<br>• 5-seed 配对随机对照（CRN）带宽 Pareto（`2 KB/s` 下盲区 VRU 召回 `91.4%` vs 等带宽随机 `50.8%` vs 单车 `0.0%`；`1 KB/s` 下 `91.4%` vs `23.4%`）。 | [drivesense/smart_transport/traffic_flow.py](../drivesense/smart_transport/traffic_flow.py)<br>[drivesense/smart_transport/v2i_coop.py](../drivesense/smart_transport/v2i_coop.py)<br>[drivesense/smart_transport/safety_surrogates.py](../drivesense/smart_transport/safety_surrogates.py)<br>[scripts/smart_transport/run_smtr_benchmark.py](../scripts/smart_transport/run_smtr_benchmark.py) | [fig_smtr1_fundamental_diagram_and_bias.png](smart_transport/figures/fig_smtr1_fundamental_diagram_and_bias.png)<br>[fig_smtr2_v2i_bandwidth_pareto.png](smart_transport/figures/fig_smtr2_v2i_bandwidth_pareto.png)<br>[fig_smtr3_channel_latency_and_safety.png](smart_transport/figures/fig_smtr3_channel_latency_and_safety.png)<br>[fig_smtr4_spacetime_shockwave.png](smart_transport/figures/fig_smtr4_spacetime_shockwave.png) |
| **第 6 章 系统架构设计、工程测试与交互演示平台** | • 模块化软件架构与零侵入协议设计；<br>• 700+ 自动化单元测试、SHA-256 工件锁定与官方 TrackEval / `pycocotools` 回归验证；<br>• 零外部依赖本地 Web 交互控制台（4 大功能页：实时 V2I 仿真调参、BDD100K 基准探索与校准曲线、高清图库、本地 `.tracks.jsonl` 交通流诊断）与三栏视频/GIF 渲染器。 | [drivesense/dashboard/server.py](../drivesense/dashboard/server.py)<br>[drivesense/dashboard/ui.html](../drivesense/dashboard/ui.html)<br>[scripts/run_dashboard.py](../scripts/run_dashboard.py)<br>[scripts/v3_showcase/render_showcase_demo.py](../scripts/v3_showcase/render_showcase_demo.py) | 控制台现场截图 / 30 秒对比 GIF / `pytest` 完整测试回执 |
| **第 7 章 总结与展望** | • 核心结论与负结果透明总结（弱检测器下外观失效、道路分割头低边界 F1）；<br>• 未来工作：真实多视角车路协同数据集（DAIR-V2X / V2X-Seq）、多模态 LiDAR–Camera 融合与城市路网级协同调度。 | [docs/paper/drivesense_x_v3_paper.tex](paper/drivesense_x_v3_paper.tex) | 完整可编译英文技术报告源码 |

---

## 三、毕业答辩现场演示流程（5 分钟标准版）

1. **一键启动本地交互台**（答辩前 1 分钟执行，完全离线不依赖外网）：
   ```bash
   python scripts/run_dashboard.py --port 8765 --open
   ```
2. **第 1–2 分钟（Tab 2：真实 BDD100K 基准 & 先验校准）**：展示 28 组 A6000 真实实验数据，拖动 `pos_weight` 滑块现场演示加权 BCE 如何把匹配概率压到匈牙利阈值以下，以及零重训解析校正如何挽回 6/6 组模型。
3. **第 3–4 分钟（Tab 1：实时信号交叉口 V2I 仿真）**：播放公交遮挡与行人横穿动画，把带宽从 `8 KB/s` 拉到 `2 KB/s`、把延迟从 `50 ms` 拉到 `300 ms` 并切换 `CI 补偿 ON/OFF`，让评委亲眼看到后端实时重算出的指标差异。
4. **第 5 分钟（Tab 3 & Tab 4：高清论文图与真实轨迹分析）**：切到时空激波图与检测相变图收尾，展示 `pytest` 全量通过记录证明软件工程质量。
