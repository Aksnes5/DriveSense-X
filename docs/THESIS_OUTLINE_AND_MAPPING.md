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
| **第 4 章 不确定性驱动的按需特征调度、闭环截止时间控制与概率轨迹预测** | • 融合几何歧义、运动不确定性与记忆时效的因果优先级调度 + 因果分数累加器 `random_rate` 公平对照；<br>• 在线 **VFF-RLS + PI 闭环实时截止时间控制器**（直接接入 `runtime.py`，在 `+10.5 ms` 热漂移下 `4` 帧内重收敛，准点率 `99.0%`，`p95 = 31.8 ms < 33.3 ms`）；<br>• `age × scale` 条件共形运动校准（90% 椭圆覆盖率 `64.3% → 89.9%`）与 **3 模态 IMM 贝叶斯轨迹预测 + Split-Conformal 校准 + 碰撞概率 $P_{\text{coll}}$**（ADE `2.30 m` vs CV `2.74 m`，NLL `3.63` vs `15.05`，90% 覆盖率 `87.8%` vs `35.1%`）。 | [drivesense/tracking/scheduling.py](../drivesense/tracking/scheduling.py)<br>[drivesense/tracking/deadline_controller.py](../drivesense/tracking/deadline_controller.py)<br>[drivesense/forecasting_prob.py](../drivesense/forecasting_prob.py)<br>[drivesense/v2/motion.py](../drivesense/v2/motion.py) | [fig2_pareto_frontier.png](paper/figures/fig2_pareto_frontier.png)<br>[fig4_tight_deadline_realtime.png](paper/figures/fig4_tight_deadline_realtime.png)<br>[fig6_imm_probabilistic_forecasting.png](paper/figures/fig6_imm_probabilistic_forecasting.png)<br>[fig7_adaptive_deadline_controller.png](paper/figures/fig7_adaptive_deadline_controller.png) |
| **第 5 章 零真值车路协同追踪、在线外参自标定与感知驱动信号控制** | • **RANSAC + Hartley-DLT 单应性标定**与射影商雅可比协方差传播；<br>• **零真值多传感器协同追踪（`CooperativeFusionTracker`）**：异构独立局部 ID 空间 + 匈牙利 Mahalanobis/ReID 关联 + 协方差交集 + 两阶段带宽分配（`2 KB/s` 下 MOTA `0.950`、遮挡 VRU 召回 `91.4%`）；**多 RSU 走廊切换**总 IDSW 下降 `90.3%`（`26.8 → 2.6`）；<br>• **在线外观引导 SE(2) 外参自标定（RANSAC + Huber-IRLS Kabsch）**：无真值恢复 `(+1.25 m, -0.90 m, +3.5°)` 杆体漂移（MOTA `-0.304 → 0.989`，偏航残差 `0.11°`）；<br>• **距离感知 2D 地面卡尔曼滤波 + 虚拟线圈/5 类异常监测 + 感知驱动 Max-Pressure 安全信控**（Edie 流量偏差降 `8.2×`，VRU 清空冲突降 `65.7%` 且车均延误较定时降 `14.9%`）。 | [drivesense/cooperation/](../drivesense/cooperation/)<br>[drivesense/analytics/](../drivesense/analytics/)<br>[drivesense/smart_transport/signal_control.py](../drivesense/smart_transport/signal_control.py)<br>[drivesense/smart_transport/traffic_flow.py](../drivesense/smart_transport/traffic_flow.py)<br>[scripts/run_full_system_benchmarks.py](../scripts/run_full_system_benchmarks.py) | [fig5_zero_oracle_cooperative_mot.png](paper/figures/fig5_zero_oracle_cooperative_mot.png)<br>[fig8_end_to_end_tracker_to_its.png](paper/figures/fig8_end_to_end_tracker_to_its.png)<br>[fig9_self_calibration_and_signal_control.png](paper/figures/fig9_self_calibration_and_signal_control.png)<br>[fig_smtr1..4](smart_transport/figures/) |
| **第 6 章 系统架构设计、工程测试与 5 页交互工程工作台** | • 模块化生产级 CLI（`analyze-traffic`、`calibrate-homography`、`benchmark-system`、`render-bev-gif`、`dashboard`）；<br>• 720+ 自动化单元/数值不变性/HTTP 集成测试、SHA-256 工件锁定与官方 TrackEval / `pycocotools` 回归；<br>• 零外部依赖本地 Web 5 页工程工作台（零真值 V2I 融合与自标定、VFF-RLS+PI 与自适应信控实验台、IMM 轨迹与碰撞风险实验台、BDD100K 与 5 追踪器对比台、真实 `.tracks.jsonl` 交通智能诊断与高清图/动图库）+ 零 OpenCV 动图渲染器。 | [drivesense/__main__.py](../drivesense/__main__.py)<br>[drivesense/dashboard/server.py](../drivesense/dashboard/server.py)<br>[drivesense/dashboard/ui.html](../drivesense/dashboard/ui.html)<br>[drivesense/analytics/visualizer.py](../drivesense/analytics/visualizer.py) | [demo_zero_oracle_v2i_fusion.gif](paper/figures/demo_zero_oracle_v2i_fusion.gif)<br>[demo_corridor_bev_diagnostics.gif](paper/figures/demo_corridor_bev_diagnostics.gif)<br>`pytest` 全量通过回执 |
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
