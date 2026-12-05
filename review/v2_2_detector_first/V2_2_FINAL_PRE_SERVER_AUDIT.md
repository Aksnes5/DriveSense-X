# DriveSense-X V2.2 正式实验前独立终审

本轮以 GitHub 审查提交 `70522c68c6e7ec935cf3b8a0188bd9b25ead78ad` 为基线。正式矩阵固定为同一 YOLO11n 权重和零外观 IoU，唯一科学自变量为 640/960 输入分辨率。冻结 100 条 MOT 开发序列、20,030 张 MOT 图像和 100 张 DET 开发关键帧。历史 E08、原交接证据、门禁和最终留出集继续封存。

## 核实的缺陷与定向修复

| 发现 | 最小复现与验证 | 修复位置 |
| --- | --- | --- |
| HUMAN FP 容许增幅公式遗漏基准值。原公式将 A1 上限设为 A0 FP 的 5% | A0 为 20、A1 为 21，其余条件通过。旧式比较 21 ≤ 1，纠正后比较 21 ≤ 21。A0 为 0 时，A1 也须为 0 | [V2.2 科学筛选](../../scripts/phase0b/v22_evidence.py#L176) |
| 旧汇总只按 task ID、代码和输出摘要接受工件，可接受绑定不同的旧回执或漏验被替换的 DET 缓存 | 篡改真实运行的 argv，追加缓存字节或交换两臂 AP。当前执行重新核对任务 fingerprint、argv、实际输入、依赖回执和输出摘要，三种情形均为 `INCONCLUSIVE` | [Watchdog 回执](../../scripts/phase0b/watchdog.py#L344) · [V2.2 汇总](../../scripts/phase0b/prepare_v2_2_detector_first.py#L295) |
| 旧综合可接受两臂共同偏离首次绑定的数据。DET 评价也会跳过没有同名预测的 GT，重名预测会覆盖旧条目 | 同名 JPEG 替换为其他像素；序列、帧数相同仍拒绝。V2.2 在 DET 生产入口要求完整键集合与固定开发角色，并核对原始文件 SHA 和解码后帧的顺序摘要 | [绑定与解码摘要](../../scripts/phase0b/prepare_v2_2_detector_first.py#L85) · [DET 严格范围](../../drivesense/v2/det_eval.py#L279) |
| 普通 acceptance 对 MOT 主要检查摘要存在和零外观计数，对 DET AP 允许代理结果通过 | 一组真实官方单类 AP 输入只移除行人 GT，pycocotools 行人 AP 为缺失，单类任务失败，整体 DET 和 MOT 继续完成。重复 GT 身份产生真实 TrackEval 失败，DET 独立完成 | [MOT、缓存及 AP 契约](../../scripts/phase0b/v22_evidence.py#L80) |
| 旧配对即使缺少有效 HUMAN 支持也可进入筛选，且 JSON 重复序列键会静默覆盖 | 重复序列、缺序列、NaN、Infinity、零支持及 GT 分母变化均不能触发通过或保留 A0。真实零值、可信完整负结果和相对 FP 边界分别有回归 | [配对与筛选](../../scripts/phase0b/v22_evidence.py#L176) |
| 旧服务器指令在前台运行 Watchdog，并在非零退出时由 `set -e` 跳过交接 | 新 worker 分别记录预检、运行、科学和交接状态。缺 smoke 的实际 worker 生成受阻交接且不创建 Watchdog；MOT 失败仍可综合并打包。复用原持久化 launcher | [启动脚本](../../scripts/phase0b/launch_phase0b_linux.sh#L12) · [V2.2 worker](../../scripts/phase0b/v22_server.py#L82) |

## 实际接口与统计范围

- 真实研究矩阵经正式 binder、CLI 解析及 DAG，分别调用 `drivesense run-experiments`、`drivesense cache-detections` 和官方 DET 评分。独立合成彩排仅替换 YOLO 模型库和设备选择。实际使用可解码 JPEG、生产适配器、零外观 AdaptiveTracker、轨迹 JSONL、固定 TrackEval、pycocotools、子进程 Watchdog、验收器、回执、综合和打包。明细见 [彩排回执](V2_2_END_TO_END_REHEARSAL_RECEIPTS.json)。
- MOT 输出明确使用 v2 评价及摘要 schema。TrackEval 全集有类别宏平均及按检测量加权汇总，每个序列保留 HUMAN、VEHICLE、BIKE 和两类全集聚合所需的统计字段，包括 TP、FP、FN、IDSW 和 GT_Dets。两臂的 TrackEval 模块、标注、帧范围、权重和预测摘要均与本次运行绑定。
- DET 全类别 AP 使用全部 BDD 类别，保留 rider 和 traffic sign 的不支持状态及实际 GT 数。固定缓存按 0.001 收集候选，诊断另报 0.45 和 IoU 0.50。单行人评分将 GT 和预测都过滤到 pedestrian，并使用同一 COCO category ID。无行人预测且有行人真值时官方 AP50 为零，无行人真值时为缺失。主终点读取官方 cross-check，逐类别 NumPy 数据保留为诊断。
- 两臂的生产配置和实际适配器调用固定权重、COCO 映射、NMS 0.70、max det 300、MOT confidence 0.10、无相机运动补偿，并沿用同一 Kalman、起轨、关联和生命周期逻辑。DET 与 MOT 分别核验各自的阈值与内容。替身观测到 BCHW 640/960 和对应的配置参数。已对照固定库源码确认预热后 callback、letterbox 和原图框坐标回映射的观测位置。真实 tensor 形状和硬件仍由服务器 smoke 验收。 [Ultralytics predictor](https://github.com/ultralytics/ultralytics/blob/v8.3.203/ultralytics/engine/predictor.py) · [LetterBox](https://github.com/ultralytics/ultralytics/blob/v8.3.203/ultralytics/data/augment.py) · [YOLO 框回映射](https://github.com/ultralytics/ultralytics/blob/v8.3.203/ultralytics/models/yolo/detect/predict.py)
- 官方全集聚合来自 TrackEval。配对 Bootstrap 使用序列等权、2000 次、种子 19 及预登记的完整序列覆盖。五项筛选结果分别写入报告。保留可信完整负结果，证据不足时记录缺口。正式 DET 小目标 AP 和行人 AP 保持各自分母。

## 计时、持续运行与私有交接

离线 ready→result 从已解码、变换完成的帧开始，涵盖排队和实际追踪。检测器 batch wall 毫秒包含主机工作、首批初始化和 CUDA 同步。Torch 显存按研究进程 allocator 记录，crop 和外观调用分别计数。官方评价耗时与运行计时分开记录。GPU kernel-only 和有节拍 deadline 均为 `UNMEASURED`，历史缓存吞吐作历史诊断。

服务器工作分成资产环境预检、独立小样本真实 GPU smoke、另行授权的正式两臂。可先核查 [持久化执行入口和实际命令](V2_2_SERVER_EXECUTION_PROMPT.md)。交接保留各臂完整官方指标和逐序列文件、DET AP、运行时、已生成任务回执、事件摘要、状态、环境及失败诊断。MOT 文件若超限，仅使用含原始工件摘要和正式逐序列统计的紧凑副本。私有包在独立目录原子生成，可在 Windows 重算筛选，并验收文件大小和 SHA-256。

## 本地验收与冻结

Windows 全量 pytest 用时 110.07 秒，630 项通过、18 个子测试通过、3 项因本地缺少 PyTorch 跳过。固定 TrackEval `12c8791b303e0a0b50f753af204249e622d0281a`、官方 pycocotools 2.0.10、真实 CLI、Watchdog、绑定、离线筛选复算、E08、Oracle、开发与封存隔离均参与了测试。Git Bash 语法通过。原生 Linux 的 systemd/setsid 持久化、正式资产、真实 GPU 张量、显存及时间留给服务器预检和 smoke。

合成改善与完整负结果各形成九份实际任务回执，两个私有包都通过独立复算。TrackEval 错误和缺行人 GT 的官方 AP 各自形成 `INCONCLUSIVE`，无 smoke 的正式 worker 以退出码 2 拒绝启动并完成故障交接。所有数字仅供本地接口验收。

冻结状态为 `READY_FOR_SERVER_PREFLIGHT_AND_SMOKE`。实际验证范围见 [执行就绪记录](V2_2_EXECUTION_READINESS.json)。本轮未连接服务器、加载正式权重或启动 GPU 实验。
