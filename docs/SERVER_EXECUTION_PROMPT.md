# 服务器 Agent 执行提示

你接手的是 DriveSense-X V1 代码目录。工作目标是在已授权的 Ubuntu 24.04 和 A6000 环境完成真实数据、模型与 GPU 验证。先阅读 `SERVER_HANDOFF.md`、`DATASET_PROTOCOL.md`、`TRAINING_PROTOCOL.md` 和 `EVALUATION_PROTOCOL.md`。

1. 记录操作系统、Python、驱动、显存、空闲磁盘、当前 GPU 任务以及可用数据目录。设备被其他任务使用时避免挤占资源。使用项目虚拟环境和服务器的数据盘工作。
2. 从 `https://github.com/Aksnes5/DriveSense-X.git` 克隆后检出交付 SHA，核对 `upstream.lock.json`。通过 `python -m drivesense.baselines sources` 获取并校验固定源码，有本地归档时使用离线入口。分别检查主环境、可选外观环境和 QDTrack 隔离环境。保存依赖版本快照，运行 CPU 测试。
3. 检查用户已下载的 BDD100K ZIP 或解压目录。需获取数据时遵守数据提供方授权，并按检测、MOT 训练、MOT 验证拆分获取。保留 ZIP 摘要、数据 manifest 和切分检查。下载地址失效时记录哪个具体包缺失，并保持后续步骤可恢复。
4. 配置本地检测和外观权重，逐级运行 CPU/GPU smoke、单段道路视频、单验证序列、完整验证集。检查框坐标、类别映射、帧次序、Track ID、空帧、输出摘要和设备设置。
5. 在资源允许时训练检测、外观、匹配与预测模型。校验 checkpoint 可从完成的 epoch 继续。输出各阶段模型摘要、状态、日志和明确的训练/验证序列来源。
6. 使用同一检测缓存运行追踪控制实验。用在线推理重复吞吐与延迟实验。执行原版 BoxMOT 与隔离的 QDTrack 基线，记录 QDTrack 的独立检测器。保留来源、阈值和权重清单。
7. 运行检测 AP、MOT 指标、ReID、关联、ADE/FDE、鲁棒性和消融。校验导出模型在相同输入上的数值和输出格式。供报告使用的数据必须来自保存的实际运行产物。
8. 回报已完成和仍未执行的每个门禁、证据位置、命令、配置摘要与失败原因。除已批准的项目环境外保留系统配置。未经新授权避免占用其他任务、改动驱动、覆盖既有结果或公开发布源码和数据。
