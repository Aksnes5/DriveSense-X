# 跨版本兼容性与最小重算

任务身份由固定生产者 Git SHA、实际环境工件、命令契约、输入作用域、阶段参数、所有直接输入摘要和上游阶段身份计算。目录位置和当前研究分支的代码摘要可以变化。固定生产者指向完整、干净的历史 checkout，其中共享模块、动态导入代码和工具都随提交锁定。更换任意生产者或环境会使该阶段重新入队。遇到无法归类的变更，使用新的生产者 SHA，或继续运行之前的固定生产者。正式消费不依赖手工源码文件白名单。

| 阶段 | 登记参数 |
| --- | --- |
| 检测 | 架构、权重、适配器和实际环境、图像字节及解码后顺序和时间、缩放／padding、分辨率、精度、confidence、NMS、类别映射、max detections、输出 schema |
| 外观 | 原图、crop 坐标顺序、编码器和投影权重、预处理和 precision、归一化、特征维度及 schema |
| 追踪 | 缓存字节、外观输入、Kalman、匹配、门控、阈值、类别、生命周期、顺序和时间 |
| 评价 | 原轨迹、标签、范围、固定 TrackEval、adapter、聚合和 schema |
| 统计与报告 | 正式评价、对照关系、estimand、Bootstrap、筛选和独立报告布局 |

## 复用协议

1. `v23_reuse.py` 只生成计划。请求 `tasks` 按 DAG 拓扑排序。每项包括 `id`、`stage`、`needs`、`producer_git_sha`、`environment_sha256`、`scope`（development 与作用域摘要）、`command_contract`（逻辑 argv）、`parameters`、`inputs`（逻辑名到 path 与 SHA）和 `outputs`（逻辑名）。环境工件作为名为 `environment` 的实际输入。用已绑定环境核验动态库、模型和 CUDA。
2. `--emit-bindings` 仅为需计算的新任务写出声明。执行前，在该任务的 Watchdog DAG 登记 `reuse_binding` 并将其路径连同所有输入放入 `input_files`。Watchdog 核验本次阶段生产者 checkout，正式回执记录其 Git SHA、原运行全局代码摘要、任务指纹及原始输入输出。每次任务运行分开授权。
3. 在私有可信索引 `entries` 中登记原 `stage_key`、`producer_git_sha`、`original_task_id`、`original_argv`、`original_code_sha256`、`original_receipt`（path、SHA）、`stage_binding`（path、original_path、SHA）、`original_inputs`（逻辑名到回执原路径）、`upstream_outputs`（任务和输出摘要）及 `outputs`（每项 path、original_path、SHA）。规划时独立提交可信索引摘要，索引只能从经核验的历史完成回执登记。
4. 导入不会修改工件。规划输出引用原回执摘要、原代码和任务指纹，保留原科学结果。工程成功的 `SCIENTIFIC_FAIL` 可复用。伪造新 GPU 回执、手写缺少预登记的阶段声明或只复制 output hash 都不能作为兼容性证明。

阶段生产者保持不变时，文档变化不会重算。变更图表只重绘。变更 Bootstrap 只重算统计及后续图表。变更评价器会从原轨迹重评。变更追踪或关联会保留兼容检测及外观，重新追踪和评价。模型、分辨率或图像变化使受影响的检测及下游失效。缺少输入时明示受阻。损坏输出和缺失可信 provenance 均拒绝作为新的正式输入。

旧交接中没有 V2.3 前置阶段声明的工件先保留原历史用途。历史 640 使用专门受控验证路径。该入口核对原 cache 与 pin SHA、原模型身份及固定置信度和 NMS、精度、预处理、Ultralytics 版本、逐帧顺序与像素。服务器运行时才知道能否通过。它通过后可显式派生开发分片，用于固定缓存对照，不能替代正式 V2.2 live 条件。

## 分片和计时

完整开发作用域绑定每条序列的解码帧、帧序和时间摘要。逐序列任务只给固定 batch=1、无选择性路由、无动态分辨率、无相机运动补偿、无节拍与零外观 IoU 开放。Watchdog 任务之间分离，可重新规划仅缺失序列。损坏片保留取证，使用独立修复目录生成替换片。合并检查分片、相同设置、逐序列时间和输入 cache 摘要，要求无重复、无缺帧和完整范围。TrackEval 在合并轨迹上运行一次，序列均值只作为另外定义的估计量。

显式启用 `--capture-mot-detections` 会在 live 轨迹行保留原始检测对象。此模式增加主机序列化和磁盘 I/O，仍需单独标注。A0/A1 可以对称采集。离线 `extract-live` 使用原文件 SHA 和同一开发作用域，可以不运行模型直接产出原样检测缓存。该变体不改变 V2.2 的默认实时证据口径。
