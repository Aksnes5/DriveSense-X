# DriveSense-X 算法精细化实施报告

- **项目**　DriveSense-X: Resource-Aware Temporal Perception for Autonomous Driving
- **冻结基线**　`26037711dc5f0008d29b8ee21c494de8612cfd31`
- **实现提交**　`0b31c3c77d65ae452c986c8cd5e3734862c849f6`
- **最终交付提交查询**　`git log -1 --format=%H -- docs/ALGORITHM_DEEP_REFINEMENT_REPORT.md`。该命令读取包含本报告的交付提交。

**证据状态**　`SERVER_VALIDATION_PENDING`。本轮使用人工构造的框、缓存、序列、像素和 NumPy 阵列验证。

## D0 修复与反例

| 项目 | 修复前 | 修复与合成对照 |
| --- | --- | --- |
| D0-1 质量与候选 | 32×32 黑色 crop，置信度 0.8，同一向量。预填量对应 `0.8`，回调观测为 `0.8×(.70+.05)=0.60`。 | 真实缓存挖样把检测框交给 tracker 的常规回调。对可用向量，质量取同一 RGB 规则或显式质量值。测试逐一比对候选 11 维、记忆中的项、历史 token 和无 crop 时的缺失语义。候选日志区分 `encoded`、`external`、`missing` 并独立标记可用历史。 |
| D0-2 低分预算 | 同帧有 lost 低分框和高分新框，单份预算可被前者抢占，低分后续仍只走 IoU 门。 | 低分框留在候选几何、生命周期和 IoU 阶段。即使帧级刷新，候选池也不给低分编码。预算一份在反例中移给高分新框；纯低分仍接续活跃 ID，历史与输出不变。测试覆盖高、低、混合、零预算、刷新和实际限流。规则只适用当前自研 tracker 的低分 IoU 阶段。 |
| D0-3 产物契约 | 带相同 11 列但缺失或过时语义的 NPZ 能进入训练，正式事件运行才可能拒绝。 | 当前候选、训练、验证、恢复与正式运行都要求 `causal-appearance-quality-v3`。测试旧候选、缺失的 checkpoint 契约、槽数、目标函数、模型摘要、记忆选项和训练批次元数据的相容性。 |

`crop_candidates` 区分后端框、MOT 类过滤后进入 tracker 的框、高/低分、外部高分向量、可编码候选、实取、覆盖及计划中低分省略。其中遗漏计数为原低分请求的无限额反事实，释放与重用计数基于相同有效限额，零上限释放零。原始系统保护、关联拒绝、事件 `bdd-mot-visible-events-v2` 和 TrackEval 指标均保留。

## 固定检测器与产物契约

挖样支持固定原生 YOLO 或 RF-DETR。RF-DETR 源写 `rfdetr-cache`，带真实模型格式后端、变体、尺寸、类、权重 SHA-256、预处理和精度。缓存格式仍为 Cache V2，继续读取可信 pin、逐帧 RGB SHA-256 和原始框/裁剪索引；序列限于显式 train/development 角色。合成 RF-DETR 与 YOLO 均验证了成功挖样、权重更换和原始身份不一致的拒绝。实际 RF-DETR 前向、模型依赖和效果待服务器验证。

训练和验证文件的 SHA 分别保存。兼容判断依据相同固定检测器及参数、可核对的 encoder 权重（整个 checkpoint 摘要包含投影）、精度、列/slot/元数据、门限、记忆和相机运动设置，以及分区策略摘要。不同角色的 RGB/缓存/索引摘要各自保留。挖样绑定明确的 heuristic/full 原始观测策略，正式评价的关联器及全量/按需、crop 上限属于有意的控制因素，最终记录实际配置和资源限制。开发记忆探针必须显式声明，只有该探针允许固定学习 checkpoint 比较五/六槽与写入模式。正式 final 要求模型配置和输入契约一致。

历史产物保存在与其匹配的历史 Git 提交。当前正式入口会在训练或运行开始前拒绝旧语义。诊断 demo 可显式使用历史 scorer，忠实复现旧结果使用对应旧 revision。恢复严格比较目标版本、训练文件 SHA、AMP、seed、batch、accumulate、模型结构和采样规则。记录名义 batch，并在组训练日志记录逐优化组有效 batch 范围。变更 batch/accumulate 时另开有独立谱系的运行。正式封存继续绑定代码实现、事件版本、分区、输入和权重。

## D1-A 同帧竞争、数据和公平对照

对同序列、同帧、同阶段的行组（一个历史 track）或列组（一个当前检测），监督图内只有唯一可信正 p 和至少一个可信负 n 才参与排序。定义如下。

~~~text
L_g = logsumexp([0, (z_negative - z_positive + margin) / temperature])
L = weighted_BCE + lambda * (mean_row(L_g) + mean_column(L_g)) / 2
~~~

未匹配但明确为负的框可提供 BCE，例如明确的误检。无可信身份、污染轨迹、忽略区/歧义的配对不会增加排序监督。空方向贡献可求导的零，两个方向各占一半。先以实际 eligible 稀疏边构造二部图连通分量。保存序列编号、原帧位置、高分阶段编号、track ID、检测索引、二元标签、可信标志、组件、特征、query、history 和 valid。整个组件作为采样单位。超过单组件容量或总预算时整组排除并记录分母。保留组件完整、无重复，每条候选在一个批次只前向一次。完整指可信标签/合法 BCE 过滤后的图，原始门控排除和不确定监督分开报告。

两个配置均使用相同组版训练文件、同一 Cross-Attention、相同种子/组顺序、正负权重、AdamW 设置、训练预算和写入模式。区别是排序权重 `0` 和 `0.25`，预登记 margin `0.2` 与 temperature `1.0`。λ=0 直接返回相同的加权 BCE。开发报告输出行/列有效组、正负分母、排名和 margin、真实候选硬门排除比例，以及在保留组件上的一对一正确边、错边和未选正边。组件分配是有明确分母的挖样诊断。完整轨迹的身份匹配、拒绝、AssA、IDF1、HOTA、IDS、重现同 ID 性能以真模型核心对照为准。 [配对训练](../configs/server.refinement.training.example.json) · [轨迹对照](../configs/experiments.refinement.json)

## D1-B 可信写入状态机

原始写入为默认。候选 `memory_write=confirm` 只增加每轨活跃空间的一条暂存，原有淘汰/读取策略照常。写入使用高分匹配及其 pre-update Mahalanobis 距离、lost 间隔和行/列的有效代价优势（包含拒绝价）。初始建轨保留原机制。

- 可信（优势 ≥.04、平方距离 ≤.5×运动门阈值）、低冲突且与历史一致（相似 ≥.78）的匹配可直接提交。没有历史且其余证据可信时允许建立历史。
- 低质量（质量小于 `max(.5,min_quality)`）、强历史冲突（相似小于 .55）或较长 lost 间隔拒绝。其余有潜在新视角价值且具备可信运动和竞争性的观测可暂存。
- 只有新的源时刻、仍由合法关联选择该轨、再次通过上述证据且与暂存项的余弦 ≥.90 才提交当前向量。重复时刻不能确认。正式 `admit` 还会校验质量、限额、冗余及淘汰。暂存不进入 `items`、检索或 Attention。
- 不一致、超时（默认 0.6 秒）、失配、轨迹过期删除、重置、外观空间选择或失效均清理暂存。切换空间保留既有独立正式 bank，暂存不跨空间。数据关联仍可连续犯错，两次观测也可能相关。

三个记忆 case 为五正式原始、五正式加一暂存、六正式原始。每帧跟踪日志含正式/暂存占用，事件可定位到轨迹 ID 和检测索引，便于对实际写入用真值做离线污染诊断。只在授权后按共同标注比较污染、真实新视角代理、遮挡恢复、IDS 和耗时。同 checkpoint 只用于开发敏感性对照，重新挖样/训练的适配另记。若惩罚改为过度保守或无身份收益，撤回到原始写入。

## 文件与验证

- **观测、调度及内存**　`drivesense/tracking/{association,memory,scheduling,temporal,tracker}.py`、`drivesense/runtime.py`。
- **数据、契约和学习**　`drivesense/learning/{__main__,association,competition,contract,detector_supervision,temporal,training}.py`。
- **配置、实验、门禁**　`drivesense/{core,experiments,gates,validation}.py`、`configs/experiments.refinement.json`、`configs/server.refinement.training.example.json`。
- **轻量验收**　`tests/test_deep_refinement.py`、`tests/test_pre_server.py`。**交接和说明**　`docs/{SERVER_EXECUTION_PROMPT,SERVER_HANDOFF,TEMPORAL_ATTENTION_ASSOCIATION,ALGORITHM_DEEP_REFINEMENT_REPORT}.md`。

Windows 完整轻量套件 **146 通过**，**18 子测试通过**，**3 跳过**。两项 PyTorch（含排序梯度与 λ=0 数值等价）和一项固定版 TrackEval 因本地没有相应可选依赖而跳过；NumPy 独立参考已检查 logsumexp、有效组和梯度方向的数值关系。63 个基线 Python 文件加 3 个新文件通过语法解析。解析了原核心 7 个 case、精细化 5 个 case、训练与评估的 4 个计划任务。Git 检查确认 P0 事件源码、TrackEval 调用、原核心矩阵、路由、运动和预测范围文件无差异。保留真实 PyTorch、TrackEval 以及 GPU 冒烟门禁。

## 后续执行与停止条件

按 S0/S1 合法输入和真实前向 → S2 重挖/配对训练 → S3 身份和裁剪配对 → 独立记忆对照 → S4 真实最终组合节拍 → 可选 P1 门槛 → S5 单次封存运行。排序只有同时带来稳定身份收益才替换 BCE。写入确认只有在真视角可接受且污染、恢复受益时晋升。按需只有真实资源收益达到预登记门槛才晋升，超时与负结果完整保留。模型质量、GPU、真实 BDD100K 和运行性能为 `SERVER_VALIDATION_PENDING`。P1-A/B/C、其它算法扩张和服务器工作等待独立授权。 [可执行命令及实验决策](SERVER_EXECUTION_PROMPT.md) · [服务器环境与门禁](SERVER_HANDOFF.md)
