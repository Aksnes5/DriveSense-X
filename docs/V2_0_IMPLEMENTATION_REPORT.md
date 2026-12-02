# DriveSense-X V2.0 实施报告

**研究定位** Observability-Driven Road Temporal Perception under Resource and Deadline Constraints
**冻结基线** `2874aa18ecf085d7c824b61367e25b5367bb9c49`
**证据状态** Windows 合成与协议回归通过。真实数据、模型加载及表现、道路应用结果、正式训练与 GPU 性能均为 `SERVER_VALIDATION_PENDING`。

V2.0 已接入现有的固定检测、DINO 外观及在线追踪入口。默认配置继续走 V1。当前可展示的是合成验证和协议输出。真实效率、道路应用与车路收益待实测。

## 交付和源码索引

| 阶段 | 实际交付 | 源码与验证 |
| --- | --- | --- |
| W0 | 独立协议及 opt-in 配置；只读证据和隔离状态快照；保留 V1 加载、分配与旧封存配置结构 | `core.py`、`gates.py`、`experiments.py`、`tracking/tracker.py`、`v2/{config,evidence}.py`。合成 golden 比较 IDs、候选、记忆、crop 统计、检测阶段和旧矩阵，快照覆盖 KF、正式/待写记忆、状态/历史、ID 和独立 RNG。 |
| W1 | 缺失-aware Cross-Attention、独立视觉 mask、道路邻域、同帧排序、去重窗口辅助训练、基于候选的真实按需挖样；概率运动训练、独立校准，Shadow/soft/recovery 及当帧外观复核 | `v2/{temporal,motion,mining,tracker,binding}.py`。合成测试记录空查询和有效历史，检查 NPZ 挖样语义、不规则 dt、分布及真假候选。 |
| W2 | 带可信身份与快照的有符号反事实标签、分量内重新估值的正则回归、p95 成本接口、等上限随机及启发式回退 | `v2/{value,value_mining,__main__}.py`。检查副本与原跟踪隔离、标签见证、真实/合成成本区别、动态限额及模型来源防串用。 |
| W3 | 版本化道路事件、超时/丢弃、标注场景分层、同/跨帧语义对齐与 Unknown、BDD drivable 视频级索引与冻结视觉特征训练入口、live/sidecar 及实验封存对接 | `runtime.py`、`v2/{integration,observability,road}.py`、`configs/{mot.v2.example,experiments.v2}.json`。覆盖标注分母、骑行者类缺口、不可靠配准、概率头和单车合成端到端。 |
| W4 | 独立车辆和路侧生产者、严格报文格式、公制刚体变换、独立时钟和权限门禁、去重/截止/实际 bytes 和车端回退 | `v2/cooperation.py`，[协同可行性](V2_0_COOPERATIVE_PERCEPTION_FEASIBILITY.md)。无真实权重或数据进入。 |

新增回归在 `tests/test_v2_integration.py`、`tests/test_v2_temporal_motion.py`、`tests/test_v2_value.py`、`tests/test_v2_road.py`、`tests/test_v2_cooperation.py`。算法和逐帧信息流见 [架构](V2_0_ARCHITECTURE.md)，矩阵与证据标准见 [协议](V2_0_EXPERIMENT_PROTOCOL.md)，所有后续命令见 [服务器 Prompt](V2_0_SERVER_EXECUTION_PROMPT.md)。

## 设计调整、未验证项和关闭条件

- 候选恢复分成运动提议和当帧外观核验。合成回归发现，复用原硬门的极端距离代价会使部分已核验候选仍无法进入竞争。V2 给启发式已核验边单独的恢复成本，保留固定惩罚和匹配拒绝；默认 V1 继续用原分值。
- 可观测窗口使用原始可见标注事件监督。训练作用由 `window_weight` 控制，运行使用身份分数和独立道路事件。短时间未来检测可用率和 deadline 概率留给未来的单独监督。缺观测时不把历史 embedding 记作当前特征。
- 概率运动采用有界的轻量残差，不需要替换 GRU、LSTM、Transformer 的既有独立预测实验。现有训练用实际轨迹状态预测当前目标原生帧，在更新之前建立位置目标。尚未验证多个不同未来步长的联合输出。
- 默认 BDD 反事实入口只构造单帧可信旧身份收益，`CounterfactualSample` 支持后续滚动窗口字段。未验证单帧价值能否预测长期身份结果。离线干预使用确定性的逐 crop 向量，真实批处理精度与性能另外校验。
- 真实批次 p95 表待服务器生成。正式候选要求设备、encoder 和 batch 匹配且成本标记为真实。配置或设备不匹配能被识别，当帧 deadline 不足时会降级或停止 crop。合成时钟测试不代表 A6000 速度。
- 语义头采用带 mask 的多类交叉熵，已实现来源索引与兼容性联接。原始暗光、交叉口及标签覆盖，正式确认所需的第三方 checkpoint 许可或训练视频来源，均需在真实数据上核验。
- T3 已有可调用协议和回放，仍缺 CooperScene 可复现的独立 RSU 预测、真实许可核准和 3D 评价结果。消息的边际观测价值和道路 3D AP 流水线留作通过真实门禁后的工作。

## 对照原设计 17 节

| 章节 | 本轮对应证据 |
| --- | --- |
| 1 执行摘要 | 本报告和 V2 opt-in 研究配置。 |
| 2 现有真实资产 | 保留 V1.2、P0、D0、D1；golden 合成轨迹与旧 7+5 case。 |
| 3 港科广定位 | 沿用独立评审。新增能力直接服务身份、时限、遮挡及网联观测。 |
| 4 瓶颈 | 缺当前查询屏蔽历史、运动只输出、启发式预算三处均有独立对应实现。 |
| 5 学术对照 | 继承独立评审的资料及基线；现有代码复用及协同资料见配套文件。 |
| 6 深化 | T0 和 T1-A/B/C 均有源码、训练入口或回放门禁。 |
| 7 交通新能力 | T2 两部分和独立 T3 协议接口。 |
| 8 候选评分 | 采用已批准的 T0–T3 选择；22 候选原评分继续见独立评审。 |
| 9 取舍 | 默认 V1，V2 单开关，T3 与单车相互独立。 |
| 10 统一架构 | runtime 接入已有跟踪流程，先候选后外观，保留统一时钟。 |
| 11 技术细节 | 独立架构文档、可执行算法与合成门控测试。 |
| 12 数据模型训练算力 | 固定输入、视频角色、训练/校准、设备成本和授权门槛。 |
| 13 实验 | 18 组研究 case，原始 7+5，协同独立真实门。 |
| 14 阶段 | W0–W4 和 S0–S5 交接入口。 |
| 15 技术上限 | 像素平面感知与单独公制对象协议，实证范围仍待决定。 |
| 16 演示 | 同视频对照当前检测、预测、证据寿命、预算及 deadline，可标识失败例。 |
| 17 申请与科研 | 研究贡献按先机制后收益记录。申请资料可引用源码与合成验证。 |

## 开发端验收

Windows 全套轻量命令 `python -B -m pytest -q -p no:cacheprovider` 得到 **180 passed、4 skipped、18 subtests passed**。本机合成 HTTP 续传需要 loopback，普通沙箱连接被拒后在授权的本地测试环境复跑通过。跳过项为三项需 PyTorch 的损失或张量测试及一项需固定 TrackEval checkout 的合成评价。86 个 Python 文件通过 AST 解析，16 份配置通过 JSON 解析，18 组 V2 case 通过 CLI 预览，V2、道路与协同 CLI 帮助可运行。全局 pip check 报告本机已有 ONNX Runtime 1.28.0 要求 protobuf >= 4.25.8，当前为 3.20.3。此次保留现有环境，ONNX 真实验证继续待服务器执行。

此交付的代码引用用完整 SHA 固定。在仓库执行 `git log -1 --diff-filter=A --format=%H -- docs/V2_0_IMPLEMENTATION_REPORT.md` 可取得最初发布此报告的 commit。

## 道路外观等待的逐帧复核

补充的 `drivesense-road-wait-casebook-v1` 从同一份已登记见证生成中文案例和结构化记录，展示干预前原 ID、可信检测、逐帧外观编码、记忆动作，以及各分支确认或分配的 ID。候选的全量数与原分母交叉核对，跨目标分配只报告有可信配对的记录。

Windows 合成验证覆盖遮挡重现的正反案例、重叠行人的共同失效，以及可见骑行者缺少可信检测关联。独立导出保留旧合成包 31 个工件的原始字节。新增三套案例和一张俯览图可以离线重算。缓存头、标注摘要、逐帧见证或案例内容被修改时，验证拒绝通过。真实道路表现、时限、模型与 GPU 结果为 `SERVER_VALIDATION_PENDING`。 [阅读和复核步骤](V2_ROAD_RESEARCH_GUIDE.md#从场景分母读到逐帧证据)

本次 Windows 轻量回归共 548 项通过、4 项跳过，另有 18 个子测试通过。跳过的是三项可选 PyTorch 测试及一项需固定 TrackEval checkout 的测试。两次独立运行导出的 38 个合成工件逐字节一致，已有 28 组 V2 计划通过 CLI 展开检查。
