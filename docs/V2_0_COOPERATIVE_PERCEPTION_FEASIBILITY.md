# V2.0 独立车路协同可行性

T3 交付同一套公制对象协议、来源校验和离线接收器。道路收益、双侧实测输出及 GPU 路径均为 `SERVER_VALIDATION_PENDING`。T3 与单车 2D 研究配置分别运行和封存。

| 路线 | 实际可用资产 | 解锁条件 |
| --- | --- | --- |
| CooperScene | 作者发布包含车侧、路侧、3D 标注与 C-V2X 研究的采集方案，并列出单代理与协作模型。上游默认 single-agent 转换中选择车辆；路侧需独立输入与 detector 输出。 | 首选。授权后先核实 mini 所需传感器、模型许可、RSU 输入适配和前融合预测。查明链路资料能否映射到每条消息的时刻与字节。独立确认 V+I 的双侧输出。 [作者页面](https://cisl.ucr.edu/CooperScene/) · [单侧数据转换](https://github.com/UCR-CISL/CooperScene/blob/main/tools/dataset_converters/data_converter.py#L358-L375) · [权重卡](https://huggingface.co/cisl-hf/CooperScene) |
| TUMTraf-V2X | 发布车路同步传感器与有身份的 3D 框，提供 CoopDet3D 模型入口。 | 当 CooperScene 双侧前融合受阻时比较。独立核准对应数据、代码、权重和衍生物条款，按报告记录发放版本。 [数据](https://tum-traffic-dataset.github.io/tumtraf-v2x/) · [模型](https://github.com/tum-traffic-dataset/coopdet3d) |
| V2X-Seq SPD | DAIR 时序车路接口和模型说明有候选相机路径。 | 先审查输出字典中的预测字段及来源。导出需保留单侧前融合真实检测器身份，并确保 GT 留在独立评测路径。 [作者文档](https://github.com/AIR-THU/DAIR-V2X/blob/c885c54af0c34bc515fa9ca8b5e8fda76a15462c/docs/get_started_spd.md) |

## 接口及门禁

1. 每个 `Producer` 带角色、ID、单代理前融合阶段、模式、模型和 provenance 摘要。每个 `ObjectObservation` 具有公制中心、尺寸、偏航、类别和分数。`ObservationPacket` 绑定采集与发送时刻、序列号、frame、时钟、session 和有效期。只接受固定 wire schema。
2. `ReceivedPacket` 保存到达时间和纳入预算的传输字节，应用报文按实际编码长度计算。`RigidTransform` 绑定证据摘要、同一时钟、采集与 decision-time 参考系；转换必须是可验证的刚体变换。本车输出在同一公制参考系。
3. `CooperativeReplay.step` 返回本车对象、经验证的路侧候选和逐包决定。它处理重复和陈旧消息、迟到、超预算、缺变换及不可核验 provenance。无外部消息时走车端。首阶段输出可追溯对象集合，未来的基于互补收益排序和 3D AP 工具另行验收。
4. 真实 artifact manifest 需要每个生产者分别提供预测 JSONL、模型、许可和 provenance 文件及 SHA-256。另需数据许可、独立 3D GT、变换、钟对齐、链路证据，均由 reviewer 确认。相同文件、摘要不匹配、未知生产者和伪前融合阶段会被拒绝。真实收包证据需要能绑定已登记报文摘要、到达时间和传输字节。采用参数化模拟时明确声明 `trace_mode=simulated`。
5. 执行 `python -m drivesense.v2.cooperation --manifest <path> --require-real` 可做文件与结构门禁。文件摘要确定版本。合法性、模型是否真的执行、算子来源、坐标精度及真实 AP 由独立实验与人工审阅建立。Windows 合成验证可运行 `python -m pytest -q tests/test_v2_cooperation.py`。

## 后续先行实验

确认标准转换上三个已知点、同一物距的坐标与时钟，再比较车端、截止前全到达、等字节选择和空消息等价。各策略共用双侧固定检测器和独立 3D GT，报告实际 bytes、迟到、遮挡补回、误报、冲突和 3D/BEV AP。只有 V+V 数据时单列其结果，车路结论继续待验证。车路研究不阻塞单车发布。
