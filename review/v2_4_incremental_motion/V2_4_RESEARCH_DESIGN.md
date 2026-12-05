# DriveSense-X V2.4 增量运动研究

V2.4 在固定检测条件下研究道路目标的身份连续性。沿用零外观 IoU 和已验证检测，并对辅助恢复进行独立验收。

| 研究问题 | 独立对照 | 决策 |
| --- | --- | --- |
| 检测输入尺寸 | 冻结 V2.2 A0 640／A1 960，真实离线 live | 待单独授权 |
| 固定检测下的辅助匹配 | B0 IoU／B1 增加固定规则 | 首次待运行，复用合法 640 缓存和已认证 B0 |
| 高不确定性位置拒绝 | B1／B2 同一检测及基础匹配 | 保留候选。合成验证组无实际提交，暂缓正式执行 |
| 低分续接 | 检查现有两阶段策略 | B3 保持关闭，先核验重复出现的真实断轨与误复活 |
| 外部运动关联 | 同缓存 ByteTrack 或 OC-SORT | 现有适配器及配置准备完毕，原生依赖待验证 |
| 身份及误报诊断 | O0／O1 同预测，O2 单列 | 复用相符的已有 O0，按固定规则解释 |

B0/B1 runner 只消费检测缓存、开发标注、固定 TrackEval 和预登记筛选。历史无可信证明的 B0 使用同一缓存 CPU 重放。官方 HOTA 维持 TrackEval 全集聚合，序列等权配对另报。固定缓存质量、真实 offline live 和 paced deadline 性能分别记录。

外观接口按原图、crop 坐标与像素、编码器、权重、投影、精度、归一化和维度登记向量。原子保存，同身份的不一致向量拒绝覆盖，仅用合成输入验收。现有 DINOv2 与 Attention 不需要重新提取或重训。BoT-SORT 的 ReID 资源与输入另登记。

[增量复用审计](ARTIFACT_REUSE_END_TO_END_AUDIT.md) · [B0/B1 协议](B0_B1_EXECUTION_PLAN.json) · [条件矩阵](V2_4_CONDITIONAL_EXPERIMENT_MATRIX.json) · [历史分析](HISTORICAL_EVIDENCE_DEEP_ANALYSIS.md) · [服务器说明](V2_4_SERVER_EXECUTION_PROMPT.md)
