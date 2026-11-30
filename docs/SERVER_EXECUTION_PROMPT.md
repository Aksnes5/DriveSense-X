# DriveSense-X V1.2 A6000 execution prompt

在用户明确授权后，从其指定的完整提交 SHA 检出 DriveSense-X。保持服务器其他科研任务、驱动、远程访问和网络配置。读取 [V1.2 验证门禁](V1_2_SERVER_VALIDATION_GATES.md)、[E10–E16 矩阵](V1_2_EXPERIMENT_MATRIX.md) 和 [训练协议](TRAINING_PROTOCOL.md)。数据和模型使用用户授权的本地副本。GPU 被占用或资源不足时阻断相依任务并保存日志。

~~~bash
git clone https://github.com/Aksnes5/DriveSense-X.git
cd DriveSense-X
git checkout --detach "$DRIVESENSE_COMMIT"
test "$(git rev-parse HEAD)" = "$DRIVESENSE_COMMIT"
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . -r requirements-v1_2-a6000.txt
python -m drivesense.baselines sources --project rfdetr
python -m pip install './third_party/sources/rfdetr[train,onnx]'
python -m pip check
python -m drivesense.server_stages --plan configs/server.v1_2.stages.example.json --output artifacts/v1_2/state
~~~

1. **S0 环境和数据。** 记录 Git SHA、依赖、GPU UUID、驱动、空闲显存、磁盘和用户授权范围。核对本地 BDD100K DET/MOT，冻结 train/development/final。原有服务器配置或数据路径不同时，先生成本地计划副本。现代参考源码可通过上游锁分别获取。
2. **S1 冒烟和基线。** 验证 YOLO、RT-DETR、RF-DETR、DINOv2/DINOv3 及两种时序模型。保存实际前向、反向、恢复和部署一致性报告。用固定 YOLO 缓存复跑 BoxMOT，保持原版 QDTrack 独立依赖与检测来源。
3. **S2 训练。** 核对 RF-DETR BDD COCO 转换，先小批量验证后训练并测试 Lightning 恢复。用训练分区监督 DINOv3 投影和时序模型。保留 jittered GT、真实检测候选、身份污染计数和检查点摘要。检查 Torch AMP、有效 batch、磁盘和单作业峰值。
4. **S3 画质和关联。** 使用同一检测缓存运行 E11–E12。记录模型模式、池化、训练分区、正负候选、真实编码与历史注意力次数。对道路光照、尺寸和遮挡的测量按开发集分层。
5. **S4 在线调度。** 先在 train 跑 E13 两个固定模型，再训练路由。从 development 获取正式路由对照。记录 GPU 峰值、冷加载、换模、延迟尾部和 Pareto。缓存吞吐量单列。
6. **S5 交付。** 完成 E16 因素消融与 V1.1 鲁棒性、预测任务。可选运行共享特征和 SAM 2 的独立原型。用户确认获胜方案后冻结矩阵、split、权重和缓存摘要，再一次性运行 final。未通过项目记录为 `SERVER_VALIDATION_PENDING` 或明确的失败。

预览之后，只对已获授权的阶段添加 `--stage S0 --execute`，按阶段继续。使用相同状态目录和 `--retry-failed` 恢复失败的任务。有多个监控工具时，以实际运行 GPU 的 UUID 为准。最终实验通过以下命令单独冻结和运行，前提是用户已授权。

~~~bash
export BDD_ROOT=data/bdd100k/raw/bdd100k
export POLICY=artifacts/server/sequence-policy.json
export MATRIX=configs/experiments.v1_2.json
export BASE=configs/mot.v1_2.example.json

python -m drivesense run-experiments --matrix "$MATRIX" --config "$BASE"   --source "$BDD_ROOT/images/track/train" --source-kind mot --split-policy "$POLICY" --evaluation-role train   --case E13-fixed-light --case E13-fixed-heavy --output artifacts/v1_2/router-train
python -m drivesense.routing_fit fit --split-policy "$POLICY" --ground-truth "$BDD_ROOT/labels/box_track_20/train"   --light artifacts/v1_2/router-train/E13-fixed-light.tracks.jsonl   --heavy artifacts/v1_2/router-train/E13-fixed-heavy.tracks.jsonl --output weights/router-logistic.json

python -m drivesense experiment-plan --matrix "$MATRIX" --config "$BASE" --split-policy "$POLICY"   --case "$FROZEN_CASE" --seal-final --output artifacts/v1_2/final-seal
python -m drivesense run-experiments --matrix "$MATRIX" --config "$BASE" --split-policy "$POLICY"   --source "$BDD_ROOT/images/track/val" --source-kind mot --case "$FROZEN_CASE" --evaluation-role final   --ground-truth "$BDD_ROOT/labels/box_track_20/val"   --final-seal artifacts/v1_2/final-seal/final-seal.json --output artifacts/v1_2/final
~~~

如果所选 case 使用检测缓存，两条 final 命令都要使用同一个 `--cache` 和可信 `--cache-pin`。根据真实开发结果设置 `FROZEN_CASE`。阶段计划只覆盖预设关键任务。用完整矩阵追加候选，分别记录授权和失败依赖。
