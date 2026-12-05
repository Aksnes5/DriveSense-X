# DriveSense-X Phase 0B 独立科研终审

**结论**　下一阶段以检测能力为先，用零外观 IoU 作为最强已观测参考。历史 E08 仍是 `SCIENTIFIC_FAIL` / `OPTION_C_PARTIAL_SUPPORT`。冻结的校准和运动子结果有各自的支持范围。V2.2 只预备一次小规模检测对照，正式运行的授权与服务器预检仍待完成。

## 1. 来源和完整性

GitHub 交接提交为 `da2609690a92c612f269db3ff16a5ded65f1b7dc`，其直接父提交是冻结执行码 `3727cce57639c401a827cde60954463ea6835ee3`。归档后按原始字节核对了 140 条 SHA-256，其中 139 项也匹配 `HANDOFF_MANIFEST.json` 的摘要和大小。清单自身在校验文件中。`SERVER_ONLY_LARGE_ASSETS.json` 在 Git 树中，未列入交接清单或校验文件，本审查仅以它清点缺失资产。交接内容、历史裁决、门禁及 Seal 均从固定提交读取。

重点核对了 A–G 导出、CSV/JSON、28 个臂的结果、配置与运行时、可用的官方 MOT 文件、E01B/E06/E07/E08、Watchdog 状态、唯一实验臂的 DAG 绑定和公开的部分回执。MOT 数据范围是 BDD100K 开发集 100 序列、20,030 帧。检测 AP 使用另外 100 个关联到开发集的 DET 关键帧。定版 TrackEval 为 `12c8791b303e0a0b50f753af204249e622d0281a`。以下指标保留各自的总体与统计单位。 [交接入口](../../research_handoff/v2_1_phase0b_20261204/README.md)

## 2. 56 行与 28 个实验

冻结的 `load_arms_from_run_dir` 先从 `results.json` 取得 `e02-no-appearance-iou`，再将 `e02-no-appearance-iou.tracks.runtime.json` 去掉 `.runtime.json`，把虚假的 `.tracks` 名称视为第二个臂。28 个别名的运行时计数存在，20 项 MOT 字段全缺。28 个规范臂与绑定矩阵及 Watchdog arm ID 对应。各 standalone runtime 与对应 `results.json.result` 的核心运行时字段一致，后者另外嵌入 MOT 聚合和事件摘要。

| 检查项 | 历史输入 | 修复后重解析 | 影响 |
| --- | --- | --- | --- |
| 臂行数 | 56，含 28 条运行时别名 | 28 个登记臂 | 报告和 Pareto 输入集合均受影响 |
| Pareto 计数 | 54 causal、2 offline | 27 causal、1 offline | 各计数纠正。因缺正式目标值，历史别名均为 incomplete 或 offline 排除 |
| 冻结 Pareto 三目标 | HUMAN HOTA、VEHICLE HOTA、编码框数 | 唯一前沿 `e02-no-appearance-iou` | 28 条别名没有能力支配真实臂 |
| 最优臂 | `e02-no-appearance-iou` | 同臂，HUMAN HOTA 0.19165795、VEHICLE HOTA 0.34962675、0 crops | 独立复算排名一致 |
| 固定配对与 Bootstrap | 8 对使用规范臂 ID | 8 对官方聚合差均可复算。原始逐序列数据只够重算 1 对严格配对 | 别名不进入配对。有原始文件的一对才重算 Bootstrap |
| G1–G6 顶层 | PASS、PASS、FAIL、INCONCLUSIVE、INCONCLUSIVE、INCONCLUSIVE | 同序列 | 支持证据的可恢复范围有差异 |
| E08 | `OPTION_C_PARTIAL_SUPPORT` | `OPTION_C_PARTIAL_SUPPORT` | 重解析只涵盖紧凑包，历史原裁决留存 |

Pareto 实际接收了额外记录，所以这是发现与输入完整性的缺陷。本次由于别名缺少三个目标中的正式 MOT 值，支配判断和门禁顶层未变。修复让正式 E08 只从冻结矩阵登记的 `results.json` 取规范臂，拒绝重复的正式结果。运行时 sidecar 不能新增正式科学臂。Pareto 通用发现器认识完整的 `.tracks.runtime.json` 后缀。显式回执模式对同一臂的结果及正式 MOT 要求同一个任务回执，并核对 `--case`、development 角色、矩阵、基配置和序列策略的摘要。只有受信的正式 MOT 进入逐序列配对。紧凑包的嵌入指标仅作聚合补足。原始事件文件只有受信时才读取，紧凑的事件汇总来自各臂的 `results.json`。

本地可从 28 个 `results.json` 复算全部聚合排名及 8 对聚合差，并精确恢复 28 份冻结道路事件摘要。只有 9 个规范臂的独立 MOT 文件随交接发布。严格配对可重算 `e03_d1_bce_full`，其 n=100 序列等权 HOTA CI 为 [0.00519986, 0.01144060]。G3 指定的 selective corrected 与零外观 heuristic 也有两份原始 MOT，HOTA 的序列等权均值差为 0.00413294，区间 [0.00114342, 0.00793046]。逐序列名称与已有开发缓存审查一致，原始划分策略文件的字节仍缺失。

历史 E08 声明核验了 71 个回执输出。已核对其六个导出文件及矩阵、冻结门禁输入的摘要，E06/E07 已上传的 MOT、摘要和 AP 也能与相关回执对上。紧凑包未上传逐臂原始回执、原序列策略、预测/事件 JSONL、完整检测缓存及七对严格配对所需的部分或全部逐序列 MOT。无法直接重建原生预测与逐帧归因，无法把紧凑重解析当成具有原回执和数据隔离证明的重演。 [汇总和差值](PHASE0B_E08_COMPACT_REPARSE.json) · [历史裁决](../../research_handoff/v2_1_phase0b_20261204/audits/e08_scientific_adjudication.json)

### 门禁的可用解释

- **G1** 由历史 path B 通过。path A 的 HUMAN recall 0.404074 < 0.55，pedestrian AP50 0.419512 ≥ 0.40。两项都有工件，召回未达门槛。历史 `DETECTOR_REMEDIATION_REQUIRED=false` 是冻结逻辑的输出，本次下一阶段的工程优先级以直接检测证据决定。
- **G2** 历史 6 对校准比未校准改善，未有可信的校准 Attention 优于 heuristic 结论。离线仅能按原始逐序列输入独立复核其中 1 对，其余 5 对聚合差可复算。
- **G3** selective corrected 有 27,432/63,515≈0.4319 的 crop 比，35,866 个缺失查询，35,821 个缺失查询带历史，切片及有界质量条件通过。唯一失败条件是因果在线 Pareto 前沿。零外观 IoU 单独支配该臂。
- **G4** 历史 full heuristic 相对零外观 heuristic 的 HUMAN HOTA 改善约 +0.01302。相对零外观 IoU 则低约 0.00735。冻结过程缺少实际执行的 equal-count random，固定 4 个框的随机臂不合格。机器的效率候选循环只考察 E02，历史列表甚至包括 0 crop 的 IoU，不能单凭候选名单把改善归给外观。紧凑复算可以独立保留 full 对弱基线的子结论，不能重建其余缺失配对。
- **G5** 历史 G5A 两对 matched heuristic/appearance 恢复获正向支持。AssA 聚合差为 +0.01350、+0.01615，历史区间下界为 +0.00207、+0.00169。G5B 缺冻结要求的有效校准证据。紧凑包少两条 E05 Kalman 对照的正式逐序列 MOT，因此本地 G5A 为 INCONCLUSIVE，历史 G5A 的 PASS 作为已上传的研究证据保留。
- **G6** 保持关闭。实时 5 Hz / 150 ms 的性能结论无输入。现有毫秒数据属于 cache replay 处理计时；crop count 是工作量，实际 GPU 时间与实时交付分别测量。

## 3. Oracle 对照的限制

原始缓存的检测源为 YOLO11n COCO，640，检测分数下限 0.10，NMS IoU 0.70。E06 使用相同已记录 MOT cache SHA 的绑定配置，源码实际采用 A 的高阈值 0.50 和低阈值 0.10，`min_confidence_used=0.5` 一致。导出文中的 0.45 对应没有配置时的备用值。A 强制零外观 heuristic，低分框只能与符合门控的活动轨迹匹配，高分剩余框可新建，`confirm_hits=1`，名义上超龄 1.5 秒。最强 E02 采用 IoU 的不同门控。同一模型和缓存还意味着 NMS 与 COCO 类别约束已施加在 A、C1 和 C2 的上游。

| 臂 | 输入和操作 | HUMAN HOTA | TP / FN / FP |
| --- | --- | ---: | --- |
| A | 真实缓存高低分关联、预测/平滑及 tracker 生命周期 | 0.10368041 | 4,833 / 20,692 / 886 |
| B | 置信度 0.99 的 GT 框及真实 tracker，覆盖真值标注类别 | 0.32431339 | 25,499 / 26 / 26 |
| C1 | 逐帧、同类别、IoU ≥0.5 的匹配，仅分数 ≥0.50 的原始框；为匹配框写入 GT ID，未配框给单次预测 ID | 0.25095204 | 4,321 / 21,204 / 392 |
| C2 | 同上，删除未配框，作为去 FP 诊断 | 0.25241119 | 4,321 / 21,204 / 14 |

四臂官方结果的序列、帧范围及标注摘要一致，均为相同 100 个开发序列。A 可使用低分框延续轨迹，并有框平滑和在线取舍。C1 原始框无低分补配、平滑及生命周期。C1 相比 A 的 HUMAN 预测少 1,006 个，TP 少 512、FP 少 494。C1/C2 生成器报告 58,768 个全类别匹配框，并在 C1 保留额外 4,747 个未配框。C2 虽按生成器规则去 FP，官方 HUMAN 评测仍有 14 个 FP。B 同时移除了词表、漏检、NMS 和原检测的 FP/定位差异。这样得到的 C1−A=0.14727163 属于不对称的历史诊断，不能作为同一预测集“只替换 ID”的反事实，亦不能当作最强 E02 IoU 的可实现提升。Oracle 评测回执的输入摘要为空，输出记录有预测哈希；缺原始 tracks 时不能独立核验逐行对应。

另确认一个独立源码缺陷。Cache V2 写入 `frame.time_seconds`，旧 Oracle 读取 `frame.timestamp` 并回退为 0。两帧 CPU 反例按真实缓存形状传入 0 和 2 秒，阈值 1.5 秒，旧读法把两帧压成 0 秒，轨迹留下 ID 1；修复后超龄轨迹按时退出，后帧新建 ID 2。冻结 writer/reader 的契约冲突可复现。原 E06 某行的实际时间字段因缓存不在交接包无法逐条复检。当前改动只修未来运行的原生时间读取及缺失值门禁，历史 E06/E08 数字留存。重做变量受控 Oracle 需要新授权，首批检测对照不依赖其重跑。 [Oracle 源码](../../drivesense/v2/oracle_diagnostic.py) · [原始 E06](../../research_handoff/v2_1_phase0b_20261204/e06_oracle/oracle_summary.json)

## 4. 检测瓶颈的证据分级

**证据清楚。** E01B 的同类别同帧固定 IoU 诊断中，HUMAN 在缓存阈值 0.10 下匹配 10,314/25,525，未匹配 15,211；分数 ≥0.50 时仅 4,335/25,525。低分候选带来额外 5,979 个匹配。类别已知是重要约束。COCO 映射中没有 BDD rider 及 traffic sign，不能把 bicycle 或 motorcycle 当作骑行者。MOT 1,294 个 rider GT 在该映射中无对应提案。E07 AP 的有标注类别均值含 rider 8 框、traffic sign 338 框的 0 AP；行人仍有独立的低分和小目标问题。

**检测与跟踪的独立证据。** E07 为 100 关键帧、1,840 个 GT，使用同权重、独立低阈值 DET cache（0.001、640、NMS 0.70、max det 300）。官方 pycocotools 的跨类别 AP50 为 0.19665，mAP50–95 为 0.12087，small AP 为 0.01215，medium 为 0.12508，large 为 0.42626，AR100 为 0.20040。历史行人分项来自同一工件中的 NumPy 代理计算，128 个行人 GT 的 AP50 为 0.41951，57 个小行人 GT 的 AP50 为 0.12484、AP50–95 为 0.03676。V2.2 另外以同一缓存单独运行官方 pycocotools 行人 AP。宽口径 AP 与 MOT 实际起轨是不同指标。指定五个追踪臂的嵌入事件汇总都有同一行人分母 9,223，可信检测 5,168，缺失 4,055。IoU 臂另有 2,365 次关联失败、13 次定位失败。这些是事件口径，和 E01B 帧/目标计数分别统计。

**待验证和不可判。** 小目标占比、输入缩放、类别域差、后处理和模型容量均可能影响检测。现有数据不足以确认唯一原因。5,979 是低分候选在固定 IoU 口径下的边际覆盖，未持有原缓存、预测和逐帧事件时，不能逐项确定有多少被起轨阈值丢弃或经活动轨迹回收。现有缓存保存经过阈值、NMS、输出上限和目标映射的框及分数，无法复原阈值以下、被抑制或无映射的提案。已有 YOLO、RT-DETR 和 RF-DETR 适配，BDD 模式需有兼容类别顺序与合法权重。用同一权重提高输入分辨率可验证分辨率假设，无需新训练。更强同系列及道路专用模型需要先核实权重来源、数据和许可证，紧凑包无法证实现有这些资产。 [正式 E07](../../research_handoff/v2_1_phase0b_20261204/audits/e07_bdd_det_ap.json) · [缓存审查](../../research_handoff/v2_1_phase0b_20261204/audits/e01b_cache_audit_dev.json)

## 5. 最强 IoU 的实际执行和结论边界

| 臂 | HUMAN HOTA | AssA | DetA | IDF1 | IDSW | 编码框 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E02 零外观 IoU | 0.19166 | 0.24400 | 0.15256 | 0.18894 | 1,529 | 0 |
| E02 零外观 heuristic | 0.17129 | 0.19384 | 0.15384 | 0.16445 | 1,792 | 0 |
| E02 full heuristic | 0.18430 | 0.2233 | 0.1542 | 0.1803 | 1,744 | 63,515 |
| E05 uncertainty motion recovery | 0.19024 | 0.2384 | 0.1537 | 0.1880 | 1,684 | 31,464 |
| E04 window selective corrected | 0.18432 | 0.2239 | 0.1538 | 0.1802 | 1,651 | 27,432 |

两个零外观 E02 配置只相差 `tracker.association`。IoU 的 runtime 实际为 AdaptiveTracker，encoder、有效 scheduler 和 memory 为空，encoded crops 和 encoder calls 均为零。两种模式都在 Kalman 预测框上配对，使用类别一致限制、两阶段匹配和拒绝项，低分阶段都排除已丢失轨迹。IoU 的有效边用 `1−IoU`，最低 IoU 0.06，代价上限高分 0.65/低分 0.52。Heuristic 先通过 Mahalanobis 门控 13.28，融合重叠、运动及可用外观。缺少外观时用有限几何代价继续匹配；丢失轨迹要求 IoU 0.55 或足够外观相似度 0.82。Heuristic 可用外观时还存在相似度冲突门控，记忆比较与写入不会在真正无 encoder 的零外观臂凭空发生。名义的分数与生命周期是 high 0.50 / low 0.10、一次命中确认、1.5 秒超龄。

三帧最小例用同类 0.9 分数框，出现、空帧、水平位移 8 px 后重现，得到 IoU 0.42857。IoU 模式的 0.57143 代价接回 ID 1，heuristic 缺少恢复证据而新建 ID 2。该例证实两个分支是不同的预期算法。历史同开发集 post-hoc 对照中，IoU 相对零外观 heuristic 的 HOTA +0.02037、AssA +0.05016、IDF1 +0.02449、DetA −0.00128、IDSW 少 263。HOTA 序列均权 Δ0.01120、探索性 95% CI [0.00498, 0.01925]，31 胜/59 平/10 负。优势主要表现于身份关联指标，不能确定历史中门控解释了多少。与 full、E05、E04 的跨臂差同时含外观、调度或 V2 差异，无法把差值单独归因于外观。上一轮最强 IoU 参考在此开发集成立；外观是否能在更好的检测与合适的困难回合中提供增益，仍是可重开的假设。 [在线门控](../../drivesense/tracking/tracker.py) · [代价和运动恢复](../../drivesense/v2/tracker.py)

## 6. V2.2 决策与交付

首批采用 A0/B0 与 A1，以同一 YOLO11n 权重、同一零外观 IoU 和冻结后处理，独立验证输入尺度。A0 在与 A1 相同的测量模式重建参考，历史 cache replay 不用作新运行的时效对照。A2、A3 仅留为核实资产后可预登记的方向。关闭 B1 和 B2 的正式调度入口。现有 motion recovery 只在非 IoU、高分、motion-gate 被拒且当帧外观验证成功后解锁，单开开关不会让零外观 IoU 得到真正恢复，还会改普通边代价。若检测对照后仍有独立关联瓶颈，待审批的工作是单独设计并检验受控的轻量几何恢复，不能用简单改名发布结果。

保留现有 Watchdog、序列隔离、固定 TrackEval、可恢复流程和历史算法证据。新 Attention、复杂记忆、资源网络、道路融合、G5B、KITTI 与 Web/运维扩展暂停。使用公开现有 GT，零新标注和人工仲裁。开发集只能提供调试与选择证据；final 继续封存。运行真实时延、GPU 时间和 crops 分开记录，合成及 cache replay 状态独立标明。预检缺真实权重、完整标注/数据、固定 DET 子集和 TrackEval checkout 的服务器端现场确认。服务器执行仍需用户单独授权。 [设计](V2_2_DETECTOR_FIRST_DESIGN.md) · [正式候选矩阵](V2_2_MINIMAL_EXPERIMENT_PLAN.json) · [服务器执行入口](V2_2_SERVER_EXECUTION_PROMPT.md)

Windows 轻量回归共 32 项通过，覆盖 E08 规范发现、任务及输入绑定、清单篡改、Oracle 时钟、实际 CLI 解析和 V2.2 合成结果绑定。紧凑交接包按原始字节复核并离线重解析。提交和远程校验见交付回执。
