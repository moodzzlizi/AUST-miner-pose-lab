# AUST Miner Pose Lab：实验全记录与开发过程

**版本**：v1.1（2026-12-25）
**项目**：矿工姿态估计与不安全行为识别课程设计  
**仓库**：<https://github.com/moodzzlizi/AUST-miner-pose-lab>  
**定位**：课程设计 / 原型 Demo，不是生产级安全告警系统

> 这份文档记录“从课程要求到可运行软件”的完整过程，包括有效实验、负结果、数据清洗、协议修改、工程调试与最终取舍。所有结论都以仓库内的报告和 JSON 为证据；小数四舍五入可能有 ±0.01 的显示差异，权威值见链接文件。
>
> 最重要的三条口径：① 旧 test 在 v2 后被冻结，不再用于选参，v2 的模型选择依据是 clip 分组的三折 OOF；② D97 的 STGCN 是用户明确选择“综合指标优先”后的候选，原始预注册 G5 稀有类门限没有通过，不能写成通过；③ 关键点没有人工真值，报告不编造 PCK/OKS，检测/跟踪也没有 MOTA/IDF1 或 mAP。

## 0. 一页看完

- **题目起点**：原方案是“RTMPose 关键点 → 时序行为识别”。后确定用 CrowdPose 训练/复现 RTMPose-M 姿态基线，再用它给 DsLMF+ 的 miner_behavior 子集做 14 点骨架伪标注，训练单帧 MLP 和时序 STGCN 两套行为分类器。
- **最终链路**：
  1. **照片输入**：人体检测 → RTMPose-M 14 点 → 56 维单帧骨架特征 → MLP M0 × 3 种子 softmax 平均 → 8 类行为概率 + 演示风险分。
  2. **视频输入**：逐帧人体检测 → RTMPose-M → IoU/姿态一致性匹配的在线跟踪 → 同轨 8 帧窗 → STGCN D97 × 9（3 seed × 3 fold）softmax 平均 → 8 类行为 + 演示风险分；叠加逐帧骨架显示。
  3. **网页**：同源 FastAPI + 原生 HTML/CSS/JS/Canvas；官网式长滚动首页、六章内滚动开发日志、核心代码入口、API 文档、离线下载与 GitHub 链接。照片/视频上传始终在第一屏。
  4. **离线交付**：323.7 MiB 离线 zip（vendor + 检测器/RTMPose/最终权重 + 前端 + 样例）；不装 conda 本体。
- **最终权重**：照片 MLP α=0.35 全量 refit 3 个种子；视频 D97 的 3 seed × 3 fold 9 个最佳折模型。均在 research_v2/final/deliverables/。
- **可复现数字的源**：[FINAL_REPORT.md](../research_v2/final/FINAL_REPORT.md)、[final_summary.json](../research_v2/final/final_summary.json)、[DEMO_REPORT.md](../miner_system/DEMO_REPORT.md)。

### 最终指标速览（先看口径）

| 模型 / 配置 | 评估口径 | Acc | Macro-F1 |
|---|---|---:|---:|
| STGCN 旧正式 B0（seed 均值） | 旧 1936 窗的旧 test，**之后冻结** | 62.75% | 33.43% |
| STGCN NB0 基线 | 97 clip 三折 OOF | 58.49% ± 0.67pp | 36.44% ± 0.90pp |
| STGCN AUG 仅训练增强（v3） | 同折 OOF | 61.36% ± 1.46pp | 37.98% ± 1.29pp |
| **STGCN D97 AUG（最终选）** | 同 97 clip 的三折 OOF，7195 重叠窗 | **65.39% ± 1.16pp** | **39.57% ± 1.22pp**（mean-fold 39.52%） |
| MLP M0 初版 | 旧 107/23/23 clip split 的旧 test | 62.52% ± 0.76pp | 40.69% ± 1.35pp |
| MLP v2 基线 | 153 clip 三折 OOF | 58.66% ± 0.20pp | 39.24% ± 0.41pp |
| **MLP M0 + α=0.35 采样（最终选）** | 同折 OOF | 57.69% ± 0.24pp | **42.90% ± 0.13pp**（mean-fold 42.16%） |

**不能横向直接比较**：旧 test 与 v2 折的切分不同，STGCN 与 MLP 的样本单位也不同。有意义的比较只看同折、同协议的前后对。STGCN 改选的原始门限原本 FAIL；本次是用户复核后把“综合指标优先”作为新优先级，并非把失败改判为通过。详细门限和结果见第 7 节。

## 1. 课程要求 → 实际完成情况

| 课程/模型要求 | 本项目做了什么 | 状态与证据 |
|---|---|---|
| 非 LLM 课题至少复现基线，做可解释的改进/对比/消融 | RTMPose-M（CrowdPose 14 点）；MLP 基线→α=0.35 稀有类重采样；STGCN NB0→仅训练增强→D97 密窗；置信度门控/类权/TTA 等负结果 | 已做；权重、日志、指标均在仓库。RTMPose 的官方 CrowdPose AP 复测记录本地未归档，故不引用具体 AP |
| 保存训练日志、最佳权重、评估结果 | 每轮 history.csv / metrics.json / best_model.pth / run_config.json；运行汇总、OOF、混淆矩阵 | 见 research_v2/、stgcn_work/tuning_v3/、mlp_work/；最终 12 个权重在 final/deliverables/ |
| 数据来源、许可证、样本量、类别分布、预处理、划分 | 汇总见第 3、4 节；原始 CrowdPose 与 DsLMF 不随 Git 上传 | 数据来源链接与统计齐全；上游许可原文未逐项核验，不能声称“已获许可”，学术使用请以原发布页为准 |
| 视觉/行为指标：F1、混淆矩阵、适用时 mAP、Precision/Recall、速度 | 三类行为 F1、Macro-F1、Macro-P/R、逐类 support、混淆矩阵、参数、显存、推理时延均有；**没有**关键点 GT 的 PCK/OKS、没有检测 mAP、没有跟踪 MOTA/IDF1 | 行为分类已完成；关键点/检测/跟踪精度评估明确列为未完成 |
| 模型封装为可调用 API / 命令行，与软件界面解耦；启动脚本、环境、输入输出、资源说明 | FastAPI 10 条应用路径 + /docs；miner_demo.cli 的 serve/image/video/metadata；start_demo.cmd/ps1；README；model_card.json；实测 GPU 时延、显存 | 见第 9 节；服务可离线运行 |
| 资源需求：参数量、显存、FPS | MLP M0 16,456 参数 ×3；STGCN 2,631,328 参数 ×9；端到端与纯分类器前向分开报告 | 端到端照片约 0.25–0.56 s，24 帧视频多次单次读数约 8.7–12.6 FPS；波动取决于预热/并发/机器状态 |
| 视觉/业务系统演示 | 第一屏上传照片/视频；结果叠加 bbox/骨架、点置信度、行为概率、危险分、逐帧窗口，含官网式实验记录 | 第 9 节；截图在 docs/assets |

未交付的指标不冒充已交付：**无人工关键点标注，因此没有 PCK/OKS；检测器没有逐框 GT，因此没有 mAP；简单在线跟踪没有人工 MOTA/IDF1；风险分是配置化演示启发式，未经安全负责人确认。**

## 2. 开发时间线与团队

| 阶段 | 主要动作 | 产出/关键事件 |
|---|---|---|
| 需求拆解 | 对照课程要求；发现图片没有时间轴，不能拿同一张图复制 8 次冒充时序 | 照片用单帧 MLP，视频用 STGCN；两种入口并列 |
| 数据审计 | DsLMF 原 YOLO 标签、153 个文件前缀组、旧 split 泄漏、框完整性、类别分布抽查 | 写出审计结论；决定按独立 clip 重划，不用旧 val 做泛化证据 |
| 姿态基线 | CrowdPose 的 RTMPose-M top-down 14 点；输出 DsLMF 全量骨架 JSON | 原始 24,709 JSON；发现 4 no_valid_bbox 与 1 个与坏原标签冲突的 p61-1292 |
| STGCN 首轮 | 骨架合法 mask、跟踪、T8/s4 连续窗；B0/C1/C2 置信度门控 3 seed 30 epoch；旧 test 一次 | 1936 窗 / 97 clip；B0 最好但整体一般；C1/C2 未提升；出现明显过拟合 |
| 调参整改 | clip 分组三折 CV；标签平滑、温和类权、dropout、wd、左翻+左右点交换等；MLP 初版 M0/M1 | 仅增强 AUG 有效；MLP M0 优于门控 M1；旧 test 被永久退役 |
| 误差审计 | 混淆结构、逐 clip 集中度、置信度分层、3 seed 稳定度、旧 test 与 STGCN 对比 | lean_against↔standing 等边界误差最大；多数错误是三 seed 共同错误 |
| v2 预注册整改 | 不增外部数据；153 clip 三折对齐；稀有类采样；D97 密窗；后处理/阈值/TTA | MLP α=0.35 唯一过三 seed 门限；STGCN D97 整体提升但 G5 失败 |
| 用户优先级选择 | 用户明确“选择这个新权重”，按综合指标优先选 D97 | D97 9 个折权重；报告注明原始 G5 未过，非改判 |
| 系统集成 | RTMPose 适配、torchvision 检测器、在线 tracker、窗口装配、风险层、FastAPI、CLI、Canvas 前端 | 图片垂直切片→视频→官网长页→离线 zip；169 项输出校验、33 项官网 QA、11 单测、25 项离线校验 |
| GitHub 发布 | 整理记录、根 README、白名单、提交并推送 | 本文件与仓库 |

团队分工（按课程原稿/网页确认）：张子怡（框架与系统流程）、胡柳青（RTMPose 训练、伪标注与数据规范）、徐从东（STGCN/MLP 调试、数据接口、软件封装）、章舒彤（指标与对比）。多智能体流水线中另用 v2-protocol / v2-audit / v2-stgcn / v2-mlp / v2-data 五个角色，lead 负责总控、复核与交付。

## 3. 数据来源与许可边界

| 数据 | 用途 | 来源 | 备注/许可 |
|---|---|---|---|
| CrowdPose | RTMPose-M 姿态基线的训练/微调数据 | <https://github.com/Jeff-sjtu/CrowdPose> | 原始图片约 2.3GB；本地曾在 D:/kuangshan/crowdpose、crowdpose_annotations；**原始数据不随 Git 上传**；上游许可条款以官方发布页原文为准 |
| DsLMF+ miner_behavior 子集（原 YOLO 格式） | 14 点伪标注、单帧 MLP、STGCN 窗口的源数据 | Figshare DOI <https://doi.org/10.6084/m9.figshare.22654945.v1>；原文件 DsLMF.7z 约 24.42GB | 本地路径含空格的 miner_behavior _data2023_yolo；原图与旧 YOLO 标签不上传；**无额外数据新增**；学术研究用途，许可证请以 Figshare 原文为准 |
| 本项目生成的骨架 JSON / v2 窗口 / MLP 特征 | 训练、验证、复现 | 由上述 DsLMF 图片经 RTMPose-M 推理得到 | 含模型输出：不是人工关键点真值；派生特征数据小（约 30MB），可随仓库 |
| 20 照片 + 20 视频验收集 | demo 展示与验收 | 用固定 seed 从 DsLMF miner_behavior 中分层抽取；每项来自不同 clip | 与训练数据同源、可能是训练/调参见过的 clip，**不是独立测试集，不能报准确率**；H.264 8fps 只是编码时基，不是源 FPS |

### 3.1 类别顺序（全程固定，0 基）

| id | 原名/内部名 | 中文 |
|---:|---|---|
| 0 | walking | 行走 |
| 1 | sitting | 坐姿 |
| 2 | standing | 站立 |
| 3 | operation | 操作 |
| 4 | stoop | 俯身 |
| 5 | lean_against | 倚靠 |
| 6 | tumble | 摔倒 |
| 7 | climb_over | 攀爬 |

原 classes.txt 第 5 类写的是 “lean against”，后续 JSON/py 统一成 lean_against，id 不变。类别、点序、边、阈值等全写入 dataset_meta.json 和窗口元数据，不能只凭记忆重排。

## 4. 数据审计、清洗与窗口构造

### 4.1 原始 DsLMF 审计（先于任何训练）

- 原始：train 19,767 图、val 4,942 图共 24,709 张；153 个文件前缀组（p 前缀 148 组 19,871 张，zt 4 组 350 张，纯数字 1 组 4,488 张）。
- **旧 split 泄漏**：139/153 个 clip 同时有 train 和 val，24,667/24,709（约 99.8%）的图处在混合 clip 中；旧 val 不能做独立验证，必须按 clip 重新分组。后来 v2 也把旧 test 冻结。
- 原 YOLO 有效框共 28,284（旧 train 22,626 + val 5,658）。旧 train 类别框 [5302,2697,8751,418,1197,3706,290,265]，旧 val [1329,693,2201,105,290,928,69,43]（id 0..7）。operation 只有 9 个 clip、tumble 6 个、climb_over 26 个，是主要瓶颈。
- 坏输入：5 个乱码标签文件 p61-593、p68-38、p68-66、p70-11、p61-1292 共 6 行；另 5 个空标签文件不能当负样本；51 个框 x 越界、343 个框 y 越界，bbox 必须先 clip；图片有 8 种分辨率；10.8% 的框面积 <1%。YOLO 框不是“全场景所有人清单”（有的可见人未框），只能作为目标行为者候选。
- 文件名是断帧/连续性的唯一线索：整体相邻排序帧号差 1 占 89.6%，29/153 组全程连续，124 组有跳号。**文件名前缀=clip、后缀=frame 是根据命名与相邻图目视一致得出的假设，缺官方元数据/FPS 证实**；不能进一步声称帧号就是真实时间。
- 逐框的时序观察：153 clip 中 46 个单类别、107 个多类别；2029 张图同时出现不同类别框；相邻帧（frame gap=1）框 IoU≥0.5 贪心匹配率 91.5%，其中同类约 90.4%；同一序列的标签不能简单多数聚合。必须 track + 窗口标签，而不是 clip 标签。

### 4.2 冻结的骨架规范与异常处理

本地 [RTMPose骨架数据集规范.docx](../RTMPose骨架数据集规范.docx) 冻结了 14 点顺序（0..13）：
left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, top_head, neck。

14 条骨架边（双向、自环另由图卷积加）：(13,12),(13,0),(0,2),(2,4),(13,1),(1,3),(3,5),(0,6),(6,7),(7,1),(6,8),(8,10),(7,9),(9,11)，中心为 neck=13。该 14 边与 MMPose CrowdPose 官方 15 边不同，**训练/推理都按业务规范 14 边**。

- RTMPose 全量输出：24,709 JSON，其中 4 个 no_valid_bbox：p61-593、p68-38、p68-66、p70-11；p61-1292 反而 success 且多出 1 个 stoop 实例 —— 与原始坏标签矛盾。为防标签噪声，最终排除这 5 张：**24,704 图 / 28,284 实例 / 153 clip**。清掉 p61-1292 后 class 计数与原有效一致（train 22,626，val 5,658）。
- 逐点有效 mask：finite 且 0 ≤ x < W 且 0 ≤ y < H 且 0 ≤ conf ≤ 1；**不 clip 越界 conf**，无效点四通道置 0。全量初检有 111 个坐标越界点、45 个实例/50 个值 conf>1；mask 不参与定位精度结论。
- RTMPose 平均关键点 conf 约 0.415；≥0.3 约 65.4%，≥0.5 约 35.0%。v2 合法点中，train/val/test 平均 conf 分别约 0.4237/0.3701/0.4167，≥0.3 为 67.91%/56.85%/66.09%。**低 conf 的合法点继续保留**（作为软可靠性输入，不插值），invalid 才 mask 0。
- 重要声明：关键点无人工 GT，**无法报 PCK/OKS**；高 conf 不等于定位正确，valid_mask 的 99.96% 通过也只说明有限/范围合法，不是精度。
- 骨架权重：rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth，54,083,563 B，SHA-256 fd7041be5f9ebac8866e700fdfdc368aed543c5bf7483154eadd94d41fff016c。

### 4.3 STGCN v2 数据（最终训练输入）

1. 从文件名解析 clip_id 与原始 frame_id；
2. 每帧按检测框中心平移、sqrt(bbox宽×高) 缩放，得到 14 点 x,y；
3. 相邻帧用 IoU≥0.30 的候选边 + 0.10×姿态距离的 cost 做匈牙利匹配；若与备选配对的成本差 <0.05 则**歧义即断链**（不维持一个“猜测身份”）。只和上一帧匹配，掉帧/不清楚就新 track。**person_index 不是 track_id**。产出 1,908 条 track。
4. 窗口 T=8、stride=4：同一 track，窗口内每对相邻 frame_id 差严格 1，且 8 帧标签一致；不跨 clip、不插值、不把间隙压缩压平。拒绝统计：gap_rejected=1876、mixed_label_rejected=1354、short_tracks_skipped=1050、zero_valid_rejected=0；保留 **1,936 窗 / 97 clip**（末 56 个 clip 无合法窗：33 个最长同轨段不足 8 帧，11 个仅 gap 不连续，2 个仅 mixed_label，10 个两者都有）。
5. 张量 (N,4,8,14,1) = [x_std,y_std,confidence,valid_mask]；仅用训练部分 valid 点算 mean/std（按 fold refit；全量 refit 是另一视图）。低 conf 合法点保持 conf 通道，invalid 四通道 0。
6. 首轮三划分 clip 数 67/15/15，窗 1380/267/289；窗类计数见下表。triple split 在正式训练时使用，但**旧 test 后仅在旧 formal_v1 使用一次**；v2 开始不再用于选择。

| STGCN 划分 | 窗 | clip | 类别窗计数（0..7） |
|---|---:|---:|---|
| train | 1380 | 67 | [171,241,654,30,48,221,8,7] |
| val | 267 | 15 | [21,68,112,2,11,43,8,2] |
| test | 289 | 15 | [20,65,130,2,2,32,36,2] |

### 4.4 MLP 数据（56 维单帧实例）

- 从清洗后的 24,704 图/28,284 实例构造：14 点×(x_std,y_std,conf,valid_mask) 展平 56 维；每个实例一条，不要求 track。
- 使用 153 clip 分组三折。新 v2 三折 MLP 的 clip 数 51/51/51，val 样本 8,334/10,145/9,805，train 19,950/18,139/18,479；97 个共同 clip 与 STGCN 的三折分配逐 clip 对齐，其余 56 个新分配的 MLP clip 属于 153 clip 独有部分。旧 MLP 的 107/23/23（19,855/4,243/4,186）3-seed 结果只用于历史记录，之后不再选参。
- 原 28284 类计数（MLP v1 labels）：[6631,3390,10952,523,1487,4634,359,308]，train/val/test 的计数见 config 与 summary。全量 3seed refit 的类计数也同此。
- 每折标准化从逆缩放重新只按该折 train valid 点统计，防止把全量统计泄漏给验证折；旧 mlp_folds.json 1.98MB 和逐折统计均有记录。这是 v2 修复的一个隐蔽泄漏点。

### 4.5 数据恢复与“D97 密窗”

在 v2 审计后，数据恢复专门看了 56 个没有窗口的 clip，区分 short track / gap / mixed_label 并试生成候选窗口：D97=dense all-start（同 track、同标签、严格连续、所有起点），**7,195 窗 / 97 clip / 3.72× 窗数**，三折 2411/2313/2471，类计数 [730,1363,3457,122,207,1090,190,36]；原 1936 窗在 D97 中逐位相等。还有带 pad/gap 的候选 8,546 窗，但 padding 需要 mask 感知邻居、B0 不能用，不推荐；103 clip/7205 的扩展候选也未进入最终。**D97 只是同样 97 个 clip 的重叠窗，不是新独立 clip。**

## 5. RTMPose-M 阶段

- 任务：CrowdPose 14 点 top-down 关键点估计。输入 RGB 图像 + bbox xyxy；保持官方 RTMPose-M SimCC 结构（256×192，out_channels=14，flip test）。训练/权重由队友交付的 rtmpose-m_simcc-crowdpose_pt-aic-coco...pth，本地 strict load 成功；配置在 third_party/mmpose-main/mmpose-main/configs/body_2d_keypoint/rtmpose/crowdpose/rtmpose-m_8xb64-210e_crowdpose-256x192.py。
- 全量伪标注用 DsLMF 的 YOLO 框作为候选 top-down bbox；这不等于“检测器已完成”，也不代表框覆盖所有可见人。推理输出：image/split/status/image_width/image_height/keypoint_count=14/instances/person_index/bbox_xyxy/keypoints[14][x,y,conf]/mean_keypoint_score/invalid_label_lines/behavior_id/behavior_name/bbox_yolo_normalized。
- 报告统计：train 19,763 有实例（4 no_valid_bbox），22,627 实例；val 4,942 图 5,658 实例；清洗后删 5 张 28,284 实例。原报告 elapsed：train ~35.04s、val ~182.8s（原任务记录，不作在线吞吐）。
- 本工作没有拿到 CrowdPose 验证集 mAP/AP 的本地评测记录，也没有人工关键点 GT 的 PCK/OKS；**不把官方 model card 数字冒充本项目结果**。这是软肋，不是“已完成指标”。
- 在线推理接入：mmpose inference_topdown(model, BGRndarray, bboxes=xyxy ndarray)；本机 torch 2.13 的 weights_only=False strict load；与旧 JSON 对 p1-8 的 xy max diff 0.0、score max diff 0.000245，可视为重建训练时的同一预处理路径；单框和多框都可处理。

## 6. 第一轮 STGCN 与 MLP 结果（历史基线）

### 6.1 正式 STGCN：B0 / C1 / C2

- B0：官方 STGCN 风格模型，in_channels=4，num_class=8，V=14，T=8，graph=crowdpose14/uniform，edge_importance。参数量 **2,631,328**。4 通道含 conf+valid_mask。
- C1：置信度感知空间消息传递，r=mask×conf，边权乘 sqrt(r_i r_j) 后在目标邻居轴归一（等效列随机），低可靠性节点传递更少；同种子初始化；r=1 时与 B0 数值差约 1e-8。C2=C1 + 置信度加权全局池化。两者参数量与 B0 相同 2,631,328；这是可解释的消融。
- 首轮 3 模型 × seeds 42,43,44 × 30 epoch，AdamW lr=1e-3, wd=1e-4, batch 32, CE 无权重，val Macro-F1 选最佳，test 每模型只跑一次（旧 test）。
- 3seed 均值±sample SD：B0 val Acc .6492±.0022、MacroF1 .4117±.0149；C1 .6255±.0405 / .4003±.0384；C2 .6242±.0348 / .3995±.0165。test：B0 .6275±.0053 / .3343±.0151；C1 .6309±.0178 / .3229±.0073；C2 .5905±.0363 / .2912±.0116。
- B0_seed44（按旧 val 选）：val Acc .6479、MacroF1 .4282；test Acc .6228、MacroF1 .3452。test 逐类 F1 = [.6667,.7939,.7826,0,0,.4182,.1000,0]（operation/stoop/climb_over 0；tumble 36 个里仅 2 正确，23 个判成 lean_against）。**置信度门控 C1/C2 未提升**，是负结果，后不延续。
- 速度（插电后，torch.cuda.Event，仅 STGCN 分类前向）：B0 batch1 3.3727 ms/窗，batch32 10175 窗/s；C1 5.9232 ms / 5296 窗/s；C2 6.0897 ms / 5302 窗/s；batch32 稳态 allocated ~30/31.9 MiB。只是分类器，不是端到端。

### 6.2 第一轮调参 v3：正结果只有增强

初训 B0 后诊断发现严重过拟合。以 97 clip 三折 OOF 重新比较，seed42 预筛后对过线者补 43/44：NB0 OOF 58.49% Acc / 36.44% MacroF1；AUG（仅训练时水平翻转并交换左右关键点 id、σ=.01 坐标抖动、5% 有效关节四通道清零）OOF 61.36% / 37.98%，MacroF1 较 NB0 +1.54pp，Acc +2.88pp。AUG 成为本轮原预注册门限下唯一保留的调参基线。

被比较但未赢的方案（同套 97 clip 三折、同预算）：标签平滑 .05/.10；mild class weights（n_c^-0.5，均值归 1）；balanced 类权；dropout 0.3/0.5；wd 5e-4/1e-3；这些的组合；C1N/C2N 归一化置信度门控；later TTA。对应的 pooled MacroF1 例如 NB0 .3644、AUG .3798、AUG+LS.05+drop.3+wd5e-4 .3701。C1N/C2N 也未胜。旧的“训练集 Acc/Macro-F1”曾经在 dropout 的 train 模式下计算，不能和 eval 模式比；v3 起改用 eval-mode 重算，修正后的 AUG 9 个折最佳模型：训练折 Acc 84.64%、MacroF1 72.78% 对 OOF 61.36%/37.98%，说明泛化仍明显差。

### 6.3 MLP 初版 M0/M1

- M0：56 → 128 → 64 → 8（ReLU/BN/Dropout .3,.2），16,456 参数；M1 门控关节注意力 4,009 参数（同关节 4 维共享编码、valid-only masked softmax、log(conf+ε) logit bias、加权全局池），无偏置消融开关。
- 数据旧 split 107/23/23 clip（19,855/4,243/4,186 实例）；6 个 run，60 epoch，AdamW 1e-3、wd1e-4、batch128、无早停、deterministic；val Macro-F1 选最佳 6 个 val-best 只 test 一次。
- 结果（3seed 均值±SD）：M0 val Acc 61.67±0.39 / MacroF1 38.83±0.67；M1 val 58.82±0.37 / 32.72±0.94。M0 test Acc 62.52±0.76 / MacroF1 40.69±1.35；M1 test 56.70±0.94 / 31.86±0.56。按 val 选 M0_seed43：test Acc 63.2824 / MacroF1 42.2463。**M1 门控注意力未提升，是负结果**。
- 过拟合诊断：M0 3 个 val-best 模型在 eval mode 下训练集 Acc 70.24 vs val 61.67，MacroF1 61.27 vs 38.83；val loss 最低早于 val Macro-F1 最佳，best→60 val F1 平均 38.83→37.73，说明模型记住了稀有 clip。M0_seed43 的 operation F1 在 train .655 → test .340；tumble .532→.072、climb .255→0。旧 val/test 数字此后被冻结为历史，不再用于 v2 选参。

## 7. v2 预注册：多智能体分工与门限

v2 开工前先定协议，再并行：

- 角色：v2-protocol 管折划分/统计口径/门限；v2-audit 管误差；v2-stgcn 管时序密窗/采样；v2-mlp 管 MLP 新三折/采样；v2-data 管数据恢复；lead 管总控/后处理复核/最终交付。工作流约定见 [WORKFLOW.md](../research_v2/WORKFLOW.md)、[PROTOCOL.md](../research_v2/protocol/PROTOCOL.md)。禁止旧 test 选参；所有模型在同折、同预算比较；seed42 预筛通过才扩 43/44，禁止靠提高 epoch 追分。
- 153 clip → 3 折，每折 51 clip；验证窗/样本完全互斥。最终晋升用 **3 个种子的平均**：同一配置必须在 pooled OOF MacroF1 和 mean-fold MacroF1 均 ≥+2.00pp，≥2/3 折提升，pooled Acc 降幅 ≤1.00pp，并且至少一个稀有类（operation/tumble/climb_over）F1 ≥+5pp 且 recall 上升。seed42 只是预筛。
- 该协议在结果前写入文件，结果后不能改口径；verify_protocol.py 58/58 检查通过，oof_metrics.py 等自测 5/5，每折标准化交叉核对 maxdiff=0。

### 7.1 误差审计（不是“标签错了”的结论）

对 STGCN seed42 OOF 与 MLP M0_seed43 旧 test：STGCN seed42 OOF Acc 60.85%、MacroF1 37.61%、ECE .141、mean confidence .750；758/1936 错，top5 clip 错 46.57%、top10 clip 61.61%；13 个 clip 全错、17 个零错；506 track 中 154 全错（291 窗/38.39% 错）、198 全对。**最大混淆**：lean_against↔standing 234（30.9%）、walking→standing 94、sitting→lean_against 72、standing→walking 55、lean_against→sitting 44、sitting→standing 42、stoop→lean_against 28（top7=541/758=71.4%）。STGCN 的 operation recall=0（34/34 错）、stoop .115、tumble .250、climb .182；稀有错 136，占17.9%，其中108是三 seed 全错。MLP 的方向不同：tumble recall .038、climb 0，operation .340。

关键点质量分层：STGCN 的 mean keypoint conf 最低四分位错率 60.3% vs 最高 28.7%（AUC 0.361），但最低四分位只覆盖 38.5% 的错；也有 155 个高 conf 错例。混淆多为类边界/语义歧义（lean vs stand、walk vs stand），**没有人工 GT 不能把错例都称为错标**。ECE 显示 STGCN 严重过自信：置信≥.90 的 554 窗仍 20.45% 错；MLP M0_seed43 旧 test ECE .028。置信度可以用于拒识/复核，但阈值是 OOF 描述性实验，未被当成已验证安全阈值。

### 7.2 v2 数据恢复

97 clip 之外 56 clip：33 short track（最长同轨<8，T8 也救不了），6 个只错在 stride（dense 可找回 10 窗），剩 gap/mixed。数据恢复计算了 97 clip 的 dense D97 7195 窗并验证原 1936 窗逐位相同；还试了有缺帧 pad 的 8546 窗候选（B0 不适用）。证据：[report.md](../research_v2/data_recovery/report.md)、[summary.json](../research_v2/data_recovery/summary.json)。

### 7.3 MLP α=0.35：v2 唯一晋升

第一轮新三折 seed42：α=0.50 把 MacroF1 .3968→.4255 但 Acc .5889→.5643，Acc -2.46pp 超门限 → 不扩种。α=.75/1.0 也失败。第二轮测试 α=.25/.35 以及只上采样 operation/tumble/climb_over 的 targeted 候选；**α=.35 通过**，其余不通过。α=.35 的权重是 n_c^(-0.35)（按每折训练类计数），仅在 WeightedRandomSampler 训练内部有放回采样 num_samples=训练样本数，验证分布不重采样；模型/损失/epoch 均未变。最终三 seed 结果：

| 配置 | meanfold MacroF1 | pooled MacroF1 | Acc | 稀有类 F1（operation/tumble/climb） |
|---|---:|---:|---:|---|
| baseline | 39.46 | 39.24 | 58.66 | 19.72 / 13.91 / 0.41 |
| α=.35 | **42.16** | **42.90** | 57.69 | **30.69 / 24.46 / 9.51** |

Δmeanfold +2.70±0.19pp、Δpooled +3.67±0.29pp、ΔAcc -0.96±0.09pp（门限 ≤1pp，种子44 单独只差 0.064pp 失败，整体预注册因 seed42 通过且三seed均值通过而晋升；报告已逐项披露）。fold ΔF1 为 +3.31/+1.41/+3.38pp。三 seed 全部文件、OOF、逐折门限：[RESULTS_stage2.md](../research_v2/mlp/RESULTS_stage2.md)、[stage2/three_seed_gate_report.json](../research_v2/mlp/stage2/three_seed_gate_report.json)。

全量 153 clip 的最终 refit：每 seed 固定轮数取该 seed 三折 val-best epoch 的均值（seed42 50、43 50、44 43），保存 last checkpoints；只在全量 valid 点重算标准化（mean_x .001206、std_x .187524、mean_y -.116046、std_y .480502）。**全量 refit 指标 69.70% Acc / .651 MacroF1 是 in-sample fit，不是泛化成绩**；唯一泛化依据是上表 CV。REFIT_ALPHA035.md、validation_refit.json 与 final_summary.json 均有记录。

### 7.4 STGCN v2：整体指标提升，但原 G5 未过

(1) 原 1936 窗的 v2 全局重采样：seed42 试 α=.50/.75/1.0，均 FAIL（Acc 反而降 2–11pp，稀有类 F1 没有显著升；α=.50 F1 37.21，α=.75 38.36，α=1 35.62，baseline 37.61）；不扩 43/44。证据 [RESULTS.md](../research_v2/stgcn/RESULTS.md)。

(2) D97 密窗 + AUG（核心候选）：seed42 预筛通过、3 seed 均值也通过 G1–G4：D97 full 7195 窗 Acc 65.39±1.16 / pooled MacroF1 39.57±1.22 / meanfold 39.52±0.84，较同 D97 基线 60.86/34.88/34.76 提升 +4.53/+4.68/+4.76pp，3/3 折；在旧 1936 窗子集也提升（Acc 65.08 vs 61.36、pooled F1 40.59 vs 37.98、meanfold 40.14 vs 37.97）。**唯一失败 G5**：稀有类 3seed 平均 F1 Δ operation +1.76、tumble -7.43、climb -3.34（seed42 tumble 尚 +8.05，后两seed崩），没有稀有类达到 +5pp+recall升。按原预注册：**D97 promoted=false**。验证见 [RESULTS_DENSE.md](../research_v2/stgcn/RESULTS_DENSE.md)。

(3) D97 + α=.35 / targeted-three 的追加 screen：seed42 测试都只失败 G5（A α=.35 Acc 65.27/F1 38.38，rare op 1.05、tumble 10.46、climb 6.15；B targeted-three Acc 65.46/F1 39.93，rare op 2.02、tumble24.93、climb 8.22）。同样不扩 43/44，不晋升。证据 [RESULTS_SAMPLING.md](../research_v2/stgcn/dense_d97_sampling/RESULTS_SAMPLING.md)。

(4) **用户复核后的选择**：用户 m03144 明确说“可以，我选择这个新权重”，将“综合指标优先、稀有类暂不设硬门限”作为新的验收优先级，选 D97 AUG 9 个 best。**这是用户授权后的优先级变更，不是原门限通过，不抹掉 FAIL 记录**。映射见 [stgcn_D97_priority_selection.json](../research_v2/final/stgcn_D97_priority_selection.json)。实际交付权重：stgcn_D97_seed{42,43,44}_fold{0,1,2}_best.pth，9 个，无单个 all-97 D97 refit。

### 7.5 后处理/阈值/TTA：没有可推广收益

基于 seed42 同 OOF 搜索了 MLP probability/logit blending、阈值先验、STGCN 融合等。在“先用同 OOF 选 w → 再算”的乐观口径中，有组合看似达到门限；但用 leave-one-fold-out 元选择（fold-nested）审核后，MLP 最好 fusion Acc 差 1.0041pp 恰未过（甚至 0.0041pp 边缘失败），STGCN 差 0.16pp 未过，阈值候选无可靠选择。探针 TTA 明确有害（fold0 F1 39.4→36.6、α.50 43.3→41.9）。结论：**没有任何后处理/阈值/TTA 进入最终交付**；数字只是探索，不能宣称为新成绩。证据 [REPORT.md](../research_v2/postprocess/REPORT.md)。

## 8. 最终权重与可复现资产

**GitHub 上传目录建议**：最终权重 → research_v2/final/deliverables/；小特征窗口 → data/；网页与推理 → miner_system/miner_demo；不提交 raw data / .vendor / .torch_home / 所有 runtime/caches。

| 类型 | 文件（相对仓库根） | 数量/参数 |
|---|---|---:|
| 照片 MLP（final） | research_v2/final/deliverables/mlp_alpha035_refit_seed42_final.pth, ...seed43..., ...seed44... | 3×16,456=49,368 |
| 视频 STGCN（final） | research_v2/final/deliverables/stgcn_D97_seed42_fold0_best.pth ... seed44_fold2_best.pth | 9×2,631,328=23,681,952 |
| 旧 AUG 备选 | research_v2/final/deliverables/stgcn_AUG_all97_seed44_epoch24_last.pth | 1 个历史对照，不在 demo 中使用 |
| 结构定义 | miner_system/miner_demo/preprocess.py, classifiers/*.py | 14点、边、4/56维、风险映射 |
| 字节级清单 | research_v2/final/final_artifact_manifest.json | 16 项 + sha256 |

**最终 demo 实际加载的 STGCN 是 9 个 fold 模型，不是“一个全量模型”**：每个 fold 的标准化均值/方差不同，因此每个成员先用该 fold-train 的 mean/std 标准化，再 softmax 平均；不能拿 fold0 的统计跑所有 9 个模型。**9 个模型 ensemble 本身没有单独重测泛化分数**，页面显示的是历史 OOF 依据 + 真实 demo 输出，不冒充新独立 test。

## 9. 工程实现：从数据到界面的可替换模块

~~~
miner_system/miner_demo/
  config.py / configs/demo.yaml      配置、路径自动重定位、设备
  preprocess.py                     valid_mask、56维 MLP、4x8x14 STGCN、softmax
  vision/detector.py                PersonDetector（torchvision Faster R-CNN MobileNetV3 FPN）
  vision/pose.py                    PoseEstimator（MMPose RTMPose-M，14 点）
  vision/mmpose_bootstrap.py        vendor 注入、未用 mmcv ops 的推理隔离 stub
  tracker.py                        IoU .30 + .10 pose 距离匈牙利；歧义 .05 断链
  classifiers/mlp_classifier.py     MLPEnsemble（3 seed；全量 refit 标准化）
  classifiers/stgcn_classifier.py   STGCNEnsemble（9 成员；每 fold 标准化）
  risk.py                           RiskEngine 100 Σ p_c w_c；阈值 low/mid/high
  pipeline.py                       DemoRuntime：图片/视频全链路、时延/显存
  api.py                            FastAPI；/api/v1/...
  cli.py                            serve/image/video/metadata
  frontend/                         index.html + styles.css + app.js + site.css/site.js + favicon
  tests/test_core.py                11 项单元测试（CPU）
  model_card.json                   模型卡、CV 口径、参数量、限制
~~~

### 9.1 推理时实际数据流

- 照片：upload → RGB → PersonDetector（阈值 .30，max 8，NMS/containment 去重）→ RTMPose-M 逐框 14 点 → valid_mask → bbox中心/√面积归一 → 56 维 → 3 个 MLP softmax 平均 → 每个 person 的行为/风险；**返回 is_temporal=false，风险分可能 null（无有效点）**。没有 8 帧，不给 STGCN。
- 视频：逐帧检测→姿态→在线 tracker。**只有同一轨迹历史长度到 8、且此后每 4 帧（推理步长 config window_stride:1）才出窗口**。原训练 T8/s4 是采样训练窗，部署滑窗更密 stride 1，不改变单窗 T=8；没有 8 连续帧就返回 insufficient_temporal，不能拿单帧 MLP 冒充视频。每次窗口预测更新该 track 当前行为，展示 "旧窗+N帧" 与逐窗列表。
- 风险分：risk = round(100 × Σ_c p_c w_c, 3)，weights = walking .20 / sitting .15 / standing .10 / operation .45 / stoop .40 / lean_against .35 / tumble .95 / climb_over .85；阈值 25/50/75 为 low/medium/high/critical。**只是按行为标签贴权重的可解释规则，未经安全风险标定**；不把 softmax 置信度当危险概率。页面/报告多处有“非安全告警”标识与独立免责声明。

### 9.2 API 与 CLI

- 应用路径（10）：/、/docs（自动 OpenAPI）、/api/v1/health、/api/v1/metadata、/api/v1/model-card、/api/v1/jobs、/api/v1/jobs/{job_id}、/api/v1/jobs/{job_id}/result、/api/v1/jobs/{job_id}/input、POST /api/v1/analyze/image、POST /api/v1/analyze/video（此外 /static 是文档/前端静态）。POST 为 multipart 字段 file；jpg/jpeg/png/bmp/webp 和 mp4/avi/mov/mkv/webm；最大 100MiB。
- 返回顶层：schema_version、mode(photo|video)、status(completed/no_person/partial/insufficient_temporal)、class_names、keypoint_names、skeleton_edges、timings_ms、timings_ms_total、performance、warnings、risk_policy、job_id、artifact_paths。照片 person 的 behavior/risk 可能是 null；视频 frames[*].persons、tracks（窗口计数）、window_predictions（窗口明细）分开。/api/v1/jobs/{id}/result 持久化 JSON；API 文档页有 python/httpx 与 curl 调用示例和错误码表。
- CLI：python -m miner_demo.cli serve --port 8000；python -m miner_demo.cli image --input ... --out ...；video 同；metadata。
- 环境：D:/anaconda3.5/envs/stgcn/python.exe；Python 3.12.13，torch 2.13.0+cu126、torchvision 0.28.0+cu126、CUDA可用，RTX 4070 Laptop GPU（8GB）。FastAPI/uvicorn/python-multipart、numpy、scipy、PyYAML 等；MMPose 依赖隔离在 miner_system/.vendor。**不能**单纯 pip install 全量 requirements，因为 torchvision 原先 CPU 版 CUDA nms 会 NotImplementedError，已替换 cu126 wheel；外部依赖离线包含。完整版本见 miner_system/requirements-demo.txt 和 README。
- 启动：cd D:/kuangshan/miner_system 然后 .\start_demo.cmd（Windows PowerShell 调用 start_demo.ps1，自动打开 http://127.0.0.1:8000/）；或 Python -m uvicorn miner_demo.api:app。

### 9.3 v1.0.0 阶段实测与验收（历史快照，不当作全新泛化成绩）

- **v1.0.0 阶段快照（历史）**：单元测试 11/11；输出 validator 169/169（概率有限、softmax 和=1、argmax、risk 与阈值公式、14 点、窗口 = 同轨连续 8 帧与 per-frame 存在性 recount）；当时官网 CDP QA 36/36、console error 0；旧离线包内部校验 25/25；真实 CLI/HTTP/浏览器 photo 与 video 成功。当前 v1.1.0 的 37/37 与 29/29 见第 13 节。
- 样图 photo_12：2 人（P0 stoop 36.4%、P1 walking 77.5%），首次/再次运行 end-to-end 约 0.25–0.56s，报告值 535.512ms CLI；显存分配峰约 444 MiB。**这是同源数据演示，不报准确率**。
- video_10：24 帧、13 条 track（多数短噪声 track 无 8 帧）、15 个 window，主轨 T1 帧2–23、15 窗，最新窗索引16–23 判 standing 78.1%，提示风险 14.4；不同次读数 FPS 8.73/8.86/10.15/10.27/12.58，**有依赖热身/GPU 并发的波动**，不是稳定 SLA。峰值 allocated 约452MiB；端到端延迟含解码/检测/姿态/跟踪/分类。
- **v1.0.0 历史包**：miner_demo_offline_20261225.zip，339,373,595 B（323.6 MiB），SHA-256 0eb8a58d…（完整在 offline_bundle_summary.json）；6486 文件、**含 .vendor/.torch_home 但不含 conda 本体**、不含 raw 数据/runtime；当前 v1.1.0 的字节数与哈希见第 13 节，勿混用旧包。原包仍保留在 v1.0.0 Release 作历史。解压副本在 D:/kuangshan/_offline_smoke 移出后真实 cli metadata/image 成功，同图结果一致；config 自动把 D:/kuangshan 路径调到解压根。离线副本不能下载它自身（zip 指向原站下载目录）。
- **截图**：docs/assets 下 site_home/site_devlog_framework/site_devlog_metrics/site_code/site_api_docs/site_download/site_mobile_home 与 frontend_photo_result/frontend_video_result；旧 runtime 未随 Git。截图文件是验收的视觉记录，非独立证据。
- 浏览器的 1440×908 与 390×844 无页面级横向溢出（390px 时顶栏导航自身可横滚）；无自动登录/持久化/账号系统/RTSP 实时流（首版范围）。

## 10. 调试土化：改变过路线的问题与修正

| # | 现象/根因 | 修复/取舍 |
|---:|---|---|
| 1 | 旧 conda 4.5.11 没有 conda init/run 命令，PowerShell conda 不在 PATH | 用完整 python 路径；stgcn 环境独立 clone 后固定解释器；不升级旧 base |
| 2 | 旧 train/val 随机分帧导致 139/153 clip 跨 split，99.8% 图在混合 clip | 弃用旧 split，按 clip group 重划；旧 test 最终冻结 |
| 3 | 原标签有乱码/空文件，RTMPose 对 p61-1292 多出错误 instance | 隔离 4 no_valid_bbox + p61-1292，清洗后 24,704/28,284 |
| 4 | v1 首版 97clip 划分 train 缺 operation/climb；随机 split 不满足分类覆盖 | 换成 v3 clip 3 折 / v2 MLP 153 clip 三折；协议和覆盖率检查固定 |
| 5 | 第一版窗口 majority+purity/T16/s8 把稀有类筛没，不能 8 类训练 | 按规范改为 T8/s4、严格连续、窗内标签全一致；无用窗如实记录 |
| 6 | 跟踪后窗口 gap/mixed_label 被丢很多，怀疑跨 clip 拼接 | 不插值不跨 clip；做数据恢复分析，D97 仅在 97clip 内密窗，gap pad 不进 B0 |
| 7 | STGCN 初训 train 指标在 dropout train 模式计算，过拟合幅度曾夸大口径 | v3 起 eval 模式重算，报告值和旧值分开 |
| 8 | conf>1 / 越界坐标 / 非 finite 处理：clip 到合法范围会把坏点当正常数据 | v2 起 valid_mask=false，四通道置 0，不 clip conf；低 conf 合法点保留 |
| 9 | 逐折标准化错误会泄漏全量统计；MLP v1 用旧 train 统计对全量测试 | v2 每折仅 fit 训练折 valid 点重新 z-score，交叉验证 maxdiff=0 |
| 10 | C1/C2 置信度门控看似合理但门限下未赢；后期归一化/采样后仍不赢 | 作为可解释消融保留；不堆到最终模型 |
| 11 | 类权/标签平滑/dropout/wd/平衡类采样在测试的几种设置下不能带来一致提升（Acc 或稀有F1恶化） | 记为负结果；最终 MLP 用 α=.35 的温和过采样，STGCN 用增强 AUG |
| 12 | D97 3seed 总体提高但稀有类未过原 G5，seed42 的单独乐观没有复现 | 原预注册仍记 FAIL；经用户复核明确综合优先，才选 D97 并写清原因 |
| 13 | 后处理融合的“同 OOF 挑 w”有乐观偏差，fold-nested 复核未过；TTA 有害 | 全部拒绝进入最终；不把阈值判成安全依据 |
| 14 | 单帧 MLP 与 STGCN 数字被误拿来直接比 | 标明 split/sample unit 不同；只比较同折前后 |
| 15 | 推理加载 RTMPose ckpt 遇 torch 2.13 weights_only 默认 True 报 UnpicklingError | 显式 weights_only=False 后 strict 加载；mmpose/Mmengine mmcv-lite 缺 ops/依赖 → vendor 隔离并 stub 仅未用 mmcv.ops；从原推理 entry 调 predict 的 min diff 0.0 / 0.000245 对齐 |
| 16 | RTMPose 输入为 list 会与 inference_topdown 的 bbox batch 语义不符 | 传单个 HWC BGR ndarray + float32 Nx4 bbox，逐条返回；单/多框实测 |
| 17 | torchvision 0.28.0+cpu 的 torchvision::nms 在 CUDA 报 NotImplementedError | 换 torchvision 0.28.0+cu126，不换 torch；检测可跑 |
| 18 | 320 分辨率检测器 20 张照只有 8 张有人，并且检出很多嵌套重复框 | 换 FasterRCNN MobileNetV3 large FPN 全分辨率；增加 IoU .30 / containment .80 去重；scores .30, max8 |
| 19 | 旧 H.264 avc1 在 cv2 5.1 不可用、mp4v 浏览器兼容差 | 用 imageio-ffmpeg 的 libx264；8fps 只是编码时基并写清 |
| 20 | 新官网 favicon 404、下载 zip HEAD 404、下载 size 占位 | 加 favicon.svg；构建 zip；site.js HEAD 获取文档大小；QA console error 0 |
| 21 | 离线包解压到别处后配置路径仍指 D:/kuangshan；重定位没做之前会失败 | config.py 递归把 D:/kuangshan* 路径变量重定向到 WORKSPACE；解压副本实测；校验 25 项 |
| 22 | 自检 assertion 容差抓 1.24e-6 的 rounding 差；重构验证脚本自身 KeyError | 不放松模型一致性（max diff 0）；只调自检浮点容差到 1e-5 并重跑；报告真实数字 |
| 23 | Windows 字符串路径转义导致 OSError WinError123、旧 runner 停止/并发训练 | 改 forward slash；用 Python orchestrator 并发 6 个 GPU 进程，wall 从顺序 380+s 缩到 180s；失败/剩余任务有日志 |
| 24 | 页面 setMode 早退使 fileInput accept 未初始化；初次 QA 截屏滚不到 result | 改 state.mode=null 初始后 setMode；QA 暂停 smooth 滚动并等待；两次回归通过 |

## 11. 复现实验与演示

1. **直接看演示（最短）**：解压离线包 -> 双击 miner_system/start_demo.cmd 或 powershell -File miner_system/start_demo.ps1 -Port 8000 -OpenBrowser -> 浏览器 http://127.0.0.1:8000/。原始数据、训练脚本和模型说明在包里/仓库。
2. **不想装 conda**：离线包含 .vendor、.torch_home 的检测器权重、RTMPose 权重与 12 个最终权重，不包含 conda Python 环境（约5GB）。仍需要 Windows/CUDA 的本机 Python 环境；模型输入/输出和资源需求见 miner_system/README.md、model_card.json。
3. **重训 STGCN**：数据/消息/折卡见 data/stgcn_dslmf_v2、data/mlp_dslmf_v1、research_v2/protocol/mlp_folds.json；脚本在 stgcn_work/tuning_v3（训练器）、stgcn_work/prepare_data.py（数据），research_v2/stgcn（D97/采样）与 research_v2/mlp（三折）；精确命令、seed、epoch 写在各自报告，避免用默认值覆盖。
4. **重训 MLP**：research_v2/mlp/cv_train_mlp.py 或 train_mlp.py；输入 56 维，详见 preprocess.py；默认标准化、类序和文件名映射以 dataset_meta/summary 为准。
5. **验证**：python -m unittest miner_demo.tests.test_core；真实样例在 demo_samples/manifest.json；离线验证脚本与 QA 摘要放在 miner_system/runtime（未提交）/ docs 引用；端到端按钮见网站第一屏。

### 产物索引

- [research_v2/final/FINAL_REPORT.md](../research_v2/final/FINAL_REPORT.md)：最终决策、全部关键指标。
- [research_v2/final/final_artifact_manifest.json](../research_v2/final/final_artifact_manifest.json)：最终 16 个文件哈希与字节。
- [research_v2/protocol/PROTOCOL.md](../research_v2/protocol/PROTOCOL.md)：折生成、门限、OOF 口径。
- [research_v2/error_audit/audit_report.md](../research_v2/error_audit/audit_report.md)：误差分层、混淆、置信度。
- [research_v2/mlp/RESULTS_stage2.md](../research_v2/mlp/RESULTS_stage2.md)：MLP α=.35 三 seed 门限/稀有类。
- [research_v2/stgcn/RESULTS_DENSE.md](../research_v2/stgcn/RESULTS_DENSE.md)：D97 3seed/门限。
- [research_v2/postprocess/REPORT.md](../research_v2/postprocess/REPORT.md)：融合/TTA 负结果。
- [stgcn_work/tuning_v3/STGCN调参与整改_最终报告.md](../stgcn_work/tuning_v3/STGCN调参与整改_最终报告.md)：v3 全流程报告。
- [miner_system/DEMO_REPORT.md](../miner_system/DEMO_REPORT.md)、[miner_system/README.md](../miner_system/README.md)：部署、API、运行与验收。
- [miner_system/miner_demo/model_card.json](../miner_system/miner_demo/model_card.json)：UI 的模型卡数据。

## 12. 仍未完成 / 不建议夸大

- **检测 mAP、关键点 PCK/OKS、跟踪 MOTA/IDF1 未做**；没有逐框/关键点人工标注，故只能报行为分类 F1/混淆与系统时延。
- 行为分类 OOF MacroF1 仅约 40%，稀有类 recall/F1 仍低；危险分是演示启发式，无权作为真实安全告警、伤害概率、生产准入。
- 数据集是课程提供、同一矿道场景；没有新增外部数据。旧 split/test 的历史分数不能与 v2 3-fold 混着比较。
- 图像去噪/低质/遮挡和多人歧义仍会造成错误跟踪与漏检；没有规模化的 ID switch 指标，也没有模型置信校准正式流程。
- 照片没有时间轴，直接给单帧分类而不是 STGCN；给定视频若不足 8 个同轨连续帧，系统显式返回 insufficient_temporal。
- 本机只有 RTX 4070 Laptop 8GB 的单机实测；不同 GPU/并发下 FPS 需重测，不构成 SLA。
- GitHub Release v1.0.0 历史发布离线包 5 个分卷附件（part001–part005，合计 339,373,595 B）；各分卷 SHA-256、合并命令及完整压缩包 SHA-256 见该 Release 页面。当前版本为 v1.1.0（第 13 节）。仓库社交 preview、LICENSE 等仍可按需补充。

## 13. v1.1.0（2026-12-25）：复现指南、GitHub 目录链接与刷新离线包

- 新增 [docs/REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md)：三个模型的原始论文与正式引用、MLP M0 为本项目自建而非论文原版、CrowdPose/DsLMF+ 论文与官方数据地址、数据许可边界、环境与依赖安装、从原始数据到 MLP/STGCN/Demo 的复现命令、结果口径与限制。
- 官网 #code 的六个目录入口已接入真实 GitHub 仓库目录链接（vision、classifiers、frontend、stgcn_work/tuning_v3、mlp_work、research_v2/final）；顶部 GitHub 菜单、下载区 GitHub 卡、根 README 与两份 OFFLINE_README 均指向 <https://github.com/moodzzlizi/AUST-miner-pose-lab>，不再保留仓库链接占位。
- 同一路径的离线包刷新为 v1.1.0：339,395,257 字节，SHA-256 97de74b0e6dd4e49eb1dd44f80aa973e9e9aba8acf43dcdc2535a21f2fd67cc6，6,489 个条目，解压后 481,819,358 字节；包含新增的指南/README 与刷新后的 HTML。离线验证 29/29，官网 CDP 验收 37/37、console errors 0；1024px/390px 无页面横向溢出。
- 新的 **GitHub Release v1.1.0**：<https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v1.1.0>。请使用 v1.1.0 的 5 个分卷和随附指南；v1.0.0 及其旧包哈希只作历史记录，不再是当前下载。
