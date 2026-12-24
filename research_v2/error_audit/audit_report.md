# v2-audit 误差审计报告

- 生成日期：2026-12-24
- 审计者：v2-audit（只写 `research_v2/error_audit/`；未改标签、原始数据、旧 run；未启动任何新训练）
- 主审计对象：STGCN AUG 三折 OOF，seed42（97 clip / 1936 window）
- 对照：MLP M0 seed43 旧 test（4186 样本 / 23 clip）；旧 test 仅作历史对照，不用于任何选择
- 所有路径相对 `D:\kuangshan\research_v2\error_audit\`，除非写明绝对路径

## 0. 结论摘要（先读）

**总体**：STGCN seed42 OOF 错 758/1936（错误率 39.15%），Acc 0.6085、Macro-F1 0.3761、ECE 0.1414；MLP seed43 旧 test 错 1537/4186，Acc 0.6328、Macro-F1 0.4225、ECE 0.0284。两个模型的数字与 WORKFLOW 冻结基线一致（STGCN 三 seed Acc 61.36±1.46 / Macro-F1 37.98±1.29；MLP 旧三 seed Acc 62.52±0.76 / Macro-F1 40.69±1.35）。

**主要归因假设（均有证据，但除注明外不是因果结论）**：

1. **大类姿态边界/定义歧义是最主要的误差面（强）**：lean_against↔standing 双向 234 例（占全部误差 30.9%）；walking↔standing 149 例（19.7%）；sitting↔lean_against 116 例（15.3%）。7 对主要大类边界对合计 541/758 = **71.4%** 的误差。contact sheet 中高置信错例的骨架多数完整、关键点置信度高、姿态本身合理，更像连续姿态的窗级定义边界，而不像关键点检测崩坏。**无人工 GT，不能据此声称标签错误。**
2. **稀有类接近塌缩，且不同模型塌缩的类不同（强）**：STGCN seed42：operation 34/34 全错（三 seed 全错，recall 0）；stoop 54/61 错（recall 0.115）；tumble 39/52 错（recall 0.250，但三 seed 波动大 0.250/0.442/0.558）；climb_over 9/11 错。稀有类合计 136 个错例 = 全部误差的 17.9%，其中 108/136（79.4%）三 seed 全错。MLP 的 tumble recall 仅 0.038、climb_over 为 0；operation 反而 0.340。
3. **误差高度向少数 clip / track 聚集（强）**：错误最多的 5 个 clip 占 46.57% 误差，前 10 个占 61.61%；13 个 clip 全错（其中 10 个只有 1 个 window），17 个 clip 零错。506 个 track 中 154 个全错（291 window，= 全部误差 38.39%），198 个全对；更长的 track 错误率更低，短 track 更高。
4. **关键点质量是显著的风险调节因子，但不是主因（中）**：mean keypoint confidence 最低四分位误差率 60.3%，最高四分位 28.7%（AUC 0.361）；中心帧 mean conf：55.2%→29.8%。但最低四分位只贡献 292/758=38.5% 的误差，且 155 个高置信（≥0.90）错例的骨架多数看起来清楚。运动/倾斜（mean_body_disp AUC 0.620、bbox_aspect 0.630、mean_disp 0.605、torso_lean_deg 0.566）与误差更相关；bbox 面积、实例重叠几乎无单变量信号。
5. **STGCN 置信度严重过度自信，不能直接当正确率（强）**：ECE 0.141；置信度 ≥0.90 的 554 个窗口只有 72.0% 正确（155 个错，占全部误差 20.45%）；[0.90,0.95) 准确率 69.7% 反而低于 [0.80,0.90) 的 73.4%；[0.95,0.99) 只有 69.2%。50.7% 的错误给正确类概率 <0.10。MLP 校准好得多（ECE 0.028，最高置信分箱准确率 98.5%）。
6. **seed 不稳定占约三成（强）**：三 seed 全对 883（45.6%）、全错 472（24.4%，占 seed42 错误的 62.3%）、不稳定 581（30.0%，1–2 个 seed 对）；两两错误 Jaccard 0.578–0.600。三 seed 多数投票诊断：Acc 0.6441、Macro-F1 0.3944（相对三 seed 平均 0.6136/0.3798 提高 +1.46pp Macro-F1），仍留下 689 错。
7. **跨模型只有部分共享困难（中）**：STGCN 的 289 个 v2-test 中心窗口能 100% 与 MLP seed43 旧 test 同中心样本匹配（bbox 完全一致、y_true 相同）。其中 STGCN Acc 0.6263，MLP 同中心 0.6990，预测一致率 57.8%，同对 144、仅 STGCN 对 37、仅 MLP 对 58、都错 50（17.3%）。说明集成/模型互补有空间，也存在共同困难；该 289 子集不是完整评测集。

**最优先建议**：先处理大类边界与稀有类（采样/类别权重/按类阈值，v2-stgcn 的稀有类采样实验）；对 STGCN 做折内温度标定并停止用未标定的 conf≥0.9 做 auto-accept；把高置信边界错例交人工定义复核（只复核、不改标签）；3-seed 集成与方差并行报告；低关键点质量窗口做 sample weighting 或拒识路由。完整建议见第 8 节。

---

## 1. 审计范围、数据与验证

### 1.1 主模型与预测来源

| 模型 | 数据 | 规模 | 说明 |
|---|---|---|---|
| STGCN AUG seed42（主） | `cv_grid1/AUG` 三折 OOF | 1936 window / 97 clip；fold0/1/2 = 650/639/647 | 三折 clip-grouped；seed42 先验主 seed |
| STGCN seed43/44 | 同上 | 各 1936 / 97 | 仅用于 seed 稳定性；不用于挑 seed |
| MLP M0 seed43（对照） | `formal_v1/M0_seed43` 旧 test | 4186 样本 / 23 clip | 旧 test 只作历史对照，不参与选择 |
| MLP seed42/44 | 同上 | 各 4186 / 23 | 仅作稳定性 |
| MLP seed43 的 v2-test 子集 | 同上，`in_v2_window_clips==1` | 3938 / 15 | 仅作参考（不是新评测集） |

**预测来源与核对**（`prediction_extraction_manifest.json`）：STGCN 从 `cv_grid1/AUG/fold*/best checkpoint` 重载、对折 val 窗推理，逐折复现的 accuracy / macro-F1 与已保存的 fold 指标完全一致，`reload_check_metrics_match=True`；MLP 从 `mlp_work/runs/formal_v1/M0_seed*/best_model.pth` 对旧 test 重算，与已有 `eval_test_predictions.npz` 的指标一致。未训练任何新模型。

### 1.2 对 `window_id` 与原骨架的核对

- `replay_tracker.py`：由 97 个 clip 的原骨架 JSON 重放 1936 个 window，覆盖 23892 个有效帧实例 / 27426 个实例；窗口元数据（clip/track/frames/center/start/label/mean_conf/valid_ratio）与 fold val_data 集合完全一致，**mismatch=0**。
- `window_instance_map.jsonl`：每个 window 映射到中心帧原实例（`center_orig_index` = MLP 的 `instance_index`；`center_person_index`、bbox、center_mean_conf、track_len 等）。
- `stgcn_window_geometry.csv` + `stgcn_window_quality_features.csv`：1936 行几何/质量特征；`center_conf_foldarr` 与 fold val_data 的 center mean conf **最大绝对差 0.0**。
- contact sheet 中 48 个 tile 都由 `center_stem` + `center_orig_index` 回查原图/Skeleton JSON 渲染；bbox_w/h 与审计表差 <3px、mean kp score 与 `center_mean_conf` 差 <1e-3（脚本内 assert）。

### 1.3 排序与 tier 定义

- 主排序：seed42 错误按 `model_conf` 降序、再按 `margin` 降序，`priority_rank` 1…758。
- tier：A = conf≥0.90（155 个）；B = [0.80,0.90)（85）；C = [0.70,0.80)（129）；D = [0.50,0.70)（243）；E = <0.50（146）。
- `error_cases_stgcn_seed42_top200.csv` 即 all758 的前 200 行：155 个 A + 45 个 B，其中 165 个三 seed 全错。`error_cases_mlp_seed43_top200.csv` 同理。

### 1.4 术语（避免混淆两种 confidence）

- `model_conf`：分类器对预测类的最大 softmax 概率（本文的“置信度”默认指它）。
- `mean_conf`：RTMPose 14 个关键点在组成该 window 的帧上的平均 keypoint score；`center_mean_conf` 是中心帧均值；`center_valid_joints` 是中心帧有效点数。二者都是关键点质量，不是分类置信度。
- `mean_disp` / `mean_body_disp`：window 内中心帧相对首尾的归一化位移/躯干位移（bbox 归一化），不是光流。`torso_lean_deg` = 躯干与竖直夹角绝对值；`bbox_aspect` = h/w（越大越高瘦）。
- `near_label_switch`：同一 track 内在中心帧前 8 帧至后 8 帧范围内存在另一 label 不同窗口的起始（共 27 个 window，小样本，仅作提示）。
- `window_pos_in_track`：only/first/last/interior。

---

## 2. 总体指标

| model | n / clips | Acc | Macro-F1 | Weighted-F1 | Balanced Acc | NLL | Brier | ECE | mean conf | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| STGCN seed42（主） | 1936 / 97 | **0.6085** | **0.3761** | 0.5999 | 0.3534 | 1.491 | 0.583 | **0.1414** | 0.7499 | 758 |
| STGCN seed43 | 1936 / 97 | 0.6023 | 0.3691 | 0.5978 | 0.3765 | 1.489 | 0.592 | 0.1690 | 0.7713 | 770 |
| STGCN seed44 | 1936 / 97 | 0.6302 | 0.3941 | 0.6224 | 0.4054 | 1.443 | 0.563 | 0.1498 | 0.7799 | 716 |
| MLP seed42 oldtest | 4186 / 23 | 0.6252 | 0.4001 | 0.6030 | 0.4302 | 1.104 | 0.499 | 0.0387 | 0.6397 | 1569 |
| MLP seed43 oldtest（对照） | 4186 / 23 | **0.6328** | **0.4225** | 0.6151 | 0.4417 | 1.102 | 0.498 | **0.0284** | 0.6318 | 1537 |
| MLP seed44 oldtest | 4186 / 23 | 0.6175 | 0.3981 | 0.5997 | 0.4267 | 1.095 | 0.500 | 0.0272 | 0.6246 | 1601 |
| MLP seed43 v2-test 子集 | 3938 / 15 | 0.6404 | 0.4264 | 0.6229 | 0.4487 | 1.077 | 0.488 | 0.0314 | 0.6370 | 1416 |

- STGCN 三 seed 平均：Acc 0.6136±0.0146，Macro-F1 0.3798±0.0129（= 冻结基线 61.36±1.46 / 37.98±1.29）。
- MLP 三 seed 平均：Acc 0.6252±0.0076，Macro-F1 0.4069±0.0135（= 冻结基线 62.52±0.76 / 40.69±1.35）；两模型数据/折不同，**不能直接比大小**。
- 逐折（seed42）：fold0 Acc .628 Macro-F1 .363 错 242 均值置信 .671 ECE .044；fold1 .657/.431/219/.793/.143；fold2 **.541/.342/297/.786/.248**。fold2 最差且最过度自信；折间波动明显。

---

## 3. 错误结构：类别与混淆对

### 3.1 STGCN seed42 各类别（按 support 降序）

| class | support | errors | err_rate | recall | precision | F1 | pred_count | 最常被误判为 |
|---|---|---|---|---|---|---|---|---|
| standing | 896 | 189 | 21.1% | .789 | .701 | .743 | 1008 | lean_against 114 |
| sitting | 374 | 137 | 36.6% | .634 | .750 | .687 | 316 | lean_against 72 |
| lean_against | 296 | 190 | 64.2% | .358 | .297 | .325 | 357 | standing 120 |
| walking | 212 | 106 | 50.0% | .500 | .613 | .551 | 173 | standing 94 |
| stoop | 61 | 54 | 88.5% | .115 | .194 | .144 | 36 | lean_against 28 |
| tumble | 52 | 39 | 75.0% | .250 | .302 | .274 | 43 | standing 18 |
| operation | 34 | 34 | 100% | .000 | .000 | .000 | 0 | standing 20 |
| climb_over | 11 | 9 | 81.8% | .182 | .667 | .286 | 3 | lean_against 3 |

注：`pred_count` 是模型预测为该类的窗口数；operation 一次都没被预测过。三 seed recall 均值（seed42→44）：walking .511±.037、sitting .678±.041、standing .773±.026、lean_against .347±.012、stoop .120±.010、tumble .417±.155、operation 0、climb_over .182。

MLP seed43 旧 test 各类 recall / F1：walking .633/.617、sitting .848/.740、standing .739/.740、operation .340/.340、stoop .453/.389、lean_against .482/.482、tumble **.038/.072**、climb_over **.000/.000**。MLP 的 tumble 几乎全被预测成 walking(67)/sitting(64)/lean_against(38)/stoop(22)；operation 反而比 STGCN 好得多（.340）。两模型“哪一类塌缩”并不相同。

### 3.2 主要混淆对（STGCN seed42）

| # | true → pred | n | 占该 true 类比例 | 占全部误差 |
|---|---|---|---|---|
| 1 | lean_against → standing | 120 | 40.5% | 15.8% |
| 2 | standing → lean_against | 114 | 12.7% | 15.0% |
| 3 | walking → standing | 94 | 44.3% | 12.4% |
| 4 | sitting → lean_against | 72 | 19.3% | 9.5% |
| 5 | standing → walking | 55 | 6.1% | 7.3% |
| 6 | lean_against → sitting | 44 | 14.9% | 5.8% |
| 7 | sitting → standing | 42 | 11.2% | 5.5% |
| 8 | stoop → lean_against | 28 | 45.9% | 3.7% |
| 9 | operation → standing | 20 | 58.8% | 2.6% |
| 10 | tumble → standing | 18 | 34.6% | 2.4% |
| 11 | stoop → sitting | 17 | 27.9% | 2.2% |
| 12 | tumble → lean_against | 14 | 26.9% | 1.8% |

聚合：lean_against↔standing 234（30.9%）；walking↔standing 149（19.7%）；sitting↔lean_against 116（15.3%）；三者合计 499（65.8%）。完整矩阵见 `confusion_matrix_stgcn_seed42_counts.csv` / `_row_normalized.csv`；MLP 的见 `confusion_matrix_mlp_seed43_*.csv`。MLP 主要对：walking→standing 274、standing→walking 253、standing→lean_against 124、lean_against→sitting 113、lean_against→standing 108、tumble→walking 67、tumble→sitting 64。

**证据解读**：这两张矩阵的共同主角是 standing / walking / lean_against / sitting 四个大类且互为近邻；姿态连续、时间窗任选一个瞬间，标签更多落在“持续行为/状态”上。很多错误相互镜像，说明不是单纯类别频率导致的偏向某一边。支持“类别定义/边界附近的不可辨识性 + 窗级标签”的假设（H1），但**不能证明**具体窗口标签错。

---

## 4. 误差集中度：clip、track、稀有类

### 4.1 clip 集中度（STGCN seed42）

| clip | fold | windows | errors | err_rate | 占全部误差 | 主导真实类 | 最多混淆 |
|---|---|---|---|---|---|---|---|
| numeric | 2 | 295 | 172 | 58.3% | 22.7% | standing 30.5% | lean_against→standing 41 |
| p28 | 0 | 193 | 53 | 27.5% | 7.0% | standing 93.3% | standing→lean_against 20 |
| p61 | 1 | 118 | 49 | 41.5% | 6.5% | standing 51.7% | walking→standing 10 |
| p208 | 2 | 108 | 45 | 41.7% | 5.9% | sitting 44.4% | standing→lean_against 11 |
| p30 | 0 | 70 | 34 | 48.6% | 4.5% | standing 55.7% | standing→lean_against 7 |
| zt1 | 0 | 36 | 29 | 80.6% | 3.8% | tumble 100% | tumble→standing 16 |
| p209 | 1 | 73 | 24 | 32.9% | 3.2% | sitting 48.0% | standing→lean_against 13 |
| p214 | 1 | 62 | 23 | 37.1% | 3.0% | standing 48.4% | standing→lean_against 12 |
| p210 | 1 | 76 | 21 | 27.6% | 2.8% | standing 52.6% | sitting→lean_against 10 |
| p211 | 0 | 57 | 17 | 29.8% | 2.2% | sitting 54.4% | lean_against→sitting 4 |

- **top5 clip 占 46.57%，top10 占 61.61%** 的全部误差。13/97 clip 全部窗口都错（其中 10 个只有 1 window、3 个 2 windows，样本太小，不要过度解读“clip 特性”）；17/97 clip 零错；clip 错误率 mean .4098, sd .3174。
- 错误率最高（≥10 windows 中）：zt1 .806、p84 .700、p64 .692、p215 .600、numeric .583、p203 .538、p223 .524、p202 .500、p27 .500、p189 .500、p30 .486。zt1 的 29 错全是 tumble；zt2 8 window 错 7（87.5%，tumble 主导）。
- MLP 也同样集中：p29 598/257、zt1 212/202 (.953)、p209 719/197、p210 820/189、p152 504/183、p84 212/116 (.547)。MLP 前 5 clip 占 66.9% 误差。

### 4.2 track 集中度（STGCN seed42）

- 506 个 track：154 个**全错**（291 window，= 全部误差 38.39%）；198 个全对；75 个 track 是多标签（track 内出现不同 label）。
- 平均 3.83 window/track，最长 45 window。`track_n_windows`=1 时错误率 47.6%（206 窗），2–3 是 41.8%，4–7 是 41.1%，8+ 是 34.8%（853 窗）。
- 75 个多标签 track：`track_n_labels` 2+ 错误率 40.0% vs 1 的 38.7%（几乎无差异）。`near_label_switch` 的 27 个窗口错误率 **66.7%** vs 其他 38.8%（小样本）；window 位置 only .476 / first .420 / last .450 / interior .353 — 边缘窗口更难，提示上下文截断，但幅度中等。
- 备注：`track_len`（帧）均值 correct 87.9 vs error 75.3（AUC 0.452，弱）；不要把“长 track 更容易”理解反了，短 track 更容易错。

### 4.3 稀有类误差清单

**定义**：稀有类 = operation、stoop、tumble、climb_over。逐例清单：`rare_class_errors_stgcn_seed42.csv`（136 行，全部为 STGCN seed42 错误，按总体 priority_rank 排序）与 `rare_class_errors_mlp_seed43.csv`（373 行）。汇总：`rare_class_summary_stgcn.csv` / `rare_class_summary_mlp.csv`。

| class | support | STGCN errors (recall) | 3seed 全错 | n_clips / n_tracks | top 混淆 | top3 clip 误差占比 | MLP recall |
|---|---|---|---|---|---|---|---|
| operation | 34 | 34 (0.000) | 34 | 5 / 16 | standing 20 (58.8%) | 94.1% | .340 |
| stoop | 61 | 54 (0.115) | 46 | 17 / 32 | lean_against 28 (51.9%) | 50.0% | .453 |
| tumble | 52 | 39 (0.250) | 19 | 3 / 11 | standing 18 (46.2%) | 100% | .038 |
| climb_over | 11 | 9 (0.182) | 9 | 5 / 5 | lean_against 3 (33.3%) | 88.9% | .000 |

- 稀有类错例占全部误差 17.9%（136/758），其中 108 个三 seed 全错（79.4%）；平均分类置信：operation .851、tumble .681、stoop .669、climb_over .610。**operation 的错是“高置信地错”**。
- operation：34/34 错，预测 standing 20 / lean_against 9 / walking 3 / sitting 2；28 个来自 **numeric** clip，5 个 clip 中 top3 占 94.1%。
- stoop：54 错，预测 lean_against 28 / sitting 17 / standing 6 / tumble 2 / walking 1；分布最散（17 clip），但 p61 有 8 个、p211 6、p214 4。
- tumble：39 错；**zt1 29 个、zt2 7 个、zt5 3 个**（top3 clip=100%）；3-seed recall .250/.442/.558 波动很大，不要只看 seed42 的 .250 或单 seed 的 .558。
- climb_over：只有 11 个 window、5 clip、5 track；9 错，p28 占 6；预测分散（lean 3、stoop 2、其余 1 个），不存在稳定的替代类。
- MLP 稀有类错 373 个：tumble 204 个（197 来自 zt1，pred walking 67 / sitting 64 / lean 38 / stoop 22）、stoop 82、climb_over 54（p152 28、p209 13、p210 7）、operation 33（32 来自 p29）。**同一个类在 STGCN 和 MLP 上表现可以相反**：tumble STGCN recall .25 vs MLP .038；operation STGCN 0 vs MLP .34。

**稀有类误差清单 Top 10（STGCN seed42；rank = 全错例 priority_rank，conf = model_conf，seeds = 三 seed 中猜对个数）**

| rank | window_id | true→pred | conf | seeds | tier |
|---|---|---|---|---|---|
| 144 | p31#t0010__f339-346 | climb_over→standing | .912 | 0/3 | A |
| 186 | p28#t0025__f295-302 | climb_over→walking | .861 | 0/3 | B |
| 211 | p152#t0045__f550-557 | climb_over→sitting | .831 | 0/3 | B |
| 226 | p208#t0024__f341-348 | climb_over→tumble | .811 | 0/3 | B |
| 627 | p28#t0025__f331-338 | climb_over→lean_against | .488 | 0/3 | E |
| 651 | p28#t0025__f311-318 | climb_over→lean_against | .458 | 0/3 | E |
| 657 | p28#t0025__f303-310 | climb_over→stoop | .454 | 0/3 | E |
| 737 | p28#t0025__f299-306 | climb_over→lean_against | .346 | 0/3 | E |
| 746 | p28#t0025__f307-314 | climb_over→stoop | .332 | 0/3 | E |
| 2 | numeric#t0178__f6478-6485 | operation→walking | .998 | 0/3 | A |

（完整 136 条见 CSV；`rare_class_errors_stgcn_seed42.csv` 保留全部逐例字段，包括 alt 预测、seed_preds、平均关键点质量、位移、倾斜、clip、原图/骨架索引。）

---

## 5. 置信度分箱、校准与操作点

### 5.1 STGCN seed42 置信度分箱

| model_conf 分箱 | n | errors | accuracy | mean conf | acc−mean |
|---|---|---|---|---|---|
| [0, .40) | 66 | 52 | .212 | .353 | -.141 |
| [.40, .50) | 169 | 94 | .444 | .453 | -.009 |
| [.50, .60) | 230 | 121 | .474 | .551 | -.078 |
| [.60, .70) | 257 | 122 | .525 | .651 | -.126 |
| [.70, .80) | 341 | 129 | .622 | .752 | -.130 |
| [.80, .90) | 319 | 85 | .734 | .852 | -.118 |
| [.90, .95) | 234 | 71 | **.697** | .928 | -.231 |
| [.95, .99) | 234 | 72 | **.692** | .971 | -.279 |
| [.99, 1.0] | 86 | 12 | .860 | .995 | -.135 |
| 合计 | 1936 | 758 | .608 | .750 | -.141 (ECE) |

- 整体 ECE .1414，mean conf .7499 比 accuracy .6085 高 .1414；错误样本平均 `true_prob` .135、`model_conf` .691，正确样本 `model_conf` .788。50.7% 的错误 true_prob<.10。
- 高置信错例 155 个（conf≥.90）：true class = lean_against 39、standing 34、walking 34、operation 17、tumble 12、sitting 10、stoop 8、climb_over 1。conf≥.95 有 84 错（320 窗）；conf≥.99 有 12 错（86 窗）。**高置信不是安全区**。
- MLP 对比较：ECE .0284；[.8,.9) acc .847、[.9,.95) .884、[.95,.99) .909、[.99,1] .985（n=131，2 错）。“校准好”也可能是旧 test 的分布；不要跨数据直接下结论。

### 5.2 操作点（描述性，**不是**建议直接选用的阈值；在同 OOF 上选阈值会乐观）

| conf 阈值 | covered n | coverage | accuracy on covered | errors in covered |
|---|---|---|---|---|
| ≥.50 | 1701 | .879 | .640 | 612 |
| ≥.60 | 1471 | .760 | .666 | 491 |
| ≥.70 | 1214 | .627 | .696 | 369 |
| ≥.80 | 873 | .451 | .725 | 240 |
| ≥.90 | 554 | .286 | .720 | 155 |
| ≥.95 | 320 | .165 | .738 | 84 |
| ≥.99 | 86 | .044 | .860 | 12 |

解读：conf≥.7 能把手写表观准确率从 .608 提到 .696，但覆盖降到 62.7%（放弃 723/1936 窗）；从 ≥.80 到 ≥.90 accuracy 不升反降，说明高分区不是单调可靠。若做拒识/自动接收，应先做**折内（避免泄漏）温度标定**，再在 OOF 上选覆盖-准确率点；并且低置信区里有大量稀有类，拒识会进一步压低其 recall。

---

## 6. Seed 稳定性与集成空间

| 正确 seed 数 | windows | 占比 | 含义 |
|---|---|---|---|
| 3 | 883 | 45.61% | 稳定对 |
| 2 | 334 | 17.25% | 易错但可恢复 |
| 1 | 247 | 12.76% | 易错但可恢复 |
| 0 | 472 | 24.38% | **三 seed 全错** |

- 472 个全错 window 占 seed42 全部 758 错误的 **62.3%**；剩余 37.7% 的 seed42 错误对 seed 敏感。
- 两两错误 Jaccard：s42-s43 .600（573/955）、s42-s44 .578（540/934）、s43-s44 .588（550/936）。
- 各类三 seed 全错占该类 seed42 错误：standing 81/189=42.9%、sitting 72/137=52.6%、lean_against 149/190=78.4%、walking 62/106=58.5%、stoop 46/54=85.2%、tumble 19/39=48.7%、operation 34/34=100%、climb_over 9/9=100%。
- 三 seed 多数投票（仅诊断，非候选）：Acc .6441、Macro-F1 .3944、Weighted-F1 .6267、错 689；相对 seed42 修正 128 例、弄错 59 例；三 seed 预测完全相同 60.5%，三方全不同仅 5.1%。`any seed correct` 75.6%，多数投票能拿到其中 85.2%。三 seed 全错的 472 窗无法靠投票救回。
- MLP 三 seed：全错 1217/4186=29.1%（all three correct 2258=53.9%）；tumble recall .027±.012、climb_over 0 三 seed 稳定地差。

**含义**：seed 不稳定既有训练随机性，也可能来自临界样本；报告应带 3 seed 均值±sd 及 OOF 多数投票/集成结果。seed42 是 WORKFLOW 先验主 seed，不能因为 seed44 更高就换 seed（我们没有做选择）。

---

## 7. 关键点质量、几何与上下文分层

### 7.1 单变量分层（`error_strata_stgcn_seed42.csv`，univariate，未控制混杂）

| 因子 | 低端错误率（n） | 高端错误率（n） | 备注 |
|---|---|---|---|
| mean_conf（keypoint 质量） | Q1 .603 (484) | Q4 .287 (485) | 最强质量梯度；Q1 贡献 292/758=38.5% 错误 |
| center_mean_conf | Q1 .552 (484) | Q4 .298 (484) | 中心帧同向 |
| mean_disp | Q1 .260 (484) | Q4 .482 (483) | 运动越大越难 |
| mean_body_disp | Q1 .228 (486) | Q4 .477 (484) | 同上 |
| torso_lean_deg | Q1 .337 | Q4 .488 | 倾斜越大越难 |
| track_len（帧） | Q1 .436 (514) | Q4 .310 (475) | 短 track 更难 |
| n_instances_center | 1: .410 (1371) | 3+: .337 (92) | 多实例略好 |
| max_iou_other | 0: .393 (1652) | >.3: .533 (15) | 高重叠 n 太小，不定论 |
| track_n_windows | 1: .476 (206) | 8+: .348 (853) | 同 track_len |
| window_pos_in_track | only .476 / first .420 / last .450 | interior .353 | 边缘窗更难 |
| near_label_switch | True .667 (27) | False .388 (1909) | 小样本，提示 |
| track_n_labels | 1 .387 (1291) | 2+ .400 (645) | 几乎无差异 |
| fold | 1 .343 (639) | 2 .459 (647) | fold2 最差 |

### 7.2 质量/几何 contrast 与 AUC（`quality_correct_vs_error_contrasts.csv`）

| feature | correct mean | error mean | AUC(error vs feature) |
|---|---|---|---|
| mean_conf | .443 | .372 | .361 |
| center_mean_conf | .442 | .375 | .383 |
| bbox_h | 384.3 | 312.1 | .397 |
| track_n_windows | 12.75 | 9.92 | .434 |
| track_len | 87.9 | 75.3 | .452 |
| torso_lean_deg | 28.3° | 40.1° | .566 |
| body_span | .317 | .381 | .570 |
| mean_disp | .467 | .573 | .605 |
| mean_body_disp | .236 | .292 | .620 |
| bbox_aspect | .471 | .558 | .630 |

其余（max_iou_other .472、n_instances .472、bbox_area_frac .507、bbox_w .471）接近随机；**感受野面积、重叠程度不是可靠误差预测量**。强 AUC 0.57–0.63 的方向是：误差集中在**运动大、身体倾斜/拉长、下肢/腕部动作**的窗口——即类别本身更动态/模糊（walking、lean_against、tumble、stoop），与 H1 一致，但不能说运动导致误分类。

### 7.3 关键点质量 vs 高置信错误

- 低质量窗口确实高危（Q1 60.3% 错），但 Q2–Q4 仍贡献 61.5% 错误；`mean_conf` AUC 只有 0.361。**“关键点质量差”能解释一部分、但不是误差主体**。
- contact sheet 中的高置信错例（如 p64 lean→standing .994、p214 standing→lean .984、p213 standing→lean .975、p61 standing→walking .999、numeric operation→walking .998、zt2 tumble→lean .990）骨架完整、关键点多为黄色（score≥0.5）、人体姿态合理；反之若干低置信例（p107 stoop→sitting .299 / kp .14；p197 standing→walking .174 / kp .11；p61 walking→standing .496 / kp .30）关键点质量差。
- 结论：建议把 keypoint quality 作为**辅助路由/加权信号**，但它不能替代类别边界与稀有类治理。

---

## 8. 跨模型同中心对照（v2-test 子集）

`cross_model_center_overlap_v2test.csv`：STGCN 的 289 个 v2-test 中心窗与 MLP seed43 旧 test 样本精确匹配（bbox diff 0.0、y_true 一致）。

| | n | acc | 同对 | 仅 STGCN 对 | 仅 MLP 对 | 都错 |
|---|---|---|---|---|---|---|
| 同中心 289 窗 | 289 | STGCN .6263 / MLP .6990 | 144 | 37 | 58 | 50 |

- 预测一致率 57.8%（= 同对 144 + 都错且同错类 23，/289）；不一致 95/289=32.9%；都错 50/289=17.3%；`both_correct` 144=49.8%。
- 在这个**被匹配的中心窗**上 MLP 比 STGCN 高 7.3pp；但它是 15 个 clip 的中心窗、不是完整 OOF，也不是独立评测；不能当最终模型对比。
- 结论：存在“共同难例”（两模型都错 50）和**模型特有错例**（95 个互不一致）。对集成/模型选择：值得试，但必须在同一新折、同一 clip 分组上比较；不能混用旧 test 结论。

---

## 9. Contact sheet（48 个典型错例，8 页）

- 文件：`error_contact_sheet_page01_of08.jpg` … `error_contact_sheet_page08_of08.jpg`（每页 1800×1630，2 列×3 行=6 例；共 48 例），索引 `error_contact_sheet_index.csv`（48 行、29 列，含 page/slot、selection_category、priority、window/clip/fold/label/pred/conf/seed、center_stem、原图/骨架索引、质量字段），元数据 `error_contact_sheet_manifest.json`。8 页已全部人工查看（本 agent 目视），标题/标签/骨架/裁剪无遮挡与错位；修复了首次标题与置信度文字重叠（去掉 TRUE/PRED 前缀并在页脚图例说明）。
- 每 tile：左=完整原图+红 bbox+RTMPose-14 骨架；右=bbox 外扩 20% 裁剪（放大倍数 x0.3–x3.3）+同骨架；黄点 kp≥.5，红点 kp<.5；标题绿=真实类、红=预测类、conf / seeds（三 seed 中猜对个数）/ tier / priority rank；下方小字给 window、clip、fold、frame、track、kp conf、n_inst、iou、mean_disp、body_disp、lean、area、aspect、seed_preds、all_seeds_wrong、near_label_switch。
- **选例不是随机**：先按 tier A/B/C/D/E 与混淆对分层，48 例包含：A 20、B 11、C 3、D 5、E 9；true class = standing 11、lean_against 10、walking 8、sitting 5、operation 4、tumble 4、stoop 3、climb_over 3；seeds 0/3=32、1/3=10、2/3=6；conf .279–.999（中位 .894）。选例类别：A 高置信大类（12）、B 中置信大类（12）、C 稀有类 top/median/low（12）、D 低置信大类（4）、E 全 seed 错（4）、F seed 不稳定（4）。因此**不能由 48 例的比例推断总体错误构成**。
- 目视印象（定性，不是标注真值）：① 高置信大类错例通常人体/骨架合理、关键点清楚，姿态在“站立/倚靠/行走”或“坐/倚靠”的连续边界上；② 多个 operation 错例在 numeric/机器旁，视觉上像 walking/standing，可能“操作”需要工具/动作等多帧上下文证据，单窗 skeleton 不足；③ stoop 错例里很多是深浅不一的蹲/弯腰；④ climb_over 错例更杂（攀爬动作本身是过程，单帧可像 lean/stoop/standing）；⑤ 低置信例中确有明显关键点错位/遮挡；⑥ 少数 bbox 很大、含背景/其他结构（例如 p214/p213 的 2592×1944 广角场景），但高置信错误并不必然伴随 bbox 明显错误。
- 结论：视觉证据支持“边界/定义的歧义”与“少量低质量关键点”；**不支持**“误差主要由关键点检测失效导致”或“大面积标注错误”。没有人工 GT，不能判定任何一例是错标。

---

## 10. 归因假设与证据强弱

| # | 假设 | 证据 | 反证/限制 | 强度 |
|---|---|---|---|---|
| H1 | 大类姿态边界（lean_against/standing/walking/sitting）的定义模糊 + 窗级单帧标签不足 | 3 对占 65.8%、7 对占 71.4%；高置信错例骨架完整；误差随运动/倾斜增大 | 无人工标签审核；未控制类别/簇/场景混杂；可视化非随机 | 强（现象）；弱（标签错） |
| H2 | 稀有类样本稀少导致模型接近塌缩（尤其 operation、climb_over） | support 34/11；operation 0 recall、三 seed 全错；climb_over 9/11；全三 seed 错 79.4%；少数 clip 占满（numeric 28/34 op，zt1 29/39 tumble） | 稀有类集中在少数 clip，类别难度与 clip 特性不可分；“support 少”不能单独证明 | 强 |
| H3 | 关键点/骨架质量差是部分误差来源 | mean_conf Q1 60.3% vs Q4 28.7%；低置信例可见关键点错位 | 低质量只占 38.5% 错；AUC .361；155 个高置信错例骨架好 | 中 |
| H4 | 时间上下文不足（边缘窗、近切换窗、短 track 更难） | 边缘 .42–.48 vs interior .353；near_switch .667 vs .388；track_n_windows 1 .476 vs 8+ .348 | 27 个 near_switch 很少；差异不巨大；非因果 | 中-弱 |
| H5 | 数据分布/场景异质（少数 clip 拖着整体）+ 随机性 | top5 clip 46.6%、全错 track 38.4% 错、fold2 最差、seed 不稳 30% | 聚集可由类别构成导致（zt1 100% tumble）；未做重加权/分层校正；OOF 已 clip 分组 | 中 |
| H6 | STGCN 概率校准差，导致高置信错例多 | ECE .141；≥.9 准确率 .720；[.9,.95) .697 低于 [.8,.9) .734；MLP ECE .028 | 标签噪声/边界也会造成不可约的 ECE；不能把校准当作来源 | 强（校准现象） |
| H7 | 不同模型的错误有互补性 | 同 289 中心：agreement 57.8%、both wrong 17.3%、37/58 独占正确；MLP 与 STGCN 稀有类塌缩方向相反 | 仅 289 中心/15 clip；旧 test；不同规模数据不直接可比 | 中 |

---

## 11. 可执行建议（按优先级）

1. **（P0，v2-stgcn & v2-mlp）优先治理边界类**：对 lean_against↔standing、walking↔standing、sitting↔lean_against 做配对专项分析（按折/按 clip）；可试 (a) 相邻窗口/轨迹级 temporal context，而不仅是单窗；(b) 对 near-switch / 边缘窗加权重或专门抽样；(c) 若系列候选仍无法改进，把高置信边界错例交人工复核定义（只审，不自动改标签）。验收：这三对错误数是否下降、且其他类不退化。
2. **（P0）稀有类治理必须“按类看”**：v2-stgcn 的 n^-0.5 / n^-0.75 / 均衡三档采样、MLP 的类别权重，都应报告 operation/stoop/tumble/climb_over 的 recall、precision、support 与三 seed 方差。注意 tumble 的 seed42 0.250 与 3-seed mean 0.417：用 3-seed 均值±sd 报告，不要用单 seed 最好值。operation/climb_over 若仍近 0，应考虑“需要更多样本/重定义”，而不是只调阈值。
3. **（P0）STGCN 校准**：在**折内验证**（或嵌套 OOF）拟合温度 scaling/isotonic，再报告 ECE 与覆盖-准确率曲线；在此之前，**不要**用 conf≥.9 做 auto-accept/拒识门限。若必须选择性预测，使用 ≥.7 的 OOF 操作点（覆盖 .627、acc .696）也要明确覆盖率与稀有类 recall 代价。
4. **（P1）关键点质量路由/加权**：给低 mean_conf/center_mean_conf 窗口加 sample weight 或 quality-aware 输出/拒识；监控 Q1 错率 .603 → Q4 .287。可用现有 `stgcn_window_quality_features.csv` 直接做阈值/分层分析。
5. **（P1）种子集成**：做 3-seed 概率平均/多数投票并在同 OOF 报告；目前多数投票诊断 Acc .6441 / Macro-F1 .3944（相对三 seed 均值 +1.46pp Macro-F1），但全 seed 错 472 窗仍在。不要因 seed44 较高就换主 seed。
6. **（P1）按 clip/track 报告误差集中度**：最终报告加入“top5 clip 误差占比、全错 track 占比、每类 recall”。当前 top5 clip 46.6%、全错 track 38.4%。建模时确保 train/val 按 clip 分组（现有 OOF 已做）；不要根据 OOF 结果删除特定 clip。
7. **（P1）把置信度/质量与标签错分开**：下一次人工复核优先从 `error_cases_stgcn_seed42_highconf_ge090.csv`（155 行）中抽 lean_against/walking/standing/operation 的错例，以及 `rare_class_errors_stgcn_seed42.csv` 中 operation。请第二人盲评“可判定/歧义/可能错标”三分类，产出误标率置信区间。**在有人工 GT 之前只能写“疑似/边界歧义”**。
8. **（P2）跨模型集成前先同折对齐**：当前跨模型 289 中心样本不能用于选型；v2 新折里把 MLP/STGCN 的 OOF 放在相同 clip 折上比较，再做概率平均/堆叠；看 both wrong 是否下降、稀有类 recall 是否互补（MLP 的 operation .34 vs STGCN 0；STGCN 的 tumble .25 vs MLP .038）。
9. **（P2）报告规范**：任何新候选固定对比 seed42 主指标、3 seed 均值±sd、每折 Macro-F1、各类 recall 与高置信错例数；阈值/校准必须在 OOF 内折选择。旧 test 结果只可作历史参照。

---

## 12. 局限与不做断言

- **无人工 GT 复核**：所有“标签边界/歧义/可能错标”均为假设；数据集标签被当作参照。contact sheet 的视觉判断是审计员主观印象。
- **contact sheet 非随机**：按 tier/混淆对/稀有类分层，48 例；不能用来估计误差构成或误标率。high-conf 错例被过采样（20/48 为 A 类）。
- **未做因果或控制变量分析**：strata/AUC 都是单变量；类别、clip、关键点质量、动作动态彼此相关；“mean_conf 低所以错”不是因果。
- **稀有类与 clip 混杂**：operation 28/34 在 numeric，tumble 29/39 在 zt1，climb_over 6/9 在 p28；稀有类难度与 clip 场景/风格不可分。
- **跨模型对照不完整**：只有 289 个中心窗（15 clip）匹配；STGCN 与 MLP 训练数据/折/样本不同，MLP 是旧 test 且包含 248 个不在 v2-test 子集的样本；不可直接下模型优劣结论。
- **阈值/操作点为描述性**：同一 seed42 OOF 上展示，未做折外校准；仅说明校准现象，不是推荐阈值。
- **特征近似**：`mean_disp`/`mean_body_disp` 是框位置的运动，不是光流；`torso_lean_deg` 来自 2D 骨架，受视角影响；无原始视频上下文（只看窗口元数据与骨架）。
- **随机性**：只对 STGCN 做了 3 seed 稳定性；MLP oldtest 也 3 seed，但没有按新折的 OOF 方差；fold2 偏难（可能与其 clip 构成有关）。

---

## 13. 文件索引（均在 `research_v2/error_audit/`）

**主要交付**
- `stgcn_oof_seed42_predictions.csv` — 1936 行，window_id/clip_id/fold/y_true/y_pred/probs_0..7/model_conf/margin/entropy/true_prob/correct/error/mean_conf/valid_ratio/.../label_name/pred_name/track_id/center_frame_id；另有 seed43/44 同格式。
- `mlp_oldtest_seed43_predictions.csv` — 4186 行，row_index/clip_id/in_v2_window_clips/split/image_id/frame_id/instance_index/y_true/y_pred/probs_0..7/model_conf/.../bbox_*；另有 seed42/44。
- `audit_report.md` — 本文件。
- `error_contact_sheet_page01_of08.jpg` … `error_contact_sheet_page08_of08.jpg`（8 页）；`error_contact_sheet_index.csv`；`error_contact_sheet_manifest.json`。

**错误排名与清单**
- `error_cases_stgcn_seed42_all758.csv` / `_top200.csv` / `_allseeds_wrong.csv`（472） / `_highconf_ge090.csv`（155）
- `error_cases_mlp_seed43_all.csv` / `_top200.csv`
- `rare_class_errors_stgcn_seed42.csv`（136） / `rare_class_errors_mlp_seed43.csv`（373）；`rare_class_summary_stgcn.csv` / `rare_class_summary_mlp.csv`

**汇总统计**
- `audit_summary.json` — 全部机器可读摘要；`model_metrics_summary.csv`；`fold_metrics_stgcn.csv`；`class_metrics_by_model.csv`
- `confusion_matrix_stgcn_seed42_counts.csv` / `_row_normalized.csv`；`confusion_matrix_mlp_seed43_*.csv`；`confusion_pairs_stgcn_seed42.csv` / `confusion_pairs_mlp_seed43.csv`；`confusion_matrices_all_models.json`
- `confidence_bins_all_models.csv`、`confidence_bins_stgcn_seed42.csv`、`confidence_bins_mlp_seed43.csv`、`confidence_thresholds_operating_points.csv`
- `error_concentration_by_clip_stgcn_seed42.csv` / `..._mlp_seed43.csv`；`error_concentration_by_class_*`；`error_concentration_by_track_stgcn_seed42.csv`；`clip_class_error_pairs_stgcn_seed42.csv`
- `error_strata_stgcn_seed42.csv`；`quality_correct_vs_error_contrasts.csv`；`seed_stability_by_class_stgcn.csv` / `..._mlp.csv`
- `cross_model_center_overlap_v2test.csv`

**特征/对齐中间件**
- `stgcn_oof_seed42_audit_table.csv`（1936×68，合并预测+几何+质量+seed 信息；审计分析主表）
- `window_instance_map.jsonl`、`stgcn_window_geometry.csv`、`stgcn_window_quality_features.csv`
- `prediction_extraction_manifest.json`（预测复现核对）、`verification_checks.json`（最终校验结果）

**可复现脚本**：`extract_predictions.py` → `replay_tracker.py` → `enrich_window_features.py` → `analyze_errors.py` → `make_contact_sheets.py` → `verify_outputs.py`（Python: `D:\anaconda3.5\envs\stgcn\python.exe -X utf8 <script>`）。

---

## 14. 复核用 Top 15 错例（seed42；按 model_conf 降序）

| rank | tier | window_id | clip | true→pred | conf | seeds |
|---|---|---|---|---|---|---|
| 1 | A | p61#t0206__f3720-3727 | p61 | standing→walking | .9989 | 0/3 |
| 2 | A | numeric#t0178__f6478-6485 | numeric | operation→walking | .9978 | 0/3 |
| 3 | A | numeric#t0024__f2507-2514 | numeric | walking→standing | .9970 | 0/3 |
| 4 | A | p61#t0143__f2634-2641 | p61 | walking→standing | .9961 | 0/3 |
| 5 | A | zt1#t0008__f142-149 | zt1 | tumble→standing | .9953 | 0/3 |
| 6 | A | p64#t0001__f442-449 | p64 | lean_against→standing | .9942 | 0/3 |
| 7 | A | p115#t0000__f148-155 | p115 | walking→standing | .9941 | 0/3 |
| 8 | A | numeric#t0228__f10588-10595 | numeric | operation→standing | .9940 | 0/3 |
| 9 | A | p159#t0005__f968-975 | p159 | standing→sitting | .9929 | 0/3 |
| 10 | A | p160#t0000__f172-179 | p160 | lean_against→standing | .9907 | 0/3 |
| 11 | A | zt2#t0001__f43-50 | zt2 | tumble→lean_against | .9904 | 2/3 |
| 12 | A | numeric#t0006__f347-354 | numeric | operation→standing | .9902 | 0/3 |
| 13 | A | p61#t0097__f1799-1806 | p61 | standing→walking | .9899 | 1/3 |
| 14 | A | numeric#t0003__f150-157 | numeric | sitting→walking | .9883 | 0/3 |
| 15 | A | numeric#t0007__f821-828 | numeric | lean_against→standing | .9883 | 0/3 |

（top200 全表见 `error_cases_stgcn_seed42_top200.csv`；其中 tier A 155、B 45，三 seed 全错 165。）
