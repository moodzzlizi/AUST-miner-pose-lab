# research_v2 共享评测协议（protocol-v1，已冻结）

| 项 | 值 |
|---|---|
| 协议版本 | `protocol-v1` |
| 冻结时间 | 2026-12-24（v2 候选模型结果产生之前） |
| 所有者 | v2-protocol（team task-8） |
| 适用范围 | `research_v2/` 下 STGCN、MLP 及任何后处理/集成/审计的全部 v2 结果筛选与汇报 |
| 规范文件 | 本文件 + `mlp_folds.json` + `oof_metrics.py`（门限/指标唯一实现） |

> 本协议在 v2 候选结果产生前写定。除明确标为“描述性/诊断”的条目外，阈值、统计量、种子流程在看到结果后不得更改；
> 若确需修订，只能在本文件 §8 追加带日期和理由的 amendment，并保留旧值，禁止静默改写。
> 协议 owner 不训练模型；本协议不授权任何人用旧 test 做选择。

## 0. 必读结论

1. **MLP 主评测折**：`mlp_folds.json` 的 3 折、153 个 clip、28,284 行。折划分已冻结（seed `20261224`）；STGCN 的 97 个 clip 在各折的归属与 `stgcn_work/tuning_v3/folds/fold{0,1,2}` 完全一致，其余 56 个仅 MLP clip 按 clip 分组补入。**不得为任何一个方法重新划分/移动 clip。**
2. **主指标 = pooled OOF Macro-F1**（全部 28,284 行 OOF 预测合并计算，1 个数）。**门限统计量 = 三折平均 per-fold Macro-F1 + pooled OOF Macro-F1 双重口径**（见 §3）：
   - `mean_fold_macro_f1_gain_pp_min = 2.0`
   - `pooled_macro_f1_gain_pp_min = 2.0`
   - `folds_improved_min = 2`
   - `accuracy_drop_pp_max = 1.0`
   - `rare_class_f1_gain_pp_min = 5.0`
3. **旧 test（4,186 行）已包含在新 3 折的 val 里（各折 595/2,602/989 行）**，不再是独立留出集。它**只允许**作为标注清楚的历史/诊断切片，**绝不允许**用于早停、选 epoch、选阈值、选配置、选种子或任何选择行为。
4. **MLP 的 `features.npy` 是用旧 train（107 clip）统计量标准化的，直接用于 v2 训练 = 泄漏**（旧 train 覆盖了新 3 折）。必须按 fold 用**该折 train 行的 valid 点**重算 mean/std（§5）。STGCN 目录已按 fold train-only 标准化，不需要改。
5. **STGCN 的样本单位是 window（1,936 个），MLP 的单位是 frame（28,284 行）**，两者的 Accuracy/Macro-F1 不可横向比较；共享折划分只用于 clip 级配对误差分析。
6. 所有 OOF 预测统一用 `oof_metrics.py` 校验与计算（§6）；`run_protocol_selftests.py` 的重算自检必须 PASS。

## 1. 数据与折划分

### 1.1 数据单位

- 数据：`data/mlp_dslmf_v1/`（只读，不修改）。`features.npy` float32 (28284, 56) = 14 关节 × 4 通道（`x_std, y_std, conf, valid_mask`），`labels.npy` int64 (28284,)；`samples.jsonl` 逐行一一对应（`row_index == line index`），含 `clip_id, behavior_id, behavior_name, frame_id, split`；`splits.json` 是**旧** train 19,855 / val 4,243 / test 4,186 行。
- 类别顺序（固定，0..7）：`walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over`。混淆矩阵行为真实类、列为预测类。
- 全量类别支持（OOF 按行汇总时）：`[6631, 3390, 10952, 523, 1487, 4634, 359, 308]`。
- 153 个 clip；**同一 clip 的所有行必在同一折**（clip-grouped），任一行不会同时出现在两个 fold 的 val。
- `mlp_folds.json`：`schema=v2-mlp-folds-v1`，`seed=20261224`，`num_folds=3`。顶层 `clip_to_fold`（153 个 clip → 0/1/2）、`row_to_fold`（长度 28,284 的 list）、`val_row_indices`/`train_row_indices`（dict，键 `"0","1","2"`）、`folds["0".."2"]`（含 `val_clips`/`train_clips`/行数/`val_class_sample_counts`/`val_class_clip_counts` 等）、`stgcn97_alignment`、`extra56_assignment`、`balance_summary`、`rare_class_report`、`constraints_verified`、`source_hashes_sha256`。

### 1.2 STGCN 97 个 clip：原样继承

- 来源：`stgcn_work/tuning_v3/folds/fold{0,1,2}/split_manifest.json` 的 `val_clips` 并集（33+32+32=97 个 clip），按 clip 整体映射到 MLP 的 3 折。
- 校验：97 个 clip 的 fold 归属与 STGCN 原 manifest 逐 clip 完全一致（0 mismatch）；每个 fold 的 STGCN 行（window 行）归属一致；STGCN val 窗口数 650/639/647=1,936。
- `mlp_folds.json.stgcn97_alignment` 记录源 manifest 路径、`stgcn_clips` 列表与 fold 计数。

### 1.3 其余 56 个仅 MLP clip：固定种子的平衡补入

- `seed = 20261224`；配额 18/19/19（补完为每折 51 clip，与 STGCN 33/32/32 的等 clip 思路一致）。
- 构造：固定种子有界局部搜索（25 次 restarts，确定性），目标 = fold 样本数 CV + 0.35 × 类别占比标准差均值；**只用行数/clip 数/类别计数，不看任何模型指标，不用旧 split**。
- 结果：加这 56 个 clip 前 STGCN val 行数为 7681/10089/9655，加入后 8334/10145/9805（样本数 CV 0.0834）。
- 精确的 extra 分配见 `mlp_folds.json.extra56_assignment` / `folds[f].val_clips`，不得手工改动。

### 1.4 冻结的 3 折（最终）

| fold | val clips | train clips | val rows | train rows | val class counts (0..7) | train class counts (0..7) |
|---|---|---|---|---|---|---|
| 0 | 51 | 102 | 8,334 | 19,950 | [1977, 980, 3193, 75, 412, 1394, 205, 98] | [4654, 2410, 7759, 448, 1075, 3240, 154, 210] |
| 1 | 51 | 102 | 10,145 | 18,139 | [2480, 1220, 4026, 74, 539, 1606, 92, 108] | [4151, 2170, 6926, 449, 948, 3028, 267, 200] |
| 2 | 51 | 102 | 9,805 | 18,479 | [2174, 1190, 3733, 374, 536, 1634, 62, 102] | [4457, 2200, 7219, 149, 951, 3000, 297, 206] |

- 每折的 **val 和 train 都覆盖全部 8 类且支持数 > 0**（详细 rare 表见下）。
- 稀有类（`operation`=3, `tumble`=6, `climb_over`=7）的 val 支持严重不均，必须逐折看：

| 稀有类 | val 样本 (f0/f1/f2) | val clip 数 (f0/f1/f2) | 仅 MLP clip 贡献 (f0/f1/f2) |
|---|---|---|---|
| operation | 75 / 74 / 374 | 3 / 4 / 2 | 0 / 0 / 2（来自 p44） |
| tumble | 205 / 92 / 62 | 1 / 3 / 2 | 0 / 0 / 7（来自 zt4） |
| climb_over | 98 / 108 / 102 | 11 / 8 / 7 | 3 / 0 / 5（p123,p220 / - / p44,p46,p74） |

### 1.5 使用规则

- 3 折为**唯一**主评测折；禁止为某方法重划/移动 clip、禁止按结果换折。子集、重采样、重复 CV 只能作为明确标注的二次/探索分析，不进入晋升决定。
- 每折的 val rows 由 `val_row_indices` 明确给出：8334 / 10145 / 9805 行；预测覆盖必须与之精确一致。
- OOF 定义：每一行恰好在它所属 fold 的 val 中被预测一次，拼成 28,284 行。
- **不得用旧 test 做选择**（详见 §4）；“旧 test 上最好”的配置不能作为 v2 的候选。

## 2. 指标定义与必须报告的内容

### 2.1 定义

- 混淆矩阵 `C[8,8]`（行=真实，列=预测）；`TP_c=C[c,c]`，`FP_c=sum_r C[r,c]-TP_c`，`FN_c=sum_j C[c,j]-TP_c`，`support_c=C[c,:].sum()`。
- `precision_c = TP_c/(TP_c+FP_c)`（分母 0 时为 0），`recall_c = TP_c/(TP_c+FN_c)`（分母 0 时为 0），`f1_c = 2TP_c/(2TP_c+FP_c+FN_c)`（分母 0 时为 0）。
- `macro_f1 = mean_{c=0..7} f1_c`（8 类等权，含 support 0 的类）。`accuracy = trace(C)/n`。
- `pp` = 百分点（`100 × 概率差`）。

### 2.2 两个聚合口径（都报；避免含糊的“OOF Macro-F1”）

- **`pooled_oof_macro_f1`（主指标 / headline）**：把 3 折 val 的 OOF 预测拼成 28,284 行后算 1 次 macro-F1。按样本数加权，大折（f1 10,145 行）影响更大。
- **`mean_fold_macro_f1`**：三折各自 macro-F1 的算术平均（等折权重）。用于对“三折平均 OOF Macro-F1 ≥ +2pp”的字面口径。附 `sd_fold_macro_f1`（3 个 fold 值、ddof=1）与 `mean_fold_accuracy`、`sd_fold_accuracy`。
- `sd_fold` 是**折间**离散度（样本量/类别组成不同），不是置信区间；种子间 sd 用 3 个 seed 级指标、ddof=1。

### 2.3 每次候选/种子必须报告

1. pooled OOF：accuracy、macro_f1、macro_precision、macro_recall、n_samples=28284。
2. 逐折：n_samples（8334/10145/9805）、accuracy、macro_f1；`mean_fold_macro_f1 ± sd`。
3. 逐类（pooled）：support、precision、recall、F1（8 类全列，含 0）。
4. 8×8 混淆矩阵（pooled；也可附逐折）。
5. 与**同种子、同折、同标准化**基线的逐项 delta（§3.1）及 5 条 gate 的布尔结果。
6. 配置、种子、代码/数据文件哈希、是否启用 per-fold 标准化；**所有跑过的结果（含失败/负结果）都要报**，不得只报最好。

### 2.4 可选但必须标注“描述性/诊断”的量

- clip 级多数投票（clip 内 frame 预测多数票 → clip 级预测）macro-F1：仅探索，**不参与 gate**；若报告须同时给规则（平票处理）与 clip 数。
- 旧 split 分层切片（旧 train/val/test 行各自指标）、97-clip 子集、按 clip 聚类 bootstrap 区间：仅诊断，不参与晋升，也不得反过来改配置。
- 对 STGCN 的窗口级指标与 MLP 帧级指标不得排名比较（§7）。

## 3. 晋升门限（pre-registered）

### 3.1 基线（同折同种子，paired）

- 候选的对照基线必须是**同一 3 折、同一种子、同一评测行、同一种标准化**下训练得到的 baseline OOF；逐候选逐种子配对比较（`candidate_seedX` vs `baseline_seedX`）。
- 不允许把不同折/不同数据/不同标准化/旧 test 的数字当基线。旧 test 的历史数（例如旧 M0 的 Acc 62.52±0.76 / Macro-F1 40.69±1.35）**不是** v2 门限基线。
- STGCN 的冻结参考（3 种子 AUG 同折 OOF，`research_v2/stgcn/baseline/baseline_oof_summary.json`）：pooled Macro-F1 0.3798±0.0129、Acc 0.6136±0.0146；**门限比较仍用同种子 baseline**（seed42 baseline: pooled Acc 0.608471、Macro-F1 0.376080、mean-fold Macro-F1 0.378475，n=1,936）。
- MLP baseline 必须跑在共享 153-clip 3 折上（per-fold 标准化）；不得沿用旧 split 的 MLP 基线数做门限比较。

### 3.2 候选晋升需同时满足（G1–G4 为统计门，G5 为过程门）

| 编号 | 判据 | 定义 |
|---|---|---|
| **G1** | Macro-F1 双口径同时达标 | `mean_fold_macro_f1_gain_pp ≥ 2.00` **且** `pooled_macro_f1_gain_pp ≥ 2.00` |
| **G2** | 多数折方向一致 | 3 折中至少 2 折的 per-fold macro-F1 delta **严格 > 0** |
| **G3** | Accuracy 不显著回退 | pooled accuracy delta **≥ −1.00pp**（即下降不超过 1.00pp） |
| **G4** | 稀有类有实际改善 | `operation`、`tumble`、`climb_over` 中至少 1 类：pooled F1 delta **≥ +5.00pp 且** recall delta **> 0**（三类结果必须全报） |
| **G5** | 过程/可比性 | 候选只改预先声明的因子（如采样 alpha）；数据、折、标准化、特征、架构、优化器、epoch 预算等与同种子 baseline 相同；候选配置在跑前声明并全量报告 |

- 按 WORKFLOW：“三折平均 OOF Macro-F1 提升 ≥ +2pp、≥2/3 折提升、Accuracy 降幅≤1pp、稀有类明显改善”。本协议把它操作化为：**G1 双口径**（`mean_fold` + `pooled`，避免“主指标是 OOF Macro-F1”但只看某个聚合的歧义）、**G2** 字面、**G3** 字面；WORKFLOW 未给“明显改善”的数值，本协议在结果产生前预注册为 **G4：F1 +5pp 且 recall 上升**。
- 只要任一条不满足 → **不晋升**；不得事后只挑有利的聚合口径/折/类别。阈值只能更严不能放宽；改动记入 §8。
- `oof_metrics.gate_assessment(cand, base)` 的 `criteria` 是唯一机器判定：`mean_fold_macro_f1_gain_pp_ge_2 AND pooled_macro_f1_gain_pp_ge_2 AND at_least_2_of_3_folds_improved AND accuracy_drop_pp_le_1 AND at_least_one_rare_class_clearly_improved`。注意：v2-mlp 的 `aggregate_oof.py` 早期 gate 只检查 mean-fold 增益，**以本协议/`oof_metrics.py` 的双口径为准**，汇总时应把 pooled 条件纳入。

### 3.3 种子流程（防止 seed fishing）

1. **先跑 seed 42**（screen）：baseline 与候选的 seed42 OOF 都在 §3.2 的五条门限下评估。**seed42 不过 → 记负结果，停止**，不得再跑 43/44 挑一个能过的。
2. **seed42 过 → 再跑 seed 43 与 44**（baseline 与候选都要，同流程同预算）。最终晋升要求：
   - 3 个 seed 的**平均值**在 G1–G4 下全部达标（G1 用 3-seed 平均的 `mean_fold` 增益与平均的 `pooled` 增益；G2 用各折 3-seed 平均 per-fold macro-F1 的 delta > 0 的折数 ≥2；G3 用 3-seed 平均 pooled accuracy delta ≥ −1.00pp；G4 用 3-seed 平均 pooled F1/recall delta）；**且** seed42 已经通过。
   - 报告 3 个 seed 的**均值 ± 样本标准差（ddof=1，n=3）**，逐 seed 数据也全部给出；不得只报“最好 seed”，不得删 seed。
   - 若 3-seed 平均未过 → 不晋升，即使 seed42 曾过；记为不稳定。
3. 某个候选失败不影响其他候选独立按此流程跑；但所有候选/种子/结果必须全量记录，候选数量与选择来源要在汇总里写清（多重比较风险见 §7）。

### 3.4 修正（amendment）规则

- 只有在看到结果前、或发现协议本身有 bug 时才可修订；修订必须在 §8 追加：时间、旧值→新值、理由、谁批准（lead）、对已有结果的影响。禁止删除旧条目。
- 任何结果产生后的阈值改动均视为探索性，旧阈值结论仍须原样报告。

## 4. 旧 test 边界（强制）

- 旧 split：train 19,855 / val 4,243 / test 4,186 行，来自 `splits.json`（旧 107-clip train）。**旧 test 4,186 行全部落在新折的 val 中**：fold0 595 / fold1 2,602 / fold2 989。新折 val 中旧 split 的构成：fold0 train 5,839 / val 1,900 / test 595；fold1 5,827 / 1,716 / 2,602；fold2 8,189 / 627 / 989。
- 因此对任何 v2 OOF 模型，**旧 test 已不是独立留出集**：报告“旧 test 上的成绩”其实只是 OOF val 的一个子集，必须标注为“OOF 内旧 test 行切片（诊断）”，不得称为 test/holdout。
- **禁止的使用**：用旧 test（或旧 test 切片）做早停、选 epoch/阈值/后处理/配置/种子/方向；禁止把“旧 test 上提升”作为晋升证据；禁止拿新 OOF 数字直接与旧 test 历史数字比较并宣称提升（数据、划分、标准化均不同）。
- 训练层面：旧 test 行会作为其他折的 train 出现，这是标准 3-fold OOF 的正常现象；不是泄漏。真正要避免的是在它们上做选择。
- 旧 v2_alignment 的 97-clip 67/15/15 划分未用于任何 v2 折/训练/选择；不得拿它当 v2 的 test。
- 允许：在结果冻结后做误差分析/按旧 split 分层描述，但必须标注并**不回流到任何选择决定**。

## 5. MLP 标准化泄漏与 per-fold 重拟合（强制）

### 5.1 问题

`data/mlp_dslmf_v1/dataset_meta.json.standardization`：`features.npy` 的 x/y 用**旧 train（107 clip，19,855 行）的 277,863 个 valid 点**一次性拟合（ddof=0，每轴一个全局标量）：`mean_x=0.0009866577909566885, std_x=0.18440833372765947, mean_y=-0.11909850187276706, std_y=0.48463969433935117`；公式 `x_std=(x_norm-mean_x)/std_x`。**旧 train 覆盖全部 3 个新折** → 直接用 `features.npy` 训练/评估会把 val 的信息带进输入（标准化泄漏）。旧 baseline 的 test 数也因此与 v2 不可比。

### 5.2 必需做法（v2 MLP 全部训练与 OOF 评测）

对每个 fold `f`：
1. 在 **valid 点**（`valid_mask == 1`，即 channel `j*4+3`）反变换回原尺度：`x_norm = x_std*old_std_x + old_mean_x`，`y_norm = y_std*old_std_y + old_mean_y`（仅 valid 点；invalid 点原样为 0）。
2. **只用该折 train 行**（`train_row_indices[f]`，102 clip）的 valid 点，float64、ddof=0、x/y 分开，各一个全局标量：`mean_f, std_f`。**不得纳入任何 val 点**。
3. 用该折 train 的 `mean_f/std_f` 重新标准化所有 valid 点（train+val）：`x_new=(x_norm-mean_fx)/std_fx`（y 同理）；invalid 四通道保持 0；`conf`、`valid_mask` 不变。
4. 在代码/结果元数据里记录：使用了 per-fold refit；该折 `n_train_valid_points`、`mean_x,std_x,mean_y,std_y`；来源 JSON。

实现（二者数值完全一致，交叉核对 max_abs_diff = 0.0）：`research_v2/protocol/fold_standardization.py` 的 `build_fold_features(features, train_rows, old)`，或 `research_v2/mlp/cv_train_mlp.py` 的 `build_fold_features`。**结果元数据须注明 per-fold 标准化**；v2-mlp 的逐折 stats 与 `mlp_fold_standardization.json` 相同。

| fold | n_train_valid | mean_x | std_x | mean_y | std_y | n_val_valid |
|---|---|---|---|---|---|---|
| 0 | 279,197 | 0.001008996639642617 | 0.18873896850330796 | −0.11847905976541152 | 0.4862055031717864 | 116,618 |
| 1 | 253,832 | 0.0029403881758658873 | 0.1940266440851032 | −0.12071743766297456 | 0.4849528256863541 | 141,983 |
| 2 | 258,601 | −0.00028362055117184726 | 0.17953103202395027 | −0.10883468586391654 | 0.4697131353395424 | 137,214 |

- 反变换 roundtrip 最大绝对误差 8.88e-16（float64）。证据：`mlp_fold_standardization.json`、`v2mlp_standardization_crosscheck.json`。
- **禁止**：直接 `features.npy` 训练/评测；用旧 train 统计量；用全量数据/含 val 统计量；逐样本/逐 clip 归一化（除非作为明确的新候选特征并在协议下重跑，不混用）。
- 任何用原始 `features.npy` 得到的结果一律标记 leak-affected、不可用于晋升，并重跑。
- STGCN：`stgcn_work/tuning_v3/folds/fold{f}/fold_info.json` 已记录 fold train-only 标准化（valid_mask>0.5 的 train valid 点；`raw = normalized*std_v2train + mean_v2train` 反变换后按 fold train 重标；invalid 保持 0），所以 STGCN 沿用它自己的数据流程，不必再改（也不得用旧全局标准化替换）。

## 6. 预测文件契约与校验工具

### 6.1 MLP OOF（data-owner: v2-mlp）

- 一个 pooled NPZ（推荐名 `oof/{cfg}_seed{seed}.npz`；v2-mlp `aggregate_oof.py` 已按此产出），keys：`y_true` (int64, 28284), `y_pred` (int64, 28284), `probs` (float32, 28284×8；`prob` 亦接受), `row_indices` (int64, 0..28283 的排列), `fold` (int64), `clip_ids` (可选), `class_names` (可选，必须等于协议顺序)。**按 `row_indices` 排序**为佳。
- 约束：`y_pred == probs.argmax(axis=1)`（不允许非 argmax 判决）；每行概率和与 1 的偏差 ≤1e-3 且有限；行覆盖 0..28283 恰好一次且 `fold == row_to_fold[row]`；逐折行数 8334/10145/9805；逐类 support 等于 manifest 的 `val_class_sample_counts`。

### 6.2 STGCN OOF（data-owner: v2-stgcn）

`research_v2/stgcn/.../seed{seed}/fold{0,1,2}/oof_prob.npz`（含 `fold,y_true,y_pred,prob,class_names`）与 `pooled_oof_prob.npz`（无 `fold`）。单位是 window：逐折 650/639/647，总 1,936。折 val clip 集合必须等于 `split_manifest.json` 的 `val_clips`。

### 6.3 统一入口

```powershell
# MLP 一次 pooled npz（自动从 mlp_folds.json 挂 fold 并验覆盖）
python research_v2/protocol/oof_metrics.py --npz oof/cfg_seed42.npz --folds-json research_v2/protocol/mlp_folds.json --out report.json
# 候选 + 同种子 baseline（打印 gate 判定）
python research_v2/protocol/oof_metrics.py --npz cand.npz --folds-json research_v2/protocol/mlp_folds.json --baseline base.npz --out report.json
# STGCN 三个逐折 npz（自动 concat）
python research_v2/protocol/oof_metrics.py --npz .../fold0/oof_prob.npz .../fold1/oof_prob.npz .../fold2/oof_prob.npz --out report.json
```

- `oof_metrics.py`：纯 NumPy；`load_oof_npz`（接受 `prob|probs`、`row_index|row_indices|index|row`，校验 shape/有限/概率和/argmax/重复 row）、`concat_npz`、`apply_folds_json`、`compute_metrics`、`summarize_oof`、`gate_assessment`。报告含 `pooled`, `per_fold`, `mean_fold_macro_f1`, `sd_fold_macro_f1`, `gate`。
- `run_protocol_selftests.py`：T1 用 seed42 STGCN pooled npz 重算并与官方 metrics 完全相等；T2 三折 concat 与官方 per_fold 完全相等；T3 baseline 自比必须 gate_pass=False；T4 合成 perfect/all-zero 边界；T5 文档阈值 == `GATE`。输出 `oof_metrics_selftest.json`，必须 PASS。
- 任何发布数字都必须能用 `oof_metrics.py` 从对应 NPZ 复算；汇总 JSON 中应记录 NPZ 路径与 sha256。

## 7. 可比性、局限与解释边界

- **窗口 vs 帧不可比**：STGCN 1,936 windows（support `[212,374,896,34,61,296,52,11]`，operation 1.76%、tumble 2.69%、climb_over 0.57%）vs MLP 28,284 frames（support `[6631,3390,10952,523,1487,4634,359,308]`，operation 1.85%、tumble 1.27%、climb_over 1.09%）。同折只意味 clip 集合对齐，可做 clip 级错误一致性分析；**禁止用 OOF Macro-F1 给 STGCN 与 MLP 排名，也禁止跨模态比较“谁更好”**。
- 折样本数 8334/10145/9805 不等（clip 数相等=51），mean-fold 与 pooled 的加权不同；两者都报、以 pooled 为 headline、以 mean-fold 作字面门限。
- 稀有类支持严重不均（见 §1.4）：单折 F1 波动大；`operation` 的 fold2 支持 374 而 fold0/1 为 75/74 → 逐折 macro-F1 对模型的稀有类行为非常敏感。必须逐折报告，不得只报 pooled。
- **单一固定折划分，非重复 CV**：seed 间 sd 只反映训练随机性，不含划分不确定性；不得据此宣称统计显著。若做区间估计，用 clip-cluster bootstrap 并标注探索性。
- 只在 3 折 val 上选配置（哪怕是预注册候选）仍可能有选择乐观偏差；缓解是预注册、全量报告所有候选/种子、保留负结果。
- 旧 v2（97-clip 67/15/15）结果与旧 test 数字不与 v2 结果合并或比较。
- clip 级多数票、后处理、集成只能作为独立候选在同样协议下评估；不得用 OOF 结果拟合（阈值在 val 上选）后又在同 val 报告提升。
- 本协议 owner 未训练任何模型、未用 GPU；folds 未使用任何模型指标。

## 8. 文件、哈希与修订记录

所有 artifact 的 SHA256 见 `verification_summary.json.artifacts_sha256`（每次 `verify_protocol.py` 重跑刷新）。截至冻结时：

- `mlp_folds.json` sha256 `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`
- `build_mlp_folds.py`、`fold_standardization.py`、`mlp_fold_standardization.json`、`oof_metrics.py`、`PROTOCOL.md`、`run_protocol_selftests.py`、`oof_metrics_selftest.json`、`v2mlp_standardization_crosscheck.json` 的哈希见 verification_summary。
- `verify_protocol.py` → `verification_summary.json`：独立重算并校验 153 clip/28,284 行互斥、并集、每行恰属一折、97 clip 对齐、每折 8 类非零、标准化拟合行、helper 复算等；必须 PASS。
- 本文件与 `mlp_folds.json` 的修改都必须重跑 `verify_protocol.py` 并更新哈希；冻结后不得修改折归属。

### 修订记录

| 时间 (UTC+8) | 版本 | 变更 | 原因/批准 |
|---|---|---|---|
| 2026-12-24 | protocol-v1 | 初版冻结：折、指标、双口径门限、种子流程、旧 test 边界、per-fold 标准化、预测契约。 | v2-protocol（task-8），lead 授权 |


## 附：给 v2-mlp 的一句话要点

1. 用 `mlp_folds.json` 的 top-level `val_row_indices`/`train_row_indices`（键 `"0","1","2"`）或 `folds[f]`；你的 fold_features 与协议 per-fold 统计量完全一致（max diff 0.0）✅。
2. 最终 gate 用 `oof_metrics.py` 的 **双口径**（mean-fold 与 pooled 增益都 ≥2pp）+ 2/3 折 + acc drop≤1pp + 稀有类（operation/tumble/climb_over）≥1 类 F1 +5pp 且 recall>0；你现有 `aggregate_oof.py` 只查 mean-fold，须补 pooled 条件或直接出 NPZ 给 `oof_metrics.py` 判。
3. 报告里逐折 n 必须是 8334/10145/9805，逐类 support 必须等于 `mlp_folds.json.folds[f].val_class_sample_counts`；概率行和、argmax、行覆盖由 helper 校验。
4. seed42 screen 通过才跑 43/44；不要用旧 test 选任何东西；所有结果（含负结果）都报。
