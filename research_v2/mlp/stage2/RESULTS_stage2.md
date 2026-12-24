# v2 MLP stage 2：预注册 class-balanced sampling 的三折 × 3-seed CV

**task-16 · owner v2-mlp · 2026-12-24（Asia/Shanghai）· 状态：已通过预注册门限，最终验证通过**

## 0. 结论摘要

**按预注册门限，唯一晋级候选是 `alpha0.35`（全局类权重 w_c = n_c^(−0.35)）。**

- **seed42 筛选**：5 个预注册候选 × 3 折（15 runs）中，只有 `alpha0.35` 通过 5/5 判据；其余 4 个全部如实报告（见第 4 节）。`alpha0.25` 为 4/5，仅 mean-fold 增益 +1.88pp 未达 +2.00pp。
- **3-seed 确认（seeds 43/44 补 12 runs）**：mean-fold Macro-F1 gain **+2.70±0.19pp**，pooled Macro-F1 gain **+3.67±0.29pp**，pooled Accuracy Δ **-0.96±0.09pp**；3/3 折的 3-seed 平均 per-fold F1 Δ > 0；3 个稀有类的 F1 与 recall 均改善。→ 3-seed 平均门限全部通过，`promoted = ['alpha0.35']`。
- **必须披露的边界**：seed44 的单 seed gate 只有 G3 失败（pooled Acc Δ -1.06pp）；3-seed 平均 -0.962±0.092pp 仅比 −1.00pp 上限宽松 0.038pp。预注册规则要求 seed42 过 + 3-seed 均值过（不要求每个 seed 各自过），故晋升成立；但不能声称 accuracy 无损。代价还包括 standing recall 下降与若干类 precision 降低。
- **评估边界**：旧 test（23 clips）未参与任何训练、选择或指标；全部结果来自 153-clip 共享三折 OOF（28,284 行，每行恰好一次）。

逐项判定、逐折/逐类数字与混淆矩阵见下；机器可读结果在 `summary_stage2.json` 与 `three_seed_gate_report.json`。

## 1. 预注册、固定配方与数据

- **预注册**：`stage2_spec.json`（sha256 `31f180e891743b81cee7eb8f4aaceda5a08df26b294d4db33b5710ef6c098fc1`，created_utc 2026-12-24T14:50:57Z）与 `STAGE2_PREREGISTRATION.md`（sha256 `666981ffcaffc148bd08f7be1257eccca75b62aa45ac0464250743da26bd06d7`）。候选、门限、seed 策略在 stage2 任何训练前冻结；**无 amendment**。每个 run_config 的 `stage2_preregistration` 记录哈希，validator 逐 run 核对。
- **协议折**：`research_v2/protocol/mlp_folds.json`（sha256 `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`，schema `v2-mlp-folds-v1`，seed `20261224`），153 clips → 3 folds × 51 clips。val 行数 8334 / 10145 / 9805，train 19950 / 18139 / 18479；n=28,284 行全部 OOF 一次；fold 数、clip 成员与 stage1 完全一致。
- **固定配方**（与 stage1 完全相同）：M0 BaselineMLP 56→128→64→8（Linear + BN1d + ReLU + Dropout 0.3/0.2；16,456 参数）；AdamW lr=1e-3, wd=1e-4；plain CrossEntropyLoss（无 class weight，label_smoothing=0）；batch size 128；60 epochs，无早停；每 epoch 结束时 `model.eval()` 计算 train/val 指标；best epoch = max val_macro_f1（tie→较小 val_loss→较早 epoch）；最终 val 预测来自 best checkpoint。seed 42/43/44，deterministic，torch_num_threads=4，CUDA（RTX 4070 Laptop 8GB）。
- **唯一变更因子**：per-sample 采样权重（见第 2 节），仅在 fold-train 上；数据、特征、每折 train-only 标准化、模型、优化器、epoch 预算均不变。标准化与 protocol/fold_standardization.py 逐位一致（stage1 已核对 max|Δ|=0）。
- **val 使用**：val 只用于 model selection（best epoch）与报告；没有用旧 test，也没有用 val 训练。validation 中所有 run 的 `old_test_used=false, val_used_for_selection=true, val_distribution_changed=false`。

## 2. 预注册候选与采样设计

采样器统一为 `torch.utils.data.WeightedRandomSampler`：per-sample weights，`num_samples=n_train, replacement=True`；每个 run 只在 epoch 循环外构造一次，`generator=torch.Generator().manual_seed(seed)` 跨 epoch 持续消耗（因此各 epoch 抽样相依）。sampler 仅作用于 fold-train；val 保持自然分布（OOF 不重采样）。

- **alpha（全局逆频）**：`w_c = n_c^(−α)`，α ∈ {0.25, 0.35}，n_c = fold-train 类计数。
- **targeted_three**：rare 三类（operation idx3 / tumble idx6 / climb_over idx7）的期望抽样数 e_c = m·n_c，m ∈ {2,4}；其余 5 类共享乘数 τ 以保持自然比例；per-sample weight 等于该乘数。
- **targeted_four**：同上但额外对 stoop（idx4）给 1.5×（rare ×2）；其余 4 类共享 τ。
- τ = (n_train − Σ_boosted m_c n_c) / Σ_unboosted n_c；每个候选 Σ_c e_c = n_train（即每个 epoch 期望 n_train 次抽样）。

**解析期望抽样占比**（由 spec 的 expected_draws_by_fold 读取；仅在 fold-train 上，由类计数解析计算，不是观测）：

| 配置 | fold | 期望抽样占比 %（walking → climb_over） | τ（未加权类的计数倍率） |
|---|---|---|---|
| alpha0.25 | 0 | [22.12, 13.50, 32.45, 3.82, 7.37, 16.86, 1.72, 2.17] | — |
|  | 1 | [21.64, 13.30, 31.76, 4.08, 7.15, 17.08, 2.76, 2.23] | — |
|  | 2 | [22.78, 13.41, 32.70, 1.78, 7.15, 16.92, 2.99, 2.27] | — |
| alpha0.35 | 0 | [21.35, 13.92, 29.77, 4.66, 8.24, 16.87, 2.33, 2.85] | — |
|  | 1 | [20.87, 13.69, 29.11, 4.92, 7.99, 17.00, 3.51, 2.91] | — |
|  | 2 | [21.94, 13.87, 30.02, 2.41, 8.04, 16.97, 3.77, 2.97] | — |
| target3_x2 | 0 | [22.34, 11.57, 37.24, 4.49, 5.16, 15.55, 1.54, 2.11] | 0.9576 |
|  | 1 | [21.67, 11.33, 36.15, 4.95, 4.95, 15.81, 2.94, 2.21] | 0.9468 |
|  | 2 | [23.24, 11.47, 37.64, 1.61, 4.96, 15.64, 3.21, 2.23] | 0.9634 |
| target3_x4 | 0 | [20.36, 10.54, 33.94, 8.98, 4.70, 14.17, 3.09, 4.21] | 0.8727 |
|  | 1 | [19.23, 10.05, 32.09, 9.90, 4.39, 14.03, 5.89, 4.41] | 0.8404 |
|  | 2 | [21.47, 10.60, 34.78, 3.23, 4.58, 14.45, 6.43, 4.46] | 0.8903 |
| target4_x2_stoop1.5 | 0 | [21.59, 11.18, 35.99, 4.49, 8.08, 15.03, 1.54, 2.11] | 0.9253 |
|  | 1 | [20.93, 10.94, 34.92, 4.95, 7.84, 15.27, 2.94, 2.21] | 0.9146 |
|  | 2 | [22.51, 11.11, 36.46, 1.61, 7.72, 15.15, 3.21, 2.23] | 0.9332 |

**实际采样审计**：每个 run 写 `sampler_epoch_class_counts.csv`（每 epoch 的 8 类计数）。每次 run 的每个 epoch 计数和 = n_train 且 8 类均 >0。60 epoch 观测合计占比 vs 解析期望的最大绝对偏差：seed42 15 runs **0.087pp**；seeds43/44 的 alpha0.35 6 runs **0.068pp**。全部审计记录在 validation JSON 的 `sampler_audit`；validator 还核对 train 权重/期望计数 == 预注册设计。

## 3. 预注册门限与判定规则

每条判据由 `protocol/oof_metrics.py:gate_assessment` 计算（阈值与 stage1 相同，未放宽），并保存 protocol 权威 gate JSON。

- **G1（双口径）**：mean-fold Macro-F1 增益 ≥ +2.00pp **且** pooled Macro-F1 增益 ≥ +2.00pp。
- **G2**：≥ 2/3 折的 per-fold Macro-F1 严格 > baseline。
- **G3**：pooled Accuracy Δ ≥ −1.00pp。
- **G4**：至少一种稀有类（operation / tumble / climb_over）pooled F1 Δ ≥ +5.00pp 且 recall Δ > 0（三类全报）。
- **G5（过程）**：仅预声明 sampler 权重改变；其它因子冻结；所有候选全报、无阈值放宽（spec 的 gate.no_threshold_relaxation=true）。

- **阶段 A（seed42 筛选）**：5 个候选全部跑；`gate_pass=true` 的候选才进入 seeds 43/44。
- **阶段 B（3-seed 确认）**：对通过者与 baseline 补跑 seeds 43/44；按预注册 3-seed 均值判据（G1a mean-fold≥2、G1b pooled≥2、G2 3-seed 平均逐折 delta>0 的折数≥2、G3 mean pooled Acc Δ≥−1.00、G4 ≥1 稀有类 mean F1 Δ≥+5 且 mean recall Δ>0）**并且 seed42 已过** → promoted。报 mean±sd（ddof=1, n=3）与每个 seed 的值；不丢 seed、不放宽阈值、不对失败候选追加 seed。

## 4. seed42 筛选结果（5 个候选 × 3 折 = 15 runs）

Baseline（seed42，取自 stage1 冻结 OOF；聚合时 assert 与 stage1 summary 一致）：pooled Acc **58.89%**、pooled Macro-F1 **39.68%**、mean-fold Macro-F1 **39.70±3.22%**。

| 候选 | pooled Acc % | pooled Macro-F1 % | mean-fold Macro-F1 % (sd) | Δmean-fold pp | Δpooled F1 pp | Δpooled Acc pp | folds↑ | rare↑ |
|---|---|---|---|---|---|---|---|---|
| baseline | 58.89 | 39.68 | 39.70±3.22 | — | — | — | — | — |
| alpha0.25 | 57.97 | 42.10 | 41.58±2.59 | +1.88 | +2.42 | -0.92 | 3/3 | 3/3 |
| alpha0.35 | 57.96 | 43.05 | 42.53±2.74 | +2.83 | +3.36 | -0.93 | 3/3 | 3/3 |
| target3_x2 | 57.79 | 41.29 | 40.80±2.57 | +1.10 | +1.60 | -1.10 | 2/3 | 3/3 |
| target3_x4 | 56.74 | 41.07 | 40.68±2.71 | +0.98 | +1.39 | -2.15 | 2/3 | 2/3 |
| target4_x2_stoop1.5 | 58.11 | 41.59 | 41.14±2.55 | +1.44 | +1.91 | -0.78 | 3/3 | 2/3 |

**逐条判据（✓=通过；G1a=mean-fold、G1b=pooled）：**

| 候选 | G1a | G1b | G2 | G3 | G4 | gate_pass |
|---|---|---|---|---|---|---|
| alpha0.25 | ✗ | ✓ | ✓ | ✓ | ✓ | FAIL |
| alpha0.35 | ✓ | ✓ | ✓ | ✓ | ✓ | PASS |
| target3_x2 | ✗ | ✗ | ✓ | ✗ | ✓ | FAIL |
| target3_x4 | ✗ | ✗ | ✓ | ✗ | ✓ | FAIL |
| target4_x2_stoop1.5 | ✗ | ✗ | ✓ | ✓ | ✓ | FAIL |

**逐折 Macro-F1（%）与 Accuracy（%）**（括号内为相对同折 baseline 的 pp 变化）：

| 候选 | f0 F1 | f1 F1 | f2 F1 | f0 Acc | f1 Acc | f2 Acc |
|---|---|---|---|---|---|---|
| baseline | 39.41 | 43.06 | 36.63 | 58.17 | 63.79 | 54.42 |
| alpha0.25 | 42.30 (+2.89) | 43.74 (+0.68) | 38.70 (+2.07) | 58.20 (+0.02) | 62.60 (-1.19) | 52.99 (-1.43) |
| alpha0.35 | 42.77 (+3.37) | 45.14 (+2.08) | 39.67 (+3.04) | 57.13 (-1.04) | 62.75 (-1.04) | 53.70 (-0.72) |
| target3_x2 | 41.47 (+2.07) | 42.96 (-0.10) | 37.96 (+1.33) | 57.60 (-0.58) | 62.61 (-1.18) | 52.97 (-1.45) |
| target3_x4 | 41.75 (+2.34) | 42.69 (-0.37) | 37.60 (+0.97) | 56.74 (-1.43) | 61.48 (-2.32) | 51.82 (-2.60) |
| target4_x2_stoop1.5 | 41.63 (+2.22) | 43.42 (+0.36) | 38.38 (+1.75) | 57.68 (-0.49) | 62.78 (-1.02) | 53.65 (-0.78) |

**判定**：

- `alpha0.25`: **4/5**；未过 G1a mean-fold +1.88pp < +2.00。
- `alpha0.35`: **PASS 5/5** → 进入 seeds 43/44 确认。
- `target3_x2`: **2/5**；未过 G1a mean-fold +1.10pp < +2.00；G1b pooled +1.60pp < +2.00；G3 Acc Δ -1.10pp < −1.00。
- `target3_x4`: **2/5**；未过 G1a mean-fold +0.98pp < +2.00；G1b pooled +1.39pp < +2.00；G3 Acc Δ -2.15pp < −1.00。
- `target4_x2_stoop1.5`: **3/5**；未过 G1a mean-fold +1.44pp < +2.00；G1b pooled +1.91pp < +2.00。

因此 `promotable_seed42 = ['alpha0.35']`、`best_candidate_seed42 = {'seed': 42, 'config': 'alpha0.35', 'mean_fold_macro_f1': 0.425295504983386, 'mean_fold_macro_f1_gain_pp': 2.831136616414298, 'pooled_macro_f1': 0.4304912536186012, 'pooled_accuracy': 0.5795502757742893}`；只对 `alpha0.35` 与 baseline 扩到 seeds 43/44（12 runs）。失败候选没有追加种子（预注册规则）。

## 5. 3-seed 确认（seeds 42/43/44，alpha0.35 vs baseline）

seed42 的 baseline 是 stage1 冻结 OOF；seed43/44 的 baseline 与 alpha0.35 按同折同配方在阶段 B 重训（baseline 用冻结 stage1 训练器；其 recipe 与 stage1 seed42 baseline 同折逐字段相等，除 seed/out_dir 等 run-specific 字段）。

### 5.1 逐 seed 指标与逐 seed gate

| seed | base Acc % | cand Acc % | ΔAcc pp | base pooled F1 % | cand pooled F1 % | Δpooled F1 pp | base mean-fold F1 % (sd) | cand mean-fold F1 % (sd) | Δmean-fold pp | 该 seed gate |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 58.89 | 57.96 | -0.93 | 39.68 | 43.05 | +3.36 | 39.70±3.22 | 42.53±2.74 | +2.83 | PASS |
| 43 | 58.53 | 57.64 | -0.89 | 39.15 | 42.84 | +3.68 | 39.48±3.71 | 42.27±2.83 | +2.79 | PASS |
| 44 | 58.55 | 57.49 | -1.06 | 38.87 | 42.82 | +3.95 | 39.21±3.58 | 41.69±2.16 | +2.48 | FAIL: G3 |

**逐 seed gate**：42 PASS、43 PASS、44 **FAIL（仅 G3）**。seed44 的 pooled Acc Δ = -1.064pp，略低于 −1.00pp；预注册的晋升规则是「seed42 通过 + 3-seed 均值通过」，不是每个 seed 都必须单独通过，因此 `alpha0.35` 仍被标为 promoted。**但这是必须披露的边界**：3-seed 平均 ΔAcc 仅比阈值宽松 0.038pp；逐 seed ΔAcc 为 -0.93, -0.89, -1.06pp。

### 5.2 3-seed 平均（mean±sd, ddof=1, n=3）

| 指标（3 seeds） | baseline | alpha0.35 | Δ = cand − base（pp） |
|---|---|---|---|
| pooled Macro-F1 (%) | 39.24±0.41 | 42.90±0.13 | +3.67±0.29 |
| mean-fold Macro-F1 (%) | 39.46±0.24 | 42.16±0.43 | +2.70±0.19 |
| pooled Accuracy (%) | 58.66±0.20 | 57.69±0.24 | -0.96±0.09 |
| mean-fold Accuracy (%) | 58.59±0.18 | 57.63±0.21 | -0.96±0.09 |
| pooled weighted F1 (%) | 57.41±0.24 | 57.35±0.22 | -0.06±0.09 |

### 5.3 3-seed 平均逐折 F1 变化与聚合门限

| fold | seed42 ΔF1 pp | seed43 ΔF1 pp | seed44 ΔF1 pp | mean±sd pp |
|---|---|---|---|---|
| fold0 | +3.37 | +3.55 | +3.01 | +3.31±0.28 |
| fold1 | +2.08 | +1.44 | +0.71 | +1.41±0.69 |
| fold2 | +3.04 | +3.38 | +3.72 | +3.38±0.34 |

**3-seed 聚合判据**（`three_seed_gate_report.json`；均值门限与逐 seed 同阈值，另加 seed42 已过）：

| 预注册 3-seed 条件 | 观测 | 通过 |
|---|---|---|
| G1a mean-fold Macro-F1 gain ≥ +2.00pp | +2.70±0.19 | ✓ |
| G1b pooled Macro-F1 gain ≥ +2.00pp | +3.67±0.29 | ✓ |
| G2 3-seed 平均逐折 Δ>0 的折数 ≥2/3 | 3/3（fold 均值 +3.31 / +1.41 / +3.38 pp） | ✓ |
| G3 pooled Accuracy Δ ≥ −1.00pp | -0.96±0.09 | ✓ |
| G4 ≥1 稀有类 F1 Δ≥+5pp 且 recall Δ>0 | operation: F1 +10.97, recall +17.14；tumble: F1 +10.55, recall +14.48；climb_over: F1 +9.10, recall +8.12 | ✓ |
| seed42 gate 已通过（前置条件） | seed42 PASS 5/5 | ✓ |
| 3 个 seed 都有完整结果 | 42, 43, 44 | ✓ |

**晋升判定：`promoted = ['alpha0.35']`；any_promoted = True；three_seed_mean_gate_pass = True；aggregate_criteria 7/7 全 true。** summary 的 `best_candidate_seed42` 与 `promotable_seed42` 均为 alpha0.35。

## 6. 3-seed 逐类指标（pooled OOF，n=28,284）

每一格是 seeds 42/43/44 的 mean±sd（ddof=1）；Δ = 候选 − baseline（相同 seed 配对，pp）。support 为 OOF 真实窗口数（3 seed 相同）。类序 walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over；稀有类用 * 标出。

| Class | support | F1 base | F1 alpha0.35 | ΔF1 pp | Recall base | Recall alpha0.35 | ΔRecall pp | ΔPrecision pp |
|---|---|---|---|---|---|---|---|---|
| walking | 6631 | 55.67±0.46 | 56.16±0.10 | +0.49±0.41 | 55.65±1.27 | 57.92±1.09 | +2.27±0.52 | -1.19±0.42 |
| sitting | 3390 | 72.42±0.48 | 72.55±0.42 | +0.13±0.68 | 74.00±1.60 | 73.09±1.35 | -0.91±1.96 | +1.12±1.03 |
| standing | 10952 | 67.09±0.33 | 65.71±0.24 | -1.38±0.10 | 72.25±0.52 | 66.91±0.67 | -5.34±0.80 | +1.94±0.63 |
| operation* | 523 | 19.72±1.59 | 30.69±2.16 | +10.97±3.64 | 13.64±1.24 | 30.78±2.63 | +17.14±3.54 | -5.30±6.21 |
| stoop | 1487 | 42.37±1.34 | 42.40±0.73 | +0.02±1.05 | 37.93±2.09 | 42.17±1.08 | +4.24±1.23 | -5.42±0.79 |
| lean_against | 4634 | 42.30±0.96 | 41.74±0.80 | -0.56±0.19 | 38.93±1.36 | 38.15±1.39 | -0.78±0.35 | -0.21±0.40 |
| tumble* | 359 | 13.91±1.86 | 24.46±1.56 | +10.55±1.17 | 10.77±1.85 | 25.26±1.53 | +14.48±0.56 | +3.93±0.70 |
| climb_over* | 308 | 0.41±0.36 | 9.51±0.54 | +9.10±0.40 | 0.22±0.19 | 8.33±0.50 | +8.12±0.32 | +6.38±5.09 |

- **稀有类改善（3/3 seed 一致）**：operation F1 +10.97±3.64pp（recall +17.14±3.54pp）、tumble +10.55±1.17pp（recall +14.48±0.56pp）、climb_over +9.10±0.40pp（recall +8.12±0.32pp）。三个 seed 的 `rare_classes_improved` 都是 operation/tumble/climb_over。
- **代价 / 非单调**：standing F1 -1.38±0.10pp（recall -5.34±0.80pp）；lean_against F1 -0.56±0.19pp；stoop F1 基本持平（+0.02±1.05pp，recall +4.24±1.23pp 但 precision -5.42±0.79pp）；operation precision -5.30±6.21pp。
- **绝对值**：climb_over F1 仍只有 9.51%（recall 8.33%），operation F1 30.69%，tumble 24.46%；因此“明显改善”是相对 baseline 的低基数而言，稀有类仍远未解决。

## 7. seed42 混淆矩阵（8×8；行=true，列=pred；类序见第 6 节）

### seed42 baseline

~~~
true\pred   walk    sit  stand   oper  stoop   lean tumble  climb
     walk   3596     91   2479     39     57    352     15      2
      sit     67   2557    147      3    138    443     32      3
    stand   1958    158   7960     56     69    715     26     10
     oper    134     15    176     78      4    113      3      0
    stoop    133    205    210      1    557    322     55      4
     lean    424    453   1595     45    200   1862     42     13
   tumble     48     88     25      1     70     81     46      0
    climb     43     52     54      2     69     80      8      0
~~~

### seed42 alpha0.35

~~~
true\pred   walk    sit  stand   oper  stoop   lean tumble  climb
     walk   3758     88   2203    106     85    345     31     15
      sit     67   2516    129      6    183    388     67     34
    stand   2205    162   7394    149    114    850     35     43
     oper    106     15    118    158      5    106     11      4
    stoop    109    186    186      3    632    255     75     41
     lean    464    474   1344     93    303   1814     87     55
   tumble     24     53     33      3     70     76     96      4
    climb     44     46     50      5     66     66      7     24
~~~

完整 CM 也在 `summary_stage2.json` 的 `oof[seed][cfg].pooled.confusion_matrix` 与 per-fold 对象里。

## 8. 验证与完整性

- `validation_stage2.json`（seed42 15 runs）：pass=**True**, n_runs_found=15/15, errors=0；stage1 manifest intact=True（111 files）；sampler max|dev|=0.087pp。检查：completed、history 60 行、best_epoch==argmax(val_macro_f1, tie lower loss, earlier)、ckpt 重算 best_val == metrics.best_val、argmax(probs)==y_pred、val 行属于协议 fold、y_true==labels、prereg hashes == 文件、sampler 权重/期望计数 == 预注册、per-epoch 采样计数 sum==n_train 且各类>0、old_test_used=false、val_used_for_selection=true。
- `validation_stage2_stageB.json`（seeds43/44 alpha0.35，6 runs）：pass=**True**, n_runs_found=6/6, errors=0；stage1 manifest intact=True；sampler max|dev|=0.068pp。
- `validation_stage2_baselines_B.json`（seeds43/44 baseline，6 runs）：pass=**True**, n=6/6, errors=0。baseline 由冻结 stage1 `cv_train_mlp.py` 训练；run_config 与 stage1 seed42 同折 baseline 除 run-specific 字段完全相等，args 除 seed/out_dir 相同；同样检查 60 行、best epoch、ckpt 重算、argmax、fold、labels、old_test_used=false。
- `verification_3seed.json`：独立地从 OOF npz 用 `protocol/oof_metrics.py` 的 summarize_oof / gate_assessment 重算：pass=**True**, n_checks=76, errors=0。覆盖 3 seed × (baseline,cand) 的 pooled macro-F1/Acc、mean-fold F1、逐折 F1；gate 三大 delta、gate_pass、criteria、folds、rare；protocol gate report["gate"] 与 summary 一致；multiseed mean/sd、fold mean、promotion flags、seeds_completed 等。
- `gate_consistency_seed42.txt`：5 个 seed42 protocol gate report 与 summary.gates 对比，max abs diff = 0.0；protocol pass 与 summary 一致。
- stage1 未被改写：stage1 manifest 111 文件在 seed42 与 stageB 的 validator 中均为 intact=true，mismatches=[]。
- `_check_gate_consistency.py`、`verify_stage2_3seed.py` 可重复运行；本报告的数值全部来自这些冻结 JSON，不手工转录。

## 9. 计算资源与耗时

- 新训练：**27 runs**（seed42 的 5 候选×3 folds = 15；seeds43/44 的 baseline×3 + alpha0.35×3 = 12），全部在 RTX 4070 Laptop 8GB、CUDA、torch 4 threads、deterministic 下完成；每 run 60 epochs。max-parallel=2（遵守 lead 的总并发节流）。
- 墙钟：seed42 screening **522.5s**（15 done，0 failed）；stageB **484.5s**（12 done，0 failed）；合计 **1007.0s ≈ 16.8 min**。
- 各 run metrics.json 的 elapsed_sec 之和：seed42 候选 15 runs **877.0s**；stageB 12 runs **843.3s**；27 个新 run 共 **1720.3s**（并行 wall 更短）。另有复用 stage1 的 baseline seed42（198.8s，未重训）；若把该冻结 baseline 计入则 30-run 等效总 1919.1s。
- 日志：`stage2/logs/`（每 run 一个 .log + orchestrator 输出），每 run 的 metrics/history/run_config 在 `stage2/runs/seed{seed}/fold{fold}/{config}/`。

**附录 A：run 级 best epoch 与 metrics 耗时（按 run 汇总）**

| seed | config | best epochs f0/f1/f2 | sum elapsed s |
|---|---|---|---|
| 42 | baseline | 49/54/57 | 198.8 |
| 42 | alpha0.25 | 55/49/58 | 236.3 |
| 42 | alpha0.35 | 51/51/49 | 215.2 |
| 42 | target3_x2 | 10/52/29 | 184.3 |
| 42 | target3_x4 | 14/56/50 | 131.0 |
| 42 | target4_x2_stoop1.5 | 37/40/58 | 110.3 |
| 43 | baseline | 52/59/53 | 221.6 |
| 43 | alpha0.35 | 41/57/53 | 188.2 |
| 44 | baseline | 60/51/58 | 209.6 |
| 44 | alpha0.35 | 20/60/50 | 223.9 |

## 10. 限制与解释边界

1. **样本与外效**：153 clips / 28,284 windows，单一数据源；这是内部 3-fold CV，不是外部验证。按任务规定，旧 test 完全未用于选择或报告，因此本报告不能提供旧 test 数字，也不能推断旧 test 会复现。
2. **Accuracy 门槛边界**：seed44 单独 gate 的 G3 失败（-1.064pp），3-seed 平均 -0.962±0.092pp 只在 −1.00pp 内留 0.038pp。预注册规则通过了（不要求每 seed 单独通过），所以 promotes；但“accuracy 无损”的说法不成立，实际是平均约 1pp accuracy 换 Macro-F1。
3. **改善集中在稀有类 recall**：operation recall 13.64→30.78%（+17.14pp），tumble 10.77→25.26（+14.48），climb_over 0.22→8.33（+8.12）；但 climb_over F1 绝对值只有 9.51%，且 operation/tumble 的 precision 仍低。standing recall 下降 5.34pp（F1 −1.38pp）；lean_against F1 −0.56pp。pooled Macro-F1 提升 3.67pp，但 pooled weighted F1 为 57.41→57.35%（-0.06pp）——改善是重分配 trade-off，不是免费午餐。
4. **选择效应**：这 5 个候选是在 stage1（alpha 0.5/0.75/1.0 未过）之后设计的第二轮预注册；预注册早于任何 stage2 训练，但候选空间由 stage1 结果启发，不是从零预注册。3-seed 第二阶段只对 seed42 过者扩容（预注册如此，未对失败者 seed-fishing）；仍需对 promoted 结果保留可能的选择偏差。
5. **统计不确定性**：n=3 seeds，mean±sd(ddof=1) 只描述训练随机性；没有做显著性检验、置信区间或嵌套 CV。val 同时用于选 best epoch（与 stage1 相同）会令报告指标略乐观。无 early stopping（固定 60 epochs）、无超参搜索（除预注册 candidate）、无 probability calibration、无决策阈值调整。
6. **未覆盖**：更细的 α 网格（0.35 邻域）、其它架构/优化器、其它数据集或旧 test 均未检验；label noise 等未分析。

## 11. 产物与复现

根目录 `D:\kuangshan\research_v2\mlp\`，stage2 在 `stage2\`。顶层副本是交付接口，原稿与全部验证文件在 stage2：

- `RESULTS_stage2.md`：本报告（`stage2\RESULTS_stage2.md` 原稿；顶层为同字节副本）。
- `summary_stage2.json`：机器可读全量结果（protocol、preregistration、gate_thresholds、candidates、gates[42/43/44]、runs、oof[pooled/per_fold]、seeds_completed、promotable_seed42），顶层同名副本。
- `stage2\three_seed_gate_report.json`：3-seed 门限判定与 promoted。
- `stage2\stage2_spec.json`、`stage2\STAGE2_PREREGISTRATION.md`：冻结预注册。
- `stage2\oof\`：9 个 .npz（7 个候选 OOF + baseline seed43/44；y_true、y_pred、probs、row_indices、fold、clip_ids）与 7 个 .json（pooled/per-fold/per-class/CM）。baseline seed42 在 stage1 的 `oof\baseline_seed42.npz`。
- `stage2\protocol_gate_reports\`：9 个 protocol 权威 gate JSON（5 个 seed42 候选、alpha0.35 seed43/44、baseline 43/44 self）。
- `stage2\runs\`：27 个新 run；每 run 含 `run_config.json`、`history.csv`（60 行）、`metrics.json`、`best_model.pth`、`val_predictions.npz`、`sampler_epoch_class_counts.csv`。
- `stage2\logs\`：每 run 日志与 orchestrator 输出。
- `stage2\validation_stage2.json`、`validation_stage2_stageB.json`、`validation_stage2_baselines_B.json`、`verification_3seed.json`、`gate_consistency_seed42.txt`。
- `stage2\manifest_sha256.json`：stage2 文件 sha256 清单（排除 `_smoke\`、`_dump*`、`__pycache__` 与 manifest 自身）；`top_level_copies_sha256.json` 记录顶层副本。
- stage1 未改写：`mlp\manifest_sha256.json` 覆盖的 111 个文件在 seed42/stageB validator 中均为 intact=true。

**复现命令（PowerShell，工作目录 stage2）**：

~~~powershell
$py = "D:\anaconda3.5\envs\stgcn\python.exe"
cd D:\kuangshan\research_v2\mlp\stage2
$env:PYTHONUNBUFFERED = "1"
& $py run_cv_stage2.py --seeds 42 --max-parallel 2 --epochs 60
& $py run_cv_stage2_stageB.py --seeds 43,44 --configs baseline,alpha0.35 --max-parallel 2 --epochs 60
& $py aggregate_oof_stage2.py --seeds 42,43,44
& $py materialize_baseline_oof.py
& $py multiseed_gate_stage2.py
& $py validate_stage2.py --seeds 42
& $py validate_stage2.py --seeds 43,44 --configs alpha0.35 --out validation_stage2_stageB.json
& $py validate_stage2_baselines.py --seeds 43,44
& $py verify_stage2_3seed.py
& $py make_results_stage2.py
& $py make_manifest_stage2.py
~~~

注：protocol gate report 由 `research_v2/protocol/oof_metrics.py` CLI 逐个生成（例如 `--npz oof\alpha0.35_seed42.npz --folds-json ..\..\protocol\mlp_folds.json --baseline ..\oof\baseline_seed42.npz --out protocol_gate_reports\gate_alpha0.35_seed42.json`）；seed43/44 baseline 使用 `stage2/oof/baseline_seed43.npz` 等。`verify_stage2_3seed.py` 的控制台 JSON 结果保存为 `verification_3seed.json`。

## 12. 哈希锚点

| 对象 | sha256 |
|---|---|
| protocol/mlp_folds.json | 33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416 |
| stage2/stage2_spec.json | 31f180e891743b81cee7eb8f4aaceda5a08df26b294d4db33b5710ef6c098fc1 |
| stage2/STAGE2_PREREGISTRATION.md | 666981ffcaffc148bd08f7be1257eccca75b62aa45ac0464250743da26bd06d7 |
| stage2/stage2_configs.py | 88937c76ceea1eb5ed55ca4aa1b59438c1100b5744dcc1a87ffdde4f8cdc6498 |
| stage2/cv_train_mlp_stage2.py | 851e526b70d725ac77c3f77f4fe4282844f5d2f1374a3c1837027a7be119e230 |
| stage1/oof/baseline_seed42.npz | 1b43de00c73db2727b899be5e2f0b8fcbf0311a19de7227f02b7f64d12e06053 |
| stage1/summary.json | ef44dac8bff0747c7bdbdbd1e029d2c171af49d73ce60361ddc3ab26449d3b9e |

- 本报告由 `make_results_stage2.py` 从冻结 JSON 生成，生成时间为 2026-12-24T23:17:39+08:00。
- 结果 JSON 生成时间：summary 2026-12-24T15:11:13Z；3-seed gate report 2026-12-24T15:11:18Z。

