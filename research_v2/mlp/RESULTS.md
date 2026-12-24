# MLP v2 — 153-clip 共享三折 OOF 结果（seed42 screen）

**Owner**: v2-mlp（task-14） · **协议**: `research_v2/protocol/PROTOCOL.md` v1（已冻结） · **生成**: 2026-12-24T14:45:08Z

> **状态：⛔ seed42 screen 未过预注册门限 → 按 PROTOCOL §3.3 记录负结果并停止；seed43/44 未运行。**

## 0. 摘要

- **Baseline（旧 formal M0 配置，无采样，seed42）**：pooled OOF **Acc 58.89% / Macro-F1 39.68%**；三折平均 per-fold Macro-F1 **39.70%**（sd 3.22pp，仅描述 3 折）。
- **最强候选 alpha=0.50**：pooled OOF **Acc 56.43% / Macro-F1 42.55%**；三折平均 Macro-F1 **41.84%**。G1 双口径（+2.87pp pooled，+2.14pp mean-fold）、G2（3/3 折改善）、G4（3 个稀有类全部改善）通过；**G3 失败：pooled Acc −2.46pp（允许降幅 ≤1.00pp）** → gate_pass=False（4/5）。
- **alpha=0.75**：mean-fold +1.02pp、pooled +1.46pp（G1 未达 +2pp）、Acc −4.51pp → gate_pass=False。
- **alpha=1.00**：mean-fold −0.39pp、pooled +0.04pp、Acc −7.19pp → gate_pass=False。
- **没有任何候选通过全部 G1–G4**。按预注册流程 seed42 不过即停止；**不跑 seed43/44**（不挑 seed）。alpha=0.50 仅记作“最接近门限的候选（exploratory, not promotable）”。
- 旧 test 全程未使用（run_config: old_test_used=false, test_evaluated=false）；旧 test 的历史数（62.52 / 40.69）不是本表基线，也不与之比较。

## 1. 实验设置（均与协议一致）

- **折**：`research_v2/protocol/mlp_folds.json`（schema v2-mlp-folds-v1, seed 20261224, sha256 `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`）。每折 51 val clips / 102 train clips；val rows 8334 / 10145 / 9805，train rows 19950 / 18139 / 18479；153 clips 各恰好当一次 val → 28284 行全 OOF（无旧 test）。
- **标准化（per-fold, leakage-safe）**：对 valid 点逆变换旧 train-107 标准化 → 仅用该折 train valid 点（ddof=0, float64）重 fit mean/std → 应用至 train+val；invalid 点四通道保持 0，confidence/valid_mask 不动，val 从不参与拟合。与协议 `fold_standardization.build_fold_features` 独立 cross-check：3 折 stats 完全相等（max abs diff 0.0），X_new 逐位相等（28284×56，max abs diff 0.0）→ `norm_crosscheck_vs_protocol.json`。
- **模型 M0**：`BaselineMLP` 56→128→64→8（Linear+BatchNorm1d+ReLU，Dropout 0.3/0.2），16,456 参数；直接 import `mlp_work/model_mlp.py` / `train_mlp.py` 的同一实现与 `compute_classification_metrics` / `save_model_checkpoint` / `set_seed(deterministic=True)`。
- **优化**：60 epochs，batch 128，AdamW lr 1e-3 / wd 1e-4，plain CE（loss 无类权，无 label smoothing）；CUDA；torch 2.13.0+cu126，Python 3.12.13，numpy 2.5.1，RTX 4070 Laptop 8GB；torch threads 4。
- **每 epoch**：`model.eval()` 下分别算 train 与 val 指标（train 指标不是 train-mode）；**best 选择 = val Macro-F1 最大，tie → val loss 低，再 tie → 更早 epoch**；val 只用于选 epoch/报告，不参与梯度或标准化。
- **baseline 采样**：每 epoch `np.random.default_rng(seed).permutation(n_train)`（与旧 formal M0 一致）。
- **WeightedRandomSampler**：`weights = n_c^{-alpha}[y_train]`（n_c=train 标签类别计数），`num_samples=n_train`，`replacement=True`，`generator=torch.Generator(cpu).manual_seed(seed)` 跨 epoch 持久；loss 仍为无权 CE；val 分布不变。alpha ∈ {0.50, 0.75, 1.00} 为 WORKFLOW 预声明三档。
- **seed**：仅 42（screen）；43/44 未跑（见 §6）。
- **验证**：12/12 run 全部 completed，history 60 行，best_epoch == argmax(val_macro_f1)，best checkpoint 重载重算 == metrics.best_val，val probs.argmax == y_pred，old_test_used=false，val_used_for_selection=true → `validation_seed42.json` (**pass=true**)；每个 (config, fold) 每类 support == protocol val_class_sample_counts。

类别顺序（协议固定）：walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over；稀有类 = operation, tumble, climb_over。pooled OOF 各类 support：6631 / 3390 / 10952 / 523 / 1487 / 4634 / 359 / 308。

## 2. Seed42 门限判定（pre-registered；`oof_metrics.py` 为唯一机器判定）

| Gate | 条件 |
|---|---|
| G1 | `mean_fold_macro_f1_gain_pp >= 2.00` **且** `pooled_macro_f1_gain_pp >= 2.00`（双口径） |
| G2 | 3 折中至少 2 折 per-fold macro-F1 delta 严格 > 0 |
| G3 | pooled accuracy delta >= −1.00pp |
| G4 | operation / tumble / climb_over 至少 1 类 pooled F1 delta >= +5.00pp 且 recall delta > 0 |
| G5 | 过程可比：仅改 sampler alpha，其余（数据/折/标准化/架构/优化器/epoch/seed）与 baseline 相同；跑前声明 |

| config | mean-fold Macro-F1 (%) | Δ mean-fold (pp) | pooled Macro-F1 (%) | Δ pooled (pp) | pooled Acc (%) | Δ Acc (pp) | 改善折 | 稀有类改善 | gate_pass |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| baseline | 39.70 | — | 39.68 | — | 58.89 | — | — | — | — |
| alpha0.50 | 41.84 | +2.14 | 42.55 | +2.87 | 56.43 | -2.46 | 3/3 (0,1,2) | operation,tumble,climb_over | **FAIL** |
| alpha0.75 | 40.72 | +1.02 | 41.15 | +1.46 | 54.38 | -4.51 | 2/3 (0,2) | operation,tumble,climb_over | **FAIL** |
| alpha1.00 | 39.31 | -0.39 | 39.72 | +0.04 | 51.70 | -7.19 | 1/3 (0) | tumble,climb_over | **FAIL** |

| config | G1 mean-fold ≥ +2pp | G1 pooled ≥ +2pp | G2 ≥2/3 折 | G3 Acc ≥ −1pp | G4 ≥1 稀有类 | gate_pass |
|---|---|---|---|---|---|---|
| alpha0.50 | ✅ +2.14pp | ✅ +2.87pp | ✅ 3/3 | ❌ -2.46pp | ✅ operation,tumble,climb_over | **FAIL** |
| alpha0.75 | ❌ +1.02pp | ❌ +1.46pp | ✅ 2/3 | ❌ -4.51pp | ✅ operation,tumble,climb_over | **FAIL** |
| alpha1.00 | ❌ -0.39pp | ❌ +0.04pp | ❌ 1/3 | ❌ -7.19pp | ✅ tumble,climb_over | **FAIL** |

**结论：无候选通过。** alpha=0.50 只差 G3（Accuracy 实降 2.46pp，允许 ≤1.00pp）；alpha=0.75 差 G1 与 G3；alpha=1.00 差 G1、G2、G3。

逐折 Macro-F1 delta（cand − baseline, pp）：

- alpha0.50: fold0 +3.93, fold1 +0.17, fold2 +2.31
- alpha0.75: fold0 +2.85, fold1 -0.17, fold2 +0.39
- alpha1.00: fold0 +0.93, fold1 -1.22, fold2 -0.87

G5：三档候选只改 sampler alpha；同一数据/折/标准化/模型/优化器/epoch 预算/seed；候选来自 WORKFLOW 预声明，全部报告（含失败）。**G5 通过。**

权威机器判定：`research_v2/protocol/oof_metrics.py` 对每个候选生成的 `protocol_gate_reports/gate_<cfg>_seed42.json`；与 `summary.json.gates` 的增益/Acc/gate_pass 数值一致（abs diff < 1e-12），且 baseline 自比 gate_pass=False。

## 3. 详细结果（seed42，28284 行 OOF）

### 3.1 逐折（best checkpoint；每折 val = 51 clips 全行）

| config | fold | best epoch | val Macro-F1 (%) | val Acc (%) | n |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 49 | 39.41 | 58.17 | 8334 |
| baseline | 1 | 54 | 43.06 | 63.79 | 10145 |
| baseline | 2 | 57 | 36.63 | 54.42 | 9805 |
| alpha0.50 | 0 | 60 | 43.33 | 55.92 | 8334 |
| alpha0.50 | 1 | 22 | 43.23 | 61.67 | 10145 |
| alpha0.50 | 2 | 58 | 38.94 | 51.45 | 9805 |
| alpha0.75 | 0 | 47 | 42.25 | 54.07 | 8334 |
| alpha0.75 | 1 | 48 | 42.89 | 60.10 | 10145 |
| alpha0.75 | 2 | 58 | 37.02 | 48.72 | 9805 |
| alpha1.00 | 0 | 29 | 40.33 | 49.90 | 8334 |
| alpha1.00 | 1 | 50 | 41.84 | 58.47 | 10145 |
| alpha1.00 | 2 | 56 | 35.76 | 46.22 | 9805 |

| config | 三折平均 Macro-F1 (%) | sd (pp) | 三折平均 Acc (%) | sd (pp) | pooled Macro-F1 (%) | pooled Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 39.70 | 3.22 | 58.80 | 4.72 | 39.68 | 58.89 |
| alpha0.50 | 41.84 | 2.51 | 56.34 | 5.12 | 42.55 | 56.43 |
| alpha0.75 | 40.72 | 3.22 | 54.30 | 5.69 | 41.15 | 54.38 |
| alpha1.00 | 39.31 | 3.17 | 51.53 | 6.29 | 39.72 | 51.70 |

（sd 为 3 个折值的 sample sd (ddof=1)，仅描述性；非同 seed 重复的方差估计。headline = pooled OOF Macro-F1，门限须同时满足 mean-fold 与 pooled。）

### 3.2 Pooled OOF 汇总（28284 行）

| config | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|---:|---:|
| baseline | 58.89 | 42.43 | 38.46 | 39.68 | 57.69 |
| alpha0.50 | 56.43 | 41.46 | 44.85 | 42.55 | 56.65 |
| alpha0.75 | 54.38 | 39.88 | 45.13 | 41.15 | 55.40 |
| alpha1.00 | 51.70 | 38.38 | 46.16 | 39.72 | 53.29 |

### 3.3 逐类 pooled OOF F1（%，括号 = 相对 baseline 的 pp delta）

| class | support | baseline | alpha0.50 | alpha0.75 | alpha1.00 |
|---|---:|---:|---:|---:|---:|
| walking | 6631 | 55.18 | 55.22 (+0.04) | 55.89 (+0.71) | 53.96 (-1.22) |
| sitting | 3390 | 72.96 | 71.83 (-1.13) | 70.33 (-2.63) | 70.53 (-2.43) |
| standing | 10952 | 67.46 | 65.22 (-2.24) | 62.44 (-5.02) | 59.74 (-7.72) |
| operation | 523 | 20.86 | 28.55 (+7.69) | 26.27 (+5.42) | 21.98 (+1.13) |
| stoop | 1487 | 42.02 | 41.69 (-0.33) | 39.63 (-2.39) | 37.16 (-4.86) |
| lean_against | 4634 | 43.29 | 40.68 (-2.61) | 40.97 (-2.32) | 38.14 (-5.15) |
| tumble | 359 | 15.70 | 26.65 (+10.95) | 22.92 (+7.23) | 25.53 (+9.83) |
| climb_over | 308 | 0.00 | 10.58 (+10.58) | 10.74 (+10.74) | 10.71 (+10.71) |

### 3.4 逐类 pooled OOF Recall（%，括号 = 相对 baseline 的 pp delta）

| class | support | baseline | alpha0.50 | alpha0.75 | alpha1.00 |
|---|---:|---:|---:|---:|---:|
| walking | 6631 | 54.23 | 56.13 (+1.90) | 59.10 (+4.87) | 55.47 (+1.24) |
| sitting | 3390 | 75.43 | 71.00 (-4.42) | 68.53 (-6.90) | 69.65 (-5.78) |
| standing | 10952 | 72.68 | 65.09 (-7.59) | 58.20 (-14.48) | 53.87 (-18.81) |
| operation | 523 | 14.91 | 37.28 (+22.37) | 41.87 (+26.96) | 46.65 (+31.74) |
| stoop | 1487 | 37.46 | 42.50 (+5.04) | 42.97 (+5.51) | 46.07 (+8.61) |
| lean_against | 4634 | 40.18 | 36.75 (-3.43) | 37.25 (-2.93) | 33.15 (-7.03) |
| tumble | 359 | 12.81 | 37.05 (+24.23) | 32.31 (+19.50) | 40.11 (+27.30) |
| climb_over | 308 | 0.00 | 12.99 (+12.99) | 20.78 (+20.78) | 24.35 (+24.35) |

### 3.5 逐类 pooled OOF Precision（%，括号 = 相对 baseline 的 pp delta）

| class | support | baseline | alpha0.50 | alpha0.75 | alpha1.00 |
|---|---:|---:|---:|---:|---:|
| walking | 6631 | 56.16 | 54.34 (-1.82) | 53.00 (-3.16) | 52.54 (-3.63) |
| sitting | 3390 | 70.65 | 72.68 (+2.02) | 72.23 (+1.58) | 71.44 (+0.78) |
| standing | 10952 | 62.94 | 65.35 (+2.40) | 67.36 (+4.41) | 67.05 (+4.11) |
| operation | 523 | 34.67 | 23.13 (-11.53) | 19.14 (-15.52) | 14.38 (-20.29) |
| stoop | 1487 | 47.85 | 40.91 (-6.95) | 36.77 (-11.09) | 31.14 (-16.72) |
| lean_against | 4634 | 46.93 | 45.55 (-1.38) | 45.52 (-1.41) | 44.90 (-2.03) |
| tumble | 359 | 20.26 | 20.81 (+0.55) | 17.76 (-2.50) | 18.73 (-1.54) |
| climb_over | 308 | 0.00 | 8.93 (+8.93) | 7.24 (+7.24) | 6.87 (+6.87) |

### 3.6 Pooled OOF 混淆矩阵

行 = 真实类，列 = 预测类，类顺序 walking…climb_over；每 config 的 8×8 计数（含全部 28284 行）。逐折 CM 见 `summary.json` 的 `oof[42][cfg].per_fold[f].confusion_matrix`。

**baseline**

```text
true\pred            0       1       2       3       4       5       6       7
walking(0)        3596      91    2479      39      57     352      15       2
sitting(1)          67    2557     147       3     138     443      32       3
standing(2)       1958     158    7960      56      69     715      26      10
operation(3)       134      15     176      78       4     113       3       0
stoop(4)           133     205     210       1     557     322      55       4
lean_against(5)     424     453    1595      45     200    1862      42      13
tumble(6)           48      88      25       1      70      81      46       0
climb_over(7)       43      52      54       2      69      80       8       0
```

**alpha0.50**

```text
true\pred            0       1       2       3       4       5       6       7
walking(0)        3722      82    2097     191     108     339      44      48
sitting(1)          58    2407     100      16     207     407     128      67
standing(2)       2285     152    7129     262     138     844      60      82
operation(3)        92      13     107     195       8      96       9       3
stoop(4)           119     174     156      12     632     224      88      82
lean_against(5)     508     398    1259     158     328    1703     163     117
tumble(6)           29      43      11       2      75      57     133       9
climb_over(7)       36      43      50       7      49      69      14      40
```

**alpha0.75**

```text
true\pred            0       1       2       3       4       5       6       7
walking(0)        3919      89    1690     269     134     343      66     121
sitting(1)          63    2323      88      32     246     369     111     158
standing(2)       2642     168    6374     346     193     960      80     189
operation(3)       100       9      67     219      11     100       7      10
stoop(4)           103     160     133      30     639     194     103     125
lean_against(5)     509     393    1057     223     371    1726     151     204
tumble(6)           25      38      13      16      91      47     116      13
climb_over(7)       33      36      41       9      53      53      19      64
```

**alpha1.00**

```text
true\pred            0       1       2       3       4       5       6       7
walking(0)        3678     107    1657     427     202     304      78     178
sitting(1)          56    2361      65      36     282     268     141     181
standing(2)       2630     184    5900     616     297     974     116     235
operation(3)        66       8      64     244      19      92      17      13
stoop(4)            76     147     125      29     685     169     110     146
lean_against(5)     455     423     943     320     553    1536     154     250
tumble(6)           20      37       4      17      97      26     144      14
climb_over(7)       20      38      41       8      65      52       9      75
```

## 4. 每折标准化记录（输入分布，before/after）

- old mean_x = 0.0009866577909566885, std_x = 0.18440833372765947；old mean_y = −0.11909850187276706, std_y = 0.48463969433935117（旧 train-107 的 valid 点；**不能直接用**，因为旧 train 与每个新折的 val 重叠）
- 逆变换（valid 点）→ fold-train valid 点重 fit（ddof=0, float64）→ 全量 valid 点重标准化；invalid 点全 0 不变；conf/mask 原样。

| fold | n train valid pts | mean_x | std_x | mean_y | std_y |
|---|---:|---:|---:|---:|---:|
| 0 | 279197 | 0.001008996640 | 0.188738968503 | -0.118479059765 | 0.486205503172 |
| 1 | 253832 | 0.002940388176 | 0.194026644085 | -0.120717437663 | 0.484952825686 |
| 2 | 258601 | -0.000283620551 | 0.179531032024 | -0.108834685864 | 0.469713135340 |

| fold | train after refit: mean_x / std_x / mean_y / std_y | val after refit (用 train stats): mean_x / std_x / mean_y / std_y |
|---|---|---|
| 0 | -5.47e-10 / 1.000 / -1.31e-09 / 1.000 | 0.003543 / 0.977978 / 0.016983 / 0.959493 |
| 1 | 0.00e+00 / 1.000 / -2.40e-09 / 1.000 | -0.024919 / 0.903261 / 0.026852 / 0.973959 |
| 2 | 1.89e-09 / 1.000 / -1.89e-09 / 1.000 | 0.023935 / 1.123480 / -0.044289 / 1.064307 |

| fold | 重标准化后相对原始 features 的 max |Δ| | 与协议 build_fold_features 的 X_new max|Δ| |
|---|---:|---:|
| 0 | 0.133181 | 0.0 |
| 1 | 0.297546 | 0.0 |
| 2 | 0.164620 | 0.0 |

→ 与协议独立实现的 3 折 stats **max|Δ| = 0.0**；X_new **逐位一致**（`X_new_equal_exactly=true`）。重标准化确实改变了旧 train-107 的输入分布（max|Δ|≈0.133），不是直接复用原 features。

### 4.1 每折 train/val 类别计数（协议 folds）

| fold | split | walking | sitting | standing | operation | stoop | lean_against | tumble | climb_over | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | train | 4654 | 2410 | 7759 | 448 | 1075 | 3240 | 154 | 210 | 19950 |
| 0 | val | 1977 | 980 | 3193 | 75 | 412 | 1394 | 205 | 98 | 8334 |
| 1 | train | 4151 | 2170 | 6926 | 449 | 948 | 3028 | 267 | 200 | 18139 |
| 1 | val | 2480 | 1220 | 4026 | 74 | 539 | 1606 | 92 | 108 | 10145 |
| 2 | train | 4457 | 2200 | 7219 | 149 | 951 | 3000 | 297 | 206 | 18479 |
| 2 | val | 2174 | 1190 | 3733 | 374 | 536 | 1634 | 62 | 102 | 9805 |

### 4.2 采样器期望每 epoch 类别占比（fold0 train 为例，由 n_c^{-alpha} 推导；实际 draw 见 sampler_epoch_class_counts.csv）

| class | 原始 train 占比 | alpha0.50 | alpha0.75 | alpha1.00 |
|---|---:|---:|---:|---:|
| walking | 23.3% | 19.9% | 16.6% | 12.5% |
| sitting | 12.1% | 14.3% | 14.1% | 12.5% |
| standing | 38.9% | 25.7% | 18.8% | 12.5% |
| operation | 2.2% | 6.2% | 9.2% | 12.5% |
| stoop | 5.4% | 9.6% | 11.5% | 12.5% |
| lean_against | 16.2% | 16.6% | 15.1% | 12.5% |
| tumble | 0.8% | 3.6% | 7.1% | 12.5% |
| climb_over | 1.1% | 4.2% | 7.6% | 12.5% |

## 5. 资源与耗时

- **总 wall**：450.5 s（7.5 min），12 runs，max-parallel 2（或排程器到点立即补位）；无失败（done=12, failed=0, rc=0）。12 run elapsed 之和 = 782.0 s。
- 每 run 40.1–77.3 s；60 epochs，无 early stopping；best epoch 如下。screen 期间同一 GPU 另有 v2-stgcn 的 2 个训练进程（共享 RTX 4070 Laptop 8GB），epoch 时间因此偏长。

| config | fold | best epoch | elapsed (s) |
|---|---:|---:|---:|
| baseline | 0 | 49 | 65.1 |
| baseline | 1 | 54 | 59.9 |
| baseline | 2 | 57 | 73.8 |
| alpha0.50 | 0 | 60 | 77.3 |
| alpha0.50 | 1 | 22 | 71.6 |
| alpha0.50 | 2 | 58 | 72.1 |
| alpha0.75 | 0 | 47 | 75.2 |
| alpha0.75 | 1 | 48 | 71.6 |
| alpha0.75 | 2 | 58 | 64.4 |
| alpha1.00 | 0 | 29 | 67.8 |
| alpha1.00 | 1 | 50 | 43.0 |
| alpha1.00 | 2 | 56 | 40.1 |

运行环境：Python 3.12.13 / torch 2.13.0+cu126 / numpy 2.5.1 / Windows-11 / RTX 4070 Laptop 8GB；device=cuda；torch.set_num_threads(4)；deterministic=True。

## 6. 解释、失败原因与下一步（未执行）

**为什么不过：G3（Accuracy 降幅）是唯一卡住 alpha=0.50 的门。** alpha=0.50 的 Macro-F1 双口径都过了 +2pp（pooled +2.87pp，mean-fold +2.14pp），3/3 折改善，3 个稀有类全部达到 G4：
- operation：F1 20.86→28.55（+7.69pp），recall 14.91→37.28（+22.37pp），precision 34.67→23.13
- tumble：F1 15.70→26.65（+10.95pp），recall 12.81→37.05（+24.23pp），precision 20.26→20.81
- climb_over：F1 0.00→10.58（+10.58pp），recall 0.00→12.99（+12.99pp），precision 0.00→8.93

代价在多数类：standing F1 67.46→65.22（−2.24pp，recall −7.59pp）、lean_against 43.29→40.68（−2.61pp，recall −3.43pp）、sitting 72.96→71.83（−1.13pp，recall −4.42pp），结果 **pooled Acc 58.89→56.43（−2.46pp）**，超过允许的 1.00pp。按预注册门限不能因 Macro-F1 上升而放宽 accuracy 约束。

**alpha 增大并没有更好**：Accuracy 58.89→56.43→54.38→51.70 单调下降；pooled Macro-F1 39.68→42.55→41.15→39.72 在 0.50 达峰；稀有类 recall 继续上升但 precision 下降（比如 alpha1.00 时 operation recall 46.65% 但 precision 仅 14.38%），多数类被压得更狠。过度过采样（0.75/1.00）把 Macro-F1 的收益也吃掉了。

**按协议停止**：PROTOCOL §3.3 明确 seed42 不过 → 记负结果、停止，不得再跑 43/44 挑一个能过的。因此 **seed43/44 未运行**，也没有 3-seed 均值±sd 可报（这是流程要求，不是遗漏）。

**若 lead 决定继续（仅建议，未执行，需先修订预注册）**：唯一有信息量的未测区域是更弱的 alpha ∈ (0, 0.50)（如 0.25–0.35）——可能把 Acc 降幅压回 ≤1pp 同时保留一部分 Macro-F1 增益，但这不是当前声明的候选，须先预注册新 alpha 并重新走 seed42 screen。也可考虑对稀有类更细的代价控制（如仅对 tumble/climb_over 加权、或 alpha 按类分档），同样属于新候选、需预注册。

## 7. 限制

- **单 seed**：只有 seed42。没有 3-seed 重复，不能给跨 seed 方差/置信区间；三折 sd 只是 3 个折值描述。按协议未跑 43/44。
- **绝对数不可与旧 split 比较**：153 clips 含 56 个旧 STGCN 折外的新 clips；旧 M0 test（62.52/40.69）是旧 split 历史，本表全部是新折 OOF（seed42 baseline 58.89/39.68）。
- **采样超参只测了预声明 3 档**；未测 alpha<0.5；未做阈值/温度校准、TTA、集成、focal loss 等（超出本任务授权范围）。
- **best epoch 用 val Macro-F1 选择**（协议要求）→ 表中 best val 指标是“选后”的数，稍有乐观；pooled OOF 同样如此（所有折都被用于选 epoch）。没有独立 test，也不允许用旧 test。
- **折 n 不等**（8334/10145/9805）→ mean-fold 与 pooled 加权不同；两者都报，headline 用 pooled，门限用双口径。
- 每次 epoch 的 sampler draw 是随机（有放回）的，但 generator seed 固定 → 可复现；full seed42 未重跑做 determinism 复验，早先 smoke 的双跑显示 baseline 同 seed 预测一致（仅耗时不同）。
- 结论仅对 MLP M0 + 56 维特征 + 该三折成立，不能外推到 STGCN。

## 8. 产物与复现

全部在 `D:\kuangshan\research_v2\mlp\`：

| 路径 | 内容 |
|---|---|
| `RESULTS.md` | 本文件 |
| `summary.json` | 全部数值：runs / per-fold / pooled / per-class / CM / gates / normalization（主交付） |
| `oof/{config}_seed42.npz` | pooled OOF：y_true,y_pred,probs[28284,8],row_indices(0..28283),fold,clip_ids |
| `oof/{config}_seed42.json` | 单 config 的 pooled + per_fold 指标文档 |
| `protocol_gate_reports/gate_{config}_seed42.json` | `protocol/oof_metrics.py` 的权威 gate 报告（含 baseline 自比） |
| `runs/seed42/fold{0,1,2}/{config}/` | best_model.pth, history.csv, metrics.json, run_config.json, val_predictions.npz, sampler_epoch_class_counts.csv ×12 |
| `logs/` | 12 个训练 log + aggregate log + run_cv out log |
| `orchestrator_state.json` | 排程状态（done=12, failed=0, elapsed_sec=450.5） |
| `cv_train_mlp.py` / `run_cv.py` / `aggregate_oof.py` | 训练入口 / 排程 / OOF聚合+gate |
| `check_norm_vs_protocol.py` + `norm_crosscheck_vs_protocol.json` | 与协议标准化 cross-check 证据 |
| `validate_seed42.py` + `validation_seed42.json` | 12 run 独立校验（pass=true） |
| `manifest_sha256.json` | 111 个交付文件（不含 _smoke 与自身）的 sha256 + 字节数 |
| `make_manifest.py` | 生成 manifest 的脚本 |
| `make_results.py` | 本文件生成脚本 |
| `_smoke/` | 2-epoch smoke test（非协议折；仅工程验证，**不进任何结果**） |

复现：

```powershell
$py = "D:\anaconda3.5\envs\stgcn\python.exe"; $env:PYTHONUNBUFFERED = "1"
cd D:\kuangshan\research_v2\mlp
& $py run_cv.py --seeds 42 --max-parallel 2 --epochs 60
& $py aggregate_oof.py --seeds 42
& $py check_norm_vs_protocol.py
& $py validate_seed42.py
& $py make_results.py
# protocol gate（每候选）:
& $py ..\protocol\oof_metrics.py --npz oof\alpha0.50_seed42.npz --folds-json ..\protocol\mlp_folds.json --baseline oof\baseline_seed42.npz --out protocol_gate_reports\gate_alpha0.50_seed42.json
```

来源哈希（run_config.json 记录）：protocol mlp_folds.json `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`；features.npy `3ab9779f71098f9c88a52ac5da822e3123eb6c2424499ccabde42b436227a7c3`；labels.npy `c9be12af5fb7a4f802f52151d5575cddbd032ea9ca9774b868db7b38da639dc7`；samples.jsonl `780a055b4fcaf4e332fa626d6b4844d1cbd176b023a2af6f7fb9b19ad6a865bf`；dataset_meta.json `b99e9ceb109ccf70f41953b6127b5fc17c8e9b20f59ee41877111126755b7889`；legacy model_mlp.py `6e9039852e1df145776a81822626a83ddc279746ed7a399732f058a659e008a6`；legacy train_mlp.py `61119a9581367f2e86fb34ce8f3f95904c53a674d8b91540b79deef03a009725`。

## 9. 判定一览（给 lead / verifier）

- **Promotable candidate: none.** seed42 screen: baseline + 3 alphas all evaluated; no alpha passes G1–G4.
- **Closest candidate (exploratory only): alpha0.50** — needs a protocol change to the accuracy constraint, which was pre-registered and is not relaxed post hoc.
- **Seeds 43/44: NOT run** (per PROTOCOL §3.3 stop rule after seed42 screen fail).
- **Old test: never touched** for any new CV number/selection.
- Independent checks: protocol oof_metrics gate agrees; normalization crosscheck exact; 12/12 run validation pass; OOF coverage 28284 unique rows = 153 clips, per-fold n and per-class support match protocol.

