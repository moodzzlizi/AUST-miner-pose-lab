# D97 dense-allstart STGCN AUG — 三 seed 结果（task-17）

- 报告生成 UTC：2026-12-24T15:27:42Z；机器可读来源：[summary_dense.json](summary_dense.json)、[verification_dense.json](dense_d97/verification_dense.json)、[build_manifest.json](dense_d97/build_manifest.json)。
- 数据：D97 = dense_allstart 的 fold>=0（7195 窗 / 97 clip）；C0 subset = D97 中 is_baseline_window 的 1936 窗。所有指标为窗口级 OOF；折按 clip 分组（同 clip 不跨折）。
- 门限：seed42 先按 protocol 双口径 + G1–G5 筛选通过后才补跑 seeds 43/44；最终用 3-seed 均值（mean ± sample sd, ddof=1, n=3）的五项门限决定 promoted。没有旧 test 参与训练或选择。

## 0. 结论
- **D97 full（n=7195）**：候选 3seed pooled Acc **65.39%**、pooled Macro-F1 **39.57%**、mean-fold Macro-F1 **39.52%**；baseline-on-D97 分别为 60.86% / 34.88% / 34.76%。Δ（mean-fold Macro-F1）**+4.76pp**、Δ pooled F1 **+4.68pp**、Δ Acc **+4.53pp**。**seed42 gate PASS → 补跑 43/44；3seed gate FAIL（仅 G5 稀有类未过）→ 不晋升。**
- **C0 subset（n=1936；与旧 C0 baseline 同窗口）**：候选 pooled Acc **65.08%**、pooled Macro-F1 **40.59%**、mean-fold Macro-F1 **40.14%**；旧 C0 baseline 为 61.36% / 37.98% / 37.98%。Δ mean-fold F1 **+2.16pp**、Δ pooled F1 **+2.61pp**、Δ Acc **+3.72pp**。**seed42 gate PASS；3seed gate FAIL（仅 G5 未过；fold 1 mean F1 为负）→ 不晋升。**
- **G5 稀有类（协议定义为 operation / tumble / climb_over，不含 stoop）**：两个比较的 3seed 均值均无稀有类同时满足 F1 Δ≥+5pp 且 recall Δ>0。D97 full：operation F1Δ +1.76 / tumble −7.43 / climb_over −3.34pp；C0 subset：operation 0.00 / tumble −7.89 / climb_over −10.55pp。seed42 的 tumble 曾明显改善，但 seed43/44 不复现（详 §5）。
- **最终**：promotion.* = {gate_3seed_pass: false, seed42_screen_passed: true, promoted: false}（两个比较一致）。可以报告“D97 数据下宏平均 F1 有提升信号”，但不能记为通过协议或可推广；G5 未过，且 C0 subset 的增益小于 D97 full。

## 1. 数据、标准化与公平比较口径

### 1.1 窗口数

| fold | D97 train 窗 | D97 val 窗 | train clips | val clips | C0 subset train 窗 | C0 subset val 窗 |
|---|---|---|---|---|---|---|
| 0 | 4784 | 2411 | 64 | 33 | 1286 | 650 |
| 1 | 4882 | 2313 | 65 | 32 | 1297 | 639 |
| 2 | 4724 | 2471 | 65 | 32 | 1289 | 647 |

- D97 合计 **7195 窗 / 97 clip**；各折 val=2411/2313/2471，OOF 拼接后覆盖全部 7195 窗一次。
- C0 subset 合计 **1936 窗**；各折 val=650/639/647，窗口集合 = V2 旧 1936 窗（baseline 的 OOF 集）；is_baseline_window 识别，集合逐窗一致。
- 窗所属折来自 cv_folds.json 的 clip→fold 映射（97 clips；同 clip 全在同一折）。

各类 support（顺序：walking / sitting / standing / operation / stoop / lean_against / tumble / climb_over）：

~~~text
D97 all  : [730, 1363, 3457, 122, 207, 1090, 190, 36]
D97 f0/f1/f2 val: [240, 448, 1134, 8, 72, 347, 137, 25] / [244, 441, 1158, 11, 70, 362, 25, 2] / [246, 474, 1165, 103, 65, 381, 28, 9]
D97 f0/f1/f2 train: [490, 915, 2323, 114, 135, 743, 53, 11] / [486, 922, 2299, 111, 137, 728, 165, 34] / [484, 889, 2292, 19, 142, 709, 162, 27]
C0 subset all: [212, 374, 896, 34, 61, 296, 52, 11]
C0 subset f0/f1/f2 val: [70, 123, 295, 3, 20, 97, 36, 6] / [72, 127, 305, 3, 21, 101, 8, 2] / [70, 124, 296, 28, 20, 98, 8, 3]
~~~

完整类计数：[class_counts.csv](dense_d97/report_tables/class_counts.csv)。

### 1.2 输入标准化（每折只用 train fit）

- dense X.npy 的 x/y 原先是按旧 v2 dataset_meta global stats 标准化。先对 valid 点（mask = X[:,3,:,:,0] > 0.5）精确逆变换回 raw：raw = x_std * v2_std + v2_mean（y 同），然后对每折 train 的全部 valid 点、ddof=0 重新求 mean/std；val 复用该折 train 的 mean/std；invalid x/y 保持 0；confidence/mask 两通道不改。val 统计只用于报告观察，不参与 fit。
- 逆变换使用 v2 global stats：mean_x=0.0024687598925083876，std_x=0.18014074862003326，mean_y=-0.10823754966259003，std_y=0.4708835184574127（来自 v2 dataset_meta；已核对 dense 的 baseline 窗与 v2 原始数组 bitwise 相同）。
- 每折 stats（train 为 fit 值；val_obs 仅供检查，不用于标准化）：

| fold | train n | n_valid train points | train mean_x | train std_x | train mean_y | train std_y | val_obs mean_x | val_obs std_x | val_obs mean_y | val_obs std_y |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 4784 | 535568 | 0.0031557357 | 0.1855870277 | -0.1051889947 | 0.4711873098 | 0.00276 | 0.98576 | -0.02442 | 0.99209 |
| 1 | 4882 | 546598 | 0.0057645435 | 0.1917164930 | -0.1169805639 | 0.4793400895 | -0.03955 | 0.88066 | 0.05149 | 0.93691 |
| 2 | 4724 | 528916 | 0.0009824236 | 0.1762003693 | -0.1047518763 | 0.4587258968 | 0.03875 | 1.13443 | -0.02726 | 1.06961 |

全精度数值与 C0 old fold stats 见 [fold_standardization.csv](dense_d97/report_tables/fold_standardization.csv)、[build_manifest.json](dense_d97/build_manifest.json)。

### 1.3 baseline 与 C0 subset 的构造

- **C0 baseline**：原 STGCN seed42 cv_grid1/AUG/fold{f}/best_model.pth（seed43/44 为 cv_grid2/AUG/seed{s}/fold{f}），其 OOF 与 stored baseline/seed{s}/fold{f}/oof_prob.npz 一致。eval 重载 checkpoint、在 v2 原 1936 窗口上重推理，最大概率差 0（见 §7）。
- **C0 subset comparison**：候选 D97 OOF 中筛 is_baseline_window 的 1936 窗（保持 baseline 名字顺序）；这是与旧 1936 窗 baseline 的同窗口公平比较。
- **baseline-on-D97**：C0 baseline 不改权重、不重训；把 D97 每折 val（全 7195 窗）按 C0 旧 fold train stats 重新标准化后推理，得到与 D97 full candidate 同评估集的 baseline。它是诊断性比较（旧 checkpoint 的输入分布已变），不作正式同窗口 baseline；两种比较均报告并在 summary 中各自给 gate。
- 不使用旧 v2 test；所有模型只在各自 train 上训练，按 val Macro-F1 选 epoch。

## 2. 冻结训练配方（AUG，无采样改动；本任务只换数据/标准化）

- 入口：D:/kuangshan/stgcn_work/tuning_v3/train_tune.py；variant B0；seed ∈ {42,43,44}；30 epochs；batch 32；AdamW lr 1e-3，weight_decay 1e-4，betas [0.9,0.999]，eps 1e-8；cross entropy 无类别权重、label_smoothing=0；dropout=0；grad_clip=0；deterministic=True；device=cuda。
- B0 输入 4 通道（x_std, y_std, confidence, valid_mask），T=8，V=14 crowdpose14，M=1，edge importance weighting，2,631,328 参数。
- **Augment=True**（只在 train batch；val 不增强）：p_mirror=0.5；jitter_sigma_normalized=0.01（bbox-normalized x/y，先按 train-fold stats 逆标准化加噪声再标准化）；p_joint_zero=0.05；水平翻转关键点对 [[0,1],[2,3],[4,5],[6,7],[8,9],[10,11]]；augment_seed=seed+1000003，独立 CPU torch.Generator。AUG 的 standardization 来自当折 dataset_meta.json:coordinate_normalization.standardization_train_only。
- 选择规则：val_macro_f1 最大；exact tie（|Δ|≤1e-12）时取 val loss 最小。test_used=false。保存 best_model.pth 与 last_model.pth，OOF 用 best checkpoint 对 val 重推理。
- **seed 流程**：seed42 的 D97 full 与 C0 subset 两个比较都 PASS（G1–G5 全满足，rare 仅 tumble）→ 按协议补跑 seed43、seed44，配置完全相同、不调参；3 个 seed 全保留，无挑 seed。

## 3. 三 seed 主结果

说明：表中数值为 %（0–100 的 Macro-F1/Acc），Δ 为 cand−baseline 的 pp；mean ± sample sd（ddof=1, n=3）。Acc (pooled) 是协议门限 G4 用的 OOF 总 accuracy。

| 比较 | n | 指标 | Candidate mean ± sd | Baseline mean ± sd | Δ cand−base (pp) mean ± sd |
|---|---|---|---|---|---|
| D97 full | 7195 | Acc (pooled) | 65.3880 ± 1.1554 | 60.8617 ± 1.2190 | +4.5263 ± 2.2384 |
| D97 full | 7195 | Macro-F1 (pooled) | 39.5664 ± 1.2227 | 34.8817 ± 1.6346 | +4.6847 ± 2.8557 |
| D97 full | 7195 | Macro-F1 (mean-fold) | 39.5224 ± 0.8392 | 34.7604 ± 1.4418 | +4.7620 ± 2.2810 |
| D97 full | 7195 | Acc (mean-fold) | 65.5117 ± 1.1582 | 60.9894 ± 1.2133 | +4.5223 ± 2.2347 |
| C0 subset | 1936 | Acc (pooled) | 65.0826 ± 0.9566 | 61.3636 ± 1.4646 | +3.7190 ± 2.2462 |
| C0 subset | 1936 | Macro-F1 (pooled) | 40.5870 ± 1.1065 | 37.9768 ± 1.2932 | +2.6102 ± 2.3915 |
| C0 subset | 1936 | Macro-F1 (mean-fold) | 40.1380 ± 0.6895 | 37.9758 ± 1.1926 | +2.1622 ± 1.8504 |
| C0 subset | 1936 | Acc (mean-fold) | 65.1087 ± 0.9628 | 61.3904 ± 1.4649 | +3.7183 ± 2.2532 |

### 3.1 逐 seed

**D97 full（n=7195；baseline = C0 checkpoint 经 C0 fold stats 重标准化后在 D97 全量上推理）**

| seed | cand Acc | base Acc | ΔAcc | cand F1 | base F1 | ΔF1 | cand mfF1 | base mfF1 | ΔmfF1 | seed gate | 未过 | folds improved | rare improved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 66.5045 | 60.4309 | +6.07 | 40.1808 | 33.9443 | +6.24 | 40.0489 | 33.8472 | +6.20 | PASS | - | 0,1,2 | tumble |
| 43 | 65.4621 | 59.9166 | +5.55 | 40.3601 | 33.9316 | +6.43 | 39.9637 | 34.0115 | +5.95 | FAIL | G5 | 0,1,2 | - |
| 44 | 64.1974 | 62.2377 | +1.96 | 38.1583 | 36.7691 | +1.39 | 38.5546 | 36.4225 | +2.13 | FAIL | G2+G5 | 0,1,2 | - |

**C0 subset（n=1936；与旧 C0 baseline 同窗口）**

| seed | cand Acc | base Acc | ΔAcc | cand F1 | base F1 | ΔF1 | cand mfF1 | base mfF1 | ΔmfF1 | seed gate | 未过 | folds improved | rare improved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 66.0640 | 60.8471 | +5.22 | 41.1015 | 37.6080 | +3.49 | 40.5025 | 37.8475 | +2.65 | PASS | - | 0,2 | tumble |
| 43 | 65.0310 | 60.2273 | +4.80 | 41.3426 | 36.9081 | +4.43 | 40.5688 | 36.8524 | +3.72 | FAIL | G5 | 0,1,2 | - |
| 44 | 64.1529 | 63.0165 | +1.14 | 39.3170 | 39.4143 | -0.10 | 39.3427 | 39.2274 | +0.12 | FAIL | G1+G2+G3+G5 | 2 | - |

逐 seed 的精确未过 criterion key 见 [per_seed_metrics.csv](dense_d97/report_tables/per_seed_metrics.csv)。seed42 是两个比较的 screen；其 PASS 才触发 seeds 43/44。

### 3.2 逐折（3seed mean ± sd）

**D97 full**

| fold | n | cand Macro-F1 | base Macro-F1 | ΔF1 pp | cand Acc | base Acc | ΔAcc pp |
|---|---|---|---|---|---|---|---|
| 0 | 2411 | 40.0899 ± 1.9888 | 35.3481 ± 1.3724 | +4.7418 ± 2.8096 | 63.6389 ± 0.9240 | 60.9706 ± 3.3882 | +2.6683 ± 2.7567 |
| 1 | 2313 | 40.4458 ± 0.5518 | 37.9065 ± 1.9205 | +2.5393 ± 1.6188 | 71.8547 ± 1.5371 | 66.8108 ± 1.9738 | +5.0440 ± 3.5060 |
| 2 | 2471 | 38.0314 ± 0.7527 | 31.0264 ± 2.0245 | +7.0050 ± 2.7496 | 61.0414 ± 1.6599 | 55.1868 ± 1.8027 | +5.8546 ± 3.2046 |

**C0 subset**

| fold | n | cand Macro-F1 | base Macro-F1 | ΔF1 pp | cand Acc | base Acc | ΔAcc pp |
|---|---|---|---|---|---|---|---|
| 0 | 650 | 38.2287 ± 1.9715 | 36.0660 ± 0.8678 | +2.1626 ± 2.7537 | 63.5897 ± 0.6405 | 60.5641 ± 3.0551 | +3.0256 ± 2.7363 |
| 1 | 639 | 41.8667 ± 1.6929 | 43.5307 ± 1.4682 | -1.6640 ± 3.1496 | 70.8399 ± 2.0840 | 67.5535 ± 1.9692 | +3.2864 ± 3.8935 |
| 2 | 647 | 40.3186 ± 1.7110 | 34.3305 ± 1.2956 | +5.9881 ± 0.5004 | 60.8964 ± 1.8993 | 56.0536 ± 1.8047 | +4.8429 ± 3.3662 |

### 3.3 逐类（3seed 均值；sd 与 precision 见 CSV）

**D97 full**

| class | support | cand F1 | base F1 | ΔF1 pp | cand recall | base recall | Δrecall pp |
|---|---|---|---|---|---|---|---|
| walking | 730 | 61.2126 | 48.3842 | +12.8284 | 67.8082 | 48.4018 | +19.4064 |
| sitting | 1363 | 77.3785 | 70.8181 | +6.5603 | 74.0279 | 64.9303 | +9.0976 |
| standing | 3457 | 76.2394 | 73.7940 | +2.4455 | 76.2511 | 76.7814 | -0.5303 |
| operation | 122 | 1.7560 | 0.0000 | +1.7560 | 1.6393 | 0.0000 | +1.6393 |
| stoop | 207 | 30.9376 | 11.9982 | +18.9394 | 27.6973 | 10.3060 | +17.3913 |
| lean_against | 1090 | 40.9550 | 35.2442 | +5.7108 | 42.4465 | 35.4740 | +6.9725 |
| tumble | 190 | 24.2019 | 31.6276 | -7.4257 | 21.9298 | 40.1754 | -18.2456 |
| climb_over | 36 | 3.8500 | 7.1871 | -3.3372 | 2.7778 | 5.5556 | -2.7778 |

**C0 subset**

| class | support | cand F1 | base F1 | ΔF1 pp | cand recall | base recall | Δrecall pp |
|---|---|---|---|---|---|---|---|
| walking | 212 | 62.4992 | 52.7079 | +9.7913 | 68.2390 | 51.1006 | +17.1384 |
| sitting | 374 | 78.3049 | 72.3799 | +5.9249 | 75.0446 | 67.8253 | +7.2193 |
| standing | 896 | 75.4482 | 73.7178 | +1.7304 | 75.9301 | 77.2693 | -1.3393 |
| operation | 34 | 0.0000 | 0.0000 | +0.0000 | 0.0000 | 0.0000 | +0.0000 |
| stoop | 61 | 30.1692 | 14.8026 | +15.3666 | 27.8689 | 12.0219 | +15.8470 |
| lean_against | 296 | 41.2292 | 34.7198 | +6.5094 | 42.0045 | 34.6847 | +7.3198 |
| tumble | 52 | 25.4987 | 33.3893 | -7.8906 | 23.0769 | 41.6667 | -18.5897 |
| climb_over | 11 | 11.5468 | 22.0969 | -10.5501 | 9.0909 | 18.1818 | -9.0909 |

逐类全部字段（含 F1/recall/precision 的 mean、sd、Δ）见 [per_class_3seed.csv](dense_d97/report_tables/per_class_3seed.csv)。

判读：D97 full 的增益主要来自非稀有类——stoop +18.94pp、walking +12.83pp、sitting +6.56pp、lean_against +5.71pp；standing +2.45pp，operation +1.76pp；而协议稀有类 tumble −7.43pp、climb_over −3.34pp。stoop 不在 protocol 的 RARE_CLASSES 中，不能用来满足 G5。C0 subset 上仍是 walking/sitting/stoop/lean 上升，tumble/climb_over 下降。

## 4. 协议门限判定（3seed mean）

门限：G1 mean-fold Macro-F1 Δ≥+2pp；G2 pooled Macro-F1 Δ≥+2pp；G3 ≥2/3 折改善；G4 Δ pooled Acc ≥−1pp；G5 ≥1 个 protocol rare class 的 F1 Δ≥+5pp 且 recall Δ>0。G1/G2/G4 的数值为 3-seed mean ± sd。

| criterion | threshold | D97 full value | D97 pass | C0 subset value | C0 pass |
|---|---|---|---|---|---|
| G1 mean-fold Macro-F1 增益 ≥ +2pp | >= +2.0pp | +4.7620 ± 2.2810 | PASS | +2.1622 ± 1.8504 | PASS |
| G2 pooled Macro-F1 增益 ≥ +2pp | >= +2.0pp | +4.6847 ± 2.8557 | PASS | +2.6102 ± 2.3915 | PASS |
| G3 ≥2/3 折 Macro-F1 改善 | >= 2 of 3 folds | 3/3 0,1,2 | PASS | 2/3 0,2 | PASS |
| G4 pooled Acc 降幅 ≤1pp（ΔAcc ≥ −1pp） | >= -1.0pp | +4.5263 ± 2.2384 | PASS | +3.7190 ± 2.2462 | PASS |
| G5 ≥1 个协议稀有类 F1 Δ ≥ +5pp 且 recall Δ > 0 | >=1 rare class: F1 Δ>=5pp and recall Δ>0 | 未达标 (operation F1Δ +1.76pp / recallΔ +1.64pp; tumble F1Δ -7.43pp / recallΔ -18.25pp; climb_over F1Δ -3.34pp / recallΔ -2.78pp) | FAIL | 未达标 (operation F1Δ +0.00pp / recallΔ +0.00pp; tumble F1Δ -7.89pp / recallΔ -18.59pp; climb_over F1Δ -10.55pp / recallΔ -9.09pp) | FAIL |

- D97 full：gate_3seed_pass=False，未过 G5。C0 subset：gate_3seed_pass=False，未过 G5。两者 seed42_screen_passed=True，promoted=False。
- seed42 screen — D97 full：G1 +6.2017、G2 +6.2364、G4 +6.0737pp、folds 0,1,2、rare tumble → **PASS**。
- seed42 screen — C0 subset：G1 +2.6550、G2 +3.4935、G4 +5.2169pp、folds 0,2、rare tumble → **PASS**。

逐 seed 未过项：
- D97 full：seed42 PASS；seed43 FAIL(G5)；seed44 FAIL(G2+G5)。
- C0 subset：seed42 PASS；seed43 FAIL(G5)；seed44 FAIL(G1+G2+G3+G5)。

## 5. 稀有类分析（G5）

**D97 full — 3seed 均值（protocol rare classes）**

| class | support | cand F1 | base F1 | ΔF1 pp | cand recall | base recall | Δrecall pp |
|---|---|---|---|---|---|---|---|
| operation | 122 | 1.7560 | 0.0000 | +1.7560 | 1.6393 | 0.0000 | +1.6393 |
| tumble | 190 | 24.2019 | 31.6276 | -7.4257 | 21.9298 | 40.1754 | -18.2456 |
| climb_over | 36 | 3.8500 | 7.1871 | -3.3372 | 2.7778 | 5.5556 | -2.7778 |

**C0 subset — 3seed 均值（protocol rare classes）**

| class | support | cand F1 | base F1 | ΔF1 pp | cand recall | base recall | Δrecall pp |
|---|---|---|---|---|---|---|---|
| operation | 34 | 0.0000 | 0.0000 | +0.0000 | 0.0000 | 0.0000 | +0.0000 |
| tumble | 52 | 25.4987 | 33.3893 | -7.8906 | 23.0769 | 41.6667 | -18.5897 |
| climb_over | 11 | 11.5468 | 22.0969 | -10.5501 | 9.0909 | 18.1818 | -9.0909 |

tumble 的逐 seed 明细（F1 与 recall）：

| 比较 | seed | cand F1 | base F1 | ΔF1 pp | cand recall | base recall | Δrecall pp |
|---|---|---|---|---|---|---|---|
| D97 full | 42 | 34.29 | 25.20 | +9.08 | 31.58 | 24.74 | +6.84 |
| D97 full | 43 | 24.24 | 28.47 | -4.23 | 18.95 | 42.11 | -23.16 |
| D97 full | 44 | 14.08 | 41.21 | -27.13 | 15.26 | 53.68 | -38.42 |
| C0 subset | 42 | 35.42 | 27.37 | +8.05 | 32.69 | 25.00 | +7.69 |
| C0 subset | 43 | 28.24 | 30.46 | -2.23 | 23.08 | 44.23 | -21.15 |
| C0 subset | 44 | 12.84 | 42.34 | -29.49 | 13.46 | 55.77 | -42.31 |

- seed42 两个比较的 rare_classes_improved 都只有 **tumble**；这是 seed42 screen PASS 的原因之一。seed43 的 tumble 已转负，seed44 大幅转负 → 3seed 均值 tumble F1 为负；**G5 不成立**。
- operation、climb_over 的 3seed 均值、以及每个 seed，均未达到 F1 Δ≥+5pp 且 recall Δ>0。operation 的 F1 仍约 0.00–0.02（support 122 full / 34 C0）；climb_over F1 约 0.04 full / 0.12 C0，support 36 / 11。稀有类样本很少，seed 间方差大（详见 [rare_per_seed.csv](dense_d97/report_tables/rare_per_seed.csv)）。
- stoop 在 D97 full 的 F1 +18.94pp、recall +17.39pp，但它不是 protocol RARE_CLASSES，不能算 G5。

## 6. 训练与计算

| seed | best ep f0 | best ep f1 | best ep f2 | f0 s | f1 s | f2 s | seed wall s | started UTC | finished UTC |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 11 | 19 | 14 | 210.30 | 212.24 | 177.06 | 387.36 | 2026-12-24 14:52:54Z | 2026-12-24 14:59:21Z |
| 43 | 12 | 26 | 30 | 196.09 | 198.32 | 180.83 | 376.92 | 2026-12-24 15:01:06Z | 2026-12-24 15:07:23Z |
| 44 | 28 | 24 | 15 | 207.51 | 208.77 | 168.30 | 375.81 | 2026-12-24 15:07:23Z | 2026-12-24 15:13:39Z |

- 三 seed 训练总 wall **1140.09s ≈ 19.00 min**（每 seed 内 2 折并发，最多 2 个 CUDA 训练进程；单卡 RTX 4070 Laptop 8GB；torch 2.13.0+cu126；全部 9 个 run exit_code=0；未 OOM）。每 run 30 epochs 完成；best epoch 见上表；metrics.json 的 total_time_s 是每折训练计时（与 run_manifest 的并发 wall elapsed 不同）。
- OOF 重评（3 seed 依次）：4.21 / 3.78 / 3.8 s；multiseed aggregate 11.8 s。

## 7. 验证

- [verification_dense.json](dense_d97/verification_dense.json)：**245/245 checks passed, 0 failed**，耗时 0.76 s；脚本 [verify_dense.py](dense_d97/verify_dense.py) 独立重算关键量（不复用 eval 的 aggregate helper）。
- 输入/切分：dense X/y/fold/metadata 的 SHA-256 与 build manifest 一致；D97 7195 窗 coverage/唯一、折来自 clip→fold；C0 subset 1936 窗 = V2 旧 1936 窗；dense baseline 窗与 v2 原始数组 bitwise 相同；C0 raw 往返最大绝对差 5.70169725877534e-08；折 train/val 文件 SHA、索引、labels、顺序一致。
- 标准化/无泄漏：每折 train-only stats 独立重算一致（含 ddof=0）；train/val 数组由 raw 逆变换独立重算后 array_equal；invalid x/y 为 0；val 统计未用于 fit；dense 折 assignment 与 cv_folds clip_to_fold 一致。
- 训练/OOF：9 个 run 的 config 均为冻结 AUG 配方；无 test 读取；metrics.json 的 best_val、history、OOF 概率与重新加载 checkpoint 的推理一致；9/9 reload metrics_match=True、max_abs_diff=0。
- baseline 复现：9 个 C0 baseline checkpoint 在 C0 1936 窗上复算，names_match=True、y_pred_match=True、max abs prob diff 0；best epoch 与 stored 一致。重建的 C0 baseline OOF 与 baseline/seed*/pooled_oof_metrics.json 一致。
- 汇总/门限：summary_dense.json 与 eval/multiseed_summary.json 完全一致；fresh aggregate（由 per-seed OOF 重算）与 summary comparisons 一致；gate 与 protocol gate_assessment 一致；验证脚本最后断言两个比较的 seed42_screen_passed=True、gate_3seed_pass=False、promoted=False，且 5 项中仅 G5=False。
- 验证另检查 OOF 行概率归一化（rowsum 偏差<1e-4）、y_pred=argmax(prob)=argmax(logits)、clip_name 唯一、class 顺序等基础条件。完整 checks 列表在 verification JSON。

## 8. 复现入口

~~~powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
cd D:\kuangshan
& $py -X utf8 research_v2\stgcn\dense_d97\build_d97_folds.py
& $py -X utf8 research_v2\stgcn\dense_d97\run_d97.py --seed 42 --max-concurrent 2
# seed42 screen PASS -> 按协议补跑 seeds 43, 44（相同配置）
& $py -X utf8 research_v2\stgcn\dense_d97\run_d97.py --seed 43 --max-concurrent 2
& $py -X utf8 research_v2\stgcn\dense_d97\run_d97.py --seed 44 --max-concurrent 2
& $py -X utf8 research_v2\stgcn\dense_d97\eval_d97_allseeds.py
& $py -X utf8 research_v2\stgcn\dense_d97\verify_dense.py
& $py -X utf8 research_v2\stgcn\dense_d97\build_dense_results.py
~~~

run_d97.py 已有 metrics+run_config 的 run 默认跳过；--force 才重写同名输出。build_d97_folds.py 的输入、切分和逐折统计见 [build_manifest.json](dense_d97/build_manifest.json)。本报告和 manifest 是只读派生产物，不会改变训练结果。

## 9. 文件与哈希

| 文件 | 内容 |
|---|---|
| [summary_dense.json](summary_dense.json) | 三 seed 机器可读 summary（两个比较、per_seed、seed_mean_sd、gate）|
| [dense_d97/eval/multiseed_summary.json](dense_d97/eval/multiseed_summary.json) | 与 summary_dense 完全相同的副本 |
| [dense_d97/verification_dense.json](dense_d97/verification_dense.json) | 独立验证 245/245 checks 与输入/代码 SHA |
| [dense_d97/report_manifest_dense.json](dense_d97/report_manifest_dense.json) | 本报告/表/summary/verification/代码的 SHA-256 |
| [dense_d97/file_sha256_manifest.json](dense_d97/file_sha256_manifest.json) | dense_d97 全部产物的 SHA-256（不含此 manifest 自身）|
| [dense_d97/report_tables/](dense_d97/report_tables/) | CSV 表：main_3seed、per_seed_metrics、per_seed_per_fold、per_fold_3seed、per_class_3seed、rare_per_seed、gate_3seed、fold_standardization、class_counts |
| [dense_d97/runs/](dense_d97/runs/) | 9 runs: run_config/metrics/history/best_model/last_model/oof_prob/oof_predictions/oof_metrics/logs |
| [dense_d97/eval/](dense_d97/eval/) | 每 seed 的 d97_full / c0_subset / baseline 重评 / baseline-on-D97 / eval_manifest / gate 文件 |
| [dense_d97/folds/](dense_d97/folds/) | 每折标准化后的 train/val arrays、labels、metadata、fold_info |
| [dense_d97/build_d97_folds.py](dense_d97/build_d97_folds.py), [run_d97.py](dense_d97/run_d97.py), [eval_d97_allseeds.py](dense_d97/eval_d97_allseeds.py), [verify_dense.py](dense_d97/verify_dense.py), [build_dense_results.py](dense_d97/build_dense_results.py) | 构建/训练/评估/验证/报告代码 |

关键输入 SHA-256（完整列表在 verification 与 file manifest）：

| 文件 | sha256 |
|---|---|
| dense_allstart/X.npy | d1978d3f2fa5d4eaa2f77338c943fad70ee0037035af379a66e9278babd835c4 |
| dense_allstart/y.npy | 3d614c0aa654b6ef4713b4b7c434043a9c881c553128633f3676a90b6f98ed9d |
| dense_allstart/fold.npy | 2d7e18b91eabf1f1bef1bd232d1a62cb5cce8cc77f184565e8599da099d86ab0 |
| dense_allstart/metadata.jsonl | 96d44c62dd3bc9411c87018bc2d7d13f60457c5a8f61b479dcfbe6fef7b9b22c |
| v2 dataset_meta.json | bc77e3fe9abf4970aff0844d0c28c531daad88cdb2d27a3fa02c0c5b9951f888 |
| cv_folds.json | f391b580043c73bb6e9ecb1cb4965c0ec6c1a4a6f8b01a601ac9c12ca785dbe1 |

注：dense_d97/_eval_seed42_screen_legacy/ 是 seed42 单 seed screen 时的早期输出目录；三 seed 规范结果在 dense_d97/eval/，二者不混用。旧单 seed eval 脚本/路径不作为最终 summary 来源。

## 10. 限制与正确的解读

- **未通过协议，不可记为 promoted**：D97 full 的 G1–G4 都过硬、C0 subset 的 G1–G4 也过硬，但 G5（≥1 稀有类 F1 +5pp 且 recall 升）在两个比较都失败；“mean-fold/pooled 都显著升”不等于过完整门限。
- **C0 subset 才是同窗口直接对照**：C0 subset 的 Δ mean-fold +2.16pp、pooled +2.61pp（3seed）；seed44 在 C0 subset 上几乎无增益且 F1/acc 略降，fold1 平均 ΔF1 −1.66pp，稳定性有限。D97 full 的更大增益（+4.76pp mean-fold）包含更多 D97 窗口、不同的类别/难度组成以及 candidate 看到更多训练窗的效应；不能把全部差异归因于“标准化”本身。
- **baseline-on-D97 是诊断性重标准化推理**（旧 C0 checkpoint 未在 D97 重训），所以它比 C0 baseline 更低（34.88 vs 37.98 F1）；这是分布/标准化 changed 后的参考，不是“同分布重训 baseline”。同窗口比较请以 C0 subset 为准。
- 窗口级 OOF 有重叠窗，非独立样本；折按 clip 分组避免同 clip 泄漏，但窗口级指标仍用于任务协议规定的 Macro-F1。
- 稀有类 support 很小（D97 full operation 122 / tumble 190 / climb_over 36；C0 subset 34 / 52 / 11），seed 间波动大；seed42 tumble 的改善未复现，不能只报 seed42。
- 未用旧 test 做任何训练或模型选择；本报告是 OOF 结果，不是 test 评估。

