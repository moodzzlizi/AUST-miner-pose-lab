# MLP v2 全量 refit（alpha = 0.35，3 seeds）— task-19 报告

**生成时间（UTC）：** 2026-12-24T15:33:24Z  
**task / owner：** task-19 / v2-mlp  
**范围：** promoted alpha=0.35 的最终 full-data refit；不再做模型/超参选择，不报告任何泛化收益。

> ## ⚠️ 最重要声明 — 以下 fit 指标是 IN-SAMPLE，不是泛化 / OOF
>
> 本阶段在**全部 153 clips / 28284 行**上重新拟合标准化、重算采样权重并训练；**没有 holdout，没有 val 选择，没有 test 评估**。
> 本报告所有 `fit_*` 指标都是同一批 28284 行上的 **IN-SAMPLE** 拟合（这些标签也参与了训练），`model.eval()` 只是关闭 dropout/BN 更新，并不把它变成 held-out。
> 它们**不是**泛化性能、**不是** OOF、**不是** test；**不能**与 stage2 的三折 CV 数字比较，**不能**当作提升或收益来引用。
> 唯一可引用的泛化证据是 stage2 预注册的 3 折 OOF 结果（见 [stage2/RESULTS_stage2.md](../stage2/RESULTS_stage2.md)）。本次交付的只是最终全量模型、可审计记录与 in-sample 拟合描述。

| 摘要项 | 结果 |
| --- | --- |
| data | 153 clips / 28284 rows（全量；8 类计数见 §5） |
| candidate | alpha = 0.35（stage2 唯一 promoted；本次唯一配置） |
| seeds / fixed epochs | seed42 = 50，seed43 = 50，seed44 = 43（按 stage2 各 seed 三折 best epoch 均值四舍五入；§3） |
| checkpoint | 每 seed 最后一轮 final_model.pth；无 best-epoch 选择、无 early stopping |
| in-sample fit macro-F1 | **0.651141 ± 0.011256**（n=3 seeds, sd ddof=1） |
| in-sample fit accuracy | **0.697002 ± 0.005124** |
| in-sample fit weighted-F1 | **0.693574 ± 0.005200** |
| 验证 | validation_refit.json: PASS 252/252 checks，errors=0；独立重载指标一致；stage1/stage2 manifest 未改 |
| 成功 rerun 资源 | 118.139 s 顺序执行（3 seeds，0 failed；不含首次失败尝试） |

> 数字口径提醒：上面的 mean ± sd 是 3 个 seed 的 in-sample fit 指标变异，不是置信区间，也不是 OOF 的 seed 方差。stage2 的 OOF 3-seed 均值才是泛化估计。

---

## 1. 背景：为什么只 refit alpha = 0.35（stage2 结论，未重选）

task-16 在 seed42 上预注册筛选 5 个新候选（alpha 0.25 / 0.35、targeted-three x2/x4、targeted-four + stoop x1.5）；只有 **alpha 0.35** 通过 seed42 的 5/5 门限，随后按预注册补跑 seeds 43/44 的 baseline 与 alpha 0.35 并做 3-seed 均值门限。

| stage2 3-seed OOF 指标（n=3） | mean ± sd（ddof=1） | 逐 seed 值 42 / 43 / 44 |
| --- | --- | --- |
| mean-fold macro-F1 gain（pp） | 2.7005 ± 0.1920 | 2.831 / 2.790 / 2.480 |
| pooled macro-F1 gain（pp） | 3.6652 ± 0.2918 | 3.365 / 3.683 / 3.947 |
| pooled accuracy delta（pp） | -0.9617 ± 0.0917 | -0.933 / -0.887 / -1.064 |
| mean-fold accuracy delta（pp） | -0.9570 ± 0.0855 | -0.938 / -0.883 / -1.051 |
| pooled macro-F1（绝对） | 0.4290 ± 0.0013 | 0.4305 / 0.4284 / 0.4282 |
| pooled accuracy（绝对） | 0.5769 ± 0.0024 | 0.5796 / 0.5764 / 0.5749 |

- 3-seed 均值门限：7/7 aggregate criteria 通过，`promoted = [alpha0.35]`（`three_seed_gate_report.json`，任务预注册阈值未放宽）。
- 逐 seed gate：seed42 PASS、seed43 PASS、**seed44 FAIL（仅 G3）**：pooled accuracy delta = -1.0642 pp，超过 −1.0 pp 的下降上限。该失败被完整保留，未被删除或用均值掩盖；3-seed 平均 accuracy delta 为 -0.9617 pp。
- 代价/收益并用：macro-F1 提升主要来自 operation / tumble / climb_over，standing 等类的 recall 有下降；这是一次用小幅 accuracy 代价换 macro-F1 的权衡，不是免费提升。详见 stage2 的 §5–§6。
- stage2 冻结证据：RESULTS_stage2.md sha256 `b40283e01537158845ee62c8ff581720feb36ca7714b312ce2044235a54b8da4`；summary_stage2.json sha256 `d26211982348f4f1ace50cccd01536b8faed3eaa3754ad25149a80ebb7647f86`。
- 本次 task-19 **没有**重新比较候选、改 alpha、改结构/学习率/loss、换 seed 或删 seed；只做最终全量 refit。

---

## 2. 冻结配方：与 stage2 alpha0.35 一致，仅按 task-19 扩大数据与轮数规则

| 项目 | 值 |
| --- | --- |
| 模型 | BaselineMLP (M0): 56 → 128 → 64 → 8；Linear + BatchNorm1d + ReLU + Dropout(0.3, 0.2)；16456 trainable params |
| 优化器 | AdamW，lr = 1e-3，weight_decay = 1e-4 |
| 目标函数 | plain CrossEntropyLoss（无 class weight），label_smoothing = 0.0 |
| batch / epochs | batch_size = 128；fixed epochs seed42=50，seed43=50，seed44=43 |
| 采样器 | 类别不平衡只由 WeightedRandomSampler 处理（详见 §5） |
| 确定性 | deterministic = true，torch_num_threads = 4，device = cuda |
| checkpoint 规则 | 不选 best、不 early stop；每 seed 固定轮数后保存最后一轮的 final_model.pth |
| 评估范围 | 每 epoch 结束在全部 28284 行 model.eval() 计算 fit_*（仅 in-sample，不用于选择） |
| 未改变 | 数据特征定义、模型、优化器、lr、wd、dropout、batch、loss、sampler 公式、determinism；无新特征、无增强、无超参搜索 |

环境（run_config）：Python 3.12.13，torch 2.13.0+cu126，numpy 2.5.1，NVIDIA GeForce RTX 4070 Laptop GPU，CUDA 12.6，Windows-11-10.0.26100-SP0。

**scope flags（每 seed run_config 均为）：**

```text
full_data_refit = true
has_holdout = false
validation_used = false
old_test_used = false
test_evaluated = false
fit_metrics_are_in_sample = true
fit_metrics_are_generalization = false
fit_metrics_are_oof = false
checkpoint_selection = none (last epoch)
```

所有 seed 的真实标签分布、全部 28284 行都参与标准化、采样和训练；没有留出任何 clip。

---

## 3. 固定轮数推导（在 refit 之前由 stage2 CV 决定）

| seed | fold0 best epoch | fold1 best epoch | fold2 best epoch | 三折均值 | fixed epochs（四舍五入） |
| --- | --- | --- | --- | --- | --- |
| seed42 | 51（fold0） | 51（fold1） | 49（fold2） | 50.333 | 50 |
| seed43 | 41（fold0） | 57（fold1） | 53（fold2） | 50.333 | 50 |
| seed44 | 20（fold0） | 60（fold1） | 50（fold2） | 43.333 | 43 |

规则：`int(floor(mean + 0.5))`，在 refit 之前由 `derive_refit_epochs.py` 从 stage2 alpha0.35 三折 best epoch 生成；`epoch_derivation.json` sha256 = `426321240bbfa8bc6a472ad4824bf6a698c0bcc9f5c2ee8b7da48f38faf3d15f`，`all_confirmed=true`。
不按 refit 的 fit 指标改轮数或挑 checkpoint；每个 seed 的报告轮数就是上表 fixed epochs。

---

## 4. 全量标准化（只有一次，所有 153 clips 的 valid points）

步骤：先把旧 train-107 标准化逆变换回原坐标，再在**全量** valid 点上重新 fit 一份 mean/std（ddof=0），应用到所有 28284 行的有效 (x,y) 通道；invalid 四通道仍保持 0，conf/mask 未改。

| 统计量 | 旧 train-107 标准化 | 全量 refit（拟合值） | refit 后实际全量均值/标准差 |
| --- | --- | --- | --- |
| mean_x | 0.0009866577909566885 | 0.0012060291905323182 | -2.041279e-11 |
| std_x | 0.18440833372765947 | 0.18752421255623214 | 1.0000000001280656 |
| mean_y | -0.11909850187276706 | -0.11604626566108718 | -7.721841e-11 |
| std_y | 0.48463969433935117 | 0.48050153901637477 | 1.0000000001896459 |

- valid 点数：n_valid_points = 395815；valid 行 n_valid_rows = 28284；invalid 行 = 0；old_n_points = 277863，old_n_samples = 19855。
- 全量 per-class valid points：walking 92808，sitting 47455，standing 153252，operation 7322，stoop 20818，lean_against 64828，tumble 5022，climb_over 4310。
- 相对原 features.npy（已按旧 mean/std 标准化）的变化：max_abs_diff_vs_original = 0.09752798080444336（`equivalent_to_original=false`，即确实使用了新统计量）。
- 由 `validate_refit_alpha035.py` 独立重构并核验：n_valid_points=395815，after_refit mean/std 与上述一致；独立重构核对 PASS。

---

## 5. 全量类别权重与采样分布（n_c 来自全部 28284 行）

sampler：WeightedRandomSampler(weights=`n_c^-0.35`，num_samples=28284，replacement=true，persistent torch.Generator(seed)）；每 epoch 替换抽 28284 个样本；loss 仍是 plain CE，没有额外 class weighting。

| class | n_c（行数） | valid points | w_c = n_c^-0.35 | 期望采样占比 % | 期望 draws/epoch | 相对自然比例 |
| --- | --- | --- | --- | --- | --- | --- |
| walking | 6631 | 92808 | 0.04596712483581111 | 21.3633 | 6042.41 | 0.9112 |
| sitting | 3390 | 47455 | 0.05813398652571127 | 13.8125 | 3906.73 | 1.1524 |
| standing | 10952 | 153252 | 0.0385635758654763 | 29.6015 | 8372.48 | 0.7645 |
| operation | 523 | 7322 | 0.11182126703522785 | 4.0989 | 1159.34 | 2.2167 |
| stoop | 1487 | 20818 | 0.07756953017686655 | 8.0843 | 2286.58 | 1.5377 |
| lean_against | 4634 | 64828 | 0.05210931805723918 | 16.9244 | 4786.91 | 1.0330 |
| tumble | 359 | 5022 | 0.12756071444889922 | 3.2096 | 907.81 | 2.5287 |
| climb_over | 308 | 4310 | 0.13458828192866845 | 2.9054 | 821.75 | 2.6680 |

- class_weight_mean_per_sample = 0.050444809193111895（仅作审计：不是 loss 权重）。
- sampler audit（validation 重算）：max abs fraction deviation = seed42 0.0344pp，seed43 0.0500pp，seed44 0.0549pp；总 draws = 1414200 / 1414200 / 1216212。
- 与 stage2 的差别仅是 n_c 改为全量计数（153 clips）；公式仍为 n_c^-0.35，由同一个 stage2_configs.py 公式定义。

---

## 6. 3-seed in-sample fit 结果（**不是** 泛化 / OOF）

**scope:** 全部 28284 行；`model.eval()` 下计算；每个数值都是 in-sample fit。n=3 seeds，mean ± sd(ddof=1)。

| metric | seed42 | seed43 | seed44 | mean ± sd（n=3） |
| --- | --- | --- | --- | --- |
| fit_loss（plain CE） | 0.785738 | 0.775942 | 0.805229 | 0.788970 ± 0.014909 |
| fit_accuracy | 0.698451 | 0.701245 | 0.691310 | 0.697002 ± 0.005124 |
| fit_macro_precision | 0.660162 | 0.667154 | 0.632509 | 0.653275 ± 0.018321 |
| fit_macro_recall | 0.678268 | 0.667590 | 0.661646 | 0.669168 ± 0.008423 |
| fit_macro_f1 | 0.658508 | 0.656730 | 0.638184 | 0.651141 ± 0.011256 |
| fit_weighted_f1 | 0.695760 | 0.697324 | 0.687637 | 0.693574 ± 0.005200 |

**每 seed 最后 epoch 与 history 描述（未用于选择）：**

| seed | epochs | 最后 fit macro-F1 | history fit macro-F1 最小 | history fit macro-F1 最大（发生 epoch） | 最后 fit loss |
| --- | --- | --- | --- | --- | --- |
| seed42 | 50 | 0.658508 | 0.407626 | 0.660458（ep 49） | 0.785738 |
| seed43 | 50 | 0.656730 | 0.412971 | 0.656730（ep 50） | 0.775942 |
| seed44 | 43 | 0.638184 | 0.405595 | 0.638184（ep 43） | 0.805229 |

> history 中的 max 只是每 epoch 在全量训练集上的 in-sample 描述；没有用它选 best checkpoint，也没有用它调轮数。所有 seed 保存的均为最后一轮。

**Per-class in-sample fit（同一批全量行，support 固定；mean ± sd over 3 seeds）：**

| class | support | F1 seed42 | F1 seed43 | F1 seed44 | F1 mean ± sd | recall mean ± sd | precision mean ± sd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| walking | 6631 | 0.6394 | 0.6332 | 0.6200 | 0.6309 ± 0.0099 | 0.6118 ± 0.0221 | 0.6516 ± 0.0058 |
| sitting | 3390 | 0.8604 | 0.8642 | 0.8586 | 0.8611 ± 0.0028 | 0.8996 ± 0.0080 | 0.8258 ± 0.0054 |
| standing | 10952 | 0.7345 | 0.7409 | 0.7346 | 0.7367 ± 0.0037 | 0.7580 ± 0.0149 | 0.7167 ± 0.0105 |
| operation | 523 | 0.6156 | 0.6215 | 0.6121 | 0.6164 ± 0.0047 | 0.6832 ± 0.0297 | 0.5623 ± 0.0167 |
| stoop | 1487 | 0.6219 | 0.6198 | 0.6211 | 0.6209 ± 0.0011 | 0.6236 ± 0.0151 | 0.6188 ± 0.0162 |
| lean_against | 4634 | 0.6105 | 0.6123 | 0.5994 | 0.6074 ± 0.0070 | 0.5613 ± 0.0081 | 0.6621 ± 0.0170 |
| tumble | 359 | 0.7310 | 0.7515 | 0.6674 | 0.7166 ± 0.0439 | 0.8867 ± 0.0202 | 0.6042 ± 0.0683 |
| climb_over | 308 | 0.4547 | 0.4105 | 0.3923 | 0.4192 ± 0.0321 | 0.3290 ± 0.0228 | 0.5848 ± 0.0904 |

**Confusion matrix（3 seed 在相同 28284 行上的 in-sample 预测计数之和；仅描述误差结构，不是 3 倍独立样本）：**

行=真实、列=预测；列顺序为 walking / sitting / standing / operation / stoop / lean_against / tumble / climb_over。

| true \ pred | walking | sitting | standing | operation | stoop | lean_against | tumble | climb_over |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| walking | 12171 | 203 | 6008 | 254 | 224 | 916 | 82 | 35 |
| sitting | 128 | 9149 | 188 | 22 | 243 | 323 | 102 | 15 |
| standing | 4865 | 307 | 24906 | 268 | 327 | 2025 | 75 | 83 |
| operation | 173 | 17 | 189 | 1072 | 11 | 92 | 15 | 0 |
| stoop | 265 | 409 | 368 | 22 | 2782 | 457 | 121 | 37 |
| lean_against | 996 | 862 | 3014 | 257 | 684 | 7803 | 231 | 55 |
| tumble | 10 | 33 | 8 | 3 | 38 | 30 | 955 | 0 |
| climb_over | 76 | 100 | 80 | 11 | 191 | 146 | 16 | 304 |

逐 seed 的 8×8 confusion matrix 与全部 per-class 数值在 `seed{42,43,44}/fit_metrics.json`，亦在 `validation_refit.json` 中。

---

## 7. 验证与完整性（独立重载）

验证器：`validate_refit_alpha035.py` → `validation_refit.json`（sha256 `20148b6d945ab5752779b61080865dd7abec6eaabfdb612afa80818120e3129a`，1.442s）。

- **PASS = true；checks = 252/252；errors = 0**。3 seeds 各 75/75；failed_checks 全为空。 Top-level 27/27 = true。
- 检查覆盖：全量数据重建（153 clips/28284 行/labels/计数/valid 点）；归一化重算；sampler 权重、期望值、实际每 epoch 计数（3 seed 各自完整 50/50/43 轮）；history 行列与支持度；run_config scope flags；每 seed 来源 hash；epoch derivation；checkpoint 重载。
- 独立重载（load_checkpoint→model_from_checkpoint→CUDA→evaluate_model）：

| seed | checkpoint epoch | logits shape | probs finite | independent scalar Δ vs fit_metrics | independent per-class / CM 一致 | argmax == y_pred | softmax 重算 max |Δ| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seed42 | 50 | 28284×8 | true | 0 | true / true | true | 1.757e-7 |
| seed43 | 50 | 28284×8 | true | 0 | true / true | true | 1.774e-7 |
| seed44 | 43 | 28284×8 | true | 0 | true / true | true | 1.739e-7 |

- 完整 checkpoint sha256 与 state_dict sha256：

  - seed42 final_model.pth：sha256 `22a2ba0834c08837a2b495a8ea1f4c59b2878569b4353344d465fc977f1bead2`；bytes 83531；state_dict_sha256 `e6f4d7b7019011742c945414e72195f2eb46f0c0e9582c575aba955044e8ac11`；verification_all_checks_passed = true。
  - seed43 final_model.pth：sha256 `86afd78984913f3aa9e126fe97bfe89f63f318a8c4edd7c99bc2d2c8ab6b7b08`；bytes 83531；state_dict_sha256 `cf85a918817cc658009e043ba50e5e9a05f28fb36da434b3e3c5a306b9692519`；verification_all_checks_passed = true。
  - seed44 final_model.pth：sha256 `4b8f1aaa4652bc7f6d04d9626fab8e42c33b1242849aa7c064aa1bcf0ca50e65`；bytes 83531；state_dict_sha256 `8348f5a676da04832863fb2322eb78b91fa97b38923cc5f2c9802c4ed681e2a8`；verification_all_checks_passed = true。

**冻结数据/代码完整性（validator 逐文件重算 sha256）：**

- stage1 manifest：111/111 files intact = true（missing 0，mismatch 0）；stage1 顶层 RESULTS.md / summary.json 副本 intact = true。
- stage2 manifest：245/245 files intact = true（missing 0，mismatch 0）；stage2 顶层 RESULTS_stage2.md / summary_stage2.json 副本 intact = true。
- 结论：本次 refit 未改动 stage1/stage2 的已冻结产物；只新增 `refit_alpha035/`。

---

## 8. 失败与修复记录（透明保留）

- **首次尝试**（job pwsh-17890209f8014af5）：seed42 完整训练 50 轮并保存 checkpoint 后，checkpoint 复查断言失败：

```text
AssertionError: ['probs_match_softmax_logits']
```

- 原因：手工按 4096 行为一块重算 logits 与 legacy `evaluate_model` 的 256-batch 前向在 float32 GEMM 上存在舍入差异（不是训练发散）。`_diag_verify.py` 测得最大概率差：batch 256 = 1.757e−7，4096 = 1.2406e−6，512 = 1.049e−6，128 = 1.058e−6，28284 = 1.2406e−6；原阈值 1e−6 过紧。
- 修复：改用 `legacy.EVAL_BATCH_SIZE`（256）分块重算 logits，并把该复查的容差从 1e−6 调到 1e−5；verification 中明确记录 `probs_softmax_tolerance=1e−5`、`logits_recompute_batch_size=256`。修复后最大概率差 1.757e−7（seed42）。
- **没有改变训练数据、sampler、模型、超参或轮数**；失败后对 3 seeds 重新顺序训练并 `--overwrite`（成功 rerun）。首次失败的所有日志保留：
  - `logs/attempt1_failure_refit_alpha035_seed42.log`（5879 B）
  - `logs/attempt1_failure_orchestrator_state.json`（1278 B）
  - `logs/attempt1_failure_run_refit.out.log`（1256 B）
  - 诊断脚本 `_diag_verify.py`。
- 修复后：3 seeds exit 0；每个 `seed*/checkpoint_verification.json` 的 `verification_all_checks_passed=true`；独立 validator 252/252 PASS。注意首次失败 seed42 的 partial `final_model.pth` 已被成功 rerun 覆盖；最终 checkpoint hash 见 §7。

---

## 9. 运行时间与资源（成功 rerun）

顺序执行（max_parallel=1），3 seeds 成功；总 orchestrator elapsed = 118.139 s（2026-12-24T15:25:06Z → 2026-12-24T15:27:04Z）。所有资源数字来自 run_config/state：

| seed | orchestrator elapsed s | trainer elapsed s | training loop s | peak GPU allocated MiB | peak GPU reserved MiB | sampler max dev pp | total draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seed42 | 42.059 | 36.515 | 33.859 | 64.61 | 66.00 | 0.0344 | 1414200 |
| seed43 | 39.930 | 34.409 | 31.974 | 64.61 | 66.00 | 0.0500 | 1414200 |
| seed44 | 36.147 | 30.585 | 28.198 | 64.61 | 66.00 | 0.0549 | 1216212 |

合计：trainer elapsed 101.509 s，training loop 94.031 s；GPU 峰值 allocated 约 64.61 MiB。
环境：Python 3.12.13，torch 2.13.0+cu126，numpy 2.5.1，CUDA，RTX 4070 Laptop 8 GB，torch_num_threads=4，deterministic=True。
注：以上只计成功 rerun。首次失败尝试有独立日志，未计入此表。

---

## 10. 限制与正确解读

- **不能把 §6 当作泛化性能。** 全量 refit 已用全部 28284 行做标准化、采样和训练；fit 指标是 in-sample，预期偏高。不能用它替代 stage2 的 OOF，也不应写“提升到 65%”之类的泛化说法。
- 唯一泛化证据仍是 stage2 3 折 OOF：mean-fold macro-F1 +2.70pp（3-seed 平均），但同时 pooled accuracy −0.96pp；seed44 的 G3 失败（−1.064pp）必须一并披露。promoted 是预注册 3-seed 均值门限 + 预注册流程结论，不是新保证。
- 轮数是 stage2 选出的 best epoch 均值（50/50/43）；stage2 的 best epoch 也用到了各折 val，故 stage2 数字本身带少量选择乐观偏差；本次没有测试集来测量最终模型。
- 3 seeds 仅为 n=3 的变异描述，没有置信区间；alpha0.35 的权衡（稀有类 recall 上升、precision 与 standing recall 下降）仍然存在，不是无损。
- 全量 refit 没有早停/权重平均/校准/温度缩放；如果部署上需要校准或选择性预测，应另做验证，不能使用本报告 in-sample 数字选阈值。
- 旧 test 无独立评估；本次没有 test 数字可报告。

---

## 11. 产物与复现

目录：`D:/kuangshan/research_v2/mlp/refit_alpha035/`。

| 文件/目录 | 内容 |
| --- | --- |
| `REFIT_ALPHA035.md` | 本报告 |
| `refit_manifest.json` | 递归文件 sha256/bytes 清单（在报告生成后写，不包含自身） |
| `validation_refit.json` | 独立重载与完整性验证（252/252 PASS） |
| `epoch_derivation.json` | 固定轮数来源（stage2 各折 best epoch → mean → fixed） |
| `seed42/`, `seed43/`, `seed44/` | 每 seed：`final_model.pth`, `run_config.json`, `history.csv`, `fit_metrics.json`, `checkpoint_verification.json`, `sampler_epoch_class_counts.csv` |
| `logs/` | 成功 rerun 日志、orchestrator 输出、首次失败证据 |
| `*.py` 脚本 | `refit_alpha035.py`, `run_refit_alpha035.py`, `validate_refit_alpha035.py`, `derive_refit_epochs.py`, `preflight_refit.py`, `_diag_verify.py` |

复现命令（从仓库根，或任意目录用绝对路径；成功 rerun 用 `--overwrite`）：

```powershell
cd D:/kuangshan/research_v2/mlp/refit_alpha035
D:/anaconda3.5/envs/stgcn/python.exe derive_refit_epochs.py
D:/anaconda3.5/envs/stgcn/python.exe preflight_refit.py
D:/anaconda3.5/envs/stgcn/python.exe run_refit_alpha035.py --seeds 42,43,44 --num-threads 4 --overwrite
D:/anaconda3.5/envs/stgcn/python.exe validate_refit_alpha035.py
```

（preflight_refit.py 只打印到 stdout；其数值已在 `validation_refit.json.dataset` 重算记录。首跑失败与修复见 §8。）

**数据/代码来源（run_config 中记录）：**

| 输入 | sha256 |
| --- | --- |
| features.npy | 3ab9779f71098f9c88a52ac5da822e3123eb6c2424499ccabde42b436227a7c3 |
| labels.npy | c9be12af5fb7a4f802f52151d5575cddbd032ea9ca9774b868db7b38da639dc7 |
| samples.jsonl | 780a055b4fcaf4e332fa626d6b4844d1cbd176b023a2af6f7fb9b19ad6a865bf |
| dataset_meta.json | b99e9ceb109ccf70f41953b6127b5fc17c8e9b20f59ee41877111126755b7889 |

- protocol: `research_v2/protocol/mlp_folds.json` sha256 `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`（只读用于确认 153-clip 全域；全量 refit 不使用 fold 分配）。
- legacy: `model_mlp.py` `6e9039852e1df145776a81822626a83ddc279746ed7a399732f058a659e008a6`；`train_mlp.py` `61119a9581367f2e86fb34ce8f3f95904c53a674d8b91540b79deef03a009725`。
- stage2: `stage2_configs.py` `88937c76ceea1eb5ed55ca4aa1b59438c1100b5744dcc1a87ffdde4f8cdc6498`；`cv_train_mlp_stage2.py` `851e526b70d725ac77c3f77f4fe4282844f5d2f1374a3c1837027a7be119e230`。

**报告/验证/manifest 关系：** `refit_manifest.json` 会列出本目录除自身以外的所有文件 sha256 与 bytes（包括本报告、`validation_refit.json`、日志、失败证据与 validator）；本报告自身的 sha256 也记录在 manifest 的 files 表内（manifest 不包含自身）。

