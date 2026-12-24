# v2-stgcn：STGCN 稀有类过采样筛选结果（task-13）

- 任务：task-13（owner: v2-stgcn）
- 状态：**完成 seed42 筛选；负结果**。alpha=0.50 / 0.75 / 1.00 三档均未通过冻结 protocol v1 门限，未晋级，未运行 seed43/44。
- 完成日期：2026-12-24
- 唯一改动变量：训练采样分布（WeightedRandomSampler，类采样权重 `w_c = n_c^(-alpha)`）；模型结构、超参、数据划分与评估协议与冻结 AUG 基线一致。
- 数据：沿用既有 train / val 划分，只做 OOF（val）评估，**未使用旧 test**。

## 1. 结论（摘要）

seed42 三折：三档 alpha 的 pooled macro-F1 为 0.3721 / 0.3836 / 0.3562（基线 0.3761），mean-fold macro-F1 为 0.3795 / 0.3804 / 0.3634（基线 0.3785），pooled accuracy 为 0.5837 / 0.5739 / 0.5424（基线 0.6085）。

- **alpha=0.50**：mean-fold F1 +0.10pp、pooled F1 -0.40pp、Acc -2.48pp、3/3 折 F1 轻微改善、无协议稀有类达标 → **FAIL**。
- **alpha=0.75**：mean-fold F1 +0.19pp、pooled F1 +0.76pp、Acc -3.46pp、1/3 折改善、无协议稀有类达标 → **FAIL**。
- **alpha=1.00**（均匀采样）：mean-fold F1 -1.50pp、pooled F1 -1.99pp、Acc -6.61pp、1/3 折改善 → **FAIL**。

`gate_passed_alphas = []`。按 WORKFLOW，seed42 未过门限 → 不跑 seed43/44；因此候选方案**没有**三 seed 均值±sd，只有 seed42 单 seed 筛查证据。不得据此声称泛化提升。

## 2. 冻结门限（protocol v1）

来源：`D:\kuangshan\research_v2\protocol\oof_metrics.py`（本次直接调用其 CLI，非重写实现）。同时满足以下全部条件才算通过：

1. `mean_fold_macro_f1_gain_pp >= 2.0`（三折 macro-F1 均值的提升 ≥ +2pp）
2. `pooled_macro_f1_gain_pp >= 2.0`（三折 OOF 汇合后 macro-F1 的提升 ≥ +2pp）
3. 至少 2/3 折的 macro-F1 相对基线有改善（`folds_improved` 数 ≥ 2）
4. `pooled_accuracy_delta_pp >= -1.0`（pooled OOF accuracy 下降不超过 1pp）
5. 至少 1 个协议稀有类 F1 提升 ≥ +5pp **且** recall 提升 > 0（`rare_classes_improved` 非空）

协议稀有类 `RARE_CLASSES = ['operation', 'tumble', 'climb_over']`；`stoop` 虽然样本少，但**不属于**协议稀有类判据。
注意：协议中 accuracy 门限使用 pooled accuracy delta，不是 mean-fold accuracy delta。

## 3. 基线（同折、同 OOF 协议）

- seed42：pooled Acc 0.608471，pooled macro-F1 0.376080；mean-fold F1 0.378475，mean-fold Acc 0.608642。
- 每折：fold0 F1 0.362572 / Acc 0.627692；fold1 F1 0.431074 / Acc 0.657277；fold2 F1 0.341779 / Acc 0.540958。
- seed42 逐类 F1 `[.551, .687, .743, .000, .144, .325, .274, .286]`，recall `[.500, .634, .789, .000, .115, .358, .250, .182]`，support `[212, 374, 896, 34, 61, 296, 52, 11]`（类顺序 walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over）。
- 参考：AUG 基线 3-seed（42/43/44）pooled macro-F1 0.3798 ± 0.0129，pooled Acc 0.6136 ± 0.0146，与冻结参考值（37.98±1.29 / 61.36±1.46）一致。该 3-seed 数字仅作基线背景，门限比较只用 seed42 同折基线。
- 基线 OOF 由既有 best checkpoint 重新推理（未重训）；seed42 结果见 `baseline/seed42` 与 `baseline/baseline_oof_summary.json`。

## 4. seed42 三折筛选结果

### 4.1 总体双口径

| 方案 | pooled Acc | pooled macro-F1 | mean-fold macro-F1 | mean-fold Acc |
|---|---|---|---|---|
| AUG 基线 (seed42) | 0.6085 | 0.3761 | 0.3785 | 0.6086 |
| alpha=0.50 | 0.5837 | 0.3721 | 0.3795 | 0.5839 |
| alpha=0.75 | 0.5739 | 0.3836 | 0.3804 | 0.5740 |
| alpha=1.00 | 0.5424 | 0.3562 | 0.3634 | 0.5426 |

### 4.2 门限逐项核对（protocol CLI 输出）

| alpha | mean-fold F1 增益 pp（需 ≥+2） | pooled F1 增益 pp（需 ≥+2） | 改善折数（需 ≥2/3） | pooled Acc Δ pp（需 ≥-1） | 达标稀有类数（需 ≥1） | gate |
|---|---|---|---|---|---|---|
| 0.50 | +0.10 | -0.40 | 3/3 | -2.48 | 0 | FAIL |
| 0.75 | +0.19 | +0.76 | 1/3 | -3.46 | 0 | FAIL |
| 1.00 | -1.50 | -1.99 | 1/3 | -6.61 | 0 | FAIL |

`folds_improved`：0.50 = [0,1,2]；0.75 = [0]；1.00 = [2]。三档 `rare_classes_improved` 均为空。
逐项布尔判据（`summary.json` → `seed42_screen.alphas.<alpha>.criteria`）：
- 0.50：mean-fold ✗、pooled ✗、折数 ✓、Acc ✗、稀有类 ✗
- 0.75：mean-fold ✗、pooled ✗、折数 ✗、Acc ✗、稀有类 ✗
- 1.00：mean-fold ✗、pooled ✗、折数 ✗、Acc ✗、稀有类 ✗

### 4.3 逐折结果（OOF）

| 方案 | fold | n | macro-F1 | ΔF1 pp | Acc | ΔAcc pp | best epoch |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 650 | 0.3626 | - | 0.6277 | - | - |
| baseline | 1 | 639 | 0.4311 | - | 0.6573 | - | - |
| baseline | 2 | 647 | 0.3418 | - | 0.5410 | - | - |
| alpha=0.50 | 0 | 650 | 0.3634 | +0.08 | 0.5692 | -5.85 | 20 |
| alpha=0.50 | 1 | 639 | 0.4332 | +0.21 | 0.6369 | -2.03 | 26 |
| alpha=0.50 | 2 | 647 | 0.3418 | +0.01 | 0.5456 | +0.46 | 28 |
| alpha=0.75 | 0 | 650 | 0.3831 | +2.05 | 0.5723 | -5.54 | 21 |
| alpha=0.75 | 1 | 639 | 0.4166 | -1.45 | 0.6056 | -5.16 | 22 |
| alpha=0.75 | 2 | 647 | 0.3415 | -0.03 | 0.5440 | +0.31 | 30 |
| alpha=1.00 | 0 | 650 | 0.3218 | -4.07 | 0.5185 | -10.92 | 15 |
| alpha=1.00 | 1 | 639 | 0.3974 | -3.37 | 0.5869 | -7.04 | 30 |
| alpha=1.00 | 2 | 647 | 0.3711 | +2.93 | 0.5224 | -1.85 | 26 |

fold SD（三折样本标准差）：0.50 F1 0.0478 / Acc 0.0474；0.75 F1 0.0376 / Acc 0.0308；1.00 F1 0.0383 / Acc 0.0384。

### 4.4 逐类 OOF 指标（F1 / recall 相对基线变化）

带 † 的 operation / tumble / climb_over 是协议稀有类。

| class | support | base F1 | base recall | α0.50 F1 | ΔF1 pp | Δrecall pp | α0.75 F1 | ΔF1 pp | Δrecall pp | α1.00 F1 | ΔF1 pp | Δrecall pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| walking | 212 | 0.551 | 0.500 | 0.548 | -0.27 | +6.60 | 0.571 | +2.02 | +16.51 | 0.527 | -2.39 | +17.45 |
| sitting | 374 | 0.687 | 0.634 | 0.724 | +3.70 | +6.42 | 0.740 | +5.27 | +8.02 | 0.708 | +2.06 | +9.09 |
| standing | 896 | 0.743 | 0.789 | 0.689 | -5.36 | -10.27 | 0.673 | -6.99 | -17.30 | 0.639 | -10.33 | -23.10 |
| operation† | 34 | 0.000 | 0.000 | 0.026 | +2.60 | +2.94 | 0.021 | +2.11 | +2.94 | 0.026 | +2.60 | +2.94 |
| stoop | 61 | 0.144 | 0.115 | 0.256 | +11.17 | +14.75 | 0.151 | +0.64 | +6.56 | 0.115 | -2.97 | +3.28 |
| lean_against | 296 | 0.325 | 0.358 | 0.349 | +2.42 | -0.34 | 0.370 | +4.53 | +4.05 | 0.360 | +3.55 | +2.70 |
| tumble† | 52 | 0.274 | 0.250 | 0.194 | -7.95 | -5.77 | 0.322 | +4.83 | +11.54 | 0.159 | -11.44 | -7.69 |
| climb_over† | 11 | 0.286 | 0.182 | 0.190 | -9.52 | +0.00 | 0.222 | -6.35 | +0.00 | 0.316 | +3.01 | +9.09 |

注：precision 与完整精度见 `runs/seed42/per_class_summary.csv`；confusion matrix 见 `pooled_oof_metrics.json`。

## 5. 采样器实际行为（权重 / 期望采样量 / 有效倍率）

训练集每个 epoch 用 `WeightedRandomSampler(replacement=True, num_samples=N_train)`，权重 `w_c = n_c^(-alpha)`（`n_c` 为训练折该类样本数），概率 `p_c = w_c / sum(w)`；`E = p_c * N_train` 为每 epoch 期望采样量；`有效倍率 = E / n_c = N_train * p_c / n_c`（基线自然采样为 1×）。验证/测试分布不变。

下表为 **fold0 训练集**（n = 1286；train counts `[142,251,601,31,41,199,16,5]`）的实际配置；fold1/fold2 以及每 epoch 采样计数在各自 run 的 `run_config.json` 与 `sampling_history.csv` 中。

### 5.1 原始权重 w_c = n_c^(-alpha)（fold0）

| class | n | w 0.50 | w 0.75 | w 1.00 |
|---|---|---|---|---|
| walking | 142 | 0.0839 | 0.0243 | 0.0070 |
| sitting | 251 | 0.0631 | 0.0159 | 0.0040 |
| standing | 601 | 0.0408 | 0.0082 | 0.0017 |
| operation | 31 | 0.1796 | 0.0761 | 0.0323 |
| stoop | 41 | 0.1562 | 0.0617 | 0.0244 |
| lean_against | 199 | 0.0709 | 0.0189 | 0.0050 |
| tumble | 16 | 0.2500 | 0.1250 | 0.0625 |
| climb_over | 5 | 0.4472 | 0.2991 | 0.2000 |

### 5.2 采样概率 p_c、每 epoch 期望采样量 E、有效倍率（fold0）

| class | α0.50 p | E | eff× | α0.75 p | E | eff× | α1.00 p | E | eff× |
|---|---|---|---|---|---|---|---|---|---|
| walking | 0.1409 | 181.2 | 1.276 | 0.1408 | 181.0 | 1.275 | 0.1250 | 160.8 | 1.132 |
| sitting | 0.1873 | 240.9 | 0.960 | 0.1623 | 208.7 | 0.832 | 0.1250 | 160.8 | 0.640 |
| standing | 0.2898 | 372.7 | 0.620 | 0.2019 | 259.6 | 0.432 | 0.1250 | 160.8 | 0.267 |
| operation | 0.0658 | 84.7 | 2.731 | 0.0962 | 123.7 | 3.991 | 0.1250 | 160.8 | 5.185 |
| stoop | 0.0757 | 97.3 | 2.374 | 0.1032 | 132.7 | 3.236 | 0.1250 | 160.8 | 3.921 |
| lean_against | 0.1668 | 214.5 | 1.078 | 0.1531 | 196.9 | 0.990 | 0.1250 | 160.8 | 0.808 |
| tumble | 0.0473 | 60.8 | 3.801 | 0.0815 | 104.9 | 6.555 | 0.1250 | 160.8 | 10.047 |
| climb_over | 0.0264 | 34.0 | 6.799 | 0.0610 | 78.4 | 15.682 | 0.1250 | 160.8 | 32.150 |

### 5.3 实际抽样与配置一致性（30 epoch 实际均值，fold0）

- α0.50 实际均值 `[184.3, 242.3, 370.2, 85.4, 96.7, 211.4, 60.6, 35.1]`（相对期望最大误差 3.25%）
- α0.75 实际均值 `[180.6, 208.2, 259.7, 125.7, 131.7, 198.0, 103.5, 78.6]`（最大误差 1.59%）
- α1.00 实际均值 `[160.1, 159.9, 162.7, 161.3, 162.4, 159.3, 160.4, 159.9]`（最大误差 1.19%）

`sampling_verification.json` 记录并校验了 3 折 × 3 alpha 的期望采样量、有效倍率、30 epoch 实际均值，以及确定性/不同 epoch 差异/α=1 均匀等检查，全部通过。

## 6. 判读

1. **alpha=0.50 仅是“三折方向一致”的微弱变化**：三折 F1 分别 +0.08 / +0.21 / +0.01pp，mean-fold 仅 +0.10pp，远低于 +2pp 门限；pooled macro-F1 反而 -0.40pp；Acc -2.48pp 超过 1pp 容差。逐类看，stoop F1 +11.17pp / recall +14.75pp 很突出（stoop 不在协议稀有类列表），sitting +3.70pp；但 standing F1 -5.36pp / recall -10.27pp，tumble -7.95pp，climb_over -9.52pp，涨跌互相抵消。协议稀有类：operation +2.60pp F1（< +5pp），tumble -7.95pp，climb_over -9.52pp → 无一达标。
2. **alpha=0.75 的 pooled F1 +0.76pp 也不足以晋级**：仅 fold0 改善（+2.05pp），fold1 -1.45pp、fold2 -0.03pp；mean-fold +0.19pp；Acc -3.46pp。tumble F1 +4.83pp / recall +11.54pp 仍低于 F1 +5pp 门槛，climb_over F1 -6.35pp；无协议稀有类达标。
3. **alpha=1.00（完全均匀）全面变差**：pooled F1 -1.99pp、mean-fold -1.50pp、Acc -6.61pp（三折 Acc 分别 -10.92 / -7.04 / -1.85pp）；standing F1 -10.33pp / recall -23.10pp、tumble -11.44pp。仅 fold2 的 F1 +2.93pp 为正，climb_over +3.01pp F1 / recall +9.09pp 仍不足 +5pp。
4. **机制观察**：过采样强度越大，standing（support 896 的主类）recall 单调崩塌（-10.27 / -17.30 / -23.10pp），Acc 同步下降；多数类的 head-room 被牺牲，未能换来 macro-F1 净提升。operation（support 34）三档 F1 仅 0.021–0.026，recall 仅从 0 提升到 0.0294（约 1 个窗口），无实质改善。
5. **门限外观察**：stoop 在 alpha=0.50 的大幅提升值得记录，但它不在协议 rare 列表内；即使把它算入，mean-fold / pooled F1 与 accuracy 门限仍然失败，结论不变。
6. **后续决策**：按 WORKFLOW 的“seed42 先筛，过关才做 seed43/44”，三档全部 FAIL → 不运行 seed43/44，也不汇总候选三 seed 均值；没有可报的候选三 seed ±sd。

## 7. 验证

- **运行完整性**：9/9 run 正常结束（returncode 0），无崩溃/NaN；总 wall 352.2s（22:37:55→22:43:47），每 run 66–72s，30 epochs，`max_concurrent=2` 个训练进程；seed42 `grid_status.json` 记录完整。
- **checkpoint reload**：9/9 个 best checkpoint 重新加载推理，与记录的 best_val 完全一致（`reload_check.metrics_match=True`，`max_abs_diff=0.0`）。
- **OOF 完整性**：`aggregate_results.py` 对每个 run 断言：由 `oof_prob.npz` 重算的 accuracy / macro-F1 / confusion matrix / 逐类 F1 与 `oof_metrics.json` 及 best_val 一致；断言 `y_true`、class 顺序、clip 顺序与 baseline 完全一致。n=1936（fold 650/639/647）。
- **pooled 口径**：pooled OOF 概率保存为每个 alpha 目录的 `pooled_oof_prob.npz` / `pooled_oof_predictions.csv` / `pooled_oof_metrics.json`；protocol 门限由 `D:\kuangshan\research_v2\protocol\oof_metrics.py` CLI 直接产生并保存为 `protocol_oof_metrics.json`（未手写复刻）。
- **采样器验证**：`sampling_verification.json` 全部通过（同 seed 序列一致、不同 seed/epoch 不同、α=1 期望均匀、30 epoch 实际均值与期望误差 ≤3.25%）。
- **评估 batch size**：best_val / OOF 统一用 batch_size=32 以严格复现记录值；此前观察到使用 bs=64 的评估会有轻微差异（如 seed44 fold2），故不采用 bs64。
- **未使用旧 test**：全部数字来自 3 折 val OOF；没有在旧 test 上评估或选择。

## 8. 复现步骤（PowerShell，workdir = `D:\kuangshan\research_v2\stgcn`）

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
# 1) 训练 seed42 三档 × 三折（已存在的 run 会跳过）
& $py run_grid.py --seed 42 --alphas 0.50 0.75 1.00 --folds 0 1 2 --max-concurrent 2
# 2) 汇总 + protocol 门限 + 校验
& $py aggregate_results.py 42
# 3) 生成 summary.json 与 CSV 表
& $py build_summary.py
```

环境：RTX 4070 Laptop GPU（8188 MiB），PyTorch 2.13.0+cu126，CUDA 可用。
（单 run 调用：`train_oversample.py --fold-dir <fold_dir> --seed 42 --alpha <alpha> --out-dir <out_dir>`；run_grid 自动实现 output 目录与日志。）

## 9. 文件清单（相对 `research_v2/stgcn/`）

- 本报告：`RESULTS.md`；汇总数据：`summary.json`
- 总汇总：`runs/seed42/aggregate.json`；运行状态：`runs/seed42/grid_status.json`
- 表：`runs/seed42/summary_table.csv`、`per_fold_summary.csv`、`per_class_summary.csv`
- 每 alpha（`runs/seed42/alpha{0.50,0.75,1.00}/`）：`protocol_oof_metrics.json`、`pooled_oof_metrics.json`、`pooled_oof_predictions.csv`、`pooled_oof_prob.npz`、`comparison.json`
- 每 run（`runs/seed42/alpha*/fold{0,1,2}/`）：`run_config.json`、`metrics.json`、`history.csv`、`sampling_history.csv`、`best_model.pth`、`last_model.pth`、`oof_prob.npz`、`oof_predictions.csv`、`oof_metrics.json`
- 日志：`runs/seed42/logs/alpha*_fold*.log`
- 基线：`baseline/baseline_oof_summary.json`，`baseline/seed{42,43,44}/fold*/oof_prob.npz` 等
- 采样验证：`sampling_verification.json`
- 代码：`train_oversample.py`、`run_grid.py`、`aggregate_results.py`、`build_summary.py`、`compute_baseline_oof.py`、`oof_utils.py`、`verify_sampling.py`、`scripts/dump_result_tables.py`
- smoke（仅 2 epoch 版式检查，不用于结论）：`smoke/seed42_alpha0.50_fold0/`

## 10. 限制

- 仅 seed42 单 seed 的 3 折筛查；按规则未跑 seed43/44，因此没有候选 multi-seed 均值±sd，结论不能外推为多 seed 泛化结论。
- 只检验了 alpha ∈ {0.50, 0.75, 1.00} 三档幂律过采样；未探索其他 alpha 或其他重采样/损失重加权方案（不在本任务范围）。
- 门限严格按 protocol v1 的 rare 列表 [operation, tumble, climb_over]；“明显改善”定义为 F1 ≥ +5pp 且 recall 提升 > 0。stoop 的局部强提升不属于协议稀有类判据。
- 结果依赖冻结 AUG 基线与既定划分；评估 bs=32。没有使用旧 test，也不对 test 性能作任何声称。
