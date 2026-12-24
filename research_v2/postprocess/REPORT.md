# task-18：MLP / STGCN OOF 后处理探索报告

日期：2026-12-24（Asia/Shanghai）  
owner：v2-protocol  
seed：42  
目录：`research_v2/postprocess/`（本任务只写此目录）

## 0. 结论（TL;DR）

**目前没有可以被称作“独立验证的可靠后处理候选”的方法。** 所有 `gate_pass=True` 都是同一份 seed42 OOF 上的探索性结果；权重、方法、阈值都是在看到这份 OOF 之后选择的，属于元学习 / 多重比较，不是泛化验证。

- **MLP 主候选**：`baseline + alpha0.50` 概率融合 `w=0.60`（即 `0.4*p_base + 0.6*p_alpha0.50`）。同一 OOF 上 5 项协议门限全部通过：Acc **58.2308%**、pooled Macro-F1 **42.7460%**、mean-fold Macro-F1 **42.0829%**，Acc Δ **−0.658pp**，3 折中 2 折改进，3 个 rare 类均明显改善。但这是 63 个候选扫描后挑出的 in-sample 结果；**fold-nested Rule A** 得到 57.8843% Acc，只比门限 57.8884% 低 **0.0041pp**（恰好 fail G4），**不是通过**。Rule C 虽 gate pass，但它是看到 Rule A 失败后临时加的 post-hoc 约束，不能当作确认。
- **STGCN 探索性最强**：`baseline + alpha0.50` 的 log-prob 融合 `w=0.45`（与 raw-logit 融合决策完全相同）。同 OOF 上 5/5 通过：Acc **63.2231%**、pooled Macro-F1 **40.1706%**、mean-fold Macro-F1 **40.8382%**，Acc Δ **+2.376pp**，3/3 折改进，rare 类 operation 改善。但 **fold-nested Rule A** 的 pooled Macro-F1 为 **39.4508%**，比所需的 39.6080% 低 **0.157pp**（fail G2）。STGCN 的单位/window 协议和 MLP 不同，数字不能横比。
- **水平翻转 TTA 明确有害**（fold0 单折探针）：baseline 的 TTA_prob Macro-F1 从 39.405 掉到 36.569；alpha0.50 从 43.332 掉到 41.910；operation 类的 F1 分别掉 15.32pp / 10.28pp。**不建议继续 TTA。**
- **阈值/先验偏置没有可靠候选**：单参数 class-prior logit bias 对 baseline / alpha0.50 的任何 gamma 都没有 gate pass；对融合 w=0.60 只有 gamma ∈ {−0.05, 0} 通过（gamma=0 就是原候选）；把 gamma 纳入 fold-nested 的 315 个 `(w,gamma)` 候选选择后仍然 fail（mean-fold Δ +1.819pp、Acc Δ −1.435pp）。
- 如果 lead 要做确认性实验：只能在**未看过的 seed 43/44** 上预先冻结精确公式后跑；本项目前没有这些 fusion 规则的 seed43/44 结果，也没有做真正的 strict nested CV 重训（外层折完全不参与基模型训练）。因此**不要**据本报告宣布“可达标”或“可上线”。

## 1. 数据、范围与不可比性

**MLP（帧级 unit）**

- 输入：`research_v2/mlp/oof/{baseline,alpha0.50,alpha0.75,alpha1.00}_seed42.npz`
- N = 28,284 帧；三折大小 8,334 / 10,145 / 9,805（folds 0/1/2）。
- `row_indices` 均为 `0..28283`；四个配置的 `y_true`、`fold`、`clip_ids` 完全一致；每个配置 `argmax(probs)==y_pred`。
- MLP 有 4 个配置：baseline、alpha0.50、alpha0.75、alpha1.00。按任务要求，**主 family = baseline + alpha0.50**；alpha0.75 与 alpha1.00 仅作扩展扫描，结果单独标明为 exploratory。

**STGCN（window prototype）**

- 输入：`research_v2/stgcn/baseline/seed42/fold{0,1,2}/oof_prob.npz`；候选为 `research_v2/stgcn/runs/seed42/{alpha0.50,alpha0.75,alpha1.00}/fold{0,1,2}/oof_prob.npz`。
- N = 1,936 个 window；三折大小 650 / 639 / 647；class support = [212, 374, 896, 34, 61, 296, 52, 11]。
- 所有配置逐折 `clip_name` / `y_true` / `fold` 对齐；`argmax(prob)==y_pred`。
- **STGCN 的 window 级指标与 MLP 的 frame 级指标不可比**，本报告从不对两者做大小排序或合并。

**数据卫生**

- 未读取旧 `splits.json` 或旧 train/val/test 标记作任何选择，未用旧 test 做选型。所有数值来自协议 seed42 3-fold OOF 预测。
- 未改动原始数据、MLP/STGCN 结果或 protocol 目录；未训练模型；未使用 GPU。
- 仅 seed42 有 alpha 配置 OOF；MLP 的 seed43/44 没有训练；本任务没有做任何 seed43/44 的 fusion 确认。

**对齐校验（写入各 JSON）**

- MLP: prob 行和最大误差 1.80e-7；`softmax(logits)` 与存储 probs 最大绝对差 2.10e-6；所有 argmax 一致。
- STGCN: prob 行和误差 4.72e-8；`softmax(logits)` 与存储 probs 最大绝对差 2.98e-8；所有 argmax 一致。
- STGCN baseline 的 pooled OOF 文件与三折拼接重算的 Macro-F1 完全一致（37.6079595%）。

## 2. 方法

### 2.1 MLP raw logits 重建（仅在内存/本目录，不改别人文件）

`reconstruct_mlp_logits.py` 以只读方式 import `cv_train_mlp` 的 fold 特征构建与 checkpoint 加载逻辑，在各折 best checkpoint 上用 CPU 重算验证行 logits（共 1.2s）：

- `mlp_oof_logits_seed42.npz` 保存 baseline / alpha0.50 / alpha0.75 / alpha1.00 的 28,284×8 float32 logits。
- 与 OOF probs 的 max abs prob diff 范围 6.52e-7 ~ 2.10e-6；全部 argmax 与存储 `y_pred` 一致；checkpoint sha256 与 best_epoch 见 `mlp_oof_logits_reconstruction.json`。
- STGCN 的 `oof_prob.npz` 本来就有 `logits`，直接使用。

### 2.2 融合方法

令 baseline 权重为 `1-w`，候选配置权重为 `w`，`w ∈ {0,0.05,...,1.00}`（21 个值）：

- `prob`: `(1-w)*p_base + w*p_cand`，取 argmax。
- `logprob`: `softmax((1-w)*log p_base + w*log p_cand)`，取 argmax。
- `rawlogit`: `softmax((1-w)*logits_base + w*logits_cand)`，取 argmax。

**logprob 与 rawlogit 在本数据上是同一个决策规则**：因为 `p=softmax(logits)`（误差仅 ~1e-6），加权 log-prob 与加权 logits 相差一个每行常数，argmax 完全相同。`logit_vs_logprob_equivalence.json` 中两个数据集、所有 pair 的 `weights_where_logprob_and_rawlogit_metrics_differ` 都是 `[]`。因此 3 种 “method” 实际上只有 prob 与 log 两种独立假设，不应把 logprob/rawlogit 当作两次独立确认。

扫描范围：3 个候选配置（alpha0.50 / alpha0.75 / alpha1.00）× 3 方法 × 21 权重 = **189 行/数据集**。全部 189 行的完整 per-fold、per-class、gate 结果在 `mlp_fusion_grid.json`、`stgcn_fusion_grid.json` 与对应 CSV。

### 2.3 协议门限（全部必须通过才算 pass）

来自 `research_v2/protocol/oof_metrics.py` 的 `GATE`（op 引用，未改）：

| 项 | 要求 |
|---|---|
| G1 | mean-fold Macro-F1 Δ ≥ +2.00pp |
| G2 | pooled Macro-F1 Δ ≥ +2.00pp |
| G3 | 至少 2/3 折的 per-fold Macro-F1 严格提升 |
| G4 | pooled Accuracy Δ ≥ −1.00pp |
| G5 | operation / tumble / climb_over 中至少 1 类的 pooled F1 Δ ≥ +5.00pp 且 recall Δ > 0 |

这里的 gate 只是筛选规则，不是显著性检验；在同一个 OOF 上扫描 189 个候选还会产生多重比较带来的乐观偏差。

### 2.4 Fold-nested（LOFO）选择

对主 family `baseline + alpha0.50` 的 63 个 `(method,w)` 候选：

- **Rule A（主规则）**：held-out fold k 的候选只用另外两折 OOF 选择——最大化两折 mean-fold Macro-F1；并列时依次看 pooled Macro-F1、Accuracy、prob<logprob<rawlogit、较小 w。选完后才在 held-out fold 上评估，再汇总三折。
- **Rule B**：在另外两折上要求 5 个 gate-like 条件全过才选（若无 eligible 则在该 held-out fold 退回 baseline）；用于看门限约束的 meta 选择。
- **Rule C（post-hoc 敏感度）**：只要求两折 Accuracy Δ≥−1pp，再最大化 selection mean-fold Macro-F1。此规则是看到 Rule A 因 Accuracy 失败后提出的，**不能算确认**。

**关键局限（必须反复强调）**：这不是 strict nested CV。两折 OOF 的基模型在训练时见过 held-out fold 的数据（因为三折划分覆盖全数据），并且这两折的 early stopping 也用了各自验证折。LOFO 只能部分消除“选 w 的乐观偏差”，不能消除 base OOF 本身的泄漏/适应性；因此连 57.8843% 这个 LOFO 数也仍偏乐观。真正干净的做法是外层重训，但超出本轻量任务范围。

## 3. MLP 结果

### 3.1 参照与主 family gate pass 范围（in-sample）

| 配置 | Acc % | pooled Macro-F1 % | mean-fold Macro-F1 % (sd) | per-fold Macro-F1 (f0/f1/f2) | per-fold Acc (f0/f1/f2) |
|---|---:|---:|---:|---|---|
| baseline | 58.8884 | 39.6844 | 39.6984 (3.2249) | 39.405 / 43.060 / 36.630 | 58.171 / 63.795 / 54.421 |
| alpha0.50 | 56.4312 | 42.5532 | 41.8355 (2.5081) | 43.332 / 43.234 / 38.940 | 55.916 / 61.666 / 51.453 |

in-sample 扫描中**所有 gate pass 的权重**（logprob 与 rawlogit 完全相同，合并列出）：

| pair | prob 的 pass w | logprob (= rawlogit) 的 pass w |
|---|---|---|
| baseline + alpha0.50 | 0.50, 0.55, 0.60, 0.65 | 0.60, 0.65, 0.70 |
| baseline + alpha0.75 | 0.45 | 0.50 |
| baseline + alpha1.00 | 0.30, 0.35, 0.40 | 0.35, 0.40 |

通过行数：主 family 10/63；a0.75 3/63；a1.00 7/63。这里很多连续权重都 pass，恰好说明边界附近是“宽而平”的探索面，不能把某个点当成唯一有意义的发现。

### 3.2 主候选：baseline + alpha0.50，prob，w=0.60

公式：`p = 0.40*p_baseline + 0.60*p_alpha0.50`。

| 指标 | baseline | alpha0.50 | 融合 w=0.60 | Δ（vs baseline） |
|---|---:|---:|---:|---:|
| Accuracy % | 58.8884 | 56.4312 | **58.2308** | −0.658pp |
| pooled Macro-F1 % | 39.6844 | 42.5532 | **42.7460** | +3.062pp |
| mean-fold Macro-F1 % | 39.6984 | 41.8355 | **42.0829** | +2.384pp |
| sd fold Macro-F1 pp | 3.2249 | 2.5081 | 2.1141 | — |
| Macro-P % | 42.4337 | 41.46 | 42.9577 | — |
| Macro-R % | 38.4632 | 44.85 | 42.9628 | — |
| per-fold Macro-F1 (f0/f1/f2) | 39.405 / 43.060 / 36.630 | 43.332 / 43.234 / 38.940 | 43.730 / 42.820 / 39.699 | folded [0,2] improve |
| per-fold Acc (f0/f1/f2) | 58.171 / 63.795 / 54.421 | 55.916 / 61.666 / 51.453 | 57.631 / 62.918 / 53.891 | — |

Gate 判定（in-sample）：G1 +2.384 ✓，G2 +3.062 ✓，G3 folds {0,2} ✓，G4 −0.658 ✓，G5 三个 rare 均 ✓ → **5/5 pass**。

Per-class（pooled）对 baseline 的 F1 / recall 变化：

| class | support | baseline F1 | 融合 F1 | ΔF1 pp | Δrecall pp |
|---|---:|---:|---:|---:|---:|
| walking | 6631 | 55.18 | 55.94 | +0.76 | +1.75 |
| sitting | 3390 | 72.96 | 72.95 | −0.01 | −1.92 |
| standing | 10952 | 67.46 | 66.76 | −0.70 | −3.42 |
| operation | 523 | 20.86 | 29.78 | +8.92 | +15.49 |
| stoop | 1487 | 42.02 | 43.08 | +1.06 | +3.77 |
| lean_against | 4634 | 43.29 | 42.18 | −1.12 | −1.62 |
| tumble | 359 | 15.70 | 24.39 | +8.69 | +16.43 |
| climb_over | 308 | 0.00 | 6.90 | +6.90 | +5.52 |

这是一次**同 OOF 上探索**：`w=0.60` 不是预先注册的；“看似 pass”只是继续研究的信号。

### 3.3 Fold-nested 结果（baseline+alpha0.50 主 family）

| rule | choice by fold 0 / 1 / 2 | Acc % | pooled F1 % | mean-fold F1 % | Δmean pp | Δpool pp | ΔAcc pp | folds improved | gate_pass |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| A primary | prob .75 / prob .60 / prob .65 | 57.8843 | 42.5856 | 41.8826 | +2.184 | +2.901 | **−1.004** | {0,2} | **False** (仅 G4) |
| B gate-constrained | baseline / prob .60 / baseline | 58.5738 | 39.7526 | 39.6186 | −0.080 | +0.068 | −0.315 | {} | False |
| C posthoc acc-constrained | prob .60 / .60 / .65 | 58.0858 | 42.6515 | 41.9888 | +2.290 | +2.967 | −0.803 | {0,2} | True（**posthoc，不可当确认**） |

Rule A 的 held-out 表现：

| held-out fold | 选中 | held F1 % | baseline F1 % | ΔF1 pp | held Acc % | baseline Acc % | ΔAcc pp |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | prob w=.75 | 43.411 | 39.405 | +4.005 | 56.947 | 58.171 | −1.224 |
| 1 | prob w=.60 | 42.820 | 43.060 | −0.239 | 62.918 | 63.795 | −0.877 |
| 2 | prob w=.65 | 39.417 | 36.630 | +2.787 | 53.473 | 54.421 | −0.948 |

解读：

- Rule A 的 mean-fold、pooled Macro-F1 均过线，3 个 rare 类也都改善，唯独 pooled Acc 为 57.8843%，而 pass 线是 58.8884−1 = **57.8884%**；差 **0.0041pp**。按协议就是 fail，不能四舍五入说 pass。
- Rule B 在 fold0、fold2 的 selection folds 上找不到任何全部 gate-like 过线的候选 → 回退 baseline；所以最终几乎等于 baseline。
- Rule C 是把“selection 折 Accuracy Δ≥−1pp”作为约束后挑 w，恰好 pass；但该约束是我们**看到 Rule A fail 后**加的，属 post-hoc 敏感度，不是预先规定的独立验证。
- 所有 LOFO 仍然偏乐观（见 §2.4 的 base OOF 泄漏说明）。

### 3.4 扩展 alpha0.75 / alpha1.00 的透明披露

为了不藏结果：若在全部 189 行里按 mean-fold 排序，最高的是 `baseline+alpha1.00` prob w=0.45（mean-fold 42.466），但它 Acc 57.616、ΔAcc −1.27pp，gate fail。**最高 mean-fold 的 gate-pass 行**是 `baseline+alpha1.00` prob w=0.40：Acc 57.9409、pooled F1 42.9630、mean-fold 42.4250、Δmean +2.73、Δpool +3.28、ΔAcc −0.95、3/3 folds、3 rare → 5/5 pass。它比 §3.2 主候选的 mean-fold 略高，但 alpha1.00 是扩展 pair，未纳入主 family 的 LOFO 选择，且同样多看了 2 个 pair ×63 行，探索/多重比较风险更高；**不把它作为推荐候选**。alpha0.75 只有 prob w=.45 和 log w=.50 两个 pass 点，也不作为主候选。所有数字均在 `mlp_fusion_grid.json`。

## 4. STGCN 结果（exploratory only，M 不同于 MLP）

### 4.1 参照与 pass 范围

| 配置 | Acc % | pooled Macro-F1 % | mean-fold Macro-F1 % (sd) | per-fold Macro-F1 | per-fold Acc |
|---|---:|---:|---:|---|---|
| baseline | 60.8471 | 37.6080 | 37.8475 (4.6723) | 36.257 / 43.107 / 34.178 | 62.769 / 65.728 / 54.096 |
| alpha0.50 | 58.3678 | 37.2060 | 37.9490 (4.7755) | 36.342 / 43.321 / 34.184 | 56.923 / 63.693 / 54.560 |

in-sample gate pass 的权重：

| pair | prob pass w | logprob (= rawlogit) pass w |
|---|---|---|
| baseline + alpha0.50 | 无 | 0.40, 0.45, 0.50 |
| baseline + alpha0.75 | 0.55, 0.60, 0.65 | 0.75 |
| baseline + alpha1.00 | 无 | 无 |

通过行数：a0.50 6/63；a0.75 5/63；a1.00 0/63。

### 4.2 最强探索候选：baseline + alpha0.50，logprob，w=0.45

公式：`softmax(0.55*log(p_baseline) + 0.45*log(p_alpha0.50))`（raw-logit 等价）。

| 指标 | baseline | 融合 w=.45 | Δ |
|---|---:|---:|---:|
| Accuracy % | 60.8471 | **63.2231** | +2.376pp |
| pooled Macro-F1 % | 37.6080 | **40.1706** | +2.563pp |
| mean-fold Macro-F1 % | 37.8475 | **40.8382** | +2.991pp |
| sd fold Macro-F1 pp | 4.6723 | 3.5748 | — |
| per-fold Macro-F1 | 36.257 / 43.107 / 34.178 | 40.762 / 44.451 / 37.302 | 3/3 improve |
| per-fold Acc | 62.769 / 65.728 / 54.096 | 63.846 / 68.388 / 57.496 | all improve |

Gate：G1 +2.991 ✓，G2 +2.563 ✓，G3 3/3 ✓，G4 +2.376 ✓，G5 operation ✓ → **5/5 pass（in-sample）**。

| class | support | baseline F1 | 融合 F1 | ΔF1 pp | Δrecall pp |
|---|---:|---:|---:|---:|---:|
| walking | 212 | 55.06 | 56.06 | +1.00 | +2.36 |
| sitting | 374 | 68.70 | 73.76 | +5.06 | +6.15 |
| standing | 896 | 74.26 | 74.84 | +0.58 | +1.12 |
| operation | 34 | 0.00 | 5.41 | +5.41 | +2.94 |
| stoop | 61 | 14.43 | 21.57 | +7.14 | +6.56 |
| lean_against | 296 | 32.47 | 36.16 | +3.69 | +1.69 |
| tumble | 52 | 27.37 | 25.00 | −2.37 | −3.85 |
| climb_over | 11 | 28.57 | 28.57 | 0.00 | 0.00 |

注意操作类 support 仅 34、climb_over 仅 11；门限的“rare 改善”很脆弱。

### 4.3 STGCN fold-nested

| rule | choice by fold 0 / 1 / 2 | Acc % | pooled F1 % | mean-fold F1 % | Δmean pp | Δpool pp | ΔAcc pp | folds improved | gate_pass |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| A primary | logprob .45 / logprob .45 / prob .40 | 63.0682 | 39.4508 | 40.1639 | +2.316 | **+1.843** | +2.221 | all 3 | **False** (仅 G2) |
| B gate-constrained | baseline / logprob .45 / prob .40 | 62.7066 | 38.7680 | 38.6623 | +0.815 | +1.160 | +1.860 | {1,2} | False |
| C posthoc acc-constrained | logprob .45 / .45 / prob .40 | 63.0682 | 39.4508 | 40.1639 | +2.316 | +1.843 | +2.221 | all 3 | False |

Rule A held-out per-fold Macro-F1 = [40.762, 44.451, 35.279]；Acc = [63.846, 68.388, 57.032]；相对 baseline 的 ΔF1 = [+4.505, +1.343, +1.101]、ΔAcc = [+1.077, +2.660, +2.937]。它只差 pooled F1：39.4508 vs baseline+2 = 39.6080（−0.157pp）。**仍然 fail**。

其他通过但未做 LOFO 的候选：例如 `baseline+alpha0.75` prob w=.55：Acc 62.5517、F1 40.1940、mean-fold 40.2020、Δmean +2.354、Δpool +2.586、ΔAcc +1.705、3/3 folds、rare=[tumble] → pass；以及 a0.50 logprob w=.40：Acc 62.9128、F1 39.8388、mean-fold 40.5681 → pass。均是同一 OOF 上探索；详细从 `stgcn_fusion_grid.json` 查。

## 5. 阈值后处理：单参数 class-prior logit bias

`threshold_postprocess.py` 另外探索了一族**共享单参数**的阈值偏移（并非逐类自由阈值）：

`score_c = log(p_c) − gamma * log(prior_c)`，`prior_c = OOF 经验类频率 [0.23444, 0.11986, 0.38722, 0.01849, 0.05257, 0.16384, 0.01269, 0.01089]`，gamma=0 是恒等映射；gamma>0 抬高常见类阈值、偏向 rare，gamma<0 偏向多数类。gamma 网格 −1.00..1.00 step .05（baseline、alpha0.50）；融合 prob w=0.60 的扩展用 −0.50..0.20。

- baseline：`pass_gammas=[]`；最高 mean-fold 在 gamma=+0.25（40.3905%）但未过 gate。
- alpha0.50：`pass_gammas=[]`；最好仍是 gamma=0（41.8355%）。gamma 变小（如 −0.25）虽能把 Acc 拉到 57.67%，相对 baseline 仍只有 −1.22pp、且 F1 降，没过 G4。
- 融合 prob w=0.60：`pass_gammas=[−0.05, 0.0]`。gamma=−0.05 时 Acc 58.4323、F1 42.4266、mean-fold 41.8574、Δmean +2.159、Δpool +2.742、ΔAcc −0.456、folds {0,2}、rare {operation, tumble}；gamma=0 就是原 w=.60 候选。这个 −0.05 是看到结果后才试的额外旋钮。
- 把 gamma 纳入 fold-nested 选择：候选 = prob 融合 w∈0..1 step .05 × gamma∈[−.50,.20] step .05，共 315 个；选中 fold0 (w=.75,gamma=.10)、fold1 (w=.60,gamma=0)、fold2 (w=.90,gamma=−.20)。汇总 Acc 57.4530%、F1 42.2147%、mean-fold 41.5177%、Δmean +1.819pp、Δpool +2.530pp、ΔAcc −1.435pp、folds {0,2}、rare {tumble,climb_over} → **False**。

结论：没有可靠的阈值后处理候选；该分析只覆盖这一共享 gamma 的 family，并不等于“所有可能的逐类阈值/代价敏感方法都无可能”。但任何在相同 OOF 上调出来的逐类阈值都只会更加过拟合，必须先有独立确认集。

## 6. 水平翻转 TTA（仅 fold0 单折探针，不是 gate 评估）

`tta_probe.py` 用 fold0 train 行重新拟合的 mean/std（严格不用 val），验证 flips：

- `x_norm -> −x_norm` 等价于标准化空间 `x_new -> −x_new − 2*mean_x/std_x`；然后 joint pairs (0↔1,2↔3,4↔5,6↔7,8↔9,10↔11) 交换，top_head(12)/neck(13) 不动；y/conf/valid 随 joint block 一起换；无效点保持全 0。
- 校验：double flip max abs diff 1.19e-7；direct raw flip vs formula 4.77e-7；invalid points all-zero true。
- 原概率复现 OOF：max abs diff 1.3e-6；argmax 一致。

| 配置 | 方法 | Acc % | Macro-F1 % |
|---|---|---:|---:|
| baseline fold0 | orig | 58.171 | 39.405 |
| baseline fold0 | flip only | 53.156 | 32.587 |
| baseline fold0 | TTA prob (0.5/0.5) | 57.991 | 36.569 |
| baseline fold0 | TTA logit | 58.087 | 36.370 |
| alpha0.50 fold0 | orig | 55.916 | 43.332 |
| alpha0.50 fold0 | flip only | 51.872 | 36.478 |
| alpha0.50 fold0 | TTA prob | 56.431 | 41.910 |
| alpha0.50 fold0 | TTA logit | 57.307 | 41.314 |

orig-vs-flip argmax 一致率：baseline 69.85%，alpha0.50 65.06%。TTA_prob 的 per-class F1 变化：baseline 的 operation −15.32pp、sitting −3.67、stoop −3.81、tumble −1.92（仅 walking +0.42、lean_against +1.69 为正）；alpha0.50 的 operation −10.28、sitting −1.77、climb_over −1.63（walking +0.53、lean +1.68、tumble +0.94）。

**结论：水平翻转 TTA 明显有害，不推荐继续，也未做 3 折 gate 评估。**

## 7. 建议与候选清单

1. **结论层面**：按协议，没有任何后处理候选可以被当作已验证的泛化提升。`candidate_shortlist.json` 的 `overall_status` 是 `no_confirmed_reliable_postprocess_candidate`，`promotion_ready=false`。
2. **若只是挑“最值得下一步确认的固定候选”**：
   - MLP 主候选：`0.4*prob_base + 0.6*prob_alpha0.50`（固定 w=0.60，argmax）。
   - STGCN 探索候选：`softmax(0.55*log p_base + 0.45*log p_alpha0.50)`（固定 w=0.45；与 raw-logit 等价），但只能与同为 STGCN window 协议的基线比。
   - 扩展 alpha1.00 w=0.40 不推荐作为主候选，仅如实记录。
3. **若要确认**：在任何 seed43/44 数字之前把上述精确公式与评估流程冻结；MLP 的 alpha0.50/alpha1.00 配置目前没有 seed43/44 模型，需要重训；STGCN 的 fusion 也没有 seed43/44 结果。不要用本 OOF 的 pass 来暗示“种子复现只是流程”。
4. **更严格的选择**：做 strict nested CV（外层 held-out fold 的样本完全不参与任何内层基模型训练/早停/权重选择），或重新采集独立数据；本任务没做，也不把这些探索数当它的替代。
5. **不建议**：水平翻转 TTA（明显有害）、任何共享 gamma 的 prior bias；逐类阈值自由调参预计过拟合更重，未尝试。

## 8. 文件与验证

| 文件 | 说明 |
|---|---|
| `analyze_fusion.py` | 主分析：MLP logits 对齐、两数据集 189 行融合网格、gate、LOFO Rules A/B/C、等价性检查、生成 JSON/CSV |
| `reconstruct_mlp_logits.py` + `mlp_oof_logits_seed42.npz` + `mlp_oof_logits_reconstruction.json` | 从最佳 checkpoint 重建 MLP raw logits 及对齐/误差记录 |
| `mlp_fusion_grid.json` / `.csv` | MLP 3 pair ×3 method ×21 w = 189 行，完整 per-fold/per-class/gate |
| `stgcn_fusion_grid.json` / `.csv` | 同上（STGCN，N=1936 windows） |
| `mlp_fold_nested_selection.json` / `stgcn_fold_nested_selection.json` | LOFO Rules A/B/C、held-out 数字、top5、gate |
| `logit_vs_logprob_equivalence.json` | 确认 logprob 与 rawlogit 的指标在所有 w 上完全相同 |
| `tta_probe.py` + `tta_probe.json` + `tta_fold0_probe.npz` | fold0 水平翻转 TTA 探针与验证；negative |
| `threshold_postprocess.py` + `threshold_postprocess.json` + `threshold_scan.csv` | 单参数 prior-bias 阈值扫描与 (w,gamma) LOFO；negative |
| `candidate_shortlist.json` | 固定候选、状态、关键数字、是否可 promotion |
| `verify_task18.py` + `verification_summary.json` | 独立重算验证（见摘要）；`verification_summary.json` 为运行结果 |
| `manifest_sha256.json` | 输入源与产物的 sha256 |

**验证**：运行 `python verify_task18.py`（`D:\anaconda3.5\envs\stgcn\python.exe`）；详细 PASS/FAIL 与关键重算见 `verification_summary.json`。

## 9. 限制 / 诚实声明

- seed42 单种子；没有 seed43/44 复现，没有独立测试或外层重训。
- 所有 in-sample gate_pass 都是 same-OOF 元选择；189 个 fusion 候选 + 315 个 threshold 候选 + TTA 检查增加了多重比较风险，未做多重比较校正；门限也不是显著性检验。
- LOFO 只是“用其它折选 w”的元学习，且 base OOF 对 held-out fold 有训练暴露，**偏乐观**。Rule C 是 post-hoc 敏感度；Rule B 是无 eligible 时退回 baseline。
- MLP raw logits 是由 best checkpoint 重推得到，概率最大差 ~2.1e-6、argmax 全部一致；不影响概率融合结论，但 raw-logit 数值是近似重建。
- TTA 只跑 fold0，且 clearly harmful，未继续。阈值只试了一个共享 gamma family。
- STGCN 与 MLP 的评估单位/协议不同，不做跨模型比较；STGCN 的 rare support 极小（operation 34、climb_over 11），改善不稳。
- 本任务未训练、未使用 GPU，亦未改任何原始/旧 run 数据。
