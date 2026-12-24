# v2-mlp 二轮（task-16）预注册：alpha 0.25/0.35 与定向稀有类采样

- 作者：v2-mlp（owner）
- 写入时间（UTC）：2026-12-24T14:50:57Z（本地 2026-12-24 22:50 UTC+8）
- 机器可读版本：`stage2/stage2_spec.json`（同内容、全精度 float）；本文件是它的可读说明。
- 状态：**在 stage-2 任何训练开始之前写入并冻结**（写入时 `stage2/runs/` 为空）。任何后续偏离只能追加到 §9 amendment，不得删除旧条目。
- 任务：team task-16「v2-mlp2：alpha .25/.35 与定向稀有类采样二轮」。协议沿用 `research_v2/protocol/PROTOCOL.md` 与 `mlp_folds.json`（sha256 `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`，未变）。

## 1. 范围与不变量

- 同一 153-clip 共享三折（`mlp_folds.json`；fold0/1/2 的 val 行 8334/10145/9805，train 19950/18139/18479）；**不重新造折**。
- 逐折标准化沿用 stage1 / `protocol/fold_standardization.py` 做法：只用该折 train 行的 valid 点重拟合 mean/std，val 不参与；与 `mlp_fold_standardization.json` 完全一致（stage1 已 crosscheck max|Δ|=0）。
- 模型/优化/预算/选模规则全部与 stage1 相同（见 §2）；**唯一改变的因子是 fold-train 行的 per-sample 采样权重**（`WeightedRandomSampler`）。
- val 行/分布不变；不使用旧 split test 做任何选择或作为“test”报告。旧 test 行只作为 OOF 折内样本自然出现。
- 只写 `research_v2/mlp/stage2/`（新目录）；**不改 stage1 文件/结果**。stage1 baseline seed42 OOF 作为配对基线。

## 2. 固定训练配方（与 stage1 完全相同，G5 过程门）

| 项目 | 值 |
|---|---|
| 模型 | M0 BaselineMLP `56→128→64→8`（Linear+BN1d+ReLU+Dropout .3/.2），16,456 参数 |
| epochs / batch | 60 / 128（固定 60，无 early stopping） |
| optimizer / loss | AdamW lr 1e-3, wd 1e-4 / plain `CrossEntropyLoss()`（weight=None, label_smoothing=0.0，无类别加权损失） |
| seed / device | 42 / CUDA（RTX 4070 Laptop 8GB），torch_num_threads=4，deterministic=True |
| epoch 评估 | 每 epoch `model.eval()` 同时算 train 与 val 指标 |
| 选模 | `best = max val_macro_f1`；并列取 val_loss 更低；再并列取更早 epoch；best checkpoint 重载后在 val 上出概率 |
| 数据 / 归一化 | `data/mlp_dslmf_v1`；逐折 train-only refit；val 不参与 |
| 采样实现 | `WeightedRandomSampler(weights=class_weights[y_train], num_samples=n_train, replacement=True, generator=torch.Generator(device="cpu").manual_seed(seed))`；generator 跨 epoch 持久（与 stage1 alpha 的采样机制相同） |
| 未改 | 架构、dropout、lr、wd、batch、epoch、loss、label smoothing、标准化、折、seed=42 筛选流程 |

## 3. 预注册候选（5 个，全部跑完全量报告）

`n_c` = 该折 train 行中类 c 的样本数（只用 train 标签），`N = n_train = Σ_c n_c`。加权采样只改变各 epoch 采样到的样本分布；**损失仍是不加权的 CE**。

### 3.1 全局 alpha 族（2 个，与 stage1 alpha 同公式）

- `alpha0.25`：`w_c = n_c^{-0.25}`，per-sample weight = `w_{y_i}`，期望抽样占比 ∝ `w_c n_c = n_c^{0.75}`。
- `alpha0.35`：`w_c = n_c^{-0.35}`，期望抽样占比 ∝ `n_c^{0.65}`。
- 记录：`class_weights`（原始 `w_c`）、`expected_draw_count_per_epoch = N · w_c n_c / Σ w_c n_c`、`expected_count_ratio_to_natural = e_c/n_c`。

### 3.2 定向三类（targeted-three，2 个强度）

只提高 protocol 三稀有类 `operation`、`tumble`、`climb_over` 的每样本采样权重，其他 5 类（`walking,sitting,standing,stoop,lean_against`）**彼此自然比例不变**并吸收剩余质量。公式（跑前固定）：

```
e_c = m_c * n_c,   sum_c e_c = N （e_c = 每 epoch 期望采样次数 / 期望抽取数）
boosted = {operation, tumble, climb_over}:  m_c = r,  r ∈ {2, 4}
other   = {walking, sitting, standing, stoop, lean_against}:  m_c = tau
tau = (N - sum_{boosted} r*n_c) / sum_{other} n_c
per-sample weight w_i = m_{y_i};  WeightedRandomSampler(weights=w[y_train], num_samples=N, replacement=True, generator=seed)
```

- `target3_x2`：`r=2`，三稀有类每类期望出现次数 = 原自然次数的 **2.0×**。
- `target3_x4`：`r=4`，三稀有类每类期望出现次数 = 原自然次数的 **4.0×**。

### 3.3 定向四类（targeted-four，1 个，另含 stoop）

- `target4_x2_stoop1.5`：三稀有类 `r=2`（**2.0×**），`stoop` 固定 `1.5×`，其余 4 类（`walking,sitting,standing,lean_against`）共享 `tau`；`tau = (N − 2Σ_rare n_c − 1.5 n_stoop) / Σ_{other4} n_c`；`w_c=m_c`，三稀有 `m=2`、stoop `m=1.5`、其余 `m=tau`。

### 3.4 各折 tau（由 protocol 折 train 计数精确算得，写入 `stage2_spec.json` 全精度）

| fold | n_train | target3_x2 tau | target3_x4 tau | target4_x2_stoop1.5 tau |
|---|---:|---:|---:|---:|
| 0 | 19950 | 0.9575713240673006 | 0.8727139722019019 | 0.9252892653490561 |
| 1 | 18139 | 0.9468153051152529 | 0.8404459153457586 | 0.9145929339477726 |
| 2 | 18479 | 0.9634262635328434 | 0.8902787905985303 | 0.9331891443470016 |

### 3.5 预期抽样比 `e_c / n_c`（精确期望，浮点全精度见 spec）

| fold | config | walking | sitting | standing | operation | stoop | lean_against | tumble | climb_over |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | alpha0.25 | 0.9481 | 1.1177 | 0.8344 | 1.7021 | 1.3676 | 1.0380 | 2.2230 | 2.0571 |
| 0 | alpha0.35 | 0.9154 | 1.1525 | 0.7654 | 2.0767 | 1.5288 | 1.0391 | 3.0179 | 2.7074 |
| 0 | target3_x2 | 0.9576 | 0.9576 | 0.9576 | 2.0000 | 0.9576 | 0.9576 | 2.0000 | 2.0000 |
| 0 | target3_x4 | 0.8727 | 0.8727 | 0.8727 | 4.0000 | 0.8727 | 0.8727 | 4.0000 | 4.0000 |
| 0 | target4_x2_stoop1.5 | 0.9253 | 0.9253 | 0.9253 | 2.0000 | 1.5000 | 0.9253 | 2.0000 | 2.0000 |
| 1 | alpha0.25 | 0.9455 | 1.1119 | 0.8319 | 1.6487 | 1.3677 | 1.0231 | 1.8774 | 2.0181 |
| 1 | alpha0.35 | 0.9120 | 1.1445 | 0.7624 | 1.9864 | 1.5293 | 1.0185 | 2.3828 | 2.6364 |
| 1 | target3_x2 | 0.9468 | 0.9468 | 0.9468 | 2.0000 | 0.9468 | 0.9468 | 2.0000 | 2.0000 |
| 1 | target3_x4 | 0.8404 | 0.8404 | 0.8404 | 4.0000 | 0.8404 | 0.8404 | 4.0000 | 4.0000 |
| 1 | target4_x2_stoop1.5 | 0.9146 | 0.9146 | 0.9146 | 2.0000 | 1.5000 | 0.9146 | 2.0000 | 2.0000 |
| 2 | alpha0.25 | 0.9443 | 1.1266 | 0.8370 | 2.2083 | 1.3894 | 1.0425 | 1.8585 | 2.0365 |
| 2 | alpha0.35 | 0.9098 | 1.1649 | 0.7685 | 2.9889 | 1.5623 | 1.0450 | 2.3478 | 2.6685 |
| 2 | target3_x2 | 0.9634 | 0.9634 | 0.9634 | 2.0000 | 0.9634 | 0.9634 | 2.0000 | 2.0000 |
| 2 | target3_x4 | 0.8903 | 0.8903 | 0.8903 | 4.0000 | 0.8903 | 0.8903 | 4.0000 | 4.0000 |
| 2 | target4_x2_stoop1.5 | 0.9332 | 0.9332 | 0.9332 | 2.0000 | 1.5000 | 0.9332 | 2.0000 | 2.0000 |

### 3.6 每 epoch 期望抽样次数 `e_c`（对账用；实际每 epoch 计数记在 `sampler_epoch_class_counts.csv`）

| fold | config | walking | sitting | standing | operation | stoop | lean_against | tumble | climb_over |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | alpha0.25 | 4412.5 | 2693.6 | 6473.9 | 762.6 | 1470.2 | 3363.0 | 342.3 | 432.0 |
| 0 | alpha0.35 | 4260.1 | 2777.4 | 5938.9 | 930.4 | 1643.4 | 3366.5 | 464.7 | 568.6 |
| 0 | target3_x2 | 4456.5 | 2307.7 | 7429.8 | 896.0 | 1029.4 | 3102.5 | 308.0 | 420.0 |
| 0 | target3_x4 | 4061.6 | 2103.2 | 6771.4 | 1792.0 | 938.2 | 2827.6 | 616.0 | 840.0 |
| 0 | target4_x2_stoop1.5 | 4306.3 | 2229.9 | 7179.3 | 896.0 | 1612.5 | 2997.9 | 308.0 | 420.0 |
| 1 | alpha0.25 | 3924.7 | 2412.9 | 5761.8 | 740.3 | 1296.6 | 3097.9 | 501.3 | 403.6 |
| 1 | alpha0.35 | 3785.8 | 2483.5 | 5280.5 | 891.9 | 1449.7 | 3084.0 | 636.2 | 527.3 |
| 1 | target3_x2 | 3930.2 | 2054.6 | 6557.6 | 898.0 | 897.6 | 2867.0 | 534.0 | 400.0 |
| 1 | target3_x4 | 3488.7 | 1823.8 | 5820.9 | 1796.0 | 796.7 | 2544.9 | 1068.0 | 800.0 |
| 1 | target4_x2_stoop1.5 | 3796.5 | 1984.7 | 6334.5 | 898.0 | 1422.0 | 2769.4 | 534.0 | 400.0 |
| 2 | alpha0.25 | 4208.7 | 2478.4 | 6042.5 | 329.0 | 1321.3 | 3127.5 | 552.0 | 419.5 |
| 2 | alpha0.35 | 4055.1 | 2562.7 | 5548.0 | 445.3 | 1485.7 | 3135.1 | 697.3 | 549.7 |
| 2 | target3_x2 | 4294.0 | 2119.5 | 6955.0 | 298.0 | 916.2 | 2890.3 | 594.0 | 412.0 |
| 2 | target3_x4 | 3968.0 | 1958.6 | 6426.9 | 596.0 | 846.7 | 2670.8 | 1188.0 | 824.0 |
| 2 | target4_x2_stoop1.5 | 4159.2 | 2053.0 | 6736.7 | 298.0 | 1426.5 | 2799.6 | 594.0 | 412.0 |

> 期望对账：每个 (fold, config) 的 `Σ e_c = n_train` 已断言（误差 < 1e-6）。targeted 的 boosted 类 `e_c/n_c` 精确等于声明的 r（1.5）；其余类等于 tau。

## 4. 门限判定（与 PROTOCOL §3.2 完全一致，不改阈值）

用 `research_v2/protocol/oof_metrics.py` 的 `gate_assessment` 为唯一机器判定；逐候选 vs **同 seed、同折、同评测行、同标准化**的 stage1 baseline seed42 OOF（`../oof/baseline_seed42.npz`，sha256 `1b43de00c73db2727b899be5e2f0b8fcbf0311a19de7227f02b7f64d12e06053`）。

| 编号 | 判据 | 阈值 |
|---|---|---|
| G1 | Macro-F1 双口径 | `mean_fold_macro_f1_gain_pp ≥ 2.00` **且** `pooled_macro_f1_gain_pp ≥ 2.00` |
| G2 | 多数折方向一致 | 3 折中 ≥2 折 per-fold macro-F1 delta **严格 > 0** |
| G3 | Accuracy | pooled accuracy delta **≥ −1.00pp** |
| G4 | 稀有类实际改善 | `operation`、`tumble`、`climb_over` 至少 1 类 pooled F1 delta **≥ +5.00pp** 且 recall delta **> 0**；三类全报 |
| G5 | 过程/可比性 | 只改预声明采样权重；其余与 baseline 相同；候选全报 |

Stage1 baseline seed42 冻结数字：pooled acc 0.588884、pooled Macro-F1 0.396844、mean-fold Macro-F1 0.396984（逐折 0.3941 / 0.4306 / 0.3663）。

多重比较：5 个候选对同一 baseline，不做多重比较校正、不调阈值；门限是 screen 不是显著性声明；所有候选（含失败）都报告，不做事后择优/挑折。

## 5. 种子流程与停止规则（预注册）

1. **Stage A（seed42 screen）**：对 5 个候选 × 3 折 = 15 runs 用 seed42 训练（最多 2 个并发 CUDA 进程）；聚合 OOF 后逐候选对 stage1 baseline seed42 判 G1–G4。
2. **若 seed42 无任何候选通过 G1–G4**：记录负结果并**停止**；**不跑 seed 43/44**（PROTOCOL §3.3）。
3. **若 seed42 有候选通过**：仅对通过者（以及 baseline）补跑 seed43、44 各 3 折、同配方同预算（不改任何超参/采样）。然后用 PROTOCOL §3.3 的 3-seed 平均门限：
   - G1：3 seed 平均的 (candidate mean_fold − baseline mean_fold) ≥ 2.00pp **且** 3 seed 平均的 (candidate pooled Macro-F1 − baseline pooled Macro-F1) ≥ 2.00pp；
   - G2：各折先对 3 seed 的 per-fold Macro-F1 取平均，delta > 0 的折数 ≥2；
   - G3：3 seed 平均 pooled accuracy delta ≥ −1.00pp；
   - G4：≥1 稀有类 3 seed 平均 pooled F1 delta ≥ +5.00pp 且 3 seed 平均 recall delta > 0；
   - 且 seed42 已通过；3-seed 平均未过 → 不晋升（记不稳定）。
4. 报告 3 seed 的**均值 ± 样本标准差（ddof=1, n=3）**与每个 seed 的逐 seed 数字；不删 seed、不挑最好 seed；seed43/44 只对 seed42 通过者跑，不为失败者补跑“再试一个种子”。

## 6. 产物路径（全部在 `research_v2/mlp/stage2/`，新目录）

- `stage2/runs/seed42/fold{0,1,2}/{config}/`：`run_config.json`、`history.csv`、`metrics.json`、`best_model.pth`、`val_predictions.npz`、`sampler_epoch_class_counts.csv`
- `stage2/oof/{config}_seed42.npz|json`：28284 行 pooled OOF（按 row_indices 排序），评测指标
- `stage2/protocol_gate_reports/gate_{config}_seed42.json`：protocol/oof_metrics.py 原始 gate 报告
- `stage2/summary_stage2.json` / `stage2/RESULTS_stage2.md` / `stage2/validation_stage2.json` / `stage2/manifest_sha256.json` / `stage2/logs/`
- 顶层同名 `research_v2/mlp/RESULTS_stage2.md`、`research_v2/mlp/summary_stage2.json` 为 stage2 结果入口（若与 stage2/ 内不一致以 stage2/ 内为准并会同步复制）

## 7. 明确不做 / 禁止

- 不用旧 split test 或旧 test 切片做任何早停/选 epoch/阈值/配置/种子/方向。
- 不改 stage1 的任何文件/结果；不覆盖 stage1 `summary.json`、`oof/`、`runs/`。
- 不把 val 分布做任何改动（不重采样 val）；不改标准化、架构、优化器、epoch 预算。
- 不在看到 seed42 后改公式/阈值/候选列表；若必须修订→ §9 amendment（时间、旧值→新值、理由、批准人）。
- 不训练任务之外的新模型。

## 8. 时间/哈希锚点

- `stage2_spec.json` created_utc: 2026-12-24T14:50:57Z
- protocol sha256: `33bd329eb2b17d1edce9ac05e4e96232382b6025753a7c8f4e5bad222ec81416`
- baseline OOF sha256: `1b43de00c73db2727b899be5e2f0b8fcbf0311a19de7227f02b7f64d12e06053`
- stage2_configs.py sha256: `88937c76ceea1eb5ed55ca4aa1b59438c1100b5744dcc1a87ffdde4f8cdc6498`
- make_stage2_prereg.py sha256: `a292d558cd53bdaf990402cb9515b54607c967f52d314871f857f876e47a0b1c`

## 9. Amendment log

- （无；创建于 2026-12-24 22:50 UTC+8，训练开始前）
