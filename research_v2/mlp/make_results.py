#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate RESULTS.md for v2-mlp seed42 screen from summary.json + protocol gate reports."""
import json
from pathlib import Path

M = Path(__file__).resolve().parent
s = json.loads((M / 'summary.json').read_text(encoding='utf-8'))
proto = json.loads((M.parent / 'protocol' / 'mlp_folds.json').read_text(encoding='utf-8'))
vc = json.loads((M / 'norm_crosscheck_vs_protocol.json').read_text(encoding='utf-8'))
val = json.loads((M / 'validation_seed42.json').read_text(encoding='utf-8'))
CFGS = ['baseline', 'alpha0.50', 'alpha0.75', 'alpha1.00']
O = s['oof']['42']
G = s['gates']['42']
runs = {(r['config'], r['fold']): r for r in s['runs']}
PROTO_SHA = json.loads((M / 'runs' / 'seed42' / 'fold0' / 'baseline' / 'run_config.json').read_text(encoding='utf-8'))['protocol']['sha256']


def pct(x):
    return '%.2f' % (100.0 * x)


def pp(x):
    return '%+.2f' % x


L = []
A = L.append

A('# MLP v2 — 153-clip 共享三折 OOF 结果（seed42 screen）')
A('')
A('**Owner**: v2-mlp（task-14） · **协议**: `research_v2/protocol/PROTOCOL.md` v1（已冻结） · **生成**: ' + s['generated_utc'])
A('')
A('> **状态：⛔ seed42 screen 未过预注册门限 → 按 PROTOCOL §3.3 记录负结果并停止；seed43/44 未运行。**')
A('')
A('## 0. 摘要')
A('')
A('- **Baseline（旧 formal M0 配置，无采样，seed42）**：pooled OOF **Acc 58.89% / Macro-F1 39.68%**；三折平均 per-fold Macro-F1 **39.70%**（sd 3.22pp，仅描述 3 折）。')
A('- **最强候选 alpha=0.50**：pooled OOF **Acc 56.43% / Macro-F1 42.55%**；三折平均 Macro-F1 **41.84%**。G1 双口径（+2.87pp pooled，+2.14pp mean-fold）、G2（3/3 折改善）、G4（3 个稀有类全部改善）通过；**G3 失败：pooled Acc −2.46pp（允许降幅 ≤1.00pp）** → gate_pass=False（4/5）。')
A('- **alpha=0.75**：mean-fold +1.02pp、pooled +1.46pp（G1 未达 +2pp）、Acc −4.51pp → gate_pass=False。')
A('- **alpha=1.00**：mean-fold −0.39pp、pooled +0.04pp、Acc −7.19pp → gate_pass=False。')
A('- **没有任何候选通过全部 G1–G4**。按预注册流程 seed42 不过即停止；**不跑 seed43/44**（不挑 seed）。alpha=0.50 仅记作“最接近门限的候选（exploratory, not promotable）”。')
A('- 旧 test 全程未使用（run_config: old_test_used=false, test_evaluated=false）；旧 test 的历史数（62.52 / 40.69）不是本表基线，也不与之比较。')
A('')
A('## 1. 实验设置（均与协议一致）')
A('')
A('- **折**：`research_v2/protocol/mlp_folds.json`（schema v2-mlp-folds-v1, seed 20261224, sha256 `' + PROTO_SHA + '`）。每折 51 val clips / 102 train clips；val rows 8334 / 10145 / 9805，train rows 19950 / 18139 / 18479；153 clips 各恰好当一次 val → 28284 行全 OOF（无旧 test）。')
A('- **标准化（per-fold, leakage-safe）**：对 valid 点逆变换旧 train-107 标准化 → 仅用该折 train valid 点（ddof=0, float64）重 fit mean/std → 应用至 train+val；invalid 点四通道保持 0，confidence/valid_mask 不动，val 从不参与拟合。与协议 `fold_standardization.build_fold_features` 独立 cross-check：3 折 stats 完全相等（max abs diff 0.0），X_new 逐位相等（28284×56，max abs diff 0.0）→ `norm_crosscheck_vs_protocol.json`。')
A('- **模型 M0**：`BaselineMLP` 56→128→64→8（Linear+BatchNorm1d+ReLU，Dropout 0.3/0.2），16,456 参数；直接 import `mlp_work/model_mlp.py` / `train_mlp.py` 的同一实现与 `compute_classification_metrics` / `save_model_checkpoint` / `set_seed(deterministic=True)`。')
A('- **优化**：60 epochs，batch 128，AdamW lr 1e-3 / wd 1e-4，plain CE（loss 无类权，无 label smoothing）；CUDA；torch 2.13.0+cu126，Python 3.12.13，numpy 2.5.1，RTX 4070 Laptop 8GB；torch threads 4。')
A('- **每 epoch**：`model.eval()` 下分别算 train 与 val 指标（train 指标不是 train-mode）；**best 选择 = val Macro-F1 最大，tie → val loss 低，再 tie → 更早 epoch**；val 只用于选 epoch/报告，不参与梯度或标准化。')
A('- **baseline 采样**：每 epoch `np.random.default_rng(seed).permutation(n_train)`（与旧 formal M0 一致）。')
A('- **WeightedRandomSampler**：`weights = n_c^{-alpha}[y_train]`（n_c=train 标签类别计数），`num_samples=n_train`，`replacement=True`，`generator=torch.Generator(cpu).manual_seed(seed)` 跨 epoch 持久；loss 仍为无权 CE；val 分布不变。alpha ∈ {0.50, 0.75, 1.00} 为 WORKFLOW 预声明三档。')
A('- **seed**：仅 42（screen）；43/44 未跑（见 §6）。')
A('- **验证**：12/12 run 全部 completed，history 60 行，best_epoch == argmax(val_macro_f1)，best checkpoint 重载重算 == metrics.best_val，val probs.argmax == y_pred，old_test_used=false，val_used_for_selection=true → `validation_seed42.json` (**pass=true**)；每个 (config, fold) 每类 support == protocol val_class_sample_counts。')
A('')
A('类别顺序（协议固定）：walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over；稀有类 = operation, tumble, climb_over。pooled OOF 各类 support：6631 / 3390 / 10952 / 523 / 1487 / 4634 / 359 / 308。')
A('')
A('## 2. Seed42 门限判定（pre-registered；`oof_metrics.py` 为唯一机器判定）')
A('')
A('| Gate | 条件 |')
A('|---|---|')
A('| G1 | `mean_fold_macro_f1_gain_pp >= 2.00` **且** `pooled_macro_f1_gain_pp >= 2.00`（双口径） |')
A('| G2 | 3 折中至少 2 折 per-fold macro-F1 delta 严格 > 0 |')
A('| G3 | pooled accuracy delta >= −1.00pp |')
A('| G4 | operation / tumble / climb_over 至少 1 类 pooled F1 delta >= +5.00pp 且 recall delta > 0 |')
A('| G5 | 过程可比：仅改 sampler alpha，其余（数据/折/标准化/架构/优化器/epoch/seed）与 baseline 相同；跑前声明 |')
A('')
A('| config | mean-fold Macro-F1 (%) | Δ mean-fold (pp) | pooled Macro-F1 (%) | Δ pooled (pp) | pooled Acc (%) | Δ Acc (pp) | 改善折 | 稀有类改善 | gate_pass |')
A('|---|---:|---:|---:|---:|---:|---:|---|---|---|')
for cfg in CFGS:
    o = O[cfg]
    if cfg == 'baseline':
        A('| baseline | ' + pct(o['mean_fold_macro_f1']) + ' | — | ' + pct(o['pooled']['macro_f1']) + ' | — | ' + pct(o['pooled']['accuracy']) + ' | — | — | — | — |')
    else:
        g = G[cfg]
        A('| ' + cfg + ' | ' + pct(g['candidate_mean_fold_macro_f1']) + ' | ' + pp(g['mean_fold_macro_f1_gain_pp']) + ' | ' + pct(o['pooled']['macro_f1']) + ' | ' + pp(g['pooled_macro_f1_gain_pp']) + ' | ' + pct(o['pooled']['accuracy']) + ' | ' + pp(g['pooled_accuracy_delta_pp']) + ' | ' + str(g['n_folds_improved']) + '/3 (' + ','.join(map(str, g['folds_improved'])) + ') | ' + ','.join(g['rare_classes_improved']) + ' | **FAIL** |')
A('')
A('| config | G1 mean-fold ≥ +2pp | G1 pooled ≥ +2pp | G2 ≥2/3 折 | G3 Acc ≥ −1pp | G4 ≥1 稀有类 | gate_pass |')
A('|---|---|---|---|---|---|---|')
for cfg in CFGS[1:]:
    g = G[cfg]
    c = g['criteria']
    def mark(ok, val):
        return ('✅ ' if ok else '❌ ') + val
    A('| ' + cfg + ' | ' + mark(c['mean_fold_macro_f1_gain_pp_ge_2'], pp(g['mean_fold_macro_f1_gain_pp']) + 'pp') + ' | ' + mark(c['pooled_macro_f1_gain_pp_ge_2'], pp(g['pooled_macro_f1_gain_pp']) + 'pp') + ' | ' + mark(c['at_least_2_of_3_folds_improved'], str(g['n_folds_improved']) + '/3') + ' | ' + mark(c['accuracy_drop_pp_le_1'], pp(g['pooled_accuracy_delta_pp']) + 'pp') + ' | ' + mark(c['at_least_one_rare_class_clearly_improved'], ','.join(g['rare_classes_improved']) or '—') + ' | **' + ('PASS' if g['gate_pass'] else 'FAIL') + '** |')
A('')
A('**结论：无候选通过。** alpha=0.50 只差 G3（Accuracy 实降 2.46pp，允许 ≤1.00pp）；alpha=0.75 差 G1 与 G3；alpha=1.00 差 G1、G2、G3。')
A('')
A('逐折 Macro-F1 delta（cand − baseline, pp）：')
A('')
for cfg in CFGS[1:]:
    g = G[cfg]
    A('- ' + cfg + ': ' + ', '.join(['fold' + k + ' ' + pp(v) for k, v in g['fold_macro_f1_delta_pp'].items()]))
A('')
A('G5：三档候选只改 sampler alpha；同一数据/折/标准化/模型/优化器/epoch 预算/seed；候选来自 WORKFLOW 预声明，全部报告（含失败）。**G5 通过。**')
A('')
A('权威机器判定：`research_v2/protocol/oof_metrics.py` 对每个候选生成的 `protocol_gate_reports/gate_<cfg>_seed42.json`；与 `summary.json.gates` 的增益/Acc/gate_pass 数值一致（abs diff < 1e-12），且 baseline 自比 gate_pass=False。')
A('')
A('## 3. 详细结果（seed42，28284 行 OOF）')
A('')
A('### 3.1 逐折（best checkpoint；每折 val = 51 clips 全行）')
A('')
A('| config | fold | best epoch | val Macro-F1 (%) | val Acc (%) | n |')
A('|---|---:|---:|---:|---:|---:|')
for cfg in CFGS:
    for f in (0, 1, 2):
        m = O[cfg]['per_fold'][str(f)]
        A('| ' + cfg + ' | ' + str(f) + ' | ' + str(runs[(cfg, f)]['best_epoch']) + ' | ' + pct(m['macro_f1']) + ' | ' + pct(m['accuracy']) + ' | ' + str(m['n_samples']) + ' |')
A('')
A('| config | 三折平均 Macro-F1 (%) | sd (pp) | 三折平均 Acc (%) | sd (pp) | pooled Macro-F1 (%) | pooled Acc (%) |')
A('|---|---:|---:|---:|---:|---:|---:|')
for cfg in CFGS:
    o = O[cfg]
    A('| ' + cfg + ' | ' + pct(o['mean_fold_macro_f1']) + ' | ' + '%.2f' % (100 * o['sd_fold_macro_f1']) + ' | ' + pct(o['mean_fold_accuracy']) + ' | ' + '%.2f' % (100 * o['sd_fold_accuracy']) + ' | ' + pct(o['pooled']['macro_f1']) + ' | ' + pct(o['pooled']['accuracy']) + ' |')
A('')
A('（sd 为 3 个折值的 sample sd (ddof=1)，仅描述性；非同 seed 重复的方差估计。headline = pooled OOF Macro-F1，门限须同时满足 mean-fold 与 pooled。）')
A('')
A('### 3.2 Pooled OOF 汇总（28284 行）')
A('')
A('| config | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Weighted-F1 (%) |')
A('|---|---:|---:|---:|---:|---:|')
for cfg in CFGS:
    p = O[cfg]['pooled']
    A('| ' + cfg + ' | ' + pct(p['accuracy']) + ' | ' + pct(p['macro_precision']) + ' | ' + pct(p['macro_recall']) + ' | ' + pct(p['macro_f1']) + ' | ' + pct(p['weighted_f1']) + ' |')
A('')
A('### 3.3 逐类 pooled OOF F1（%，括号 = 相对 baseline 的 pp delta）')
A('')
A('| class | support | baseline | alpha0.50 | alpha0.75 | alpha1.00 |')
A('|---|---:|---:|---:|---:|---:|')
base_pc = {c['class_name']: c for c in O['baseline']['pooled']['per_class']}
for name in ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']:
    row = '| ' + name + ' | ' + str(base_pc[name]['support']) + ' | ' + pct(base_pc[name]['f1']) + ' | '
    cells = []
    for cfg in CFGS[1:]:
        pc = {c['class_name']: c for c in O[cfg]['pooled']['per_class']}[name]
        cells.append(pct(pc['f1']) + ' (' + pp(100 * (pc['f1'] - base_pc[name]['f1'])) + ')')
    row += ' | '.join(cells) + ' |'
    A(row)
A('')
A('### 3.4 逐类 pooled OOF Recall（%，括号 = 相对 baseline 的 pp delta）')
A('')
A('| class | support | baseline | alpha0.50 | alpha0.75 | alpha1.00 |')
A('|---|---:|---:|---:|---:|---:|')
for name in ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']:
    row = '| ' + name + ' | ' + str(base_pc[name]['support']) + ' | ' + pct(base_pc[name]['recall']) + ' | '
    cells = []
    for cfg in CFGS[1:]:
        pc = {c['class_name']: c for c in O[cfg]['pooled']['per_class']}[name]
        cells.append(pct(pc['recall']) + ' (' + pp(100 * (pc['recall'] - base_pc[name]['recall'])) + ')')
    row += ' | '.join(cells) + ' |'
    A(row)
A('')
A('### 3.5 逐类 pooled OOF Precision（%，括号 = 相对 baseline 的 pp delta）')
A('')
A('| class | support | baseline | alpha0.50 | alpha0.75 | alpha1.00 |')
A('|---|---:|---:|---:|---:|---:|')
for name in ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']:
    row = '| ' + name + ' | ' + str(base_pc[name]['support']) + ' | ' + pct(base_pc[name]['precision']) + ' | '
    cells = []
    for cfg in CFGS[1:]:
        pc = {c['class_name']: c for c in O[cfg]['pooled']['per_class']}[name]
        cells.append(pct(pc['precision']) + ' (' + pp(100 * (pc['precision'] - base_pc[name]['precision'])) + ')')
    row += ' | '.join(cells) + ' |'
    A(row)
A('')
A('### 3.6 Pooled OOF 混淆矩阵')
A('')
A('行 = 真实类，列 = 预测类，类顺序 walking…climb_over；每 config 的 8×8 计数（含全部 28284 行）。逐折 CM 见 `summary.json` 的 `oof[42][cfg].per_fold[f].confusion_matrix`。')
A('')
for cfg in CFGS:
    A('**' + cfg + '**')
    A('')
    A('```text')
    cm = O[cfg]['pooled']['confusion_matrix']
    hdr = 'true\\pred'.ljust(14) + ''.join(str(i).rjust(8) for i in range(8))
    A(hdr)
    for i, name in enumerate(['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']):
        A((name + '(' + str(i) + ')').ljust(14) + ''.join(str(v).rjust(8) for v in cm[i]))
    A('```')
    A('')
A('## 4. 每折标准化记录（输入分布，before/after）')
A('')
A('- old mean_x = 0.0009866577909566885, std_x = 0.18440833372765947；old mean_y = −0.11909850187276706, std_y = 0.48463969433935117（旧 train-107 的 valid 点；**不能直接用**，因为旧 train 与每个新折的 val 重叠）')
A('- 逆变换（valid 点）→ fold-train valid 点重 fit（ddof=0, float64）→ 全量 valid 点重标准化；invalid 点全 0 不变；conf/mask 原样。')
A('')
A('| fold | n train valid pts | mean_x | std_x | mean_y | std_y |')
A('|---|---:|---:|---:|---:|---:|')
for f in ('0', '1', '2'):
    n = s['normalization']['per_fold'][f]
    A('| ' + f + ' | ' + str(n['n_train_valid_points']) + ' | ' + '%.12f' % n['fold_train_mean'][0] + ' | ' + '%.12f' % n['fold_train_std'][0] + ' | ' + '%.12f' % n['fold_train_mean'][1] + ' | ' + '%.12f' % n['fold_train_std'][1] + ' |')
A('')
A('| fold | train after refit: mean_x / std_x / mean_y / std_y | val after refit (用 train stats): mean_x / std_x / mean_y / std_y |')
A('|---|---|---|')
for f in ('0', '1', '2'):
    n = s['normalization']['per_fold'][f]
    tr = n['train_after_refit']; va = n['val_after_refit_using_train_stats']
    A('| ' + f + ' | ' + '%.2e / %.3f / %.2e / %.3f' % (tr['mean_x'], tr['std_x'], tr['mean_y'], tr['std_y']) + ' | ' + '%.6f / %.6f / %.6f / %.6f' % (va['mean_x'], va['std_x'], va['mean_y'], va['std_y']) + ' |')
A('')
A('| fold | 重标准化后相对原始 features 的 max |Δ| | 与协议 build_fold_features 的 X_new max|Δ| |')
A('|---|---:|---:|')
for f in ('0', '1', '2'):
    rc = json.loads((M / 'runs' / 'seed42' / ('fold' + f) / 'baseline' / 'run_config.json').read_text(encoding='utf-8'))
    nd = rc['normalization']
    A('| ' + f + ' | ' + '%.6f' % nd['max_abs_diff_vs_original_xstd_ystd'] + ' | ' + '%.1f' % vc['per_fold'][f]['X_new_max_abs_diff'] + ' |')
A('')
A('→ 与协议独立实现的 3 折 stats **max|Δ| = 0.0**；X_new **逐位一致**（`X_new_equal_exactly=true`）。重标准化确实改变了旧 train-107 的输入分布（max|Δ|≈0.133），不是直接复用原 features。')
A('')
A('### 4.1 每折 train/val 类别计数（协议 folds）')
A('')
A('| fold | split | walking | sitting | standing | operation | stoop | lean_against | tumble | climb_over | total |')
A('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for f in ('0', '1', '2'):
    for split in ('train', 'val'):
        c = proto['folds'][f][split + '_class_sample_counts']
        A('| ' + f + ' | ' + split + ' | ' + ' | '.join(str(x) for x in c) + ' | ' + str(sum(c)) + ' |')
A('')
A('### 4.2 采样器期望每 epoch 类别占比（fold0 train 为例，由 n_c^{-alpha} 推导；实际 draw 见 sampler_epoch_class_counts.csv）')
A('')
A('| class | 原始 train 占比 | alpha0.50 | alpha0.75 | alpha1.00 |')
A('|---|---:|---:|---:|---:|')
for i, name in enumerate(['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']):
    cells = [name, '%.1f%%' % (100.0 * proto['folds']['0']['train_class_sample_counts'][i] / 19950)]
    for cfg in CFGS[1:]:
        rc = json.loads((M / 'runs' / 'seed42' / 'fold0' / cfg / 'run_config.json').read_text(encoding='utf-8'))
        cells.append('%.1f%%' % (100.0 * rc['sampler']['expected_draw_fraction'][i]))
    A('| ' + ' | '.join(cells) + ' |')
A('')
A('## 5. 资源与耗时')
A('')
A('- **总 wall**：450.5 s（7.5 min），12 runs，max-parallel 2（或排程器到点立即补位）；无失败（done=12, failed=0, rc=0）。12 run elapsed 之和 = ' + '%.1f' % sum(r['elapsed_sec'] for r in s['runs']) + ' s。')
A('- 每 run 40.1–77.3 s；60 epochs，无 early stopping；best epoch 如下。screen 期间同一 GPU 另有 v2-stgcn 的 2 个训练进程（共享 RTX 4070 Laptop 8GB），epoch 时间因此偏长。')
A('')
A('| config | fold | best epoch | elapsed (s) |')
A('|---|---:|---:|---:|')
for cfg in CFGS:
    for f in (0, 1, 2):
        r = runs[(cfg, f)]
        A('| ' + cfg + ' | ' + str(f) + ' | ' + str(r['best_epoch']) + ' | ' + '%.1f' % r['elapsed_sec'] + ' |')
A('')
A('运行环境：' + 'Python 3.12.13 / torch 2.13.0+cu126 / numpy 2.5.1 / Windows-11 / RTX 4070 Laptop 8GB；device=cuda；torch.set_num_threads(4)；deterministic=True。')
A('')
A('## 6. 解释、失败原因与下一步（未执行）')
A('')
A('**为什么不过：G3（Accuracy 降幅）是唯一卡住 alpha=0.50 的门。** alpha=0.50 的 Macro-F1 双口径都过了 +2pp（pooled +2.87pp，mean-fold +2.14pp），3/3 折改善，3 个稀有类全部达到 G4：')
A('- operation：F1 20.86→28.55（+7.69pp），recall 14.91→37.28（+22.37pp），precision 34.67→23.13')
A('- tumble：F1 15.70→26.65（+10.95pp），recall 12.81→37.05（+24.23pp），precision 20.26→20.81')
A('- climb_over：F1 0.00→10.58（+10.58pp），recall 0.00→12.99（+12.99pp），precision 0.00→8.93')
A('')
A('代价在多数类：standing F1 67.46→65.22（−2.24pp，recall −7.59pp）、lean_against 43.29→40.68（−2.61pp，recall −3.43pp）、sitting 72.96→71.83（−1.13pp，recall −4.42pp），结果 **pooled Acc 58.89→56.43（−2.46pp）**，超过允许的 1.00pp。按预注册门限不能因 Macro-F1 上升而放宽 accuracy 约束。')
A('')
A('**alpha 增大并没有更好**：Accuracy 58.89→56.43→54.38→51.70 单调下降；pooled Macro-F1 39.68→42.55→41.15→39.72 在 0.50 达峰；稀有类 recall 继续上升但 precision 下降（比如 alpha1.00 时 operation recall 46.65% 但 precision 仅 14.38%），多数类被压得更狠。过度过采样（0.75/1.00）把 Macro-F1 的收益也吃掉了。')
A('')
A('**按协议停止**：PROTOCOL §3.3 明确 seed42 不过 → 记负结果、停止，不得再跑 43/44 挑一个能过的。因此 **seed43/44 未运行**，也没有 3-seed 均值±sd 可报（这是流程要求，不是遗漏）。')
A('')
A('**若 lead 决定继续（仅建议，未执行，需先修订预注册）**：唯一有信息量的未测区域是更弱的 alpha ∈ (0, 0.50)（如 0.25–0.35）——可能把 Acc 降幅压回 ≤1pp 同时保留一部分 Macro-F1 增益，但这不是当前声明的候选，须先预注册新 alpha 并重新走 seed42 screen。也可考虑对稀有类更细的代价控制（如仅对 tumble/climb_over 加权、或 alpha 按类分档），同样属于新候选、需预注册。') 
A('')
A('## 7. 限制')
A('')
A('- **单 seed**：只有 seed42。没有 3-seed 重复，不能给跨 seed 方差/置信区间；三折 sd 只是 3 个折值描述。按协议未跑 43/44。')
A('- **绝对数不可与旧 split 比较**：153 clips 含 56 个旧 STGCN 折外的新 clips；旧 M0 test（62.52/40.69）是旧 split 历史，本表全部是新折 OOF（seed42 baseline 58.89/39.68）。')
A('- **采样超参只测了预声明 3 档**；未测 alpha<0.5；未做阈值/温度校准、TTA、集成、focal loss 等（超出本任务授权范围）。')
A('- **best epoch 用 val Macro-F1 选择**（协议要求）→ 表中 best val 指标是“选后”的数，稍有乐观；pooled OOF 同样如此（所有折都被用于选 epoch）。没有独立 test，也不允许用旧 test。')
A('- **折 n 不等**（8334/10145/9805）→ mean-fold 与 pooled 加权不同；两者都报，headline 用 pooled，门限用双口径。')
A('- 每次 epoch 的 sampler draw 是随机（有放回）的，但 generator seed 固定 → 可复现；full seed42 未重跑做 determinism 复验，早先 smoke 的双跑显示 baseline 同 seed 预测一致（仅耗时不同）。')
A('- 结论仅对 MLP M0 + 56 维特征 + 该三折成立，不能外推到 STGCN。')
A('')
A('## 8. 产物与复现')
A('')
A('全部在 `D:\\kuangshan\\research_v2\\mlp\\`：')
A('')
A('| 路径 | 内容 |')
A('|---|---|')
A('| `RESULTS.md` | 本文件 |')
A('| `summary.json` | 全部数值：runs / per-fold / pooled / per-class / CM / gates / normalization（主交付） |')
A('| `oof/{config}_seed42.npz` | pooled OOF：y_true,y_pred,probs[28284,8],row_indices(0..28283),fold,clip_ids |')
A('| `oof/{config}_seed42.json` | 单 config 的 pooled + per_fold 指标文档 |')
A('| `protocol_gate_reports/gate_{config}_seed42.json` | `protocol/oof_metrics.py` 的权威 gate 报告（含 baseline 自比） |')
A('| `runs/seed42/fold{0,1,2}/{config}/` | best_model.pth, history.csv, metrics.json, run_config.json, val_predictions.npz, sampler_epoch_class_counts.csv ×12 |')
A('| `logs/` | 12 个训练 log + aggregate log + run_cv out log |')
A('| `orchestrator_state.json` | 排程状态（done=12, failed=0, elapsed_sec=450.5） |')
A('| `cv_train_mlp.py` / `run_cv.py` / `aggregate_oof.py` | 训练入口 / 排程 / OOF聚合+gate |')
A('| `check_norm_vs_protocol.py` + `norm_crosscheck_vs_protocol.json` | 与协议标准化 cross-check 证据 |')
A('| `validate_seed42.py` + `validation_seed42.json` | 12 run 独立校验（pass=true） |')
A('| `manifest_sha256.json` | 111 个交付文件（不含 _smoke 与自身）的 sha256 + 字节数 |')
A('| `make_manifest.py` | 生成 manifest 的脚本 |')
A('| `make_results.py` | 本文件生成脚本 |')
A('| `_smoke/` | 2-epoch smoke test（非协议折；仅工程验证，**不进任何结果**） |')
A('')
A('复现：')
A('')
A('```powershell')
A('$py = "D:\\anaconda3.5\\envs\\stgcn\\python.exe"; $env:PYTHONUNBUFFERED = "1"')
A('cd D:\\kuangshan\\research_v2\\mlp')
A('& $py run_cv.py --seeds 42 --max-parallel 2 --epochs 60')
A('& $py aggregate_oof.py --seeds 42')
A('& $py check_norm_vs_protocol.py')
A('& $py validate_seed42.py')
A('& $py make_results.py')
A('# protocol gate（每候选）:')
A('& $py ..\\protocol\\oof_metrics.py --npz oof\\alpha0.50_seed42.npz --folds-json ..\\protocol\\mlp_folds.json --baseline oof\\baseline_seed42.npz --out protocol_gate_reports\\gate_alpha0.50_seed42.json')
A('```')
A('')
A('来源哈希（run_config.json 记录）：protocol mlp_folds.json `' + PROTO_SHA + '`；features.npy `3ab9779f71098f9c88a52ac5da822e3123eb6c2424499ccabde42b436227a7c3`；labels.npy `c9be12af5fb7a4f802f52151d5575cddbd032ea9ca9774b868db7b38da639dc7`；samples.jsonl `780a055b4fcaf4e332fa626d6b4844d1cbd176b023a2af6f7fb9b19ad6a865bf`；dataset_meta.json `b99e9ceb109ccf70f41953b6127b5fc17c8e9b20f59ee41877111126755b7889`；legacy model_mlp.py `6e9039852e1df145776a81822626a83ddc279746ed7a399732f058a659e008a6`；legacy train_mlp.py `61119a9581367f2e86fb34ce8f3f95904c53a674d8b91540b79deef03a009725`。')
A('')
A('## 9. 判定一览（给 lead / verifier）')
A('')
A('- **Promotable candidate: none.** seed42 screen: baseline + 3 alphas all evaluated; no alpha passes G1–G4.')
A('- **Closest candidate (exploratory only): alpha0.50** — needs a protocol change to the accuracy constraint, which was pre-registered and is not relaxed post hoc.')
A('- **Seeds 43/44: NOT run** (per PROTOCOL §3.3 stop rule after seed42 screen fail).')
A('- **Old test: never touched** for any new CV number/selection.')
A('- Independent checks: protocol oof_metrics gate agrees; normalization crosscheck exact; 12/12 run validation pass; OOF coverage 28284 unique rows = 153 clips, per-fold n and per-class support match protocol.')
A('')

out = '\n'.join(L) + '\n'
(M / 'RESULTS.md').write_text(out, encoding='utf-8')
print('wrote RESULTS.md', len(out), 'chars', len(L), 'lines')
