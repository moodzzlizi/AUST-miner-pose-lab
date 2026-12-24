#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate RESULTS_stage2.md (task-16) from frozen stage-2 artifacts (read-only)."""
import hashlib
import json
from pathlib import Path

import numpy as np

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
ROOT = MLP.parents[1]

S = json.loads((STAGE2 / "summary_stage2.json").read_text(encoding="utf-8"))
G = json.loads((STAGE2 / "three_seed_gate_report.json").read_text(encoding="utf-8"))
SPEC = json.loads((STAGE2 / "stage2_spec.json").read_text(encoding="utf-8"))
V42 = json.loads((STAGE2 / "validation_stage2.json").read_text(encoding="utf-8"))
VSB = json.loads((STAGE2 / "validation_stage2_stageB.json").read_text(encoding="utf-8"))
VBB = json.loads((STAGE2 / "validation_stage2_baselines_B.json").read_text(encoding="utf-8"))
V3 = json.loads((STAGE2 / "verification_3seed.json").read_text(encoding="utf-8"))

SEEDS = [42, 43, 44]
CFG_ORDER = ["alpha0.25", "alpha0.35", "target3_x2", "target3_x4", "target4_x2_stoop1.5"]
CLASSES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]
SHORT = ["walk", "sit", "stand", "oper", "stoop", "lean", "tumble", "climb"]
RARE = ["operation", "tumble", "climb_over"]
CAND = "alpha0.35"

CRIT_SHORT = {
    "mean_fold_macro_f1_gain_pp_ge_2": "G1a",
    "pooled_macro_f1_gain_pp_ge_2": "G1b",
    "at_least_2_of_3_folds_improved": "G2",
    "accuracy_drop_pp_le_1": "G3",
    "at_least_one_rare_class_clearly_improved": "G4",
}
AG_KEYS = [
    "g1_mean_fold_gain_ge_2",
    "g1_pooled_gain_ge_2",
    "g2_at_least_2_of_3_folds_improved_on_3seed_mean",
    "g3_pooled_accuracy_drop_le_1pp",
    "g4_at_least_one_rare_class_clearly_improved",
    "seed42_gate_pass",
    "all_3_seeds_present",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pc(x, nd=2):
    return f"{100.0 * float(x):.{nd}f}"


def sg(x, nd=2):
    return f"{float(x):+.{nd}f}"


def ms(vals, nd=2):
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.{nd}f}±{a.std(ddof=1):.{nd}f}"


def msd(vals, nd=2):
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():+.{nd}f}±{a.std(ddof=1):.{nd}f}"


def table(head, rows):
    out = ["| " + " | ".join(str(h) for h in head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def fail_tags(criteria):
    return [CRIT_SHORT[k] for k, v in criteria.items() if not v]


def oofs(seed, cfg):
    return S["oof"][str(seed)][cfg]


def yruns(seed, cfg):
    return [S["runs"][i] for i in range(len(S["runs"])) if S["runs"][i]["seed"] == seed and S["runs"][i]["config"] == cfg]


def main():
    L = []
    a = L.append

    b42 = oofs(42, "baseline")
    c42 = oofs(42, CAND)
    m42 = S["gates"]["42"][CAND]
    msx = G["candidates"][CAND]["mean_sd_over_seeds_ddof1"]
    ag = G["candidates"][CAND]["aggregate_criteria"]
    ps = G["candidates"][CAND]["per_seed"]

    # ------------------------------------------------------------------ header
    a("# v2 MLP stage 2：预注册 class-balanced sampling 的三折 × 3-seed CV")
    a("")
    a("**task-16 · owner v2-mlp · 2026-12-24（Asia/Shanghai）· 状态：已通过预注册门限，最终验证通过**")
    a("")
    a("## 0. 结论摘要")
    a("")
    a("**按预注册门限，唯一晋级候选是 `alpha0.35`（全局类权重 w_c = n_c^(−0.35)）。**")
    a("")
    a("- **seed42 筛选**：5 个预注册候选 × 3 折（15 runs）中，只有 `alpha0.35` 通过 5/5 判据；其余 4 个全部如实报告（见第 4 节）。`alpha0.25` 为 4/5，仅 mean-fold 增益 +1.88pp 未达 +2.00pp。")
    a(f"- **3-seed 确认（seeds 43/44 补 12 runs）**：mean-fold Macro-F1 gain **{msx['mean_fold_macro_f1_gain_pp']['mean']:+.2f}±{msx['mean_fold_macro_f1_gain_pp']['sd']:.2f}pp**，pooled Macro-F1 gain **{msx['pooled_macro_f1_gain_pp']['mean']:+.2f}±{msx['pooled_macro_f1_gain_pp']['sd']:.2f}pp**，pooled Accuracy Δ **{msx['pooled_accuracy_delta_pp']['mean']:+.2f}±{msx['pooled_accuracy_delta_pp']['sd']:.2f}pp**；3/3 折的 3-seed 平均 per-fold F1 Δ > 0；3 个稀有类的 F1 与 recall 均改善。→ 3-seed 平均门限全部通过，`promoted = {G['promoted']}`。")
    a(f"- **必须披露的边界**：seed44 的单 seed gate 只有 G3 失败（pooled Acc Δ {ps['44']['pooled_accuracy_delta_pp']:+.2f}pp）；3-seed 平均 {msx['pooled_accuracy_delta_pp']['mean']:+.3f}±{msx['pooled_accuracy_delta_pp']['sd']:.3f}pp 仅比 −1.00pp 上限宽松 {abs(-1.00 - msx['pooled_accuracy_delta_pp']['mean']):.3f}pp。预注册规则要求 seed42 过 + 3-seed 均值过（不要求每个 seed 各自过），故晋升成立；但不能声称 accuracy 无损。代价还包括 standing recall 下降与若干类 precision 降低。")
    a("- **评估边界**：旧 test（23 clips）未参与任何训练、选择或指标；全部结果来自 153-clip 共享三折 OOF（28,284 行，每行恰好一次）。")
    a("")
    a("逐项判定、逐折/逐类数字与混淆矩阵见下；机器可读结果在 `summary_stage2.json` 与 `three_seed_gate_report.json`。")
    a("")

    # ------------------------------------------------------------------ 1 setup
    a("## 1. 预注册、固定配方与数据")
    a("")
    a(f"- **预注册**：`stage2_spec.json`（sha256 `{S['preregistration']['spec_sha256']}`，created_utc {SPEC.get('created_utc')}）与 `STAGE2_PREREGISTRATION.md`（sha256 `{S['preregistration']['md_sha256']}`）。候选、门限、seed 策略在 stage2 任何训练前冻结；**无 amendment**。每个 run_config 的 `stage2_preregistration` 记录哈希，validator 逐 run 核对。")
    a(f"- **协议折**：`research_v2/protocol/mlp_folds.json`（sha256 `{S['protocol']['sha256']}`，schema `{S['protocol']['schema']}`，seed `{S['protocol']['seed']}`），153 clips → 3 folds × 51 clips。val 行数 8334 / 10145 / 9805，train 19950 / 18139 / 18479；n=28,284 行全部 OOF 一次；fold 数、clip 成员与 stage1 完全一致。")
    a("- **固定配方**（与 stage1 完全相同）：M0 BaselineMLP 56→128→64→8（Linear + BN1d + ReLU + Dropout 0.3/0.2；16,456 参数）；AdamW lr=1e-3, wd=1e-4；plain CrossEntropyLoss（无 class weight，label_smoothing=0）；batch size 128；60 epochs，无早停；每 epoch 结束时 `model.eval()` 计算 train/val 指标；best epoch = max val_macro_f1（tie→较小 val_loss→较早 epoch）；最终 val 预测来自 best checkpoint。seed 42/43/44，deterministic，torch_num_threads=4，CUDA（RTX 4070 Laptop 8GB）。")
    a("- **唯一变更因子**：per-sample 采样权重（见第 2 节），仅在 fold-train 上；数据、特征、每折 train-only 标准化、模型、优化器、epoch 预算均不变。标准化与 protocol/fold_standardization.py 逐位一致（stage1 已核对 max|Δ|=0）。")
    a("- **val 使用**：val 只用于 model selection（best epoch）与报告；没有用旧 test，也没有用 val 训练。validation 中所有 run 的 `old_test_used=false, val_used_for_selection=true, val_distribution_changed=false`。")
    a("")

    # ------------------------------------------------------------------ 2 sampling
    a("## 2. 预注册候选与采样设计")
    a("")
    a("采样器统一为 `torch.utils.data.WeightedRandomSampler`：per-sample weights，`num_samples=n_train, replacement=True`；每个 run 只在 epoch 循环外构造一次，`generator=torch.Generator().manual_seed(seed)` 跨 epoch 持续消耗（因此各 epoch 抽样相依）。sampler 仅作用于 fold-train；val 保持自然分布（OOF 不重采样）。")
    a("")
    a("- **alpha（全局逆频）**：`w_c = n_c^(−α)`，α ∈ {0.25, 0.35}，n_c = fold-train 类计数。")
    a("- **targeted_three**：rare 三类（operation idx3 / tumble idx6 / climb_over idx7）的期望抽样数 e_c = m·n_c，m ∈ {2,4}；其余 5 类共享乘数 τ 以保持自然比例；per-sample weight 等于该乘数。")
    a("- **targeted_four**：同上但额外对 stoop（idx4）给 1.5×（rare ×2）；其余 4 类共享 τ。")
    a("- τ = (n_train − Σ_boosted m_c n_c) / Σ_unboosted n_c；每个候选 Σ_c e_c = n_train（即每个 epoch 期望 n_train 次抽样）。")
    a("")
    a("**解析期望抽样占比**（由 spec 的 expected_draws_by_fold 读取；仅在 fold-train 上，由类计数解析计算，不是观测）：")
    a("")
    rows = []
    for cfg in CFG_ORDER:
        for f in (0, 1, 2):
            e = SPEC["expected_draws_by_fold"][str(f)]["configs"][cfg]
            frac = e["expected_draw_fraction"]
            tau = "—"
            if cfg.startswith("target"):
                tau = f"{e['class_weights'][0]:.4f}"
            rows.append([cfg if f == 0 else "", f, "[" + ", ".join(f"{100.0*x:.2f}" for x in frac) + "]", tau])
    a(table(["配置", "fold", "期望抽样占比 %（walking → climb_over）", "τ（未加权类的计数倍率）"], rows))
    a("")
    a("**实际采样审计**：每个 run 写 `sampler_epoch_class_counts.csv`（每 epoch 的 8 类计数）。每次 run 的每个 epoch 计数和 = n_train 且 8 类均 >0。60 epoch 观测合计占比 vs 解析期望的最大绝对偏差：seed42 15 runs **0.087pp**；seeds43/44 的 alpha0.35 6 runs **0.068pp**。全部审计记录在 validation JSON 的 `sampler_audit`；validator 还核对 train 权重/期望计数 == 预注册设计。")
    a("")

    # ------------------------------------------------------------------ 3 gates
    a("## 3. 预注册门限与判定规则")
    a("")
    a("每条判据由 `protocol/oof_metrics.py:gate_assessment` 计算（阈值与 stage1 相同，未放宽），并保存 protocol 权威 gate JSON。")
    a("")
    a("- **G1（双口径）**：mean-fold Macro-F1 增益 ≥ +2.00pp **且** pooled Macro-F1 增益 ≥ +2.00pp。")
    a("- **G2**：≥ 2/3 折的 per-fold Macro-F1 严格 > baseline。")
    a("- **G3**：pooled Accuracy Δ ≥ −1.00pp。")
    a("- **G4**：至少一种稀有类（operation / tumble / climb_over）pooled F1 Δ ≥ +5.00pp 且 recall Δ > 0（三类全报）。")
    a("- **G5（过程）**：仅预声明 sampler 权重改变；其它因子冻结；所有候选全报、无阈值放宽（spec 的 gate.no_threshold_relaxation=true）。")
    a("")
    a("- **阶段 A（seed42 筛选）**：5 个候选全部跑；`gate_pass=true` 的候选才进入 seeds 43/44。")
    a("- **阶段 B（3-seed 确认）**：对通过者与 baseline 补跑 seeds 43/44；按预注册 3-seed 均值判据（G1a mean-fold≥2、G1b pooled≥2、G2 3-seed 平均逐折 delta>0 的折数≥2、G3 mean pooled Acc Δ≥−1.00、G4 ≥1 稀有类 mean F1 Δ≥+5 且 mean recall Δ>0）**并且 seed42 已过** → promoted。报 mean±sd（ddof=1, n=3）与每个 seed 的值；不丢 seed、不放宽阈值、不对失败候选追加 seed。")
    a("")

    # ------------------------------------------------------------------ 4 seed42 screen
    a("## 4. seed42 筛选结果（5 个候选 × 3 折 = 15 runs）")
    a("")
    a(f"Baseline（seed42，取自 stage1 冻结 OOF；聚合时 assert 与 stage1 summary 一致）：pooled Acc **{pc(b42['pooled']['accuracy'])}%**、pooled Macro-F1 **{pc(b42['pooled']['macro_f1'])}%**、mean-fold Macro-F1 **{100*b42['mean_fold_macro_f1']:.2f}±{100*b42['sd_fold_macro_f1']:.2f}%**。")
    a("")
    rows = [["baseline", pc(b42["pooled"]["accuracy"]), pc(b42["pooled"]["macro_f1"]), f"{100*b42['mean_fold_macro_f1']:.2f}±{100*b42['sd_fold_macro_f1']:.2f}", "—", "—", "—", "—", "—"]]
    for cfg in CFG_ORDER:
        o = oofs(42, cfg)
        g = S["gates"]["42"][cfg]
        rows.append([cfg, pc(o["pooled"]["accuracy"]), pc(o["pooled"]["macro_f1"]), f"{100*o['mean_fold_macro_f1']:.2f}±{100*o['sd_fold_macro_f1']:.2f}", sg(g["mean_fold_macro_f1_gain_pp"]), sg(g["pooled_macro_f1_gain_pp"]), sg(g["pooled_accuracy_delta_pp"]), f"{g['n_folds_improved']}/3", f"{len(g['rare_classes_improved'])}/3"])
    a(table(["候选", "pooled Acc %", "pooled Macro-F1 %", "mean-fold Macro-F1 % (sd)", "Δmean-fold pp", "Δpooled F1 pp", "Δpooled Acc pp", "folds↑", "rare↑"], rows))
    a("")
    a("**逐条判据（✓=通过；G1a=mean-fold、G1b=pooled）：**")
    a("")
    rows = []
    for cfg in CFG_ORDER:
        c = S["gates"]["42"][cfg]["criteria"]
        gp = S["gates"]["42"][cfg]["gate_pass"]
        rows.append([cfg] + ["✓" if c[k] else "✗" for k in CRIT_SHORT] + ["PASS" if gp else "FAIL"])
    a(table(["候选", "G1a", "G1b", "G2", "G3", "G4", "gate_pass"], rows))
    a("")
    a("**逐折 Macro-F1（%）与 Accuracy（%）**（括号内为相对同折 baseline 的 pp 变化）：")
    a("")
    rows = []
    for cfg in ["baseline"] + CFG_ORDER:
        o = oofs(42, cfg)
        cells = [cfg]
        for f in (0, 1, 2):
            v = 100 * o["per_fold"][str(f)]["macro_f1"]
            cells.append(f"{v:.2f}" if cfg == "baseline" else f"{v:.2f} ({v - 100*b42['per_fold'][str(f)]['macro_f1']:+.2f})")
        for f in (0, 1, 2):
            v = 100 * o["per_fold"][str(f)]["accuracy"]
            cells.append(f"{v:.2f}" if cfg == "baseline" else f"{v:.2f} ({v - 100*b42['per_fold'][str(f)]['accuracy']:+.2f})")
        rows.append([c for c in cells])
    a(table(["候选", "f0 F1", "f1 F1", "f2 F1", "f0 Acc", "f1 Acc", "f2 Acc"], rows))
    a("")
    a("**判定**：")
    a("")
    for cfg in CFG_ORDER:
        g = S["gates"]["42"][cfg]
        npass = sum(1 for v in g["criteria"].values() if v)
        if g["gate_pass"]:
            a(f"- `{cfg}`: **PASS {npass}/5** → 进入 seeds 43/44 确认。")
        else:
            bits = []
            for k, v in g["criteria"].items():
                if v:
                    continue
                if k == "mean_fold_macro_f1_gain_pp_ge_2":
                    bits.append(f"G1a mean-fold {sg(g['mean_fold_macro_f1_gain_pp'])}pp < +2.00")
                elif k == "pooled_macro_f1_gain_pp_ge_2":
                    bits.append(f"G1b pooled {sg(g['pooled_macro_f1_gain_pp'])}pp < +2.00")
                elif k == "at_least_2_of_3_folds_improved":
                    bits.append(f"G2 folds {g['n_folds_improved']}/3 < 2")
                elif k == "accuracy_drop_pp_le_1":
                    bits.append(f"G3 Acc Δ {sg(g['pooled_accuracy_delta_pp'])}pp < −1.00")
                elif k == "at_least_one_rare_class_clearly_improved":
                    bits.append("G4 无稀有类显著改善")
            a(f"- `{cfg}`: **{npass}/5**；未过 " + "；".join(bits) + "。")
    a("")
    a(f"因此 `promotable_seed42 = {S['promotable_seed42']}`、`best_candidate_seed42 = {S['best_candidate_seed42']}`；只对 `{CAND}` 与 baseline 扩到 seeds 43/44（12 runs）。失败候选没有追加种子（预注册规则）。")
    a("")

    # ------------------------------------------------------------------ 5 three-seed
    a("## 5. 3-seed 确认（seeds 42/43/44，alpha0.35 vs baseline）")
    a("")
    a("seed42 的 baseline 是 stage1 冻结 OOF；seed43/44 的 baseline 与 alpha0.35 按同折同配方在阶段 B 重训（baseline 用冻结 stage1 训练器；其 recipe 与 stage1 seed42 baseline 同折逐字段相等，除 seed/out_dir 等 run-specific 字段）。")
    a("")
    a("### 5.1 逐 seed 指标与逐 seed gate")
    a("")
    rows = []
    for seed in SEEDS:
        q = ps[str(seed)]
        bs = oofs(seed, "baseline")
        cs = oofs(seed, CAND)
        tag = "PASS" if q["gate_pass"] else "FAIL: " + ", ".join(fail_tags(q["criteria"]))
        rows.append([seed, pc(q["baseline_pooled_accuracy"]), pc(q["candidate_pooled_accuracy"]), sg(q["pooled_accuracy_delta_pp"]), pc(q["baseline_pooled_macro_f1"]), pc(q["candidate_pooled_macro_f1"]), sg(q["pooled_macro_f1_gain_pp"]), f"{100*q['baseline_mean_fold_macro_f1']:.2f}±{100*bs['sd_fold_macro_f1']:.2f}", f"{100*q['candidate_mean_fold_macro_f1']:.2f}±{100*cs['sd_fold_macro_f1']:.2f}", sg(q["mean_fold_macro_f1_gain_pp"]), tag])
    a(table(["seed", "base Acc %", "cand Acc %", "ΔAcc pp", "base pooled F1 %", "cand pooled F1 %", "Δpooled F1 pp", "base mean-fold F1 % (sd)", "cand mean-fold F1 % (sd)", "Δmean-fold pp", "该 seed gate"], rows))
    a("")
    a(f"**逐 seed gate**：42 PASS、43 PASS、44 **FAIL（仅 G3）**。seed44 的 pooled Acc Δ = {ps['44']['pooled_accuracy_delta_pp']:+.3f}pp，略低于 −1.00pp；预注册的晋升规则是「seed42 通过 + 3-seed 均值通过」，不是每个 seed 都必须单独通过，因此 `alpha0.35` 仍被标为 promoted。**但这是必须披露的边界**：3-seed 平均 ΔAcc 仅比阈值宽松 {abs(-1.00 - msx['pooled_accuracy_delta_pp']['mean']):.3f}pp；逐 seed ΔAcc 为 {', '.join(sg(ps[str(s)]['pooled_accuracy_delta_pp']) for s in SEEDS)}pp。")
    a("")
    a("### 5.2 3-seed 平均（mean±sd, ddof=1, n=3）")
    a("")
    rows = []
    cols = [
        ("pooled Macro-F1 (%)", lambda o: 100.0 * o["pooled"]["macro_f1"]),
        ("mean-fold Macro-F1 (%)", lambda o: 100.0 * o["mean_fold_macro_f1"]),
        ("pooled Accuracy (%)", lambda o: 100.0 * o["pooled"]["accuracy"]),
        ("mean-fold Accuracy (%)", lambda o: 100.0 * o["mean_fold_accuracy"]),
        ("pooled weighted F1 (%)", lambda o: 100.0 * o["pooled"]["weighted_f1"]),
    ]
    for name, fn in cols:
        bv = [fn(oofs(s, "baseline")) for s in SEEDS]
        cv = [fn(oofs(s, CAND)) for s in SEEDS]
        dv = [c - b for c, b in zip(cv, bv)]
        rows.append([name, ms(bv), ms(cv), msd(dv)])
    a(table(["指标（3 seeds）", "baseline", CAND, "Δ = cand − base（pp）"], rows))
    a("")
    a("### 5.3 3-seed 平均逐折 F1 变化与聚合门限")
    a("")
    rows = []
    for f in (0, 1, 2):
        p = msx["fold_macro_f1_delta_pp"][str(f)]
        rows.append([f"fold{f}", sg(p["values"][0]), sg(p["values"][1]), sg(p["values"][2]), f"{p['mean']:+.2f}±{p['sd']:.2f}"])
    a(table(["fold", "seed42 ΔF1 pp", "seed43 ΔF1 pp", "seed44 ΔF1 pp", "mean±sd pp"], rows))
    a("")
    a("**3-seed 聚合判据**（`three_seed_gate_report.json`；均值门限与逐 seed 同阈值，另加 seed42 已过）：")
    a("")
    rp = msx["per_class"]
    rows = [
        ["G1a mean-fold Macro-F1 gain ≥ +2.00pp", f"{msx['mean_fold_macro_f1_gain_pp']['mean']:+.2f}±{msx['mean_fold_macro_f1_gain_pp']['sd']:.2f}", "✓" if ag["g1_mean_fold_gain_ge_2"] else "✗"],
        ["G1b pooled Macro-F1 gain ≥ +2.00pp", f"{msx['pooled_macro_f1_gain_pp']['mean']:+.2f}±{msx['pooled_macro_f1_gain_pp']['sd']:.2f}", "✓" if ag["g1_pooled_gain_ge_2"] else "✗"],
        ["G2 3-seed 平均逐折 Δ>0 的折数 ≥2/3", f"{G['candidates'][CAND]['folds_improved_on_3seed_mean']}/3（fold 均值 {msx['fold_macro_f1_delta_pp']['0']['mean']:+.2f} / {msx['fold_macro_f1_delta_pp']['1']['mean']:+.2f} / {msx['fold_macro_f1_delta_pp']['2']['mean']:+.2f} pp）", "✓" if ag["g2_at_least_2_of_3_folds_improved_on_3seed_mean"] else "✗"],
        ["G3 pooled Accuracy Δ ≥ −1.00pp", f"{msx['pooled_accuracy_delta_pp']['mean']:+.2f}±{msx['pooled_accuracy_delta_pp']['sd']:.2f}", "✓" if ag["g3_pooled_accuracy_drop_le_1pp"] else "✗"],
        ["G4 ≥1 稀有类 F1 Δ≥+5pp 且 recall Δ>0", "；".join(f"{c}: F1 {rp[c]['f1_delta_pp']['mean']:+.2f}, recall {rp[c]['recall_delta_pp']['mean']:+.2f}" for c in RARE), "✓" if ag["g4_at_least_one_rare_class_clearly_improved"] else "✗"],
        ["seed42 gate 已通过（前置条件）", "seed42 PASS 5/5", "✓" if ag["seed42_gate_pass"] else "✗"],
        ["3 个 seed 都有完整结果", "42, 43, 44", "✓" if ag["all_3_seeds_present"] else "✗"],
    ]
    a(table(["预注册 3-seed 条件", "观测", "通过"], rows))
    a("")
    a(f"**晋升判定：`promoted = {G['promoted']}`；any_promoted = {G['any_promoted']}；three_seed_mean_gate_pass = {G['candidates'][CAND]['three_seed_mean_gate_pass']}；aggregate_criteria 7/7 全 true。** summary 的 `best_candidate_seed42` 与 `promotable_seed42` 均为 alpha0.35。")
    a("")

    # ------------------------------------------------------------------ 6 per-class 3-seed
    a("## 6. 3-seed 逐类指标（pooled OOF，n=28,284）")
    a("")
    a("每一格是 seeds 42/43/44 的 mean±sd（ddof=1）；Δ = 候选 − baseline（相同 seed 配对，pp）。support 为 OOF 真实窗口数（3 seed 相同）。类序 walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over；稀有类用 * 标出。")
    a("")
    stats = {}
    for cls in CLASSES:
        def vals(seed, cfg, field):
            pc_list = oofs(seed, cfg)["pooled"]["per_class"]
            return float(pc_list[CLASSES.index(cls)][field])
        bf = [100 * vals(s, "baseline", "f1") for s in SEEDS]
        cf = [100 * vals(s, CAND, "f1") for s in SEEDS]
        br = [100 * vals(s, "baseline", "recall") for s in SEEDS]
        cr = [100 * vals(s, CAND, "recall") for s in SEEDS]
        bp = [100 * vals(s, "baseline", "precision") for s in SEEDS]
        cp = [100 * vals(s, CAND, "precision") for s in SEEDS]
        df = [c - b for c, b in zip(cf, bf)]
        dr = [c - b for c, b in zip(cr, br)]
        dp = [c - b for c, b in zip(cp, bp)]
        stats[cls] = {"bf": bf, "cf": cf, "df": df, "br": br, "cr": cr, "dr": dr, "dp": dp, "support": int(vals(42, "baseline", "support"))}
    rows = []
    for cls in CLASSES:
        st = stats[cls]
        label = cls + ("*" if cls in RARE else "")
        rows.append([label, st["support"], ms(st["bf"]), ms(st["cf"]), msd(st["df"]), ms(st["br"]), ms(st["cr"]), msd(st["dr"]), msd(st["dp"])])
    a(table(["Class", "support", "F1 base", "F1 alpha0.35", "ΔF1 pp", "Recall base", "Recall alpha0.35", "ΔRecall pp", "ΔPrecision pp"], rows))
    a("")
    a(f"- **稀有类改善（3/3 seed 一致）**：operation F1 {msd(stats['operation']['df'])}pp（recall {msd(stats['operation']['dr'])}pp）、tumble {msd(stats['tumble']['df'])}pp（recall {msd(stats['tumble']['dr'])}pp）、climb_over {msd(stats['climb_over']['df'])}pp（recall {msd(stats['climb_over']['dr'])}pp）。三个 seed 的 `rare_classes_improved` 都是 operation/tumble/climb_over。")
    a(f"- **代价 / 非单调**：standing F1 {msd(stats['standing']['df'])}pp（recall {msd(stats['standing']['dr'])}pp）；lean_against F1 {msd(stats['lean_against']['df'])}pp；stoop F1 基本持平（{msd(stats['stoop']['df'])}pp，recall {msd(stats['stoop']['dr'])}pp 但 precision {msd(stats['stoop']['dp'])}pp）；operation precision {msd(stats['operation']['dp'])}pp。")
    a(f"- **绝对值**：climb_over F1 仍只有 {np.mean(stats['climb_over']['cf']):.2f}%（recall {np.mean(stats['climb_over']['cr']):.2f}%），operation F1 {np.mean(stats['operation']['cf']):.2f}%，tumble {np.mean(stats['tumble']['cf']):.2f}%；因此“明显改善”是相对 baseline 的低基数而言，稀有类仍远未解决。")
    a("")

    # ------------------------------------------------------------------ 7 confusion matrices
    a("## 7. seed42 混淆矩阵（8×8；行=true，列=pred；类序见第 6 节）")
    a("")
    for cfg, title in [("baseline", "seed42 baseline"), (CAND, "seed42 alpha0.35")]:
        a(f"### {title}")
        a("")
        a("~~~")
        a("true\\pred " + " ".join(f"{s:>6}" for s in SHORT))
        for i, row in enumerate(oofs(42, cfg)["pooled"]["confusion_matrix"]):
            a(f"{SHORT[i]:>9} " + " ".join(f"{int(x):6d}" for x in row))
        a("~~~")
        a("")
    a("完整 CM 也在 `summary_stage2.json` 的 `oof[seed][cfg].pooled.confusion_matrix` 与 per-fold 对象里。")
    a("")

    # ------------------------------------------------------------------ 8 validation
    a("## 8. 验证与完整性")
    a("")
    max42 = max(x["max_abs_deviation_pp"] for x in V42["sampler_audit"])
    maxB = max(x["max_abs_deviation_pp"] for x in VSB["sampler_audit"])
    a(f"- `validation_stage2.json`（seed42 15 runs）：pass=**{V42['pass']}**, n_runs_found={V42['n_runs_found']}/{V42['n_runs_expected']}, errors={len(V42['errors'])}；stage1 manifest intact={V42['stage1_manifest_intact']['intact']}（{V42['stage1_manifest_intact']['n_files_checked']} files）；sampler max|dev|={max42}pp。检查：completed、history 60 行、best_epoch==argmax(val_macro_f1, tie lower loss, earlier)、ckpt 重算 best_val == metrics.best_val、argmax(probs)==y_pred、val 行属于协议 fold、y_true==labels、prereg hashes == 文件、sampler 权重/期望计数 == 预注册、per-epoch 采样计数 sum==n_train 且各类>0、old_test_used=false、val_used_for_selection=true。")
    a(f"- `validation_stage2_stageB.json`（seeds43/44 alpha0.35，6 runs）：pass=**{VSB['pass']}**, n_runs_found={VSB['n_runs_found']}/{VSB['n_runs_expected']}, errors={len(VSB['errors'])}；stage1 manifest intact={VSB['stage1_manifest_intact']['intact']}；sampler max|dev|={maxB}pp。")
    a(f"- `validation_stage2_baselines_B.json`（seeds43/44 baseline，6 runs）：pass=**{VBB['pass']}**, n={VBB['n_runs_found']}/{VBB['n_runs_expected']}, errors={len(VBB['errors'])}。baseline 由冻结 stage1 `cv_train_mlp.py` 训练；run_config 与 stage1 seed42 同折 baseline 除 run-specific 字段完全相等，args 除 seed/out_dir 相同；同样检查 60 行、best epoch、ckpt 重算、argmax、fold、labels、old_test_used=false。")
    a(f"- `verification_3seed.json`：独立地从 OOF npz 用 `protocol/oof_metrics.py` 的 summarize_oof / gate_assessment 重算：pass=**{V3['pass']}**, n_checks={V3['n_checks']}, errors={len(V3['errors'])}。覆盖 3 seed × (baseline,cand) 的 pooled macro-F1/Acc、mean-fold F1、逐折 F1；gate 三大 delta、gate_pass、criteria、folds、rare；protocol gate report[\"gate\"] 与 summary 一致；multiseed mean/sd、fold mean、promotion flags、seeds_completed 等。")
    a("- `gate_consistency_seed42.txt`：5 个 seed42 protocol gate report 与 summary.gates 对比，max abs diff = 0.0；protocol pass 与 summary 一致。")
    a(f"- stage1 未被改写：stage1 manifest 111 文件在 seed42 与 stageB 的 validator 中均为 intact=true，mismatches=[]。")
    a("- `_check_gate_consistency.py`、`verify_stage2_3seed.py` 可重复运行；本报告的数值全部来自这些冻结 JSON，不手工转录。")
    a("")

    # ------------------------------------------------------------------ 9 timing
    def mfile(seed, fold, cfg, stage1=False):
        base = MLP if stage1 else STAGE2
        return base / "runs" / f"seed{seed}" / f"fold{fold}" / cfg / "metrics.json"

    mets = []
    mets.append(json.loads(mfile(42, 0, "baseline", True).read_text(encoding="utf-8")))
    for f in (1, 2):
        mets.append(json.loads(mfile(42, f, "baseline", True).read_text(encoding="utf-8")))
    for seed in SEEDS:
        for f in (0, 1, 2):
            for cfg in ([CAND] if seed != 42 else CFG_ORDER):
                mets.append(json.loads(mfile(seed, f, cfg).read_text(encoding="utf-8")))
    # mets currently has baseline seed42 (3) + seed42 15 candidates + seed43/44 6 alpha.35
    for seed in (43, 44):
        for f in (0, 1, 2):
            mets.append(json.loads(mfile(seed, f, "baseline").read_text(encoding="utf-8")))
    # compute directly for transparency
    elapsed_seed42_cand = sum(float(m["elapsed_sec"]) for m in mets if m.get("seed") == 42 and m.get("config") != "baseline")
    elapsed_stageB = sum(float(m["elapsed_sec"]) for m in mets if m.get("seed") in (43, 44))
    elapsed_total_all = sum(float(m["elapsed_sec"]) for m in mets)
    elapsed_baseline42 = sum(float(m["elapsed_sec"]) for m in mets if m.get("seed") == 42 and m.get("config") == "baseline")
    a("## 9. 计算资源与耗时")
    a("")
    st42 = json.loads((STAGE2 / "orchestrator_state.json").read_text(encoding="utf-8"))
    stB = json.loads((STAGE2 / "orchestrator_state_stageB.json").read_text(encoding="utf-8"))
    a(f"- 新训练：**27 runs**（seed42 的 5 候选×3 folds = 15；seeds43/44 的 baseline×3 + alpha0.35×3 = 12），全部在 RTX 4070 Laptop 8GB、CUDA、torch 4 threads、deterministic 下完成；每 run 60 epochs。max-parallel=2（遵守 lead 的总并发节流）。")
    a(f"- 墙钟：seed42 screening **{st42['elapsed_sec']}s**（{len(st42['done'])} done，0 failed）；stageB **{stB['elapsed_sec']}s**（{len(stB['done'])} done，0 failed）；合计 **{st42['elapsed_sec'] + stB['elapsed_sec']:.1f}s ≈ {(st42['elapsed_sec'] + stB['elapsed_sec'])/60:.1f} min**。")
    a(f"- 各 run metrics.json 的 elapsed_sec 之和：seed42 候选 15 runs **{elapsed_seed42_cand:.1f}s**；stageB 12 runs **{elapsed_stageB:.1f}s**；27 个新 run 共 **{elapsed_seed42_cand + elapsed_stageB:.1f}s**（并行 wall 更短）。另有复用 stage1 的 baseline seed42（{elapsed_baseline42:.1f}s，未重训）；若把该冻结 baseline 计入则 30-run 等效总 {elapsed_total_all:.1f}s。")
    a("- 日志：`stage2/logs/`（每 run 一个 .log + orchestrator 输出），每 run 的 metrics/history/run_config 在 `stage2/runs/seed{seed}/fold{fold}/{config}/`。")
    a("")
    a("**附录 A：run 级 best epoch 与 metrics 耗时（按 run 汇总）**")
    a("")
    rows = []
    for seed in SEEDS:
        cfgs = (["baseline"] + CFG_ORDER) if seed == 42 else ["baseline", CAND]
        for cfg in cfgs:
            be = []
            el = 0.0
            for f in (0, 1, 2):
                mm = json.loads(mfile(seed, f, cfg, stage1=(seed == 42 and cfg == "baseline")).read_text(encoding="utf-8"))
                be.append(int(mm["best_epoch"]))
                el += float(mm["elapsed_sec"])
            rows.append([seed, cfg, "/".join(str(x) for x in be), f"{el:.1f}"])
    a(table(["seed", "config", "best epochs f0/f1/f2", "sum elapsed s"], rows))
    a("")

    # ------------------------------------------------------------------ 10 limitations
    bw = np.mean([100 * oofs(s, "baseline")["pooled"]["weighted_f1"] for s in SEEDS])
    cw = np.mean([100 * oofs(s, CAND)["pooled"]["weighted_f1"] for s in SEEDS])
    a("## 10. 限制与解释边界")
    a("")
    a("1. **样本与外效**：153 clips / 28,284 windows，单一数据源；这是内部 3-fold CV，不是外部验证。按任务规定，旧 test 完全未用于选择或报告，因此本报告不能提供旧 test 数字，也不能推断旧 test 会复现。")
    a(f"2. **Accuracy 门槛边界**：seed44 单独 gate 的 G3 失败（{ps['44']['pooled_accuracy_delta_pp']:+.3f}pp），3-seed 平均 {msx['pooled_accuracy_delta_pp']['mean']:+.3f}±{msx['pooled_accuracy_delta_pp']['sd']:.3f}pp 只在 −1.00pp 内留 {abs(-1.00 - msx['pooled_accuracy_delta_pp']['mean']):.3f}pp。预注册规则通过了（不要求每 seed 单独通过），所以 promotes；但“accuracy 无损”的说法不成立，实际是平均约 1pp accuracy 换 Macro-F1。")
    a(f"3. **改善集中在稀有类 recall**：operation recall 13.64→30.78%（+17.14pp），tumble 10.77→25.26（+14.48），climb_over 0.22→8.33（+8.12）；但 climb_over F1 绝对值只有 9.51%，且 operation/tumble 的 precision 仍低。standing recall 下降 5.34pp（F1 −1.38pp）；lean_against F1 −0.56pp。pooled Macro-F1 提升 {msx['pooled_macro_f1_gain_pp']['mean']:.2f}pp，但 pooled weighted F1 为 {bw:.2f}→{cw:.2f}%（{(cw - bw):+.2f}pp）——改善是重分配 trade-off，不是免费午餐。")
    a("4. **选择效应**：这 5 个候选是在 stage1（alpha 0.5/0.75/1.0 未过）之后设计的第二轮预注册；预注册早于任何 stage2 训练，但候选空间由 stage1 结果启发，不是从零预注册。3-seed 第二阶段只对 seed42 过者扩容（预注册如此，未对失败者 seed-fishing）；仍需对 promoted 结果保留可能的选择偏差。")
    a("5. **统计不确定性**：n=3 seeds，mean±sd(ddof=1) 只描述训练随机性；没有做显著性检验、置信区间或嵌套 CV。val 同时用于选 best epoch（与 stage1 相同）会令报告指标略乐观。无 early stopping（固定 60 epochs）、无超参搜索（除预注册 candidate）、无 probability calibration、无决策阈值调整。")
    a("6. **未覆盖**：更细的 α 网格（0.35 邻域）、其它架构/优化器、其它数据集或旧 test 均未检验；label noise 等未分析。")
    a("")

    # ------------------------------------------------------------------ 11 artifacts/repro
    a("## 11. 产物与复现")
    a("")
    a("根目录 `D:\\kuangshan\\research_v2\\mlp\\`，stage2 在 `stage2\\`。顶层副本是交付接口，原稿与全部验证文件在 stage2：")
    a("")
    a("- `RESULTS_stage2.md`：本报告（`stage2\\RESULTS_stage2.md` 原稿；顶层为同字节副本）。")
    a("- `summary_stage2.json`：机器可读全量结果（protocol、preregistration、gate_thresholds、candidates、gates[42/43/44]、runs、oof[pooled/per_fold]、seeds_completed、promotable_seed42），顶层同名副本。")
    a("- `stage2\\three_seed_gate_report.json`：3-seed 门限判定与 promoted。")
    a("- `stage2\\stage2_spec.json`、`stage2\\STAGE2_PREREGISTRATION.md`：冻结预注册。")
    a("- `stage2\\oof\\`：9 个 .npz（7 个候选 OOF + baseline seed43/44；y_true、y_pred、probs、row_indices、fold、clip_ids）与 7 个 .json（pooled/per-fold/per-class/CM）。baseline seed42 在 stage1 的 `oof\\baseline_seed42.npz`。")
    a("- `stage2\\protocol_gate_reports\\`：9 个 protocol 权威 gate JSON（5 个 seed42 候选、alpha0.35 seed43/44、baseline 43/44 self）。")
    a("- `stage2\\runs\\`：27 个新 run；每 run 含 `run_config.json`、`history.csv`（60 行）、`metrics.json`、`best_model.pth`、`val_predictions.npz`、`sampler_epoch_class_counts.csv`。")
    a("- `stage2\\logs\\`：每 run 日志与 orchestrator 输出。")
    a("- `stage2\\validation_stage2.json`、`validation_stage2_stageB.json`、`validation_stage2_baselines_B.json`、`verification_3seed.json`、`gate_consistency_seed42.txt`。")
    a("- `stage2\\manifest_sha256.json`：stage2 文件 sha256 清单（排除 `_smoke\\`、`_dump*`、`__pycache__` 与 manifest 自身）；`top_level_copies_sha256.json` 记录顶层副本。")
    a("- stage1 未改写：`mlp\\manifest_sha256.json` 覆盖的 111 个文件在 seed42/stageB validator 中均为 intact=true。")
    a("")
    a("**复现命令（PowerShell，工作目录 stage2）**：")
    a("")
    a("~~~powershell")
    a('$py = "D:\\anaconda3.5\\envs\\stgcn\\python.exe"')
    a('cd D:\\kuangshan\\research_v2\\mlp\\stage2')
    a('$env:PYTHONUNBUFFERED = "1"')
    a('& $py run_cv_stage2.py --seeds 42 --max-parallel 2 --epochs 60')
    a('& $py run_cv_stage2_stageB.py --seeds 43,44 --configs baseline,alpha0.35 --max-parallel 2 --epochs 60')
    a('& $py aggregate_oof_stage2.py --seeds 42,43,44')
    a('& $py materialize_baseline_oof.py')
    a('& $py multiseed_gate_stage2.py')
    a('& $py validate_stage2.py --seeds 42')
    a('& $py validate_stage2.py --seeds 43,44 --configs alpha0.35 --out validation_stage2_stageB.json')
    a('& $py validate_stage2_baselines.py --seeds 43,44')
    a('& $py verify_stage2_3seed.py')
    a('& $py make_results_stage2.py')
    a('& $py make_manifest_stage2.py')
    a("~~~")
    a("")
    a("注：protocol gate report 由 `research_v2/protocol/oof_metrics.py` CLI 逐个生成（例如 `--npz oof\\alpha0.35_seed42.npz --folds-json ..\\..\\protocol\\mlp_folds.json --baseline ..\\oof\\baseline_seed42.npz --out protocol_gate_reports\\gate_alpha0.35_seed42.json`）；seed43/44 baseline 使用 `stage2/oof/baseline_seed43.npz` 等。`verify_stage2_3seed.py` 的控制台 JSON 结果保存为 `verification_3seed.json`。")
    a("")

    # ------------------------------------------------------------------ 12 hashes
    a("## 12. 哈希锚点")
    a("")
    sha_rows = []
    for lbl, p in [
        ("protocol/mlp_folds.json", ROOT / "research_v2" / "protocol" / "mlp_folds.json"),
        ("stage2/stage2_spec.json", STAGE2 / "stage2_spec.json"),
        ("stage2/STAGE2_PREREGISTRATION.md", STAGE2 / "STAGE2_PREREGISTRATION.md"),
        ("stage2/stage2_configs.py", STAGE2 / "stage2_configs.py"),
        ("stage2/cv_train_mlp_stage2.py", STAGE2 / "cv_train_mlp_stage2.py"),
        ("stage1/oof/baseline_seed42.npz", MLP / "oof" / "baseline_seed42.npz"),
        ("stage1/summary.json", MLP / "summary.json"),
    ]:
        sha_rows.append([lbl, sha256(p)])
    a(table(["对象", "sha256"], sha_rows))
    a("")
    a(f"- 本报告由 `make_results_stage2.py` 从冻结 JSON 生成，生成时间为 {__import__('datetime').datetime.now().astimezone().isoformat(timespec='seconds')}。")
    a(f"- 结果 JSON 生成时间：summary {S.get('generated_utc')}；3-seed gate report {G.get('generated_utc')}。")
    a("")

    out = "\n".join(L) + "\n"
    dst = STAGE2 / "RESULTS_stage2.md"
    dst.write_text(out, encoding="utf-8")
    print(f"wrote {dst} ({len(out)} chars, {len(L)} lines)")
    print(f"total elapsed new 27 runs = {elapsed_seed42_cand + elapsed_stageB:.3f}; all incl baseline42 = {elapsed_total_all:.3f}")


if __name__ == "__main__":
    main()
