# 矿山行为识别 v2 整改最终报告

生成日期：2026-12-24（UTC 跨日）；工作区：D:/kuangshan。

## 0. 结论先行

- MLP：唯一通过预注册三折 CV 门限的候选是 alpha0.35。仅训练折按 n_c^-0.35 提升稀有类采样（有放回，每 epoch 抽 n_train 个）。三 seed 平均相对 baseline：mean-fold MacroF1 +2.70pp、pooled MacroF1 +3.67pp、pooled Acc -0.96pp。operation / tumble / climb_over 三类 F1 均提升约 9–11pp，但绝对 F1 分别只有约 31% / 24% / 10%，只能算改善，不能算解决。

- ST-GCN 最终决定（用户复核后）：按原预注册门限，v2 没有任何新候选通过（D97 等在稀有类 G5 失败）。用户随后明确选择“综合指标优先、稀有类暂不作为本轮硬门限”，因此改为采用 D97 三 seed AUG 新候选：Accuracy 65.39%、pooled MacroF1 39.57%、mean-fold MacroF1 39.52%，相对 D97 baseline 分别 +4.53 / +4.68 / +4.76pp。这是**用户复核后的优先级调整，不是通过原 G5**。共 9 个三 seed×三折 fold best 权重见 3.5 节；此前 AUG all97 seed44 权重保留为历史备选。

- 后处理/TTA：没有通过 fold-nested 的稳定候选，水平翻转 TTA 有害。不把融合、阈值或 TTA 叠加到最终结果。

- 本报告所有 v2 模型选择均不使用旧 test；主要证据是 clip-grouped OOF。没有新增外部数据。所有数字仍是课程/实验模型表现，不是可直接用于井下安全告警的生产系统。

## 1. 协议与多智能体工作流

工作流规范：`research_v2/WORKFLOW.md`；协议：`research_v2/PROTOCOL.md`。

- 153 个 clip 分组，每折 51 个 clip；MLP 每折约 18–20k 训练实例、8.3–10.1k 验证实例；同一 clip 的不同实例/帧只出现在一个 fold。STGCN 的 97 个共用 clip 与 MLP 的 clip 折号一致。
- 每折只在训练折 valid 点上重拟合 z-score；验证折不改分布。旧 stgcn_dslmf_v2 的全局标准化没有用于 v2 CV 的每折训练。
- 门限：mean-fold MacroF1 增益 >= +2pp、pooled MacroF1 增益 >= +2pp、至少 2/3 折改善、pooled Acc 下降 <= 1pp、至少一个稀有类 F1 +5pp 且 recall 上升。seed42 通过后才扩 43/44，最终按三 seed 平均再次过门。
- 角色分派：protocol（v2-protocol）、误差审计（v2-audit）、STGCN（v2-stgcn）、MLP（v2-mlp）、数据回补（v2-data）、后处理（v2-protocol 后续）及 lead 的最终验证/汇总。写目录互斥，文件/摘要/哈希各自落盘。
- lead 在 v2-stgcn 工作线程被停止后，依据已完成的评测文件补写了 sampling 汇总、报告和 33 项验证（0 失败），见 `research_v2/stgcn/dense_d97_sampling/lead_verification_sampling.json`。未重新启动该实验。

## 2. 数据与误差审计（只读结论）

- 清洗后的可用输入：24704 个 JSON、28284 个实例、153 个 clip。剔除 4 个 no_valid_bbox 文件和坏标签的 p61-1292。
- 关键点置信度（合法值）总体均值约 0.42；>=0.3 约 68%，>=0.5 约 36%。valid_mask 只保证有限/图内/置信度在 [0,1]，不等于定位精度；没有人工关键点真值，不能报 PCK/OKS。
- 旧 test 已在前序实验使用多次，v2 起冻结为仅历史诊断，不参与任何配置、阈值、种子或融合的选择。
- 误差审计（`research_v2/error_audit/audit_report.md`）：STGCN seed42 OOF 错 758/1936；lean_against 与 standing 互混 234 例（30.9%），前 7 对大类边界错误共 541/758=71.4%。
- 误差集中在少数 clip：top5 clip 占全部错误 46.57%，top10 占 61.61%；154/506 个 track 全错（291 窗，占错误 38.39%）。STGCN 校准差（ECE约0.141，置信度>=0.9 的 554 窗仍有 20.45% 错误）；MLP 旧 test seed43 ECE约0.028，但两模型样本单位/划分不同，不能横比。
- 上述只是误差诊断，不是人工标注真值；不能把“不一致”直接称为错标。

## 3. ST-GCN v2 结果

### 3.1 第一阶段：97 clip / 1936 窗，全局稀有类采样

- seed42 screen：baseline pooled Acc 60.85%、pooled MacroF1 37.61%、mean-fold MacroF1 37.85%。
- alpha=0.50：58.37% / 37.21% / 37.95%；alpha=0.75：57.39% / 38.36% / 38.04%；alpha=1.00：54.24% / 35.62% / 36.34%（依次 Acc / pooled F1 / mean-fold F1）。三档均未过预注册门限，不扩种子。

### 3.2 D97 三 seed 实验：同 97 clip 的全部 dense 起始窗（不是新独立数据）

- D97 = 同一 97 clip 的所有合法起始窗：7195 窗，三折 2411/2313/2471，约为原 1936 窗的 3.72 倍。只是重叠更多，不是更大独立样本量。
- D97 full 的 3 个 seed（42/43/44）均值相对 D97 baseline：Acc +4.53pp、pooled F1 +4.68pp、mean-fold F1 +4.76pp，3/3 折改善；但三 seed 门限仍失败（G5 稀有类）。operation 平均 ΔF1 +1.76pp，tumble -7.43pp，climb_over -3.34pp；seed42 的 tumble 提升没有在 43/44 复现。
- C0 子集上：Δmean-fold +2.16pp、Δpooled F1 +2.61pp、ΔAcc +3.72pp；同样未过稀有类门限。**D97 的 promoted=false，未通过。**

| D97 3seed 均值 | baseline | AUG candidate | Δ |
|---|---:|---:|---:|
| Accuracy | 60.86% | 65.39% | +4.53pp |
| pooled MacroF1 | 34.88% | 39.57% | +4.68pp |

- 详见 `research_v2/stgcn/RESULTS_DENSE.md`。

### 3.3 D97 上的两个稀有类采样 screen（seed42；均 FAIL，不扩种子）

| 候选 | D97 mean-fold F1 | pooled F1 | pooled Acc | 改善折 | 结果 |
|---|---:|---:|---:|---:|---|
| A: 全局 alpha0.35 | 39.40% (+5.55pp) | 38.38% (+4.44pp) | 65.27% (+4.84pp) | 3/3 | 缺 G5 |
| B: targeted-three x2 | 38.93% (+5.08pp) | 39.93% (+5.98pp) | 65.46% (+5.03pp) | 3/3 | 缺 G5 |

- A 在 C0 子集 pooled F1 只 +1.57pp，同时缺 G2 的 +2pp 和 G5；B 在 C0 子集通过 4 项但 G5 仍未过。
- A 的 D97 rare F1：operation 1.05%、tumble 10.46%、climb_over 6.15%；B 为 2.02% / 24.93% / 8.22%。没有达到任一稀有类 +5pp 且 recall 上升。
- 报告：`research_v2/stgcn/dense_d97_sampling/RESULTS_SAMPLING.md`；lead 验证 33/33 通过。

### 3.4 原预注册协议下的保留项（历史）

- 按原预注册的五项门限，v2 没有通过全部门限的新模型，所以我们当时保留旧 AUG all97 seed44。旧 AUG vs NB0：pooled MacroF1 +1.54pp、Acc +2.88pp（三 seed CV）；三 seed CV pooled Acc 61.36%±1.47pp、MacroF1 37.98%±1.29pp。
- 旧权重副本：`research_v2/final/deliverables/stgcn_AUG_all97_seed44_epoch24_last.pth`，sha256 9d3a166db95b728a92de0cf9d292fa0378978fb8bc14de16a67bf058ca6ee5e6。用户复核后它是历史备选，不再是最终推荐。
- 不得把 D97 三 seed 的 39.57% 说成相对旧推荐的独立泛化提升。D97 结果仍是同一数据的 CV，窗口高度重叠，没有新独立 test。

### 3.5 用户复核后的最终选择：D97 三 seed AUG（原 G5 仍未过）

用户在 2026-12-24 复核后明确接受“综合指标优先、稀有类暂不考虑本轮硬门限”，并选择 D97 三 seed AUG 作为新的 STGCN 候选。该决定改变了验收优先级，**不改变原预注册实验的门限结果（promoted=false，G5 稀有类未过）**。

| D97 三 seed 均值 | 原 D97 baseline | D97 AUG | 变化 |
|---|---:|---:|---:|
| Accuracy | 60.86% | 65.39% | +4.53pp |
| pooled MacroF1 | 34.88% | 39.57% | +4.68pp |
| mean-fold MacroF1 | 34.76% | 39.52% | +4.76pp |

- 回到原 C0 的 1936 窗子集评估：Accuracy 61.36%→65.08%，pooled MacroF1 37.98%→40.59%，mean-fold MacroF1 约 37.97%→40.14%；相对此前 AUG 的三个变化为 +3.72 / +2.61 / +2.16pp。
- 原预注册的稀有类门限仍失败：operation 平均 ΔF1 +1.76pp、tumble −7.43pp、climb_over −3.34pp。所以报告只能说‘用户按综合优先级选择的候选’，不能说它通过了原门限。
- 新增最终交付：`research_v2/final/deliverables/stgcn_D97_seed{42,43,44}_fold{0,1,2}_best.pth`，共 9 个 fold best checkpoint。它们是从 dense_d97 运行原样复制的三 seed×三折模型；每折的 best epoch 与验证 MacroF1 见选择记录。
- 这批是 **fold-specific CV checkpoint**，不是单个全量 refit 模型。不能用某个 fold checkpoint 冒充全量/独立 test 模型；OOF 评估时每个 checkpoint 只能用于它没见过的验证折。本轮没有做 D97 全量 refit，若要部署一个单模型需另行 fixed-protocol refit。
- 选择与哈希记录：`research_v2/final/stgcn_D97_priority_selection.json`。

## 4. MLP v2 结果

### 4.1 候选筛选

- 第一阶段 seed42：baseline pooled MacroF1 39.68%、Acc 58.89%；alpha=0.50 pooled F1 42.55% 但 Acc 56.43%（下降 2.46pp，Acc 门失败）；alpha=0.75、1.00 也未过。
- 第二阶段 seed42：alpha=0.25 mean-fold 增益 +1.88pp 未过；alpha=0.35 通过。targeted-three ×2/×4、targeted-four 等未通过，不扩展。仅 alpha=0.35 进入 seeds43/44。
- 最终 promoted=alpha0.35：沿用 M0（56维->128->64->8），不加类别权重、不加 label smoothing；只改训练折采样。三 seed 均值±样本SD：

| 指标 | baseline 3seed | alpha0.35 3seed | 差值 |
|---|---:|---:|---:|
| mean-fold MacroF1 | 39.46% ± 0.24pp | 42.16% ± 0.43pp | +2.70 ± 0.19pp |
| pooled MacroF1 | 39.24% ± 0.41pp | 42.90% ± 0.13pp | +3.67 ± 0.29pp |
| pooled Accuracy | 58.66% ± 0.20pp | 57.69% ± 0.24pp | -0.96 ± 0.09pp |

- 三折 mean MacroF1 增益分别为 fold0 +3.31pp、fold1 +1.41pp、fold2 +3.38pp（seed 均值），3/3 折同类提升。
- 披露：seed42/43 各自 gate 通过；seed44 仅 pooled Accuracy 下降 1.0642pp，超过 1pp 上限。预注册的三 seed 平均门限（seed42 过 + 3seed均值过）仍为 true，故晋升；这一项必须保留。

| 稀有类 pooled F1（3seed 均值） | baseline | alpha0.35 | ΔF1 | recall 变化 |
|---|---:|---:|---:|---:|
| operation | 19.72% | 30.69% | +10.97pp | +17.14pp |
| tumble | 13.91% | 24.46% | +10.55pp | +14.48pp |
| climb_over | 0.41% | 9.51% | +9.10pp | +8.12pp |

- 多数类 F1 有小幅下降：standing -1.38pp、lean_against -0.56pp；stoop +0.02pp、walking +0.49pp、sitting +0.13pp。稀有类绝对 F1 仍低，不能宣称已解决。
- 详见 `research_v2/mlp/RESULTS_stage2.md` 和 `three_seed_gate_report.json`。

### 4.2 全量 refit 与诊断

- 用全部 153 clip / 28284 实例重训 alpha0.35；每 seed 固定轮数来自该 seed 三折 best epoch 均值的四舍五入（seed42=50、43=50、44=43），保存最后 epoch（不是验证最优）；全量标准化只在全部 valid 点重算。
- 三 seed 全量模型 in-sample 指标：MacroF1 65.11%±1.13pp、Acc 69.70%±0.51pp。这只是拟合诊断，不是泛化/验证/test 成绩；唯一泛化证据仍是三折 OOF。
- 全量 refit 验证 252/252 通过，checkpoint 可重载、logits/probs 一致；报告 `research_v2/mlp/refit_alpha035/REFIT_ALPHA035.md`。
- 三个最终权重副本在 `research_v2/final/deliverables/mlp_alpha035_refit_seed{42,43,44}_final.pth`。三 seed OOF pooled MacroF1 分别约 43.05% / 42.84% / 42.82%，差异很小，不拿单个 seed 排名代替均值。

## 5. 后处理、TTA 与数据回补

- MLP baseline+alpha0.50 概率融合在 seed42 同 OOF 上可以选到过门点，但 fold-nested 规则选权重后 pooled Acc 差 0.0041pp 未过门；ST-GCN baseline+alpha0.50 的融合在 fold-nested 后 pooled F1 +1.843pp，差 0.157pp 未过门。不能用事后挑阈值/权重说成泛化。
- 水平翻转 TTA 的 fold0 probe：baseline MacroF1 39.41->36.57%，alpha0.35 43.33->41.91%；operation 降 15.32/10.28pp，明显有害。
- 结论：`promotion_ready=false`，见 `research_v2/postprocess/REPORT.md`。
- 数据回补：D97 全部合法起始窗 7195 窗/97 clip，三折 2411/2313/2471；另有 gap_pad_missing1 的 8546 窗候选未训练；6 个被 stride 漏掉的 clip 只可找回 10 窗。33 个短轨 clip 无法形成 T8 窗。详见 `research_v2/data_recovery/report.md`。

## 6. 验收与局限

- MLP alpha0.35 达到预注册门限并标记 promoted；稀有类绝对 F1 仍低，不能直接作井下安全告警依据。
- STGCN 未通过 v2 门限；最终权重仍是此前 AUG seed44。v2 主要证明全局 alpha 过采样、简单 dense 加密和两种 rare targeted 采样都不足以稳定过关。
- MLP 与 STGCN 不能直接排名：MLP 以单帧实例评估（28284 实例），STGCN 以 T8 时序窗评估（1936 窗），类 support、折单位、样本不同。
- 没有人工关键点真值，也没有新增独立 test。经多轮 CV 选择后，OOF 数字仍带选择偏差；全量重训数字只能作拟合诊断。
- 系统集成尚未做：人体检测器、RTMPose 推理封装、在线 track 与 T8 窗、视频推理、危险分、API/CLI、前端。此前已完成的是两模型及数据的训练/评估，不是完整可运行系统。

## 7. 主要文件和复现入口

- `research_v2/final/final_summary.json`：结构化最终摘要、核心数字与交付文件 sha256。
- `research_v2/stgcn/RESULTS.md` / `RESULTS_DENSE.md` / `dense_d97_sampling/RESULTS_SAMPLING.md`：STGCN v2 报告。
- `research_v2/mlp/RESULTS.md` / `RESULTS_stage2.md` / `refit_alpha035/REFIT_ALPHA035.md`：MLP 报告。
- `research_v2/protocol/PROTOCOL.md`、`mlp_folds.json`、`verification_summary.json`：折与门限协议。
- `research_v2/error_audit/audit_report.md`、`research_v2/postprocess/REPORT.md`、`research_v2/data_recovery/report.md`：审计、后处理、数据回补。
- `research_v2/final/deliverables/`：D97 三 seed×三折 9 个 fold best 权重（用户复核后的最终 STGCN 选择）+ 3 个 MLP alpha0.35 refit 权重 + 旧 STGCN AUG all97 seed44 历史备选。
- `research_v2/final/stgcn_D97_priority_selection.json`：用户优先级调整后的 D97 选择、各 checkpoint 的 best epoch/验证 F1/sha256 与使用限制。
- `research_v2/final/final_artifact_manifest.json`：最终目录全部文件字节数与 sha256（不含清单自身）。