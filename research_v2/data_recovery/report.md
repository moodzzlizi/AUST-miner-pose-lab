# v2 数据回补候选分析报告（task-15 / v2-data）

- 生成时间：2026-12-24（Asia/Shanghai）；owner：v2-data；任务：task-15。
- 范围：**只分析、给候选与可复现视图；未训练任何模型**；只写 research_v2/data_recovery/；原始数据、旧 run、其他 agent 目录均未修改。
- 一句话结论：先测 **D97 = dense_allstart 的 fold>=0 部分（7195 窗 / 97 clip / 3.72×）**；其次 **AP1-97（8546 窗 / 97 clip / 4.41×，追加 gap pad）**；gap-observation 压缩时间轴、mixed-label 改标签规则、多缺口 pad 均不作为主对照。tracking 参数扫描显示结论对 IoU/ambiguity 稳健。

## 1. 决策摘要

### 1.1 推荐实验阶梯（主对照一律限制在 97-clip 宇宙 + 原 cv_folds 三折）

| 级别 | 视图与筛选 | 窗数 | clip数 | 相对 C0 | 说明 |
|---|---|---:|---:|---:|---|
| T0 | C0 原 v2 strict/stride4 | 1936 | 97 | 1.00× | 冻结基线，同折同 seed |
| **T1 主推** | `dense_allstart` 且 `fold>=0`（D97） | 7195 | 97 | **3.72×** | 只改窗采样密度；同轨同标签同时间口径，改动最纯，先跑这个 |
| **T2 次推** | `dense_allstart_plus_gap_pad_missing1` 且 `fold>=0`（AP1-97） | 8546 | 97 | **4.41×** | T1 之上加 1351 个 pad 窗（519 内部 gap + 832 边界 pad）；建议用 mask-aware 配置（C1/C2） |
| T3 备选 | PKG_AP12 的 97-clip 部分（统计数，未单独物化） | 9726 | 97 | 5.02× | 只在 T2 有正信号后再做 |
| 可选细分 | D97 + 仅内部 gap pad（`n_observed_gaps==1`，≤519 窗） | 7714 | 97 | 3.98× | 不想用“边界补零”时的保守版 |
| 扩展（非主对照） | `dense_allstart` 全部（含 6 个新 clip） | 7205 | 103 | 3.72× | 用 protocol 153-clip fold；新 6 clip 全在 fold0，须与 97-clip 结果分开报 |

- D97 不是单独目录：对 candidate_windows/dense_allstart/ 的 fold.npy（或 metadata 的 fold）取 fold>=0 即得；这 7195 窗正好是 97 个有 cv fold 的 clip。
- AP1-97 同理：对 candidate_windows/dense_allstart_plus_gap_pad_missing1/ 取 fold>=0。
- 103-clip 扩展：cv_folds.json 只有 97 clip；research_v2/protocol/mlp_folds.json 的 clip_to_fold 对 97 个 STGCN clip 对齐 97/97，并把 6 个新 clip（p113,p167,p220,p67,p83,p9）全部划到 fold0。若用 103-clip 宇宙，请用 protocol fold：fold0 的 val 窗 = 2411+10 = 2421，fold1=2313、fold2=2471；三种子仍可 OOF。

### 1.2 不推荐 / 只做诊断的候选

| 候选 | 为什么不作为主对照（数字见 §4–§5） |
|---|---|
| G1 gap_obs（及 G2–G4） | 不补缺帧而是把 8 个“观测帧”压进一个窗：G1 中 1292/2902 窗 max gap>8、最大 gap 377 帧（2342/2902 的 max gap>2）。速度/时序语义改变，不能与 strict 结果直接比。G2（max gap≤2）560 窗只多 3 clip，可作鲁棒性小实验。 |
| M1 center label | 改标签规则；1253/5035 窗 center 标签≠多数标签；tumble clip 覆盖从 3 掉到 1。 |
| M2/M3/M4/M5/M6 mixed | 同样改标签规则；**全部 tumble clip 覆盖 = 0**；M6 还有 322/2568 窗多数平局（按 Counter 出现顺序取值，任意）。M3（maj≥6）是 mixed 里相对最干净的，如一定要试只做它。 |
| P3 all-gap pad | 10825 窗，含缺 7 帧只剩 1 帧的窗（2015 窗）；大量合成零槽，不推荐。P2 也偏激进。 |
| A1 里的 6 个新 clip（10 窗）/ A4 | 太小，不能单独当增益证据；只能作为 103-clip 扩展的附带。 |
| 重新调 tracking 阈值 | sensitivity 只让 all-start 窗数在 7205–7234 间波动（§7），不改变结论；不做。 |

### 1.3 需要 lead / 下游确认的事项（不阻塞本报告）

1. **主对照宇宙**：建议 97-clip（D97 / AP1-97）与冻结基线严格同折同 clip；103-clip 只作扩展并换 protocol fold 单列，不能直接拿 103-clip 的 Macro-F1 对比 97-clip 的 37.98。
2. **训练**：本报告不训练。请 v2-stgcn 保持原 STGCN AUG 配置，只换数据视图，seed 42 三折；过 WORKFLOW 门限（Macro-F1 +≥2pp、≥2/3 折同向、Acc 降≤1pp、至少一稀有类明显改善）再 3 seed。
3. **PAD 窗与架构**：pad 槽 4 通道全 0（含 valid_mask=0）；B0 不门控时这会被当作“均值附近姿态”读入。若模型不用 mask（B0），建议只做 T1；T2 用 mask-aware 的 C1/C2 配置。
4. **公平比较口径**：见 §6：同折、同 clip 宇宙、同度量实现、clip-level 重采样；旧 test 一律不用于选择。

## 2. 只读输入与基线口径

| 输入 | 关键事实 |
|---|---|
| D:\kuangshan\stgcn_work\track_inventory_v2.jsonl | 1908 tracks / 153 clips；字段 track_id, clip_id, frames, labels, valid_ratio, mean_conf |
| D:\kuangshan\data\stgcn_dslmf_v2\windows_metadata.jsonl | 1936 窗 / 97 clip；split: train 1380 窗/67 clip，val 267/15，test 289/15（旧 test 不用于选择） |
| D:\kuangshan\stgcn_work\tuning_v3\cv_folds.json | 97 clip；fold0 33 clip / 650 val 窗，fold1 32 / 639，fold2 32 / 647 |
| D:\kuangshan\rtmpose_skeleton\rtmpose_skeleton\{train,val}\*.json | 24709 文件 / 153 clips |
| D:\kuangshan\data\stgcn_dslmf_v2\dataset_meta.json | T=8, V=14, M=1, shape (4,8,14,1)，channel [x_std,y_std,confidence,valid_mask]；iou 0.30 / amb 0.05；train 统计 mean_x=0.0024687598925083876, std_x=0.18014074862003326, mean_y=-0.10823754966259003, std_y=0.4708835184574127 |
| D:\kuangshan\stgcn_work\prepare_data.py + prepare_summary_v2.json | 窗生成规则：for start in range(0, L-T+1, 4)；要求 gaps==1 且 8 帧标签全同、valid_ratio>0 |

原 v2 未被修改的验证：verify_recovery.py 重新读原 windows_metadata / *_data.npy 并逐窗比较，**1936/1936 与 dense 视图对应窗逐位相等**，6 个原 v2 文件 sha256 与构建前 manifest 一致（all_ok=true）。

## 3. 损失在哪：97 clip / 1936 窗 之外是什么

原始 153 clips → 97 个有基线窗，**56 个无窗**；分类如下（recovery_stats.json → loss_accounting）：

| 无窗原因 | clips | clip 列表 | T=8 下能否回补 |
|---|---:|---|---|
| short_track_only | 33 | p1,p7,p16,p17,p23,p25,p37,p39,p40,p41,p44,p45,p46,p49,p50,p51,p56,p57,p65,p73,p74,p81,p103,p108,p114,p126,p155,p156,p170,p173,p185,p207,zt4 | **不能**：最长轨 <8，除非改 T |
| missed_by_stride_alignment | 6 | p113,p167,p220,p67,p83,p9 | **能**：dense all-start 全部找回（共 10 窗） |
| gap_only | 5 | p34,p38,p43,p52,p99 | 需 gap 策略（P*/G*） |
| mixed_only | 6 | p153,p164,p190,p191,p35,p59 | 需 mixed 策略（M*） |
| gap_and_mixed | 4 | p10,p100,p123,p21 | 需两种策略 |
| gap_and_mixed_same_window | 2 | p33,p80 | 需两种策略 |
| **合计** | **56** | | **23 个“有≥8帧轨但被规则挡住”；33 个短轨不可回补** |

补充量化：

- 轨级：总共 1908 条 track；L<8 有 1050 条（55.0%）；L>=8 有 858 条。858 条中 506 条贡献基线窗；dense 后 568 条；gap_obs 363 条；gap_pad1 387 条。
- 窗级：基线 slice 尝试 5166 = 1936 接受 + 1876 gap 拒绝 + 1354 mixed 拒绝（zero-valid 拒绝 0）。
- 帧级：track frames 共 28284；被基线窗覆盖 10900（38.54%）；dense 窗覆盖 13855（48.99%）。只看 L>=8 的 25349 帧：43.0% → 54.7%。
- 56 个无窗 clip 只靠 dense 找回 6 个（missed_by_stride 全部），且它们只产 10 窗（1 walk / 3 sit / 5 stand / 1 lean）。23 个可回补 clip 里，gap/mixed 的 17 个要 P/M 策略才能覆盖。

**结论**：baseline 的主要损失不是 stride 相位（只涉及 6 个 clip；dense 的 5269 个新增窗里仅 10 窗属新 clip），而是 (a) 短轨不可回补 33 clip；(b) 长轨中的 gap（自然缺口）和 mixed（行为切换）被 strict v2 规则拒绝。dense 的价值是**同一 97 clip 的窗数 ×3.72（稀有类窗数 ×3.3–3.7）**，不是扩展 clip 宇宙。

## 4. 候选矩阵（全部 24 个候选；数字来自 recovery_stats.json）

类别顺序：walking / sitting / standing / operation / stoop / lean_against / tumble / climb_over。稀有类 clip 覆盖列 = operation / stoop / tumble / climb_over 四类的 clip 数。×C0 = windows / 1936。

### 4.1 单候选

| ID | 规则 | 窗 | clip | new clip | ×C0 | 8 类窗数 | 稀有类 clip 覆盖 |
|---|---|---:|---:|---:|---:|---|---|
| C0 | baseline strict stride4 | 1936 | 97 | 0 | 1.00 | 212/374/896/34/61/296/52/11 | 5/17/3/5 |
| A1 | dense all-start strict | 7205 | 103 | 6 | 3.72 | 731/1366/3462/122/207/1091/190/36 | 5/17/3/5 |
| A2 | dense 新相位 only | 5269 | 100 | 6 | 2.72 | 519/992/2566/88/146/795/138/25 | 5/17/3/3 |
| A3 | dense 新相位, 仅原 97 clip | 5259 | 94 | 0 | 2.72 | 518/989/2561/88/146/794/138/25 | 5/17/3/3 |
| A4 | dense 新相位, 仅新 clip | 10 | 6 | 6 | 0.01 | 1/3/5/0/0/1/0/0 | 0/0/0/0 |
| G1 | gap_obs 全部 (仅 gap 窗) | 2902 | 98 | 13 | 1.50 | 314/698/1165/20/90/567/33/15 | 2/12/2/3 |
| G2 | gap_obs max_gap<=2 | 560 | 48 | 3 | 0.29 | 63/82/291/8/28/77/8/3 | 2/5/2/1 |
| G3 | gap_obs max_gap<=3 | 841 | 63 | 5 | 0.43 | 93/135/426/14/39/110/15/9 | 2/5/2/2 |
| G4 | gap_obs 单 gap | 2065 | 91 | 9 | 1.07 | 257/415/885/10/59/394/30/15 | 1/10/2/3 |
| P1 | gap_pad 缺 1 槽 (实际7帧) | 1376 | 94 | 11 | 0.71 | 180/223/610/17/67/256/16/7 | 3/16/2/3 |
| P2 | gap_pad 缺 1–2 槽 | 2600 | 98 | 13 | 1.34 | 327/464/1109/38/112/505/28/17 | 3/20/2/3 |
| P3 | gap_pad 全部 (缺 1–7 槽) | 10825 | 105 | 19 | 5.59 | 1713/2082/3922/157/573/2275/60/43 | 5/32/3/9 |
| M1 | mixed 中心帧标签 | 5035 | 92 | 15 | 2.60 | 1283/160/2049/113/445/948/2/35 | 5/38/1/9 |
| M2 | mixed 多数 >=7 | 1218 | 86 | 10 | 0.63 | 235/54/573/33/73/243/0/7 | 5/19/0/4 |
| M3 | mixed 多数 >=6 | 2493 | 89 | 12 | 1.29 | 506/98/1173/56/167/477/0/16 | 5/24/0/5 |
| M4 | mixed 多数 >=5 | 3865 | 91 | 14 | 2.00 | 870/130/1712/90/282/755/0/26 | 5/25/0/7 |
| M5 | mixed 中心==多数 | 3782 | 91 | 14 | 1.95 | 858/138/1606/90/299/762/0/29 | 5/29/0/7 |
| M6 | mixed 两段式 (<=1 次切换) | 2568 | 88 | 12 | 1.33 | 551/83/1158/78/182/494/0/22 | 5/23/0/5 |

### 4.2 组合包（并集去重，标签一致）

| 包 | 组成 | 窗 | clip | new | ×C0 | 8 类窗数 | 稀有类 clip 覆盖 |
|---|---|---:|---:|---:|---:|---|---|
| PKG_A | dense | 7205 | 103 | 6 | 3.72 | 731/1366/3462/122/207/1091/190/36 | 5/17/3/5 |
| PKG_AG2 | dense + gap_obs(maxgap≤2) | 7765 | 104 | 7 | 4.01 | 794/1448/3753/130/235/1168/198/39 | 6/18/3/5 |
| **PKG_AP1** | dense + gap_pad1 | 8581 | 110 | 13 | 4.43 | 911/1589/4072/139/274/1347/206/43 | 6/20/3/6 |
| PKG_AP12 | dense + gap_pad1–2 | 9805 | 111 | 14 | 5.06 | 1058/1830/4571/160/319/1596/218/53 | 6/23/3/6 |
| PKG_AP1M6 | dense + pad1 + mixed maj≥6 | 11074 | 115 | 18 | 5.72 | 1417/1687/5245/195/441/1824/206/59 | 6/27/3/8 |
| PKG_AM6 | dense + mixed maj≥6 | 9698 | 111 | 14 | 5.01 | 1237/1464/4635/178/374/1568/190/52 | 5/26/3/8 |

（完整机器可读矩阵在 recovery_stats.json → candidate_summary，含每个候选的 new_clip 列表与 windows_in_baseline_97clips。）

### 4.3 同 97-clip 宇宙的主对照数字（建议直接用这组）

| 子集 | 筛选 | 窗 | clip | 8 类窗数 | 8 类 clip 覆盖 | ×C0 |
|---|---|---:|---:|---|---|---:|
| C0 | 原 v2 | 1936 | 97 | 212/374/896/34/61/296/52/11 | 49/29/60/5/17/44/3/5 | 1.00 |
| **D97** | dense, fold>=0 | 7195 | 97 | 730/1363/3457/122/207/1090/190/36 | 54/31/66/5/17/47/3/5 | 3.72 |
| P1-97 | pad1, fold>=0 | 1351 | 83 | 178/221/593/17/67/252/16/7 | 41/30/58/3/16/36/2/3 | 0.70 |
| **AP1-97** | combined, fold>=0 | 8546 | 97 | 908/1584/4050/139/274/1342/206/43 | 59/33/68/6/20/49/3/6 | 4.41 |
| 可选 D97+gap_int | D97 + pad1 里 n_observed_gaps==1 的 519 窗 | 7714 | 97 | 798/1434/3710/129/234/1171/199/39 | 57/32/67/6/18/48/3/5 | 3.98 |

D97 相对 C0 的 clip 覆盖增量：walking +5、sitting +2、standing +6、lean_against +3；四类稀有类 clip 覆盖不变，但它们的窗数变成：operation 34→122（3.6×）、stoop 61→207（3.4×）、tumble 52→190（3.7×）、climb_over 11→36（3.3×）。AP1-97 再把 operation / stoop / climb_over 的 clip 覆盖各 +1/+3/+1（5→6 / 17→20 / 5→6）；tumble 仍 3。**若门限里的“稀有类明显改善”指 clip 覆盖，D97 只改善窗数不改善覆盖；AP1-97 才略动覆盖。**

## 5. 候选构造、成本、泄漏与公平性

### 5.1 统一约定与逐候选构造

统一约定：T=8、V=14、M=1；4 通道 [x_std,y_std,confidence,valid_mask]；x/y 用 dataset_meta 的 train 统计；float32；键为 (track_id, start_index)；**不新增外部数据、不插值、不换标签定义（M 族除外，见下）**。所有候选都只用 v2 的 track_inventory_v2.jsonl（153 clip / 1908 track / 28284 帧）和原骨架帧。

- **strict_dense（A1–A4）**：对每条 track 的每个 `start in range(0,L-7)` 检查 8 帧 frame_id 连续（diff==1）且 8 帧标签全同、valid_ratio>0。与 C0 完全同一规则，**仅去掉 stride=4**。A1 为全部；A2 = A1 \ C0 的 5269 个新增相位窗；A3 = A2 中属原 97 clip 的 5259 窗；A4 = A2 中属 6 个新 clip 的 10 窗。（A2 不是“只新 clip”！）
- **gap_obs（G1–G4）**：在 track 上取 8 个**连续观测**（frame_id 允许跳，按观测序号取），标签全同、不补帧；时序被压缩。G2=窗内 max gap≤2；G3≤3；G4=只有 1 个 gap（`(diff>1).sum()<=1`）。
- **gap_pad（P1–P3）**：固定 frame span [a,a+7]（时间轴原样保留）；缺失槽 4 通道全填 0 且 valid_mask=0，其余观测帧标签全同。P1 缺 1 槽；P2 缺 1–2 槽；P3 缺 1–7 槽。**不插值、不加权**，故是“带 mask 的零填充”。
- **mixed（M1–M6）**：对 frame 连续但 8 帧标签不全同的窗赋予单一标签：M1 中心帧标签；M2–M4 多数票 ≥7 / ≥6 / ≥5；M5 中心==多数；M6 ≤1 次切换的两段式窗（标签取多数；平票按 Counter 首次出现顺序任意取）。**这是改标签规则，非同一标签口径**。
- **组合包**：并集去重，键冲突检查通过（同一 (track,start) 在各规则下标签一致）。PKG_AG2=dense∪G2；PKG_AP1=dense∪P1（物化）；PKG_AP12=dense∪P1∪P2；PKG_AP1M6 等见 §4。

已物化的三份视图（数组 + 同序 metadata 一行一窗）：

| 目录 | 行数 | clip | 行 | X 内存 | fold |
|---|---:|---:|---|---:|---|
| candidate_windows/dense_allstart | 7205 | 103 | A1 | 12.31 MiB | 97 clip 继承 cv_folds（0/1/2 = 2411/2313/2471）；6 新 clip = -1（10 窗） |
| candidate_windows/gap_pad_missing1 | 1376 | 94 | P1 | 2.35 MiB | 0/1/2 = 398/473/480；-1 = 25 窗 / 11 clip |
| candidate_windows/dense_allstart_plus_gap_pad_missing1 | 8581 | 110 | A1∪P1 | 14.67 MiB | 0/1/2 = 2809/2786/2951；-1 = 35 窗 / 13 clip |

三份目录各自含 X.npy [N,4,8,14,1] float32、y.npy int64、fold.npy int64、metadata.jsonl；同序对齐已由 verify_recovery.py 检查。D97 = dense 的 fold>=0 行（7195 窗）；AP1-97 = combined 的 fold>=0 行（8546 窗）。**并非单独物化目录，直接按 fold.npy 筛**。fold=-1 是新 clip（cv_folds 只覆盖 97 clip），不要在 97-clip 对照中误用；103-clip 扩展请用 protocol fold（见 §6）。

### 5.2 成本（不涉及新标注）

| 视图 | 窗数 | ×C0 | 单次 3-fold 训练样本步数（相对） | X 大小 |
|---|---:|---:|---:|---:|
| C0 | 1936 | 1.00× | 1.00× | 3.31 MiB |
| **D97** | 7195 | 3.72× | 3.72× | 12.30 MiB |
| AP1-97 | 8546 | 4.41× | 4.41× | 14.61 MiB |
| T3 AP12-97 | 9726 | 5.02× | 5.02× | —（未物化） |
| 可选 D97+gap_int | 7714 | 3.98× | 3.98× | —（未物化） |

- 成本主要随 window 数线性增加；每 epoch 的样本步数 ×3.72（D97）。没有额外人工标注、外源数据或下载。若几组都要跑，建议先 D97 seed42 三折，过门限后 AP1-97，再扩 seed。
- 取证：build_candidate_views 实测 65 s；tracking sensitivity 5 配置约 7.3 min（1 次 build 到 3.2 min 不等）。磁盘占用很小（三份 X 合计 29.3 MiB + 元数据）。
- 重要提醒：**dense 的 5269 新窗与 C0 原窗高度重叠（stride=1 vs 4），不是 3.72 倍独立信息**；有效样本量达不到 3.72 倍。这一对照测的是“更多训练窗（更多相位/重复）”而非“更多 clip”。也正因此应主要看 OOF 宏 F1 与其稳定性，而非只看窗数。

### 5.3 泄漏检查与公平性

1. **clip 分组**：三份视图的 fold 继承 cv_folds 的 clip→fold（clip 内所有窗同折，clip 不跨折）。D97 的折 clip 数与 C0 相同（33/32/32）；新增窗不引入跨折同 clip。新 clip 在 97-clip 实验中是 fold=-1，筛选 fold>=0 时完全排除。
2. **原数据未动**：verify_recovery.py 逐窗比对 **1936/1936 完全相等（array_neq=0, missing=0）**；原 6 个 v2 文件 sha256 与构建前一致；原始 153 clip 源文件未写。基线口径没有被回补工作改变。
3. **标签口径**：A1/dense 与 C0 label 完全同义；P1 取 8-slot 中已观测帧的一致标签（valid_ratio 会下降，见 §4 的数字）；M 族改变标签规则，**不能**与 C0 直接比，要报也只能作探索；G 族改变时间语义、也不能与 C0 混比。
4. **无 test 选择**：本报告只做数据分析；任何选型只看 3 折 OOF 的 val/fold。旧 test 绝不用于选候选（WORKFLOW 明确）。建议新模型也在每折 train 内部做早停/阈值选择，不碰 OOF 折；3 折 OOF 的均值±标准差沿用基线口径（37.98±1.29 的算法）。
5. **pad 窗的 mask 语义**：缺失槽 valid_mask=0；valid_mask 是第 4 通道（binary 已验）。B0 若不用 mask 而是把 4 通道全部喂进网络，则 pad 槽会被读成“均值姿态 + confidence=0 + mask=0”，存在分布偏移，**T2 只建议配 mask-aware 的 C1/C2**；T1 无此问题。若只给 B0，先跑 T1。
6. **配对检验**：同一 fold、同一 seed 下 D97 与 C0 的折结果可配对（同样的 clip 分组）；报告 ΔMacro-F1 与 ΔAcc 的逐折符号。3 折只有 3 个点，门限的“≥2/3 折同向”应逐折列出。

## 6. 折结构与公平比较

### 6.1 折表（窗数）

| 集合 | fold0 | fold1 | fold2 | 合计 | 每折 clip 数 |
|---|---:|---:|---:|---:|---|
| C0 原 v2 | 650 | 639 | 647 | 1936 | 33 / 32 / 32 |
| **D97**（dense fold>=0） | 2411 | 2313 | 2471 | 7195 | 33 / 32 / 32 |
| P1-97（pad1 fold>=0） | 398 | 473 | 480 | 1351 | 28 / 30 / 25 |
| **AP1-97**（combined fold>=0） | 2809 | 2786 | 2951 | 8546 | 33 / 32 / 32 |
| 103-clip 扩展（protocol fold） | 2421 | 2313 | 2471 | 7205 | 39 / 32 / 32 |

- 103-clip 的 protocol fold 来自 research_v2/protocol/mlp_folds.json；它和 cv_folds 在 97 个既有 clip 上 97/97 一致；6 个新 clip（p113,p167,p220,p67,p83,p9）全在 fold0 → fold0 比 D97 多 10 窗（2411→2421），clip +6（33→39）。**这 6 clip 的 10 窗全压在同一折**，用 103-clip 的 Macro-F1 不能直接对比 37.98；必须单列“103-clip protocol-fold”口径。建议主对照仍是 97-clip。
- 与 baseline 折类分布对照（例，fold0）：C0 [70,123,295,3,20,97,36,6] → D97 [240,448,1134,8,72,347,137,25]。D97 每折稀有类支持明显变大（fold0 tumble 36→137、stoop 20→72、operation 3→8、climb_over 6→25），因此**折级 Macro-F1 的评测集组成也变了**（不是同一批 val 窗）。
- 结论/建议：主指标按 WORKFLOW 用 3 折 OOF Macro-F1（fold 等权均值±标准差）。由于评测窗集不同，为区分“表示/训练增益”与“评测集变易”，建议同时报 **D97 OOF 在“C0 原 1936 窗交集”上的 Macro-F1**（与 baseline 同一批窗，严格可比）以及全 D97 口径；两者都涨才算真改善。同理 AP1-97 另报其 8546 全量 + 原 1936 交集。

## 7. Tracking 参数敏感性（计数诊断，未训练）

用 tracking_sensitivity.py 在临时目录重跑 prepare_data.build_dataset，改 IOU_THRESHOLD / AMBIGUITY_MARGIN 五个设置，并从各变体 track inventory 重算 all-start strict 窗；不改原 v2。基线 = IOU 0.30 / AMBIG 0.05。

| 配置（IoU / amb） | tracks | links | ambig | gap_rej | mixed_rej | short | stride4 窗 | allstart 窗 (clip) | new clip | ×stride4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.30 / 0.05（基线）** | 1908 | 26376 | 29 | 1876 | 1354 | 1050 | 1936 | 7205 (103) | 6 | 3.72 |
| 0.25 / 0.05 | 1761 | 26523 | 40 | 1974 | 1361 | 939 | 1947 | 7224 (104) | 7 | 3.71 |
| 0.20 / 0.05 | 1642 | 26642 | 54 | 2055 | 1390 | 858 | 1942 | 7234 (104) | 7 | 3.72 |
| 0.15 / 0.05 | 1532 | 26752 | 57 | 2150 | 1408 | 779 | 1925 | 7247 (104) | 7 | 3.77 |
| 0.30 / 0.00 | 1893 | 26391 | 14 | 1884 | 1360 | 1037 | 1932 | 7206 (103) | 6 | 3.73 |
| 0.30 / 0.02 | 1897 | 26387 | 18 | 1882 | 1359 | 1040 | 1932 | 7205 (103) | 6 | 3.73 |

- **结论稳健**：五种设置下 all-start strict 窗 7205–7247（相对基线 0–42 窗，≤0.6%），clip 103–104，×stride4 比值 3.71–3.77。dense 的 3.7× 增益不是 tracking 阈值造成的。类分布最大变动是 standing 3462→3484（+22），其余类基本不动。
- 更低的 IoU 让 allstart 略增但 tracks 变少（1532）、adds p207、class/split 也变（如 val 窗 267→326→256→353）；amb 0.00/0.02 只让 allstart 7205→7206/7205。**这些阈值会同时改变 stride4 的 1936 基线与折组成（1932–1947；val 217–369），所以不能只拈 allstart 的数字当“免费提升”**；没有用这些阈值重训模型。
- **故障与修复（如实记录）**：首次跑完 5 个配置并打印到 tracking_sensitivity.log，但结尾 baseline_reference 误取 recovery_stats["tracks"] 触发 KeyError，JSON 未落盘；已修 tracking_sensitivity.py 该行（硬编码经核实的 1908/26376/1936）并用 finalize_tracking_sensitivity.py 从 UTF-16 日志解析 5 条结果恢复 tracking_sensitivity.json。5 个配置的结果齐全；修复后没有再次整跑 7 分钟，但 parser 断言 5 条并逐项对应日志。baseline_unchanged 证据（mtime 17:39 早于 22:33 分析开始、sha256、与 prepare_summary 一致）写在该 JSON。
- 数据源：tracking_sensitivity.json（含 inputs 与全部 metrics、robustness）；tracking_sensitivity.log。

## 8. 交付物与复现

全部在 D:\kuangshan\research_v2\data_recovery\：

| 文件 | 内容 |
|---|---|
| report.md | 本报告（决策摘要→候选→构造→折/公平→敏感性→限制） |
| summary.json | 机器可读 headline：推荐、候选矩阵、97-clip 子集、折表、pad 组成、敏感性、验证要点（由 assemble_summary.py 从源 JSON 组装并断言数字） |
| recovery_stats.json | 24 候选统计 + loss_accounting + fold_effects_existing97 + gap/mixed/dense 分布；schema=v2-data-recovery-stats-v1 |
| clip_recovery_table.csv | 153 clip × 每候选窗数/是否覆盖 的明细表 |
| candidate_windows/ | 三视图 X.npy/y.npy/fold.npy/metadata.jsonl、manifest.json；_internal/verification.json、reconstruction_checks.json、track_inventory_reconstructed.jsonl |
| analyze_recovery.py | 只读：从 v2 元数据+track inventory 生成 recovery_stats / CSV |
| build_candidate_views.py | 65s：重放原 v2 到逐位一致后，物化 dense_allstart、gap_pad_missing1、两者 combined 三视图（不改原 v2） |
| verify_recovery.py | 独立校验：数组/元数据/fold/mask 对齐 + 1936 baseline 逐位相等 + 原始 6 文件 sha256 不变 → all_ok=true |
| tracking_sensitivity.py | 5 个 tracking 配置的临时目录重跑（约 7.3 min；会覆盖 tracking_sensitivity.log） |
| finalize_tracking_sensitivity.py | 从 UTF-16 log 解析 5 结果 + baseline 证据 → tracking_sensitivity.json |
| explore*.py、_check_view.py | 早期探索脚本（非主流程；不参与结论） |

复现（Python = D:\anaconda3.5\envs\stgcn\python.exe）：

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
& $py -X utf8 analyze_recovery.py
& $py -X utf8 build_candidate_views.py
& $py -X utf8 verify_recovery.py
& $py -X utf8 tracking_sensitivity.py
& $py -X utf8 finalize_tracking_sensitivity.py
& $py -X utf8 assemble_summary.py
```

校验结果（本次实测）：verify_recovery.py exit 0，all_ok=true，original_v2_unchanged=true，baseline_1936_equal_to_original=1936，baseline_missing_from_dense=0，baseline_array_neq=0；三视图无 NaN、mask 二值、y/fold/meta 对齐、window_id 唯一、valid_ratio 与元数据一致。summary.json 由 assemble_summary.py 断言关键数字（windows/clip/fold/覆盖）后写出。

## 9. 限制与未决

1. **没有任何训练结果**：本 report 只给数据/候选；门限（Macro-F1 +≥2pp、≥2/3 折同向、Acc 降≤1pp、稀有类改善）尚未验证，必须由 v2-stgcn 跑 D97/AP1-97 seed42 三折。不能把窗数×3.72 当作效果。
2. **评测集也会变**：D97 的 val 窗是 C0 的 3.72×（类分布/稀有类支持也变），所以 3 折 OOF 的 Macro-F1 并非同一批样本上的数字。强烈建议并报 **C0 原 1936 窗交集上的 OOF 指标**；两者同涨才算真改善（见 §6）。
3. **窗高度相关**：stride=1 的 7195 窗只来自同样的 97 个 clip / 同一批轨迹，重叠窗不是独立样本；3 折 std 仅为描述性（n=3）。置信区间应做 clip-level bootstrap / 按 clip 汇总，不能当独立窗 CI。
4. **pad 的分布偏移**：P1 的 1376 窗中 849 是边界（缺首 359 / 缺尾 490），527 是内部单缺口；valid_ratio 均值 0.8746（非 1）。零填充 4 通道在标准化空间≈训练均值姿态，若无 mask 门控会被当真实观测。**T2 只建议 C1/C2（mask-aware），B0 先做 T1**。边界 pad 还可能把“边界窗”当作独立类别模式学；这是 AP1-97 的额外风险。
5. **G/M/P3 是改语义的探索**：G 压缩时间轴（G1 1292/2902 窗 max gap>8，最大 gap 377）；M 改标签规则且 tumble clip 覆盖=0（M6 还有 322/2568 窗平票任意）；P3 含缺 7 帧只剩 1 帧的 2015 窗。与 C0 的 37.98 不能直接比；列在矩阵里只为说明“还有这些损失没回补、为什么不主推”。
6. **不可回补**：33 个短轨 clip（最长 track 不足 8 帧）在 T=8 下永远无窗；6 个新 clip 只有 10 窗（1/3/5/0/0/1/0/0），没有统计力，不能单独作为增益证据。
7. **tracking 敏感性只做了计数**：没有重训；阈值变化会改 stride4 基线本身（1932–1947）和折组成，不能拿最优 allstart 数字 cherry-pick。D97 的“3.72×”是在冻结 IOU0.30/amb0.05 下；重调 tracking 是另一个变量，不建议和回补同时改。
8. **标签噪声**：v2 label 来自原 label 序列；本工作不改标签（除 M 探索外），不能修复原标注噪声。缺帧是否发生 between labels、pad 正确性依赖原有 label 质量。
9. **未做 GPU**：按任务要求仅分析；构建+验证+敏感性总耗时约 9 min，不占 GPU。若 lead 决定跑训练，建议先 D97（7195 窗，同 97-clip 同折，改动最纯）单 seed 42，得到门限结果后再扩 AP1-97 / 3 seed。

