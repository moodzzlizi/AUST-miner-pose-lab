# 单帧改进 MLP：数据、模型与训练环境准备完成报告

日期：2026-12-24。状态：**已准备好，尚未正式训练**。本报告不含真实 val/test 成绩；所有 smoke 数值只代表能运行，不代表模型性能。

## 1. 已生成的 MLP 数据

路径：`D:\kuangshan\data\mlp_dslmf_v1\`

- `features.npy`：float32 **(28284, 56)**；每行=14关节×4通道，`index = joint*4 + channel`，通道顺序 `x_std, y_std, confidence, valid_mask`。
- `labels.npy`：int64 (28284,)，0..7 → `walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over`。
- `splits.json`：按clip互斥的行索引列表，train/val/test=107/23/23 clip、19855/4243/4186 行（图像17591/3592/3521）。8类在每一split的sample和clip中都非零。
- `samples.jsonl`：逐样本 provenance（clip/frame/image/bbox/instance等）；`dataset_meta.json`、`manifest.json`、`v2_alignment.json`、`checksums.json`、`verification_report.json`。

| split | clip | samples | images | 各类样本数（类顺序同上） |
|---|---:|---:|---:|---|
| train | 107 | 19855 | 17591 | [4814,2181,7634,427,1137,3414,63,185] |
| val | 23 | 4243 | 3592 | [856,675,1676,46,200,637,84,69] |
| test | 23 | 4186 | 3521 | [961,534,1642,50,150,583,212,54] |

**数据协议：**
- 清洗后 24704 JSON/28284 实例：删除4个no_valid_bbox（p61-593,p68-38,p68-66,p70-11）以及p61-1292（坏原标签）。每张图的每个人体框各一条样本；不是把1936个STGCN窗当MLP样本。
- valid_mask = finite 且 0≤x<W、0≤y<H 且 0≤conf≤1；不合法四通道全0，conf>1 不截断。共161无效点/123实例，无全无效实例，最少9个有效点。合法低置信度点不丢（仍由confidence表示可靠度）。
- bbox归一化：x_norm=(x-cx)/sqrt(w*h), y同；仅在train的valid点上拟合标准化（ddof0）：mean_x=0.0009866577909566885, std_x=0.18440833372765947, mean_y=-0.11909850187276706, std_y=0.48463969433935117。其他split沿用train统计量。
- 旧DsLMF train/val按帧划分、139/153 clip混合，已弃用（只在provenance保留）。MLP划分直接按clip分组，seed=20261224，clip不跨split。97个与v2相同的clip保留v2 split的成员关系（67/15/15），另56个clip以40/8/8补入，最终107/23/23；验证了全部clip/行无泄漏。
- 共有97 clip/1936窗可以和STGCN v2对齐比较，但单位不同（单帧实例 vs T8窗口），数量、标准化不能直接对比。

## 2. 已准备的模型与训练脚本

目录：`D:\kuangshan\mlp_work\`，只复用 stgcn 环境，未新增依赖。

| 文件 | 作用 |
|---|---|
| `model_mlp.py` | M0、M1模型定义，保存/加载，参数量统计 |
| `train_mlp.py` | train/eval CLI，history、best/last、metrics、confusion、per-class、val Macro-F1选模 |
| `smoke_mlp.py` | 真实数据与合成数据smoke（不是正式训练） |
| `verify_mlp_dataset.py` | 74项数据验收 |
| `smoke_real/smoke_report.json` | 数据到位后的最终smoke 19/19 |

**M0 基线 MLP（16,456参数）**：56→Linear128→BN→ReLU→Dropout→Linear64→BN→ReLU→Dropout→Linear8。默认dropout 0.3/0.2，AdamW，batch128，lr1e-3。

**M1 置信度门控关节注意力 MLP（4,009参数）**：把56维拆成14×4；每关节共享编码器（d=32）；attention score加 `log(clamp(conf,0,1)+eps)` 偏置，并在valid关节上做masked softmax；按注意力加权聚合关节后接 64→8 分类头。无效关节不参与表示；全无效有安全fallback（不会NaN）。可选 `--attention-bias none` 去掉显式置信度偏置作消融。**M1是待验证候选，尚不能断言优于M0；置信度只用于关节级门控/注意力，不是危险分数。**

**已支持但不代表已选定的训练选项**：`--class-weighting none|mild|balanced`、`--label-smoothing`、`--dropout`、`--attention-bias none`、`--use-joint-embedding`、`--patience`、`--grad-clip`、`--seed`、`--device cuda`；训练只读train/val，不自动读test；有eval子命令并可选保存预测。

## 3. 验收证据

- 数据校验：`data/mlp_dslmf_v1/verification_report.json` → **PASS，74/74，0 failed**（覆盖行索引覆盖/互斥、clip无跨split、标签、特征范围、标准化、对齐等）。第一次曾2项不通过，确认是验证脚本两个统计/顺序bug，修正后重验通过，数据本身未改。
- 真实数据smoke：`mlp_work/smoke_real/smoke_report.json` → **19/19 passed**，`real_data.status=ran`。从train取64行，M0/M1各做一次forward+CE+backward+AdamW一步，梯度finite、参数量、M1 attention masking等通过；**未读真实val/test，无多epoch训练**。
- 合成e2e仅用于检查CLI、保存加载、选模、eval等，合成的F1不可用于汇报。尚未创建 `mlp_work/runs`，尚未产生任何真实MLP权重/真实指标。
- 旧的 `mlp_work/README_MLP预备.md` 是数据到位前的说明（18/18、real skipped）；以本报告和 `smoke_real` 为准。

## 4. 下一步（等你同意正式训练才执行）

1. 先做 M0 vs M1 同split、同seed42/43/44、同epochs60、batch128、lr1e-3、wd1e-4、dropout0.3/0.2（none类权，默认LS0）对照，按val Macro-F1选best并保存权重、history与完整per-class/混淆；test只在所有选择确定后使用一次。
2. 若要看置信度是否有效，用 M1 `--attention-bias none` 作显式消融；`--class-weighting mild`（n^-0.5，较温和）或LS可按预算补，不先验认为收益。
3. 重要：MLP是单帧，输入仍必须经过人体检测→RTMPose→14点；视频主线的STGCN与照片MLP是并列入口。图像系统的检测器/在线跟踪/危险分/API/前端尚未接（见阶段总计划），不能把本MLP预备当作完整照片系统已验收。

