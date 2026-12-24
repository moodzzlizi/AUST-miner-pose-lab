# ST-GCN 调参与整改：最终报告

日期：2026-12-24。状态：**调参与全量重训完成**。不增外部数据；新的选择依据是 97 个 clip 的固定三折分组交叉验证，不再使用已经看过的旧 test 作调参。

## 1. 结论（优先看）

- 在 12 个候选中，**仅训练时的数据增强 AUG** 的三 seed 汇总 OOF 指标最高：Macro-F1 **0.3798 ± 0.0129**、Accuracy **0.6136 ± 0.0146**。同协议的 NB0（B0，无增强）为 **0.3644 ± 0.0090**、**0.5849 ± 0.0067**。相对提高 Macro-F1 **+0.0154**、Accuracy **+0.0288**。
- 提升不均衡：AUG 在 seed42、seed44 的 pooled OOF Macro-F1 高于 NB0，在 seed43 略低；稀有类仍未解决（operation 的 3-seed 平均 F1=0，stoop、climb_over 下降）。这是一项可用但**不稳健、幅度有限**的改进，不能称为关键点标注错误已修复。
- 早先的 label smoothing、mild class weighting、dropout/weight decay 组合以及置信度归一化 C1N/C2N 均没有超过 AUG。置信度门控在这个数据规模上没有带来收益；不要继续堆结构。
- 最终权重：用全部 97 个 clip 的 1936 个窗，按 AUG 同配置、每 seed 固定训练 **24 epochs** 重训。三个 `last_model.pth` 已交付；**推荐 `seed44`**（它仅在调参 CV 中 OOF Macro-F1 最高，不是用最终训练内的重复 val 选的）。**不要用重训目录的 best_model.pth**：该 val 是 train 的副本，best_epoch 无意义。
- 97 个 clip 已全部用于最终重训，因此这份最终模型**没有新的独立 test 成绩**。下面报告的 0.3798 是调参阶段的 OOF 估计，不是最终权重的 test 分数。旧 B0/C1/C2 的 test 成绩属于旧协议，不能和新模型混在一起比较。

## 2. 数据与防泄漏协议

- 输入仍是 `data/stgcn_dslmf_v2` 的 1936 个 T8/步长4 窗口，来自 97 个 clip（原始 153 clip 中仅 97 个满足严格连续同轨同标签成窗条件）。总类别数 [212,374,896,34,61,296,52,11]。
- 原 `miner_behavior_data2023_yolo` 的 train/val 标签把 139/153 clip 混在同一 split，已弃用，只作为来源字段保留。新的三折按 clip 分组：全部窗口必须同折，clip 不跨折。
- `tuning_v3/cv_folds.json`（seed 20261224）定义：fold0/1/2 的 val 分别 650/639/647 窗、33/32/32 clip；三者 val 互斥，并集=1936 窗；每折 train 是补集（1286/1297/1289 窗）。每个 fold 的标准化均只用该折 train 的 valid 关节点重算，未用全局 val 统计量。
- 主要指标 = 三折 val 预测合并后的 **pooled OOF Macro-F1 / Accuracy**（每个窗口恰被一个 fold 预测一次）。再按 seed42/43/44 重复，报告均值±跨seed标准差。旧 `test` 已经早先用过，这次不再当作独立测试；所有选择只用 OOF。
- 少数类折叠仍不完美：fold2 的 train 中 operation 只有 6 窗，fold0 的 val tumble 36 窗（几乎由一个 clip 作 val）。所以每种结果同时要看 per-class 与每折方差。

## 3. CV 结果与选择理由

| 候选（seed42 三折初始筛选） | pooled OOF Macro-F1 | Acc |
|---|---:|---:|
| AUG | 0.3761 | 0.6085 |
| AUG+LS.05+dropout.3+wd5e-4 | 0.3744 | 0.6157 |
| AUG+dropout.3+wd5e-4 | 0.3730 | 0.6023 |
| mild 类权+LS.05+AUG | 0.3723 | 0.5919 |
| dropout.3+wd5e-4 | 0.3718 | 0.5759 |
| LS.05 | 0.3712 | 0.5873 |
| LS.10 | 0.3697 | 0.5868 |
| mild 类权 | 0.3662 | 0.5465 |
| AUG+LS.05 | 0.3628 | 0.6038 |
| NB0（复现基线） | 0.3623 | 0.5914 |
| C1N（置信度归一化） | 0.3577 | 0.5764 |
| C2N（归一化+加权池化） | 0.3362 | 0.5713 |

前三名再用 seed43/44 补跑，得到最终 3-seed 均值：NB0 Macro-F1 **0.3644±0.0090** / Acc **0.5849±0.0067**；AUG **0.3798±0.0129** / Acc **0.6136±0.0146**；AUG+LS.05+dropout.3+wd5e-4 **0.3701±0.0128** / Acc **0.6143±0.0028**。选择 AUG：只看 OOF Macro-F1，它是三者最高，且配置最简（B0、无类别权重、无标签平滑、dropout0、wd1e-4、AdamW、lr1e-3、batch32、最多30 epoch）。

**AUG 具体只作用于训练窗**：
- 随机水平翻转并同步交换左右关键点（p=0.5；0↔1,2↔3,4↔5,6↔7,8↔9,10↔11）；
- 对 valid 点加 bbox 尺度下 σ=0.01 的坐标抖动；
- 随机把 p=0.05 的 valid 关节四通道清零。val 窗口不做增强。

**OOF 每类平均 F1（3seed）：**

| 类别 | OOF support | NB0 | AUG |
|---|---:|---:|---:|
| walking | 212 | 0.5013 | 0.5271 |
| sitting | 374 | 0.6930 | 0.7238 |
| standing | 896 | 0.7136 | 0.7372 |
| operation | 34 | 0.0438 | 0.0000 |
| stoop | 61 | 0.2190 | 0.1480 |
| lean_against | 296 | 0.2785 | 0.3472 |
| tumble | 52 | 0.1939 | 0.3339 |
| climb_over | 11 | 0.2719 | 0.2210 |

结论：主要收益在 sitting、standing、lean_against、tumble 等类；operation 仍学不到，stoop/climb_over 的均值反而下降。这说明上游置信度低/样本少的稀有类瓶颈还在，不能把总体 0.3798 解读成可部署安全识别。

## 4. 交付权重与重构

全量视图 `tuning_v3/refit_all97` 将 v2 的 1936 窗合并，三个划分都指向同一全量数据（仅为了复用 trainer）。**该视图的 val/test 指标不可信，不能报告**。重训 3 个 seed 并发在 RTX 4070 Laptop CUDA，24 epochs、batch32、AdamW、lr1e-3、wd1e-4、无类权、无 LS、dropout0、augment；与 CV 的 AUG 相同。三 run 均 exit0，每个约 63s 训练。

`tuning_v3/deliverables/`:

- `stgcn_AUG_all97_seed42_epoch24_last.pth`  sha256 `57486573b810400c81be50d1bbf8e586213c455c855daa7c058beedae87faf15`
- `stgcn_AUG_all97_seed43_epoch24_last.pth`  sha256 `dfde71c10861513dde70fc4b460b802fc24ccdd54889ed27d4508e346be2bb11`
- `stgcn_AUG_all97_seed44_epoch24_last.pth`  sha256 `9d3a166db95b728a92de0cf9d292fa0378978fb8bc14de16a67bf058ca6ee5e6`
- `delivery_files.json` 记录大小、epoch、来源与原文件哈希一致校验。

推荐 seed44（仅由调参 CV 的 OOF 0.3941 最高决定）。输入契约固定为 `[B,4,8,14,1]`，4 通道 `x_std,y_std,confidence,valid_mask`，T=8，V=14，M=1；类别顺序 walking,sitting,standing,operation,stoop,lean_against,tumble,climb_over。模型为官方 ST-GCN B0（2,631,328 参数），标准化必须沿用 `data/stgcn_dslmf_v2/dataset_meta.json` 的 mean/std，不要换统计量。

`refit_benchmark.json`（GPU 空载、torch.cuda.Event、inference_mode、cudnn.benchmark=True、全3seed平均）：batch1 **3.438 ms/窗**（3.384–3.509），batch32 **10,055 窗/s**（10,015–10,124）；batch32 每窗约 0.0995 ms；batch32 的 peak allocated 在 seed43/44 为30.9MiB，但 seed42 首次测量为186.0MiB（seed42 的 batch1 也是165.1MiB，而 seed43/44 为21.8MiB）；这是分配器首次分配/缓存造成的测量差异，不是模型参数本身。这是**仅 ST-GCN 分类器**前向，不含检测、RTMPose、跟踪、窗口装配、视频解码和 UI，非端到端 FPS。

## 5. 文件索引

- `tuning_v3/final_3seed_comparison.json`：最终3seed候选对比。
- `tuning_v3/grid2_summary.json` 与 `cv_grid1/grid1_summary.json`：逐配置、逐fold、逐seed证据。
- `tuning_v3/refit_all97_runs/AUG/seed42..44/`：run_config/history/metrics/best/last 全日志；以 last_model 为准。
- `tuning_v3/refit_benchmark.json`、`tuning_v3/benchmark_refit_stgcn.py`：本次最终权重的测速。
- `tuning_v3/deliverables/delivery_files.json`：交付模型哈希。

## 6. 仍未解决 / 下一步

- AUG 的提升幅度小且跨seed不稳，稀有类仍然弱；不增加独立 clip 无法从根上解决。建议汇报时把这条放在结论前面。
- 最终权重是 CV 选型后的全量重训，没有独立 test。若必须给“独立泛化”数字，只能另留未参与调参的 clip（当前没有）。
- 如果继续做软件：ST-GCN 需 T8 视频帧窗；图片不能直接出行为类别。单帧 MLP 的独立预留在 `mlp_work/`，未正式训练。
