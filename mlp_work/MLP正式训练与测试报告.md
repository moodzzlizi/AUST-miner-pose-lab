# 单帧行为分类 MLP 正式训练与测试报告

日期：2026-12-24（Asia/Shanghai）。本报告对应已完成的 MLP 正式训练与一次性测试；未增加外部数据。

## 1. 结论摘要

- 已完成 2 个变体 × 3 个随机种子（42、43、44）共 6 次 60-epoch 训练；6 次都正常结束并保存 val 最佳权重。
- 验证集（只用 val）选定 **M0 基线**；在 M0 内按 val Macro-F1 选定 **M0_seed43（epoch 55）**。选模在测试前锁定。
- 全部 6 个 val 最佳模型只做了一次 test 评估：**M0 的 3-seed 平均 Accuracy 62.52%，Macro-F1 40.69%**；被选中的 M0_seed43 为 **Accuracy 63.28%，Macro-F1 42.25%**。
- **M1 置信度门控是负结果**：其 val/test Macro-F1 均明显低于 M0（测试 31.86% vs 40.69%）。本轮不能声称置信度门控改善了单帧行为识别。
- 主要短板仍是稀有类：选中模型在 test 的 tumble F1 为 7.24%、climb_over 为 0%、operation 为 34.00%。这些结果只适用于单帧骨架行为分类研究，不可直接用于井下安全告警。

## 2. 数据与评估协议

- 数据：`D:\kuangshan\data\mlp_dslmf_v1`，28,284 个单帧实例，每实例 56 维 = 14 关节点 × (x_std, y_std, confidence, valid_mask)。24704 张可用图，153 个 clip。
- 按 clip 分组、无跨 clip 泄漏的固定划分：train 107 clips / 19,855 实例；val 23 / 4,243；test 23 / 4,186。train 类别计数 [4814, 2181, 7634, 427, 1137, 3414, 63, 185]（顺序：walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over）。
- 模型：M0 是 56→128→64→8 的 MLP；M1 是逐关节共享编码 + 置信度门控注意力池化的轻量 MLP。参数：M0 16,456；M1 4,009。
- 训练：CUDA，AdamW，60 epoch，batch 128，lr 1e-3，weight decay 1e-4，dropout 0.3/0.2，class weighting none，label smoothing 0，无 early stopping，deterministic。每个 epoch 用 eval 模式计算 val 指标；按 val Macro-F1 选 best；没有用 test 调参。每 run 的完整配置在对应 `run_config.json`。
- 训练过程：`D:\kuangshan\mlp_work\run_formal_mlp_v1.py` 同时启动 6 个 GPU 进程，每个 4 个 CPU 线程；日志在 `mlp_work\runs\formal_v1_logs\`。
- 必须如实注明：在 test 评估前写下的 `model_selection_lock.json` 的 selected_variant/selected_seed 字段和锁定时间 14:11:06 UTC 是有效的，且全部 `eval_test.json` 的写入时间更晚（14:11:15 UTC 起）。原 lock 的 variants 汇总字段因写盘时切片错误为 null/0；原文件未改写，从 val 指标重算的修正副本是 `model_selection_lock_resolved.json`，不涉及 test 信息，也不改变选中结果。

## 3. GPU 使用与效率

- Wall-clock：6 个 run 全部完成用了 **117.82 s**；6 个 run 各自计时合计 600.064 s，重叠比约 5.09×。各 run 墙钟：M0_seed42 89.82s、M0_seed43 89.24s、M0_seed44 89.07s、M1_seed42 111.51s、M1_seed43 109.98s、M1_seed44 110.45s。
- 每 2 秒的 GPU 采样（57 点）：平均利用率 **88.35%**，中位 94%，最高 97%；显存 used 最大 **2321 / 8188 MiB**。
- 显存未用满：M0 只有 1.6 万参数、输入只有 56 维，显存不是瓶颈。曾测更大 batch 的 1-epoch 速度更快，但 val Macro-F1 更低（非充分训练下的探索结果），因此保留 batch 128，通过 6 路并发提高利用率，而不是为占显存改动训练配方。
- 以上是训练时的短时采样和并发效率，不代表正式端到端部署吞吐。

## 4. 验证集结果（3 个种子的 mean ± sample SD）

| 指标 | M0 基线 | M1 置信度门控 |
|---|---:|---:|
| Accuracy | 61.67% ± 0.39% | 58.82% ± 0.37% |
| Macro-Precision | 41.59% ± 3.04% | 34.01% ± 1.88% |
| Macro-Recall | 39.53% ± 0.47% | 33.24% ± 1.12% |
| Macro-F1 | 38.83% ± 0.67% | 32.72% ± 0.94% |
| Loss | 1.1102 ± 0.0088 | 1.2202 ± 0.0106 |

注：M0 在 val 的平均 Macro-F1 比 M1 高约 6.12 个百分点，Accuracy 高约 2.85 个百分点。

| run | 最佳 epoch | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|
| M0_seed42 | 43 | 61.96% | 38.75% | 62.52% | 40.01% |
| M0_seed43 | 55 | 61.23% | 39.54% | 63.28% | 42.25% |
| M0_seed44 | 39 | 61.82% | 38.21% | 61.75% | 39.81% |
| M1_seed42 | 31 | 58.52% | 33.79% | 56.14% | 31.93% |
| M1_seed43 | 22 | 59.23% | 32.36% | 56.19% | 31.28% |
| M1_seed44 | 49 | 58.71% | 32.00% | 57.79% | 32.39% |

- 选模：先以 val 的 3-seed 平均 Macro-F1 选变体（M0），再选 M0 中 val Macro-F1 最高的 seed 43（epoch 55，val Acc 61.23%，val Macro-F1 39.54%）。

## 5. 一次性测试结果

测试在锁定后只评估了一次：全部 6 个 val 最佳 checkpoint 都参与，不存在 test 调参。test 评估写入时间与哈希见 `test_evaluation_manifest.json`。

| 指标 | M0 基线 | M1 置信度门控 |
|---|---:|---:|
| Accuracy | 62.52% ± 0.76% | 56.70% ± 0.94% |
| Macro-Precision | 49.09% ± 1.81% | 30.94% ± 0.33% |
| Macro-Recall | 43.29% ± 0.78% | 33.99% ± 0.58% |
| Macro-F1 | 40.69% ± 1.35% | 31.86% ± 0.56% |
| Loss | 1.1000 ± 0.0048 | 1.2670 ± 0.0189 |

### 选中模型 M0_seed43 的测试集逐类结果

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| walking | 0.6020 | 0.6327 | 0.6169 | 961 |
| sitting | 0.6565 | 0.8483 | 0.7402 | 534 |
| standing | 0.7407 | 0.7393 | 0.7400 | 1642 |
| operation | 0.3400 | 0.3400 | 0.3400 | 50 |
| stoop | 0.3400 | 0.4533 | 0.3886 | 150 |
| lean_against | 0.4812 | 0.4820 | 0.4816 | 583 |
| tumble | 0.8889 | 0.0377 | 0.0724 | 212 |
| climb_over | 0.0000 | 0.0000 | 0.0000 | 54 |

- Macro 平均是三 seed 结果表的主要结论；M0_seed43 是训练前按 val 选出的模型，不是按 test 挑选的。
- 选中模型主要错误：tumble 212 个中仅 8 个判对（召回 3.77%），有 67 个判成 walking、64 个 sitting、38 个 lean_against；climb_over 54 个全错（其中 18 个判 lean_against）；operation 50 个仅 17 个判对；stoop 150 个判对 68 个。
- 未选中的 M1 在测试 3-seed 平均 Macro-F1 为 31.86%、Accuracy 56.70%，不支持继续把置信度门控注意力当作本轮最优方案。

## 6. 推理时延（仅 MLP 前向）

用 CUDA Event、torch.inference_mode，仅计 56 维骨架特征 → 8 类概率，不含人体检测、RTMPose、跟踪、构窗、API/前端。

| 模型 | 参数 | batch 1 平均延迟 | batch 256 吞吐 | batch 1024 吞吐 | batch 1024 峰值 allocated |
|---|---:|---:|---:|---:|---:|
| M0_seed43 | 16,456 | 0.2144 ms | 1,163,873 样本/s | 3,594,084 样本/s | 9.63 MiB |
| M1_seed42 | 4,009 | 0.5835 ms | 377,607 样本/s | 1,681,112 样本/s | 12.31 MiB |

这些数字只能说明纯 MLP 前向的理论速度，不能当作端到端视频 FPS。原始记录：`D:\kuangshan\mlp_work\runs\formal_v1\mlp_inference_benchmark.json`。

## 7. 限制与后续接口

- 单帧 MLP 只看一张图的一个 RTMPose 骨架，不包含跨帧时序；视频行为仍应走 ST-GCN 窗口路线。不要把本报告的 test 指标和 STGCN 的 97-clip CV 指标直接作胜负比较（split、样本单位和分母都不同）。
- 数据来自 RTMPose 伪标注，没有人工关键点真值，无法报 PCK/OKS；valid_mask 合法不等于定位准确。
- 稀有类（operation/tumble/climb_over）的训练样本数和独立 clip 很少，test 结果方差大且明显欠学；在接安全告警前必须扩大独立剪辑样本并做拒识/人工复核。
- 已完成的是离线的单帧 MLP 模型训练；人体检测器、RTMPose 推理封装、tracker、STGCN 串联、危险分、API/CLI/前端仍未在本轮实施。

## 8. 产物索引

- 正式汇总：`D:\kuangshan\mlp_work\runs\formal_v1\formal_training_summary.json`（含 6 run 的 val/test 全量指标、aggregates、lock、GPU 采样汇总）。
- 选定权重：`D:\kuangshan\mlp_work\deliverables\best_model_M0_seed43.pth`，81,013 bytes，SHA256 af059edf14f77ffb9a7d62f2457924a74d380b7be05fca82426690deb7e48abc。
- 选定来源：`D:\kuangshan\mlp_work\runs\formal_v1\M0_seed43\best_model.pth`。
- 6 个 run 的目录：`D:\kuangshan\mlp_work\runs\formal_v1\<V>_seed<S>\`，含 `run_config.json`、`history.csv`、`metrics.json`、`best_model.pth`、`last_model.pth`、`eval_test.json`、`eval_test_predictions.npz`。
- 汇总表文件：`val_summary.json`、`test_summary.json`、`test_evaluation_manifest.json`、`mlp_inference_benchmark.json`、`model_selection_lock_resolved.json`。
- 数据与验证：`D:\kuangshan\data\mlp_dslmf_v1\` 及 `D:\kuangshan\mlp_work\verification_report.json`。
