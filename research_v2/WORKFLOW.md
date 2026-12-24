# research_v2：STGCN / MLP 多智能体整改工作流

## 固定目标与证据规则
- 不增加外部数据。允许并鼓励重训；不以训练耗时作为淘汰理由。
- 旧 test 只保留为历史报告，不再参与任何模型或阈值选择。新结果主指标为 clip 分组 OOF Macro-F1，辅以 Accuracy、各类 F1/Recall/Precision、混淆矩阵。
- 冻结基线：STGCN AUG（97clip 三折 OOF）Acc 61.36±1.46、Macro-F1 37.98±1.29；MLP M0（旧三seed test）Acc 62.52±0.76、Macro-F1 40.69±1.35。
- 所有新实验先有候选参数记录、同折比较、固定seed；报告全部结果（含失败）。

## 核心数据/评测路径（只读）
- STGCN 三折：D:\kuangshan\stgcn_work\tuning_v3\folds\fold0 .. fold2
- STGCN 现有三折基线：D:\kuangshan\stgcn_work\tuning_v3\cv_grid1\AUG\fold0 .. fold2（另有 cv_grid2/NB0_* 等 seed43/44 结果请先读汇总）
- MLP 原数据：D:\kuangshan\data\mlp_dslmf_v1（features.npy, labels.npy, splits.json, samples.jsonl）
- STGCN 当前训练代码：D:\kuangshan\stgcn_work\tuning_v3\train_tune.py；MLP：D:\kuangshan\mlp_work\train_mlp.py
- 只读；不要修改原始数据、v1/v2数据、现有 run 输出、原训练报告。

## 写入目录与 owner（互斥）
- research_v2/protocol/ — v2-protocol
- research_v2/error_audit/ — v2-audit
- research_v2/stgcn/ — v2-stgcn
- research_v2/mlp/ — v2-mlp
- research_v2/data_recovery/ — v2-data
- research_v2/postprocess/ — v2-postprocess
- research_v2/final/ — v2-verifier（以及 lead 的汇总）

## 并行流程
1. v2-protocol 先冻结共享MLP三折(153clip；其中97clip折号与STGCN三折对齐)，写 manifest+哈希。
2. v2-audit 用已有最优checkpoint生成/保存OOF与错分清单（STGCN按现有97clip三折；MLP旧test）；只提修正建议不改标签。
3. v2-stgcn 在现有三折上实现并启动加权采样候选；不依赖MLP折。v2-mlp 等协议manifest后就绪。
4. 稀有类采样三档：n^-0.5 (温和)、n^-0.75 (中等)、完全均衡 (1/nc)；每档只改采样分布，保持原AUG配置(其他超参不变)。seed42跑三折；达到门限再跑seed43/44。
5. v2-data 只读分析被筛掉的窗口/轨道并尝试回补候选新视图（不覆盖原数据）；通过质检才交 v2-stgcn 训练。
6. 后处理(TTA/集成/选择性拒识)与独立验证在候选有结果后进行。

## GPU与资源规则
- 只准 CUDA；所有训练进程设 PYTHONUNBUFFERED=1、日志落各自 out-dir。
- lead负责总节流：同时最多4个新训练进程；单个agent自己启动的并发建议≤2。若需批量多路，先向lead报告。
- 非必要不装新包；使用 D:\anaconda3.5\envs\stgcn\python.exe。

## 晋级门限
- 相对各自基线(同一新折的 baseline)：三折平均 OOF Macro-F1 +≥2pp；≥2/3折同向；Accuracy下降≤1pp；至少一种稀有类明显改善。
- seed42三折先筛，过关才做3seed；报告均值±sample sd。未达到如实报负结果。
