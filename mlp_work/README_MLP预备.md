# 改进的 MLP（M0 / M1）：训练、评估与 smoke 预备


> **后续状态（2026-12-24 19:48 CST，以此为准）**：数据已就绪，已验证74/74；`smoke_real/smoke_report.json` 为19/19 passed，real_data已运行。**仍未正式训练**。最终状态与证据见 `D:\kuangshan\mlp_work\MLP准备完成报告.md`。本README下文保留数据到位前的准备记录（18/18、real skipped已过时）。
>
> **状态（2026-12-24 19:30 CST）：仅完成代码与 smoke 验证；尚未在 `data/mlp_dslmf_v1` 上正式训练，等用户确认后再启动。**
> 写此 README 时 `data/mlp_dslmf_v1/` 仍在构建（只有 `_scratch/`），因此 smoke 的 real-data one-batch 检查被自动跳过（`real_data.status = skipped`），并非失败。数据就绪后可按 §7 重跑。

## 1. 交付文件

仅写在 `D:\kuangshan\mlp_work\` 下（未改 `data/`、`stgcn_work/` 或 ST-GCN 文件）：

| 文件 | 作用 |
| --- | --- |
| `model_mlp.py` | 可复用模型定义：`BaselineMLP`(M0)、`GatedJointAttentionMLP`(M1)、`build_model`、`count_parameters`、checkpoint 保存/加载 (`save_model_checkpoint` / `load_checkpoint` / `model_from_checkpoint`)。 |
| `train_mlp.py` | 训练/评估 CLI：`train` 子命令 + 独立 `eval` 子命令；数据读取、类别权重、sklearn 指标、history CSV、best/last checkpoint。 |
| `smoke_mlp.py` | 无正式训练的 smoke：合成张量前向/反向、mask/消融、save-load、determinism、GPU 微基准、可选真实数据 1 batch 1 step、可选 `--e2e`（用合成数据走完整 CLI）。 |
| `smoke/smoke_report.json` | 最近一次完整 smoke 报告（18/18 checks passed；`real_data` 因数据未就绪被 skip）。 |
| `smoke/gpu_benchmark.json` | 最近一次 GPU 微基准（时延/显存/params）。 |
| `smoke/e2e/` | `--e2e` 的合成数据、训练 run 目录、eval JSON、日志（**只在合成数据上**；不涉及真实 test）。 |
| `smoke/checkpoints/` | smoke 的 save-load 临时 checkpoint。 |

`smoke_e2e/` 是 e2e 调试时的临时目录，已删除/不需要；正式证据看 `smoke/`。

## 2. 环境（env）

必须使用 stgcn conda 环境的解释器（PATH 上的 `python` 是 Windows Store 占位符，没有输出）：

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
Set-Location D:\kuangshan\mlp_work
& $py --version
```

本次验证环境（来自 `smoke_report.json` 的 `environment`）：

- Python 3.12.13；PyTorch 2.13.0+cu126（CUDA 12.6，`cuda.is_available()=True`）
- numpy 2.5.1；scikit-learn 1.9.1（指标计算用 sklearn；训练循环是纯 numpy/torch）
- GPU：NVIDIA GeForce RTX 4070 Laptop GPU（总显存 8,585,216,000 B；共享机器上另有 ST-GCN 调参任务时测的时延）
- 依赖：`torch`、`numpy`、`scikit-learn`（没有新增依赖，没有改 conda env）

环境变量：无需额外 env。脚本启动时会 `os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')`（CUDA 确定性用）；线程数用 CLI `--num-threads N` 控制，`--device auto|cpu|cuda|cuda:N` 控制设备；如需限定 GPU 可用常规的 `CUDA_VISIBLE_DEVICES`。

## 3. 数据契约（只读，不重做标准化）

输入目录默认 `D:\kuangshan\data\mlp_dslmf_v1\`（可用 `--data-dir` 覆盖），由 mlp-data 生成：

- `features.npy`：`float32 (28284, 56)`；每行 = 14 关节 × 4 通道，**`index = joint * 4 + channel`**
- 每关节 4 通道顺序：`[x_std, y_std, confidence, valid_mask]` → `conf_index=2, mask_index=3`，读取顺序实际以 `dataset_meta.json` 的 `channels` 为准并写入 `run_config.json`
- `labels.npy`：`int64 (28284,)`，0..7，对应 `dataset_meta.json.class_names`：`walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over`
- `splits.json`：`{train:[...], val:[...], test:[...]}` 行索引（互斥、覆盖全部行）；split 按 clip 分组；**train 子命令只加载 train、val 两段数组，不加载 test**（fancy-index 才读对应行）
- `dataset_meta.json`：`class_names`、`channels`、`num_joints`、`valid_mask_definition`、`standardization`、`stats`、`build_version` 等；`samples.jsonl` 与 features 同序（脚本不读）
- `x_std`/`y_std` 已是**只用 train 统计量**预标准化的结果。`train_mlp.py` 不拟合任何归一化器（`run_config.normalization.refit = false`），类别权重也只从 train labels 计算；val/test 不参与任何拟合。

**易错点（本仓库已按此实现）**：`conf_index` / `mask_index` 是**每个关节 4 通道块内的下标**（0..3），不是 56 列的扁平下标。要先把 `(N,56)` reshape 成 `(N,14,4)`，再取 `[..., conf_index]` / `[..., mask_index]`。

## 4. 模型（`model_mlp.py`）

两个模型的 `forward(x)` 默认返回 **softmax 概率 (B,8)**；需要 logits（训练 CE）时用 `forward_logits(x)`。输出的只有 8 类行为概率，**没有 risk/危险分数**；置信度只用于 M1 的注意力先验。

### M0 — 基线 MLP（16,456 params）

`56 → Linear(128) → BN1d → ReLU → Dropout → Linear(64) → BN1d → ReLU → Dropout → Linear(8)`；`--dropout p1,p2` 默认 `0.3,0.2`（分别作用于 128 之后 / 64 之后）。可选 label smoothing 与 class-weighted CE 在损失端配置。

### M1 — 置信度门控关节注意力 MLP（4,009 params，默认配置）

1. `x (B,56) → reshape (B, 14, 4)`；`valid = feat[..., mask_index] > 0.5`。无效关节在进编码器前清零（`torch.where`），不参与表示。
2. 共享关节编码器（同一组权重，逐关节）：`Linear(4, d) → ReLU → Linear(d, d) → ReLU`，默认 `d=32`，得到 `h_v`；可选 `--use-joint-embedding` 加可学习的关节 index embedding（默认关）。
3. 注意力：`score_v = attn_score(h_v)`（线性标量）；`score_v += log(clamp(conf_v,0,1) + eps)`，`eps` 默认 `1e-6`；只对 valid 关节做 masked softmax。`--attention-bias none` 去掉显式 `log(conf+eps)` 项作为消融（此时 conf 仍会作为 4 维输入通道经共享编码器影响 `h`；消融只是去掉显式偏置，smoke 用固定 `h` 单独验证了这一点）。
4. 聚合：`agg = Σ_v attn_v · h_v`（d 维）→ Dropout(0.3) → `Linear(d, 64)` → BN → ReLU → Dropout(0.2) → `Linear(64, 8)`。`--hidden-dim` 可调 64。
5. **全无效 mask 的安全 fallback**：`softmax` 前用 `-1e9` 掩蔽，权重乘 `valid`，分母 `clamp_min(1e-12)`；全无效行 `attn ≡ 0`、`agg ≡ 0`，不发 NaN，`forward` 仍是合法的 8 类 softmax 概率。smoke 对 `all_invalid` 以及 `bias=conf/none × joint_embedding on/off` 全部覆盖。

参数规模：M0=16456；M1(默认)=4009；M1+joint_embedding=4457。`--attn-dim/--hidden-dim` 改变时会变化（`run_config.param_count`/`model_config` 记录）。

## 5. 训练 CLI

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
Set-Location D:\kuangshan\mlp_work

# M0 基线（示例；尚未运行正式训练）
& $py train_mlp.py train --variant M0 --seed 42 --epochs 60 --batch-size 128 `
    --lr 0.001 --weight-decay 0.0001 --dropout 0.3,0.2 `
    --class-weighting none --label-smoothing 0.0 `
    --out-dir runs\M0_seed42 --device auto

# M1（默认 conf 偏置, d=32, hidden=64, 不带 joint embedding）
& $py train_mlp.py train --variant M1 --seed 42 --epochs 60 --batch-size 128 `
    --lr 0.001 --weight-decay 0.0001 --dropout 0.3,0.2 `
    --out-dir runs\M1_seed42 --device auto

# 可选消融/配置（在基线命令上追加）
#   --attention-bias none                 # 去掉 log(conf+eps) 偏置
#   --use-joint-embedding                 # 加关节 index embedding
#   --class-weighting mild | balanced     # 只按 train 标签加权
#   --label-smoothing 0.1
#   --optimizer adam | adamw              # 默认 adamw
#   --patience 10                         # 以 val Macro-F1 做 early stopping（默认 0=关）
#   --grad-clip 1.0                       # 默认 0=关
#   --device cpu | cuda | cuda:0 | auto
```

省略 `train` 子命令也可以（`python train_mlp.py --variant M0 ...` 会被当作 train）。

关键参数（默认值）：`--epochs 60`、`--batch-size 128`、`--lr 1e-3`、`--weight-decay 1e-4`、`--dropout 0.3,0.2`、`--class-weighting none`、`--label-smoothing 0.0`、`--optimizer adamw`、`--seed 42`、`--device auto`、`--deterministic`（默认开，可 `--no-deterministic`）；`--out-dir` 默认 `mlp_work/runs/<variant>_seed<seed>`。

`--class-weighting`（numpy 实现，`compute_class_weights(y_train)` 可单独复用）：`none`: 全 1；`balanced`: `w_c = N/(C·n_c)`；`mild`: `sqrt(balanced)`；只用 train labels（缺失类权重 0）；`run_config.class_weighting` 记录 counts/weights/formula。

每 epoch（train/val 都记）写入 `history.csv`（209 列）：`epoch,time_sec,lr,is_best,{train,val}_loss,{train,val}_accuracy,{train,val}_macro_precision,{train,val}_macro_recall,{train,val}_macro_f1,{train,val}_weighted_f1`，以及每类的 `{train,val}_{precision,recall,f1,support}_{0..7}` 和 `{train,val}_cm_{i}_{j}`（8×8；sklearn）。`train_loss` 是该 epoch 训练目标均值（按 `--class-weighting`/`--label-smoothing` 的 weighted CE）；`train_eval_loss` 与 `val_loss` 是普通未加权 CE（epoch 末、eval 模式）。指标用 sklearn：`accuracy_score`、`f1_score(..., average='macro')`、`precision_recall_fscore_support(zero_division=0)`、`confusion_matrix(labels=0..7)`。

**模型选择**：每个 epoch 之后按 **val Macro-F1** 选 best；平手时取 val_loss 更低者；再平手保留更早 epoch。best 与 last checkpoint 均保存，最后 `metrics.json` 记录 `best_epoch/best_val/last_val/...`。`--patience N`（默认 0=关）仅用 val Macro-F1 早停。

输出目录（`--out-dir`）内容：

- `run_config.json`：variant、全部 args、数据文件 sha256、dataset/meta 摘要、`normalization.refit=false`、split_checks、train/val profile、class_weighting、model_config、param_count、optimizer、seed、device、environment、`test_evaluated:false` 等
- `history.csv`：逐 epoch 的全部指标（见上）
- `metrics.json`：best_val/last_val 的完整 sklearn metrics（Accuracy、Macro/P/R/F1、per_class、8×8 confusion_matrix、loss）、best_epoch、`status`、`test_evaluated:false`、`test_untouched:true`
- `best_model.pth`、`last_model.pth`：checkpoint（含 state_dict、model_config、variant、epoch、val 指标等；由 `load_checkpoint`/`model_from_checkpoint` 复用）

`--out-dir` 已存在且非空时默认**拒绝**（报错含 `not empty`），避免覆盖；要覆盖必须显式 `--overwrite`（只清理已知 MLP 产物）。**train 不会自动评估 test**；`run_config`/`metrics` 显式标记 `test_evaluated=false`，`smoke` 已验证 train 后目录中无 `eval_*` 文件。

## 6. 独立评估 CLI

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
Set-Location D:\kuangshan\mlp_work

# val（默认 --which best）
& $py train_mlp.py eval --run-dir runs\M0_seed42 --split val --save-predictions

# test：仅在明确需要/用户授权时执行（不会由 train 自动触发）
& $py train_mlp.py eval --run-dir runs\M0_seed42 --split test --save-predictions

# 评 last / 指定 checkpoint
& $py train_mlp.py eval --run-dir runs\M0_seed42 --which last --split val
& $py train_mlp.py eval --checkpoint runs\M0_seed42\best_model.pth --split val --out my_eval.json
```

默认输出 `eval_<split>.json` 到 run 目录（非 best 时为 `eval_<split>_<ckpt-stem>.json`）；含 split、variant、checkpoint、checkpoint_epoch、n_samples、完整 metrics（同 metrics.json 的 best_val 结构：accuracy/macro_f1/per_class/confusion_matrix/loss 等）、`explicit_eval:true`。`--save-predictions` 额外写 `eval_<split>_predictions.npz`（`probs` (B,8)、`y_true`、`y_pred`、`row_indices` 原始 split 行索引）。eval 只读取指定 split；`--data-dir` 默认取 `run_config.json` 的 data_dir。

## 7. Smoke 验证（已跑，只做小测试；不是正式训练）

命令（完整版：合成前向/反向 + mask 消融 + GPU 微基准 + `--e2e`；真实数据就绪时会自动加做 1 batch 1 step）：

```powershell
Set-Location D:\kuangshan\mlp_work
& 'D:\anaconda3.5\envs\stgcn\python.exe' smoke_mlp.py --e2e --out-dir smoke
# 只做快速合成检查（无 GPU bench）：
& 'D:\anaconda3.5\envs\stgcn\python.exe' smoke_mlp.py --skip-gpu --skip-real --out-dir smoke
# 数据未就绪时可 --skip-real 强制跳过；不传则缺文件时自动 skipped（不会报错）
```

最近一次结果（`smoke/smoke_report.json`，generated 2026-12-24T11:27:46Z / 北京时间 19:27；device=cuda）：

- **status=passed，18/18 checks passed**；`real_data.status=skipped`（当时 `data/mlp_dslmf_v1` 只有 `_scratch`）。
- 基础 8 项：`param_counts_and_architecture`、`synthetic_forward_backward`、`eval_softmax_contract`、`m1_masking_all_invalid_ablation`、`checkpoint_roundtrip`、`determinism_cpu`、`cli_help`、`gpu_microbenchmark`。
- e2e 10 项：`e2e/dataset_contract`、`e2e/m0_train_artifacts`、`e2e/m0_determinism_repeat`、`e2e/refuse_nonempty_outdir`、`e2e/overwrite_rerun_ok`、`e2e/eval_val_matches_best`、`e2e/eval_test_synthetic_only`、`e2e/eval_last_checkpoint`、`e2e/m1_train_artifacts`、`e2e/m1_eval_val_matches_best`。

基础检查覆盖：`8×8` softmax 输出 & 行和 1；合成 forward/backward 有限；全无效 mask 的前向有限、attention 全 0；mask 外关节扰动不影响输出（仅 valid 关节扰动会改变）；无效关节注意力恒 0；`bias=conf` 时 `_attention(h_fixed, conf)` 与翻转 conf 有差异、`bias=none` 时差 ≤1e-8 且等于不加 `log(conf+eps)` 的 masked softmax；save-load 概率一致；同 seed CPU 确定性；参数量与结构；GPU 微基准。

**`--e2e` 说明**：在 `smoke/e2e/synthetic_data/` 生成 480 行合成数据（8 类×60；320 train / 80 val / 80 test；含 6% 全无效、24% 部分无效、conf U(0.25,1)；**这是合成的临时数据，不是真实数据**），然后用 `train_mlp.py` 真 CLI 在 CPU 上跑 2 epoch：M0 训练→产物校验→同 seed 重跑一致→非空 out-dir 拒绝→`--overwrite` 一致→eval val 与 best_val 对齐→eval --split test（仅合成 test）→eval last；M1 训练→eval val 与 best_val 对齐。M0 best val Macro-F1=0.9125；M1 2 epoch val Macro-F1=0.0501（短训近随机，仅用于跑通管线；另做过 100 epoch 合成探针 val Macro-F1≈0.54，说明 M1 在该合成数据上能学但慢，**不能当作真实数据结论**）。

**e2e 发现并修复的问题**（仅 `train_mlp.py` 训练前 profile 阶段）：`mask_index/conf_index` 被误当扁平列下标 → 已改为 reshape `(N,14,4)` 后取通道；同时 `run_config.args` 不再保存不可复现的 `func` 对象。修复后 18/18 通过。

### GPU 微基准（`smoke/gpu_benchmark.json`，batch=256，eval 20 iters，train step 10 iters）

| variant | params | params_bytes | eval batch256 ms | per-sample ms | batch1 ms | train step ms | eval peak alloc B | train peak alloc B | train peak reserved B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | 16,456 | 67,376 | 2.5821 | 0.010086 | 2.5091 | 10.9693 | 67,509,760 | 68,099,584 | 69,206,016 |
| M1 | 4,009 | 16,556 | 6.2089 | 0.024254 | 6.0224 | 18.7435 | 68,310,016 | 69,156,352 | 71,303,168 |

注：测时机器上同时有 ST-GCN 调参任务，时延会有波动（前一次空载跑的 train step 为 M0 16.72ms / M1 11.76ms）；`allocated_after_model_bytes` 约 67.2MB 包含 CUDA context/缓存开销，不是纯权重显存；train peak 已含 optimizer/activations。GPU：RTX 4070 Laptop，总显存 8.59GB；**还没跑真实 GPU 训练**，这些只是小测。

## 8. 已知限制 / 注意事项

- **尚未正式训练**：没有任何真实 val/test 指标；不要在汇报中把 smoke 的合成指标当结果。等用户确认后再跑正式训练与 test 评估。
- 单帧 MLP 不建模时序（T=1）；M1 只是在 14 个关节之间做注意力，不是 ST-GCN 的时空建模。
- 置信度只进入 M1 的注意力先验（以及作为 4 维输入通道的一部分），**不产生 risk/危险分**；风险判定策略由上层另配。
- M1 的 `--attention-bias none` 是“去掉显式 `log(conf+eps)` 项”的消融；conf 仍会经共享编码器影响 `h`（已在 smoke 中用固定 h 区分验证）。若希望 conf 完全不影响 attention，需要改模型（当前没有该模式）。
- 全无效样本在 M1 中 attention/聚合向量为 0，后续仍经 BN/Linear 得到常量 logits → softmax 合法且无 NaN；训练态 BN 对全 0 行的统计行为依 batch，但已验证不 NaN、梯度有限。M0 对全无效行没有特殊处理（不依赖 M1 的 mask；输入全 0 时同样有限）。
- `--class-weighting balanced` 可能降低 Accuracy（换 Macro-F1），建议固定 seed 做对比；类别权重与 label smoothing 只影响 train 目标，train_eval_loss/val_loss 是普通 CE。
- 确定性：CPU e2e 已验证同 seed 两次训练的 history（除 time_sec）逐列一致；GPU 下的完全确定性未在 e2e 验证，默认开启 `torch.use_deterministic_algorithms`/cudnn deterministic，但 cuBLAS 确定性设置在共享 GPU 上仍可能受环境/非确定性算子影响。
- GPU 微基准的 `eval_batch_ms` 是同步后 wall time；含 context 开销的显存数字是 `torch.cuda.max_memory_allocated/reserved` 读数，仅供相对参考。
- 数据就绪后请重跑带 real 的 smoke：`check_real_data` 会用 train 随机 ≤64 行，M0/M1 各 forward+CE+backward+AdamW 一步（验证梯度有限、M1 attention 无效位为 0、行和≈1），**不评估 val/test，不做多 epoch**。
- `data/` 不重标准化、不重划分；本脚本不修改 dataset 文件（run_config 记录 sha256 便于复现）。`samples.jsonl` 不读。

## 9. 下一步（等用户确认后才做）

1. 数据 ready 后：跑 `smoke_mlp.py --e2e --out-dir smoke`（自动含 real one-batch）→ 预期 19/19 passed。
2. 用户确认后正式训练：M0/M1 各 3 个 seed（42/43/44）先跑 E0/E1 对照；再按需加 `--class-weighting mild/balanced`、`--label-smoothing 0.1`、`--attention-bias none`、`--use-joint-embedding` 消融；按 val Macro-F1 选模型，test 只在最后显式 `eval --split test`。
3. 汇报时明确：单帧 MLP 仅作轻量基线；置信度不用于风险分；结果以真实数据的 val/test 为准。

---
生成：mlp-code（task-7）；可复现证据：`smoke/smoke_report.json`、`smoke/gpu_benchmark.json`。
