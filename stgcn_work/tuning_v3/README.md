# STGCN tuning_v3 — 防过拟合调参训练入口

本目录是 STGCN `B0/C1/C2` 之外的调参扩展：**不改源数据、不覆盖现有 runs/deliverables、不做正式多折训练**。
代码只新增到 `stgcn_work/tuning_v3/`；旧入口做了两处向后兼容的最小增量（原文件备份为 `.orig`，见第 2 节）。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `train_tune.py` | 新训练入口。支持 label smoothing、mild/balanced class weighting、训练期 augmentation、dropout、C1N/C2N reliability 归一。保持旧输出契约。 |
| `augment_tuning.py` | 纯函数增强：水平镜像+左右关键点交换、bbox 归一尺度高斯抖动、有效关节整点置零；可注入 generator/seed。 |
| `model_tuning.py` | `C1N/C2N` 别名解析、mild/balanced 权重、组装 tuned model / model_config。 |
| `test_tuning.py` | 9 个 CPU 合成小批测试，纯 stdlib assert；直接 `python test_tuning.py`。本环境未安装 pytest（试跑 `-m pytest` 报 No module named pytest），因此验证走直接脚本。 |
| `folds/fold0..2/` | 由 tuning-cv 生成的三折数据（本任务只使用 fold0 做 1 epoch smoke，未做多折正式训练）。 |
| `cv_folds.json`、`build_cv_folds.py` | tuning-cv 的分折结果/构建脚本。 |
| `smoke/fold0_C1N_seed43_ep1/` | 唯一真实数据 smoke 产物（1 epoch，非正式结果）。 |

## 2. 与旧入口的兼容性（已备份 .orig）

| 文件 | `.orig` SHA-256 | 当前 SHA-256 |
|---|---|---|
| `stgcn_work/model_variants.py` | `2FE48972D70F11027DDCF03EEDC0A6D1B8AC71A33DF3A5A67099C673AF6223B7` | `FF3FA52361B28A467488B039B6331E565FC97C7A10CE7E2C9CE5201BF5913A2C` |
| `stgcn_work/train_eval.py` | `DAC1C175961F8B555CEA25AB34EBB5C1B42F555F073926ECF8E5B4E5EB0132A9` | `5F55188E8B00F70EEFCC235DF0CF0FE7D3FBB40FF0B799355986836BF06AE0BD` |

备份位于同目录：`stgcn_work/model_variants.py.orig`、`stgcn_work/train_eval.py.orig`。

改动范围：
- `model_variants.py`：新增 `RELIABILITY_MODES` 与 `normalized_reliability_from_input`；`ConfidenceAwareSTGCN`/`build_model`/`model_config` 只增加默认 `reliability_mode='raw'` 及可选 `dropout` 记录。默认路径计算图不变；`model_config` 仅在非默认时写入 tuning 键，旧 payload 完全不变。
- `train_eval.py`：仅 `evaluate_checkpoint` 读取新增的 `reliability_mode`/`dropout`/`label_smoothing`（旧 checkpoint 缺省等价 raw/0/0），以便旧 eval 路径能重载 tuning checkpoint；旧 `--mode train` 训练循环、旧 parser 默认值、旧 `--mode eval` 的 test 流程未改。
- 旧 `stgcn_work/runs/formal_v2/*` 与任何现有 deliverables 均未写入。

默认参数与旧训练一致：`variant=B0, seed=42, epochs=30, bs=32, lr=1e-3, wd=1e-4, optimizer=adamw, class_weighting=none, label_smoothing=0, dropout=0, augment=False, reliability_mode=raw`。
合成 toy fold 上 `test_baseline_matches_old_train_eval` 已比对旧 `train_eval.py --mode train` 与新入口 B0：history/最佳指标一致，best state_dict 最大绝对差 0（断言阈值 1e-7），可复现旧行为。

## 3. folds 与数据约定

- `fold0`：train 1286 / val 650，train 类计数 `[142,251,601,31,41,199,16,5]`，val `[70,123,295,3,20,97,36,6]`；fold1/fold2 由 `tuning-cv` 提供。每折只有 train/val，**没有 test 文件**，训练不读 test。
- `--fold-dir` 指向 `.../tuning_v3/folds/fold0` 即可（内部直接用 `train_eval.load_split`）。`--data-dir` 等价，旧默认 data-dir 不传也仍可工作。两者同时给出必须指向同一目录，否则报错。
- 每折的 `x_std=(x_norm-mean_x)/std_x` 使用该折 train valid 点 refit 的统计量（`dataset_meta.json` 的 `coordinate_normalization.standardization_train_only`）。增强/镜像必须用当前折的这份 stats 做反标准化，不能硬编码 v2 旧 stats。
- 通道 `[0,1,2,3]=[x_std,y_std,confidence,valid_mask]`，形状 `(N,4,8,14,1)`，8 类名字来自 `dataset_meta.json`。

## 4. 新选项语义

| CLI | 默认 | 语义 |
|---|---|---|
| `--label-smoothing FLOAT` | 0.0 | `nn.CrossEntropyLoss(label_smoothing=F)`；与 weighted CE 同时可用；要求 `[0,1)`。 |
| `--class-weighting none\|mild\|balanced` | none | none→unweighted。mild→本折 **train** 计数取 `n_c^-0.5`，present 类 mean 归一为 1，缺席类 0。balanced→旧公式 `n/(K n_c)`，缺席类 0。 |
| `--augment` | off | 只对 train batch（在转 device 前）依次做：逐窗 p=.5 水平镜像（整4通道按 `(0,1)(2,3)(4,5)(6,7)(8,9)(10,11)` 交换；x 先反标准化到 bbox 坐标、取负、再用本折 stats 标准化；无效点保持全0），p=.05 将每个有效关节的4通道整点置0，再对 x/y 加 σ=.01 高斯噪声（**bbox 归一坐标尺度**，反标准化后加噪再标准化，仅 valid）。**验证不增强**。 |
| `--dropout FLOAT` | 0.0 | 传入官方 `st_gcn` 的 dropout，要求 `[0,1)`。**官方 Model 用 kwargs0 强制首层 st_gcn dropout=0**；实测 B0 共10个 Dropout：首个 p=0，其余9块 p=F。即 --dropout 只作用于后9块，不是全部10块。 |
| `--reliability-normalized` | off | C1/C2 每窗归一 reliability：`m=valid_mask, r=m*conf, mu=sum(r)/sum(m)`（等价 valid 上均值），`q=clip(r/(mu+eps),0,2.5)`，`rtilde=m*(0.2+0.8*q)`；用它替代原 r 送入 dynamic adjacency（C2 还用于 reliable pooling）。无新增可学习参数。全无效或全 conf=0 窗安全：mu=0→rtilde=0 或 `0.2*m`。B0 使用它报错。 |
| `--variant B0\|C1\|C2\|C1N\|C2N` | B0 | `C1N = C1 + normalized reliability`，`C2N = C2 + normalized`；也接受 `--variant C1 --reliability-normalized`。 |

其他旧选项保留：`--seed --epochs --batch-size --lr --weight-decay --out-dir --device --optimizer {adamw,sgd} --momentum --nesterov --grad-clip --deterministic/--no-deterministic --c1-norm-axis {neighbor,outgoing} --c1-eps`。
`--out-dir` 省略时默认 `tuning_v3/runs/<auto tag>`（如 `C1N_seed43_ls0.1_mild_aug_dropout0.3_wd0.0002_lr0.0005_ep10_bs16`）。auto tag 不含 optimizer/grad-clip/c1-eps，推荐正式跑显式指定 `--out-dir`。已有非空目录未给 `--overwrite` 会 `FileExistsError`；`--overwrite` 只是允许写入（不清理旧文件），建议每次用新目录。

## 5. 确切 CLI 示例（PowerShell）

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
$tt = 'D:\kuangshan\stgcn_work\tuning_v3\train_tune.py'
$f0 = 'D:\kuangshan\stgcn_work\tuning_v3\folds\fold0'
$runs = 'D:\kuangshan\stgcn_work\tuning_v3\runs'

# 1) baseline（旧默认 B0，默认30 epoch）
& $py $tt --fold-dir $f0 --variant B0 --seed 43 --out-dir $runs\B0_seed43

# 2) label smoothing
& $py $tt --fold-dir $f0 --variant B0 --seed 43 --label-smoothing 0.1 --out-dir $runs\B0_seed43_ls0.1

# 3) mild class weighting
& $py $tt --fold-dir $f0 --variant B0 --seed 43 --class-weighting mild --out-dir $runs\B0_seed43_mild

# 4) train-only augmentation
& $py $tt --fold-dir $f0 --variant B0 --seed 43 --augment --out-dir $runs\B0_seed43_aug

# 5) C1N = C1 + normalized reliability（无新参数）
& $py $tt --fold-dir $f0 --variant C1N --seed 43 --out-dir $runs\C1N_seed43

# 6) C1N 组合配置（mild + LS + aug + dropout）
& $py $tt --fold-dir $f0 --variant C1N --seed 43 --label-smoothing 0.05 --class-weighting mild --augment --dropout 0.1 --out-dir $runs\C1N_seed43_ls0.05_mild_aug_dropout0.1

# 7) C2N 或 C1 + flag 两种等价写法
& $py $tt --fold-dir $f0 --variant C2N --seed 43 --out-dir $runs\C2N_seed43
& $py $tt --fold-dir $f0 --variant C1 --reliability-normalized --seed 43 --out-dir $runs\C1N_alt_seed43

# 8) --data-dir 亦可（等价 --fold-dir）
& $py $tt --data-dir $f0 --variant C1N --seed 43 --class-weighting mild --out-dir $runs\C1N_data_dir

# 9) 本次真实 1-epoch smoke 的原命令（已执行，输出在 tuning_v3/smoke/）
& $py $tt --fold-dir $f0 --variant C1N --seed 43 --epochs 1 --batch-size 32 --device cpu `
  --label-smoothing 0.05 --class-weighting mild --augment --dropout 0.1 `
  --out-dir 'D:\kuangshan\stgcn_work\tuning_v3\smoke\fold0_C1N_seed43_ep1'
```

## 6. 输出契约与测试证据

每次训练输出到 `--out-dir`：`run_config.json`、`history.csv`（旧13列）、`metrics.json`、`best_model.pth`、`last_model.pth`。best 仍按 val MacroF1（相同则 val loss 小者）选择；train/eval 数值与旧实现同口径。
新字段：`run_config.json`/`metrics.json` 有 `entrypoint, variant,variant_label,variant_requested,reliability_mode,reliability_normalized,label_smoothing,dropout,augment,augment_config,class_weighting,class_weights,criterion` 等；checkpoint 同样携带，`train_eval.evaluate_checkpoint` 可重载。
训练结束自动用 `evaluate_checkpoint(best)` 重算 val 并校验 `max_abs_diff<=1e-6`（写 `reload_check`）。

测试（2026-12-24，CPU）：

```text
[PASS] test_cli_defaults_and_validation (0.01s)
[PASS] test_label_smoothing_ce (1.36s)
[PASS] test_class_weighting_mild_balanced (0.00s)
[PASS] test_hflip_mirror_contract (0.00s)
[PASS] test_augmentation_contract (0.00s)
[PASS] test_reliability_normalized_values (0.00s)
[PASS] test_c1n_forward_backward_and_variants (0.24s)
[PASS] test_train_tune_end_to_end_augmented_c1n (1.78s)
[PASS] test_baseline_matches_old_train_eval (0.88s)
[test_tuning] ALL 9 TESTS PASSED in 4.27s
```
运行：`& 'D:\anaconda3.5\envs\stgcn\python.exe' D:\kuangshan\stgcn_work\tuning_v3\test_tuning.py`。环境没有 pytest（`No module named pytest`），故未做 pytest 采集，只跑上面的直接脚本并通过。
覆盖：LS CE finite/weighted；mild 权重公式/均值1/缺席类/balanced；hflip 交换+反标准化+无效点；增强确定性、eval 不增强、shadow 计数；reliability 合法值/全0/mean1/C1N backward 参数梯度 finite nonzero；toy fold C1N 全组合端到端、两次重复 state_dict 完全相等；旧 B0 新入口对旧 train_eval 数值等价。

真实数据 smoke（**只 1 epoch / fold0 / seed43，所有新选项开启，不是正式结果**）：

```text
variant=C1N seed=43 device=cpu train=1286 val=650 params=2631328
class_weighting=mild label_smoothing=0.05 dropout=0.1 augment=True
epoch 001/1 | train loss=2.0813 acc=0.4362 macro_f1=0.1967 | val loss=1.9592 acc=0.5000 macro_f1=0.1844 | 7.92s *best*
done in 10.6s | best epoch=1 val macro_f1=0.1844 val acc=0.5000 val loss=1.9592 | reload_match=True (max_abs_diff=0.00e+00)
```

产物：`tuning_v3/smoke/fold0_C1N_seed43_ep1/{run_config.json,history.csv,metrics.json,best_model.pth,last_model.pth}`（每个 .pth 10,610,813 字节）。`run_config.data.test_split_read_by_training=false`，val 未被增强。

## 7. 风险/注意

- **dropout 首层无效**：官方 `Model` 的 `kwargs0` 把第一层 st_gcn 的 dropout 去掉；`--dropout` 仅在其余9块生效。要首层也 dropout 需改官方结构（未改，以免破坏 B0 语义）。
- **C1/C2 的输入梯度**：无效关节 mask=0 使 `sqrt(r_v*r_w)` 的导数奇异，`loss.backward()` 后 `x.grad` 可为 NaN；模型**参数梯度经验证全部 finite 且非零**，训练只更新参数，不受影响。不要把 C1/C2 的输入梯度用作显著性/归因。
- **增强仅对 train**：`_run_train_epoch_tuned` 的 augment_fn 仅在训练循环传入；val 用 `_run_eval_epoch`（no_grad）直接读原数组；`evaluate_checkpoint` 也不增强。
- **可复现性**：增强用独立 `torch.Generator` seed=`seed+1000003`，不消耗全局RNG；toy 端到端两次同配置 runs state_dict 用 `torch.equal` 完全一致，指标一致。真实 smoke 只跑一次，未验证 CUDA 确定性；`--deterministic` 默认开，CPU 上可复现。
- **mild 权重** 用本折 train 的 `np.bincount`，仅 present 类归一均值1、缺席类权重0；不要用 val 或全数据算权重（本实现没有）。
- **未做正式多折**：仅 fold0 1 epoch smoke；fold1/fold2 由 tuning-cv 提供，尚未由本入口训练。`run_config.json` 的 `test_split_read_by_training=false`，源数据未动，原有 runs/deliverables 未改。
- `--out-dir` 的 `--overwrite` 不删除旧文件；复用目录可能残留旧产物，正式实验请用全新目录。