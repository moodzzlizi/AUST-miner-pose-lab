# 复现说明指南

> **v2.0.0 完整便携版快速入口（2026-12-26）**：不想安装 Python/Conda 的读者，请在 [GitHub Release v2.0.0](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0) 下载全部分卷，合并并解压后双击根目录 `启动软件.exe`。包内自带 Python 3.12、CUDA torch、MMPose、检测器和权重；下文第 2 节的环境安装仅用于从源码复现/训练。

> 课题：矿工姿态估计与不安全行为识别系统设计（课程设计）  
> 仓库：<https://github.com/moodzzlizi/AUST-miner-pose-lab>  
> 适用对象：希望复核最终选型、重新训练或从原始数据重建骨架与行为数据的同学。  
> 基准日期：2026-12-25。数值和模型选型以本文链接的冻结报告、JSON 和权重为准；提交以 Git HEAD 为准。

本指南不是“重新设计一次实验”的方案，而是说明**当前已经选定的结果怎样看懂、怎样运行、怎样重建**。实验协议在候选结果产生前已冻结，见 [`research_v2/protocol/PROTOCOL.md`](../research_v2/protocol/PROTOCOL.md)。不要为了复现“更漂亮的数字”而改动折划分、测试集或门限。

## 1. 先用一页看懂最终方案

系统是两级流水线：**人员检测 → RTMPose-M 14 点姿态 → 行为分类 → 前端展示**。

| 分支 | 输入单位 | 行为分类模型 | 部署时的成员数 | 说明 |
|---|---|---|---|---|
| 照片 | 一张图中的一个检测框 | **MLP M0**（本项目自建） | 3 个全量 refit 种子平均 | 单帧没有时间轴，不走 STGCN |
| 视频 | 同一轨迹的 T=8 个连续骨架窗口，4 通道 × 14 点 | **ST-GCN B0**（官方模型结构，4 通道输入） | 3 种子 × 3 折 = 9 个 | 每折先按该折训练集统计量标准化，再对 softmax 求平均 |

- 可先看 [`research_v2/final/FINAL_REPORT.md`](../research_v2/final/FINAL_REPORT.md) 和 [`final_summary.json`](../research_v2/final/final_summary.json)。最终权重在 [`research_v2/final/deliverables/`](../research_v2/final/deliverables/)。
- 演示输入/输出与启动方式：[`miner_system/README.md`](../miner_system/README.md)、[`miner_system/DEMO_REPORT.md`](../miner_system/DEMO_REPORT.md)、[`miner_system/miner_demo/model_card.json`](../miner_system/miner_demo/model_card.json)。
- 原始 CrowdPose、DsLMF+ 图像和 YOLO 标签**不随 Git 仓库分发**。仓库内有清洗后的派生输入特征、训练/评估代码、权重、报告和 20 张照片 + 20 个短视频演示样本。
- 本文中 PowerShell 的 `$py` 指本机训练环境解释器。若只是看报告或跑 Demo，不需要重新训练。

## 2. 最快复核路径：运行现有 Demo

### 2.1 获取代码与运行时

```powershell
$py = "D:\anaconda3.5\envs\stgcn\python.exe"
cd D:\kuangshan\miner_system
& $py -m unittest discover -s miner_demo/tests -t . -v
.\start_demo.cmd
# 打开 http://127.0.0.1:8000/ ，用 demo_samples 中的图片或视频上传
```

- **首选完整便携版**：[GitHub Release v2.0.0](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0) 自带 Python/CUDA 环境和全部推理依赖（约 5.9 GB 解压），解压后双击 `启动软件.exe` 即可；无需执行下文安装。
- 如果只在源码仓库工作：Git checkout 已包含模型权重、源码与派生特征，但**不包含** `.vendor` 目录与 `.torch_home` 检测器缓存（由 `.gitignore` 排除）。已有 Python 3.12 + CUDA 环境时可用下方历史 v1.1.0 离线依赖包补齐这些目录。
- **仅补依赖目录（旧 v1.1.0，不含 Python 运行时）**：下载历史离线包：<https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v1.1.0>。它是 5 个分卷（part001–part004 各 67,879,052 字节，part005 为 67,879,049 字节），下载后放在同一目录并连接，再解压到工作区。该刷新包已包含本指南、README 与六个真实 GitHub 目录链接。

```powershell
copy /b miner_demo_offline_20261225.zip.part001+miner_demo_offline_20261225.zip.part002+miner_demo_offline_20261225.zip.part003+miner_demo_offline_20261225.zip.part004+miner_demo_offline_20261225.zip.part005 miner_demo_offline_20261225.zip
# 完整 zip 应为 339,395,257 字节，SHA256 97de74b0e6dd4e49eb1dd44f80aa973e9e9aba8acf43dcdc2535a21f2fd67cc6
# 先备份自己的文件，再把 zip 的 miner_system/.vendor、.torch_home 等目录合并到工作区；具体布局见离线包内说明
```

- 离线包**不含 Python / Conda 本体**，仍需本机 Python 3.12 + CUDA wheel 环境。离线包和 demo 的完整环境要求见 [`miner_system/OFFLINE_README.md`](../miner_system/OFFLINE_README.md) 与 [`miner_system/README.md`](../miner_system/README.md)。
- 20 张照片 + 20 个短视频见 [`demo_samples/README.md`](../demo_samples/README.md)，它们是**同源演示样本，不是独立测试集**，不能用来报告准确率。

### 2.2 不启界面，直接验证推理接口

在 `miner_system` 目录执行（样例照片是 photo_01）：

```powershell
& $py -m miner_demo.cli image --input D:\kuangshan\demo_samples\photos\photo_01_0005075.jpg --out D:\kuangshan\demo_samples\_repro_photo.json
& $py -m miner_demo.cli video --input D:\kuangshan\demo_samples\videos\video_01_p214_210-233.mp4 --out D:\kuangshan\demo_samples\_repro_video.json
```

输出分为 `photo completed / partial / no_person` 或 `video insufficient_temporal / no_person` 等状态。行为概率、关键点置信度与演示启发式“提示危险分”是三件不同的事：危险分只是可配置的演示提示，不是安全裁定。

## 3. 三个模型的引用（报告可直接用）

> 说明：RTMPose 和 ST-GCN 是论文模型；本项目的 MLP M0 是自建基线，不应硬套一个不存在的“原始 MLP 论文”。如果报告只写核心模型，请引前两项；写创新点时再说明 M0 是本项目实现。

### 3.1 姿态估计：RTMPose-M

- **论文**：Tao Jiang, Peng Lu, Li Zhang, Ningsheng Ma, Rui Han, Chengqi Lyu, Yining Li, Kai Chen. *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose.* 2023. arXiv:2303.07399v2. DOI: <https://doi.org/10.48550/arXiv.2303.07399>；<https://arxiv.org/abs/2303.07399v2>。
- **代码**：MMPose，<https://github.com/open-mmlab/mmpose>，本项目使用 1.3.2。
- **本项目用法**：`rtmpose-m_8xb64-210e_crowdpose-256x192.py` + `rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth`。配置在 [`third_party/mmpose-main/.../rtmpose-m_8xb64-210e_crowdpose-256x192.py`](../third_party/mmpose-main/mmpose-main/configs/body_2d_keypoint/rtmpose/crowdpose/rtmpose-m_8xb64-210e_crowdpose-256x192.py)，权重在仓库根 `rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth`。
- 输入：检测框经 top-down 裁剪；输出：CrowdPose 的 14 个 2D 关键点，坐标单位是原图像素，每个点带 RTMPose 置信度。接口在 [`miner_system/miner_demo/vision/pose.py`](../miner_system/miner_demo/vision/pose.py) 的 `PoseEstimator`。
- **没有做**：没有重新训练 RTMPose，没有在 CrowdPose 上重算本项目 mAP/PCK/OKS。RTMPose 输出在本项目是**伪标签**，不是人工关键点真值。

### 3.2 骨架动作识别：ST-GCN

- **论文**：Sijie Yan, Yuanjun Xiong, Dahua Lin. *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition.* AAAI 2018, 32(1). DOI: <https://doi.org/10.1609/aaai.v32i1.12328>；arXiv:1801.07455；<https://ojs.aaai.org/index.php/aaai/article/view/12328>。
- **官方代码**：<https://github.com/yysijie/st-gcn>。本项目使用 [`third_party/st-gcn`](../third_party/st-gcn) 的 `Model`，增加了 CrowdPose-14 图和四通道输入（`x_std, y_std, confidence, valid_mask`）；结构为 2,631,328 个参数（单个网络，`T=8, V=14, M=1`）。
- 训练脚本与变体：`stgcn_work/tuning_v3/train_tune.py`、`stgcn_work/model_variants.py`；最终选型流程在 [`research_v2/stgcn/RESULTS_DENSE.md`](../research_v2/stgcn/RESULTS_DENSE.md)。
- 本项目的输入图和 14 点连接顺序见 `stgcn_work/prepare_data.py`、`stgcn_work/model_variants.py`；14 点包含头顶和颈部，颈部是中心点。

### 3.3 单帧行为分类：BaselineMLP M0（自建）

- **这不是论文原版模型**。它是本项目的 `BaselineMLP`：输入每帧每个实例 56 维（14 关节 × 4 通道）→ 128 → 64 → 8 类；`Linear-BN1d-ReLU-Dropout(0.3, 0.2)`；**16,456 个参数**。实现见 `mlp_work/model_mlp.py`。
- 如果报告需要 MLP 的方法引用，可以引其通用来源（而不是声称这些论文提出了本项目的架构）：
  - F. Rosenblatt. The perceptron: a probabilistic model for information storage and organization in the brain. *Psychological Review* 65(6):386–408, 1958. DOI: <https://doi.org/10.1037/h0042519>。
  - D. E. Rumelhart, G. E. Hinton, R. J. Williams. Learning representations by back-propagating errors. *Nature* 323:533–536, 1986. DOI: <https://doi.org/10.1038/323533a0>。
  - N. Srivastava et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR* 15(56):1929–1958, 2014. <https://jmlr.org/papers/v15/srivastava14a.html>。
  - S. Ioffe, C. Szegedy. Batch Normalization. arXiv:1502.03167, 2015. <https://arxiv.org/abs/1502.03167>。
  - I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). arXiv:1711.05101, 2017. <https://arxiv.org/abs/1711.05101>。
- 最终 MLP 使用 α=0.35 的训练折内过采样（权重 ∝ n_c^-0.35）；它不是模型结构的一部分，是训练策略。完整指标与局限见 [`research_v2/mlp/RESULTS_stage2.md`](../research_v2/mlp/RESULTS_stage2.md)。

### 3.4 三个模型的 BibTeX（可直接复制）

```bibtex
@article{jiang2023rtmpose,
  title   = {RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose},
  author  = {Jiang, Tao and Lu, Peng and Zhang, Li and Ma, Ningsheng and Han, Rui and Lyu, Chengqi and Li, Yining and Chen, Kai},
  journal = {arXiv preprint arXiv:2303.07399},
  year    = {2023},
  doi     = {10.48550/arXiv.2303.07399}
}

@inproceedings{yan2018stgcn,
  title   = {Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition},
  author  = {Yan, Sijie and Xiong, Yuanjun and Lin, Dahua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {32},
  number  = {1},
  year    = {2018},
  doi     = {10.1609/aaai.v32i1.12328}
}

% 本项目自建 BaselineMLP：没有单独论文；请引实现说明或用上面的通用方法引用。
```

## 4. 数据来源、许可、样本量与预处理

### 4.1 外部数据与许可

| 数据/代码 | 官方入口 | 本项目用途 | 许可与使用注意 |
|---|---|---|---|
| **CrowdPose** | 论文 Jiefeng Li et al., *CrowdPose: Efficient Crowded Scenes Pose Estimation and a New Benchmark*, CVPR 2019, arXiv:1812.00324 / <https://doi.org/10.48550/arXiv.1812.00324>；官方仓库 <https://github.com/Jeff-sjtu/CrowdPose>（现同见 <https://github.com/jeffffffli/CrowdPose>） | 选用官方 CrowdPose 权重及其 14 点定义；本仓库不带 CrowdPose 图片 | 截至 2026-12-25，官方仓库没有给出明确的数据许可，仓库 issue #14 关于许可是未回复状态；**不要写成 MIT/CC**。课程研究请遵守学术使用，再分发前请联系原作者 |
| **DsLMF+ 矿工行为数据** | 论文 Wenjuan Yang et al., *An open dataset for intelligent recognition and classification of abnormal condition in longwall mining*, *Scientific Data* 10, 416 (2023), <https://doi.org/10.1038/s41597-023-02322-9>；Figshare 数据集 <https://doi.org/10.6084/m9.figshare.22654945.v1>；发布页 <https://springernature.figshare.com/articles/dataset/22654945> | miner_behavior 子集：24,709 张图、8 类行为、YOLO 框；本仓库只用清洗后的派生特征 | Figshare 条目元数据标注 **CC0 1.0**（<https://creativecommons.org/publicdomain/zero/1.0/>），以原发布页为准；原数据约 24.4 GB，需自行下载 |
| **ST-GCN 官方代码** | <https://github.com/yysijie/st-gcn> | 本项目自适应图结构的基线 | 保留 [`third_party/st-gcn/LICENSE`](../third_party/st-gcn/LICENSE) 中的 BSD 风格版权与免责声明 |
| **MMPose / RTMPose** | <https://github.com/open-mmlab/mmpose> | 姿态推理框架与官方权重 | 使用前查看上游仓库/LICENSE、模型卡和数据条款；模型卡片指标不是本项目成绩 |

数据集合 DOI（<https://doi.org/10.6084/m9.figshare.c.6307599.v1>）与单个数据集 DOI 不同，写引用时建议用数据集 DOI。原数据不是本仓库授权的一部分；本仓库目前也未添加自己的顶层 LICENSE，本仓库原创代码的再分发请联系作者。

### 4.2 清洗后规模和类别顺序

- 原始 YOLO 数据来自旧 train 19,767 张 / val 4,942 张的 153 个 clip。**旧 train/val 是逐帧随机混合，139/153 的 clip 同时跨了旧 train 和旧 val，不能用于泛化评测。** 最终评测只用按 clip 分组的三折。
- 清洗：4 个 RTMPose JSON 为 `no_valid_bbox`（`p61-593`, `p68-38`, `p68-66`, `p70-11`），另有 `p61-1292` 的原 YOLO 标签损坏但 RTMPose 却 success 并多出 1 个实例，存在标签矛盾，一并排除。**得到 24,704 张图 / 28,284 个实例 / 153 个 clip。**
- 固定类别顺序：`0 walking, 1 sitting, 2 standing, 3 operation, 4 stoop, 5 lean_against, 6 tumble, 7 climb_over`。
- 关键点 14 点顺序：`left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, top_head, neck`。
- 原 JSON 中大约 65.4% 的点 `conf≥0.3`、35.0% 的点 `conf≥0.5`，平均置信度约 0.415。存在少量越界坐标（111 个点）和 50 个 `conf>1` 的值（45 个实例）；这些值按规则作为 invalid，不裁剪。置信度不是定位误差，原始数据也没有人工关键点 GT，因此**不能报告 PCK/OKS**。

### 4.3 两类输入数据的构造

**A. 单帧 MLP 数据**：`data/mlp_dslmf_v1/`

- 28,284 行 × 56 维（14 关节 × `[x_std, y_std, conf, valid_mask]`）；每行一个实例，来自清洗后的 153 个 clip。
- valid mask：有限值 ∧ 画面内 ∧ `0 ≤ conf ≤ 1`。invalid 点的四个通道全部置 0，不插值、不裁剪坐标；低 conf 但合法的点仍保留。坐标先按 bbox 的 √面积归一化，再**只用训练折**的 valid 点拟合 z-score。
- 最终三折（不是旧 train/val/test）：见 [`research_v2/protocol/mlp_folds.json`](../research_v2/protocol/mlp_folds.json)；三折 val 行数 8,334 / 10,145 / 9,805，每折 51 个 clip，同 clip 不跨折。每折重 fit 标准化，不能直接使用随仓库提供的旧全局标准化来训练（会造成泄漏）。详见 [`data/mlp_dslmf_v1/README.md`](../data/mlp_dslmf_v1/README.md) 和协议 §5。

**B. 时序 ST-GCN 数据**：`data/stgcn_dslmf_v2/` 与 D97 派生窗口

- v2 基础数据：`N,C,T,V,M = N,4,8,14,1`，T=8、stride=4，4 通道为 `x_std, y_std, confidence, valid_mask`。有 1,936 个窗 / 97 个 clip / 1,908 条推导轨迹；其中 train/val/test 的旧目录 split 不是最终三折，**最终 STGCN 的三折必须取 `research_v2/protocol/mlp_folds.json` 的 97-clip 对齐关系**。
- 轨迹不是人工身份 GT：由相邻帧 bbox IoU ≥0.3、姿态距离、匈牙利匹配和歧义阈值推导；断链/不确定时不硬接。当前 v2 windows 中 invalid 点 77 / 216,755，min valid ratio 0.9553。
- **D97 = dense all-start 的 7,195 个窗 / 97 个 clip**，是同一 97 个 clip 上从所有合法起点滑窗得到的密集版本（3.72 倍重叠），不是新增独立样本。三折 val 窗数为 2,411 / 2,313 / 2,471；每折标准化只用该折训练窗。D97 是用户最终综合优先选的方案，但**没有通过预注册 G5 稀有类门限**（见 §7），不能写成“正式通过协议”。
- **C0 subset** = D97 中包含旧 1,936 个基线窗的子集，用于与未改动的旧冻结 STGCN 权重做同窗口对照；`baseline-on-D97` 是把旧权重按旧折统计量重新标准化后诊断推理，不是重新训练过的同分布 baseline。
- 生成/恢复过程见 [`research_v2/data_recovery/report.md`](../research_v2/data_recovery/report.md) 与 `research_v2/stgcn/RESULTS_DENSE.md` §1。
- 数据文件和折叠的精确哈希在 `research_v2/final/final_artifact_manifest.json`、`research_v2/protocol/` 及对应 `verification*.json`。

## 5. 环境配置和依赖安装

### 5.1 已实测的环境

| 项 | 版本 / 说明 |
|---|---|
| 系统 / GPU | Windows x64；NVIDIA GeForce RTX 4070 Laptop GPU，8 GB 显存 |
| Python | 3.12.13（本机路径 `D:\anaconda3.5\envs\stgcn\python.exe`） |
| 深度学习框架 | `torch==2.13.0+cu126`, `torchvision==0.28.0+cu126`（必须 cu126 wheel，CPU wheel 会在 CUDA NMS 处报错） |
| Demo 直接依赖 | `numpy==2.5.1, scipy==1.18.0, pillow==12.3.0, PyYAML==6.0.3, fastapi==0.168.4, uvicorn==0.58.0, python-multipart==0.0.37, httpx==0.29.0, scikit-learn==1.9.1, onnxruntime==1.32.0, h5py==3.16.0, imageio-ffmpeg==0.8.2`；完整固定清单见 [`miner_system/requirements-demo.txt`](../miner_system/requirements-demo.txt) |
| .vendor 姿态库 | mmpose 1.3.2, mmcv-lite 2.1.0, mmdet 3.3.0, mmengine 0.10.7, opencv-python-headless 5.1.0.95；由 `miner_system/.vendor` 隔离，不要求全局安装 |
| 训练 extras | `h5py==3.16.0`，以及仓库内 editable 的 torchlight（`third_party/st-gcn/torchlight`） |

本机环境不需要安装系统 CUDA Toolkit 也能使用 wheel 自带 CUDA；旧 conda 没有 shell 初始化，PowerShell 会报 `conda 不是内部或外部命令`，**直接调用绝对路径的 python.exe 即可**。

### 5.2 复用本机环境（最快）

```powershell
$py = "D:\anaconda3.5\envs\stgcn\python.exe"
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"  # 期望 2.13.0+cu126 True
cd D:\kuangshan
& $py -m unittest discover -s miner_system\miner_demo\tests -t miner_system -v  # 11 tests
```

训练还需要在训练环境中安装 h5py/torchlight（若尚未安装）：

```powershell
& $py -m pip install "h5py==3.16.0"
& $py -m pip install --no-build-isolation --config-settings editable_mode=compat -e D:\kuangshan\third_party\st-gcn\torchlight
```

torchlight 的 `editable_mode=compat` 很重要：默认 editable 安装会被 `third_party/st-gcn/torchlight` 这个 namespace 遮蔽，出现 `cannot import name import_class`。详细环境记录见 [`stgcn_work/agent_env/env_deps_report.md`](../stgcn_work/agent_env/env_deps_report.md)。

### 5.3 在新机器从 requirements 安装

1. 装 Python 3.12（建议独立虚拟环境，不要破坏系统 Python）。
2. 安装有 CUDA 的 PyTorch wheel；`requirements-demo.txt` 已带 `--extra-index-url https://download.pytorch.org/whl/cu126`，用 pip 安装全清单：

```powershell
& $py -m pip install --upgrade pip
& $py -m pip install -r D:\kuangshan\miner_system\requirements-demo.txt
```

3. 把 GitHub Release 离线包里的 `miner_system/.vendor` 和 `miner_system/.torch_home` 还原到对应目录。`.vendor` 是本地隔离的 mmpose/mmcv-lite 等包；`miner_demo/vision/mmpose_bootstrap.py` 会处理其路径与未使用的 mmcv.ops。不要 `pip install mmpose` 去替代这套固定版本。
4. 运行 §5.2 的两条验证命令，再按 §2 启动。

> 若只在 CPU 上验证字段/前端，可运行部分单元测试；正式姿态推理和训练使用 CUDA。请以 `torch.cuda.is_available() == True` 和 `torchvision.ops.nms` 能运行作为 GPU 环境通过标准。更多说明：[`miner_system/README.md`](../miner_system/README.md)、[`miner_system/OFFLINE_README.md`](../miner_system/OFFLINE_README.md)、[`stgcn_work/agent_env/env_deps_report.md`](../stgcn_work/agent_env/env_deps_report.md)。

## 6. 从原始数据到最终模型的复现步骤

> ⚠ 重跑训练脚本默认会写回原输出目录；现有报告、权重和验证 JSON 是交付证据。**先在复制的仓库/工作区重跑**，或以新 `--out`/`--out-dir` 指向新目录。不要覆盖 `research_v2/final/deliverables/`。

### 6.1 准备原始数据和外部权重

- DsLMF+：从 §4.1 的 Figshare 下载原始大包（或仅取得 miner_behavior 子集），按项目目录布局解压到 `D:\kuangshan\miner_behavior _data2023_yolo\`（注意目录名在 `behavior` 与 `_data` 之间有一个空格）并保留原 YOLO 标签。图像大小/条数应与 [`docs/EXPERIMENT_LOG.md`](../docs/EXPERIMENT_LOG.md) 审计一致。
- CrowdPose：用于得到 RTMPose-M CrowdPose 权重；本项目没有在 CrowdPose 上训练新的 RTMPose，因此通常只需官方配置和 checkpoint，不需要再下载数据集来复算本项目成绩。项目没有报告本地 CrowdPose mAP。
- 需要骨架伪标注 JSON：放在 `D:\kuangshan\rtmpose_skeleton\rtmpose_skeleton\{train,val}\*.json`。原始 24,709 个 JSON 由 RTMPose-M 对清洗前 YOLO 框逐图推理生成。JSON 主要字段：`image, split, status, image_width, image_height, keypoint_count=14, instances[]`，每个实例含 `person_index, bbox_xyxy, keypoints[14][x,y,score], mean_keypoint_score, behavior_id, behavior_name`。
- **可复现性说明**：仓库保留 RTMPose 推理适配器 [`miner_system/miner_demo/vision/pose.py`](../miner_system/miner_demo/vision/pose.py)，但历史的全量批量伪标注包装脚本没有单独入库。从原图重建伪标注时，应使用同一个 `PoseEstimator`（MMPose 1.3.2 `init_model` + `inference_topdown`）和同一个 checkpoint，再用同一清洗规则重写 JSON；请不要把重新推理的输出与历史 JSON 声称逐字节相同。如果只复现分类模型，**直接使用仓库中冻结的派生数据即可**，无需重做伪标注。

### 6.2 重建派生特征与窗口（可选）

- STGCN v2（T=8, stride=4）：[`stgcn_work/prepare_data.py`](../stgcn_work/prepare_data.py) 默认写 `D:\kuangshan\data\stgcn_dslmf_v2`。安全重跑：先用 `--out` 指向新目录（例如 `repro_work\stgcn_dslmf_v2_copy`），并保留原 `data` 只读。
- MLP 单帧特征：[`mlp_work/build_mlp_dataset.py`](../mlp_work/build_mlp_dataset.py) 默认写 `data/mlp_dslmf_v1`；用 `--out-dir` 指向新目录。它依赖清洗后的骨架 JSON 和 v2 split 元数据。
- 重建后运行对应的 `stgcn_work/verify_prepared_v2.py`、`mlp_work/verify_mlp_dataset.py`（路径参数见 `--help`），检查 sample 数、类计数、valid mask、train-only 标准化与折分组。
- **最终三折不是文件里的旧 train/val/test 字段**。必须读取 `research_v2/protocol/mlp_folds.json`；STGCN 的 97-clip 归属来自 `stgcn_work/tuning_v3/folds/fold{0,1,2}`，已被协议原样继承。旧 test 的任何分数不能用于选择。

### 6.3 复现 MLP M0（最终选型：α=0.35 类平衡过采样）

在 stage2 目录的冻结命令（PowerShell，原样来自 [`RESULTS_stage2.md`](../research_v2/mlp/stage2/RESULTS_stage2.md) §11）：

```powershell
$py = "D:\anaconda3.5\envs\stgcn\python.exe"
cd D:\kuangshan\research_v2\mlp\stage2
$env:PYTHONUNBUFFERED = "1"
& $py run_cv_stage2.py --seeds 42 --max-parallel 2 --epochs 60
& $py run_cv_stage2_stageB.py --seeds 43,44 --configs baseline,alpha0.35 --max-parallel 2 --epochs 60
& $py aggregate_oof_stage2.py --seeds 42,43,44
& $py materialize_baseline_oof.py
& $py multiseed_gate_stage2.py
& $py validate_stage2.py --seeds 42
& $py validate_stage2.py --seeds 43,44 --configs alpha0.35 --out validation_stage2_stageB.json
& $py validate_stage2_baselines.py --seeds 43,44
& $py verify_stage2_3seed.py
& $py make_results_stage2.py
```

- baseline M0：无类权重；α=0.35：每折只有训练行用 WeightedRandomSampler，权重 `w_c ∝ n_c^-0.35`，`replacement=True`，`num_samples=n_train`。该 sampler 只在 train fold 上构造。
- 固定种子 42/43/44、60 epochs、batch 128、AdamW lr 1e-3、weight decay 1e-4。主指标：pooled OOF Macro-F1（全部行拼一次）、mean-fold Macro-F1（三折等权平均），同时报告 Accuracy、逐类 F1/recall、混淆矩阵。
- 最终部署用的 3 个全量 refit 权重在 [`research_v2/mlp/refit_alpha035/`](../research_v2/mlp/refit_alpha035/)：`REFIT_ALPHA035.md` 说明按 CV 最佳 epoch 的均值作全量 fit、使用全数据统计量；**它们的 in-sample 指标不是泛化成绩**。

### 6.4 复现 STGCN D97（最终选型：AUG + dense all-start 窗）

从 `D:\kuangshan` 执行（完整命令和产物清单见 [`research_v2/stgcn/RESULTS_DENSE.md`](../research_v2/stgcn/RESULTS_DENSE.md) §8）：

```powershell
$py = "D:\anaconda3.5\envs\stgcn\python.exe"
cd D:\kuangshan
& $py -X utf8 research_v2\stgcn\dense_d97\build_d97_folds.py
& $py -X utf8 research_v2\stgcn\dense_d97\run_d97.py --seed 42 --max-concurrent 2
& $py -X utf8 research_v2\stgcn\dense_d97\run_d97.py --seed 43 --max-concurrent 2
& $py -X utf8 research_v2\stgcn\dense_d97\run_d97.py --seed 44 --max-concurrent 2
& $py -X utf8 research_v2\stgcn\dense_d97\eval_d97_allseeds.py
& $py -X utf8 research_v2\stgcn\dense_d97\verify_dense.py
& $py -X utf8 research_v2\stgcn\dense_d97\build_dense_results.py
```

- 训练配方：STGCN B0，T=8，V=14，4 通道，30 epochs，batch 32，AdamW lr 1e-3，weight decay 1e-4，无类别权重；只在 train batch 做 hflip（交换左右点对）、σ=0.01 的有效点坐标 jitter、5% 有效点四通道置零；验证/测试不增强。按 val Macro-F1 选 best epoch，不早停。
- 每折的 train-only 标准化是独立的；D97 的 `build_d97_folds.py` 重组窗口与折内统计，输出冻结合格 folds。`run_d97.py` 遇到已有 metrics+run_config 的 run 默认跳过，只有 `--force` 才重写同名输出。
- 选型是**用户综合优先选 D97**，不是预注册门限的 all-pass：正式协议 G5 稀有类未通过。`C0 subset` 才是同窗口直接对照（1,936 窗）；把 baseline 旧 checkpoint 放到 D97 重新标准化推理仅是诊断，不应冒充同分布重训 baseline。详见 RESULTS_DENSE §1.3、§4、§10。
- 更早的 1,936 窗 `C0 baseline`、AUG 调参、C1/C2 门控动态图等保留在 `stgcn_work/tuning_v3/` 与 `research_v2/stgcn/RESULTS.md`；它们不是最终 Demo 使用的权重。`research_v2/final/deliverables/stgcn_AUG_all97_seed44_epoch24_last.pth` 也仅是历史对照，**不要装进 Demo**。

### 6.5 最终权重、接口与前端

- 最终部署权重：`research_v2/final/deliverables/mlp_alpha035_refit_seed{42,43,44}_final.pth`（3 个）以及 `stgcn_D97_seed{42,43,44}_fold{0,1,2}_best.pth`（9 个）。
- 配置：[`miner_system/miner_demo/configs/demo.yaml`](../miner_system/miner_demo/configs/demo.yaml)。照片调用 `M0×3`，视频调用 `STGCN×9`；不要把图片送入 STGCN，也不要拿视频的 9 模型 ensemble 去报告“单模型 CV 成绩”。
- 复验：§2.1 的单元测试、§2.2 CLI，以及 `python -m unittest`；详细验收见 [`miner_system/DEMO_REPORT.md`](../miner_system/DEMO_REPORT.md) 与 [`docs/verification/`](../docs/verification/)。

## 7. 应该报告什么数字，怎样解释

所有数字都是**三折 OOF（out-of-fold）**，不是独立外部测试；每一行/窗只在它所属折的 val 中预测一次。三折和协议详见 [`PROTOCOL.md`](../research_v2/protocol/PROTOCOL.md)。

| 模型 | 三折 OOF：Acc | pooled Macro-F1 | mean-fold Macro-F1 | 说明 |
|---|---|---|---|---|
| MLP M0 baseline（3 种子均值） | 58.66% | 39.24% | 39.46% | 无类权重 |
| MLP α=0.35（最终选） | 57.69% | 42.90% | 42.16% | +3.67pp pooled / +2.70pp mean-fold，3/3 折改善；稀有类 operation/tumble/climb_over F1 约 19.72→30.69 / 13.91→24.46 / 0.41→9.51；**用约 1pp Acc 换 Macro-F1；seed44 单 seed 的 pooled Acc 降 1.064pp，超过 1.00pp 的门限，已披露** |
| STGCN D97 候选 vs baseline-on-D97 | 65.39% vs 60.86% | 39.57% vs 34.88% | 39.52% vs 34.76% | D97 7195 窗；baseline-on-D97 是诊断性重标准化旧权重，不是重训；**G5 失败**，tumble −7.43pp、climb_over −3.34pp，正式 `promoted=false` |
| STGCN C0 subset（同 1936 窗直接对照） | 65.08% vs 61.36% | 40.59% vs 37.98% | 40.14% vs 37.98% | 同窗口；Δmean-fold +2.16pp、Δpooled +2.61pp；仍未过 G5；不要把 D97 的大增益全归因于模型能力 |

MLP 的单位是**单帧实例**，STGCN 的单位是**时间窗**，两者的数字不能横向比较；演示时的种子集成/9 折成员平均不是独立泛化评估。更详细的逐类、逐折数字见 `research_v2/mlp/RESULTS_stage2.md`、`research_v2/stgcn/RESULTS_DENSE.md`、`research_v2/final/FINAL_REPORT.md` 及各自 `*.json`。

没有用旧 test 选参，也没有新的独立 test；不要用旧 split 报告“test 精度”。本项目没有人工关键点 GT、没有检测框/跟踪人工 GT，因此不报 PCK/OKS/mAP/MOTA。速度/显存和模型参数量属于部署记录，按 `DEMO_REPORT.md` / `model_card.json` 的实际测量口径引用，不是训练集指标。

## 8. 常见问题

1. **`conda activate gputorch` 报不是命令**：本机旧 conda 没有 shell 初始化；用绝对路径 `& D:\anaconda3.5\envs\stgcn\python.exe ...`，不要先激活。
2. **`torch.cuda.is_available()` 为 False，或 CUDA NMS `NotImplementedError`**：装了 CPU 版 torch/torchvision。使用 `requirements-demo.txt` 中的 `+cu126` wheel，并确认 torchvision 与 torch 版本匹配。
3. **`cannot import name import_class`**：torchlight 被同名 namespace 遮蔽；按 §5.2 的 `--no-build-isolation --config-settings editable_mode=compat -e ...` 重装。
4. **`ImportError` 的 mmpose/mmcv**：先确认 `miner_system/.vendor` 已从 Release 解压、`mmpose_bootstrap.py` 的 sys.path 正常；不要临时装最新版覆盖固定依赖。
5. **路径不对**：本次所有历史命令/配置写的是 `D:\kuangshan`。换目录时需统一修改 `miner_demo/configs/demo.yaml`、`stgcn_work/tuning_v3/folds/.../dataset_meta.json` 等绝对路径。最省事是仍在 `D:\kuangshan` 复现（或复制到同一路径的另一磁盘）。原始目录 `miner_behavior _data2023_yolo` 的空格必须保留。
6. **重跑覆盖结果**：不要直接在原交付目录执行会重写的训练/构建命令；先在拷贝或新输出目录运行，保留原 `research_v2/final/deliverables` 与验证 JSON。
7. **能不能直接说“D97 通过了”？**：不能。D97 的汇总指标更好，G1–G4 多数通过，但 3-seed G5 稀有类门限失败；该选型是用户按综合收益作出的选择，须在报告中写明这一限制。

## 9. 许可与可复现边界（最后提醒）

- 外部数据本身不在本仓库；DsLMF+ 的 Figshare 元数据是 CC0 1.0，CrowdPose 的官方仓库没有明确数据许可，不要写错。
- 第三方 ST-GCN 代码按原 LICENSE 使用；MMPose/RTMPose 及其 checkpoint 以官方许可和模型卡为准。本仓库自有代码尚无顶层 LICENSE，正式分发前补许可或联系作者。
- “能复现”指：固定检查点、数据派生特征、协议、脚本与冻结输出可核对。它不是对真实矿井部署、伤害风险或安全告警的验证；演示的提示危险分是启发式，**不得当作安全裁定**。

最短复核顺序再列一次：**§2 跑 Demo → §3 引模型 → §4/§7 看数据与指标边界 → §5 环境 → §6 需要时重训**。
