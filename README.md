# AUST-miner-pose-lab · 矿工姿态与不安全行为识别

> **v2.0.0 完整便携版（2026-12-26）**：**自带 Python 3.12 + CUDA/PyTorch 运行环境**，解压后双击 `启动软件.exe`，自动启动同版官网并打开浏览器，无需安装 Python/Conda/CUDA Toolkit。从 **[GitHub Release v2.0.0](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0)** 下载全部分卷和校验文件，按 Release 的命令合并解压即可；运行要求与说明见包内 `PORTABLE_README.md`、`使用说明.txt`。

本项目面向井下矿工姿态与行为识别。系统先通过人体检测与 RTMPose-M 提取 14 个关键点，再按输入类型分流：单张照片由改进 MLP 输出行为概率，视频帧序列由 STGCN 基于 8 帧骨架窗口识别 8 类行为。项目包含数据处理、模型训练评估、FastAPI 接口、前端可视化、离线演示和完整实验报告。当前成果仅用于课程设计与原型演示，不构成生产级安全告警系统。

[![官网首页](docs/assets/site_home.png)](docs/assets/site_home.png)

**仓库**：<https://github.com/moodzzlizi/AUST-miner-pose-lab>  
**课程设计**：矿工姿态估计与不安全行为识别系统设计（AUST）  
**完整实验记录与开发过程**：[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)（推荐先看这一篇，约 2.9 万字，含负结果、调试与取舍）  
**演示与部署说明**：[miner_system/DEMO_REPORT.md](miner_system/DEMO_REPORT.md) · [miner_system/README.md](miner_system/README.md)
**复现说明指南**：[docs/REPRODUCTION_GUIDE.md](docs/REPRODUCTION_GUIDE.md)（三模型引用、原论文与数据集、环境安装、数据→训练→推理复现步骤）

## 能做什么

- **照片**：上传 → 人体检测 → RTMPose-M 14 点 → 56 维单帧骨架特征 → MLP M0 × 3 seeds 平均 → 8 类行为概率 + 演示风险分。
- **视频**：逐帧检测/姿态 → IoU+姿态一致性在线跟踪 → 同轨 8 帧骨架窗 → STGCN D97 × 9（3 seed × 3 fold）平均 → 8 类行为 + 演示风险分。无 8 个连续同轨帧时明确返回 insufficient_temporal，不用单帧 MLP 冒充时序。
- **页面**：官网式长滚动单页；第一屏保持照片/视频输入；六章可框内滚动的开发日志与架构图、核心代码入口、可复制的 API 调用文档、GitHub 与离线下载并排。
- **工程**：同源 FastAPI + 原生 HTML/CSS/JS/Canvas；CLI 可 serve / image / video / metadata；返回 bbox、14 点坐标与逐点置信度、valid mask、行为概率、风险分、时延与显存。**风险分是配置化演示启发式，不是伤害概率或安全裁定。**

**行为类别（固定顺序）**：步行 walking、坐姿 sitting、站立 standing、操作 operation、俯身 stoop、倚靠 lean_against、摔倒 tumble、攀爬 climb_over。

## v2.0.0 下载（完整软件，自带环境）

- **[GitHub Release v2.0.0](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0)** 提供完整便携包：`MinerPoseLab_Portable_v2.0.0_Windows_x64.zip` 的分卷（`.part001`、`.part002`）与校验文件。
- GitHub 单个 Release 资产上限 2 GB，因此完整 ZIP 分成两卷。把全部分卷下载到**同一个目录**，按 Release 页面给出的命令合并后再解压；不要只复制 exe，也不要在压缩软件预览窗口中直接运行。
- 解压后进入 `MinerPoseLab_Portable_v2.0.0`，双击根目录 `启动软件.exe`。启动器会选本机空闲端口、启动 FastAPI、等待模型加载并打开浏览器；仅绑定 127.0.0.1，关闭黑窗即停止后台服务。
- 包内自带 Python 3.12.13、CUDA torch 2.13.0+cu126、torchvision、MMPose、检测器缓存、最终分类权重、官网和 20 张照片 + 20 段视频样例。运行要求：Windows 10/11 x64 + NVIDIA 独显 8GB 级及驱动；本机 RTX 4070 Laptop 实测，RTX 4060 8GB 未实机。无 CPU 回退。
- 完整构建脚本与启动器源码：[miner_system/portable_build/](miner_system/portable_build/)；验收细节见 [docs/PORTABLE_V2.0.0_VERIFICATION.md](docs/PORTABLE_V2.0.0_VERIFICATION.md)。旧 v1.1.0 离线依赖包不含运行时，仅作历史留档。

## 快速开始

本机已配置好的环境在 D:/anaconda3.5/envs/stgcn（Python 3.12.13，torch 2.13.0+cu126，CUDA 可用，RTX 4070 Laptop GPU）。在当前工作目录：

~~~powershell
cd miner_system
.\start_demo.cmd
# 或：powershell -NoProfile -ExecutionPolicy Bypass -File .\start_demo.ps1 -Port 8000 -OpenBrowser
~~~

然后打开git中的软件包，接口文档见内置html或者软件说明书。命令行：

~~~powershell
& 'D:\anaconda3.5\envs\stgcn\python.exe' -m miner_demo.cli image --input 'D:\kuangshan\demo_samples\photos\photo_01_0005075.jpg' --out photo_result.json
& 'D:\anaconda3.5\envs\stgcn\python.exe' -m miner_demo.cli video --input 'D:\kuangshan\demo_samples\videos\video_01_p214_210-233.mp4' --out video_result.json
~~~

**全新克隆注意**：源码仓库包含最终权重、数据特征、源码和报告；体积大的 `.vendor`（MMPose 依赖隔离区）与检测器缓存 `.torch_home` 不随 Git 提交。新机器请直接下载 **[v2.0.0 完整便携包](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0)**（自带 Python/CUDA 环境、依赖、权重与官网，解压即可运行）。若已有 Python 3.12 + CUDA 环境，也可以按 [miner_system/README.md](miner_system/README.md) 安装；历史 [v1.1.0 离线依赖包](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v1.1.0) 不含 Python/Conda，仅作旧环境留档。

**验收样本**：[demo_samples/](demo_samples/) 有 20 张照片 + 20 个 H.264 24 帧视频，均为本课题 DsLMF miner_behavior 同源数据的展示样例，**不是独立测试集，不报准确率**。本轮质量优先重选的样例覆盖照片 6 类、视频 4 类；20 段视频来自 16 个 clip，照片与视频有 6 个 clip 相交，其中 `photo_07` 的帧 398 还落在 `video_05` 的片段内。来源、重叠与 hash 见 [demo_samples/README.md](demo_samples/README.md) 和 manifest 的 `quality_evidence`。

## 两条可替换的推理链路

~~~
照片：upload → RGB 检测 → RTMPose-M 14点 → valid_mask → 56维特征 → MLP M0 ×3 → 行为概率 + 演示风险
视频：逐帧检测 → RTMPose-M → 在线跟踪 → 8帧同轨窗 → STGCN D97 ×9 → 行为概率 + 演示风险 + 骨架叠加
                                       ↓
                         逐帧坐标、track_id、窗口判定、timings、显存
~~~

- 14 点顺序：left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, top_head, neck。14 条边的中心为 neck；训练/推理按本项目隐私规范。
- valid_mask：finite 且坐标在画面内且 0≤conf≤1；不 clip 越界 conf、不插值；无效点的 4 通道置 0，低 conf 的合法点保留为软可靠性输入。
- 照片 MLP 输入 56 维 = 14 点 ×（x_std, y_std, confidence, valid_mask）；视频 STGCN 输入 (N,4,8,14,1)。坐标先减 bbox 中心、除 √(bbox 面积)，再只用训练数据 valid 点拟合 z-score（STGCN 每 fold 使用自己的统计）。
- 在线跟踪与训练一致：IoU≥0.3 + 0.10×姿态距离的匈牙利匹配，歧义 margin 0.05 即断链；不跨 clip。

## 最终模型与成绩（请按口径解读）

| 模型 | 选型/口径 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| **MLP M0 + α=0.35 稀有类采样** | 153 clip 三折 OOF，3 seeds 均值 | 57.69% ± 0.24pp | **42.90% ± 0.13pp**（mean-fold 42.16%） |
| MLP v2 基线 | 同折同口径 | 58.66% ± 0.20pp | 39.24% ± 0.41pp |
| **STGCN D97 AUG** | 97 clip 三折 OOF 的 D97 密窗，3 seeds 均值 | **65.39% ± 1.16pp** | **39.57% ± 1.22pp**（mean-fold 39.52%） |
| STGCN D97 同密窗基线 | 同折同口径 | 60.86% | 34.88% |

- **MLP α=0.35**：三折 OOF mean-fold MacroF1 +2.70pp、pooled +3.67pp、Acc −0.96pp；operation/tumble/climb F1 19.72→30.69、13.91→24.46、0.41→9.51。该配置是 v2 预注册五个门限下唯一晋升的候选。
- **STGCN D97**：相对同 D97 基线 Acc +4.53pp、pooled MacroF1 +4.68pp、mean-fold +4.76pp，3/3 折提升。**原预注册 G5 稀有类门限未通过**（tumble/F1 下降）；是用户明确把“综合指标优先”为优先级后选用的权重，不是原门限通过。仍只用同 97 个 clip 的重叠窗，非新独立数据。
- **不可横向比较**：上表 MLP 与 STGCN 的 split/样本单位不同；只看同折前后。旧 test 在 v2 后冻结，旧结果（MLP 62.52 / 40.69，STGCN 62.75 / 33.43）不能参与 v2 选参或与上表混比。
- **照片**的 MLP 使用 3 个 seed 全量 refit 权重；**视频**使用 9 个 fold 的 D97 best（每 fold 一个 seed）；9 成员 ensemble 没有独立的泛化成绩，不把 CV 分数当 ensemble 实测。最终权重在 [research_v2/final/deliverables/](research_v2/final/deliverables/)；选型与门限记录在 [research_v2/final/FINAL_REPORT.md](research_v2/final/FINAL_REPORT.md)。
- 没有人工关键点 GT，不能报 PCK/OKS；没有检测框 GT，不能报 mAP；没有跟踪人工标注，不报 MOTA/IDF1。行为分类的 OOF Macro-F1 约 40%，稀有类 recall/F1 仍低，不能用于真实安全告警。
- 本机 RTX 4070 Laptop 8GB 单机读数：照片端到端约 0.25–0.56 s/图；24 帧视频端到端约 8.7–12.6 FPS（预热/负载相关，非 SLA）；GPU 峰值 allocated 约 444–452 MiB。分类器前向另有历史读数和范围，均不等于端到端速度。

## 仓库地图

~~~text
├─ miner_system/                      # Demo：FastAPI、CLI、Canvas 前端、测试
│  ├─ miner_demo/                     # 预处理、检测/姿态适配、tracker、两个分类器、risk、API
│  ├─ miner_demo/frontend/             # 官网式长页：index.html + site.css/site.js + 图片输入
│  ├─ README.md / DEMO_REPORT.md      # 启动、API、模型卡、验收与边界
│  ├─ start_demo.cmd / start_demo.ps1 # Windows 本地一键启动
│  └─ requirements-demo.txt
├─ data/
│  ├─ stgcn_dslmf_v2/                  # 1936 窗×4×8×14×1；元数据、划分
│  ├─ stgcn_dslmf_v1/                  # 历史 v1（已废弃，仅追溯）
│  └─ mlp_dslmf_v1/                    # 28284 实例×56 维；153 clip 划分
├─ docs/REPRODUCTION_GUIDE.md       # 复现说明：三模型引用、数据来源、环境与复现命令
├─ docs/EXPERIMENT_LOG.md             # 全部实验记录、负结果、调试修正（主文档）
├─ docs/assets/                        # 页面与结果截图
├─ research_v2/
│  ├─ protocol/ error_audit/ data_recovery/ postprocess/   # 三折协议、误差、数据恢复、拒绝的 TTA
│  ├─ mlp/ stgcn/                      # 三折训练/采样代码与报告、关键 OOF
│  └─ final/                           # 最终报告、manifest、12 个部署权重（另有1个历史对照）
├─ stgcn_work/                         # 第一轮 B0/C1/C2/调参代码与报告；tuning_v3
├─ mlp_work/                           # 初版 MLP 代码、数据构建与报告
├─ third_party/st-gcn/                 # 官方 STGCN 基线源码（14 点 CrowdPose graph 扩展）
├─ third_party/mmpose-main/            # 上游 MMPose 源码（只用于参考/适配）
├─ demo_samples/                       # 20 张照片 + 20 个视频 + manifest（展示，不是独立测试）
├─ rtmpose-m_simcc-...pth              # RTMPose-M (CrowdPose) 权重
├─ OFFLINE_README.md                   # 离线包解压/启动说明
└─ AGENTS.md / DEVELOPMENT_WORKFLOW.md # 项目协作与实验流程
~~~

更细的完整索引、30 余条调试修正和所有负结果见 [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)。报告入口：[MLP 三 seed 结论](research_v2/mlp/RESULTS_stage2.md)、[STGCN D97 三 seed 结论](research_v2/stgcn/RESULTS_DENSE.md)、[误差审计](research_v2/error_audit/audit_report.md)、[后处理负结果](research_v2/postprocess/REPORT.md)、[数据恢复](research_v2/data_recovery/report.md)、[v3 调参报告](stgcn_work/tuning_v3/STGCN调参与整改_最终报告.md)。

## API / 验证

- **API**：GET /api/v1/health、/metadata、/model-card、/jobs、/jobs/{id}、/jobs/{id}/result、/jobs/{id}/input；POST /api/v1/analyze/image 与 /video 接收 multipart（字段 file，最大 100 MiB）；刷新 /docs 可看 OpenAPI。页面“API 调用文档”有可直接复制的 httpx/curl 示例。
- **验证**：CPU 单测 11/11；真实输出校验 169/169；官网式前端无头 Edge CDP QA 37/37、console error 0；离线包校验 29/29。验收的详细数字和截图说明在 [DEMO_REPORT.md](miner_system/DEMO_REPORT.md)；[docs/verification/](docs/verification/) 收录了 QA 报告。
- **限制**：只在本机 GPU 实测；没有独立标注的检测/关键点/跟踪精度；标注来自 CrowdPose→DsLMF 伪标注而非人工关键点真值；样本都为同一矿道场景，不保证其他矿井/镜头；风险权重未由安全负责人确认。不得把本原型用作生产系统的唯一安全判据。

## 课程设计与团队

本项目是课程设计，不是商业产品。开发流程与分工、课程要求对照、数据许可边界、每一轮协议/失败/采纳原因都记录在 [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)。开发人员：AUST - CongDong Xu完成；原始 CrowdPose、DsLMF 数据集与 YOLO 标签不随仓库分发，请通过其官方来源获取并遵守各自许可。

如果这个课程原型对你有帮助，请通过邮箱moodzzlizi@163.com交流。仓库当前为课程展示源码，**尚无正式 LICENSE 文件**；转载/再分发前请先联系作者。  
