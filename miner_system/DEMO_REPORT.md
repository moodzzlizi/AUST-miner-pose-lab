# 矿工姿态与行为识别：最小可运行 Demo 验收报告

日期：2026-12-25  
范围：把已训练的两个模型和 RTMPose 接成可上传照片/视频的本地演示系统。**没有新训练模型，也没有新增独立数据集。**
2026-12-25 晚追加：官网式长滚动前端、站点交互 QA 与离线软件包（见第 8 节）。

## 1. 结论

交付了同源 FastAPI + 原生 HTML/JS 的单用户本地 Demo：

- **照片**：人体检测 → RTMPose-M 14 点 → 56 维 → M0 MLP 3-seed 集成 → 8 类行为概率 + 演示危险分。
- **视频**：逐帧检测/姿态 → 相邻帧跟踪 → 同轨 T=8 滑动窗 → D97 STGCN 9 成员集成 → 行为 + 演示危险分；逐帧画框/骨架，可视化窗口时间线。
- 支持同源网页、上传 API、命令行 CLI（image / video / metadata / serve）和 start_demo.ps1。验收样本独立放在 D:/kuangshan/demo_samples（20 张照片、20 段视频，含来源清单）。

**证据**：单测 11/11；CLI 结果 JSON 结构/概率/风险/窗口一致性验证 169/169；真实照片/视频都经网页 CDP、HTTP 与 CLI 跑通；启动脚本实跑后 /、/docs、/api/v1/health、照片/视频 POST 均 200。
  重构后官网交互 QA 37/37 通过（`runtime/qa/site_qa_report.json`，console errors 0）；详见第 8 节。

**边界**：本系统是课程设计演示，不是安全告警产品。20 个样例可能来自训练/调参的 clip，只用于工程验收，**不能据此报准确率或独立泛化**。

## 2. 实际结构

~~~
照片 -> 本地 Faster R-CNN MobileNetV3-FPN -> RTMPose-M（14 点）
     -> valid_mask / bbox √area 归一 / 56 维 -> M0 MLP ×3 平均 -> 行为概率 + 风险
视频 -> OpenCV 解码 -> 逐帧检测/姿态 -> 在线 IoU+姿态跟踪
     -> 同轨连续 T=8 窗口（stride 1） -> STGCN B0 ×9 平均 -> 行为概率 + 风险 + 窗口时间线
~~~

- 检测：torchvision fasterrcnn_mobilenet_v3_large_fpn；输出 person 分数阈值 0.30、最多 8 人；按 IoU>=0.30 或交集/小框面积>=0.80 去重。
- 跟踪：IoU>=0.30 且 cost=1−IoU+0.10·pose_distance；匈牙利一一匹配；cost 与次优相差<0.05 断链；只与上一帧匹配，丢帧后新 track。**person_index 不是 track_id。**
- 窗口：同一 track 连续 8 帧（4 通道），每新增 1 帧滑 1 步；少于 8 连续帧时 behavior=null。训练窗口 D97 的最小步长=1，3.72 倍重叠；不是 3.72 倍独立数据。
- 输入合法性：finite AND 坐标在图像内 AND 0<=confidence<=1；不截断越界 confidence、不插值；无效点四通道 0，低置信合法点保留 confidence。bbox 中心平移，除以 sqrt(w·h)，按训练统计 z-score。
- 14 点、14 边与 8 类顺序见 miner_demo/preprocess.py；每折 STGCN 用自己 fold-train 的标准化统计。照片只运行单帧 MLP，绝不执行跟踪/STGCN；视频不被说成照片时序。

## 3. 模型与指标（都是历史 CV，不是本次集成实测）

| 模式 | 权重 | 结构 | 分类成员参数 | 3-seed CV |
|---|---|---|---|---|
| 照片 | mlp_alpha035_refit_seed{42,43,44}_final.pth（全量 refit 的最后 epoch） | M0，56→128→64→8；训练 α=0.35 稀有类过采样；3 成员 softmax 平均 | 16,456/成员，共 49,368 | Acc 57.69%，pooled MacroF1 42.90%，mean-fold 42.16%；baseline 58.66% / 39.24% / 39.46% |
| 视频 | stgcn_D97_seed{42,43,44}_fold{0,1,2}_best.pth | 官方 STGCN B0，CrowdPose14，T=8；3 seeds × 3 folds 共 9 成员，每成员用各自 fold-train 标准化 | 2,631,328/成员，共 23,681,952 | Acc 65.39%，pooled MacroF1 39.57%，mean-fold 39.52%；baseline 60.86% / 34.88% / 34.76% |

- 视频 D97 是按用户“综合指标优先”复核后选的；**没有通过原预注册 G5（稀有类门槛）**。operation/tumble/climb_over 绝对 F1 仍很低。
- 照片 alpha=0.35 是 v2 唯一通过原预注册门限的候选。多次训练 seed 的折间波动和单项门限差异需查看 stage2 报告。
- 以上都是 CV/OOF，不能与旧 test、当前集成对照混用；旧 test 已用于过去结论，不参与本次选参。

演示危险分（仅启发式）：100×Σ_c p_c·w_c。w：walking 0.20、sitting 0.15、standing 0.10、operation 0.45、stoop 0.40、lean_against 0.35、tumble 0.95、climb_over 0.85；阈值 低<25/中<50/高<75/其余 critical。**权重未验证，与 softmax 置信度、逐点 confidence 是三件事。**

## 4. 实测验收

硬件：NVIDIA GeForce RTX 4070 Laptop GPU（8188 MiB）；解释器 D:/anaconda3.5/envs/stgcn/python.exe（Python 3.12.13，torch 2.13.0+cu126，torchvision 0.28.0+cu126，CUDA True）。  
原 torchvision 是 CPU 构建，torchvision::nms CUDA 报 NotImplementedError；已换同版本 CUDA 构建后解决。MMPose/MMCV/MMEngine 依赖在 miner_system/.vendor，检测权重缓存 .torch_home。

| 验收 | 实测结果 |
|---|---|
| 单元测试 | python -m unittest discover -s miner_demo/tests -t . -v：Ran 11 tests，OK（mask、归一化、softmax、tracker窗口、risk边界等） |
| CLI 照片 | photo_12_p24_10.jpg，completed，2 人；P0 俯身36.4%，mean kp conf 0.246，risk36.6中；P1 行走77.5%，kp conf0.604，risk18.4低。内部耗时 535.512 ms；detect355.389 + pose167.289 + classify11.896；峰值allocated444.13 MiB，reserved546 MiB。CLI总wall11.11 s含首次初始化。 |
| CLI 视频 | video_10_p28_655-678.mp4，completed，24帧/13轨/15窗；2/24帧未检测到人（有warning）；主轨track1的16-23窗站立78.1% risk14.39，最佳窗10-17站立88.8% risk11.5。内部耗时2748.112 ms，114.505 ms/帧，8.73帧/s。decode52.491 + detect1040.988 + track4.04 + pose777.623 + classify779.347。峰值allocated452.32 MiB，reserved546 MiB。 |
| 结果一致性校验 | runtime/validate_demo_outputs.py 对两个真实结果做 169 项：有限数、概率和、argmax、risk公式和级界、14点结构、valid count、窗口跨度、同轨8帧、按track存在性重算窗口数。169/169 PASS（runtime/validation_checks.json）。 |
| 前端真实浏览器 | 原上传流：无头 Edge CDP 首页→注入真实照片→分析→canvas856×480/2人→切人；切视频→注入→15窗口/24帧→点窗；模型卡/健康/警告/技术区可读。重构后又跑官网 QA 37/37：5 个导航与滚动高亮、6 章框内滚动及键盘、5 个 API 标签与真实复制、下载 HEAD 200、1024/390px 无页面横向溢出、console errors 0。 |
| 启动脚本 | start_demo.ps1 -Port 8000 实跑成功；/ 与 /docs 200，健康状态从未加载变为加载后CUDA；第一次POST照片8.391s含懒加载，随后该结果内部wall555.847 ms；视频POST wall2335.972 ms、10.274帧/s、97.332ms/帧、峰值452.32 MiB（这次比CLI那次快，是运行波动，不是保证）。 |

浏览器截图：runtime/qa/frontend_home.png、frontend_photo_result.png、frontend_video_result.png。结果：runtime/cli_acceptance/photo_result.json、video_result.json。示例来自 demo_samples/manifest.json 中预先记录的选择，未改动源图/源视频。
官网式界面截图（2026-12-25 晚）：runtime/qa/site_home.png、site_devlog_01.png、site_devlog_framework.png、site_devlog_metrics.png、site_code.png、site_api_docs.png、site_download.png、site_mobile_home.png；站点 QA 37/37 通过。旧上传流的3张截图为 frontend_home/photo_result/video_result.png。

**性能口径**：这些是上传后某段24帧视频的实际端到端流水线读数，含解码、检测、RTMPose、跟踪、分类、序列化前置；不是检测单模型、不是全体模型平均、也不是实时摄像头 FPS。模型卡中的 MLP 0.2144 ms/样本和 STGCN 3.438 ms/窗只是历史同结构单模型分类器前向，不含其他阶段/集成/IO，不能直接当当前 ensemble 成绩。每次 job 的 timings_ms 和 performance 才是本次读数。

## 5. 已验证的模型/工程边界

- RTMPose：从官方 MMPose config 构建并用本地权重 strict 加载；用旧 JSON 同一 p1-8 bbox 实测，坐标最大差 0，scores 最大差 0.000245（1个样本，不是全面等价证明）。
- 原 RTMPose 只做姿态估计，不提供行为分类；照片来自照片专用 MLP；视频 9 成员是用历史三折最佳权重做平均。当前集成没有重新测精度。
- 检测器在 20 张工程样张上试过 320px 小模型（漏检较多）后改用全分辨率 FPN 并去重；这不是 mAP/Precision/Recall 的正式测试。
- 项目内 risk_policy.validated 恒为 false；系统没有自动报警、权限、多租户、限流、后台任务队列、实时流等功能。
- 样例源是 DsLMF miner_behavior 子集，部分 clip 已参与训练；“20图+20视频”是按类别/来源分层选取的**验收样例**，不可算作 held-out 指标。

## 6. 附加任务清单（未在本轮完成，可独立继续）

1. **精度**：为稀有类补独立 clip 和人工抽查；对操作/摔倒/攀爬的错误做可执行误差分析。没有新数据时，不建议继续只堆 epoch/层数。
2. **标定和拒识**：在 OOF 上做温度标定、类别阈值和低质量窗口拒识；要报接受率与接受集指标。不能把 risk 当置信度。
3. **检测/姿态/跟踪评测**：有 GT 后计算检测 mAP、关键点 PCK/OKS、跟踪稳定性；当前没有人工关键点 GT。
4. **实时与性能**：流式读取、批处理、异步队列、进度/取消/失败重试；用稳定 AC 电源做 p50/p95 端到端 benchmark，并确认真正视频源的 FPS 与抽帧策略。
5. **前端增强**：局部放大、骨架开关、窗口候选对比、结果导出、操作说明、移动端优化。
6. **工程与安全**：依赖 lock/离线安装包、接口边界用例、日志脱敏、权限控制；危险权重需要安全负责人签字后才能作为提示依据，不能作自动告警。

## 7. 可复验入口

- 启动与用法：README.md；配置：miner_demo/configs/demo.yaml；模型卡：miner_demo/model_card.json。
- 单测：miner_demo/tests/test_core.py；结果校验：runtime/validate_demo_outputs.py。
- 截图和浏览器 QA 脚本：runtime/qa/ 与 runtime/qa_frontend_cdp.mjs；CLI：miner_demo/cli.py。
- 官网 QA 脚本：runtime/qa_site_cdp.mjs；站点报告：runtime/qa/site_qa_report.json。离线包构建：scripts/build_offline_bundle.py；清单/大小/sha：runtime/offline_bundle_summary.json。
- 验收样本：../demo_samples/README.md 与 manifest.json/manifest.csv。
- 交付时验收服务由 start_demo.ps1 在 http://127.0.0.1:8000/ 运行；若停止可重跑脚本。模型加载状态、每次预测耗时以返回的 result JSON 为准。


## 8. 官网式前端与离线交付（2026-12-25 晚）

- 新增 miner_demo/frontend/site.css、site.js；index.html 改为官网式长页，app.js/styles.css 的原上传与结果逻辑保留，重构后照片/视频端到端回归通过。
- 顶部通栏导航：开发日志 / 核心代码展示 / API 调用文档 / 软件下载 / GitHub 链接；#home 第一屏仍是照片或视频输入。
- #devlog 为固定高度的框内滚动六章，含团队分工、第2章系统架构图、第3章数据处理与模型选择、第4章 STGCN/MLP 接口与预封装、第5章指标提升表（仅历史 CV/OOF 数字，注有 G5 未过等限制）、第6章技术难点；左侧节点/上一章下一章/进度与滚动同步并支持键盘。
- #api-docs 有快速开始、照片分析、视频分析、响应字段、错误码 5 个标签；base URL 自动为 origin；复制按钮经 CDP 真实点击并校验剪贴板。 #code 现已接入真实 GitHub 仓库链接（目录入口保留，不虚构源码片段）；#download 与 GitHub 仓库卡并排，离线 zip 已建并 HEAD 200。
- 无头 Edge CDP：37/37 checks、console_errors 0；响应式 1024px 和 390px 无页面横向溢出（390px 的顶部导航自身可横滚，不是专门移动端设计）。报告 runtime/qa/site_qa_report.json，截图 runtime/qa/site_*.png。
- 离线包：miner_demo/frontend/downloads/miner_demo_offline_20261225.zip，约324 MiB；由 scripts/build_offline_bundle.py 按 allowlist 打包 .vendor、使用中的权重、必要训练/推理代码、demo_samples 与启动脚本，并写 OFFLINE_MANIFEST.json。**不含**约5 GB 的 Python/Conda 环境、训练数据或 runtime。解压和启动步骤见 OFFLINE_README.md；load_config 自动把路径重定位到解压根；包内副本没有 zip 自身，所以副本的下载入口404是预期。大小/sha/文件条数见 runtime/offline_bundle_summary.json（zip 外）。同一离线包已在 GitHub Release v1.1.0 以 5 个分卷附件发布（part001–part005），请全部下载并按 Release 页面 copy /b 命令按序合并；合并后 SHA-256 97de74b0…。
- 此次改造不涉及新训练、不改变模型权重、训练数据或任何历史指标口径；官网 QA 不是精度测试。

补充（最终 CDP 复测）：在已加载的同一启动服务上再次走照片/视频页面：照片端到端 246 ms；视频端到端 12.58 帧/s；24帧/13轨/15窗，页面无横向溢出，console error=0。与上表数字不同是同机运行波动；这些是单次读数，不能当性能保证。

**结论一句话：照片/视频两条最小垂直链路已演示可用，数据/权重/指标和风险边界透明；尚未达到“可报告独立性能、可安全自动告警”的程度。**
