# 矿工姿态与行为识别 Demo

> **v2.0.0 完整便携版（2026-12-26）**：自带 Python 3.12 + CUDA/PyTorch 环境的完整软件已发布在 [GitHub Release v2.0.0](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0)。下载全部分卷、合并解压后双击根目录 `启动软件.exe`，无需安装 Python/Conda；源码构建见 `portable_build/README.md`。

> 课程设计的最小可运行端到端垂直切片（2026-12-25）。  
> 这是研究与演示系统，**不是安全告警产品**；行为概率、关键点置信度和演示危险分不是同一件事。
>
> 2026-12-25 晚：已加上同源官网式长滚动页面，第一屏仍是照片/视频上传；开发日志、API 文档、核心代码入口（真实 GitHub 链接）和离线下载见下方与第 9 节。

## 1. 启动

在本机双击 **start_demo.cmd**，或在 PowerShell 执行：

~~~powershell
cd D:/kuangshan/miner_system
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_demo.ps1 -Port 8000
~~~

然后打开 <http://127.0.0.1:8000/>。FastAPI 文档在 <http://127.0.0.1:8000/docs>。  
Ctrl+C 停止。端口被占用可改 -Port（如 8001）。脚本使用独立解释器 D:/anaconda3.5/envs/stgcn/python.exe，不依赖 conda init 或 PATH。

交付时曾用 **start_demo.ps1 -Port 8000** 验证：GET /、/api/v1/health、/api/v1/model-card、照片 POST、视频 POST 都是 200。模型首次请求才懒加载，约数秒；之后的快速推理数值见验收报告。

* -OpenBrowser 参数存在，start_demo.cmd 会自动请求它；命令行直接调用可省略。
* 页面只依赖本机同源静态资源；没有云端上传、账号、实时 RTSP/摄像头或真实报警。
* 上传文件最大 100 MiB，只接受常见图片/视频扩展名。作业与结果保存在 runtime/jobs/<job_id>/。

## 2. 两条输入链路

**照片 → 单帧行为 MLP**

输入 RGB 图片 → person 检测 → RTMPose-M 14 点 → 合法性 mask 与归一化 → 56 维单帧特征 → M0 MLP 3-seed 集成 → 8 类概率 + 演示危险分。

照片没有时间轴，**不走 STGCN、不做跟踪**；照片行为只是单帧分类器的估计。

**视频 → 骨架时序 STGCN**

解码 → 逐帧 person 检测 → RTMPose-M 14 点 → 相邻帧在线跟踪 → 同轨 T=8 滑动窗（步长 1）→ 官方 STGCN B0 的 9 成员（3 seeds × 3 folds）平均 → 该轨最近到期窗口的行为、概率和危险分。

- 每帧检测阈值 0.30、最多 8 人；全分辨率 Faster R-CNN MobileNetV3-FPN，随后用 IoU>=0.30 且交叉占小框>=0.80 的贪心去重。
- 跟踪只与上一帧做 IoU>=0.30、cost=1−IoU+0.10×pose_distance 的匈牙利匹配；cost 与次优相差<0.05 时保守断轨；丢帧即失联，不跨缺口接回。person_index 不是 track_id。
- 同一轨第 8 帧起可出现第一个窗；之后每新增 1 帧滑一步。一个轨不够 8 帧连续时，该轨没有 STGCN 行为（null），不是把它复制成 8 帧。
- 每个窗只取同轨连续 8 帧；不插值、不跨轨、不跨场景。
- 每个 STGCN 成员用自己的 fold-train 均值/方差标准化；9 成员对 softmax 取平均。不是新训练出的模型，也不是一个新的“全量集成”评估。

## 3. 模型与输入契约

类别顺序：walking, sitting, standing, operation, stoop, lean_against, tumble, climb_over  
中文：行走、坐姿、站立、操作、俯身、倚靠、摔倒、攀爬。

14 点：left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, top_head, neck。  
骨架边与点序见返回结果的 skeleton_edges / keypoint_names（来自 CrowdPose14 队友规范）。

- valid_mask = 坐标/分数有限 AND 0<=x<W AND 0<=y<H AND 0<=score<=1；**不截断越界置信度，不把插值当高置信**。无效点的四通道为 0，低置信但合法的点仍保留。
- bbox 中心平移，除以 sqrt(bbox 宽×高)，z-score 标准化。MLP 的 56 维为 14×(x_std,y_std,confidence,valid_mask)。
- STGCN 输入 (N,4,8,14,1)，通道为 x_std,y_std,confidence,valid_mask；按 fold 统计标准化。
- 权重与指标来源见 miner_demo/model_card.json：
  - 照片：D:/kuangshan/research_v2/final/deliverables/mlp_alpha035_refit_seed{42,43,44}_final.pth；M0 结构 + α=0.35 稀有类训练过采样；每成员 16,456 参数，3 成员共 49,368（仅分类器）。
  - 视频：D:/kuangshan/research_v2/final/deliverables/stgcn_D97_seed{42,43,44}_fold{0,1,2}_best.pth；每成员 2,631,328 参数，9 成员共 23,681,952（仅分类器）。
- 两张图的 CV 指标与旧 test、当前集成输出不能混同：当前 20 个样本只做工程验收，不能报准确率。旧的 test 已用于结论，不能再当独立测试集。

## 4. 危险分（演示）

risk = 100 × Σ_c p_c w_c，w 在 miner_demo/configs/demo.yaml 配置：  
walking 0.20、sitting 0.15、standing 0.10、operation 0.45、stoop 0.40、lean_against 0.35、tumble 0.95、climb_over 0.85。  
阈值：低 <25，中 <50，高 <75，其余 critical。**权重未经安全负责人确认，只是演示启发式，不是伤害概率、安全裁定或报警依据。**

RTMPose 逐点 confidence、行为 softmax 概率、危险分应当分开显示。softmax 未校准，关键点 confidence 不能当定位精度，也没有人工骨架 GT 可用于 PCK/OKS。

## 5. API

本地 FastAPI + 同源原生前端（无 CDN/外部库）。
当前页面为官网式长滚动单页：通栏顶部导航固定，菜单依次为开发日志、核心代码展示、API 调用文档、软件下载、GitHub 链接；第一屏仍保留照片/视频输入和原结果面板。开发日志是框内独立滚动 6 章，API 有 5 个标签页。详见第 9 节。

| 方法与路径 | 作用 |
|---|---|
| GET /api/v1/health | 服务状态、模型是否已加载、设备 |
| GET /api/v1/metadata | 模型、类别、点序、窗口、风险配置 |
| GET /api/v1/model-card | 训练来历、CV 指标、限制 |
| GET /api/v1/jobs | 最近作业摘要 |
| GET /api/v1/jobs/{id} | 作业 + 结果 + URL |
| GET /api/v1/jobs/{id}/result | 结果 JSON |
| GET /api/v1/jobs/{id}/input | 原始上传 |
| POST /api/v1/analyze/image | multipart 字段 file；返回 job_id,result,job_url,input_url |
| POST /api/v1/analyze/video | 同上，视频；结果包含逐帧框/骨架、窗口、时间线 |

（以 /openapi.json 和源码 api.py 为准；OpenAPI 列出 10 条应用路径，/docs 与根页可访问。）

示例：

~~~powershell
& 'D:/anaconda3.5/envs/stgcn/python.exe' -m miner_demo.cli image --input 'D:/kuangshan/demo_samples/photos/photo_01_0005075.jpg' --out 'D:/kuangshan/miner_system/runtime/cli_acceptance/photo_result.json'
& 'D:/anaconda3.5/envs/stgcn/python.exe' -m miner_demo.cli video --input 'D:/kuangshan/demo_samples/videos/video_01_p214_210-233.mp4' --out 'D:/kuangshan/miner_system/runtime/cli_acceptance/video_result.json'
~~~

CLI 另有 serve（--host/--port/--log-level）与 metadata（--out）。运行目录建议是 D:/kuangshan/miner_system。

结果顶层字段：schema_version、mode、status、created_at、filename、input、device、device_name、warnings、timings_ms、timings_ms_total、performance、class_names、keypoint_names、skeleton_edges、risk_policy、photo 或 video。  
照片 people 包括 bbox、detection_score、keypoints（14×[x,y,score,valid]）、keypoint_quality、behavior、risk。  
视频含 fps、frame_count、frames（每人 track_id、bbox、keypoints、可空 behavior/risk）、tracks（帧数、窗口数）、window_predictions（窗口起止帧、8 类概率、风险）。  
status 可能为 completed / no_person / partial / insufficient_temporal；不足 8 连续帧时不要硬给行为。

## 6. 验收样本与证据

D:/kuangshan/demo_samples 含 20 张原图 + 20 段 24 帧 H.264 视频（编码时基 8 fps；不是源摄像头 FPS），以及 manifest.json、manifest.csv、README.md。视频是按上游 clip 帧号取连续段后编码，不是凭空拼帧；本轮质量优先重选了样例，照片覆盖 6 类、视频覆盖 4 类；20 段视频来自 16 个 clip，与照片有 6 个 clip 相交（其中 photo_07 的帧 398 在 video_05 片段内）。两者都源于 DsLMF miner_behavior 研究数据，其中一些 clip 已用于模型训练，只用于**展示和工程验收**，不是独立测试，更不能报精度。

- 单测 11/11 通过：miner_demo/tests/test_core.py。
- CLI 与 HTTP 真实验收产物：runtime/cli_acceptance、runtime/qa、runtime/validation_checks.json、DEMO_REPORT.md。
- 同源前端用无头 Edge + CDP 真实上传/点击验证：首页、照片结果、视频结果及 console 错误检查（最终 0 个错误）；截图在 runtime/qa/。
  重构后另行跑了官网交互 QA：37/37 通过（导航、框内章节滚动、API 标签/复制、下载 HEAD、1024/390px 无页面横向溢出），console errors 0；报告 runtime/qa/site_qa_report.json。
- 启动脚本已验证：python 3.12.13 + torch 2.13.0+cu126 + torchvision 0.28.0+cu126（已改用 CUDA 构建），CUDA True，设备 NVIDIA RTX 4070 Laptop GPU。MMPose 依赖放在 .vendor，检测权重缓存在 .torch_home。

## 7. 目录

- miner_demo/api.py：FastAPI 上传、job 持久化、同源前端挂载。
- miner_demo/pipeline.py：DemoRuntime，串起检测→姿态→跟踪→分类→风险→性能。
- miner_demo/vision/：torchvision Faster R-CNN 检测、MMPose RTMPose 适配与 bootstrap。
- miner_demo/classifiers/：3 成员 MLP、9 成员 STGCN 集成。
- miner_demo/tracker.py、preprocess.py、risk.py：在线跟踪、14 点输入契约、演示风险。
- miner_demo/frontend/：官网 index.html、site.css、site.js、favicon.svg；原上传/结果逻辑在 app.js、styles.css；downloads/ 放离线 zip。
- miner_demo/configs/demo.yaml：阈值、权重、模型/数据路径。
- runtime/qa/：前端口径截图；runtime/cli_acceptance/：CLI 结果；runtime/jobs/：HTTP 作业。
- scripts/prepare_demo_samples.py：验收样本准备；../demo_samples/：最终 20+20 样例。

## 8. 已知限制

1. 全链路没有在独立测试集上评估过精度。模型选择的 CV/OOF 不衡量当前 ensemble 的真实泛化；不能把 CV 表格说成当前系统实测准确率。
2. 检测器、RTMPose、跟踪、风险权重没有完整 GT 验收；阈值/NMS/跟踪参数仅作工程试调。原 RTMPose 无人工关键点 GT，不能报 PCK/OKS。
3. 原训练稀有类 operation/tumble/climb_over 绝对 F1 很低；STGCN D97 是按用户“综合指标优先”选择，原预注册 G5 稀有类门槛未过。不能自动告警或用危险分布做安全决策。
4. 处理的是上传后离线批处理，不是实时摄像头/RTSP/流式服务；已测速度是特定文件的一次工程读数，不是质量保证或端到端平均基准。
5. 只在本机单用户使用：无登录/权限/多租户/限流/任务队列/取消；请不要直接暴露公网。
6. 输入视频生成的 8 fps 只是 H.264 容器时基；原数据没有可确认的原始 FPS/时间戳。窗口步长 1 比某些旧配置更密，只是同一训练模型推理窗更密，不改变训练数据/权重。

详细实测、命令、截图哈希和后续附加任务见 **DEMO_REPORT.md** 与 runtime/acceptance_summary.json。

## 9. 官网式长页与离线包（2026-12-25 更新）

前端改成同源长滚动官网式界面，**原有上传/结果功能保持不变**。控制文件是 miner_demo/frontend/index.html、site.css、site.js；旧 styles.css、app.js 继续负责上传与结果。

- Sticky 顶部通栏导航：开发日志、核心代码展示、API 调用文档、软件下载、GitHub 链接；宽屏另有右侧章节轨道，滚动高亮当前章节。
- #home 是第一屏：照片/视频模式切换、拖拽或选择文件、分析按钮、骨架/框叠加、概率、置信度和演示危险分。
- #devlog：6 章按“整体开发思路 → 数据处理 → 模型训练 → 模型调优 → 系统框架搭建 → 难点和取舍”放在固定高度的框内独立滚动；左侧节点 / 01–06 进度 / 上一章 / 下一章与框内滚动同步，支持键盘。
- #api-docs：快速开始 / 照片分析 / 视频分析 / 响应字段 / 错误码 5 个标签；base URL 自动为当前 origin；代码块带复制。字段以 /openapi.json 为准。
- #code：已接入真实 GitHub 仓库链接 https://github.com/moodzzlizi/AUST-miner-pose-lab；六个主要目录（vision / classifiers / frontend / stgcn_work tuning_v3 / mlp_work / research_v2 final）分别链接到仓库内 tree/main 目录，不虚构源码片段。顶部 GitHub 菜单与下载区 GitHub 卡也指向该仓库；页脚保留 #github 卡内锚点。
- #download：与 GitHub 卡并排。miner_demo/frontend/downloads/miner_demo_offline_20261225.zip 是约324 MiB的直接下载包，包含 .vendor、所有权重、必要训练代码、20+20 样例与启动脚本；**不含**约5 GB的 Python/Conda 环境、训练数据和 runtime。解压与启动看 OFFLINE_README.md，load_config 会把绝对路径重定位到解压根。zip 由 scripts/build_offline_bundle.py 构建，大小/hash/文件清单记录在 runtime/offline_bundle_summary.json（不在 zip 内）。包里的副本没有该 zip 自身，副本上的下载链接会404，这是预期。GitHub Release v1.1.0 也以 5 个分卷附件提供该包（包内随附 docs/REPRODUCTION_GUIDE.md）：下载全部分卷并按 Release 页面的 copy /b 命令按序合并（合计 339,395,257 字节，合并后 SHA-256 97de74b0…）。
- 官网交互用无头 Edge + CDP 实测37/37通过，console errors 0：导航/滚动高亮、章节框内滚动与键盘、标签切换、点击复制（剪贴板内容一致）、下载 HEAD 200、1024px与390px无页面横向溢出。脚本 runtime/qa_site_cdp.mjs，报告 runtime/qa/site_qa_report.json，截图 runtime/qa/site_*.png。390px 的顶部导航自身可横向滑动（页面不溢出），不是专门的移动端设计。
- 此次只改前端/文档/离线交付，不改模型、训练数据、权重或指标口径。
