# MinerPoseLab 便携版 v2.0.0 — Windows x64 / NVIDIA

> 本目录是课程设计演示系统的**自带环境便携包**。解压后双击根目录 `启动软件.exe`，即可启动本机 FastAPI + 同版官网页面。不是安全告警产品。

## 1. 一键启动

1. 将整个 zip 解压到任何可写目录（建议路径短一些，例如 `D:\MinerPoseLab`；支持中文和空格路径）。
2. 进入顶层文件夹 `MinerPoseLab_Portable_v2.0.0`，双击 `启动软件.exe`。
3. 窗口显示“模型加载完成”后，会自动打开默认浏览器；地址形如 `http://127.0.0.1:<自动端口>/`。若未自动打开，把地址复制到 Edge / Chrome。
4. 保持窗口开启。关闭窗口或按 `Ctrl+C` 即可停止本地服务。程序只绑定 `127.0.0.1`，不对外网开放端口。

可选命令行参数：`--port 8765` 指定端口；`--no-browser` 不自动开浏览器；`--help` 显示帮助。默认自动寻找空闲端口。

## 2. 运行要求

- Windows 10/11 x64，NVIDIA 独显（建议 8GB 显存级及以上），安装较新的 NVIDIA 驱动。
- 构建机实测：Windows + RTX 4070 Laptop GPU 8GB。RTX 4060 8GB 同级别但**未实机验证**。
- **无需安装 Python / Conda / CUDA Toolkit**；推理时不需要联网。包内自带 Python 3.12.13、CUDA 版 torch 2.13.0+cu126 / torchvision 0.28.0+cu126、MMPose 等依赖、检测器与全部最终权重。
- 解压后约 5.9 GB。首次模型加载通常数秒到约二十秒；不提供 CPU-only 路径。

## 3. 解压后看到什么

| 路径 | 内容 |
|---|---|
| `启动软件.exe` | 根启动器；检查环境、选空闲端口、启动包内 uvicorn、预热模型、打开浏览器 |
| `runtime/python/` | 便携的 Python + CUDA 依赖环境（重定位后的 torchlight 路径） |
| `miner_system/` | FastAPI、同版官网前端、检测→RTMPose→MLP/STGCN 链路、`.vendor`、`.torch_home` |
| `demo_samples/` | 20 张照片 + 20 段 24 帧视频，新的答辩演示样例；`manifest.json` 有来源/哈希 |
| `research_v2/final/` | 最终分类权重和报告（3 个 MLP + 9 个 STGCN fold 权重） |
| `docs/REPRODUCTION_GUIDE.md` | 三个模型的引用、原论文/数据集地址、环境安装与完整复现 |
| `使用说明.txt` | 给人看的简短启动说明 |

两条推理链和正式官网一致：

- 照片：检测 → RTMPose-M 14 点 → 56 维单帧特征 → MLP M0 × 3 seed → 8 类概率 + 演示危险分。
- 视频：逐帧检测/姿态 → IoU+姿态跟踪 → T=8 同轨连续窗 → STGCN D97 × 9（3 seed×3 fold）→ 行为概率/时间线/危险分。
- 没有 8 个连续同轨帧时返回 `insufficient_temporal`，不用单帧模型冒充视频结果。

## 4. 构建机做过的验收

- 在精简 `PATH`、清除 `PYTHONPATH`/`PYTHONHOME`/`PYTHONUSERBASE` 的环境下，从本包根目录启动 `启动软件.exe --no-browser --port 8765`；`Get-Process.Path` 显示 launcher 与 Python 都来自本包的 `runtime/python/python.exe`。
- health 返回 `model_loaded:true, device:cuda, device_name:NVIDIA GeForce RTX 4070 Laptop GPU`；listen 只绑定 `127.0.0.1`。
- 真实 API：照片 `photo_01_0005075.jpg` → `completed`，1 人，top1 `walking` 0.89；视频 `video_01_p214_210-233.mp4` → 24 帧、17 个窗口、top1 前三个 `standing`（0.954/0.805/0.794）。
- 已测试关闭启动器（终止 launcher）后，子 Python 进程由 Job Object 自动结束、端口释放。
- 顶层 zip 会另行解压到新目录重复启动与健康检查，详见构建目录的验收记录。

## 5. 已知边界

- 这是课程设计，不是生产级安全告警系统。风险分是 `100×Σ行为概率×配置类别权重` 的演示启发式，不是伤害概率或安全裁定。
- 行为模型当前研究口径 Macro-F1 约 40%，稀有行为弱；没有人工关键点/检测/跟踪真值，不报 PCK/OKS/mAP/MOTA。
- `demo_samples/` 中 20+20 是经过挑选的同源演示样例，**不能当独立测试集或准确率依据**；来源与重复/重叠信息见 `demo_samples/README.md`。
- 包中保留了课程报告、复现指南和样本；不含 DsLMF 原始全量图像/标注、CrowdPose 全量数据或训练用原始数据。
- 不要直接用 `miner_system/start_demo.cmd`：它是开发机脚本，里面指向开发机的 anaconda 路径。便携版只使用根目录的 `启动软件.exe`。

## 6. 常见问题

- **SmartScreen 警告**：自行编译、未签名。点“更多信息 → 仍要运行”。
- **浏览器没开**：复制黑窗打印的 `http://127.0.0.1:<端口>/`；不必固定端口。
- **提示 CUDA 不可用**：检查 NVIDIA 驱动/独显；无 CPU 回退。
- **不要只移动 exe**：必须保留同级的 `runtime/` 和 `miner_system/`；请完整解压。
- 页面上的 GitHub / Release 链接需要联网；推理和 demo 样例不需要联网。
