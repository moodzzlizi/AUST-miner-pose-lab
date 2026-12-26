# MinerPoseLab 便携版 v2.0.0 — 构建与验收

日期：2026-12-26（Asia/Shanghai）。本包是 GitHub Release v2.0.0 的完整 Windows 便携软件，源码与构建脚本同步在 `miner_system/portable_build/`。

## 1. 构建内容与版本

- `build_portable_stage.py` 从 `D:/anaconda3.5/envs/stgcn` 复制 Python 3.12.13 + CUDA 12.6 torch 2.13.0+cu126 + torchvision 0.28.0+cu126 等运行时（30,305 文件，约 4,764 MB）到包内 `runtime/python/`。
- 复制隔离依赖 `.vendor`（MMPose 1.3.2 等）、检测器缓存、最终 RTMPose/MLP/STGCN 权重、FastAPI 官网前端、v2 质量样例、报告、复现指南、README 与便携说明。
- 把 torchlight editable `.pth` 改为包内相对路径；根目录启动器源码为 `PortableLauncher.cs`，编译为 `启动软件.exe`（13,824 字节，SHA-256 `decc8a67b74887c7a26fbf3536def510dce3a1b330379a8f2a7d88e18cbbdfac`）。启动器包含 Job Object KILL_ON_JOB_CLOSE。
- 清理测试作业后 stage：42,101 files，5,928,078,082 bytes；`miner_system/runtime/jobs/` 只保留空 `_uploads/`。
- `PACKAGE_INFO.json` 记录 `package_version: 2.0.0`，顶层目录名 `MinerPoseLab_Portable_v2.0.0`，并列出完整顶层条目。

## 2. 构建机直接验收（stage）

- 精简环境：PATH 仅 `C:\Windows\System32;C:\Windows`，清除 `PYTHONPATH`/`PYTHONHOME`/`PYTHONUSERBASE`，`PYTHONNOUSERSITE=1`。
- 包内 `runtime/python/python.exe` 导入：torch 2.13.0+cu126、CUDA True（RTX 4070 Laptop GPU 8GB）、torchlight 与 MMPose 路径都在 stage 内，`load_config` 的 vendor/checkpoint/path 均存在，`imports_ok`。
- 启动 `启动软件.exe --no-browser --port 8765`：launcher PID 45108 与 Python PID 30360 均为 stage 内路径；`/api/v1/health` 返回 model_loaded:true / device:cuda / device_name:NVIDIA GeForce RTX 4070 Laptop GPU。
- 真实 HTTP API：照片 `photo_01_0005075.jpg` → 200、completed、1 人、top1 `walking` 0.890；视频 `video_01_p214_210-233.mp4` → 200、24 帧、17 窗、top1 前三个 `standing` 0.954/0.805/0.794。客户端耗时约 1.54 s / 3.70 s（单次本地实测，不是 SLA）。
- 仅 Stop-Process launcher PID 45108：2 秒后包内 Python 进程数 0，8765 无监听，证明 Job Object 会随启动窗口关闭结束子服务。

## 3. 打包与远端

打包后的 ZIP 大小、SHA-256、分卷、从新目录解压运行及 GitHub Release 校验，见本文件的仓库最新版本及 `docs/verification/` 下对应记录。最终成品首推 [Release v2.0.0](https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v2.0.0)。

注意：本机为 RTX 4070 Laptop GPU 8GB；RTX 4060 8GB 同级但未实机验证。无 CPU 回退；危险分为演示启发式，不是安全告警产品。

## 4. 最终 ZIP 实测（2026-12-26）

- 成品：`portable_build/MinerPoseLab_Portable_v2.0.0_Windows_x64.zip`，3,761,198,267 B（约 3.50 GiB），ZIP SHA-256 `f1aa301d79e2266f05e3e2863f062eb8c1715089d8331cce2f43bf20aa848518`。
- 归档共有 46,752 entries：42,101 files、4,650 dirs；解压后 5,928,078,082 B。顶层仅 `MinerPoseLab_Portable_v2.0.0/`，`zipfile.testzip()` 为空；ZIP 内只有空 `miner_system/runtime/jobs/_uploads/`，不含测试作业。
- 为 GitHub 2 GB/附件限制切成两卷（1,900,000,000 + 1,861,198,267 B），各卷 SHA-256 如下；重新串流拼接的 SHA-256 与整包一致。
  - `MinerPoseLab_Portable_v2.0.0_Windows_x64.zip.part001` — 1,900,000,000 B — `2abcff2a18a0fa6988bab2ba596e862c02b528e79d4cbae244b25dcbe10eb529`
  - `MinerPoseLab_Portable_v2.0.0_Windows_x64.zip.part002` — 1,861,198,267 B — `34c6a0005907a8ec8d159795149bab124c5dce8cf1e929111777725d6640f8f0`
- 从最终 ZIP 解压到干净目录 `D:/kuangshan/portable_verify/解压 测试目录/MinerPoseLab_Portable_v2.0.0`（44.4 s）后，清点 42,101 files / 4,650 dirs / 5,928,078,082 B，`启动软件.exe` 与空 `jobs/_uploads/` 都存在。
- 在解压副本上重新用精简 PATH 运行包内 Python 导入检查：torch 2.13.0+cu126、CUDA True、torchlight/MMPose/权重/路径都位于解压副本内，`imports_ok`。
- 从解压副本启动根 `启动软件.exe --no-browser --port 8765`：`/api/v1/health` 返回 200、`model_loaded:true`、`device:cuda`、`device_name:NVIDIA GeForce RTX 4070 Laptop GPU`。实际 HTTP API：照片 `photo_01_0005075.jpg` → completed、1 人、walking 0.890；视频 `video_01_p214_210-233.mp4` → 24 帧、17 窗、standing 0.954。
- 关闭该解压副本的 launcher 后 3 秒复查：launcher_count=1（本次启动的）、listener_count=0，说明 Job Object 同步结束服务。验收记录见 `docs/verification/portable_v2_verification.json`。

限制：本机 RTX 4070 Laptop 8GB 实测；RTX 4060 8GB 同级但未实机验证。Windows 10/11 x64 + NVIDIA 驱动，需完整解压，不能只在 ZIP 预览中运行。无 CPU 回退；危险分为演示启发式，不是安全告警产品。
