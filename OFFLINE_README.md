# 矿工姿态与行为识别 Demo — 离线软件包

包名：`miner_demo_offline_20261225.zip`　生成日期：2026-12-25（Asia/Shanghai）

这是一个课程设计演示系统，**不是安全告警产品**。行为 softmax 概率、RTMPose 逐点 confidence 和演示危险分分开显示；危险分权重未经过安全负责人验证。

## 1. 解压与启动（已在这台机器验收）

1. 把压缩包解压到任意目录。解压后应同时看到 `miner_system/`、`research_v2/`、`stgcn_work/`、`third_party/`、`mlp_work/`、`demo_samples/` 和 `rtmpose-m_...pth`。不要只移动其中的某一个子目录；请保持这些目录的相对位置。
2. 已安装的 Python 环境是 `D:/anaconda3.5/envs/stgcn/python.exe`（Python 3.12.13、torch 2.13.0+cu126、torchvision 0.28.0+cu126、CUDA 可用；RTX 4070 Laptop GPU 已验证）。
3. 双击 `miner_system/start_demo.cmd`，或在 PowerShell 运行：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\miner_system\start_demo.ps1 -Port 8000 -OpenBrowser
   ```

4. 浏览器打开 <http://127.0.0.1:8000/>。第一次请求/分析会懒加载模型，耗时数秒。Ctrl+C 停止。

`start_demo.ps1` 默认使用上面那个已安装环境；如果解压到另一个磁盘/目录仍然是同一台机器，仍可直接使用。若要用别的解释器，请加 `-Python <python.exe>`。配置里的 `D:/kuangshan` 前缀会在加载时自动改到这个包所在的根目录（见 `miner_demo/config.py`），所以不要求解压到 D:/kuangshan。

## 2. 包里有什么

- `miner_system/miner_demo/`：FastAPI 服务、CLI、检测→RTMPose→MLP / STGCN 两条推理链路、在线跟踪、危险分、同源长滚动官网前端（含六章开发日志、API 文档页、核心代码目录与 GitHub 入口）。
- `miner_system/.vendor/`：离线准备好的 MMPose / MMEngine / mmcv-lite / MMDetection 等第三方 Python 代码（Python 侧依赖，不需要联网下载）。
- `miner_system/.torch_home/`：推理使用的 Faster R-CNN MobileNetV3-Large FPN 检测器权重。
- `research_v2/final/deliverables/`：实际使用的 12 个分类权重：3 个 MLP（照片单帧）与 9 个 D97 STGCN（视频时序，3 seeds × 3 folds）。
- `stgcn_work/`、`mlp_work/`、`third_party/`：推理所需的最小源码/配置/3 折标准化统计；`third_party/st-gcn` 含官方 STGCN 代码和 CrowdPose14 图，`third_party/mmpose-main` 含官方 RTMPose 配置。
- `rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth`：RTMPose-M 权重。
- `demo_samples/`：20 张照片 + 20 段 24 帧 H.264 视频及来源 manifest；来自 DsLMF miner_behavior 子集，**可能含训练 clip，仅用于演示/工程验收，不是独立测试**。
- `miner_system/README.md`、`DEMO_REPORT.md`、`OFFLINE_MANIFEST.json`：说明、实测记录、本包逐文件大小和 SHA256。
- `docs/REPRODUCTION_GUIDE.md`、`README.md`：三个模型的引用与原论文、数据来源地址、环境安装与复现步骤（v1.1.0 刷新版随包附带）。

## 3. 包里故意不含什么

- 没有打包 Python/conda 环境本体（`D:/anaconda3.5/envs/stgcn` 约 5 GB），因为镜像不是可搬运的虚拟环境；目标机器需要先准备可用的 Python 3.12 + CUDA 版 torch/torchvision。已固定依赖版本见 `miner_system/requirements-demo.txt`。
- 不含训练用的原始 DsLMF 图像/标注与 CrowdPose 全量数据、训练日志、CV 网格、tensorboard 等训练产物；不改变或覆盖已有研究数据。
- 未打包 `miner_system/runtime/` 的验收日志和上传作业；每次运行会重新生成。
- 解压后的离线副本不包含当前这个 zip 自身，所以副本页面“软件下载”的 `HEAD` 请求会指向不存在的文件；**请从原站点（D:/kuangshan/miner_system 下）下载**。如需再生成下载包，可用 `miner_system/scripts/build_offline_bundle.py`。
- GitHub 仓库：<https://github.com/moodzzlizi/AUST-miner-pose-lab> 。页面的「打开 GitHub 仓库」和核心代码展示目录链接直接指向该仓库；本离线包不含 `.git` 历史，完整 commit 记录看在线仓库/Release。

## 4. 两条推理链路与边界

- 照片：人体检测 → RTMPose-M 14 点 → 56 维单帧特征 → M0 MLP 3 成员概率平均 → 8 类 + 演示危险分。照片没有时间轴，不执行 STGCN。
- 视频：逐帧检测 / RTMPose → 相邻帧 IoU+姿态匈牙利跟踪 → 同轨连续 T=8 滑窗（当前步长 1）→ D97 STGCN 9 成员平均 → 行为 / 演示危险分 / 窗口时间线。丢帧、歧义或不足 8 帧不硬接出行为。
- 14 个关键点与 8 类顺序、valid_mask、bbox √area 归一化、各 fold 的 z-score 统计都在包内 `miner_demo/preprocess.py` 与配置中；不要混用不同 fold 的标准化。
- 本包是本地演示（无登录、无多租户、无实时 RTSP、无安全报警资质）。模型指标是历史 CV/OOF，当前集成没有独立泛化指标；20+20 样例不能报准确率。

## 5. 快速自检

在解压根目录的 `miner_system/` 下运行（PowerShell）：

```powershell
cd <解压目录>/miner_system
& 'D:/anaconda3.5/envs/stgcn/python.exe' -m unittest discover -s miner_demo/tests -t . -v
```

单测覆盖 mask、标准化、softmax、跟踪窗口、风险阈值；随后双击 `start_demo.cmd` 验证网页。`OFFLINE_MANIFEST.json` 可用来核对文件大小与 SHA256。
