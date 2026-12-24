# stgcn 训练环境说明

创建日期：2026-12-24。独立 conda 环境，名称为 `stgcn`，路径 `D:\anaconda3.5\envs\stgcn`。

## 环境规格

- Python 3.12.13；PyTorch 2.13.0+cu126；CUDA 可用（RTX 4070 Laptop GPU，8188 MiB）。
- 用 `conda create --name stgcn --clone gputorch --copy --yes` 从 gputorch 复制创建，共 20 个 conda 包、43,473 个文件，约 4.81 GiB。
- 含 numpy 2.5.1、pandas 3.0.3、scikit-learn 1.9.1、scipy 1.18.0、PyYAML、tqdm、matplotlib、pillow、onnxruntime、networkx。
- 已通过 `pip check`（No broken requirements found）和 CUDA 前向/反向传播测试。
- 使用纯 PyTorch 实现 ST-GCN 时不需要 mmpose/mmcv，也不需要额外安装 CUDA Toolkit。

## 启动方式

旧版 conda 没有 `conda init`，在本机 PowerShell 中直接指定环境的 python.exe 最稳妥：

```powershell
& 'D:\anaconda3.5\envs\stgcn\python.exe' --version
& 'D:\anaconda3.5\envs\stgcn\python.exe' -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

也可以用 cmd 激活该环境：

```
cmd.exe /k "D:\anaconda3.5\Scripts\activate.bat stgcn"
```

## 环境隔离验证

- 此环境与 gputorch 使用不同的 sys.prefix：`D:\anaconda3.5\envs\stgcn`。
- 使用 `--copy` 创建：扫描两个环境各 43,473 个文件，stgcn 中没有多硬链接文件，与 gputorch 没有共享文件 ID。
- 创建前后 gputorch 的 pip freeze 完全一致；未修改全局 PATH，未安装全局包。后续安装包时只调用 stgcn 环境的 python.exe -m pip。

## 数据准备现状（2026-12-24）

工作区目前只有 DsLMF 原始 YOLO 标注，还没有 RTMPose 生成的关键点/轨迹/窗口数据，因此本环境尚未对真实 DsLMF 骨架数据启动训练。数据准备路线：小样本 RTMPose 试推理 → 全量伪标注 + 逐人跟踪 → 按 sequence 分组构造 16/32 帧窗口 → ST-GCN。
