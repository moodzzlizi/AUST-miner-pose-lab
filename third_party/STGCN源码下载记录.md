# ST-GCN 源码下载记录

- 来源仓库：https://github.com/yysijie/st-gcn
- 下载分支：master
- 下载日期：2026-12-24
- 压缩包：D:\kuangshan\third_party\st-gcn-master.zip（20,194,485 字节）
- 压缩包 SHA-256：27AA1E4814ACF3BCDCC47AF59DA76F640A792A5709D73B5D64E2A82DFAA4651C
- 解压目录：D:\kuangshan\third_party\st-gcn（72 个文件，21,131,959 字节）

## 内容
- 训练入口 main.py；处理器 processor/recognition.py；模型 net/st_gcn.py；图定义 net/utils/graph.py。
- 数据约定：feeder/feeder.py，.npy 形状 N,C,T,V,M，pickle 保存 sample_name 和 label。
- 示例训练配置：config/st_gcn/ntu-xsub/train.yaml。

## 兼容性只读检查（stgcn 环境）
- 30 个 .py 文件均通过 Python 3.12 AST 语法解析。
- 原版 Model 在 OpenPose 18 点、num_class=8、T=16 的 CPU 前向/反向试跑成功：输出 (2,8)，参数量 3,076,396；未进行训练。
- 当前 stgcn 环境可直接导入模型，但训练入口还缺 h5py，且 torchlight 尚未安装到环境；原代码内附 torchlight 源码目录。
- 原版 Graph 只有 openpose 18 点和 NTU 25 点等固定布局，DsLMF/CrowdPose 的 14 点骨架需补图结构后才能训练。
- 原版训练日志主要给 Top-K，课程需要的 Macro-F1、混淆矩阵、最佳权重选择等还需按方案补充。

## 说明
- 本目录是官方历史版本（README 指向 MMSkeleton）；本次未修改原源码、未安装新依赖、未开始训练。