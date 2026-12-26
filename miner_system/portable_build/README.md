# MinerPoseLab 便携版 v2.0.0 — 构建源码

本目录是 GitHub Release v2.0.0 完整便携包的可复现构建源码。普通用户只需下载 Release 的 ZIP 分卷，解压后双击根目录 `启动软件.exe`，无需执行这里的步骤。

## 文件

- `build_portable_stage.py`：从当前源码树和本地训练环境组装 `portable_build/MinerPoseLab_Portable_v2.0.0/`。
- `PortableLauncher.cs`：根启动器 C# 源码。检查 bundled Python、选择空闲端口、启动 uvicorn、等待 health+模型预热、打开浏览器；Job Object 在窗口关闭时终止子服务。
- `PORTABLE_README.md`、`使用说明.txt`：随包发布的用户说明（构建时复制进 stage 根）。
- `pack_portable.py`：全量 zip（ZIP_DEFLATED level 1，媒体文件 stored）与 SHA-256。
- `extract_portable_verify.py`、`portable_import_test.py`、`portable_api_smoke.py`：解压到新路径、精简环境导入、照片/视频 API 冒烟。
- `../scripts/build_static_preview.py`：把正式官网内嵌成单文件离线预览（不参与便携包运行）。

## 构建（Windows x64，在作者构建机）

```powershell
$root = 'D:\kuangshan'
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
& $py "$root\miner_system\portable_build\build_portable_stage.py"
$csc = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $csc /nologo /codepage:65001 /target:exe /platform:x64 /optimize+ /r:System.dll /r:System.Core.dll /out:"$root\portable_build\MinerPoseLab_Portable_v2.0.0\启动软件.exe" "$root\miner_system\portable_build\PortableLauncher.cs"
& $py "$root\miner_system\portable_build\pack_portable.py"
```

`build_portable_stage.py` 把源环境 `D:/anaconda3.5/envs/stgcn` 复制为 stage 的 `runtime/python/`，并把 torchlight 的 editable `.pth` 重定位为包内相对路径；它不会修改原开发环境。随后在 stage 根写入 `PACKAGE_INFO.json`，记录版本 2.0.0、launcher SHA-256 和顶层条目。`.vendor`、`.torch_home`、`runtime/python`、ZIP 等大文件由仓库 `.gitignore` 排除，不进 Git 历史。

## 验证顺序

1. 从 stage 的 `runtime/python/python.exe` 在精简 PATH、清除 `PYTHONPATH`/`PYTHONHOME`/`PYTHONUSERBASE` 下运行 `portable_import_test.py`。
2. 启动 stage 根 `启动软件.exe --no-browser --port 8765`，等 `/api/v1/health` 返回 `model_loaded:true`，运行 `portable_api_smoke.py`（照片 1 人 walking 0.890；24 帧视频 17 窗 standing 0.954 等）。
3. 仅结束 launcher，确认包内 Python 子进程退出、端口不监听（Job Object）。
4. 清理 stage 的 `miner_system/runtime/jobs/` 下测试 job，只保留空 `_uploads/`，再打包。
5. 把 ZIP 解压到含中文和空格的新目录，重复启动和 API 冒烟；记录见 `docs/PORTABLE_V2.0.0_VERIFICATION.md`。

GitHub Release 单资产上限约 2 GB，最终约 3.76 GB 的 ZIP 以两份分卷上传；下载全部分卷放同一目录，按 Release 页面命令合并后校验 ZIP 总 SHA-256 再解压。

## 说明

- 该便携包面向 Windows 10/11 x64 + NVIDIA 8GB 级显卡；构建机是 RTX 4070 Laptop 8GB，RTX 4060 8GB 同级别但未实机验证；无 CPU 回退。
- 不包含全量原始训练数据、CrowdPose/DsLMF 原图或标注；`demo_samples/` 是同源演示样例，不是独立测试集。
- 这是课程设计原型，不是安全告警系统。
