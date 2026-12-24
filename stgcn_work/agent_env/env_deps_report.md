# env-deps / task-1 完成报告

日期：2026-12-24；执行者：env-deps
环境：`D:\anaconda3.5\envs\stgcn\python.exe`（Python 3.12.13，pip 26.1.2）

## 结论

- h5py 3.16.0（cp312-win_amd64 二进制 wheel）已安装。
- torchlight 1.0 已以 editable 方式安装，指向 `D:\kuangshan\third_party\st-gcn\torchlight`。
- torch 2.13.0+cu126、torchvision 0.28.0、numpy 2.5.1 版本未变（pip freeze 差异仅新增 h5py 与 torchlight）。
- `pip check`：No broken requirements found.
- 未改任何源码；editable 安装未在源码树产生 egg-info/build 目录（源码树只有原 `torchlight/` 与 `setup.py`）。

## 精确命令（均用 stgcn 环境 python.exe -m pip）

```powershell
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
# 1) h5py，强制二进制 wheel
& $py -m pip install --only-binary=:all: h5py
# 2) torchlight editable（compat 模式，原因见下）
& $py -m pip install --no-build-isolation --config-settings editable_mode=compat -e 'D:\kuangshan\third_party\st-gcn\torchlight'
```

### 关键坑：默认 editable（meta-path finder）会被 st-gcn 根目录的同名 `torchlight\` 目录遮蔽

- 首次 `pip install --no-build-isolation -e ...` 使用 setuptools 默认 lenient editable（`__editable___torchlight_1_0_finder.py` 注册在 sys.meta_path 末尾）。
- 从 `D:\kuangshan\third_party\st-gcn` 运行 `import torchlight` 时，cwd 在 sys.path[0]，目录 `third_party/st-gcn/torchlight/`（项目根，无 `__init__.py`）被 PathFinder 识别为 namespace package，先于 meta-path finder 返回：`torchlight.__file__ is None`，`from torchlight import import_class` 报 `ImportError: cannot import name 'import_class' from 'torchlight' (unknown location)`。运行 `python main.py` 也会触发。
- 修复：改用 `--config-settings editable_mode=compat` 重装。现在 pth 为 `D:\anaconda3.5\envs\stgcn\Lib\site-packages\__editable__.torchlight-1.0.pth`，内容是一行 `D:\kuangshan\third_party\st-gcn\torchlight`；PathFinder 扫到后面的常规包 `torchlight\torchlight\__init__.py` 并正确返回它。
- `direct_url.json`: `{"dir_info": {"editable": true}, "url": "file:///D:/kuangshan/third_party/st-gcn/torchlight"}`。

## pip list 关键版本：安装前 → 安装后

| 包 | 安装前 | 安装后 |
|---|---|---|
| numpy | 2.5.1 | 2.5.1 |
| torch | 2.13.0+cu126 | 2.13.0+cu126 |
| torchvision | 0.28.0 | 0.28.0 |
| h5py | （未安装） | 3.16.0 |
| torchlight | （未安装） | 1.0 |

`Compare-Object pip_list_before.txt pip_list_after.txt` 仅两行：`=> h5py==3.16.0`、`=> torchlight==1.0`。
完整列表：`pip_list_before.txt` / `pip_list_after.txt`；安装日志：`install_h5py.log`、`install_torchlight_editable.log`（首次默认 editable，失败方案）、`install_torchlight_editable_compat.log`（最终成功）。

## 验证输出（均 exit 0）

### A. 从 `D:\kuangshan\third_party\st-gcn` 运行 verify_env.py（cwd 即 st-gcn 根）

命令：`& $py -c "exec(open(r'D:\kuangshan\stgcn_work\agent_env\verify_env.py', encoding='utf-8').read())"`（workdir=`D:\kuangshan\third_party\st-gcn`）

```text
cwd: D:\kuangshan\third_party\st-gcn
python: D:\anaconda3.5\envs\stgcn\python.exe
version: 3.12.13
numpy: 2.5.1 D:\anaconda3.5\envs\stgcn\Lib\site-packages\numpy\__init__.py
torch: 2.13.0+cu126 D:\anaconda3.5\envs\stgcn\Lib\site-packages\torch\__init__.py
h5py: 3.16.0 D:\anaconda3.5\envs\stgcn\Lib\site-packages\h5py\__init__.py
h5py hdf5: 2.0.0
torchlight: n/a D:\kuangshan\third_party\st-gcn\torchlight\torchlight\__init__.py
h5py roundtrip OK: (3, 4) float32 66.0
import_class -> processor.processor.Processor
torch cpu matmul OK: (2, 2) True
torch cuda available: True
dist torchlight: 1.0
dist h5py: 3.16.0
direct_url torchlight: {"dir_info": {"editable": true}, "url": "file:///D:/kuangshan/third_party/st-gcn/torchlight"}
PY_EXIT=0
```

（日志：`verify_from_stgcn.log`；脚本：`verify_env.py`。h5py roundtrip 在 agent_env 内写读临时 `h5py_smoke.h5` 并删除。）

### B. 从工作区根目录 `D:\kuangshan` 的最小 import

```powershell
& $py -c "import h5py, torchlight; from torchlight import import_class, IO, str2bool, DictAction, visible_gpu; print('h5py', h5py.__version__); print('torchlight', torchlight.__file__); print('imports OK')"
```

```text
h5py 3.16.0
torchlight D:\kuangshan\third_party\st-gcn\torchlight\torchlight\__init__.py
imports OK
IMPORT_EXIT=0
```

### C. 从 st-gcn 根目录导入真实处理器

```powershell
Set-Location D:\kuangshan\third_party\st-gcn
& $py -c "import torchlight, h5py; from processor.recognition import REC_Processor; print('REC_Processor OK:', REC_Processor.__module__ + '.' + REC_Processor.__name__); print('torchlight:', torchlight.__file__)"
```

```text
REC_Processor OK: processor.recognition.REC_Processor
torchlight: D:\kuangshan\third_party\st-gcn\torchlight\torchlight\__init__.py
EXIT=0
```

（日志：`verify_processor_import.log`）

### D. pip check

```text
No broken requirements found.
CHECK_EXIT=0
```

### E. pip metadata

```text
torchlight 1.0  Location: D:\anaconda3.5\envs\stgcn\Lib\site-packages
Editable project location: D:\kuangshan\third_party\st-gcn\torchlight
h5py 3.16.0  Location: D:\anaconda3.5\envs\stgcn\Lib\site-packages  Requires: numpy
__editable__.torchlight-1.0.pth -> D:\kuangshan\third_party\st-gcn\torchlight
```

## 范围外观察（未处理，未安装）

- 从 st-gcn 根执行 `python main.py --help` 仍失败：`processor/demo_old.py` 第 9 行 `import skvideo.io` → `ModuleNotFoundError: No module named 'skvideo'`；随后 demo_realtime/demo_offline 还需要 `cv2`，`imageio` 也未安装。
- 这三个 demo 模块属于 requirements.txt 的 extras（opencv-python、imageio、scikit-video）；本次任务只授权 h5py + torchlight，未安装。`processor/recognition.py`、`processor/processor.py` 导入链已正常。
- 若 lead 需要完整 `main.py --help`，需另行安装 opencv-python、imageio、scikit-video（建议同样用 `--only-binary=:all:` 并先 dry-run 确认不动 torch/numpy）。

## 产物清单（都已写入 stgcn_work/agent_env/）

- `pip_list_before.txt`, `pip_list_after.txt` — 安装前后完整 pip freeze
- `install_h5py.log`, `install_torchlight_editable.log`, `install_torchlight_editable_compat.log` — pip 输出
- `verify_env.py`, `verify_from_stgcn.log`, `verify_processor_import.log` — 验证脚本/日志
- `env_deps_report.md` — 本报告
