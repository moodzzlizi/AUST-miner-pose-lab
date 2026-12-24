# GitHub 上传与 Release 核验记录

日期：2026-12-25（Asia/Shanghai）

## Git 仓库

- 仓库：https://github.com/moodzzlizi/AUST-miner-pose-lab
- 默认分支：main；公开仓库。
- 上传核验时的主提交：0d1bd6207d8bddf0e5a00058567704178accbdbd（与 origin/main 的 `git ls-remote` 完全一致）。
- 历史：15 个提交，3026 个跟踪文件；`git status --porcelain` 为空。
- `docs/EXPERIMENT_LOG.md`、`docs/verification/`、根 README、源码、处理后的特征/窗口数据与最终权重均已随仓库上传。原始 DsLMF/CrowdPose 大图、.vendor、.torch_home、runtime、训练中间大 run 与 zip 按 .gitignore 不入库。

## GitHub Release 离线包

- Release：https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v1.0.0
- Release id：496508369；图标 tagged commit：0d1bd6207d8bddf0e5a00058567704178accbdbd。
- 整包被网络按单请求切断后，改为 5 个二进制分卷，逐卷上传成功（GitHub API state=uploaded）且 sizes/digests 与本地一致（合计 339,373,595 字节）。
- 整包合并后 SHA-256：0eb8a58dc8c16a0fa67f244185867a041711d3acf5ac37681a3c1a10202832a9
- 合并命令与说明已写入 Release 正文、根 README、DEMO_REPORT 和 EXPERIMENT_LOG。

| 分卷附件 | 字节 | SHA-256 |
|---|---:|---|
| miner_demo_offline_20261225.zip.part001 | 67874719 | 0ecad662120e8dcc573fdb81f478cb1d21a8080085ec32c3ccf88580d498ef6a |
| miner_demo_offline_20261225.zip.part002 | 67874719 | 3c6def5f35facdad7427ddb6412fbcb46e316aaec1b6646e1f9d3aa7091c0345 |
| miner_demo_offline_20261225.zip.part003 | 67874719 | 75eae340d08b565561d4b087dd2dc5710e5aa60be4605bd3f52030b13a972238 |
| miner_demo_offline_20261225.zip.part004 | 67874719 | d766d706ea548b86081849cd36aa4a6f608862ca6d21b97adcb9c63d4d21fc16 |
| miner_demo_offline_20261225.zip.part005 | 67874719 | 39b287abfe6bcf0bcdb566d44366ed0a604635b519850ba51553c6a6553699bb |

分卷下载后在同一目录按 part001→part005 顺序用 `copy /b` 合并，再校验完整 SHA-256。

## 其他已验证项

- 根 README 关键本地链接有效；仓库 CDP 官网 QA 36/36、console errors 0（上传前快照见 docs/verification/site_qa_report.json）。
- Git 原始 README（Initial commit）保留在提交历史中；后续按 docs / demo / data / vendor / model / experiments 分提交推送。
- GitHub 的 token 仅通过 Git Credential Manager 在内存中使用，未写入本仓库或日志。