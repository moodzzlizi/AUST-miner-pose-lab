# GitHub 上传与 Release 核验记录

日期：2026-12-25（Asia/Shanghai）

## 最新：v1.1.0 发布与资产核验

- 发布提交（v1.1.0 annotated tag 的 peeled commit）：7564a61ecd26342f9efee5e15aadb08360d2f823；tag object：8b8060a17fe7028531837e0caf78a7a25d5e9d9f。该提交已推送 origin/main；之后只在 main 上追加核验文档，不移动 tag。
- Release：https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v1.1.0；Release id：496546665；tag_name：v1.1.0；target_commitish：7564a61ecd26342f9efee5e15aadb08360d2f823；draft=false，prerelease=false；created_at=2026-12-24T19:47:39Z，published_at=2026-12-24T19:48:39Z。
- 远端 API 核验：GET https://api.github.com/repos/moodzzlizi/AUST-miner-pose-lab/releases/tags/v1.1.0 返回 HTTP 200；7 个附件的 state 全部为 uploaded；name 集合、字节数与 SHA-256 digest 全部与本地期望一致。可机读证据：[github_release_v1_1_0_assets.json](github_release_v1_1_0_assets.json)。
- 合并后整包 miner_demo_offline_20261225.zip：339,395,257 字节，6,489 条目，SHA-256 97de74b0e6dd4e49eb1dd44f80aa973e9e9aba8acf43dcdc2535a21f2fd67cc6；已在本地逐卷复核、拼接并 hash。v1.0.0 旧包（0eb8a58d…）仅作历史，不要与 v1.1.0 分卷混用。
- 本版文档：复现指南、三模型引用、数据集与许可、环境安装、真实 GitHub 仓库和 HTML 的六个代码目录链接已同步；官网 CDP QA 37/37，console errors 0，离线包校验 29/29。v1.1.0 的复现指南与 SHA-256 清单也分别作为单独附件上传，digest 见下表。

| v1.1.0 附件（GitHub Release） | 字节 | SHA-256 | 远端 state |
|---|---:|---|---|
| miner_demo_offline_20261225.zip.part001 | 67879052 | acbb8475738f5b757a53189317a1b7de5ac37e4ab1bfe5b6b752a13a61683fe4 | uploaded |
| miner_demo_offline_20261225.zip.part002 | 67879052 | e4805b73d3b97ddd6622c8bbe49f4cfd3b2eb763b3517a8bcfc02883187fca40 | uploaded |
| miner_demo_offline_20261225.zip.part003 | 67879052 | 9e0b17889ed08b7a208d8da69d3f66a9c7b4abecd96996bb352bd71d839d6c71 | uploaded |
| miner_demo_offline_20261225.zip.part004 | 67879052 | 1c2d992ea2ab9b488b5b2e09edc2b9031fef2a8db0360fd76840a5f494cd3751 | uploaded |
| miner_demo_offline_20261225.zip.part005 | 67879049 | 5f5d243f6d1311debdd6ec57470cb7f2c03991e06f543790d380330c98d497dd | uploaded |
| REPRODUCTION_GUIDE.md | 30681 | cd311f6098a19c5ffceaa7402a535f4ffa8286d7d5f7d2d7d46fdde575a8fe94 | uploaded |
| SHA256SUMS-v1.1.0.txt | 836 | 86a216ef01beb1c63b11b69fd505b15738bdca89893753bde3951ee39fbf462a | uploaded |

## v1.0.0 首次上传（历史快照）

### Git 仓库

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

- 根 README 关键本地链接有效；v1.0.0 阶段仓库 CDP 官网 QA 36/36、console errors 0（上传前快照见 docs/verification/site_qa_report.json）。
- Git 原始 README（Initial commit）保留在提交历史中；后续按 docs / demo / data / vendor / model / experiments 分提交推送。
- GitHub 的 token 仅通过 Git Credential Manager 在内存中使用，未写入本仓库或日志。