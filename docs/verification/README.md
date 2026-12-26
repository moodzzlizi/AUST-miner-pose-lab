# 验收证据快照

这些文件从本机 D:/kuangshan 的最终运行目录复制而来（2026-12-25，v1.1.0 刷新后），供审阅和复核。它们不是模型泛化成绩，也不是独立测试集成绩。

- `github_release_verification.md` 与 `github_release_v1_1_0_assets.json`：v1.1.0 Release id、tag 提交、7 个附件的 bytes/digest/state 的远端 API 核验；v1.0.0 记录保留为历史。
- `site_qa_report.json`：官网式首页 37/37 检查，console errors 0，包含六个 GitHub 目录链接与下载 HEAD 200；`site_qa_cdp` 相关脚本使用无头 Edge 与 CDP。`frontend_qa_stdout.log` 是旧上传-结果流程的回归输出。
- `validation_checks.json`：照片/视频两份真实输出重算 169/169 检查。
- `unit_tests.log`：CPU 单测 11/11。
- `offline_bundle_verification.json`：离线包 29/29 校验，包括解压副本导入/CLI 与哈希一致性。`offline_bundle_summary.json` 是构建摘要。
- `acceptance_summary.json` 与 `site_update_final_manifest.json`：汇总元数据/哈希。若文件在后续编辑后变化，以重新计算的哈希和当前文件为准。
- `cli_photo_result.json` 和 `cli_video_result.json`：实际 CLI 输出，包含坐标、概率、时延、内存。数值是单次观测，存在波动，不是 SLA。

注意：这些快照中的脚本保留原机绝对路径约定（D:/kuangshan），是复现记录而非跨机器一键安装；新机器运行方法见根 README。脚本读取的照片和视频来自 demo_samples（展示样例，不是独立测试集）。

官网 11 张截图（首页、照片结果、视频结果、开发日志各章、核心代码、API 文档、下载、移动端）在 [../assets/README.md](../assets/README.md)。
- `portable_v2_verification.json` 与 `SHA256SUMS-v2.0.0.txt`：最终 v2.0.0 ZIP 的大小/完整 SHA-256、19 个分卷哈希、从 ZIP 重新解压后的文件数/字节数复核与解压副本 API 验证。

- `github_release_v2_0_0_assets.json`：v2.0.0 Release id 498252555 的 20 个附件（19 分卷 + SHA256SUMS）远端 state/size/digest 核验；均 uploaded，与本地分卷 SHA-256 全部一致。
