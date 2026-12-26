# 演示样例 v2（质量优先：20 张照片 + 20 段视频）

> **用途：答辩/课堂展示。不是独立测试集，不能用来报告模型准确率或泛化成绩。**
> 这批样例是在看过源标签、正式链路输出和骨架叠加图之后选出的，存在明显的选择偏差；全部来自 DsLMF `miner_behavior` 同源清洗数据。

## 这版改了什么

- 旧 `demo_samples` 的随机抽样里有不少误检、遮挡或行为判错的例子，不适合直接投屏。本轮重新挑出 **20 张照片 + 20 段 24 帧视频**，并把筛选依据写进 `manifest.json` 的 `quality_evidence`。
- **仅替换本目录的样例与说明**；未改模型权重、阈值、训练数据，也未改官网和 `离线版demo.html`。网页/报告里旧的样例文件名属于旧文案，以本目录为准。
- 质量优先，没有为凑 8 类而塞入明显不可信的样例；因此照片覆盖 6 类（无 tumble / climb_over），视频覆盖 4 类（无 operation / stoop / tumble / climb_over）。

## 选择口径

- **照片**：清洗后的 DsLMF 原帧；正式链路检测到单人、14 个关键点有效，源 YOLO 标签与行为 top1 一致，概率/margin/关键点 confidence 较高；逐张查看骨架叠加图，剔除骨架明显错位或遮挡的候选。
- **视频**：从 D97 OOF 窗口和真实 DemoRuntime 输出中，找同一连续 24 帧（T=8 滑窗共 17 个窗口）绝大多数 top1=源标签且概率高的候选；再看跟踪主轨、逐帧窗口一致性和可靠性。只看 OOF 不够，实际检测/跟踪碎片化是主要淘汰原因。
- 录像按 960 长边、8 fps、libx264 统一编码，每段 24 帧；照片保持原始 JPEG 字节。

## 必须知道的限制

- **不是独立成绩**：筛选用了模型输出，不能把这里的行为概率/人工观感当作准确率。
- **来源会复用而非互斥**：20 段视频来自 16 个 clip（p214 3 段、p213 2 段、p28 2 段，均为互不重叠片段）。视频与照片有 6 个源 clip 相交：numeric、p176、p203、p211、p213、p224。
- **同帧重合**：photo_07（帧 398）落在 video_05 / more_p224_388 的片段里。如需严格不交叉展示，应替换对应照片。
- 视频质量不是“全绿”：`top1命中` 是所选 24 帧中预测与标签相同的窗口数/窗口总数；例如有 3/5、10/17、11/18 的候选因仍属目前最好而保留，已在证据里原样标注。
- 关键点 `confidence` 是模型输出，不是定位正确率；没有人工关键点真值，不能报告 PCK/OKS。
- 其中 p216 的 24 帧源标签为 standing 12、walking 11、lean_against 1（standing 仅以 1 票领先）；p203 的源标签也有混合（sitting 21 等）。这是按现有标注与筛选结果保留的真实局限。
- 本轮未重算网页截图，也未更新官网/HTML 的旧样例引用；展示时请以本目录的新文件为准。

## 文件清单（可直接到下面 manifest 查完整字段）

### 照片（20）

| id | 文件 | 源/预测类 | top1 概率 | margin | 关键点均值 |
|---|---|---|---:|---:|---:|
| photo_01 | photos/photo_01_0005075.jpg | walking | 0.890 | 0.787 | 0.777 |
| photo_02 | photos/photo_02_p15-17.jpg | walking | 0.832 | 0.684 | 0.739 |
| photo_03 | photos/photo_03_p145-4.jpg | walking | 0.823 | 0.673 | 0.679 |
| photo_04 | photos/photo_04_p206-597.jpg | walking | 0.611 | 0.252 | 0.824 |
| photo_05 | photos/photo_05_p176-330.jpg | sitting | 0.999 | 0.998 | 0.712 |
| photo_06 | photos/photo_06_p203-302.jpg | sitting | 0.990 | 0.987 | 0.627 |
| photo_07 | photos/photo_07_p224-398.jpg | sitting | 0.978 | 0.970 | 0.628 |
| photo_08 | photos/photo_08_p61-1720.jpg | standing | 0.914 | 0.842 | 0.494 |
| photo_09 | photos/photo_09_p31-818.jpg | standing | 0.873 | 0.769 | 0.732 |
| photo_10 | photos/photo_10_p161-1090.jpg | standing | 0.787 | 0.617 | 0.814 |
| photo_11 | photos/photo_11_p159-1113.jpg | standing | 0.755 | 0.519 | 0.824 |
| photo_12 | photos/photo_12_p168-862.jpg | standing | 0.625 | 0.254 | 0.632 |
| photo_13 | photos/photo_13_p30-893.jpg | operation | 0.720 | 0.569 | 0.675 |
| photo_14 | photos/photo_14_p27-442.jpg | operation | 0.708 | 0.484 | 0.622 |
| photo_15 | photos/photo_15_p154-982.jpg | stoop | 0.979 | 0.968 | 0.612 |
| photo_16 | photos/photo_16_p235-141.jpg | stoop | 0.821 | 0.644 | 0.552 |
| photo_17 | photos/photo_17_p213-319.jpg | stoop | 0.854 | 0.793 | 0.549 |
| photo_18 | photos/photo_18_p211-1197.jpg | stoop | 0.890 | 0.816 | 0.403 |
| photo_19 | photos/photo_19_p222-1189.jpg | lean_against | 0.977 | 0.968 | 0.551 |
| photo_20 | photos/photo_20_p217-511.jpg | lean_against | 0.726 | 0.522 | 0.366 |

### 视频（20）

| id | 文件 | 源/预测类 | 首末帧 | top1 命中 | 平均 top1 | margin | 轨迹数 |
|---|---|---|---:|---:|---:|---:|---:|
| video_01 | videos/video_01_p214_210-233.mp4 | standing | 210–233 | 17/17 | 0.882 | 0.813 | 3 |
| video_02 | videos/video_02_p213_209-232.mp4 | standing | 209–232 | 7/7 | 0.934 | 0.883 | 4 |
| video_03 | videos/video_03_p216_189-212.mp4 | standing | 189–212 | 14/14 | 0.631 | 0.423 | 10 |
| video_04 | videos/video_04_p203_119-142.mp4 | sitting | 119–142 | 26/27 | 0.715 | 0.589 | 8 |
| video_05 | videos/video_05_p224_388-411.mp4 | sitting | 388–411 | 13/14 | 0.653 | 0.443 | 20 |
| video_06 | videos/video_06_p28_324-347.mp4 | standing | 324–347 | 16/18 | 0.632 | 0.401 | 18 |
| video_07 | videos/video_07_numeric_654-677.mp4 | standing | 654–677 | 14/16 | 0.698 | 0.447 | 10 |
| video_08 | videos/video_08_p211_611-634.mp4 | standing | 611–634 | 18/23 | 0.721 | 0.541 | 13 |
| video_09 | videos/video_09_p223_419-442.mp4 | lean_against | 419–442 | 17/23 | 0.601 | 0.398 | 17 |
| video_10 | videos/video_10_p158_1-24.mp4 | standing | 1–24 | 14/19 | 0.831 | 0.722 | 19 |
| video_11 | videos/video_11_p214_481-504.mp4 | lean_against | 481–504 | 12/17 | 0.576 | 0.345 | 13 |
| video_12 | videos/video_12_p205_212-235.mp4 | standing | 212–235 | 11/18 | 0.665 | 0.454 | 18 |
| video_13 | videos/video_13_p14_13-36.mp4 | walking | 13–36 | 3/5 | 0.670 | 0.347 | 9 |
| video_14 | videos/video_14_p64_52-75.mp4 | lean_against | 52–75 | 10/17 | 0.640 | 0.329 | 1 |
| video_15 | videos/video_15_p209_696-719.mp4 | walking | 696–719 | 2/2 | 0.707 | 0.460 | 4 |
| video_16 | videos/video_16_p208_304-327.mp4 | standing | 304–327 | 5/5 | 0.524 | 0.185 | 8 |
| video_17 | videos/video_17_p176_169-192.mp4 | sitting | 169–192 | 15/15 | 0.734 | 0.598 | 2 |
| video_18 | videos/video_18_p214_118-141.mp4 | sitting | 118–141 | 8/8 | 0.947 | 0.897 | 13 |
| video_19 | videos/video_19_p213_161-184.mp4 | lean_against | 161–184 | 12/12 | 0.673 | 0.390 | 6 |
| video_20 | videos/video_20_p28_655-678.mp4 | standing | 655–678 | 12/15 | 0.750 | 0.534 | 13 |

## 文件

- `manifest.json`：完整来源、帧号、标签计数、SHA256、`quality_evidence`（筛选命中率、主轨、概率等）与重叠提示。
- `manifest.csv`：便于浏览的简表。
- `_selection_summary.json`：数量、类别分布、唯一 clip、重叠、manifest SHA256。
- 原始来源与清洗说明见仓库根 README、`docs/REPRODUCTION_GUIDE.md` 与 `research_v2/final/FINAL_REPORT.md`。
