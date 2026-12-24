# 演示样本（20 张照片 + 20 段视频）

来源：DsLMF miner_behavior 子集的原始图像（未使用骨架 JSON 作为输入）。原数据只读；本目录是独立拷贝/转码。

- 视频：24 个连续原始帧号，T=8、步长4 可产生 5 个窗口；8 fps 只是回放/编码时间基（源数据无原始 FPS/时间戳）。
- 视频按源标注中24帧的全部框类别计数得到主导类，按配额 [2, 3, 7, 1, 2, 2, 2, 1] 做分层随机抽取；同一 clip 最多1段；抽取完全在推理前完成。
- 照片：在视频未用的 clip 中随机抽 20 个不同 clip，每 clip 随机 1 帧；文件字节与原图一致。
- manifest.json 保存完整来源、帧号、标签计数、分辨率和 SHA256；manifest.csv 便于浏览。
- 这些片段在 DsLMF 研究数据内，可能参与过训练/调参或模型选择；只用于验收演示，不可当作独立测试指标。

## 视频清单

| ID | 主导类 | clip：帧号 | 源标签计数(8类) | 编码分辨率 |
|---|---|---|---|---|
| video_01 | walking（行走） | p182: 583–606 | walking=15 / sitting=0 / standing=2 / operation=0 / stoop=1 / lean_against=6 / tumble=0 / climb_over=0 | 960×720 |
| video_02 | walking（行走） | p203: 647–670 | walking=12 / sitting=0 / standing=12 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_03 | sitting（坐姿） | p208: 20–43 | walking=13 / sitting=24 / standing=11 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_04 | sitting（坐姿） | p209: 24–47 | walking=15 / sitting=24 / standing=7 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_05 | sitting（坐姿） | p212: 426–449 | walking=4 / sitting=23 / standing=0 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_06 | standing（站立） | p107: 832–855 | walking=4 / sitting=0 / standing=20 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_07 | standing（站立） | p174: 192–215 | walking=1 / sitting=0 / standing=23 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_08 | standing（站立） | p210: 522–545 | walking=0 / sitting=20 / standing=25 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_09 | standing（站立） | p211: 611–634 | walking=0 / sitting=12 / standing=18 / operation=0 / stoop=0 / lean_against=6 / tumble=0 / climb_over=0 | 960×720 |
| video_10 | standing（站立） | p28: 655–678 | walking=0 / sitting=0 / standing=48 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 856×480 |
| video_11 | standing（站立） | p29: 1708–1731 | walking=0 / sitting=0 / standing=24 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 856×480 |
| video_12 | standing（站立） | p61: 1104–1127 | walking=1 / sitting=0 / standing=51 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 588×480 |
| video_13 | operation（操作） | p30: 885–908 | walking=2 / sitting=0 / standing=11 / operation=17 / stoop=0 / lean_against=0 / tumble=0 / climb_over=0 | 856×480 |
| video_14 | stoop（俯身） | numeric: 7755–7778 | walking=0 / sitting=0 / standing=7 / operation=0 / stoop=16 / lean_against=1 / tumble=0 / climb_over=0 | 856×480 |
| video_15 | stoop（俯身） | p215: 143–166 | walking=4 / sitting=0 / standing=0 / operation=0 / stoop=20 / lean_against=0 / tumble=0 / climb_over=0 | 960×720 |
| video_16 | lean_against（倚靠） | p213: 161–184 | walking=4 / sitting=1 / standing=0 / operation=0 / stoop=0 / lean_against=20 / tumble=0 / climb_over=0 | 960×720 |
| video_17 | lean_against（倚靠） | p214: 388–411 | walking=4 / sitting=1 / standing=9 / operation=0 / stoop=0 / lean_against=10 / tumble=0 / climb_over=0 | 960×720 |
| video_18 | tumble（摔倒） | zt1: 466–489 | walking=0 / sitting=0 / standing=0 / operation=0 / stoop=0 / lean_against=0 / tumble=24 / climb_over=0 | 960×544 |
| video_19 | tumble（摔倒） | zt2: 39–62 | walking=0 / sitting=0 / standing=0 / operation=0 / stoop=0 / lean_against=0 / tumble=24 / climb_over=0 | 960×544 |
| video_20 | climb_over（攀爬） | p152: 535–558 | walking=6 / sitting=0 / standing=11 / operation=0 / stoop=0 / lean_against=0 / tumble=0 / climb_over=12 | 960×720 |

## 照片清单

| ID | clip：帧号 | 源标签计数 | 分辨率 |
|---|---|---|---|
| photo_01 | p100: 37 | standing=1 | 2592×1944 |
| photo_02 | p12: 2 | walking=1 | 856×480 |
| photo_03 | p148: 175 | walking=1 | 2592×1944 |
| photo_04 | p151: 563 | sitting=1 / standing=1 / stoop=1 | 2592×1944 |
| photo_05 | p155: 169 | standing=1 | 2592×1944 |
| photo_06 | p156: 43 | walking=1 | 2592×1944 |
| photo_07 | p159: 226 | standing=1 | 2592×1944 |
| photo_08 | p176: 140 | sitting=1 | 2592×1944 |
| photo_09 | p180: 376 | walking=1 | 2592×1944 |
| photo_10 | p187: 35 | standing=1 | 2592×1944 |
| photo_11 | p196: 1112 | standing=1 | 2592×1944 |
| photo_12 | p24: 10 | walking=1 | 856×480 |
| photo_13 | p46: 20 | standing=1 / climb_over=1 | 1920×1080 |
| photo_14 | p57: 180 | walking=1 | 588×480 |
| photo_15 | p6: 797 | stoop=1 | 856×480 |
| photo_16 | p63: 287 | sitting=1 / standing=1 | 704×576 |
| photo_17 | p67: 10 | standing=1 | 588×480 |
| photo_18 | p70: 14 | lean_against=1 | 588×480 |
| photo_19 | p75: 59 | lean_against=1 | 704×576 |
| photo_20 | p80: 83 | walking=1 | 588×480 |
