# 两个隔离实验：去 rescue + 离线拼接 / 双向投票匹配

每个功能都是独立模块和开关，默认配置与原 tracker 逐字节一致（tests/test_regression.py，在 500 帧上已 PASS）。

| 模块 | 开关 | 作用 |
|---|---|---|
| src/tracker_core.py | `TrackerConfig(rescue_enabled=..., matcher="legacy"/"mutual")` | 原 tracker 拆出的核心循环 |
| src/stitching.py | `stitch(points, StitchConfig(wall_mode="tangent"/"perimeter"), WallModel, forced=joins)` | 实验 1：离线拼接（只读 tracker 输出，不改在线逻辑） |
| src/mutual_matcher.py | `TrackerConfig(matcher="mutual", mutual={...})` | 实验 2：丰富的相似度矩阵 + 双向互选投票 |
| src/backward_seed.py | `backward_search(points, frames, roi, wall, DetectorConfig, BackwardConfig())` | 实验 3：从每个新 seed 倒着逐帧搜索（正常检测器 + 局部动态阈值 + 相似度），碰到另一条轨迹的终点就输出端点连接 |
| src/canny_split.py | `TrackerConfig(merge_split="canny", canny={...})` | 实验 4：用 Canny 内部边缘 + 亮度谷判断一个斑点是不是两只虫粘连，是就拆开 |
| src/median_split_dyn.py | `TrackerConfig(merge_split="median_dyn")` | 中值 / Otsu 切分：去掉固定门槛 18 / 20，子块只在斑点本身范围内找 |
| src/tracker_core.py (merge_branching) | `TrackerConfig(merge_branching=True)` | 策略一：被吞的轨迹分出跟随 / 原地两条支线，先确认的保留 |
| src/ghost_trim.py + stitching flex | `trim_ghosts(points)`，`stitch(..., flex={id: 帧数})` | 策略二：幽灵段截断到第一次变暗；被截断的轨迹拼接时允许目标先出现 |
| src/metrics.py | — | 无真值的轨迹质量指标 |

运行：
```
python prepare_frames.py "<原始帧目录>" 500      # 用管线自己的背景减除生成帧
python tests/test_regression.py 500               # 默认配置 == 原 tracker
python tests/test_stitching.py; python tests/test_mutual.py; python tests/test_backward.py; python tests/test_stitching_perimeter.py; python tests/test_canny_split.py; python tests/test_median_split_dyn.py; python tests/test_ghost_flex.py; python tests/test_merge_branch.py
python run_experiments.py [variant ...]           # 结果写到 runs/<variant>/ 和 runs/comparison.csv
python diagnose_stitch.py exp1_no_rescue_stitch   # 未拼上的断点分类
python audit_stitch_links.py exp1_no_rescue_stitch 10   # 拼接链接目视检查图
python audit_backward.py exp3_no_rescue_backseed 10      # 倒着搜索目视检查图
python audit_canny.py s20_canny_online_only 15 3          # Canny 粘连判断目视检查图
python break_diagnosis.py --shape                          # 断点前后 5 帧诊断页面
```
