# 多数据集批处理使用说明（v13，2026-09-23）

tracker 仍是 v8 底版（SHA256 `5B3D6BB6...650E7`，未改动）。所有程序之间的引用都是相对路径（按各文件自身位置推算），整个文件夹可以放到任何地方运行。

打开 `08_latest_pipeline/00_interactive/Paramecium_Pipeline_Interactive.ipynb`，运行启动单元，进入第 5 页 **Batch queue**。

## 流程

1. **填 raw 文件夹**（第 5 页 *Raw folders*）：每行一个原图文件夹，直接从资源管理器复制路径即可，带引号也行。
2. **Results folder**：留空时，会在这些 raw 文件夹的上级目录里新建 `batch_results_<时间>`；也可以自己填一个新文件夹。每组结果放在 `Results folder/<文件夹名>/` 下。
3. 设置 **CPU workers**（默认 4）和 **Video FPS**（默认 15）。*Extra routes* 可选，用来写多点路径，例如 `N1>N2>N3`。
4. 点 **① Add folders + 50-frame BG + ROI**，一键完成：
   - 把 raw 文件夹加入批次。
   - 所有组并行做前 50 帧 background subtraction，并生成 50 帧运动叠加图。
   - ROI 工具按顺序打开每一组，窗口标题显示 `[1/4] 数据集名`。画好 ROI 后，按 **N** 放你自己的 node，**D** 删 node，**[ / ]** 调半径，然后按 **S** 保存，自动打开下一组。
   - 按 **T** 在原图和运动图之间切换。
   - 按 **Q** 停止队列。之后点 **Reopen ROI queue** 继续，已保存的组会跳过。
   - 每保存一组，该组就在后台生成 ROI 内的 50 帧 preview。
5. 点 **② Detection preview**，进入第 3 页顶部的 *Batch preview*：
   - 下拉框选一组，**◀ / ▶** 切换。**Redraw ROI / nodes** 可以只重画当前这一组，重画后 preview 帧会自动重做。
   - 主面板可以调这些值：
     - **Seed minimum area**（大小）
     - **Contrast factor**
     - **Detection intensity ≥**
     - **Min blob median intensity**，以及 tiny / large 两个同类阈值
   - 值一改，preview 就自动刷新，也可以关掉 *Auto-refresh*。
   - preview 图显示的就是乘以 contrast 之后的帧，所以调高 contrast，图会明显变亮、对比度变高。intensity 阈值也作用在这张增强后的图上。tracking 用的是完全相同的处理。
   - 确认后点 **Approve this dataset** 或 **Approve + next ▶**；也可以点 **Use these thresholds for ALL + approve all**，一次批准所有组。
6. 点 **③ PROCESS ALL**。整批先检查，任何一组不合格就一组都不开始。检查通过后并行处理：全帧 ROI background subtraction → linking → states → MFPT。
7. **Refresh status** 查看进度；**Show MFPT** 查看汇总。改了 FPS、routes 或 nodes 之后，点 **Recompute MFPT** 只重算分析，不重跑 tracking。

## Detector（v13：以黄金版为基准简化）

`08_latest_pipeline/02_detection/` 里：

- `detection_library.py`：只保留黄金版实际运行的主线。黄金版里 strict / relaxed 那一段代码从来执行不到，已经删掉。主线步骤如下：
  1. 候选（intensity ≥ 阈值 + 最小面积）
  2. median cleanup（局部中值去底 + 保留最大连通块）
  3. 按面积分 tiny / medium / large，各自做 median intensity 检查
  4. tiny：boundary ellipse fit
  5. medium：solidity → compactness → convex fill → PCA
  6. large：PCA，面积 ≥ `split_min_area` 且 convex fill 低的标记 `needs_split`
- 参数从 54 个减到 35 个，默认值全部等于黄金版。删掉的 19 个参数包括 strict_\*、relaxed_\*、`ellipse_fill_threshold`、`split_top_n_by_area`、`split_peak_gate_enabled` 等。旧 config 里如果还有这些 key，读取时会自动忽略，不会报错。
- **后备函数区域**（默认不开启）：`enable_ellipse_fit_filter`（ellipse IoU）和 `dynamic_intensity_area_enabled`（亮度 + 面积打分）。开启后只作为额外的拒绝条件。
- `detection_config_golden_20260923.json`：黄金版参数原样备份。
- `detection_library_legacy.py`：黄金版 detector 原文备份，只用来对照，流程里不调用。
- `detection_ui_config.json`：当前使用的参数，已经和黄金版对齐。

界面第 3 页 **All detector parameters (golden main line)** 里，参数按主线步骤分组显示，后备过滤放在 *Fallback filters (off by default)* 里。点 **Load golden parameters** 可以一键恢复黄金版参数。

对照检查：`python 05_tests_and_audits/audit_detector_vs_golden.py <帧文件夹> [帧数]`。它会逐帧比较新 detector 和黄金版的所有检测结果。在 `160_degrees_WithSC` 前 120 帧上的结果：4649 个检测完全一致。

注：黄金版本身的 `cv2.fitEllipse` 在极小、退化的轮廓上，每次运行结果会有微小差异。所以被拒绝的 tiny blob 的 `boundary_ellipse_error` 数值可能不同，但接受 / 拒绝结果不变。

## States 和 MFPT 的定义

- **State**：轨迹点落在哪个 node 的圆内，state 就是该 node（多个圆重叠时取最近的圆心），否则为 `OUT`。默认只用真实检测点，不用外推点。
- **路径 A>B**：
  - 轨迹离开 A 时开始计时，进入 B 时结束。中途回到 A 不重新计时。
  - 一次到达后清空状态，继续往后扫描。所以同一条轨迹的第二轮、第三轮 A→B 都会计入。
- **多点路径 A>B>C**：
  - 离开 A 开始计时，必须先经过 B，再进入 C 才结束。中途的其他 node，以及回到 A，都不影响计时。
  - 同样在结束后清空状态，继续扫描。
  - 首尾相同的路径（如 `A>B>A`）中，结束时的那次 A 同时作为下一轮的起点。
- 所有 node 两两之间的有向路径都会自动计算；*Extra routes* 里只需写多点路径。某组的 ROI 里没有的 node，对应路径在该组跳过，其它组照常计算。
- 已开始但轨迹结束前没走完的记为 censored，不计入均值，数量会在表里给出。
- nodes 在原图坐标下画，分析时自动换算到裁剪后的 tracking 坐标。

## 输出

```text
Results folder/
├── batch_manifest.json
├── batch_setup.log / batch_process.log / ...
├── batch_mfpt_summary.csv              所有组、所有路径的 MFPT（route 列，如 N1>N2、N1>N2>N3）
├── batch_mfpt_seconds_by_dataset.csv   每条路径各组 MFPT（秒）并排对比
├── batch_state_occupancy.csv
├── batch_state_transitions.csv
└── <dataset>/
    ├── prescan_50/        50 帧全画幅 BG + motion_max_projection.png
    ├── roi/               ROI、wall、roi_nodes.json
    ├── setup_100/         ROI 内 50 帧 preview
    ├── approval_preview.png
    ├── detection_ui_config_selected.json
    ├── full/              全帧 ROI BG
    ├── tracking/          all_track_points.csv, track_statistics.csv
    │   └── state_analysis/
    │       track_states.csv, node_visits.csv, state_transitions.csv, state_occupancy.csv,
    │       first_passage_events.csv（每一次通过，via 列记录中间 node 的到达帧）,
    │       mfpt_summary.csv, mfpt_matrix_seconds.csv, analysis_settings.json
    ├── tracking.log
    └── batch_<stage>.log
```

## 安全规则

- 不覆盖已有结果。重做 prescan / preview、或失败后重跑 full 时，旧文件夹改名为 `*_archived_<时间>` 保留。
- 批准后 ROI 或 config 被改动、ROI 重画后没重做 preview、或者某组没批准，PROCESS ALL 都会拒绝整批。
- manifest 用文件锁读写。一组失败不会中断其他组，已完成的组下次自动跳过。

## 测试

`08_latest_pipeline/05_tests_and_audits/`。四个测试都在把整个包复制到另一个目录后跑通，以此验证路径全部是相对的。

- `test_state_analysis.py`：手算验证以下几点：
  - 重复轮次计入
  - A>B>C 必须经过 B
  - 闭环 B>C>B
  - censored
  - 错误的路径会被拒绝
- `test_batch_workflow.py`：生成图像，跑完整流程。覆盖以下环节：
  - raw 文件夹 → 新 results 文件夹
  - ROI 队列（保存后自动打开下一组、Q 停止）
  - 单组重画
  - 批准
  - 并行处理
  - 多点路径重算
- `test_batch_interface.py`：
  - contrast 调高后 preview 变亮
  - intensity 阈值改变检测结果
  - 自动刷新
  - 移除与载入
- `test_batch_preflight.py`：未批准的批次会被拒绝。
