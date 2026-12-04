# Interactive Paramecium Tracking Pipeline — Multi-Dataset Batch Edition

This package keeps the validated v8/v9 tracker and optimized detector thresholds,
and adds a multi-dataset batch queue to the interactive workflow:

1. Grayscale conversion, rotation, and crop
2. Plain chunk-only background subtraction
3. Manual ROI, wall-band, and passage-node drawing
4. One-frame detection and seed-threshold preview
5. One-click launch of the current tracker and mean-passage-time analysis
6. Per-dataset 100-frame setup, ROI/threshold approval, and unattended sequential processing

The packaged tracker SHA-256 is
`5b3d6bb6ee853789dc06d4ca5a33ebac7b0992ef592e324258ed0334b51650e7`.
The batch feature does not include the later experimental search/tracker edits.

## Batch workflow

Open tab **5 · Batch queue**.

1. Click **New dataset**, select its raw-frame folder and a unique run folder in tab 1,
   set rotation/crop and preprocessing parameters, then click **Add / update dataset**.
   Repeat for every dataset. Current parameter values stay visible, so datasets with similar
   acquisition settings are quick to add.
2. Click **Prepare all 100**. The notebook starts one background job which creates exactly the
   first 100 aligned and background-subtracted frames for each dataset (or all frames when a
   dataset contains fewer than 100).
3. For every row, click **Load selected into tabs**, draw/save that dataset's ROI in tab 2,
   and run its detection preview in tab 3. Adjust detector thresholds, seed area, and contrast
   independently. Return to tab 5 and click **Approve current ROI + preview**.
4. When every row says `approved`, click **PROCESS ALL APPROVED**. The runner validates the
   entire queue before changing any full-output folder, then processes and tracks datasets
   sequentially. You can leave it unattended and later use **Refresh batch status / log**.

Each run folder contains `setup_100/`, `roi/`, its selected detector JSON, `full/`, `tracking/`,
and `tracking.log`. The batch control folder contains `batch_manifest.json` plus preparation and
processing logs. Full processing refuses nonempty output folders and detects ROI/config changes
made after approval.

The preprocessing step intentionally does **not** use frame difference, fixed gain, contrast enhancement, or a median filter. The tracking contrast factor is applied later by the tracker and by the matching preview.

## Start the notebook

Extract the code package, open a terminal in its root folder, and run:

```powershell
cd .\08_latest_pipeline\00_interactive
python -m pip install -r requirements.txt
python -m jupyter lab Paramecium_Pipeline_Interactive.ipynb
```

Run the notebook's code cell once. Four numbered tabs will appear.

The program locates its packaged Python modules from the extracted folder, so it does not depend on a particular drive, user name, or Desktop location. Input and output folders are different: use **Browse** to select any folder on the computer. The interface keeps the selected absolute paths and does not restrict them to the package folder.

## 1. Grayscale, rotation, crop, and chunk-only processing

Choose the folder containing the raw image sequence. Choose a **new run folder** for all outputs. The interface derives four subfolders automatically:

- `aligned_gray` for grayscale, padded, rotated, and cropped raw frames
- `chunk_only` for processed frames
- `roi` for the ROI files
- `tracking` for final tracking output

The ROI save address is read-only in the interface. It is always generated as `<new run folder>\roi`, so it does not need to be selected separately.

Set vertical/horizontal padding, rotation angle, and crop coordinates, then click **Preview rotation / crop**. Rotation uses the padded image center and OpenCV's angle sign (the opposite sign from the equivalent ImageJ rotation). Crop coordinates refer to the rotated canvas; setting X max or Y max to `0` keeps that complete dimension. The complete run saves a v42-compatible `geom.json` in `aligned_gray` and copies it beside the `chunk_only` frames, containing the rotation matrix and resolved crop bounds.

Click **Run transform + chunk**. Every input is read directly as grayscale, then padded, rotated, and cropped before the unchanged chunk-only operation runs. The output folders must be new or empty so an older run cannot be silently merged into the new result.

Available chunk parameters:

- **Output filename base**: Prefix used for the numbered output JPEGs. The default is compatible with the current tracker. Other prefixes are also accepted; the launcher will make a hard-linked compatible filename view when tracking starts.
- **Frame limit**: `0` processes every frame. A positive value is useful for a short test.
- **Chunk size**: Initial number of frames in each background-estimation chunk.
- **Samples per chunk**: Number of frames sampled across a chunk to calculate its median background.
- **Stability intensity threshold**: Pixel-change threshold used only to decide whether a chunk must be subdivided.
- **Max average bad count** and **Max P95 bad count**: Stability limits used by the existing chunk code.
- **Minimum split chunk**: Smallest subchunk permitted during recursive stability splitting.
- **Random seed**: Makes stratified sampling repeatable.

A JSON summary is saved as `chunk_only_summary.json` inside the processed folder.

## 2. Draw the ROI

The ROI reference image comes from `aligned_gray`: it has the selected rotation and crop but has not undergone chunk subtraction. This keeps the visible wall and gives the ROI exactly the same coordinates as the tracking frames. If Step 1 was skipped, the interface falls back to the selected raw folder. Click **Refresh raw frames**, choose a reference frame, then click **Open ROI drawing tool**.

ROI editor controls:

- Left click: add a polygon vertex
- Right click: close and apply the polygon
- `A`: add/keep mode
- `X`: subtract/ignore mode
- `N`: enter or leave passage-node placement mode
- Left click while in node mode: place the next node (`N1`, `N2`, ...)
- `D`: delete the last passage node
- `[` / `]`: decrease / increase the node radius by 5 pixels
- `U`: undo the last vertex, polygon, or node (according to the current mode)
- `C`: clear the ROI edit history and all passage nodes
- `S`: save
- `Q` or `Esc`: quit

Set **Passage node radius** before opening the tool to choose the initial circular-node radius. A node circle is a measurement region, not a tracking constraint. Place each node across a location whose arrival time you want to measure. Node outlines are one pixel wide in the saved preview.

After pressing `S`, return to the notebook and click **Refresh ROI status**. The notebook requires:

- `roi_mask.png`
- `wall_mask.png`
- `roi_wall_overlay.png`
- `roi_regions.json`

The passage-node files are saved alongside the ROI:

- `roi_nodes.json`: node IDs, centers, and radii used by the calculation
- `roi_nodes_overlay.png`: ROI preview with node circles and labels

The saved node overlay appears in the notebook for confirmation. At least two nodes are required for mean passage time, but nodes are not required to run tracking itself.

## 3. Adjust detection and the seed threshold

For a normal run, choose the processed-frame folder, set **Seed minimum area**, and click **Run one-frame preview**. This is the only detection threshold exposed in the normal workflow.

Preview colors:

- Green: accepted detection whose area is high enough to create a seed
- Amber: accepted detection below the seed minimum area
- Red: accepted detection marked `needs_split`
- Cyan: ROI boundary

Detection outlines are one pixel wide and follow the actual connected-component masks. The image is shown at its original pixel scale inside a scrollable viewport so the one-pixel outlines remain inspectable. The table below the image reports location, area, median intensity, size class, and detector route.

Every detector threshold is available under **All detector parameters (golden main line)**, grouped by main-line step (median cleanup, size classes, tiny ellipse fit, medium solidity/compactness/convex fill/PCA, large PCA + split marking). Two optional filters sit under *Fallback filters (off by default)*. **Load golden parameters** restores `02_detection/detection_config_golden_20260923.json`.

Important distinction:

- Detector thresholds decide whether an image component is a valid detection.
- **Seed minimum area** decides whether an unassigned valid detection can start a new track.

Click **Save selected settings** to save a run-local copy named `detection_ui_config_selected.json`. This does not overwrite the active project configuration.

If any detector value, seed value, contrast value, frame, or path changes after preview, run the preview again before starting tracking. This ensures that the displayed result matches the launched settings.

## 4. Start tracking

After the preview is satisfactory, open tab 4 and click **START TRACKING** once. The notebook launches the current tracker in the background using:

- The chunk-only output as its frame source
- The newly saved ROI and wall masks
- The detector values shown in the interface
- The shown seed minimum area
- The shown tracking contrast factor

The source tracker file and active detector configuration are not modified. A private runtime configuration is placed inside the run folder.

Click **Refresh tracking status / log** to see whether the process is running or finished and to display the newest log lines. Successful output normally includes:

- `all_track_points.csv`
- `track_statistics.csv`

For a very short test with no track reaching three points, these two files are still created with headers and no data rows.

After tracking finishes, click **View tracking stats** to display `track_statistics.csv` directly in the notebook. The panel reports the exported-track count, total track points, median and maximum track length, mean and maximum coverage, followed by the tracks sorted by point count. A successful status refresh also opens this statistics view automatically.

The log is saved beside the tracking folder as `tracking.log`.

### Mean passage time

After tracking has produced `all_track_points.csv`, use the **Mean passage time** panel in tab 4:

1. Click **Refresh passage nodes** after saving or changing the ROI nodes.
2. Enter the acquisition frame rate in **Video FPS**. The default is `15`; change it to the true FPS of the video.
3. Leave **Use local detections only** selected for the conservative result. This excludes extrapolated or filled points from node-entry timing.
4. Choose a start node and an end node, then click **Calculate selected passage**; or click **Calculate all node pairs** for every direction.

For each track and directed node pair, the calculation starts at that track's first entry into the start circle and ends at its first later entry into the end circle. A track contributes at most one event to each directed pair. A track that never reaches the end after entering the start does not contribute to that pair.

Time is calculated as:

```text
passage time (seconds) = (end frame - start frame) / video FPS
```

The notebook displays the individual events and the mean, median, standard deviation, minimum, maximum, and passage count. It also saves:

- `mean_passage_time_events.csv`: one row per qualifying track and node pair
- `mean_passage_time_summary.csv`: aggregate statistics for every directed node pair

Refreshing a successfully completed tracking run automatically loads the nodes and calculates all directed pairs when at least two nodes are available.

## Troubleshooting

- **No processed frames found**: Check the raw folder, run folder, and frame limit, then rerun tab 1.
- **Output folder is not empty**: Select a new run folder. The interface refuses to merge runs.
- **ROI incomplete**: Reopen the ROI editor, press `S`, and refresh ROI status.
- **No passage nodes found**: Reopen the ROI editor, press `N`, place at least two nodes, press `S`, then refresh passage nodes.
- **No valid passages found**: Confirm the selected direction, FPS, node positions/radii, and whether the tracks truly enter both node circles. Temporarily clearing **Use local detections only** can diagnose whether only extrapolated points cross a node.
- **Settings changed after preview**: Run the one-frame preview again, then start tracking.
- **Tracking exits with an error**: Refresh the tracking log and read its final lines. Confirm that ROI masks and processed frames have identical image dimensions.
- **Notebook widgets do not appear**: Confirm that the requirements were installed in the same Python environment used to start Jupyter, then restart the kernel.
