"""Draw and save the manual ROI used by the tracker.

Mouse/keyboard controls:
  left click   add polygon vertex, or place a node in node mode
  right click  close and apply the current polygon
  O / L        open / load a new image from disk (file picker dialog)
  R            load / import an existing roi_regions.json
  A            add/keep mode (green)
  X            subtract/ignore mode (red)
  N            toggle passage-node placement mode
  D            delete the last passage node
  [ / ]        decrease / increase passage-node radius
  T            toggle reference image (e.g. raw frame / 50-frame motion projection)
  U            undo last point / last applied polygon
  C            clear mask and edit history
  S            save ROI, wall band, overlay, and editable JSON
               (with --exit-on-save the window closes so the batch opens the next dataset)
  Q / Esc      quit
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

import cv2
import numpy as np

from roi_mask_library_v55 import wall_mask_from_roi


BUNDLE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = BUNDLE_ROOT / "03_source_data" / "pure_chunk_plain" / "NAMEGOESHERE0.jpg"
DEFAULT_OUTPUT = BUNDLE_ROOT / "03_source_data" / "manual_roi_v55"


def choose_image_file() -> str | None:
    """Open Windows native file dialog to choose an image."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_path = filedialog.askopenfilename(
            title="选择要绘制 ROI 的图像文件 (Select Image File)",
            filetypes=[
                ("Image files", "*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff;*.JPG;*.PNG"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return file_path if file_path else None
    except Exception as e:
        print("File dialog error:", e, flush=True)
        return None


def choose_json_file() -> str | None:
    """Open Windows native file dialog to choose an existing roi_regions.json."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_path = filedialog.askopenfilename(
            title="选择要载入的 ROI 区域文件 (Select roi_regions.json)",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        root.destroy()
        return file_path if file_path else None
    except Exception as e:
        print("File dialog error:", e, flush=True)
        return None


def build_mask(shape: tuple[int, int], operations: list[dict]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    # 保证先执行所有 ADD（填满通道大外框），后执行所有 SUBTRACT（挖掉内部实心/非通道区）
    sorted_ops = sorted(operations, key=lambda op: 0 if op.get("mode") == "add" else 1)
    for operation in sorted_ops:
        polygon = np.asarray(operation["points"], dtype=np.int32)
        cv2.fillPoly(mask, [polygon], 255 if operation["mode"] == "add" else 0)
    return mask


def render(
    base: np.ndarray,
    operations: list[dict],
    current: list[tuple[int, int]],
    mode: str,
    display_scale: float = 1.0,
    img_name: str = "",
    nodes: list[dict] | None = None,
    node_mode: bool = False,
    node_radius: int = 40,
):
    nodes = nodes or []
    mask = np.zeros(base.shape[:2], dtype=np.uint8)
    for operation in operations:
        polygon = np.round(
            np.asarray(operation["points"], dtype=np.float64) * display_scale
        ).astype(np.int32)
        cv2.fillPoly(mask, [polygon], 255 if operation["mode"] == "add" else 0)
    view = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if operations:
        outside = mask == 0
        view[outside] = (view[outside].astype(np.float32) * 0.4).clip(0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, contours, -1, (0, 255, 0), 2)

    shape_overlay = view.copy()
    scaled_operations: list[tuple[np.ndarray, str]] = []
    for operation in operations:
        polygon = np.round(
            np.asarray(operation["points"], dtype=np.float64) * display_scale
        ).astype(np.int32)
        operation_mode = str(operation["mode"])
        color = (40, 190, 40) if operation_mode == "add" else (30, 30, 220)
        cv2.fillPoly(shape_overlay, [polygon], color)
        scaled_operations.append((polygon, operation_mode))
    if scaled_operations:
        view = cv2.addWeighted(shape_overlay, 0.28, view, 0.72, 0)
        for index, (polygon, operation_mode) in enumerate(scaled_operations, start=1):
            color = (0, 255, 0) if operation_mode == "add" else (0, 0, 255)
            cv2.polylines(view, [polygon], True, color, 3, cv2.LINE_AA)
            center = np.round(polygon.mean(axis=0)).astype(int)
            cv2.putText(
                view,
                str(index),
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )
    if current:
        points = np.round(
            np.asarray(current, dtype=np.float64) * display_scale
        ).astype(np.int32)
        for point in points:
            cv2.circle(view, tuple(point), 5, (0, 255, 255), -1)
        if len(points) > 1:
            cv2.polylines(view, [points], False, (0, 255, 255), 2)

    for node in nodes:
        center = (
            int(round(float(node["x"]) * display_scale)),
            int(round(float(node["y"]) * display_scale)),
        )
        radius = max(2, int(round(float(node.get("radius", node_radius)) * display_scale)))
        color = (255, 170, 0)
        cv2.circle(view, center, radius, color, 1, cv2.LINE_AA)
        cv2.drawMarker(view, center, color, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        cv2.putText(
            view,
            str(node.get("id", f"N{len(nodes)}")),
            (center[0] + radius + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            1,
            cv2.LINE_AA,
        )

    active_mode = "NODE" if node_mode else mode.upper()
    text1 = (
        f"[{img_name}] Mode={active_mode} | Polygons={len(operations)} | "
        f"Nodes={len(nodes)} | Node R={node_radius}px | Current Pts={len(current)}"
    )
    text2 = "[A] Add  [X] Sub  [N] Node  [D] Del Node  [[/]] Node Radius  [T] Image  [U] Undo  [C] Clear  [S] Save  [Q] Quit"
    
    cv2.rectangle(view, (8, 8), (min(view.shape[1] - 8, 1500), 65), (0, 0, 0), -1)
    cv2.putText(view, text1, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(view, text2, (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return view, mask


def prepare_display_base(raw_gray: np.ndarray) -> np.ndarray:
    p_high = float(np.percentile(raw_gray, 99.8))
    if 0 < p_high < 150:
        return np.clip(raw_gray.astype(np.float32) / p_high * 220.0, 0, 255).astype(np.uint8)
    return raw_gray


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--wall-half-width", type=int, default=28)
    parser.add_argument("--preview-max-width", type=int, default=1800)
    parser.add_argument("--node-radius", type=int, default=40)
    parser.add_argument("--title", default="", help="dataset label shown in the window title")
    parser.add_argument("--alt-image", type=Path, action="append", default=[],
                        help="extra same-size reference image; T cycles through them")
    parser.add_argument("--exit-on-save", action="store_true",
                        help="close after a successful save (exit 0); quitting without saving exits 2")
    args = parser.parse_args()

    current_image_path = args.image
    current_output_dir = args.output

    base = cv2.imread(str(current_image_path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_GRAYSCALE)
    if base is None:
        print(f"Warning: Default image {current_image_path} not found, opening file chooser...", flush=True)
        chosen = choose_image_file()
        if chosen:
            current_image_path = Path(chosen)
            base = cv2.imread(str(current_image_path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_GRAYSCALE)
        if base is None:
            raise FileNotFoundError(f"Could not load image: {current_image_path}")

    current_output_dir.mkdir(parents=True, exist_ok=True)
    operations_path = current_output_dir / "roi_regions.json"
    nodes_path = current_output_dir / "roi_nodes.json"
    operations = []
    if operations_path.exists():
        try:
            operations = json.loads(operations_path.read_text(encoding="utf-8"))
        except Exception:
            operations = []
    nodes: list[dict] = []
    if nodes_path.exists():
        try:
            node_payload = json.loads(nodes_path.read_text(encoding="utf-8"))
            loaded_nodes = node_payload.get("nodes", []) if isinstance(node_payload, dict) else []
            if isinstance(loaded_nodes, list):
                nodes = loaded_nodes
        except Exception:
            nodes = []

    display_base = prepare_display_base(base)
    display_scale = min(1.0, float(args.preview_max_width) / float(base.shape[1]))
    preview = cv2.resize(
        display_base,
        (
            max(1, int(round(base.shape[1] * display_scale))),
            max(1, int(round(base.shape[0] * display_scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )
    
    state = {
        "mode": "add",
        "dirty": True,
        "base": base,
        "display_base": display_base,
        "preview": preview,
        "display_scale": display_scale,
        "image_path": current_image_path,
        "output_dir": current_output_dir,
        "node_mode": False,
        "node_radius": max(5, int(args.node_radius)),
    }
    current: list[tuple[int, int]] = []
    window = f"Manual ROI Drawing Tool {args.title}".strip()
    reference_images = [current_image_path] + [
        path for path in args.alt_image if path.is_file()
    ]
    saved = False

    def show_image(image_path: Path, image: np.ndarray) -> None:
        state["image_path"] = image_path
        state["base"] = image
        state["display_base"] = prepare_display_base(image)
        state["display_scale"] = min(1.0, float(args.preview_max_width) / float(image.shape[1]))
        state["preview"] = cv2.resize(
            state["display_base"],
            (
                max(1, int(round(image.shape[1] * state["display_scale"]))),
                max(1, int(round(image.shape[0] * state["display_scale"]))),
            ),
            interpolation=cv2.INTER_AREA,
        )
        state["dirty"] = True

    def mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            original_x = int(round(float(x) / state["display_scale"]))
            original_y = int(round(float(y) / state["display_scale"]))
            if state["node_mode"]:
                nodes.append(
                    {
                        "id": f"N{len(nodes) + 1}",
                        "x": original_x,
                        "y": original_y,
                        "radius": int(state["node_radius"]),
                    }
                )
                print(
                    f"Placed {nodes[-1]['id']} at ({original_x}, {original_y}), "
                    f"radius={state['node_radius']} px",
                    flush=True,
                )
            else:
                current.append((original_x, original_y))
            state["dirty"] = True
        elif event == cv2.EVENT_RBUTTONDOWN and not state["node_mode"] and len(current) >= 3:
            operations.append({"mode": state["mode"], "points": [list(p) for p in current]})
            current.clear()
            state["dirty"] = True

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)
    view = None
    
    print("=" * 60)
    print("ROI Drawing Tool Active:")
    print("  [O] / [L] : Open / Load New Image File")
    print("  [R]       : Load Existing roi_regions.json")
    print("  [Left-Click] : Add Vertex")
    print("  [Right-Click]: Close Current Polygon")
    print("  [A] / [X] : Switch to Add(Green) / Subtract(Red)")
    print("  [N]       : Toggle passage-node placement mode")
    print("  [D]       : Delete last passage node")
    print("  [ / ]     : Decrease / increase node radius")
    print("  [U] / [C] : Undo / Clear")
    print("  [S]       : Save ROI Masks and JSON")
    print("  [Q] / Esc : Quit")
    print("=" * 60, flush=True)

    while True:
        if state["dirty"] or view is None:
            img_title = f"{state['image_path'].name} ({state['base'].shape[1]}x{state['base'].shape[0]})"
            view, _ = render(
                state["preview"], operations, current, state["mode"], state["display_scale"], img_title,
                nodes, state["node_mode"], state["node_radius"]
            )
            cv2.imshow(window, view)
            state["dirty"] = False
            
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            break
            
        # O or L: Load a new image file
        if key in (ord("o"), ord("l")):
            new_img_file = choose_image_file()
            if new_img_file:
                new_base = cv2.imread(str(new_img_file), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_GRAYSCALE)
                if new_base is not None:
                    state["image_path"] = Path(new_img_file)
                    state["base"] = new_base
                    state["display_base"] = prepare_display_base(new_base)
                    state["display_scale"] = min(1.0, float(args.preview_max_width) / float(new_base.shape[1]))
                    state["preview"] = cv2.resize(
                        state["display_base"],
                        (
                            max(1, int(round(new_base.shape[1] * state["display_scale"]))),
                            max(1, int(round(new_base.shape[0] * state["display_scale"]))),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                    current.clear()
                    state["dirty"] = True
                    print(f"Loaded new image: {new_img_file} ({new_base.shape[1]}x{new_base.shape[0]})", flush=True)
                    
        # R: Load an existing roi_regions.json
        elif key == ord("r"):
            new_json = choose_json_file()
            if new_json:
                try:
                    loaded_ops = json.loads(Path(new_json).read_text(encoding="utf-8"))
                    if isinstance(loaded_ops, list):
                        operations = loaded_ops
                        sibling_nodes = Path(new_json).with_name("roi_nodes.json")
                        if sibling_nodes.exists():
                            node_payload = json.loads(sibling_nodes.read_text(encoding="utf-8"))
                            loaded_nodes = node_payload.get("nodes", []) if isinstance(node_payload, dict) else []
                            if isinstance(loaded_nodes, list):
                                nodes = loaded_nodes
                        current.clear()
                        state["dirty"] = True
                        print(
                            f"Loaded {len(operations)} ROI operations and {len(nodes)} nodes from {new_json}",
                            flush=True,
                        )
                except Exception as e:
                    print(f"Error loading JSON: {e}", flush=True)

        elif key == ord("t") and len(reference_images) > 1:
            position = reference_images.index(state["image_path"]) if state["image_path"] in reference_images else -1
            next_path = reference_images[(position + 1) % len(reference_images)]
            next_image = cv2.imread(str(next_path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_GRAYSCALE)
            if next_image is None or next_image.shape != state["base"].shape:
                print(f"Cannot use {next_path}: missing or different size", flush=True)
            else:
                show_image(next_path, next_image)
                print(f"Reference image: {next_path}", flush=True)

        elif key == ord("a"):
            state["mode"] = "add"
            state["node_mode"] = False
            state["dirty"] = True
        elif key == ord("x"):
            state["mode"] = "subtract"
            state["node_mode"] = False
            state["dirty"] = True
        elif key == ord("n"):
            state["node_mode"] = not state["node_mode"]
            current.clear()
            state["dirty"] = True
        elif key == ord("d"):
            if nodes:
                removed = nodes.pop()
                print(f"Deleted passage node {removed.get('id', '')}", flush=True)
            state["dirty"] = True
        elif key == ord("["):
            state["node_radius"] = max(5, int(state["node_radius"]) - 5)
            state["dirty"] = True
        elif key == ord("]"):
            state["node_radius"] = int(state["node_radius"]) + 5
            state["dirty"] = True
        elif key == ord("u"):
            if state["node_mode"] and nodes:
                nodes.pop()
            elif current:
                current.pop()
            elif operations:
                operations.pop()
            state["dirty"] = True
        elif key == ord("c"):
            current.clear()
            operations.clear()
            nodes.clear()
            state["dirty"] = True
        elif key == ord("s"):
            if current and len(current) >= 3:
                operations.append({"mode": state["mode"], "points": [list(p) for p in current]})
                current.clear()
            mask = build_mask(state["base"].shape[:2], operations)
            if not np.any(mask):
                print("ROI is empty; draw at least one ADD polygon before saving.", flush=True)
                continue
            wall = wall_mask_from_roi(mask, args.wall_half_width)
            overlay, _ = render(
                state["base"], operations, [], state["mode"], 1.0, state["image_path"].name,
                nodes, False, state["node_radius"]
            )
            red = np.zeros_like(overlay)
            red[:, :, 2] = 255
            hit = wall > 0
            overlay[hit] = (0.35 * overlay[hit] + 0.65 * red[hit]).astype(np.uint8)
            
            out_dir = state["output_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "roi_mask.png"), mask)
            cv2.imwrite(str(out_dir / "wall_mask.png"), wall)
            cv2.imwrite(str(out_dir / "roi_wall_overlay.png"), overlay)
            cv2.imwrite(str(out_dir / "roi_nodes_overlay.png"), overlay)
            (out_dir / "roi_regions.json").write_text(json.dumps(operations, indent=2), encoding="utf-8")
            node_payload = {
                "version": 1,
                "image": str(state["image_path"]),
                "image_shape": [int(state["base"].shape[0]), int(state["base"].shape[1])],
                "nodes": nodes,
            }
            (out_dir / "roi_nodes.json").write_text(
                json.dumps(node_payload, indent=2), encoding="utf-8"
            )
            print(
                f"Successfully saved ROI, wall masks, and {len(nodes)} passage nodes to: {out_dir}",
                flush=True,
            )
            saved = True
            state["dirty"] = True
            if args.exit_on_save:
                break

    cv2.destroyAllWindows()
    if args.exit_on_save:
        sys.exit(0 if saved else 2)


if __name__ == "__main__":
    main()
