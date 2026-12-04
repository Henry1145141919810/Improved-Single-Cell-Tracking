"""Node states and mean first passage time (MFPT) from tracker output.

Every track point is assigned a state: the id of the ROI passage node whose
circle contains it (nearest centre if circles overlap), or ``OUT``.  Consecutive
points with the same node state form one visit.

A route is a sequence of nodes, e.g. ``A>B`` or ``A>B>C``.  Along one track the
clock starts when the track leaves the first node; the track must then visit the
listed nodes in order (other visits, including returns to the start, are ignored)
and the clock stops when it enters the last node.  The state is then cleared and
the scan continues, so every later round is counted as well.  Every ordered node
pair is always analysed; extra multi-node routes can be added.  A track that ends
before completing a started route is reported as censored and excluded from the mean.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


OUTSIDE_STATE = "OUT"


def load_nodes(roi_dir: str | Path, crop_offset_xy: tuple[float, float] = (0.0, 0.0)) -> list[dict[str, Any]]:
    path = Path(roi_dir) / "roi_nodes.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_nodes = payload.get("nodes", []) if isinstance(payload, dict) else []
    dx, dy = (float(value) for value in crop_offset_xy)
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_nodes, start=1):
        if not isinstance(raw, dict):
            continue
        node_id = str(raw.get("id") or f"N{index}")
        if node_id in seen:
            raise ValueError(f"Duplicate passage node id: {node_id}")
        if node_id == OUTSIDE_STATE:
            raise ValueError(f"Node id {OUTSIDE_STATE!r} is reserved")
        radius = float(raw.get("radius", 40.0))
        if radius <= 0:
            raise ValueError(f"Passage node {node_id} has a non-positive radius")
        nodes.append({"id": node_id, "x": float(raw["x"]) - dx, "y": float(raw["y"]) - dy, "radius": radius})
        seen.add(node_id)
    return nodes


def nodes_for_tracking_frames(roi_dir: str | Path, processed_dir: str | Path) -> list[dict[str, Any]]:
    """Load nodes drawn on raw frames and shift them into processed-frame coordinates."""
    crop_file = Path(processed_dir) / "_roi_cropped" / "roi_crop.json"
    offset = (0.0, 0.0)
    if crop_file.is_file():
        offset = tuple(json.loads(crop_file.read_text(encoding="utf-8"))["source_coordinate_offset_xy"])
    return load_nodes(roi_dir, offset)


def _clean_points(points: pd.DataFrame, real_detections_only: bool) -> pd.DataFrame:
    missing = {"track_id", "frame", "x", "y"} - set(points.columns)
    if missing:
        raise ValueError(f"Track points are missing columns: {sorted(missing)}")
    table = points.copy()
    if real_detections_only and "point_type" in table:
        table = table[table["point_type"] == "local_detection"].copy()
    for column in ("track_id", "frame", "x", "y"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna(subset=["track_id", "frame", "x", "y"])
    table["track_id"] = table["track_id"].astype(int)
    table["frame"] = table["frame"].astype(int)
    return table.sort_values(["track_id", "frame"]).reset_index(drop=True)


def assign_states(points: pd.DataFrame, nodes: list[dict[str, Any]], *, real_detections_only: bool = True) -> pd.DataFrame:
    table = _clean_points(points, real_detections_only)
    states = np.full(len(table), OUTSIDE_STATE, dtype=object)
    if nodes and len(table):
        xs = table["x"].to_numpy(float)[:, None]
        ys = table["y"].to_numpy(float)[:, None]
        cx = np.array([node["x"] for node in nodes])[None, :]
        cy = np.array([node["y"] for node in nodes])[None, :]
        radius = np.array([node["radius"] for node in nodes])[None, :]
        distance2 = (xs - cx) ** 2 + (ys - cy) ** 2
        distance2 = np.where(distance2 <= radius ** 2, distance2, np.inf)
        nearest = np.argmin(distance2, axis=1)
        inside = np.isfinite(distance2[np.arange(len(table)), nearest])
        ids = np.array([node["id"] for node in nodes], dtype=object)
        states[inside] = ids[nearest[inside]]
    columns = [column for column in ("track_id", "frame", "x", "y", "point_type") if column in table]
    result = table[columns].copy()
    result["state"] = states
    return result


def node_visits(states: pd.DataFrame, *, fps: float) -> pd.DataFrame:
    columns = ["track_id", "visit_index", "state", "enter_frame", "exit_frame", "points", "dwell_frames", "dwell_seconds"]
    if states.empty:
        return pd.DataFrame(columns=columns)
    table = states.sort_values(["track_id", "frame"])
    new_run = (table["state"] != table["state"].shift()) | (table["track_id"] != table["track_id"].shift())
    table = table.assign(run=new_run.cumsum())
    runs = (
        table.groupby("run", sort=True)
        .agg(track_id=("track_id", "first"), state=("state", "first"),
             enter_frame=("frame", "min"), exit_frame=("frame", "max"), points=("frame", "size"))
        .reset_index(drop=True)
    )
    runs = runs[runs["state"] != OUTSIDE_STATE].copy()
    runs["visit_index"] = runs.groupby("track_id").cumcount()
    runs["dwell_frames"] = runs["exit_frame"] - runs["enter_frame"] + 1
    runs["dwell_seconds"] = runs["dwell_frames"] / float(fps)
    return runs[columns].reset_index(drop=True)


def transition_counts(visits: pd.DataFrame) -> pd.DataFrame:
    """Counts of consecutive node-to-node visits (time outside nodes is skipped)."""
    columns = ["from_node", "to_node", "count", "track_count"]
    if visits.empty:
        return pd.DataFrame(columns=columns)
    ordered = visits.sort_values(["track_id", "visit_index"])
    following = ordered.groupby("track_id")["state"].shift(-1)
    pairs = ordered.assign(to_node=following).dropna(subset=["to_node"])
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    return (
        pairs.groupby(["state", "to_node"], as_index=False)
        .agg(count=("track_id", "size"), track_count=("track_id", "nunique"))
        .rename(columns={"state": "from_node"})
        .sort_values(["from_node", "to_node"])
        .reset_index(drop=True)
    )


def route_name(route: list[str]) -> str:
    return ">".join(route)


def parse_routes(routes: str | list[Any] | None, nodes: list[dict[str, Any]]) -> list[list[str]]:
    """Every ordered node pair, plus extra routes such as ``N1>N2>N3`` (one per line or comma)."""
    node_ids = [str(node["id"]) for node in nodes]
    parsed = [[start, end] for start in node_ids for end in node_ids if start != end]
    if isinstance(routes, str):
        items: list[Any] = [part for line in routes.splitlines() for part in line.split(",")]
    else:
        items = list(routes or [])
    for item in items:
        parts = item if isinstance(item, list) else str(item).replace("->", ">").split(">")
        route = [str(part).strip() for part in parts if str(part).strip()]
        if not route:
            continue
        if len(route) < 2:
            raise ValueError(f"A route needs at least two nodes: {item}")
        unknown = [part for part in route if part not in node_ids]
        if unknown:
            raise ValueError(f"Route {item} uses unknown node(s) {unknown}; ROI nodes are {node_ids}")
        if any(first == second for first, second in zip(route, route[1:])):
            raise ValueError(f"Route {item} lists the same node twice in a row")
        if route not in parsed:
            parsed.append(route)
    return parsed


def route_passage_events(
    visits: pd.DataFrame,
    states: pd.DataFrame,
    routes: list[list[str]],
    *,
    fps: float,
) -> pd.DataFrame:
    """First passage along each route; the state is cleared after every completed passage."""
    columns = ["route", "start_node", "end_node", "track_id", "start_frame", "end_frame", "reached",
               "passage_frames", "passage_seconds", "via"]
    track_end = states.groupby("track_id")["frame"].max().to_dict() if not states.empty else {}
    rows: list[dict[str, Any]] = []
    for track_id, track in visits.sort_values(["track_id", "visit_index"]).groupby("track_id", sort=True):
        sequence = list(zip(track["state"], track["enter_frame"], track["exit_frame"]))
        present = {state for state, _, _ in sequence}
        for route in routes:
            if route[0] not in present:
                continue
            base = {"route": route_name(route), "start_node": route[0], "end_node": route[-1],
                    "track_id": int(track_id)}
            stage, start, via = 0, 0, []
            for state, enter, leave in sequence:
                if stage == 0:
                    if state == route[0]:
                        stage, start, via = 1, int(leave), []
                    continue
                if state != route[stage]:
                    continue
                if stage < len(route) - 1:
                    via.append(f"{state}@{int(enter)}")
                    stage += 1
                    continue
                rows.append({**base, "start_frame": start, "end_frame": int(enter), "reached": True,
                             "passage_frames": int(enter) - start, "via": " ".join(via)})
                stage = 0
                if state == route[0]:
                    stage, start, via = 1, int(leave), []
            if stage > 0:
                rows.append({**base, "start_frame": start, "end_frame": int(track_end.get(track_id, start)),
                             "reached": False, "passage_frames": np.nan, "via": " ".join(via)})
    events = pd.DataFrame(rows, columns=columns)
    events["passage_seconds"] = events["passage_frames"] / float(fps)
    return events


def summarize_routes(events: pd.DataFrame, routes: list[list[str]]) -> pd.DataFrame:
    columns = ["route", "start_node", "end_node", "n_passages", "n_tracks", "n_censored",
               "mfpt_frames", "mfpt_seconds", "median_seconds", "std_seconds", "sem_seconds",
               "min_seconds", "max_seconds"]
    rows = []
    for route in routes:
        selected = events[events["route"] == route_name(route)]
        reached = selected[selected["reached"].astype(bool)]
        seconds = reached["passage_seconds"].astype(float)
        count = len(reached)
        rows.append({
            "route": route_name(route),
            "start_node": route[0],
            "end_node": route[-1],
            "n_passages": count,
            "n_tracks": int(reached["track_id"].nunique()),
            "n_censored": int((~selected["reached"].astype(bool)).sum()),
            "mfpt_frames": float(reached["passage_frames"].mean()) if count else np.nan,
            "mfpt_seconds": float(seconds.mean()) if count else np.nan,
            "median_seconds": float(seconds.median()) if count else np.nan,
            "std_seconds": float(seconds.std()) if count > 1 else np.nan,
            "sem_seconds": float(seconds.std() / np.sqrt(count)) if count > 1 else np.nan,
            "min_seconds": float(seconds.min()) if count else np.nan,
            "max_seconds": float(seconds.max()) if count else np.nan,
        })
    summary = pd.DataFrame(rows, columns=columns)
    numeric = columns[6:]
    summary[numeric] = summary[numeric].round(4)
    return summary


def state_occupancy(states: pd.DataFrame, visits: pd.DataFrame, nodes: list[dict[str, Any]]) -> pd.DataFrame:
    labels = [str(node["id"]) for node in nodes] + [OUTSIDE_STATE]
    total = max(1, len(states))
    rows = []
    for label in labels:
        in_state = visits[visits["state"] == label] if label != OUTSIDE_STATE else visits.iloc[0:0]
        rows.append({
            "state": label,
            "points": int((states["state"] == label).sum()) if not states.empty else 0,
            "fraction_of_points": round(float((states["state"] == label).sum()) / total, 6) if not states.empty else 0.0,
            "visits": len(in_state) if label != OUTSIDE_STATE else np.nan,
            "mean_dwell_seconds": round(float(in_state["dwell_seconds"].mean()), 4) if len(in_state) else np.nan,
        })
    return pd.DataFrame(rows)


def analyze_tracking_output(
    tracking_dir: str | Path,
    nodes: list[dict[str, Any]],
    *,
    fps: float,
    output_dir: str | Path | None = None,
    real_detections_only: bool = True,
    routes: str | list[Any] | None = None,
) -> dict[str, Any]:
    """Write states, visits, transitions, and MFPT tables; return the tables."""
    if fps <= 0:
        raise ValueError("FPS must be greater than zero")
    if not nodes:
        raise ValueError("No passage nodes: place nodes with N in the ROI tool")
    route_list = parse_routes(routes, nodes)
    tracking = Path(tracking_dir)
    output = Path(output_dir) if output_dir else tracking / "state_analysis"
    output.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(tracking / "all_track_points.csv")
    states = assign_states(points, nodes, real_detections_only=real_detections_only)
    visits = node_visits(states, fps=fps)
    transitions = transition_counts(visits)
    occupancy = state_occupancy(states, visits, nodes)
    events = route_passage_events(visits, states, route_list, fps=fps)
    summary = summarize_routes(events, route_list)
    pairs = summary[summary["route"].str.count(">") == 1]
    matrix = pairs.pivot(index="start_node", columns="end_node", values="mfpt_seconds") if not pairs.empty else pd.DataFrame()

    states.to_csv(output / "track_states.csv", index=False)
    visits.to_csv(output / "node_visits.csv", index=False)
    transitions.to_csv(output / "state_transitions.csv", index=False)
    occupancy.to_csv(output / "state_occupancy.csv", index=False)
    events.to_csv(output / "first_passage_events.csv", index=False)
    summary.to_csv(output / "mfpt_summary.csv", index=False)
    matrix.to_csv(output / "mfpt_matrix_seconds.csv")
    settings = {
        "fps": float(fps),
        "real_detections_only": bool(real_detections_only),
        "routes": [route_name(route) for route in route_list],
        "nodes_in_tracking_coordinates": nodes,
        "definition": __doc__.strip(),
    }
    (output / "analysis_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return {"output_dir": output, "states": states, "visits": visits, "transitions": transitions,
            "occupancy": occupancy, "events": events, "summary": summary}
