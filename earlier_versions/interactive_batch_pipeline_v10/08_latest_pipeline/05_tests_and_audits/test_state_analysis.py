"""Node states and route MFPT on a hand-built track with known answers."""

from pathlib import Path
import sys
import tempfile

import pandas as pd

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "08_latest_pipeline/00_interactive"))
import state_analysis as sa


X = {"A": 0.0, "B": 100.0, "C": 200.0, "OUT": 50.0}


def segment(first: int, last: int, state: str) -> list[dict]:
    return [{"track_id": 1, "frame": f, "x": X[state], "y": 0.0, "point_type": "local_detection"} for f in range(first, last + 1)]


plan = [(0, 9, "A"), (10, 14, "OUT"), (15, 19, "B"), (20, 24, "OUT"), (25, 29, "A"), (30, 34, "OUT"),
        (35, 39, "C"), (40, 44, "OUT"), (45, 49, "A"), (50, 54, "OUT"), (55, 59, "B"), (60, 64, "OUT"),
        (65, 69, "C"), (70, 74, "OUT"), (75, 79, "B")]
rows = [row for first, last, state in plan for row in segment(first, last, state)]
rows.append({"track_id": 1, "frame": 80, "x": 0.0, "y": 0.0, "point_type": "extrapolated"})
points = pd.DataFrame(rows)
nodes = [{"id": name, "x": X[name], "y": 0.0, "radius": 5.0} for name in ("A", "B", "C")]

states = sa.assign_states(points, nodes)
assert len(states) == 80, "extrapolated point must be excluded"
visits = sa.node_visits(states, fps=10)
assert list(visits["state"]) == ["A", "B", "A", "C", "A", "B", "C", "B"]

transitions = sa.transition_counts(visits).set_index(["from_node", "to_node"])["count"].to_dict()
assert transitions == {("A", "B"): 2, ("A", "C"): 1, ("B", "A"): 1, ("B", "C"): 1, ("C", "A"): 1, ("C", "B"): 1}

routes = sa.parse_routes("A>B>C\nB>C>B", nodes)
assert len(routes) == 8 and routes[-2:] == [["A", "B", "C"], ["B", "C", "B"]]
for bad in ("A>X", "A", "A>A>B"):
    try:
        sa.parse_routes(bad, nodes)
    except ValueError:
        pass
    else:
        raise AssertionError(f"route {bad!r} should be rejected")

events = sa.route_passage_events(visits, states, routes, fps=10)


def passages(name: str) -> list:
    selected = events[(events.route == name) & events.reached]
    return list(selected["passage_frames"])


# State is cleared after each completed passage, so the second round is counted too.
assert passages("A>B") == [6, 26], passages("A>B")
assert passages("A>C") == [26, 16]
assert passages("B>A") == [6]
assert int((~events[events.route == "B>A"].reached).sum()) == 1, "B left at 59, never reached A again"
# A>B>C must pass B before C; the return to A at frame 25 does not restart the clock.
assert passages("A>B>C") == [26, 16]
assert list(events[(events.route == "A>B>C") & events.reached]["via"]) == ["B@15", "B@55"]
# Closed route: the B visit that ends one round starts the next.
assert passages("B>C>B") == [36, 16]

summary = sa.summarize_routes(events, routes).set_index("route")
assert summary.loc["A>B", "mfpt_seconds"] == 1.6
assert summary.loc["A>B>C", "mfpt_seconds"] == 2.1
assert summary.loc["B>A", "n_passages"] == 1 and summary.loc["B>A", "n_censored"] == 1

with tempfile.TemporaryDirectory() as temporary:
    folder = Path(temporary)
    points.to_csv(folder / "all_track_points.csv", index=False)
    result = sa.analyze_tracking_output(folder, nodes, fps=10, routes=["A>B>C"])
    for name in ("track_states.csv", "node_visits.csv", "state_transitions.csv", "state_occupancy.csv",
                 "first_passage_events.csv", "mfpt_summary.csv", "mfpt_matrix_seconds.csv"):
        assert (result["output_dir"] / name).is_file(), name
    assert "A>B>C" in set(result["summary"]["route"])
    matrix = pd.read_csv(result["output_dir"] / "mfpt_matrix_seconds.csv", index_col=0)
    assert matrix.loc["A", "B"] == 1.6

print("PASS: node states, transitions, and route first passage times match hand-computed values")
