"""ISBI 2012 PTC scoring wrapper around the challenge evaluator trackingPerformanceEvaluation.jar (MoTT mirror).

The jar exits 0 even when it fails, so the wrapper parses all 15 output labels and checks that the reference track
count equals the number of <particle> elements in the GT file. Gate 5 px (jar default, also passed explicitly).
"""
import re
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

ROOT = Path(__file__).resolve().parents[1]
JAR = ROOT / "data" / "mott_ref" / "trackingPerformanceEvaluation.jar"
JAVA = next((ROOT / "data" / "dl_jre" / "x").glob("*/bin/java.exe"), None)   # only needed for ISBI scoring
LABELS = {
    "pairing distance": "pairing_distance",
    "normalized pairing score (alpha)": "alpha",
    "full normalized score (beta)": "beta",
    "number of reference tracks": "n_ref_tracks",
    "number of candidate tracks": "n_cand_tracks",
    "Similarity between tracks (Jaccard)": "JSC_theta",
    "number of paired tracks": "paired_tracks",
    "number of missed tracks": "missed_tracks",
    "number of spurious tracks)": "spurious_tracks",
    "number of reference detections": "n_ref_det",
    "number of candidate detections": "n_cand_det",
    "Similarity between detections (Jaccard)": "JSC",
    "number of paired detections": "TP",
    "number of missed detections": "FN",
    "number of spurious detections": "FP",
}


def write_xml(tracks, path, scenario="VESICLE", snr="7", density="low"):
    """tracks: iterable of lists of (t, x, y). t must be a unique int per track; x = column, y = row (0-based centres)."""
    lines = ['<?xml version="1.0" encoding="UTF-8" standalone="no"?>', "<root>",
             f"<TrackContestISBI2012 SNR={quoteattr(str(snr))} density={quoteattr(density)} scenario={quoteattr(scenario)}>"]
    for tr in tracks:
        ts = [int(t) for t, _, _ in tr]
        if len(ts) != len(set(ts)):
            raise ValueError("duplicate t inside one track")
        lines.append("<particle>")
        for t, x, y in sorted(tr, key=lambda r: r[0]):
            if not (x == x and y == y) or abs(x) == float("inf") or abs(y) == float("inf"):
                raise ValueError("non-finite coordinate")
            lines.append(f'<detection t="{int(t)}" x="{x:.4f}" y="{y:.4f}" z="0"/>')
        lines.append("</particle>")
    lines += ["</TrackContestISBI2012>", "</root>", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def count_particles(xml_path):
    return Path(xml_path).read_text(encoding="utf-8").count("<particle>")


def run_jar(ref_xml, cand_xml, gate=5.0, timeout=900):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "score.txt"
        p = subprocess.run([str(JAVA), "-jar", str(JAR), "-r", str(ref_xml), "-c", str(cand_xml), "-d", str(gate),
                            "-o", str(out)], capture_output=True, text=True, timeout=timeout)
        text = out.read_text(encoding="utf-8") if out.exists() else ""
    res = {}
    for line in text.splitlines():
        m = re.match(r"^(\S+)\t : (.+?)(?: \(out of \d+\))?$", line)
        if m and m.group(2) in LABELS:
            v = m.group(1)
            res[LABELS[m.group(2)]] = float(v) if re.search(r"[.eE]|NaN|Infinity", v) else int(v)
    missing = [v for v in LABELS.values() if v not in res]
    if missing:
        raise RuntimeError(f"jar output incomplete (missing {missing}); stdout={p.stdout[-500:]!r} stderr={p.stderr[-500:]!r}")
    n_ref = count_particles(ref_xml)
    if res["n_ref_tracks"] != n_ref:
        raise RuntimeError(f"reference track count {res['n_ref_tracks']} != particles in GT file {n_ref}")
    return res


def read_tracks(xml_path):
    txt = Path(xml_path).read_text(encoding="utf-8")
    tracks = []
    for block in re.findall(r"<particle>(.*?)</particle>", txt, flags=re.S):
        tracks.append([(int(t), float(x), float(y)) for t, x, y in
                       re.findall(r'<detection t="(\d+)" x="([^"]+)" y="([^"]+)"', block)])
    return tracks
