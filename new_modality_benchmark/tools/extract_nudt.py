import sys, zipfile, re, json
from pathlib import Path

zp, out = Path(sys.argv[1]), Path(sys.argv[2])
pat = re.compile(r"^NUDT-MIRSDT/Sequence(\d+)/(images|masks|masks_centroid)/(\d{5})\.png$")
n = 0
counts = {}
with zipfile.ZipFile(zp) as z:
    bad = z.testzip() if len(sys.argv) > 3 else None
    for info in z.infolist():
        m = pat.match(info.filename)
        if not m:
            continue
        seq, kind, idx = m.groups()
        dst = out / f"Sequence{int(seq)}" / kind / f"{idx}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(z.read(info))
        counts[(int(seq), kind)] = counts.get((int(seq), kind), 0) + 1
        n += 1
    others = sorted({i.filename.split("/")[1] for i in z.infolist() if i.filename.count("/") >= 1 and not i.filename.split("/")[1].startswith("Sequence")})
    for name in ("NUDT-MIRSDT/test.txt", "NUDT-MIRSDT/train.txt"):
        if name in z.namelist():
            (out / Path(name).name).write_bytes(z.read(name))
seqs = sorted({s for s, _ in counts})
print("files", n, "sequences", len(seqs), "min/max per kind", min(counts.values()), max(counts.values()))
print("non-sequence entries", others)
print("testzip", bad)
