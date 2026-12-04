"""Frame files keyed by the integer frame number in their name (<prefix><number>.<ext>, never sorted as text)."""
import re
from pathlib import Path

_NAME = re.compile(r"^(?P<prefix>.*?)(?P<n>\d+)\.(?:jpe?g|png|tiff?|bmp)$", re.IGNORECASE)


def frame_index(folder) -> dict[int, Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Frame folder not found: {folder}")
    frames: dict[int, Path] = {}
    prefixes = set()
    for path in folder.iterdir():
        match = _NAME.match(path.name) if path.is_file() else None
        if match is None:
            continue
        number = int(match["n"])
        if number in frames:
            raise ValueError(f"Frame {number} appears twice in {folder}: {frames[number].name}, {path.name}")
        prefixes.add(match["prefix"])
        frames[number] = path
    if len(prefixes) > 1:
        raise ValueError(f"Mixed frame name prefixes in {folder}: {sorted(prefixes)}")
    if not frames:
        raise FileNotFoundError(f"No numbered frames in {folder}")
    return frames


def frame_paths(folder, start: int = 0, count: int | None = None) -> list[Path]:
    frames = frame_index(folder)
    if count is None:
        count = sum(1 for number in frames if number >= start)
    missing = [i for i in range(start, start + count) if i not in frames]
    if missing:
        shown = ", ".join(map(str, missing[:10])) + (" ..." if len(missing) > 10 else "")
        raise FileNotFoundError(f"{folder}: missing frames {shown} (wanted {start}..{start + count - 1})")
    return [frames[i] for i in range(start, start + count)]
