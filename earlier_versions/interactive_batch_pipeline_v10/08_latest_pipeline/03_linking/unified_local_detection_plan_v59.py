"""Canonical local-ROI planning and per-frame overlap scan ownership."""

from __future__ import annotations

from dataclasses import dataclass, field


LOCAL_TILE_CORE = 128
LOCAL_TILE_HALO = 48


def canonical_local_roi(
    x: float,
    y: float,
    width: int,
    height: int,
    *,
    core: int = LOCAL_TILE_CORE,
    halo: int = LOCAL_TILE_HALO,
) -> tuple[int, int, int, int]:
    """Return a fixed grid tile plus halo around the tile, clipped to frame."""
    if width <= 0 or height <= 0 or core <= 0 or halo < 0:
        raise ValueError("Invalid frame/tile dimensions")
    tile_x = int(max(0.0, min(float(x), width - 1)) // core) * core
    tile_y = int(max(0.0, min(float(y), height - 1)) // core) * core
    return (
        max(0, tile_x - halo),
        min(width, tile_x + core + halo),
        max(0, tile_y - halo),
        min(height, tile_y + core + halo),
    )


@dataclass
class OverlapScanLedger:
    """Allow at most one specialized raw detection scan per track per frame."""

    scanned_track_ids: set[int] = field(default_factory=set)

    def unscanned(self, track_ids: list[int] | set[int]) -> list[int]:
        return sorted(set(track_ids) - self.scanned_track_ids)

    def claim(self, track_ids: list[int] | set[int]) -> bool:
        ids = set(track_ids)
        if not ids or ids <= self.scanned_track_ids:
            return False
        self.scanned_track_ids.update(ids)
        return True

