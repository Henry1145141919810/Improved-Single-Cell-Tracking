from pathlib import Path

import cv2
import numpy as np

BG = np.array([22, 16, 11], np.float32)
FG = np.array([255, 247, 242], np.float32)


def read_gray(folder: Path, frame: int, prefix: str = "160_degrees_WithSC") -> np.ndarray:
    path = Path(folder) / f"{prefix}{frame}.jpg"
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def enhance(gray: np.ndarray, floor: float = 1.5, span: float = 14.0, gamma: float = 0.6) -> np.ndarray:
    """Stretch the dim background-subtracted image (cells peak around grey 20) onto a dark blue-black ramp."""
    x = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.7)
    v = np.clip((x - floor) / span, 0, 1) ** gamma
    return (BG + v[..., None] * (FG - BG)).astype(np.uint8)
