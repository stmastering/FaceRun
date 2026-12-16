from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_color_image(path: str | Path) -> np.ndarray | None:
    """Read an image from disk, including paths containing non-ASCII characters.

    OpenCV's imread() may fail on Unicode paths on Windows. NumPy's file
    reader plus imdecode() avoids that limitation.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
