from __future__ import annotations

"""Optional MediaPipe Face Landmarker adapter.

The user supplies the official .task asset; FaceRun never downloads model files
without consent and does not bundle third-party weights by default.
"""

from pathlib import Path
import cv2
import numpy as np


class MediaPipeLandmarks:
    def __init__(self, model_path: str | Path):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Install FaceRun with the 'landmarks' extra to use landmarks") from exc
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Face Landmarker asset not found: {path}")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._mp = mp
        self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def detect(self, bgr: np.ndarray) -> list[np.ndarray]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        result = self._detector.detect(mp_image)
        h, w = bgr.shape[:2]
        return [
            np.asarray([(p.x * w, p.y * h, p.z * w) for p in face], dtype=np.float32)
            for face in result.face_landmarks
        ]

    def close(self) -> None:
        self._detector.close()
