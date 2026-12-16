from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class RetouchSettings:
    smoothing: float = 0.28
    tone_evening: float = 0.12
    protect_details: float = 0.82

    def validated(self) -> "RetouchSettings":
        return RetouchSettings(
            float(np.clip(self.smoothing, 0.0, 1.0)),
            float(np.clip(self.tone_evening, 0.0, 1.0)),
            float(np.clip(self.protect_details, 0.0, 1.0)),
        )


def _face_roi_mask(bgr: np.ndarray) -> np.ndarray:
    """Conservative oval ROI around the largest frontal face; full-frame fallback."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((h, w), np.uint8)
    # Keep the retouch pipeline usable if a reduced OpenCV build omits objdetect
    # or the bundled Haar cascade data.
    if (
        not hasattr(cv2, "CascadeClassifier")
        or not hasattr(cv2, "data")
        or not hasattr(cv2.data, "haarcascades")
    ):
        mask[:] = 255
        return mask
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        mask[:] = 255
        return mask
    faces = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(48, 48))
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        center = (x + fw // 2, y + int(fh * 0.53))
        axes = (max(1, int(fw * 0.49)), max(1, int(fh * 0.58)))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), max(2.0, fw * 0.025))
    else:
        mask[:] = 255
    return mask


def build_skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Soft YCrCb skin likelihood constrained to a face oval.

    This conservative heuristic is a fallback, not a trained semantic face parser.
    """
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, cb = cv2.split(ycc)
    chroma = cv2.inRange(cr, 132, 180) & cv2.inRange(cb, 70, 145)
    chroma = cv2.GaussianBlur(chroma, (0, 0), 2.2)
    roi = _face_roi_mask(bgr)
    # Use normalized float math: cv2.multiply on uint8 with scale < 1 quantizes
    # almost all intermediate values to zero and destroys the soft mask.
    skin = (chroma.astype(np.float32) / 255.0) * (roi.astype(np.float32) / 255.0)
    return np.clip(cv2.GaussianBlur(skin, (0, 0), 1.5) * 255.0, 0, 255).astype(np.uint8)


def build_feature_protection_mask(
    image_shape: tuple[int, ...], landmarks: np.ndarray | None
) -> np.ndarray:
    """Return a 0..255 mask protecting eyes, eyebrows and lips from skin smoothing.

    Landmark indices follow the MediaPipe Face Landmarker 478-point topology.
    The mask is intentionally conservative and softly dilated around features.
    """
    h, w = image_shape[:2]
    protected = np.zeros((h, w), dtype=np.uint8)
    if landmarks is None:
        return protected
    points = np.asarray(landmarks)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2:
        return protected
    points = np.rint(points[:, :2]).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, w - 1)
    points[:, 1] = np.clip(points[:, 1], 0, h - 1)
    contours = (
        # Left and right eye contours, including eyelid edges.
        (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
        (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382),
        # Eyebrow regions.
        (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
        (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
        # Outer and inner lip boundaries.
        (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
         324, 318, 402, 317, 14, 87, 178, 88, 95, 78),
    )
    for indices in contours:
        polygon = points[np.asarray(indices, dtype=np.int32)]
        cv2.fillPoly(protected, [polygon], 255, lineType=cv2.LINE_AA)
    # A small safety margin protects eyelid/lip edges from soft-mask spill.
    radius = max(2, int(round(min(h, w) * 0.006)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
    )
    protected = cv2.dilate(protected, kernel)
    return cv2.GaussianBlur(protected, (0, 0), max(1.0, radius * 0.35))


def retouch_image(
    bgr: np.ndarray, settings: RetouchSettings,
    feature_protection: np.ndarray | None = None
) -> np.ndarray:
    """Subtle skin smoothing with high-frequency texture recombination.

    Input/output are uint8 BGR arrays. The original array is never modified.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected a non-empty HxWx3 BGR image")
    if bgr.dtype != np.uint8:
        raise ValueError("Expected uint8 image")
    s = settings.validated()
    if s.smoothing <= 0 and s.tone_evening <= 0:
        return bgr.copy()

    src = bgr.astype(np.float32) / 255.0
    mask = build_skin_mask(bgr).astype(np.float32) / 255.0
    diameter = 9 if max(bgr.shape[:2]) < 2500 else 13
    smooth = cv2.bilateralFilter(
        bgr, diameter, 28 + 38 * s.smoothing, 18 + 30 * s.smoothing
    ).astype(np.float32) / 255.0
    detail = src - cv2.GaussianBlur(src, (0, 0), 2.0)
    detail_gain = 0.72 + 0.28 * s.protect_details
    candidate = smooth + detail * detail_gain
    if s.tone_evening > 0:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, bb = cv2.split(lab)
        local = cv2.createCLAHE(clipLimit=1.15, tileGridSize=(8, 8)).apply(l)
        l2 = cv2.addWeighted(l, 1.0 - 0.10 * s.tone_evening,
                             local, 0.10 * s.tone_evening, 0)
        toned = cv2.cvtColor(cv2.merge((l2, a, bb)), cv2.COLOR_LAB2BGR).astype(np.float32) / 255.0
        candidate = candidate * (1.0 - 0.12 * s.tone_evening) + toned * (0.12 * s.tone_evening)
    alpha = np.clip(mask * s.smoothing * 0.82, 0.0, 0.82)
    if feature_protection is not None:
        if feature_protection.shape != bgr.shape[:2]:
            raise ValueError("Feature-protection mask must match image dimensions")
        protection = np.clip(feature_protection.astype(np.float32) / 255.0, 0.0, 1.0)
        alpha *= 1.0 - protection
    alpha = alpha[..., None]
    out = src * (1.0 - alpha) + candidate * alpha
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def remove_spot(bgr: np.ndarray, x: int, y: int, radius: int = 12) -> np.ndarray:
    """Heal a small manually selected blemish using local Telea inpainting."""
    h, w = bgr.shape[:2]
    x, y = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
    radius = int(np.clip(radius, 2, 80))
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (x, y), radius, 255, -1, cv2.LINE_AA)
    return cv2.inpaint(bgr, mask, max(2, radius * 0.55), cv2.INPAINT_TELEA)
