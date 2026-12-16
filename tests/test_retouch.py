import numpy as np
from facerun.core.retouch import RetouchSettings, retouch_image, remove_spot
from facerun.core.session import EditSession


def test_retouch_keeps_shape_and_does_not_mutate_source():
    image = np.full((180, 160, 3), 128, np.uint8)
    before = image.copy()
    result = retouch_image(image, RetouchSettings(0.5, 0.2, 0.8))
    assert result.shape == image.shape
    assert np.array_equal(image, before)
    assert result.dtype == np.uint8


def test_zero_settings_is_exact_copy():
    image = np.random.default_rng(3).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    result = retouch_image(image, RetouchSettings(0, 0, 1))
    assert np.array_equal(image, result)
    assert result is not image


def test_spot_heal_returns_new_array():
    image = np.zeros((80, 80, 3), np.uint8)
    result = remove_spot(image, 40, 40, 8)
    assert result.shape == image.shape
    assert np.array_equal(image, np.zeros_like(image))


def test_edit_session_undo_redo():
    image = np.zeros((32, 32, 3), np.uint8)
    session = EditSession(image)
    session.update(RetouchSettings(0.6, 0.1, 0.8))
    assert session.undo()
    assert session.settings == RetouchSettings()
    assert session.redo()
    assert session.settings.smoothing == 0.6


def test_feature_protection_mask_covers_eyes_brows_and_lips():
    from facerun.core.retouch import build_feature_protection_mask

    points = np.full((478, 3), 50.0, dtype=np.float32)
    # Spread the feature contours across a synthetic 200x200 face canvas.
    contours = (
        (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
        (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382),
        (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
        (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
        (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
         324, 318, 402, 317, 14, 87, 178, 88, 95, 78),
    )
    centers = ((55, 65), (140, 65), (55, 45), (140, 45), (100, 130))
    for indices, (cx, cy) in zip(contours, centers):
        for index, angle in zip(indices, np.linspace(0, 2 * np.pi, len(indices), endpoint=False)):
            points[index, 0] = cx + 12 * np.cos(angle)
            points[index, 1] = cy + 7 * np.sin(angle)

    mask = build_feature_protection_mask((200, 200, 3), points)
    assert mask.shape == (200, 200)
    assert mask.dtype == np.uint8
    assert mask.max() > 0
    assert mask[65, 55] > 0
    assert mask[65, 140] > 0
    assert mask[130, 100] > 0
    assert mask[190, 190] == 0


def test_feature_protection_mask_handles_missing_or_invalid_landmarks():
    from facerun.core.retouch import build_feature_protection_mask

    empty = build_feature_protection_mask((64, 80, 3), None)
    invalid = build_feature_protection_mask((64, 80, 3), np.zeros((20, 2)))
    assert not empty.any()
    assert not invalid.any()


def test_feature_protection_preserves_masked_pixels():
    from facerun.core.retouch import retouch_image

    rng = np.random.default_rng(42)
    # Skin-like YCrCb chroma with fine texture that bilateral smoothing can reduce.
    image = np.full((96, 96, 3), (100, 130, 180), dtype=np.uint8)
    texture = rng.integers(-18, 19, (36, 36, 1), dtype=np.int16)
    patch = np.clip(np.array((100, 130, 180), dtype=np.int16) + texture, 0, 255).astype(np.uint8)
    image[30:66, 30:66] = patch
    protect = np.zeros((96, 96), dtype=np.uint8)
    protect[30:66, 30:66] = 255
    settings = RetouchSettings(1.0, 0.0, 0.0)
    without = retouch_image(image, settings)
    with_protection = retouch_image(image, settings, protect)
    assert np.array_equal(with_protection[40:56, 40:56], image[40:56, 40:56])
    assert not np.array_equal(without[40:56, 40:56], image[40:56, 40:56])
