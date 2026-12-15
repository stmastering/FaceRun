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
