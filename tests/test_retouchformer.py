import numpy as np

from facerun.core.retouchformer import RetouchFormerEngine


def test_retouchformer_preparation_preserves_aspect_ratio_and_round_trips_crop():
    image = np.zeros((300, 600, 3), dtype=np.uint8)
    image[:, :, 1] = 170
    padded, crop, original_size = RetouchFormerEngine._prepare_image(image)

    assert padded.shape == (512, 512, 3)
    left, top, width, height = crop
    assert width == 512
    assert height == 256
    assert original_size == (600, 300)
    restored = padded[top:top + height, left:left + width]
    assert restored.shape == (256, 512, 3)


def test_retouchformer_preparation_handles_portrait_and_small_images():
    image = np.full((120, 80, 3), 90, dtype=np.uint8)
    padded, crop, original_size = RetouchFormerEngine._prepare_image(image)

    assert padded.shape == (512, 512, 3)
    left, top, width, height = crop
    assert width == 341
    assert height == 512
    assert original_size == (80, 120)
    assert padded.dtype == image.dtype


def test_retouchformer_requires_model_source_and_checkpoint(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="RetouchFormer"):
        RetouchFormerEngine(tmp_path, tmp_path / "missing.pth")


def test_bundled_model_paths_are_stable():
    from facerun.core.retouchformer import bundled_model_paths

    source, checkpoint = bundled_model_paths()
    assert source.name == "RetouchFormer_AAAI_24"
    assert checkpoint.name == "gen_best.pth"
