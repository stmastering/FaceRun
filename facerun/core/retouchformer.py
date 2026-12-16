from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np



def bundled_model_paths() -> tuple[Path, Path]:
    """Return bundled RetouchFormer source and checkpoint paths."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        root = Path(sys._MEIPASS)
    else:
        root = Path(__file__).resolve().parents[2]
    return (
        root / "third_party" / "RetouchFormer_AAAI_24",
        root / "models" / "retouchformer" / "gen_best.pth",
    )

class RetouchFormerEngine:
    """Inference adapter for the bundled upstream RetouchFormer model.

    The build stages the upstream inference modules and official checkpoint
    into the application bundle. Source runs can prepare the same assets with
    scripts/prepare_models.py.
    """

    INPUT_SIZE = 512

    def __init__(self, source_root: str | Path, checkpoint: str | Path):
        self.source_root = Path(source_root).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not (self.source_root / "model" / "RetouchFormer.py").is_file():
            raise FileNotFoundError(
                "Не найдена model/RetouchFormer.py. Выберите корневую папку "
                "распакованного RetouchFormer_AAAI_24."
            )
        if not (self.source_root / "op" / "__init__.py").is_file():
            raise FileNotFoundError("В папке исходников RetouchFormer отсутствует каталог op.")
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Файл весов не найден: {self.checkpoint}")

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Для RetouchFormer нужен PyTorch. Установите зависимости FaceRun "
                'командой: pip install -e ".[retouchformer]"'
            ) from exc

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        source = str(self.source_root)
        if source not in sys.path:
            sys.path.insert(0, source)
        try:
            model_module = importlib.import_module("model.RetouchFormer")
            model_class = model_module.InpaintGenerator
            self.model = model_class().to(self.device)
            try:
                state = torch.load(
                    str(self.checkpoint), map_location=self.device, weights_only=True
                )
            except TypeError:
                state = torch.load(str(self.checkpoint), map_location=self.device)
            if isinstance(state, dict):
                for key in ("state_dict", "generator", "model"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
            if not isinstance(state, dict):
                raise ValueError("Файл весов не содержит state_dict модели.")
            cleaned = {
                (key[7:] if key.startswith("module.") else key): value
                for key, value in state.items()
            }
            self.model.load_state_dict(cleaned, strict=True)
            self.model.eval()
        except Exception:
            sys.path.remove(source) if source in sys.path else None
            raise

    @classmethod
    def _prepare_image(cls, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int]]:
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("RetouchFormer ожидает цветное изображение BGR.")
        height, width = bgr.shape[:2]
        scale = min(cls.INPUT_SIZE / width, cls.INPUT_SIZE / height)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        resized = cv2.resize(
            bgr, (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
        left = (cls.INPUT_SIZE - new_w) // 2
        top = (cls.INPUT_SIZE - new_h) // 2
        right = cls.INPUT_SIZE - new_w - left
        bottom = cls.INPUT_SIZE - new_h - top
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_REFLECT_101
        )
        return padded, (left, top, new_w, new_h), (width, height)

    def retouch(self, bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        padded, crop, original_size = self._prepare_image(bgr)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))
        ).float().div_(127.5).sub_(1.0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            prediction, _ = self.model(tensor)
        output = prediction[0].detach().float().cpu().clamp(-1, 1)
        output = ((output + 1.0) * 127.5).round().byte().permute(1, 2, 0).numpy()
        generated = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        left, top, width, height = crop
        generated = generated[top:top + height, left:left + width]
        target_w, target_h = original_size
        if generated.shape[1] != target_w or generated.shape[0] != target_h:
            generated = cv2.resize(
                generated, (target_w, target_h), interpolation=cv2.INTER_CUBIC
            )
        return generated
