from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from facerun.core.retouch import RetouchSettings, retouch_image


@dataclass
class EditSession:
    original: np.ndarray
    settings: RetouchSettings = field(default_factory=RetouchSettings)
    _undo: list[RetouchSettings] = field(default_factory=list)
    _redo: list[RetouchSettings] = field(default_factory=list)

    def render(self) -> np.ndarray:
        return retouch_image(self.original, self.settings)

    def update(self, settings: RetouchSettings) -> None:
        self._undo.append(self.settings)
        self._redo.clear()
        self.settings = settings.validated()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.settings)
        self.settings = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.settings)
        self.settings = self._redo.pop()
        return True
