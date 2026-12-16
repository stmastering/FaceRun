from __future__ import annotations

import torch

from facerun.core.retouchformer import RetouchFormerEngine, bundled_model_paths


def main() -> None:
    torch.set_num_threads(2)
    source, checkpoint = bundled_model_paths()
    engine = RetouchFormerEngine(source, checkpoint)
    parameters = sum(parameter.numel() for parameter in engine.model.parameters())
    print(
        "RetouchFormer checkpoint loaded successfully:",
        f"device={engine.device}",
        f"parameters={parameters:,}",
        f"checkpoint_bytes={checkpoint.stat().st_size:,}",
    )


if __name__ == "__main__":
    main()
