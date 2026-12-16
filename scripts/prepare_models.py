from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party" / "RetouchFormer_AAAI_24"
MODEL_DIR = ROOT / "models" / "retouchformer"
CHECKPOINT = MODEL_DIR / "gen_best.pth"
SOURCE_REPO = "https://github.com/Davidcoach/RetouchFormer_AAAI_24.git"
SOURCE_COMMIT = "1a40a2eb594cadb33de2ca812d020f62e496df3c"
WEIGHT_REPO = "Davidscut/RetouchFormer"
WEIGHT_REVISION = "addf956"


def main() -> None:
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if not (SOURCE / "model" / "RetouchFormer.py").is_file():
        if SOURCE.exists():
            shutil.rmtree(SOURCE)
        subprocess.run(["git", "clone", "--filter=blob:none", SOURCE_REPO, str(SOURCE)], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "checkout", SOURCE_COMMIT], check=True)

    # Make the upstream folders regular packages for PyInstaller dynamic imports.
    (SOURCE / "model" / "__init__.py").touch(exist_ok=True)
    (SOURCE / "model" / "modules" / "__init__.py").touch(exist_ok=True)

    # These imports are unused upstream and drag tkinter into a headless runtime.
    for source_file, unused_import in (
        (SOURCE / "model" / "RetouchFormer.py", "from turtle import st\\n"),
        (SOURCE / "model" / "gpen_model.py", "from turtle import up\\n"),
    ):
        text = source_file.read_text(encoding="utf-8")
        source_file.write_text(text.replace(unused_import, ""), encoding="utf-8")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.is_file():
        downloaded = hf_hub_download(
            repo_id=WEIGHT_REPO,
            filename="gen_best.pth",
            revision=WEIGHT_REVISION,
        )
        shutil.copy2(downloaded, CHECKPOINT)

    required = [
        SOURCE / "model" / "RetouchFormer.py",
        SOURCE / "op" / "__init__.py",
        CHECKPOINT,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("RetouchFormer assets missing: " + ", ".join(missing))
    print(f"RetouchFormer source ready: {SOURCE}")
    print(f"RetouchFormer checkpoint ready: {CHECKPOINT} ({CHECKPOINT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
