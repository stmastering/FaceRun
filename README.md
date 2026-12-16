# FaceRun

FaceRun is a local-first Windows portrait retouching workstation. It is an independent project; FaceApp is a product-quality reference only. No claim is made about FaceApp's internal implementation.

## Current status

FaceRun is a Windows x64 portrait editor with a deliberately simplified workflow:
- Open a portrait, press the single **AI-ретушь** button, compare before/after, undo/redo and export.
- The AI action uses the RetouchFormer AAAI 2024 network and its pretrained checkpoint.
- AI intensity is adjustable; inference runs in a background worker. The model is loaded once and reused during the session.
- The original photo remains unchanged; every AI run starts from the loaded original rather than compounding prior output.
- PyTorch, upstream inference modules and the 690 MB checkpoint are prepared and bundled into the Windows one-file build.

The model is computationally heavy. The reproducible Windows build uses CPU-only PyTorch, so inference may take several minutes and does not require an NVIDIA GPU. Output quality and speed still require evaluation on real portrait sets. The editor is a local-first independent project and does not claim parity with commercial apps.

## Stack

- Python 3.12, PySide6, OpenCV, NumPy, Pillow
- RetouchFormer (AAAI 2024), PyTorch 2.2.2 CPU runtime for the reproducible Windows build
- PyInstaller Windows x64 packaging

## Run from source

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,retouchformer]"
python scripts/prepare_models.py
python -m facerun
```

For a CPU-only PyTorch source environment, install the matching CPU wheels from the official PyTorch index before launching:
```powershell
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
pip install huggingface_hub==0.24.5 einops==0.8.0
```

## Build on Windows x64

The GitHub Actions workflow prepares the pinned upstream source and downloads the official checkpoint before packaging. The final EXE includes PyTorch, RetouchFormer Python modules and gen_best.pth; the resulting artifact is substantially larger than a conventional desktop app because the checkpoint alone is approximately 690 MB.

```powershell
pip install -e ".[build]"
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
pip install huggingface_hub==0.24.5 einops==0.8.0
python scripts/prepare_models.py
pyinstaller packaging/facerun.spec --noconfirm
```


## Architecture

- `facerun/core/retouch.py`: deterministic image operations and mask construction.
- `facerun/core/session.py`: non-destructive edit history.
- `facerun/core/landmarks.py`: optional MediaPipe landmark adapter.
- `facerun/core/onnx_runtime.py`: optional GPU-first/CPU-fallback inference session factory.
- `facerun/workers.py`: background single-image and batch processing.
- `facerun/ui/main_window.py`: desktop shell and export workflow.
- `tests/`: numerical and non-destructive behavior tests.

## Model/licensing policy

Model code and model weights are audited separately. In particular, popular face-parsing weights trained on CelebAMask-HQ may be restricted to non-commercial research; the dataset itself carries non-commercial restrictions. GFPGAN code is Apache-2.0, but its README identifies third-party components with different terms. CodeFormer uses the NTU S-Lab License 1.0. FaceRun therefore does not bundle these weights by default. See `docs/MODEL_RESEARCH.md`.

## Quality validation

Run `pytest`. Visual quality still needs a consented, diverse portrait test set and human review. Automated tests cover invariants and regressions, not subjective professional retouching quality.
