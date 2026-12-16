# FaceRun

FaceRun is a local-first Windows portrait retouching workstation. It is an independent project; FaceApp is a product-quality reference only. No claim is made about FaceApp's internal implementation.

## Current status

The repository starts with a working, modular desktop prototype:
- PySide6 desktop UI with a compact photo filmstrip, cursor-anchored zoom, spacebar panning, before/after preview, Ctrl+Z/Ctrl+Y history, automatic slider-driven retouch, a visible skin-mask overlay, batch export and JPEG/PNG/TIFF output.
- Background processing via Qt worker threads.
- Non-destructive source handling: edits are derived from the loaded original and exports always write to a new path.
- OpenCV skin-aware retouching with conservative chroma-based skin estimation, face-region constraint, edge-aware bilateral base/detail recombination and an interactive spot-healing brush using local inpainting.
- Optional MediaPipe Face Landmarker protection for eyes, eyebrows and lips; users select their own `.task` model file, which is never silently downloaded.
- Optional ONNX Runtime integration point for future inference models.

This is a foundation, not a claim of parity with commercial mobile retouching. The interactive spot-healing brush supports wheel-based radius adjustment and spacebar panning. Slider changes trigger debounced automatic retouch; a separate mask toggle previews the skin-area estimate. Dense face parsing and learned restoration still require separately licensed model assets and validation on a representative portrait benchmark.

## Stack

- Python 3.12, PySide6, OpenCV, NumPy, Pillow
- Optional MediaPipe Tasks for 478-point facial landmarks
- Optional ONNX Runtime provider selection for future parsing/restoration models
- PyInstaller Windows x64 packaging

## Run from source

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m facerun
```

## Build on Windows x64

```powershell
pip install -e ".[build]"
pyinstaller packaging/facerun.spec --noconfirm
```

The build must be performed on Windows to produce a native Windows executable. Model files are not bundled until their upstream weights, redistribution terms and checksums have been reviewed. A GitHub Actions workflow can build and publish an artifact on manual dispatch or a version tag.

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
