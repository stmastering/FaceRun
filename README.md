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
- Optional RetouchFormer (AAAI 2024) inference adapter with a user-selected upstream source tree and checkpoint; PyTorch is not required for normal FaceRun use.

This is a foundation, not a claim of parity with commercial mobile retouching. The interactive spot-healing brush supports wheel-based radius adjustment and spacebar panning. Slider changes trigger debounced automatic retouch; a separate mask toggle previews the skin-area estimate. RetouchFormer can be tested as an optional AI engine using the upstream source tree and the separately downloaded 690 MB checkpoint. It is not bundled into the standard Windows build. The optional engine currently runs inference on a padded 512×512 input and maps the output back to the original dimensions; portrait quality, CPU speed and GPU compatibility must be validated on real devices.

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


## Optional RetouchFormer AI engine

RetouchFormer is an experimental, separately installed AI engine. It does not replace the OpenCV retouch controls or spot-healing brush.

1. Download the source archive from [Davidcoach/RetouchFormer_AAAI_24](https://github.com/Davidcoach/RetouchFormer_AAAI_24) and extract it.
2. Install the optional runtime in the FaceRun Python environment:

   ```powershell
   pip install -e ".[retouchformer]"
   ```

3. Download the official checkpoint [gen_best.pth from Hugging Face](https://huggingface.co/Davidscut/RetouchFormer) (approximately 690 MB).
4. Open a photo in FaceRun and click **AI-ретушь RetouchFormer**. On first use, select the extracted upstream source folder and the checkpoint file.
5. Adjust **Интенсивность AI-ретуши** before running the engine.

The first run loads the model and can take several minutes. The model stays in memory for subsequent runs in the same session. FaceRun never downloads the checkpoint automatically. PyTorch is excluded from the standard PyInstaller build; this experimental integration is initially intended for a Python source installation, not the standalone EXE.

The upstream inference architecture is fixed around 512×512 inputs. FaceRun preserves aspect ratio by fitting the image into a reflected square canvas and maps the generated result back to the original size. This preprocessing needs visual validation on varied portrait crops and high-resolution originals before the AI engine is considered production-ready.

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
