# PyInstaller one-file x64 executable with the RetouchFormer runtime and weights.
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent.parent
source_root = ROOT / "third_party" / "RetouchFormer_AAAI_24"
weights = ROOT / "models" / "retouchformer" / "gen_best.pth"
if not (source_root / "model" / "RetouchFormer.py").is_file():
    raise FileNotFoundError("Run scripts/prepare_models.py before PyInstaller.")
if not weights.is_file():
    raise FileNotFoundError("RetouchFormer gen_best.pth is missing.")

torch_datas, torch_binaries, torch_hidden = collect_all("torch")
vision_datas, vision_binaries, vision_hidden = collect_all("torchvision")
datas = torch_datas + vision_datas + [
    (str(source_root / "model"), "third_party/RetouchFormer_AAAI_24/model"),
    (str(source_root / "op"), "third_party/RetouchFormer_AAAI_24/op"),
    (str(weights), "models/retouchformer"),
]
binaries = torch_binaries + vision_binaries
hiddenimports = (
    collect_submodules("cv2")
    + torch_hidden
    + vision_hidden
    + ["model.RetouchFormer"]
)

a = Analysis(
    [str(ROOT / "facerun" / "__main__.py")],
    pathex=[str(ROOT), str(source_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tensorflow"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="FaceRun",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
