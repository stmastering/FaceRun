# Model and algorithm research

FaceRun treats FaceApp as a quality and workflow benchmark, not as evidence of its private architecture.

## Candidate components

| Component | Candidate | Strength | Limitation / decision |
|---|---|---|---|
| Face landmarks | MediaPipe Face Landmarker | 478 3D landmarks; practical local Python API; Apache-2.0 code | Needs a separately supplied task asset; landmarks are not dense semantic masks. Use for feature protection and geometry. |
| Face parsing | BiSeNet / SegFormer face parsing | Dense labels for skin, brows, eyes, nose, lips, hair and accessories | Common released weights are trained on CelebAMask-HQ; dataset and derived annotations are non-commercial research only. Do not redistribute/use commercially without separate rights. |
| Face restoration | GFPGAN | Practical blind face restoration; Apache-2.0 project license | README lists third-party components under differing terms, including non-commercial StyleGAN2-related components. Not safe to bundle blindly. |
| Face restoration | CodeFormer | Codebook transformer; fidelity control parameter | Upstream NTU S-Lab License 1.0; legal review required before commercial redistribution. |
| Inpainting | OpenCV Telea / Navier-Stokes | Lightweight local CPU operation; no model download | Best for small defects, not large semantic reconstruction. |
| Skin smoothing | Edge-aware low-frequency smoothing + high-frequency recombination | Deterministic, controllable, preserves fine texture | Heuristic skin masks are not robust enough for final professional quality; dense parser is the planned upgrade. |


| Face retouching | RetouchFormer (AAAI 2024) | Learns imperfection localization and soft inpainting with clean-face priors; a public 690 MB checkpoint is available | Upstream inference code assumes a 512×512 face input and its source repository does not expose a clear license file. Hugging Face model card labels the checkpoint MIT, but that does not license upstream source or all dependencies. Keep it external and optional pending compatibility and license review. |

## Selected staged design

1. Ship deterministic CPU retouching and manual spot healing as a transparent baseline.
2. Add MediaPipe landmarks to protect eyes, eyebrows and lips geometrically.
3. Add a face parser only after model-card, training-data and weight redistribution rights are cleared. Prefer an independently trained permissively licensed parser.
4. Integrate optional ONNX Runtime sessions with CPU as guaranteed fallback and CUDA provider only when available.
5. Evaluate RetouchFormer as an optional portrait-retouch engine. FaceRun has an experimental adapter that loads the upstream source tree and checkpoint supplied by the user; do not bundle either until source/dependency licensing and Windows runtime compatibility are verified.\n6. Offer GFPGAN/CodeFormer-like restoration as an explicit opt-in effect with an identity/fidelity control only after a complete dependency and weight license audit.

## Research references

- MediaPipe Face Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- BiSeNet/SegFormer face parsing implementation and model notes: https://github.com/yakhyo/face-parsing
- CelebAMask-HQ dataset terms: https://github.com/switchablenorms/CelebAMask-HQ
- GFPGAN paper implementation and license notes: https://github.com/TencentARC/GFPGAN
- GFPGAN paper: Wang et al., *Towards Real-World Blind Face Restoration with Generative Facial Prior*, CVPR 2021.
- CodeFormer: Zhou et al., *Towards Robust Blind Face Restoration with Codebook Lookup Transformer*, NeurIPS 2022; https://github.com/sczhou/CodeFormer

## Quality protocol still required

Before calling the retouching professional-grade, build a consented evaluation set stratified by skin tone, age, gender presentation, makeup, lighting, image resolution, facial hair and pose. Track face-mask precision/recall, protected-feature leakage, texture retention, edge halos, identity similarity and blinded human preference. Report CPU/GPU latency and peak memory by image dimensions. Synthetic unit tests cannot substitute for this visual benchmark.

## RetouchFormer integration notes

- Official implementation: https://github.com/Davidcoach/RetouchFormer_AAAI_24
- Public checkpoint: https://huggingface.co/Davidscut/RetouchFormer
- The Hugging Face model card labels the 690 MB checkpoint as MIT. The official GitHub source repository currently has no clearly surfaced LICENSE file; treat source-code redistribution as unresolved.
- The upstream inference model instantiates GPEN encoder/decoder blocks with a hard-coded `device="cuda"` argument. Its fused activation and upfirdn operators contain PyTorch fallbacks outside Linux CUDA, but actual Windows CPU/CUDA execution still requires testing.
- The standard FaceRun executable excludes PyTorch and does not bundle upstream code or weights. The initial adapter is for a Python source installation with the optional `retouchformer` extra.
- FaceRun preprocesses each input into a reflected 512×512 square while preserving aspect ratio, then maps the output back to the original dimensions. This is a practical integration assumption, not a reproduction of the authors' training/evaluation pipeline; visually validate it before production use.
