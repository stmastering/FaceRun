# Bundled model assets

The Windows x64 build runs scripts/prepare_models.py to download the RetouchFormer checkpoint into models/retouchformer/gen_best.pth. Model weights are not checked into Git because the file is approximately 690 MB.

Pinned checkpoint repository: https://huggingface.co/Davidscut/RetouchFormer
Checkpoint: gen_best.pth (Hugging Face revision addf9565f509ee6c6eacc9dd71e9a3899f931829; SHA-256 b377844b8109cbc936274e34e07db38624d8d84cbb7e6becfdbcea98f4c27805; model card declares MIT)

The build also stages the upstream inference source into third_party/RetouchFormer_AAAI_24 at commit 1a40a2eb594cadb33de2ca812d020f62e496df3c.

The Hugging Face model card labels the checkpoint MIT. The upstream GitHub source repository does not expose a clear license file. The source is included in the requested integrated build, but redistribution rights for that source code remain unverified; obtain author clarification before distributing the EXE publicly or commercially.
