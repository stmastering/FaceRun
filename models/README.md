# Bundled model assets

The Windows x64 build runs scripts/prepare_models.py to download the RetouchFormer checkpoint into models/retouchformer/gen_best.pth. Model weights are not checked into Git because the file is approximately 690 MB.

Pinned checkpoint repository: https://huggingface.co/Davidscut/RetouchFormer
Checkpoint: gen_best.pth (Hugging Face revision addf956; model card declares MIT)

The build also stages the upstream inference source into third_party/RetouchFormer_AAAI_24 at commit 1a40a2eb594cadb33de2ca812d020f62e496df3c.

The Hugging Face model card labels the checkpoint MIT. The upstream GitHub source repository does not expose a clear license file. The source is included in the requested integrated build, but redistribution rights for that source code remain unverified; obtain author clarification before distributing the EXE publicly or commercially.
