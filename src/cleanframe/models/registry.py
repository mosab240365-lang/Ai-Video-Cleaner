"""Models that CleanFrame AI can download. Only files with a pinned SHA-256 are ever used."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    key: str
    name: str
    size: int
    sha256: str
    urls: tuple[str, ...]  # tried in order


@dataclass(frozen=True)
class Model:
    id: str
    title: str
    description: str
    license: str
    homepage: str
    files: tuple[ModelFile, ...]

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


_FGT = "https://huggingface.co/hitachinsk/FGT/resolve/04a50589778b622a4b0afc0edabe9450eea5b5bb/"

MODELS: dict[str, Model] = {
    "fgt": Model(
        id="fgt",
        title="Flow-Guided Transformer (FGT)",
        description="Temporal video inpainting: follows the motion of the background across "
                    "frames and reconstructs what was hidden. Required for Advanced AI Cleanup.",
        license="MIT (FGT, LAFC) and BSD-3-Clause (RAFT)",
        homepage="https://github.com/hitachinsk/FGT",
        files=(
            ModelFile("fgt", "fgt.pth.tar", 157_341_393,
                      "41352263b2d14aec73f0dcf75c4bf5155ddb23404aba6f023a0300aadfd7672f",
                      (_FGT + "fgt.pth.tar",)),
            ModelFile("lafc", "lafc.pth.tar", 12_360_405,
                      "71d502d6bcd877f46cc08c4f2f80c48c95759c523de022f90295533125bcd65f",
                      (_FGT + "lafc.pth.tar",)),
            ModelFile("raft", "raft_large_C_T_SKHT_V2-ff5fadd5.pth", 21_106_607,
                      "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322",
                      ("https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth",
                       "https://huggingface.co/hr16/RAFT-v2/resolve/"
                       "eaa9b8025e8af899e64b1c72f38bc3c74e54b711/"
                       "raft_large_C_T_SKHT_V2-ff5fadd5.pth")),
        ),
    ),
}
