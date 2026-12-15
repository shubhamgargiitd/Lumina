"""Pinned, local-only timm vision checkpoints. No hub lookups at inference time."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path


@dataclass(frozen=True)
class Checkpoint:
    filename: str
    model: str
    revision: str
    sha256: str

    def verify(self, path: Path) -> None:
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"Unexpected model checksum for {path}")


DINO = Checkpoint(
    "dinov2-large.safetensors",
    "vit_large_patch14_dinov2.lvd142m",
    "4741e1cafbf45415e77074bb0cb42dba76c8684a",
    "0424a5d1b515278cba3c6640ccbeaacc41de59d3a93df0dd5e494285eea2b355",
)
SIGLIP = Checkpoint(
    "siglip-base.safetensors",
    "vit_base_patch16_siglip_224.webli",
    "8db107e594ed7552e44e108f16650d81ac6de9a6",
    "b07f8a4bad267232a87888b2527d054d130b1fba18f75e6e26c17766dc26bdc2",
)
