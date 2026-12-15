"""Explicit, one-time online provisioning. Never imported by the grouping engine."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from lumina_grouping.weights import DINO, SIGLIP


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for checkpoint in (DINO, SIGLIP):
        path = directory / checkpoint.filename
        if path.exists():
            checkpoint.verify(path)
            continue
        url = f"https://huggingface.co/timm/{checkpoint.model}/resolve/{checkpoint.revision}/model.safetensors"
        print(f"Downloading {checkpoint.model}", flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                with requests.get(url, stream=True, timeout=120) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                stream.close()
                checkpoint.verify(temporary)
                temporary.rename(path)
                print(f"Verified {path}", flush=True)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
