"""Build labeled fixtures from checksum-pinned phone, camera, rail and Kodak images."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from functools import cache
from hashlib import sha256
from itertools import chain, combinations
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageEnhance, ImageOps

from lumina_grouping.catalog import digest

PLAN = Path(__file__).with_name("sources.json")


@cache
def _session():
    # Created only by the explicit --download path. Respect Retry-After during
    # provider throttling and reuse connections for consecutive verified files.
    import requests
    from urllib3.util.retry import Retry

    session = requests.Session()
    retry = Retry(total=5, backoff_factor=3, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
    return session


def source_url(name: str, hdr_release: str = "20171106_subset") -> str:
    if name.startswith("kodim") and name.endswith(".png"):
        return "https://r0k.us/graphics/kodak/kodak/" + name
    if name.startswith("rail-"):
        _, frame, season = name[:-4].split("-")
        index = int(season) * 3450 + int(frame)
        r = _session().get(
            "https://datasets-server.huggingface.co/rows",
            params={
                "dataset": "fansel/nordland",
                "config": "default",
                "split": "test",
                "offset": index,
                "length": 1,
            },
            timeout=60,
        )
        r.raise_for_status()
        row = r.json()["rows"][0]["row"]
        if (row["frame_id"], row["season"]) != (int(frame), int(season)):
            raise ValueError("Nordland row identity changed")
        return row["image"]["src"]
    if name.endswith(".dng"):
        stem, frame = name[:-4].split("-")
        key = f"hdrplusdata/{hdr_release}/bursts/{stem}/payload_N{int(frame):03}.dng"
    elif "_" in name:
        key = f"hdrplusdata/{hdr_release}/gallery_20171023/{name}"
    else:
        key = "public-datasets-lila/caltech-unzipped/cct_images/" + name
    return "https://storage.googleapis.com/" + key


def provision(
    cache: Path, files: dict[str, str], online: bool, hdr_release: str = "20171106_subset"
) -> None:
    for name, checksum in sorted(files.items()):
        path = cache / name
        if not path.is_file() and online:
            cache.mkdir(parents=True, exist_ok=True)
            response = _session().get(source_url(name, hdr_release), timeout=120)
            response.raise_for_status()
            if sha256(response.content).hexdigest() != checksum:
                raise ValueError(f"Source changed: {name}")
            with path.open("xb") as f:
                f.write(response.content)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Copy the source cache or use --download.")
        if digest(path) != checksum:
            raise ValueError(f"Source checksum mismatch: {path}")


def render(image: Image.Image, path: Path, taken: datetime | None, quality: int = 94) -> None:
    exif = Image.Exif()
    if taken:
        exif[34665] = {36867: taken.strftime("%Y:%m:%d %H:%M:%S")}
    with path.open("xb") as f:
        image.save(f, "JPEG", quality=quality, exif=exif)


def resize(image: Image.Image) -> Image.Image:
    result = ImageOps.exif_transpose(image).convert("RGB")
    result.thumbnail((960, 960), Image.Resampling.LANCZOS)
    return result


def variations(path: Path, base: str, folder: Path, taken: datetime | None) -> list[str]:
    original = folder / f"{base}-original.jpg"
    with Image.open(path) as source:
        render(resize(source), original, taken)
    copy = folder / f"{base}-copy.jpg"
    copyfile(original, copy)
    names = [original.name, copy.name]
    with Image.open(original) as src:
        w, h = src.size
        filtered = ImageEnhance.Color(src).enhance(1.45)
        red, green, blue = filtered.split()
        warm = Image.merge("RGB", (red.point(lambda p: p * 1.08), green, blue.point(lambda p: p * 0.85)))
        variants = [
            ("crop", src.crop((int(w * 0.14), int(h * 0.08), int(w * 0.91), int(h * 0.88))), None, 87),
            ("colour", warm, taken, 89),
            ("reencode", src, None, 53),
            ("resize", src.resize((w // 2, h // 2), Image.Resampling.LANCZOS), taken, 83),
            ("rotate", src.transpose(Image.Transpose.ROTATE_90), None, 90),
            ("tilt", src.rotate(6.5, Image.Resampling.BICUBIC, expand=True), taken, 89),
        ]
        for label, image, timestamp, quality in variants:
            name = f"{base}-{label}.jpg"
            render(image, folder / name, timestamp, quality)
            names.append(name)
    return names


def develop(path: Path, fallback: datetime) -> tuple[Image.Image, datetime]:
    import rawpy
    import tifffile

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(half_size=True, use_camera_wb=True)
    with tifffile.TiffFile(path) as dng:
        tags = dng.pages[0].tags
        exif = tags.get("ExifTag")
        stamp = exif.value.get("DateTimeOriginal") if exif else None
        if not stamp and tags.get("DateTime"):
            stamp = tags["DateTime"].value
    return resize(Image.fromarray(rgb)), (
        datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S") if stamp else fallback
    )


def build(cache: Path, dest: Path, split: str, online: bool = False) -> None:
    plans = json.loads(PLAN.read_text(encoding="utf-8"))
    # The combined run puts both evaluation splits in a single retrieval pool.
    # Preserve each split's original HDR+ release when provisioning the sources.
    keys = ("test", "validation") if split == "combined" else (split,)
    selected = [plans[key] for key in keys]
    if dest.exists():
        raise FileExistsError(f"Choose a fresh output directory: {dest}")
    for plan in selected:
        provision(cache, plan["sha256"], online, plan.get("hdr_release", "20171106_subset"))
    available = {name for part in selected for name in part["sha256"]}
    folder = dest / "photos"
    folder.mkdir(parents=True)
    exact, edits, stacks, hard = [], [], [], []
    for frame in chain.from_iterable(part["rail"] for part in selected):
        aligned = [f"rail-{frame}-{i}.jpg" for i in range(4)]
        for name in aligned:
            with Image.open(cache / name) as source:
                render(resize(source), folder / name, None)
        hard.extend(combinations(aligned, 2))
    for base in chain.from_iterable(part["sources"] for part in selected):
        if base.startswith("kodim"):
            family = variations(cache / f"{base}.png", base, folder, None)
        else:
            taken = datetime.strptime(base[5:20], "%Y%m%d_%H%M%S")
            family = variations(cache / f"{base}.jpg", base, folder, taken)
        edits.append(family)
        exact.append(family[:2])
    for base, source in chain.from_iterable(part.get("scene_edits", {}).items() for part in selected):
        stamp = datetime.fromisoformat(source["captured"])
        family = variations(cache / f"{base}.jpg", base, folder, stamp)
        edits.append(family)
        exact.append(family[:2])
    for base in chain.from_iterable(part["mobile"] for part in selected):
        _, date, clock, _ = base.rsplit("_", 3)
        fallback = datetime.strptime(date + clock, "%Y%m%d%H%M%S")
        burst = []
        for frame in range(10):
            stem = f"{base}-{frame}"
            if stem + ".dng" not in available:
                continue
            rgb, taken = develop(cache / (stem + ".dng"), fallback)
            render(rgb, folder / (stem + ".jpg"), taken)
            burst.append(stem + ".jpg")
        if len(burst) < 2:
            raise ValueError(f"Missing burst frames for {base}")
        stacks.append(burst)
    for sequences in chain.from_iterable(part["sites"].values() for part in selected):
        previous = []
        for sequence in sequences:
            burst = []
            for stem, stamp in sequence["frames"]:
                name = stem + ".jpg"
                with Image.open(cache / name) as source:
                    render(resize(source), folder / name, datetime.fromisoformat(stamp))
                burst.append(name)
            hard.extend([a, b] for a in previous for b in burst)
            previous.extend(burst)
            stacks.append(burst)
    truth = {
        "split": split,
        "exact": exact,
        "near_duplicate": edits,
        "similar_stack": stacks,
        "hard_negatives": hard,
        "files": {p.name: digest(p) for p in sorted(folder.iterdir())},
    }
    (dest / "truth.json").write_text(json.dumps(truth, indent=2, sort_keys=True), encoding="utf-8")
    print(f"{split}: {len(truth['files'])} files, {len(stacks)} bursts, {len(hard)} hard negatives")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--split",
        choices=["dev", "test", "validation", "combined", "holdout", "independent"],
        required=True,
    )
    parser.add_argument(
        "--download", action="store_true", help="Explicitly allow downloading missing fixtures"
    )
    args = parser.parse_args()
    build(args.cache, args.destination, args.split, args.download)
