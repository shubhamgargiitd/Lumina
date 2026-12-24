from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from lumina_grouping import features
from lumina_grouping.catalog import Photo
from lumina_grouping.weights import DINO, SIGLIP


class _DummyTokenModel:
    global_pool = "token"
    num_prefix_tokens = 1
    pretrained_cfg = {"input_size": (3, 32, 32), "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)}

    def __init__(self, *, fail_above_batch: int | None = None) -> None:
        self.fail_above_batch = fail_above_batch
        self.seen_batches: list[int] = []

    def forward_features(self, batch: torch.Tensor) -> torch.Tensor:
        bsz = int(batch.shape[0])
        self.seen_batches.append(bsz)
        if self.fail_above_batch is not None and bsz > self.fail_above_batch:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        # Construct deterministic CLS + patch tokens directly from spatial stats.
        cls = torch.stack(
            [
                batch.mean(dim=(1, 2, 3)) + 1.0,
                batch[:, 0].mean(dim=(1, 2)) + 2.0,
                batch[:, 1].mean(dim=(1, 2)) + 1.5,
                batch[:, 2].mean(dim=(1, 2)) + 0.5,
            ],
            dim=1,
        )
        patch = torch.stack(
            [
                batch[:, 0].std(dim=(1, 2)) + 0.7,
                batch[:, 1].std(dim=(1, 2)) + 0.9,
                batch[:, 2].std(dim=(1, 2)) + 0.3,
                batch.amax(dim=(1, 2, 3)) + 1.2,
            ],
            dim=1,
        )
        return torch.stack([cls, patch], dim=1)


class _DummyPoolModel:
    global_pool = "avg"
    pretrained_cfg = {"input_size": (3, 24, 24), "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)}

    def __init__(self, *, return_zero: bool = False) -> None:
        self.return_zero = return_zero
        self.seen_batches: list[int] = []

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        bsz = int(batch.shape[0])
        self.seen_batches.append(bsz)
        if self.return_zero:
            return torch.zeros((bsz, 4), dtype=torch.float32)
        return torch.stack(
            [
                batch[:, 0].mean(dim=(1, 2)) + 1.0,
                batch[:, 1].mean(dim=(1, 2)) + 1.5,
                batch[:, 2].mean(dim=(1, 2)) + 2.0,
                batch.std(dim=(1, 2, 3)) + 0.25,
            ],
            dim=1,
        )


def _make_photos(root: Path, count: int) -> list[Photo]:
    root.mkdir(parents=True, exist_ok=True)
    photos: list[Photo] = []
    for idx in range(count):
        p = root / f"img_{idx}.png"
        arr = np.full((36, 40, 3), (idx * 37 % 255, idx * 71 % 255, idx * 113 % 255), dtype=np.uint8)
        arr[0:10, 0:10, 0] = (idx * 19) % 255
        Image.fromarray(arr).save(p)
        digest = sha256(p.read_bytes()).hexdigest()
        photos.append(Photo(id=f"id_{idx}", path=p.name, sha256=digest, captured=None))
    return photos


def test_batched_extract_matches_deterministic_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "photos"
    weights = tmp_path / "weights"
    weights.mkdir()
    photos = _make_photos(root, 5)

    monkeypatch.setattr(type(DINO), "verify", lambda self, path: None)
    monkeypatch.setattr(type(SIGLIP), "verify", lambda self, path: None)

    dino_det = _DummyTokenModel()
    siglip_det = _DummyPoolModel()
    monkeypatch.setattr(
        features, "_load", lambda ckpt, _dir, _dev: dino_det if ckpt is DINO else siglip_det
    )
    det_out = features.extract(photos, root, weights, "cpu", deterministic=True)
    assert dino_det.seen_batches == [1, 1, 1, 1, 1]
    assert siglip_det.seen_batches == [1, 1, 1, 1, 1]

    dino_bat = _DummyTokenModel()
    siglip_bat = _DummyPoolModel()
    monkeypatch.setattr(
        features, "_load", lambda ckpt, _dir, _dev: dino_bat if ckpt is DINO else siglip_bat
    )
    bat_out = features.extract(photos, root, weights, "cpu", deterministic=False, batch_size=3)
    assert dino_bat.seen_batches == [3, 2]
    assert siglip_bat.seen_batches == [3, 2]

    assert set(bat_out) == set(det_out)
    for sha in det_out:
        assert bat_out[sha].phashes == det_out[sha].phashes
        np.testing.assert_allclose(bat_out[sha].dino, det_out[sha].dino, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(bat_out[sha].siglip, det_out[sha].siglip, rtol=1e-6, atol=1e-6)
        assert bat_out[sha].dino.dtype == np.float64
        assert bat_out[sha].siglip.dtype == np.float64


def test_batched_extract_oom_backoff_and_invalid_norm_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "photos"
    weights = tmp_path / "weights"
    weights.mkdir()
    photos = _make_photos(root, 4)

    monkeypatch.setattr(type(DINO), "verify", lambda self, path: None)
    monkeypatch.setattr(type(SIGLIP), "verify", lambda self, path: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    orig_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *args, **kwargs: self if (args and args[0] == "cuda") else orig_to(self, *args, **kwargs),
    )

    dino_oom = _DummyTokenModel(fail_above_batch=2)
    siglip_ok = _DummyPoolModel()
    monkeypatch.setattr(
        features, "_load", lambda ckpt, _dir, _dev: dino_oom if ckpt is DINO else siglip_ok
    )
    out = features._extract_batched(photos, root, dino_oom, siglip_ok, "cuda", 4, lambda _m: None)
    assert len(out) == 4
    assert dino_oom.seen_batches == [4, 2, 2]
    assert siglip_ok.seen_batches == [2, 2]

    dino_ok = _DummyTokenModel()
    siglip_zero = _DummyPoolModel(return_zero=True)
    with pytest.raises(ValueError, match="Invalid image embedding"):
        features._extract_batched(photos[:2], root, dino_ok, siglip_zero, "cpu", 2, lambda _m: None)
