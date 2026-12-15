"""Fast regression cases exercising the real SIFT and RANSAC implementation."""

from datetime import datetime

import cv2 as cv
import numpy as np
from PIL import Image

from lumina_grouping.catalog import Photo
from lumina_grouping.features import Features
from lumina_grouping.geometry import describe, verify
from lumina_grouping.photometry import compare as compare_pixels
from lumina_grouping.rules import AUTO, NEAR, REVIEW, STACK, Policy, decide, measure


def texture(seed):
    rng = np.random.default_rng(seed)
    pixel = rng.integers(0, 256, size=(360, 480), dtype=np.uint8)
    return cv.GaussianBlur(pixel, (3, 3), 0.6)


def compare(tmp_path, a, b, time=None):
    f, g = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(a).save(f)
    Image.fromarray(b).save(g)
    geo = verify(describe(f), describe(g))
    # Give both images ideal retrieval scores to isolate the verification stage.
    emb = Features(np.ones(1), np.ones(1), (0,))
    photos = (Photo("a", f.name, "first", time), Photo("b", g.name, "second", time))
    return decide(measure(*photos, emb, emb, geo), Policy())


def test_rotated_crop_passes_real_verification(tmp_path):
    src = texture(12)
    edit = np.rot90(src[35:-30, 50:-70])
    e = compare(tmp_path, src, edit)
    assert e.decision == AUTO and e.predicted_type == NEAR
    assert e.inlier_match_count >= 16 and e.coverage > 0.30
    assert e.detail_cosine > 0.98


def test_tiny_shared_region_does_not_prove_common_exposure(tmp_path):
    a, b = texture(42), texture(86)
    b[30:120, 30:120] = a[30:120, 30:120]
    e = compare(tmp_path, a, b)
    assert e.inlier_match_count >= 16
    assert e.decision == REVIEW and e.coverage < Policy.min_coverage


def test_camera_shift_at_equal_exif_second_is_a_stack_not_an_edit(tmp_path):
    frame = texture(83)
    shifted = np.roll(frame, shift=2, axis=1)
    e = compare(tmp_path, frame, shifted, datetime(2021, 4, 9, 10, 11))
    assert e.grid_drift > 1 and e.detail_cosine > 0.98
    assert e.decision == AUTO and e.predicted_type == STACK


def test_stationary_camera_noise_is_not_proof_of_a_filter(tmp_path):
    base = texture(23)
    noise = np.random.default_rng(22).integers(-2, 3, size=base.shape)
    other = np.clip(base + noise, 0, 255).astype(np.uint8)
    e = compare(tmp_path, base, other, datetime(2023, 10, 1, 3, 15))
    assert e.inlier_match_count > 100 and e.grid_drift < 0.2 and e.detail_cosine > 0.99
    assert e.pixel_mae > 0 and e.colour_delta < 1
    assert e.predicted_type == STACK and e.decision == AUTO
    assert compare(tmp_path, base, other).decision == REVIEW


def test_real_global_colour_shift_is_distinct_from_new_sensor_noise(tmp_path):
    a = np.repeat(texture(93)[:, :, None], 3, axis=-1)
    b = np.clip(a * np.array([1.1, 1.0, 0.8]), 0, 255).astype(np.uint8)
    e = compare(tmp_path, a, b)
    assert e.colour_delta > 5 and e.colour_residual < 0.1
    assert e.predicted_type == NEAR and e.decision == AUTO


def test_jpeg_reconstruction_with_exif_rotation_and_byte_preservation(tmp_path):
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    pixels = np.dstack((texture(13), texture(42), texture(88)))
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(pixels).save(a, quality=94, exif=exif)
    with Image.open(a) as image:
        image.save(b, quality=57, exif=exif)
    before = a.read_bytes(), b.read_bytes()
    p = compare_pixels(a, b)
    assert p.pixel_mae > 1 and p.jpeg_residual == 0
    assert compare_pixels(b, a) == p
    assert compare_pixels(a, a).pixel_mae == 0
    assert before == (a.read_bytes(), b.read_bytes())
