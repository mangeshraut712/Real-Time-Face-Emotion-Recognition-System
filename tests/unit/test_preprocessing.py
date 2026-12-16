"""Unit tests for preprocessing utilities.

Loaded from the source file directly so this test does not pull in TensorFlow/Keras
via src/__init__.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if "src.utils.labels" not in sys.modules:
    _labels_path = _ROOT / "src" / "utils" / "labels.py"
    _labels_spec = importlib.util.spec_from_file_location("src.utils.labels", _labels_path)
    assert _labels_spec is not None and _labels_spec.loader is not None
    _labels_mod = importlib.util.module_from_spec(_labels_spec)
    sys.modules["src.utils.labels"] = _labels_mod
    _labels_spec.loader.exec_module(_labels_mod)

_prep_path = _ROOT / "src" / "utils" / "preprocessing.py"
_prep_spec = importlib.util.spec_from_file_location("src.utils.preprocessing", _prep_path)
assert _prep_spec is not None and _prep_spec.loader is not None
_prep_mod = importlib.util.module_from_spec(_prep_spec)
sys.modules["src.utils.preprocessing"] = _prep_mod
_prep_spec.loader.exec_module(_prep_mod)

normalize_face = _prep_mod.normalize_face
preprocess_input = _prep_mod.preprocess_input

import numpy as np
import pytest


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("shape", [(), (16, 16, 1)])
def test_preprocess_input_returns_float32_array_without_mutating_pixels(v2, shape):
    pixels = np.arange(np.prod(shape, dtype=int), dtype=np.uint8).reshape(shape)
    original = pixels.copy()
    output = preprocess_input(pixels, v2=v2)
    expected = original.astype(np.float32) / 255.0
    if v2:
        expected = (expected - 0.5) * 2.0
    assert isinstance(output, np.ndarray)
    assert output.dtype == np.float32
    assert output.shape == pixels.shape
    np.testing.assert_allclose(output, expected)
    np.testing.assert_array_equal(pixels, original)


def test_preprocess_input_v2():
    x = np.array([0.0, 127.5, 255.0], dtype=np.float32)
    out = preprocess_input(x, v2=True)
    assert pytest.approx(out[0]) == -1.0
    assert pytest.approx(out[1], abs=0.01) == 0.0
    assert pytest.approx(out[2]) == 1.0


def test_preprocess_input_v1():
    x = np.array([0.0, 127.5, 255.0], dtype=np.float32)
    out = preprocess_input(x, v2=False)
    assert pytest.approx(out[0]) == 0.0
    assert pytest.approx(out[1], abs=0.01) == 0.5
    assert pytest.approx(out[2]) == 1.0


def test_normalize_face_float_zero_to_one():
    # Issue #31: Float crop in [0, 1] must not equalize to all zeros (-1.0 output)
    face_float = np.linspace(0.1, 0.9, 100 * 100, dtype=np.float32).reshape(100, 100)
    out = normalize_face(face_float, target_size=(64, 64))
    assert out.shape == (64, 64, 1)
    assert not np.all(out == -1.0)
    assert out.min() < out.max()


def test_normalize_face_float_minus_one_to_one():
    face_float = np.linspace(-0.8, 0.8, 100 * 100, dtype=np.float32).reshape(100, 100)
    out = normalize_face(face_float, target_size=(64, 64))
    assert out.shape == (64, 64, 1)
    assert not np.all(out == -1.0)
    assert out.min() < out.max()


def test_normalize_face_uint8():
    face_uint8 = np.linspace(25, 230, 100 * 100, dtype=np.uint8).reshape(100, 100)
    out = normalize_face(face_uint8, target_size=(48, 48))
    assert out.shape == (48, 48, 1)
    assert not np.all(out == -1.0)
    assert out.min() < out.max()


def test_normalize_face_bgr():
    face_bgr = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
    out = normalize_face(face_bgr, target_size=(64, 64))
    assert out.shape == (64, 64, 1)


def test_normalize_face_single_channel_dim():
    face_single_ch = np.random.randint(0, 255, (80, 80, 1), dtype=np.uint8)
    out = normalize_face(face_single_ch, target_size=(64, 64))
    assert out.shape == (64, 64, 1)


def test_normalize_face_non_square_target_size_is_height_by_width():
    out = normalize_face(np.zeros((48, 48), dtype=np.uint8), target_size=(32, 64))
    assert out.shape == (32, 64, 1)


def test_normalize_face_accepts_float64_bgr():
    out = normalize_face(np.random.default_rng(0).random((48, 48, 3)), target_size=(64, 64))
    assert out.shape == (64, 64, 1)
    assert out.min() >= -1.0
    assert out.max() <= 1.0


def test_load_fer2013_non_square_image_size(tmp_path):
    csv = tmp_path / "fer.csv"
    pixel_row = " ".join(str(i % 256) for i in range(48 * 48))
    csv.write_text(f"emotion,pixels\n0,{pixel_row}\n3,{pixel_row}\n")
    faces, emotions = _prep_mod.load_fer2013(csv, image_size=(96, 48))
    assert faces.shape == (2, 96, 48, 1)
    assert emotions.shape[0] == 2
