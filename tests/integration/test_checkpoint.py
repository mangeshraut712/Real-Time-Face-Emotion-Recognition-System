"""Prove that the Python reference can execute the shipped historical artifact."""

from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model


def test_original_checkpoint_inference():
    root = Path(__file__).resolve().parents[2]
    model = load_model(root / "models/_mini_XCEPTION.102-0.66.hdf5", compile=False)
    output = model([np.zeros((1, 64, 64, 1), dtype=np.float32)], training=False).numpy()
    assert output.shape == (1, 7)
    assert np.isfinite(output).all()
    assert (output >= 0).all()
    np.testing.assert_allclose(output.sum(), 1, atol=1e-5)
