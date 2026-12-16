"""Regenerate the three adapted ONNX files and check mini-XCEPTION against Keras."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

# Load TensorFlow first. On macOS, importing ONNX 1.22 first can stall
# TensorFlow Grappler at session shutdown during the mini-XCEPTION export.
import tensorflow as tf  # isort: split

import numpy as np
import onnx
import onnxruntime as ort
import tf2onnx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "lab/public/weights"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"


def detector():
    data = urlopen(
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx", timeout=60
    ).read()
    assert (
        hashlib.sha256(data).hexdigest()
        == "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    )
    model = onnx.load_from_string(data)
    # Fully convolutional YuNet supports smaller inputs. Update shape annotations only.
    del model.graph.value_info[:]
    for d in model.graph.input[0].type.tensor_type.shape.dim[2:]:
        d.dim_value = 320
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].dim_value = (
            320 // int(output.name.split("_")[1])
        ) ** 2
    onnx.checker.check_model(model)
    onnx.save(model, OUT / "yunet.onnx")


def classifier():
    data = urlopen(
        ZOO
        + "facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
        timeout=90,
    ).read()
    assert (
        hashlib.sha256(data).hexdigest()
        == "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"
    )
    model = onnx.load_from_string(data)
    weights = {w.name for w in model.graph.initializer}
    for item in list(model.graph.input):
        if item.name in weights:
            model.graph.input.remove(item)
    assert [i.name for i in model.graph.input] == ["data"]
    onnx.checker.check_model(model)
    onnx.save(model, OUT / "mobilefacenet.onnx")


def original():
    source = ROOT / "models/_mini_XCEPTION.102-0.66.hdf5"
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "59534287fdfb125e30a94400296c25ea9f5d706fca93dd8adbbbed916799ea0e"
    )
    model = tf.keras.models.load_model(source, compile=False)
    signature = [tf.TensorSpec([1, 64, 64, 1], tf.float32, name="gray")]

    @tf.function(input_signature=signature)
    def infer(gray):
        return model(gray, training=False)

    graph, _ = tf2onnx.convert.from_function(infer, input_signature=signature, opset=17)
    onnx.checker.check_model(graph)
    rt = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(38)
    errors = []
    for _ in range(32):
        face = rng.random((1, 64, 64, 1), dtype=np.float32)
        expected = infer(face).numpy()
        actual = rt.run(None, {"gray": face})[0]
        np.testing.assert_allclose(expected, actual, atol=1e-5, rtol=1e-5)
        errors.append(np.abs(expected - actual).max())
    print("32 probes, maximum absolute difference:", max(errors))
    onnx.save(graph, OUT / "mini-xception.onnx")


if __name__ == "__main__":
    detector()
    classifier()
    original()
