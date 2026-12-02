"""The web capture loop must not spin on read failures or die while reporting itself as running."""

from __future__ import annotations

import importlib
import sys
import types

import pytest


@pytest.fixture
def app_module(monkeypatch):
    """Import src.web.app with the heavy detector modules stubbed out."""
    core = types.ModuleType("src.core")
    core.__path__ = []
    emotion = types.ModuleType("src.core.emotion_detector")
    emotion.EmotionDetector = type("EmotionDetector", (), {})
    emotion.EmotionRecognitionPipeline = type("EmotionRecognitionPipeline", (), {})
    face = types.ModuleType("src.core.face_detector")
    face.FaceDetector = type("FaceDetector", (), {})
    face.DetectorBackend = type("DetectorBackend", (), {})
    monkeypatch.setitem(sys.modules, "src.core", core)
    monkeypatch.setitem(sys.modules, "src.core.emotion_detector", emotion)
    monkeypatch.setitem(sys.modules, "src.core.face_detector", face)
    for name in ("src", "src.web", "src.web.app"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("src.web.app")
    return module


def test_failed_reads_back_off_instead_of_spinning(app_module, monkeypatch):
    stream = app_module.VideoStream(0)
    sleeps: list[float] = []
    monkeypatch.setattr(app_module.time, "sleep", sleeps.append)

    class FailingCamera:
        reads = 0

        def read(self):
            FailingCamera.reads += 1
            if FailingCamera.reads >= 5:
                stream.running = False
            return False, None

    stream.capture = FailingCamera()
    stream.running = True
    stream._capture_loop()

    assert sleeps, "the loop re-read the failing camera without yielding"


def test_error_in_capture_loop_clears_running(app_module):
    stream = app_module.VideoStream(0)

    class BrokenCamera:
        def read(self):
            raise RuntimeError("camera unplugged")

    stream.capture = BrokenCamera()
    stream.running = True
    stream._capture_loop()

    assert stream.running is False


def test_stopped_stream_does_not_raise_when_capture_goes_away(app_module):
    stream = app_module.VideoStream(0)
    stream.capture = None
    stream.running = True
    stream._capture_loop()

    assert stream.running is True  # nothing to clear: stop() owns this state
