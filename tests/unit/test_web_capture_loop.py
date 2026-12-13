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
    return importlib.import_module("src.web.app")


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

    camera = BrokenCamera()
    camera.released = False
    camera.release = lambda: setattr(camera, "released", True)
    stream.capture = camera
    stream.running = True
    stream._capture_loop()

    assert stream.running is False
    # start() opens a new camera when not running: the failed handle must not leak
    assert camera.released is True
    assert stream.capture is None


def test_stopped_stream_does_not_raise_when_capture_goes_away(app_module):
    stream = app_module.VideoStream(0)
    stream.capture = None
    stream.running = True
    stream._capture_loop()

    assert stream.running is True  # nothing to clear: stop() owns this state


def test_failed_camera_is_detached_before_release(app_module):
    stream = app_module.VideoStream(0)
    replacement = object()
    releases = []

    class BrokenCamera:
        def read(self):
            raise RuntimeError("camera unplugged")

        def release(self):
            releases.append(self)
            if len(releases) == 1:
                stream.stop()
                stream.capture = replacement
                stream.running = True

    camera = BrokenCamera()
    stream.capture = camera
    stream.running = True
    stream._capture_loop()

    assert releases == [camera]
    assert stream.capture is replacement
    assert stream.running


def test_old_worker_cannot_read_replacement_camera(app_module):
    stream = app_module.VideoStream(0)
    replacement = object()
    stream.capture = replacement
    stream.running = True
    stream._capture_loop(object())
    assert stream.capture is replacement
    assert stream.running


def test_failed_worker_releases_only_its_own_detectors(app_module):
    stream = app_module.VideoStream()
    closed = []
    replacement = object()

    class Detector:
        def close(self):
            closed.append(self)
            if self is face:
                raise RuntimeError("failed to close detector")

    class Camera:
        def read(self):
            raise RuntimeError("disconnected")

        def release(self):
            stream.capture = replacement
            stream.face_detector = replacement
            stream.emotion_detector = replacement
            stream.running = True

    face = Detector()
    emotion = Detector()
    stream.running = True
    stream.capture = Camera()
    stream.face_detector = face
    stream.emotion_detector = emotion
    stream._capture_loop()

    assert closed == [face, emotion]
    assert stream.capture is replacement
    assert stream.face_detector is replacement
    assert stream.emotion_detector is replacement
    assert stream.running


def test_failed_capture_clears_detectors_without_close(app_module):
    stream = app_module.VideoStream()

    class Camera:
        def read(self):
            raise RuntimeError("disconnected")

        def release(self):
            raise RuntimeError("already disconnected")

    stream.running = True
    stream.capture = Camera()
    stream.face_detector = object()
    stream.emotion_detector = object()
    stream._capture_loop()
    assert stream.face_detector is None
    assert stream.emotion_detector is None
    assert stream.capture is None
    assert not stream.running
