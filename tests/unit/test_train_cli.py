"""train.py setup that runs before any training work."""

import logging

import pytest

import train


class _StopAfterSetup(Exception):
    pass


def test_main_creates_a_new_output_dir_before_opening_the_log(tmp_path, monkeypatch):
    output_dir = tmp_path / "runs" / "new-experiment"
    monkeypatch.setattr("sys.argv", ["train.py", "--output-dir", str(output_dir)])

    def stop(_use_gpu):
        raise _StopAfterSetup

    monkeypatch.setattr(train, "setup_gpu", stop)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        with pytest.raises(_StopAfterSetup):
            train.main()
    finally:
        for handler in root.handlers[:]:
            if handler not in before:
                root.removeHandler(handler)
                handler.close()

    assert output_dir.is_dir()


def test_gpu_is_on_by_default_and_can_be_turned_off(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py"])
    assert train.parse_args().gpu is True

    monkeypatch.setattr("sys.argv", ["train.py", "--no-gpu"])
    assert train.parse_args().gpu is False

    monkeypatch.setattr("sys.argv", ["train.py", "--gpu"])
    assert train.parse_args().gpu is True


def test_main_passes_no_gpu_through_to_setup_gpu(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("sys.argv", ["train.py", "--no-gpu", "--output-dir", str(tmp_path / "run")])

    def stop(use_gpu):
        seen.append(use_gpu)
        raise _StopAfterSetup

    monkeypatch.setattr(train, "setup_gpu", stop)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        with pytest.raises(_StopAfterSetup):
            train.main()
    finally:
        for handler in root.handlers[:]:
            if handler not in before:
                root.removeHandler(handler)
                handler.close()
    assert seen == [False]
