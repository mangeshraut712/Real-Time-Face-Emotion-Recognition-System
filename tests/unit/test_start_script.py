"""Exercise the launcher without starting a web server or opening a camera."""

from __future__ import annotations

import os
import shutil

# Runs only the repository launcher with synthetic fixture commands.
import subprocess  # nosec B404
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")


@pytest.mark.skipif(BASH is None, reason="launcher requires Bash")
@pytest.mark.parametrize(
    ("install_status", "build_status", "expected_trace"),
    [
        (9, 0, ["npm install"]),
        (0, 9, ["npm install", "npm run build"]),
        (0, 0, ["npm install", "npm run build", "python run_web.py --no-auto-start"]),
    ],
)
def test_start_script_stops_before_launching_on_frontend_failure(
    tmp_path, install_status, build_status, expected_trace
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    trace = tmp_path / "trace"
    npm = bin_dir / "npm"
    npm.write_text(
        '#!/bin/sh\nprintf "npm %s\\n" "$*" >> "$TRACE"\n'
        'case "$1" in install) exit "$INSTALL_STATUS";; run) exit "$BUILD_STATUS";; esac\n'
    )
    python = bin_dir / "python"
    python.write_text('#!/bin/sh\nprintf "python %s\\n" "$*" >> "$TRACE"\n')
    for executable in (npm, python):
        executable.chmod(0o700)

    assert BASH is not None
    # Executable is resolved absolutely; script and all inputs come from trusted test fixtures.
    result = subprocess.run(  # nosec B603
        [BASH, str(ROOT / "scripts" / "start.sh")],
        cwd=tmp_path,
        env={
            "PATH": str(bin_dir) + os.pathsep + os.defpath,
            "TRACE": str(trace),
            "INSTALL_STATUS": str(install_status),
            "BUILD_STATUS": str(build_status),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert trace.read_text().splitlines() == expected_trace
    assert (result.returncode != 0) == bool(install_status or build_status)
    if install_status:
        assert "Frontend dependency installation failed." in result.stderr
