import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_c(tmp_path):
    """Compile a header with the harness and return a function X -> margins."""
    if shutil.which("cc") is None:
        pytest.skip("no C compiler")

    def run(header_text: str, X) -> np.ndarray:
        (tmp_path / "lwxgb_model.h").write_text(header_text)
        exe = tmp_path / "harness"
        subprocess.run(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path),
                        str(ROOT / "tests" / "harness.c"), "-o", str(exe)], check=True)
        lines = "\n".join(" ".join("nan" if np.isnan(v) else repr(float(v)) for v in row) for row in X)
        out = subprocess.run([str(exe)], input=lines, capture_output=True, text=True, check=True).stdout
        return np.array([float(v) for v in out.split()])

    return run
