#!/usr/bin/env bash
# Build beside the sampler using the active Python environment.
set -euo pipefail
cd "$(dirname "$0")"
"${PYTHON:-python}" - <<'PY'
import ctypes
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import numpy as np

if np.__version__ != "1.26.4":
    raise SystemExit("Install NumPy 1.26.4 from requirements.txt first")
include = Path(np.get_include())
lib = Path(np.__file__).parent / "random/lib/libnpyrandom.a"
flags = ["-O3", "-march=native", "-fPIC", "-shared", "-ffp-contract=off", "-fno-fast-math"]
with tempfile.TemporaryDirectory(dir=".") as scratch:
    draws = Path(scratch) / "optgp_draws.so"
    kernel = Path(scratch) / "optgp_kernel.so"
    subprocess.run([os.environ.get("CC", "cc"), *flags, "-I" + sysconfig.get_path("include"),
                    "-I" + str(include), "optgp_draws.c", lib,
                    include.parent / "lib/libnpymath.a", "-lm", "-o", draws], check=True)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", *flags,
                    "optgp_kernel.cpp", "-o", kernel], check=True)
    # Report missing symbols before publishing either library.
    ctypes.CDLL(str(draws.resolve())).draw_pairs
    ctypes.CDLL(str(kernel.resolve())).advance
    for file in (draws, kernel):
        file.replace(file.name)
PY
