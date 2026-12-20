"""Reproduce the published 13-worker benchmark in a fresh Python environment."""

from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "comparison.json"


def select_cpus(allowed, preferred):
    """Reuse the recorded CPU IDs when possible, respecting the caller's mask."""
    if len(allowed) < len(preferred):
        raise SystemExit(f"Need {len(preferred)} available CPUs, found {len(allowed)}.")
    return preferred if set(preferred) <= allowed else sorted(allowed)[:len(preferred)]


def configure_cpus(reference):
    """Pin Linux to the allowed CPUs. Apple silicon leaves placement to macOS."""
    if sys.platform.startswith("linux"):
        preferred = reference.get("affinity") or list(range(1, reference["workers"] + 1))
        cpus = select_cpus(os.sched_getaffinity(0), preferred)
        os.sched_setaffinity(0, cpus)
        print("Selected CPUs:", cpus, flush=True)
    elif sys.platform == "darwin" and platform.machine() == "arm64":
        print(f"Using {reference['workers']} workers on macOS without CPU affinity.", flush=True)
    else:
        raise SystemExit("Use Linux or macOS with an arm64 Python on Apple silicon.")


def verify(result, reference):
    """Verify the timing protocol and trajectory, independent of hardware and runtime."""
    keys = ("model_sha256", "requested", "draws", "reactions", "fluxes", "valid",
            "workers", "seed", "thinning", "nproj", "retries", "interval",
            "pairs", "timing", "statistic", "mismatches", "exact",
            "verified_without_hooks", "warmup_sha256", "center_sha256", "flux_sha256")
    changed = [key for key in keys if key not in result or result[key] != reference[key]]
    if changed:
        raise SystemExit("The local comparison passed, but the published result differs in "
                         + ", ".join(changed) + ". Results retained for inspection.")


def main():
    ref = json.loads(REFERENCE.read_text())
    configure_cpus(ref)
    if sys.implementation.name != "cpython" or not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise SystemExit("Use CPython 3.10–3.12, e.g. make benchmark PYTHON=python3.10")
    if not (Path(sysconfig.get_path("include")) / "Python.h").exists():
        raise SystemExit("Install the development headers for your Python interpreter.")
    if not find_spec("venv") or not (find_spec("ensurepip") or find_spec("pip")):
        raise SystemExit("Install Python's venv and pip support before running make benchmark.")
    for tool in ("bash", os.getenv("CC", "cc"), os.getenv("CXX", "c++")):
        if not shutil.which(tool):
            raise SystemExit(f"Missing build tool: {tool}")
    env = dict(os.environ, PYTHONHASHSEED="42", PYTHONNOUSERSITE="1", MPLBACKEND="Agg",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    def call(*args):
        subprocess.run(args, cwd=HERE.parent, env=env, check=True)

    # A new venv prevents preinstalled packages from bypassing pip's hash checks.
    with tempfile.TemporaryDirectory(prefix="optgp-") as tmp:
        python = str(Path(tmp) / "bin" / "python")
        env["PYTHON"] = python
        if find_spec("ensurepip"):
            call(sys.executable, "-m", "venv", tmp)
            pip = [python, "-m", "pip"]
        else:
            # Some Linux distributions provide pip separately from venv.
            call(sys.executable, "-m", "venv", "--without-pip", tmp)
            pip = [sys.executable, "-m", "pip", "--python", python]
        call(*pip, "install", "-q", "--require-hashes", "-r", HERE / "requirements.txt")
        call(*pip, "check")
        call("bash", "build_fast_optgp.sh")
        call(python, HERE / "run.py", "--check", Path(tmp) / "check")

        runs = HERE / "results"
        runs.mkdir(exist_ok=True)
        prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        out = Path(tempfile.mkdtemp(dir=runs, prefix=prefix))
        print(f"Results: {out}", flush=True)
        call(python, HERE / "run.py", out / "data")
        call(python, HERE / "plot.py", out / "data", "--output", out / "cumulative.png")
        result = json.loads((out / "data" / "comparison.json").read_text())
        verify(result, ref)
        print(f"Matched {result['fluxes']:,} fluxes and the published hashes across "
              f"{result['pairs']} pairs. Speedup: {result['speedup']:.2f}×. "
              f"Plot: {out / 'cumulative.png'}")


if __name__ == "__main__":
    main()
