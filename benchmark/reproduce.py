"""Reproduce the published 13-CPU benchmark from a fresh Python environment."""

from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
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


def verify(result, reference):
    """Check that the new pair reproduces the saved trajectory, independently of time."""
    keys = ("model_sha256", "requested", "draws", "reactions", "fluxes", "valid",
            "workers", "seed", "thinning", "nproj", "retries", "mismatches", "exact",
            "verified_without_hooks", "warmup_sha256", "center_sha256", "flux_sha256")
    changed = [key for key in keys if result[key] != reference[key]]
    if changed:
        raise SystemExit("Local pair passed, but the published result differs in "
                         + ", ".join(changed) + ". Results retained for inspection.")


def main():
    if not sys.platform.startswith("linux"):
        raise SystemExit("The 13-CPU benchmark requires Linux. See benchmark/README.md.")
    if sys.implementation.name != "cpython" or not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise SystemExit("Use CPython 3.10–3.12, e.g. make benchmark PYTHON=python3.10")
    if not (Path(sysconfig.get_path("include")) / "Python.h").exists():
        raise SystemExit("Install the development headers for your Python interpreter.")
    if not find_spec("venv") or not (find_spec("ensurepip") or find_spec("pip")):
        raise SystemExit("Install Python's venv and pip support before running make benchmark.")
    for tool in ("bash", os.getenv("CC", "cc"), os.getenv("CXX", "c++")):
        if not shutil.which(tool):
            raise SystemExit(f"Missing build tool: {tool}")
    ref = json.loads(REFERENCE.read_text())
    cpus = select_cpus(os.sched_getaffinity(0), ref["affinity"])
    os.sched_setaffinity(0, cpus)
    print("Selected CPUs:", cpus, flush=True)
    env = dict(os.environ, PYTHONHASHSEED="42", PYTHONNOUSERSITE="1", MPLBACKEND="Agg",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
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
        print(f"Matched {result['fluxes']:,} fluxes and the published hashes. "
              f"Speedup: {result['speedup']:.2f}×. Plot: {out / 'cumulative.png'}")


if __name__ == "__main__":
    main()
