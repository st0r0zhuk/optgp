"""Time two continuous OptGP runs on 13 CPUs and verify their outputs."""

import argparse
from contextlib import nullcontext
import csv
import gc
import hashlib
from importlib.metadata import version
from importlib.resources import files
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import cobra
from cobra.sampling import optgp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fast_optgp

MODEL_SHA256 = "c674befd7a8199f037fd851c4f8ea8502730d0328ef51b1c46946f19fb44f72a"
SEED, WORKERS, THINNING, INTERVAL = 42, 13, 100, 50
original_worker = optgp._sample_chain
fast_worker = fast_optgp._worker


class TimedRows(np.ndarray):
    """Timestamp an output row immediately after a worker writes it."""

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        worker_times[key[0]] = perf_counter_ns()


def clock_original(args):
    global worker_times
    n, index = args
    worker_times = timestamps[index]
    # Give only this worker's OptGP module a view of NumPy that timestamps
    # the output allocation. All step arithmetic uses the installed NumPy.
    def zeros(shape, *args, **kwargs):
        if shape != (n, len(optgp.sampler.center)):
            raise ValueError("Unexpected COBRApy worker allocation")
        return np.zeros(shape, *args, **kwargs).view(TimedRows)

    namespace = SimpleNamespace(**vars(np))
    namespace.zeros = zeros
    with patch.object(optgp, "np", namespace):
        retries, samples = original_worker(args)
    return retries, np.asarray(samples)


def clock_optimized(args):
    global worker_times
    worker_times = timestamps[args[1]]
    s = optgp.sampler
    s._chain_buffer = s._chain_buffer.view(TimedRows)
    return fast_worker(args)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def measure(model, requested, optimized, observe):
    global timestamps
    per_worker = (requested + WORKERS - 1) // WORKERS
    rows = WORKERS * per_worker
    random.seed(SEED)
    np.random.seed(SEED)
    cls = fast_optgp.FastOptGPSampler if optimized else optgp.OptGPSampler
    sampler = cls(model, processes=WORKERS, thinning=THINNING, seed=SEED)
    if optimized:
        sampler.allow_fallback = False

    hook = nullcontext()
    if observe:
        # Forked workers write distinct rows. No locks or messages between steps.
        memory = mp.RawArray("q", rows)
        timestamps = np.frombuffer(memory, dtype=np.int64).reshape(WORKERS, per_worker)
        hook = (patch.object(fast_optgp, "_worker", clock_optimized) if optimized else
                patch.object(optgp, "_sample_chain", clock_original))
    gc.collect()
    with hook:
        start = perf_counter_ns()
        frame = sampler.sample(requested)
        finish = perf_counter_ns()

    if optimized:
        info = sampler.backend_info
        if info["backend"] != "fast" or info["fast_batches"] != 1 or info["fallback_batches"]:
            raise RuntimeError(f"Expected a single accelerated call, got {info}")
    checkpoints = {}
    if observe:
        if (timestamps.min() <= start or timestamps.max() >= finish
                or np.any(np.diff(timestamps, axis=1) <= 0)):
            raise ValueError("Missing or unordered completion times")
        # Only sort times. Flux comparisons retain the sampler's original row order.
        elapsed = np.sort(timestamps.ravel()) - start
        checkpoints = {i: int(elapsed[i-1]) for i in range(INTERVAL, requested+1, INTERVAL)}
        checkpoints[rows] = finish - start

    values = np.ascontiguousarray(frame.to_numpy())
    if (values.shape != (rows, 95) or values.dtype != np.float64
            or not np.isfinite(values).all() or sampler.n_samples != rows
            or list(frame.columns) != [r.id for r in model.reactions]
            or not np.array_equal(frame.index, np.arange(rows))):
        raise ValueError("Unexpected samples or labels")
    valid = int(np.count_nonzero(sampler.validate(frame) == "v"))
    if valid != rows:
        raise ValueError(f"Only {valid}/{rows} samples passed validation")
    state = dict(valid=valid, retries=int(sampler.retries), nproj=int(sampler.nproj),
                 warmup_sha256=digest(sampler.warmup), center_sha256=digest(sampler.center),
                 flux_sha256=digest(values))
    print(cls.__name__, "recording" if observe else "verification", valid, "valid rows",
          f"{(finish-start)/1e9:.6f} s", flush=True)
    return values, state, checkpoints


def run(output, requested):
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != WORKERS or mp.get_start_method() != "fork":
        raise RuntimeError("Run with fork and exactly 13 CPUs, e.g. taskset -c 1-13")
    path = files("cobra.data") / "textbook.xml.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("The bundled model differs from the reference file")
    model = cobra.io.read_sbml_model(str(path))
    model.solver = "cplex"
    if model.id != "e_coli_core" or len(model.reactions) != 95:
        raise ValueError("Expected the 95-reaction E. coli core model")

    output.mkdir(parents=True, exist_ok=False)
    y, fast_state, ty = measure(model, requested, optimized=True, observe=True)
    x, state, tx = measure(model, requested, optimized=False, observe=True)
    mismatches = int(np.count_nonzero(x.view(np.uint64) != y.view(np.uint64)))
    if mismatches or state != fast_state or tx.keys() != ty.keys():
        raise ValueError(f"{mismatches} bitwise mismatches or unequal sampler state")
    # Repeat without any clock hooks to confirm the observer preserves the trajectory.
    for optimized in (False, True):
        raw, verification, _ = measure(model, requested, optimized, observe=False)
        if verification != state or not np.array_equal(raw.view(np.uint64), x.view(np.uint64)):
            raise ValueError("Uninstrumented sampling differs from the timed run")

    with (output / "time_by_draw.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draw", "original_elapsed_s", "optimized_elapsed_s",
                         "original_increment_s", "optimized_increment_s"])
        last_x = last_y = 0
        for draw in tx:
            times = tx[draw], ty[draw], tx[draw]-last_x, ty[draw]-last_y
            writer.writerow([draw, *(f"{v/1e9:.9f}" for v in times)])
            last_x, last_y = tx[draw], ty[draw]
    report = dict(model=model.id, model_sha256=MODEL_SHA256, reactions=len(model.reactions),
                  requested=requested, draws=len(x), seed=SEED, thinning=THINNING,
                  workers=WORKERS, affinity=cpus, interval=INTERVAL, python=platform.python_version(),
                  packages={k: version(k) for k in ("cobra", "numpy", "pandas", "cplex",
                                                   "scipy", "optlang")},
                  original_s=last_x/1e9, optimized_s=last_y/1e9, speedup=last_x/last_y,
                  fluxes=x.size, mismatches=mismatches, exact=True, verified_without_hooks=True,
                  **state)
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "comparison.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the results")
    parser.add_argument("--check", action="store_true", help="Request 100 draws per sampler")
    args = parser.parse_args()
    run(args.output, 100 if args.check else 20_000)
