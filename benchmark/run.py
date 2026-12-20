"""Compare total elapsed time for original and optimized OptGP on 13 workers."""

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
REQUESTED, PAIRS = 500_000, 4
TIMING = "sampler initialization through result return"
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


def checkpoints_before_return(requested, rows):
    """Reserve the last draw for the elapsed time including result assembly."""
    return np.arange(INTERVAL, min(requested + 1, rows), INTERVAL)


def elapsed_trace(elapsed_ns, requested, total_ns):
    """Pool completion times, leaving the order of the flux rows intact."""
    if (elapsed_ns.shape != (WORKERS, (requested + WORKERS - 1) // WORKERS)
            or elapsed_ns.min() <= 0 or elapsed_ns.max() >= total_ns
            or np.any(np.diff(elapsed_ns, axis=1) <= 0)):
        raise ValueError("Missing or unordered completion times")
    draws = checkpoints_before_return(requested, elapsed_ns.size)
    checkpoints = np.sort(elapsed_ns.ravel())[draws - 1]
    # The final point includes worker shutdown and returning the flux table.
    return np.append(checkpoints, total_ns)


def measure(model, requested, optimized, observe):
    global timestamps
    per_worker = (requested + WORKERS - 1) // WORKERS
    rows = WORKERS * per_worker
    random.seed(SEED)
    np.random.seed(SEED)
    cls = fast_optgp.FastOptGPSampler if optimized else optgp.OptGPSampler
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
        sampler = cls(model, processes=WORKERS, thinning=THINNING, seed=SEED)
        if optimized:
            sampler.allow_fallback = False
        ready = perf_counter_ns()
        frame = sampler.sample(requested)
        values = frame.values.reshape(rows, 95)
        finish = perf_counter_ns()

    if optimized:
        info = sampler.backend_info
        if info["backend"] != "fast" or info["fast_batches"] != 1 or info["fallback_batches"]:
            raise RuntimeError(f"Expected a single accelerated call, got {info}")
    checkpoints = None
    if observe:
        if timestamps.min() <= ready:
            raise ValueError("Draw recorded before sampler initialization finished")
        checkpoints = elapsed_trace(timestamps - start, requested, finish - start)

    if (frame.shape != (rows, 95) or values.dtype != np.float64 or sampler.n_samples != rows
            or list(frame.columns) != [r.id for r in model.reactions]
            or not np.array_equal(frame.index, np.arange(rows))):
        raise ValueError("Unexpected samples or labels")
    # Limit temporary allocations when validating half a million rows.
    for i in range(0, rows, 10_000):
        part = frame.iloc[i:i + 10_000]
        if not np.isfinite(part.values).all() or not (sampler.validate(part) == "v").all():
            raise ValueError(f"Invalid samples in block starting at row {i}")
    values = np.ascontiguousarray(values)
    state = dict(valid=rows, retries=int(sampler.retries), nproj=int(sampler.nproj),
                 warmup_sha256=digest(sampler.warmup), center_sha256=digest(sampler.center),
                 flux_sha256=digest(values))
    print(cls.__name__, "recording" if observe else "verification", rows, "valid rows",
          f"{(finish-start)/1e9:.6f} s", flush=True)
    return values, state, checkpoints


def run(output, requested):
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if mp.get_start_method() != "fork" or (cpus is not None and len(cpus) != WORKERS):
        raise RuntimeError("Use fork and 13 available CPUs, e.g. taskset -c 1-13 on Linux")
    path = files("cobra.data") / "textbook.xml.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("The bundled model differs from the reference file")
    model = cobra.io.read_sbml_model(str(path))
    model.solver = "cplex"
    if model.id != "e_coli_core" or len(model.reactions) != 95:
        raise ValueError("Expected the 95-reaction E. coli core model")

    output.mkdir(parents=True, exist_ok=False)
    reference = None
    traces = {"original": [], "optimized": []}
    # Alternate which sampler runs first. The last pair verifies the output
    # without any clock hooks and is excluded from all elapsed-time medians.
    for pair in range(PAIRS + 1):
        observe = pair < PAIRS
        for optimized in ((False, True) if pair % 2 == 0 else (True, False)):
            values, state, trace = measure(model, requested, optimized, observe)
            if reference is None:
                reference, reference_state = values, state
            elif state != reference_state or not np.array_equal(
                    reference.view(np.uint64), values.view(np.uint64)):
                raise ValueError(f"Fluxes or sampler state differ in pair {pair + 1}")
            if observe:
                traces["optimized" if optimized else "original"].append(trace)
            del values
    write_results(output, requested, cpus, reference_state, traces)


def write_results(output, requested, cpus, state, traces):
    """Write pointwise medians, including the median total at the last draw."""
    rows = state["valid"]
    draws = np.append(checkpoints_before_return(requested, rows), rows)
    times = np.asarray([traces["original"], traces["optimized"]])
    if times.shape != (2, PAIRS, len(draws)) or np.any(np.diff(times, axis=2) <= 0):
        raise ValueError("Expected complete, increasing traces for all paired runs")
    original, optimized = np.median(times, axis=1) / 1e9
    with (output / "time_by_draw.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draw", "original_elapsed_s", "optimized_elapsed_s"])
        writer.writerows(zip(draws, original, optimized))
    report = dict(model="e_coli_core", model_sha256=MODEL_SHA256, reactions=95,
                  requested=requested, draws=rows, seed=SEED, thinning=THINNING,
                  workers=WORKERS, affinity=cpus, interval=INTERVAL, python=platform.python_version(),
                  system=platform.system(), arch=platform.machine(), start_method="fork",
                  packages={k: version(k) for k in ("cobra", "numpy", "pandas", "cplex",
                                                   "scipy", "optlang")},
                  timing=TIMING, pairs=PAIRS, statistic="median",
                  original_runs_s=(times[0, :, -1] / 1e9).tolist(),
                  optimized_runs_s=(times[1, :, -1] / 1e9).tolist(),
                  original_s=original[-1], optimized_s=optimized[-1],
                  speedup=original[-1]/optimized[-1],
                  fluxes=rows*95, mismatches=0, exact=True, verified_without_hooks=True,
                  **state)
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "comparison.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the results")
    parser.add_argument("--check", action="store_true", help="Request 100 draws per sampler")
    args = parser.parse_args()
    mp.set_start_method("fork")
    run(args.output, 100 if args.check else REQUESTED)
