# Reproducing the OptGP benchmark

For 500,000 requested samples, median total elapsed time was **112.69 s**
for [COBRApy 0.32.1’s OptGPSampler](https://github.com/opencobra/cobrapy/blob/0.32.1/src/cobra/sampling/optgp.py)
and **4.98 s** for [FastOptGPSampler](https://github.com/st0r0zhuk/optgp/blob/c820ecd9e7636c04f3d93028638fb9d0053254e5/fast_optgp.py).
The ratio of the unrounded medians gives a **22.62× speedup**.

[Figure](cumulative.png) · [Total elapsed times (CSV)](data/time_by_draw.csv) · [Run totals and hashes (JSON)](data/comparison.json)

## Run the benchmark

Use Linux with 13 available logical CPUs or macOS with native arm64 Python
on Apple silicon. Install GNU Make, Bash, CPython 3.10–3.12 with `venv`,
pip and development headers, a C compiler and a C++17 compiler. From the
repository root, run

```bash
make benchmark
```

To select an interpreter, use `make benchmark PYTHON=python3.12`.
The [launcher](reproduce.py) builds a fresh environment from the
[locked dependencies](requirements.txt), compiles the native libraries,
runs a 100-draw check and then runs the full comparison. It writes the
CSV, JSON and PNG to a new directory under `benchmark/results/`. A mismatch
with the published settings or numerical hashes fails the check and keeps
the files for inspection. Elapsed times depend on the machine and its load.

To redraw the published figure with NumPy and Matplotlib, run

```bash
python benchmark/plot.py --output cumulative.png
```

## Measurement

- The [runner](run.py) uses the 95-reaction *E. coli* core model bundled
  with COBRApy, CPLEX 22.2.0.0, seed 42, thinning 100 and 13 workers.
  COBRApy rounds up to 38,462 draws per worker, or 500,006 draws in total.
- The reference runs used macOS on Apple silicon, CPython 3.12.14 and
  `fork`. macOS scheduled the workers without CPU pinning. On Linux the
  launcher selects CPU IDs 1–13 if available or the first 13 allowed CPUs.
- Each run starts a fresh sampler with fallback disabled for the optimized
  implementation. The clock starts immediately before sampler construction
  and stops when the flux table is returned. Total elapsed time includes
  warmup, worker startup and shutdown, sampling and result assembly. It
  excludes compilation, model loading, validation and file I/O.
- Four pairs alternate which sampler runs first. Workers timestamp each
  completed draw in shared memory. The plot shows the median elapsed time
  for each sampler at every 50th draw across workers. The last point includes
  the six remaining draws and return of the full table.
- The runner keeps fluxes in their original order and compares every run
  with the first original OptGP run. All 47,500,570 flux values matched bit
  for bit. All rows passed validation, and warmup points, final centers and
  retry counts matched. A fifth pair verifies the same results without
  per-draw timestamps and is excluded from the medians.
