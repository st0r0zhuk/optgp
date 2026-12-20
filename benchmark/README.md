# Reproducing the OptGP benchmark

The [figure](cumulative.png) compares [COBRApy 0.32.1’s OptGPSampler](https://github.com/opencobra/cobrapy/blob/0.32.1/src/cobra/sampling/optgp.py)
with [FastOptGPSampler at the measured revision](https://github.com/st0r0zhuk/optgp/tree/38b6b4d4a982cc47f60a3dbe1386e71d56f67df0).
One paired run on 13 CPU cores took 12.158490274 seconds for original
OptGP and 0.432445175 seconds for optimized OptGP. Dividing the full
times before rounding gives a **28.12× speedup**. Results depend on
hardware, system load, model, thinning and worker count.

## Redraw the figure

The [plot script](plot.py) reads the [timings](data/time_by_draw.csv)
and [comparison summary](data/comparison.json). From the repository root,
run the following commands in a Python environment with NumPy and
Matplotlib. Plotting needs no solver.

```bash
python benchmark/plot.py --output cumulative.png
```

The published figure used Matplotlib 3.11.2 on macOS with Avenir Next.
The benchmark environment below also supports plotting with Matplotlib
3.10.8. The font may differ across platforms.

## Run the comparison

The measured system ran Linux on AMD EPYC with Python 3.10.14, GCC 13.3,
COBRApy 0.32.1, NumPy 1.26.4, pandas 2.2.3 and CPLEX 22.2.0.0. The
[runner](run.py) checks the SHA-256 digest of `textbook.xml.gz`, the
95-reaction *E. coli* core model bundled with COBRApy. CPLEX generates
the warmup points before the sampling clock starts.

Use Linux with `fork` multiprocessing, `taskset`, Python development
headers, a C compiler and a C++17 compiler. From the repository root in
a fresh virtual environment, run

```bash
python -m pip install -r benchmark/requirements.txt
bash build_fast_optgp.sh

export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 1-13 python benchmark/run.py --check check-results
taskset -c 1-13 python benchmark/run.py full-results
python benchmark/plot.py full-results --output rerun.png
```

Select 13 available CPU IDs on your machine and a new directory for
each run. The short check requests 100 draws per sampler. The full
comparison requests 20,000. With 13 workers, COBRApy returns 104 and
20,007 rows respectively.

## How to read the lines

- Each sampler starts fresh with seed 42, thinning 100 and the default
  reprojection interval of 1,000,000. The optimized sampler runs first
  with fallback disabled, followed by the original sampler.
- Each line comes from one continuous `sample(20_000)` call. Workers
  timestamp each completed row in shared memory. The runner sorts the
  timestamps to count completed draws across all 13 workers and records
  cumulative wall time every 50 draws. It retains the original row order
  for comparing flux values.
- The first 400 CSV rows cover 50 through 20,000 draws. The last point
  at 20,007 includes the remaining seven draws and the time to return the
  flux table. Both totals include starting and closing the worker pool.
  Compilation, model loading, warmup, validation and file I/O are excluded.
- The runner checks row and reaction labels, every 64-bit flux value,
  warmup points, final centers, retry counts and sample counts. All
  20,007 rows passed COBRApy validation in both runs. It repeats both
  calls without the timing hooks to verify that the same values and
  sampler state are recovered. These verification runs are excluded
  from the plotted times.
