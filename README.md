# OptGP for COBRApy

`FastOptGPSampler` accelerates [COBRApy](https://github.com/opencobra/cobrapy)'s
OptGP flux sampler. Use it with a `cobra.Model` and the familiar `sample()`,
`batch()` and `validate()` methods. The sampler runs directly in Python and
leaves the installed COBRApy package unchanged.

The [C++ kernel](optgp_kernel.cpp) advances each chain, skipping variables
fixed at zero. A [C helper](optgp_draws.c) draws warmup indices and step
lengths in NumPy's original order. Workers write to separate slices of
shared memory. COBRApy handles warmup, retries, reprojection and validation.

## Original vs. optimized OptGP

On COBRApy’s 95-reaction *E. coli* core model, sampling took **12.158 s**
with original OptGP and **0.432 s** with optimized OptGP, a **28.12× speedup**
in one paired run on 13 CPU cores. All **1,900,665 flux values** matched
bit for bit.

![Cumulative sampling time on 13 cores. Original OptGP took 12.158 seconds and optimized OptGP took 0.432 seconds.](benchmark/cumulative.png)

Both samplers used 13 workers, seed 42 and thinning 100. They rounded the
20,000 requested draws up to 20,007 so each worker returned 1,539 rows.
Times include worker startup and result assembly and exclude model setup
and warmup. [Reproduce the benchmark](benchmark/README.md) or
[download the timings](benchmark/data/time_by_draw.csv).

From the repository root on Linux with at least 13 available CPUs, GNU
Make, CPython 3.10–3.12 with venv and development headers, Bash, and C
and C++17 compilers, run

```bash
make benchmark
```

This installs the [locked benchmark dependencies](benchmark/requirements.txt)
in a temporary environment, builds both libraries, runs the checks and
full comparison, and redraws the plot. Each run writes a new directory
under `benchmark/results/`. The command verifies the published warmup,
center and flux hashes. Elapsed times will vary.

## Build and test

Use Linux with CPython 3.10–3.12, Bash, Python development headers, a C
compiler and a C++17 compiler. Build on the CPU you will use for sampling.
The [requirements](requirements.txt) include COBRApy 0.32.1, NumPy 1.26.4
and the GLPK solver bindings used by the tests and example. Both
requirements files pin direct and transitive dependencies and include
SHA-256 hashes for the accepted wheels. CPLEX is only needed for the
benchmark.

```bash
git clone https://github.com/st0r0zhuk/optgp.git
cd optgp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash build_fast_optgp.sh
python -m unittest discover -s tests -v
```

The tests compare seeded samples, column order, sampler centers and
validation codes with COBRApy. They cover one, two and nine workers,
forced retries and reprojection, random draw order, fallback behavior,
invalid inputs, forked processes and overlapping calls from threads.

## Sample a model

Run this example from the repository root. It uses the *E. coli* core
model bundled with COBRApy.

```python
from cobra.io import load_model
from fast_optgp import FastOptGPSampler

model = load_model("textbook")
model.solver = "glpk"
sampler = FastOptGPSampler(model, processes=1, thinning=100, seed=42)
sampler.allow_fallback = False

fluxes = sampler.sample(200)
print(sampler.backend_info["backend"], fluxes.shape)
print("Valid rows", (sampler.validate(fluxes) == "v").sum())
```

Expected output is `fast (200, 95)` and `Valid rows 200`. The
[example regression test](tests/test_fast_optgp.py) compares all 19,000
flux values with the standard sampler for the same seed. To use your own
model, replace `load_model("textbook")` with `cobra.io.read_sbml_model(path)`
after importing `cobra`.

## When the accelerated sampler runs

- The native code requires the pinned COBRApy and NumPy versions, NumPy's
  MT19937 generator and the `fork` multiprocessing start method.
- Variable bounds must be finite. Equalities are supported. Extra
  inequalities or variables fixed at nonzero values prevent acceleration.
- By default, if the fast path is unavailable during setup, the sampler
  calls standard COBRApy. Check `sampler.backend_info["fallback_reason"]`
  for the cause. The example disables fallback so setup errors surface
  immediately. Errors after sampling starts always propagate.
- With multiple workers, COBRApy rounds the sample count up to a multiple
  of the worker count. Keep the same warmup, seed, worker count, thinning
  and batch sizes when comparing runs.

## Sampling safely

- Use positive integers for the sample count, `thinning` and `nproj`.
  You can omit `nproj` to use COBRApy's default. Invalid values raise
  `ValueError` at sampling time, before any draws or changes to the center.
- Use `processes` for parallel sampling. Each forked caller gets its own
  output buffer, shared only with its workers.
- If a call to `FastOptGPSampler` or `CompiledOptGPSampler` is already
  running in the same process, a second call raises `RuntimeError`, even
  on a different instance. COBRApy and NumPy use process-wide state.
  Avoid running standard COBRApy sampling or using the global `np.random`
  stream from another thread during sampling.
- `sampler.retries` counts each retry once across batches. COBRApy 0.32.1
  can count earlier retries again in parallel runs, so its reported total
  can be higher even when the samples and centers match exactly.

## License and attribution

This project adapts [COBRApy’s OptGPSampler](https://github.com/opencobra/cobrapy/blob/0.32.1/src/cobra/sampling/optgp.py)
by the COBRApy core development team and contributors. You may choose
**LGPL version 2 or later** or **GPL version 2 or later**, following
COBRApy’s licensing terms. See [LICENSE](LICENSE) and
[attribution and third-party notices](NOTICE.md).

For the sampling algorithm, see Megchelenbrink, Huynen and Marchiori (2014),
[optGpSampler](https://doi.org/10.1371/journal.pone.0086587).
