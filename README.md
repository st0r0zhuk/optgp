# OptGP for COBRApy

`FastOptGPSampler` accelerates metabolic flux sampling with [COBRApy](https://github.com/opencobra/cobrapy).
It supports the same `sample()`, `batch()` and `validate()` methods as `OptGPSampler`.

## Benchmark

For 500,000 requested samples on the *E. coli* core model, median total elapsed
time fell from **112.69 s** with COBRApy 0.32.1’s OptGP to **4.98 s** with
`FastOptGPSampler`, a **22.62× speedup**. All **47,500,570 flux values**
matched bit for bit.

![Median total elapsed time for original and optimized OptGP with 13 workers](benchmark/cumulative.png)

The benchmark used four paired runs on Apple silicon with 13 workers, seed 42
and thinning 100. Both samplers returned 500,006 samples to give each worker
an equal share. Timing starts at sampler initialization and includes warmup,
worker startup, sampling and return of the flux table.

Run `make benchmark` on Linux or macOS with Apple silicon to reproduce the comparison.
Only the benchmark installs CPLEX Community Edition.

[Benchmark details](benchmark/README.md) · [Timings (CSV)](benchmark/data/time_by_draw.csv) · [Results (JSON)](benchmark/data/comparison.json)

## Quick start

Use Linux with `fork`, CPython 3.10–3.12 with `venv` and development headers,
Bash, a C compiler and a C++17 compiler. Build on the machine where you’ll sample.

```bash
git clone https://github.com/st0r0zhuk/optgp.git
cd optgp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash build_fast_optgp.sh
```

Run this GLPK example from the repository root.

```python
from cobra.io import load_model
from fast_optgp import FastOptGPSampler

model = load_model("textbook")
model.solver = "glpk"
sampler = FastOptGPSampler(model, processes=2, thinning=100, seed=42)
sampler.allow_fallback = False  # Raise an error if acceleration is unavailable.

fluxes = sampler.sample(200)
print(fluxes.shape)  # (200, 95)
assert (sampler.validate(fluxes) == "v").all()
```

- Acceleration requires finite variable bounds, no extra inequality constraints
  and no variables fixed at nonzero values. By default, unsupported models
  fall back to COBRApy. Check `sampler.backend_info["fallback_reason"]` for details.
- Use `processes` for parallel sampling. Overlapping calls in the same process
  raise `RuntimeError`.

[License](LICENSE) · [Attribution and citations](NOTICE.md)
