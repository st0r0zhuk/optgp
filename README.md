# OptGP for COBRApy

`FastOptGPSampler` accelerates metabolic flux sampling with [COBRApy](https://github.com/opencobra/cobrapy).
It supports the same `sample()`, `batch()` and `validate()` methods as `OptGPSampler`.

## Benchmark

In one 13-core run on the 95-reaction *E. coli* core model, `FastOptGPSampler`
took **0.432 s** versus **12.158 s** for COBRApy 0.32.1’s OptGP, a **28.12× speedup**.
All **1,900,665 flux values** matched bit for bit.

![Cumulative sampling time for original and optimized OptGP on 13 cores](benchmark/cumulative.png)

Both samplers used seed 42 and thinning 100. Each returned 20,007 samples
for 20,000 requested, split evenly across 13 workers. Timing includes worker
startup and result assembly. Model setup and warmup are excluded.

On Linux with GNU Make and at least 13 available CPUs, run `make benchmark`
from the repository root. Only the benchmark installs CPLEX Community Edition.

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
