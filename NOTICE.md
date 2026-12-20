# Attribution and third-party notices

## OptGP and COBRApy

This project adapts the OptGP implementation in [COBRApy 0.32.1](https://github.com/opencobra/cobrapy/tree/0.32.1)
by the COBRApy core development team and contributors. It follows
[COBRApy’s license choice](https://github.com/opencobra/cobrapy/blob/0.32.1/setup.cfg)
of LGPL version 2 or later or GPL version 2 or later. See [LICENSE](LICENSE).

The standalone version published on 20 December 2026 includes the
following adaptations.

- [fast_optgp.py](fast_optgp.py) and [compiled_optgp.py](compiled_optgp.py)
  adapt worker dispatch, chain updates and output collection from
  [cobra/sampling/optgp.py](https://github.com/opencobra/cobrapy/blob/0.32.1/src/cobra/sampling/optgp.py).
  The optimized implementation packs variables, reuses buffers and
  collects worker results in shared memory.
- [optgp_kernel.cpp](optgp_kernel.cpp) implements the variable-bound
  step from [cobra/sampling/core.py](https://github.com/opencobra/cobrapy/blob/0.32.1/src/cobra/sampling/core.py)
  and the running center update in C++. COBRApy handles exceptional
  steps, reprojection and validation.

The original algorithm is described by Megchelenbrink, Huynen and
Marchiori (2014), [optGpSampler](https://doi.org/10.1371/journal.pone.0086587).
For COBRApy, see Ebrahim, Lerman, Palsson and Hyduke (2013),
[COBRApy: COnstraints-Based Reconstruction and Analysis for Python](https://doi.org/10.1186/1752-0509-7-74).

## Dependencies

[optgp_draws.c](optgp_draws.c) calls NumPy’s random distribution functions.
The [build script](build_fast_optgp.sh) links NumPy’s static libraries
into the local draw helper. The [NumPy copyright and BSD notice](LICENSES/NumPy-BSD-3-Clause.txt)
comes from the NumPy 1.26.4 distribution. This repository distributes source
code and benchmark results. It does not include compiled libraries.

The benchmark reads the *E. coli* core model from the installed COBRApy
package and uses IBM ILOG CPLEX for warmup. CPLEX is an optional,
separately licensed benchmark dependency. The sampler tests use GLPK.
