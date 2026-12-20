# SPDX-License-Identifier: LGPL-2.0-or-later OR GPL-2.0-or-later
# Adapted from COBRApy 0.32.1 by the OptGP contributors, 2026-12-20. See NOTICE.md.
"""Compiled OptGP sampler for COBRApy on Linux.

Run build_fast_optgp.sh beside the sources first, then use
CompiledOptGPSampler in place of cobra.sampling.OptGPSampler. No global
monkey-patch or change to the installed package. Pinned to COBRApy 0.32.1.
Only finite, variable-bound models without extra inequalities are supported.
"""
import ctypes
import math
import multiprocessing as mp
from pathlib import Path
import types
import numpy as np
import cobra
from cobra.sampling import optgp


def _library():
    dll = ctypes.CDLL(str(Path(__file__).with_name('optgp_kernel.so')))
    fp = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    ip = np.ctypeslib.ndpointer(np.int32, flags=('C_CONTIGUOUS', 'ALIGNED'))
    dll.advance.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_double,
                            ctypes.c_double, fp, fp, fp, fp, fp, ip, fp, fp, fp, fp]
    dll.advance.restype = ctypes.c_int
    return dll


def _layout(s):
    if cobra.__version__ != '0.32.1' or mp.get_start_method() != 'fork':
        raise RuntimeError('Tested with COBRApy 0.32.1 and fork multiprocessing only')
    p = s.problem
    if p.bounds.shape[0] or not np.isfinite(p.variable_bounds).all():
        raise ValueError('This kernel requires finite box constraints and equalities')
    keep = ~np.asarray(p.variable_fixed, dtype=bool)
    if keep.ndim != 1 or not keep.any() or s.warmup.shape != (s.n_warmup, len(keep)):
        raise ValueError('Unexpected constraints or warmup dimensions')
    if (np.any(p.variable_bounds[:, ~keep] != 0) or np.any(s.warmup[:, ~keep] != 0)
            or np.any(s.center[~keep] != 0)):
        raise ValueError('Only exact fixed zeros may be compressed')
    if not np.isfinite(s.warmup).all() or not np.isfinite(s.center).all():
        raise ValueError('Nonfinite warmup point or center')
    bank = np.ascontiguousarray(s.warmup[:, keep], dtype=np.float64)
    lo, hi = np.ascontiguousarray(p.variable_bounds[:, keep], dtype=np.float64)
    return keep, (bank, lo, hi, lo * (1.-s.bounds_tol), hi * (1.-s.bounds_tol))


def _draw(count, size):
    # Preserve the exact order of the legacy NumPy stream used by COBRApy.
    row = np.empty(count, dtype=np.int32)
    u = np.empty(count)
    ri, rf = np.random.randint, np.random.random
    for i in range(count):
        row[i] = ri(size)
        u[i] = rf()
    return row, u


def _worker(args):
    n, worker_id = args
    s = optgp.sampler
    keep, inputs = s._kernel_inputs
    kernel = _library()
    np.random.seed((s._seed + worker_id) % np.iinfo(np.int32).max)
    first = s.warmup[np.random.randint(s.n_warmup)]
    prev = optgp.step(s, s.center, first - s.center, 0.95)
    def pack(v):
        if np.any(v[~keep] != 0):
            raise ValueError('Reprojection changed fixed variables')
        return np.ascontiguousarray(v[keep], dtype=np.float64)
    def expand(v):
        out = np.zeros(len(keep))
        out[keep] = v
        return out
    x, c = pack(prev), pack(s.center)
    trial = np.empty_like(x)
    saved = np.zeros((n, len(keep)), dtype=np.float64)
    offset = int(max(s.n_samples, 1))
    stride = int(s.thinning)
    period = int(s.nproj) // math.gcd(int(s.nproj), stride) if s.problem.homogeneous else 0
    for draw in range(n):
        remaining = stride
        while remaining:
            until = (-offset) % period if period else remaining
            count = min(remaining, until, 32768)
            if count:
                state = np.random.get_state()
                row, u = _draw(count, s.n_warmup)
                done = kernel.advance(len(x), count, offset, s.feasibility_tol, s.bounds_tol,
                                      *inputs, row, u, x, c, trial)
                offset += done
                remaining -= done
                if done == count:
                    continue
                # A numerical retry consumes a variable number of random values.
                # Roll back unused draws, then let the installed code handle it.
                np.random.set_state(state)
                _draw(done, s.n_warmup)
            center = expand(c)
            direction = s.warmup[np.random.randint(s.n_warmup)] - center
            point = optgp.step(s, expand(x), direction)
            if period and offset % period == 0:
                point = s._reproject(point)
                center = s._reproject(center)
            x = pack(point)
            c = pack((offset * center)/(offset + 1) + point/(offset + 1))
            offset += 1
            remaining -= 1
        saved[draw, keep] = x
    return s.retries, saved


def compiled_sample(sampler, n, fluxes=True):
    """Reuse the installed sample() orchestration with a private worker binding."""
    if int(n) != n or n <= 0 or int(sampler.thinning) <= 0:
        raise ValueError('Positive integral sample count and thinning required')
    upstream = optgp.OptGPSampler.sample
    if '_sample_chain' not in upstream.__code__.co_names:
        raise RuntimeError('Unexpected COBRApy sampler implementation')
    fn = types.FunctionType(upstream.__code__, dict(upstream.__globals__, _sample_chain=_worker),
                            upstream.__name__, upstream.__defaults__, upstream.__closure__)
    sampler._kernel_inputs = _layout(sampler)
    try:
        return fn(sampler, int(n), fluxes)
    finally:
        del sampler._kernel_inputs


class CompiledOptGPSampler(optgp.OptGPSampler):
    """COBRApy sampler with a compiled fast path, including .batch() support."""
    def sample(self, n, fluxes=True):
        return compiled_sample(self, n, fluxes)
