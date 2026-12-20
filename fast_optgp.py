# SPDX-License-Identifier: LGPL-2.0-or-later OR GPL-2.0-or-later
# Adapted from COBRApy 0.32.1 by the OptGP contributors, 2026-12-20. See NOTICE.md.
"""OptGP backend for the pinned COBRApy/NumPy environment.

Run build_fast_optgp.sh beside the sources first. Initialization,
validation, batch iteration, retries and reprojection come from COBRApy.
Only the within-chain loop, storage and transfer of results are optimized.
"""
import ctypes
from functools import lru_cache
import hashlib
import math
import mmap
import multiprocessing as mp
import os
from pathlib import Path

import cobra
from cobra.sampling import optgp
import numpy as np
import pandas as pd

from compiled_optgp import _guarded_sample, _layout, _library, _sample_with_worker


_CHUNK = 32768


@lru_cache(maxsize=1)
def _native():
    """Resolve both libraries before any worker changes the sampler state."""
    dll = ctypes.CDLL(str(Path(__file__).with_name("optgp_draws.so")))
    draw = dll.draw_pairs
    flags = ("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    draw.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                     np.ctypeslib.ndpointer(np.int32, ndim=1, flags=flags),
                     np.ctypeslib.ndpointer(np.float64, ndim=1, flags=flags)]
    draw.restype = None
    return _library().advance, draw


class _DrawBuffer:
    """Reuse a worker's draw arrays without changing random consumption."""
    def __init__(self, size, capacity):
        if not (0 < size < 2**31 and 0 < capacity <= _CHUNK):
            raise ValueError("Invalid native draw dimensions")
        self.size = size
        self.rows = np.empty(capacity, dtype=np.int32)
        self.u = np.empty(capacity, dtype=np.float64)
        self.rng = np.random.get_bit_generator()
        self.draw = _native()[1]

    def fill(self, count):
        if not 0 <= count <= len(self.rows):
            raise ValueError("Too many draws for worker buffer")
        with self.rng.lock:
            self.draw(self.rng.ctypes.bit_generator, count, self.size, self.rows, self.u)


def _layout_key(s):
    """Only reuse packed arrays when all their immutable inputs still match."""
    if s.problem.bounds.shape[0]:
        raise ValueError("Additional inequality constraints")
    if not (0 < s.n_warmup < 2**31 and 0 < len(s.center) < 2**31):
        raise ValueError("Native dimensions out of range")
    if (s.center.dtype != np.float64 or s.warmup.dtype != np.float64
            or s.problem.variable_bounds.dtype != np.float64):
        raise ValueError("The kernel requires double precision")
    digest = hashlib.sha256()
    for arr in (s.warmup, s.problem.variable_fixed, s.problem.variable_bounds):
        digest.update(repr((arr.shape, arr.dtype.str)).encode())
        digest.update(np.ascontiguousarray(arr))
    return digest.digest(), s.n_warmup, s.bounds_tol


def _worker(args):
    """Fill one disjoint slice and report only retries incurred by this chain."""
    n, index = args
    s = optgp.sampler
    retries_before = s.retries
    keep, inputs = s._packed_layout
    output = s._chain_buffer[index*n:(index+1)*n]
    advance, _ = _native()
    np.random.seed((s._seed + index) % np.iinfo(np.int32).max)
    first = s.warmup[np.random.randint(s.n_warmup)]
    point = optgp.step(s, s.center, first - s.center, 0.95)

    def pack(v):
        if np.any(v[~keep] != 0):
            raise ValueError("Fixed variables changed during sampling")
        return np.ascontiguousarray(v[keep], dtype=np.float64)

    def expand(v):
        full = np.zeros(len(keep), dtype=np.float64)
        full[keep] = v
        return full

    x, center = pack(point), pack(s.center)
    trial = np.empty_like(x)
    offset = int(max(s.n_samples, 1))
    thinning = int(s.thinning)
    # COBRApy schedules a projection when (offset * thinning) % nproj == 0.
    period = int(s.nproj) // math.gcd(int(s.nproj), thinning) if s.problem.homogeneous else 0
    draws = _DrawBuffer(s.n_warmup, min(thinning, _CHUNK))
    for row in range(n):
        left = thinning
        while left:
            until_projection = (-offset) % period if period else left
            count = min(left, until_projection, _CHUNK)
            if count:
                state = np.random.get_state()
                draws.fill(count)
                done = advance(len(x), count, offset, s.feasibility_tol, s.bounds_tol,
                               *inputs, draws.rows, draws.u, x, center, trial)
                offset += done
                left -= done
                if done == count:
                    continue
                # Discard unused random pairs before letting COBRApy retry.
                np.random.set_state(state)
                draws.fill(done)
            full_center = expand(center)
            direction = s.warmup[np.random.randint(s.n_warmup)] - full_center
            point = optgp.step(s, expand(x), direction)
            if period and offset % period == 0:
                point = s._reproject(point)
                full_center = s._reproject(full_center)
            x = pack(point)
            center = pack((offset * full_center) / (offset + 1) + point / (offset + 1))
            offset += 1
            left -= 1
        output[row, keep] = x
    return s.retries - retries_before


def _fallback_worker(args):
    # COBRApy 0.32.1 sums worker totals, which include earlier batches and
    # any other tasks that the pool assigned to this process.
    retries_before = optgp.sampler.retries
    retries, samples = optgp._sample_chain(args)
    return retries - retries_before, samples


class FastOptGPSampler(optgp.OptGPSampler):
    """COBRApy sampler with a per-instance layout cache and shared chain buffer."""
    allow_fallback = True

    @property
    def backend_info(self):
        # Also works when a prepared OptGPSampler is restored as this subclass.
        return self.__dict__.setdefault("_backend_info", dict(
            backend="pending", fallback_reason=None, fast_batches=0, fallback_batches=0,
            layout_builds=0, layout_hits=0, buffer_allocations=0, buffer_hits=0))

    def __getstate__(self):
        state = super().__getstate__()
        for key in ("_packed_layout", "_packed_key", "_chain_buffer",
                    "_chain_buffer_pid", "_backend_info"):
            state.pop(key, None)
        return state

    def _prepare_fast(self, rows):
        if (cobra.__version__ != "0.32.1" or np.__version__ != "1.26.4"
                or mp.get_start_method() != "fork"
                or not isinstance(np.random.get_bit_generator(), np.random.MT19937)):
            raise ValueError("Requires COBRApy 0.32.1, NumPy 1.26.4, MT19937 and fork")
        key = _layout_key(self)
        _native()
        info = self.backend_info
        if getattr(self, "_packed_key", None) != key:
            self._packed_layout = _layout(self)
            self._packed_key = key
            self._chain_buffer = None
            info["layout_builds"] += 1
        else:
            keep, _ = self._packed_layout
            if not np.isfinite(self.center).all() or np.any(self.center[~keep] != 0):
                raise ValueError("Unsupported center in cached layout")
            info["layout_hits"] += 1

        shape = (int(rows), len(self.center))
        # A caller that inherited this sampler via fork needs a private map.
        # Our own pool inherits that map directly, without calling _prepare_fast.
        pid = os.getpid()
        if (getattr(self, "_chain_buffer_pid", None) != pid
                or self._chain_buffer is None or self._chain_buffer.shape != shape):
            # Anonymous shared memory is zero-initialized. Fixed zero columns
            # stay untouched and a layout change always replaces this buffer.
            backing = mmap.mmap(-1, math.prod(shape) * np.dtype(np.float64).itemsize)
            self._chain_buffer = np.ndarray(shape, dtype=np.float64, buffer=backing)
            self._chain_buffer_pid = pid
            info["buffer_allocations"] += 1
        else:
            info["buffer_hits"] += 1

    @_guarded_sample
    def sample(self, n, fluxes=True):
        """Preserve worker order, batch rounding and the original center reduction."""
        workers = self.processes
        info = self.backend_info
        per_worker = np.ceil(n / workers).astype(int) if workers > 1 else n
        rows = per_worker * workers if workers > 1 else n
        try:
            self._prepare_fast(rows)
        except (ValueError, RuntimeError, OSError, AttributeError, MemoryError) as exc:
            # Only fall back before sampling. Propagate errors after the first
            # random draw instead of silently restarting a partially run batch.
            if not self.allow_fallback:
                raise RuntimeError("Fast-only sampling cannot fall back to COBRApy") from exc
            info.update(backend="cobra", fallback_reason=str(exc))
            info["fallback_batches"] += 1
            if workers > 1 and cobra.__version__ == "0.32.1":
                return _sample_with_worker(self, n, fluxes, _fallback_worker)
            return super().sample(n, fluxes)

        if workers > 1:
            args = [(per_worker, index) for index in range(workers)]
            with optgp.ProcessPool(workers, initializer=optgp.mp_init, initargs=(self,)) as pool:
                retries = pool.map(_worker, args, chunksize=1)
            self.retries += sum(retries)
        else:
            optgp.mp_init(self)
            _worker((per_worker, 0))
        chains = self._chain_buffer
        self.center = (self.n_samples * self.center + chains.sum(0)) / (self.n_samples + rows)
        self.n_samples += rows
        info.update(backend="fast", fallback_reason=None)
        info["fast_batches"] += 1
        if not fluxes:
            # The next batch may reuse chains. Never expose a mutable alias.
            return pd.DataFrame(chains.copy(), columns=[v.name for v in self.model.variables])
        values = np.empty((len(chains), len(self.fwd_idx)), dtype=np.float64, order="F")
        for i in range(0, len(self.fwd_idx), 128):
            block = slice(i, i + 128)
            np.subtract(chains[:, self.fwd_idx[block]], chains[:, self.rev_idx[block]],
                        out=values[:, block])
        return pd.DataFrame(values, columns=[r.id for r in self.model.reactions])
