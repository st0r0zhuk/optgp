"""Count each retry once, even when parallel chains inherit prior totals."""
from contextlib import nullcontext
import multiprocessing as mp
import unittest
from unittest.mock import patch

from cobra.sampling import OptGPSampler
import numpy as np

from compiled_optgp import CompiledOptGPSampler
from fast_optgp import FastOptGPSampler
from test_compiled_optgp import toy_model


class RetryAccountingTests(unittest.TestCase):
    def check_retries(self, sampler_class, backend=None):
        # A pool can give two chains to the same process. Exercise that
        # schedule deterministically as well as normal serial and parallel runs.
        pool = mp.Pool

        def one_child(processes, *args, **kwargs):
            return pool(1, *args, **kwargs)

        for workers, reuse in ((1, False), (2, False), (2, True)):
            with self.subTest(workers=workers, reuse=reuse):
                model = toy_model()
                opts = dict(processes=workers, seed=4, thinning=1)
                ref = OptGPSampler(model, **opts)
                sampler = sampler_class(model, **opts)
                self.assertEqual(ref.n_warmup, 6)
                np.testing.assert_array_equal(ref.warmup, sampler.warmup)
                original = ref.warmup[5].copy()
                total = sampler.retries = 7

                # Seeds 4 and 5 initialize at rows 2 and 3, then both draw
                # row 5. A zero direction forces one real retry on each
                # chain, which succeeds at row 0. Restore row 5 for a batch
                # without retries. COBRApy's parallel total can count prior
                # retries again, so use it only as the numerical reference.
                for force_retry in (True, True, False):
                    for s in (ref, sampler):
                        s.warmup[5] = s.center if force_retry else original
                    expected = ref.sample(workers)
                    with patch.object(mp, "Pool", one_child) if reuse else nullcontext():
                        actual = sampler.sample(workers)
                    if backend:
                        self.assertEqual(sampler.backend_info["backend"], backend)
                    self.assertEqual(list(actual), list(expected))
                    np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
                    np.testing.assert_array_equal(sampler.center, ref.center)
                    self.assertEqual(sampler.n_samples, ref.n_samples)
                    if force_retry:
                        total += workers
                    self.assertEqual(sampler.retries, total)

    def test_fast_retries(self):
        self.check_retries(FastOptGPSampler, "fast")

    def test_fallback_retries(self):
        with patch("fast_optgp._native", side_effect=OSError("test missing library")):
            self.check_retries(FastOptGPSampler, "cobra")

    def test_compiled_retries(self):
        self.check_retries(CompiledOptGPSampler)
