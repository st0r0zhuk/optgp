"""Numerical and cache checks against unmodified COBRApy 0.32.1."""
import multiprocessing as mp
import unittest
from unittest.mock import patch

import cobra
import numpy as np

from test_compiled_optgp import toy_model


class FastOptGPTests(unittest.TestCase):
    def setUp(self):
        import fast_optgp as fast
        self.module = fast
        self.assertEqual(cobra.__version__, "0.32.1")
        self.assertEqual(np.__version__, "1.26.4")
        self.assertEqual(mp.get_start_method(), "fork")

    def pair(self, model=None, workers=1, thinning=19, nproj=1000000, seed=14020263):
        if model is None:
            model = toy_model()
        opts = dict(processes=workers, thinning=thinning, nproj=nproj, seed=seed)
        ref = cobra.sampling.OptGPSampler(model, **opts)
        fast = self.module.FastOptGPSampler(model, **opts)
        np.testing.assert_array_equal(ref.warmup, fast.warmup)
        return ref, fast

    def compare(self, ref, fast, n=7, fluxes=True, backend="fast"):
        expected = ref.sample(n, fluxes=fluxes)
        state = np.random.get_state()
        actual = fast.sample(n, fluxes=fluxes)
        self.assertEqual(fast.backend_info["backend"], backend, fast.backend_info)
        if ref.processes == 1:
            np.testing.assert_equal(state, np.random.get_state())
        self.assertEqual(list(expected), list(actual))
        np.testing.assert_array_equal(expected.to_numpy(), actual.to_numpy())
        np.testing.assert_array_equal(ref.center, fast.center)
        self.assertEqual(ref.n_samples, fast.n_samples)
        self.assertEqual(ref.retries, fast.retries)
        np.testing.assert_array_equal(ref.validate(expected), fast.validate(actual))
        return actual

    def test_native_draws_and_state(self):
        for size in (1, 2, 3, 6, 3414, 3965, 4096, 4097):
            with self.subTest(size=size):
                np.random.seed(123)
                expected = [(np.random.randint(size), np.random.random()) for _ in range(10001)]
                state = np.random.get_state()
                np.random.seed(123)
                draws = self.module._DrawBuffer(size, len(expected))
                draws.fill(len(expected))
                np.testing.assert_array_equal(draws.rows, [p[0] for p in expected])
                np.testing.assert_array_equal(draws.u, [p[1] for p in expected])
                np.testing.assert_equal(state, np.random.get_state())
                with self.assertRaises(ValueError):
                    draws.fill(len(expected) + 1)

    def test_cache_worker_order_and_no_alias(self):
        for workers in (1, 2, 9):
            with self.subTest(workers=workers):
                ref, fast = self.pair(workers=workers)
                first = self.compare(ref, fast, n=19)
                first_copy = first.to_numpy().copy()
                split = self.compare(ref, fast, n=19, fluxes=False)
                split_copy = split.to_numpy().copy()
                self.compare(ref, fast, n=19)
                np.testing.assert_array_equal(first, first_copy)
                np.testing.assert_array_equal(split, split_copy)
                info = fast.backend_info
                self.assertEqual(info["layout_builds"], 1)
                self.assertEqual(info["layout_hits"], 2)
                self.assertEqual(info["buffer_allocations"], 1)
                self.assertEqual(info["buffer_hits"], 2)
                self.assertEqual(info["fast_batches"], 3)
                self.assertEqual(info["fallback_batches"], 0)
                self.compare(ref, fast, n=2)
                self.assertEqual(info["buffer_allocations"], 2)
                self.assertNotIn("_chain_buffer", fast.__getstate__())
                self.assertNotIn("_packed_layout", fast.__getstate__())

    def test_restored_sampler_and_cache_invalidation(self):
        ref, fast = self.pair()
        restored = object.__new__(cobra.sampling.OptGPSampler)
        restored.__dict__.update(fast.__dict__)
        restored.__class__ = self.module.FastOptGPSampler
        self.compare(ref, restored)
        for s in (ref, restored):
            s.warmup[[0, 1]] = s.warmup[[1, 0]]
        self.compare(ref, restored)
        self.assertEqual(restored.backend_info["layout_builds"], 2)
        self.assertEqual(restored.backend_info["buffer_allocations"], 2)

    def test_forced_reprojection(self):
        ref, fast = self.pair(thinning=4, nproj=6)
        with patch.object(ref, "_reproject", wraps=ref._reproject) as a, \
                patch.object(fast, "_reproject", wraps=fast._reproject) as b:
            self.compare(ref, fast)
            self.assertGreater(a.call_count, 0)
            self.assertEqual(a.call_count, b.call_count)
            for left, right in zip(a.call_args_list, b.call_args_list):
                np.testing.assert_array_equal(left.args[0], right.args[0])

    def test_actual_retry_and_rewind(self):
        ref, fast = self.pair()
        rng = np.random.RandomState(ref._seed)
        first, second = rng.randint(ref.n_warmup), rng.randint(ref.n_warmup)
        self.assertNotEqual(first, second)
        for sampler in (ref, fast):
            sampler.warmup[second] = sampler.center
        self.compare(ref, fast)
        self.assertGreater(ref.retries, 0)
        self.compare(ref, fast)

    def test_short_chunk_and_production_thinning(self):
        ref, fast = self.pair(thinning=10001)
        advance, draw = self.module._native()
        counts = []

        def shorten(n, count, *rest):
            counts.append(count)
            return advance(n, min(3, count) if len(counts) == 1 else count, *rest)

        with patch.object(self.module, "_native", return_value=(shorten, draw)):
            self.compare(ref, fast, n=2)
        self.assertEqual(counts[:2], [10001, 9997])

    def test_inequality_fallback(self):
        model = toy_model()
        expr = model.reactions.out_a.flux_expression + model.reactions.out_b.flux_expression
        model.add_cons_vars([model.problem.Constraint(expr, ub=12, name="joint_limit")])
        ref, fast = self.pair(model)
        self.compare(ref, fast, backend="cobra")
        self.assertIn("inequality", fast.backend_info["fallback_reason"])
        self.assertEqual(fast.backend_info["fallback_batches"], 1)

    def test_library_fallback_before_draw(self):
        ref, fast = self.pair()
        with patch.object(self.module, "_native", side_effect=OSError("test missing library")):
            self.compare(ref, fast, backend="cobra")
        self.assertEqual(fast.backend_info["fallback_reason"], "test missing library")
        self.compare(ref, fast)
        self.assertEqual(fast.backend_info["fast_batches"], 1)
        self.assertEqual(fast.backend_info["fallback_batches"], 1)

    def test_strict_mode_stops_before_sampling(self):
        ref, fast = self.pair()
        fast.allow_fallback = False
        state = np.random.get_state()
        with patch.object(self.module, "_native", side_effect=OSError("test missing library")):
            with self.assertRaisesRegex(RuntimeError, "cannot fall back"):
                fast.sample(7)
        np.testing.assert_equal(state, np.random.get_state())
        np.testing.assert_array_equal(ref.center, fast.center)
        self.assertEqual(fast.n_samples, 0)
        self.assertEqual(fast.backend_info["fallback_batches"], 0)
        self.compare(ref, fast)

    def test_textbook_model(self):
        model = cobra.io.load_model("textbook")
        model.solver = "glpk"
        ref, fast = self.pair(model, thinning=100, nproj=None, seed=42)
        fast.allow_fallback = False
        samples = self.compare(ref, fast, n=200)
        self.assertEqual(samples.shape, (200, 95))
        self.assertTrue((fast.validate(samples) == "v").all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
