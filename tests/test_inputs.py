"""Invalid requests must leave the next seeded batch unchanged."""
import unittest

from cobra.sampling import OptGPSampler
import numpy as np

from compiled_optgp import CompiledOptGPSampler
from fast_optgp import FastOptGPSampler
from test_compiled_optgp import toy_model


class InputTests(unittest.TestCase):
    def check_rejected(self, field):
        opts = dict(processes=1, thinning=7, nproj=21, seed=103)
        model = toy_model()
        for cls, fallback in ((FastOptGPSampler, True), (FastOptGPSampler, False),
                              (CompiledOptGPSampler, False)):
            with self.subTest(sampler=cls.__name__, fallback=fallback):
                ref = OptGPSampler(model, **opts)
                sampler = cls(model, **opts)
                if cls is FastOptGPSampler:
                    sampler.allow_fallback = fallback
                state = np.random.get_state()
                for bad in (0, -1, 1.5, 1.0, True, np.bool_(True), np.nan, None):
                    with self.subTest(value=bad):
                        if field != "n":
                            setattr(sampler, field, bad)
                        with self.assertRaises(ValueError):
                            sampler.sample(bad if field == "n" else 3)
                        np.testing.assert_equal(state, np.random.get_state())
                        np.testing.assert_array_equal(ref.center, sampler.center)
                        self.assertEqual((sampler.n_samples, sampler.retries), (0, 0))
                        self.assertNotIn("_backend_info", vars(sampler))
                        self.assertNotIn("_kernel_inputs", vars(sampler))

                if field != "n":
                    setattr(sampler, field, np.int64(opts[field]))
                expected = ref.sample(5)
                state = np.random.get_state()
                actual = sampler.sample(np.int64(5))
                np.testing.assert_equal(state, np.random.get_state())
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(sampler.center, ref.center)

    def test_invalid_sample_count(self):
        self.check_rejected("n")

    def test_invalid_thinning(self):
        self.check_rejected("thinning")

    def test_invalid_projection_interval(self):
        self.check_rejected("nproj")
