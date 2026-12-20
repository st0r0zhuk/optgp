"""Verify the benchmark clock and draw ordering independently of machine speed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmark import run


class BenchmarkTimingTests(unittest.TestCase):
    def test_elapsed_time_includes_construction_and_return(self):
        # Times are in nanoseconds. Setup takes 200, 104 draws follow and
        # the full table is returned at 500 ns elapsed.
        with patch.object(run, "perf_counter_ns", side_effect=[1000, 1200, 1500]) as clock, \
                patch.object(run.optgp, "OptGPSampler") as cls:
            cls.__name__ = "OptGPSampler"
            model = SimpleNamespace(reactions=[SimpleNamespace(id=i) for i in range(95)])
            sampler = cls.return_value
            sampler.n_samples = 104
            sampler.retries = 0
            sampler.nproj = 1000000
            sampler.warmup = sampler.center = np.zeros(95)
            sampler.validate.return_value = np.full(104, "v")

            def initialize(*args, **kwargs):
                self.assertEqual(clock.call_count, 1)
                return sampler

            def sample(requested):
                self.assertEqual(requested, 100)
                self.assertEqual(clock.call_count, 2)
                run.timestamps[:] = np.arange(1201, 1305).reshape(8, 13).T
                return pd.DataFrame(np.zeros((104, 95)))

            cls.side_effect = initialize
            sampler.sample.side_effect = sample
            _, _, times = run.measure(model, 100, optimized=False, observe=True)
            np.testing.assert_array_equal(times, [250, 300, 500])

    def test_incomplete_worker_trace_is_rejected(self):
        elapsed = np.arange(1, 105).reshape(13, 8)
        elapsed[6, 3] = 0
        with self.assertRaisesRegex(ValueError, "completion times"):
            run.elapsed_trace(elapsed, 100, 200)
