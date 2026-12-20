"""Verify that unrelated sampling calls cannot share output or random state."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import unittest
from unittest.mock import patch

from cobra.sampling import optgp
import numpy as np

from compiled_optgp import CompiledOptGPSampler
from fast_optgp import FastOptGPSampler
from test_compiled_optgp import toy_model


def sampler(kind, seed):
    model = toy_model()
    if kind == "cobra":
        total = model.reactions.out_a.flux_expression + model.reactions.out_b.flux_expression
        model.add_cons_vars([model.problem.Constraint(total, ub=12, name="joint_limit")])
    cls = CompiledOptGPSampler if kind == "compiled" else FastOptGPSampler
    return cls(model, processes=1, thinning=5, seed=seed)


class IsolationTests(unittest.TestCase):
    def run_child(self, target):
        child = mp.get_context("fork").Process(target=target)
        child.start()
        child.join(timeout=10)
        if child.is_alive():
            child.kill()
            child.join()
            self.fail("Forked sampler did not finish")
        self.assertEqual(child.exitcode, 0)

    def test_outer_fork_preserves_parent_buffer(self):
        fast = sampler("fast", 42)
        fast.allow_fallback = False
        original = optgp.OptGPSampler(toy_model(), processes=1, thinning=5, seed=42)
        first = original.sample(4, fluxes=False)
        second = original.sample(4, fluxes=False)
        self.assertFalse(np.array_equal(first, second))
        np.testing.assert_array_equal(fast.sample(4, fluxes=False), first)

        def sample_again():
            np.testing.assert_array_equal(fast.sample(4, fluxes=False), second)

        # A same-size batch in the child must leave the parent's mmap intact.
        self.run_child(sample_again)
        np.testing.assert_array_equal(fast._chain_buffer, first)
        sample_again()
        self.assertEqual(fast.backend_info["buffer_hits"], 1)

    def during_sampling(self, active, callback):
        # All three paths call COBRApy's initial step while holding the guard.
        # Trigger overlap here so the tests never depend on scheduler timing.
        step = optgp.step
        called = False

        def intercept(s, *args, **kwargs):
            nonlocal called
            if s is active and not called:
                called = True
                callback()
            return step(s, *args, **kwargs)

        with patch.object(optgp, "step", intercept):
            active.sample(3)
        self.assertTrue(called)

    def test_fork_during_sampling_resets_guard(self):
        other = sampler("fast", 43)
        other.allow_fallback = False

        def child_sample():
            self.assertEqual(len(other.sample(3)), 3)

        self.during_sampling(sampler("fast", 42), lambda: self.run_child(child_sample))

    def test_overlapping_threads_rejected_across_backends(self):
        kinds = ("fast", "cobra", "compiled")
        with ThreadPoolExecutor(max_workers=1) as pool:
            for kind in kinds:
                active = sampler(kind, 42)
                others = {name: sampler(name, 43) for name in kinds}

                def try_all():
                    for name, other in others.items():
                        with self.subTest(active=kind, other=name):
                            state = np.random.get_state()
                            current = getattr(optgp, "sampler", None)
                            future = pool.submit(other.sample, 3)
                            with self.assertRaises(RuntimeError):
                                future.result(timeout=5)
                            self.assertEqual(other.n_samples, 0)
                            self.assertIs(getattr(optgp, "sampler", None), current)
                            np.testing.assert_equal(state, np.random.get_state())

                self.during_sampling(active, try_all)
                if kind != "compiled":
                    self.assertEqual(active.backend_info["backend"], kind)
                for other in others.values():
                    self.assertEqual(len(other.sample(3)), 3)
