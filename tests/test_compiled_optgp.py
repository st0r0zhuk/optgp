"""Compare the compiled sampler with COBRApy using a small GLPK model."""
import multiprocessing as mp
import unittest
from unittest.mock import patch

import cobra
import numpy as np


def toy_model():
    """Two balances, five irreversible fluxes and a reversible link."""
    m = cobra.Model("optgp_test")
    m.solver = "glpk"
    a, b = cobra.Metabolite("a_c"), cobra.Metabolite("b_c")
    for name, stoich, bounds in [
        ("source_a", {a: 1}, (0, 10)), ("source_b", {b: 1}, (0, 8)),
        ("out_a", {a: -1}, (0, 7)), ("out_b", {b: -1}, (0, 9)),
        ("out_ab", {a: -1, b: -1}, (0, 4)), ("link", {a: -1, b: 1}, (-2, 3)),
    ]:
        reaction = cobra.Reaction(name)
        reaction.bounds = bounds
        reaction.add_metabolites(stoich)
        m.add_reactions([reaction])
    return m


class TestCompiledOptGP(unittest.TestCase):
    def setUp(self):
        import compiled_optgp as compiled
        self.module = compiled
        self.assertEqual(cobra.__version__, "0.32.1")
        self.assertEqual(mp.get_start_method(), "fork")

    def pair(self, workers=1, thinning=11, nproj=100000, seed=103):
        model = toy_model()
        opts = dict(processes=workers, thinning=thinning, nproj=nproj, seed=seed)
        original = cobra.sampling.OptGPSampler(model, **opts)
        fast = self.module.CompiledOptGPSampler(model, **opts)
        np.testing.assert_array_equal(original.warmup, fast.warmup)
        self.assertTrue(original.problem.homogeneous)
        return original, fast

    def check_equal(self, original, fast, expected, actual):
        self.assertEqual(list(expected), list(actual))
        np.testing.assert_array_equal(expected.to_numpy(), actual.to_numpy())
        np.testing.assert_array_equal(original.center, fast.center)
        self.assertEqual(original.n_samples, fast.n_samples)
        self.assertEqual(original.retries, fast.retries)
        self.assertFalse(hasattr(fast, "_kernel_inputs"))

    def test_seeded_batches_and_solver_variables(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                original, fast = self.pair(workers)
                a, b = original.batch(7, 3), fast.batch(7, 3)
                for _ in range(3):
                    expected, actual = next(a), next(b)
                    self.assertEqual(len(actual), 7 if workers == 1 else 8)
                    self.check_equal(original, fast, expected, actual)
                    self.assertTrue((original.validate(actual) == "v").all())
                self.check_equal(original, fast, original.sample(5, fluxes=False),
                                 fast.sample(5, fluxes=False))

    def test_forced_reprojection_schedule(self):
        original, fast = self.pair(thinning=4, nproj=6, seed=1049)
        with patch.object(original, "_reproject", wraps=original._reproject) as ref, \
                patch.object(fast, "_reproject", wraps=fast._reproject) as new:
            self.check_equal(original, fast, original.sample(12), fast.sample(12))
            self.assertGreater(ref.call_count, 0)
            self.assertEqual(ref.call_count, new.call_count)
            for first, second in zip(ref.call_args_list, new.call_args_list):
                np.testing.assert_array_equal(first.args[0], second.args[0])

    def test_partial_chunk_rewind(self):
        # Simulate the kernel returning a short count after three accepted steps.
        # The next step must use the original random choices in the Python path.
        original, fast = self.pair(seed=246)
        library = self.module._library()
        advance = library.advance
        calls = []

        def shorten(n, count, *rest):
            calls.append(count)
            return advance(n, min(3, count) if len(calls) == 1 else count, *rest)

        library.advance = shorten
        with patch.object(self.module, "_library", return_value=library):
            self.check_equal(original, fast, original.sample(9), fast.sample(9))
        self.assertGreater(calls[0], 3)

    def test_rejects_extra_inequality(self):
        m = toy_model()
        expr = m.reactions.out_a.flux_expression + m.reactions.out_b.flux_expression
        m.add_cons_vars([m.problem.Constraint(expr, ub=12, name="joint_limit")])
        fast = self.module.CompiledOptGPSampler(m, processes=1, thinning=5, seed=72)
        with self.assertRaisesRegex(ValueError, "box constraints"):
            fast.sample(2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
