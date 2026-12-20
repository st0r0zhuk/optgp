"""Check CPU selection and the published-reference comparison without a solver."""
import json
import unittest

from benchmark.reproduce import REFERENCE, select_cpus, verify


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads(REFERENCE.read_text())
        self.preferred = self.ref["affinity"]

    def test_selects_only_allowed_cpus(self):
        self.assertEqual(select_cpus(set(range(14)), self.preferred), self.preferred)
        sparse = set(range(3, 43, 3))
        self.assertEqual(select_cpus(sparse, self.preferred), sorted(sparse)[:13])
        with self.assertRaisesRegex(SystemExit, "13 available CPUs"):
            select_cpus(set(range(12)), self.preferred)

    def test_timing_and_cpu_ids_may_change(self):
        verify(dict(self.ref, original_s=99, optimized_s=3, speedup=33,
                    affinity=list(range(13))), self.ref)

    def test_changed_trajectory_or_settings_fail(self):
        for key in ("seed", "thinning", "draws", "warmup_sha256", "center_sha256",
                    "flux_sha256", "mismatches", "workers", "verified_without_hooks"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(SystemExit, key):
                    verify(dict(self.ref, **{key: None}), self.ref)
