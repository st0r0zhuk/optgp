"""Check the launch settings, numerical reference and elapsed times without a solver."""
import csv
import json
import math
import os
import platform
from statistics import median
import sys
import unittest
from unittest.mock import patch

from benchmark.reproduce import REFERENCE, configure_cpus, select_cpus, verify


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads(REFERENCE.read_text())
        self.preferred = list(range(1, 14))

    def test_selects_only_allowed_cpus(self):
        self.assertEqual(select_cpus(set(range(14)), self.preferred), self.preferred)
        sparse = set(range(3, 43, 3))
        self.assertEqual(select_cpus(sparse, self.preferred), sorted(sparse)[:13])
        with self.assertRaisesRegex(SystemExit, "13 available CPUs"):
            select_cpus(set(range(12)), self.preferred)

    def test_linux_uses_allowed_ids_with_unpinned_reference(self):
        with patch.object(sys, "platform", "linux"), \
                patch.object(os, "sched_getaffinity", create=True) as allowed, \
                patch.object(os, "sched_setaffinity", create=True) as pin:
            allowed.return_value = set(range(14))
            configure_cpus(dict(self.ref, affinity=None))
            pin.assert_called_once_with(0, self.preferred)
            pin.reset_mock()
            allowed.return_value = set(range(20, 35))
            configure_cpus(dict(self.ref, affinity=None))
            pin.assert_called_once_with(0, list(range(20, 33)))

    def test_macos_arm64_leaves_cpu_placement_to_os(self):
        with patch.object(sys, "platform", "darwin"), \
                patch.object(platform, "machine", return_value="arm64"), \
                patch.object(os, "sched_getaffinity", create=True) as allowed, \
                patch.object(os, "sched_setaffinity", create=True) as pin:
            configure_cpus(self.ref)
            allowed.assert_not_called()
            pin.assert_not_called()

    def test_unsupported_platforms_stop_before_installation(self):
        for system, arch in (("darwin", "x86_64"), ("win32", "AMD64")):
            with self.subTest(system=system), patch.object(sys, "platform", system), \
                    patch.object(platform, "machine", return_value=arch):
                with self.assertRaisesRegex(SystemExit, "Linux or macOS"):
                    configure_cpus(self.ref)

    def test_timing_and_cpu_ids_may_change(self):
        verify(dict(self.ref, original_s=99, optimized_s=3, speedup=33,
                    affinity=list(range(13))), self.ref)

    def test_changed_trajectory_or_settings_fail(self):
        for key in ("seed", "thinning", "requested", "draws", "warmup_sha256", "center_sha256",
                    "flux_sha256", "mismatches", "workers", "verified_without_hooks", "timing",
                    "pairs", "statistic", "nproj", "retries", "interval", "model_sha256", "valid", "exact"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(SystemExit, key):
                    verify(dict(self.ref, **{key: None}), self.ref)

    def test_published_protocol(self):
        ref = self.ref
        self.assertEqual(ref["timing"], "sampler initialization through result return")
        self.assertEqual(ref["pairs"], 4)
        self.assertEqual(ref["statistic"], "median")
        self.assertEqual(ref["workers"], 13)
        self.assertEqual(ref["requested"], 500_000)
        self.assertEqual(ref["draws"], 500_006)
        self.assertEqual(ref["valid"], ref["draws"])
        self.assertEqual(ref["fluxes"], ref["draws"] * ref["reactions"])
        self.assertEqual(ref["mismatches"], 0)
        self.assertTrue(ref["verified_without_hooks"])
        self.assertTrue(ref["exact"])
        self.assertAlmostEqual(ref["speedup"], ref["original_s"] / ref["optimized_s"])

    def test_published_elapsed_times(self):
        ref = self.ref
        with REFERENCE.with_name("time_by_draw.csv").open(newline="") as stream:
            data = csv.DictReader(stream)
            self.assertEqual(data.fieldnames, ["draw", "original_elapsed_s", "optimized_elapsed_s"])
            rows = list(data)
        checkpoints = list(range(ref["interval"], ref["requested"] + 1, ref["interval"]))
        self.assertEqual([int(row["draw"]) for row in rows], checkpoints + [ref["draws"]])
        for method in ("original", "optimized"):
            runs = ref[method + "_runs_s"]
            self.assertEqual(len(runs), ref["pairs"])
            self.assertAlmostEqual(median(runs), ref[method + "_s"])
            times = [float(row[method + "_elapsed_s"]) for row in rows]
            self.assertTrue(all(math.isfinite(t) for t in times))
            self.assertGreater(times[0], 0)
            self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
            self.assertAlmostEqual(times[-1], ref[method + "_s"])
