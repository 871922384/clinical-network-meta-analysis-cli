"""Tests for arm-level effect-size conversion."""

from __future__ import annotations

import math
import unittest

from _helpers import ROOT  # noqa: F401

from clinical_nma.effects import (
    MEASURES,
    NMAEffectError,
    back_transform,
    binary_pair,
    continuous_pair,
    hedges_g,
    hedges_g_multiarm,
    resolve_measure,
)


class TestResolveMeasure(unittest.TestCase):
    def test_binary_default(self):
        self.assertEqual(resolve_measure(None, "binary"), "OR")

    def test_continuous_default(self):
        self.assertEqual(resolve_measure(None, "continuous"), "MD")

    def test_generic_default(self):
        self.assertEqual(resolve_measure(None, "generic"), "GEN")

    def test_lowercase(self):
        self.assertEqual(resolve_measure("or", "binary"), "OR")

    def test_logor_alias(self):
        self.assertEqual(resolve_measure("logOR", "binary"), "OR")

    def test_hedges_alias(self):
        self.assertEqual(resolve_measure("hedges_g", "continuous"), "SMD")

    def test_incompatible(self):
        with self.assertRaises(NMAEffectError):
            resolve_measure("SMD", "binary")

    def test_incompatible_continuous(self):
        with self.assertRaises(NMAEffectError):
            resolve_measure("OR", "continuous")

    def test_unknown(self):
        with self.assertRaises(NMAEffectError):
            resolve_measure("NNT", "binary")

    def test_generic_accepts_or(self):
        self.assertEqual(resolve_measure("OR", "generic"), "OR")

    def test_measures_have_labels(self):
        for code, measure in MEASURES.items():
            self.assertEqual(measure.code, code)
            self.assertTrue(measure.label)


class TestBackTransform(unittest.TestCase):
    def test_or(self):
        self.assertAlmostEqual(back_transform("OR", 0.0), 1.0, places=15)

    def test_rr(self):
        self.assertAlmostEqual(back_transform("RR", math.log(2.0)), 2.0, places=14)

    def test_md(self):
        self.assertEqual(back_transform("MD", 1.5), 1.5)

    def test_smd(self):
        self.assertEqual(back_transform("SMD", -0.4), -0.4)

    def test_gen(self):
        self.assertEqual(back_transform("GEN", 0.25), 0.25)


class TestBinaryPair(unittest.TestCase):
    def test_log_or_known(self):
        effect, se = binary_pair(40, 200, 30, 210, "OR")
        self.assertAlmostEqual(effect, 0.4054651081081644, places=13)
        self.assertAlmostEqual(se, 0.26483747636784505, places=13)

    def test_log_rr_known(self):
        effect, se = binary_pair(40, 200, 30, 210, "RR")
        self.assertAlmostEqual(effect, 0.336472236621213, places=13)
        self.assertAlmostEqual(se, 0.2203892660077359, places=13)

    def test_risk_difference_known(self):
        effect, se = binary_pair(40, 200, 30, 210, "RD")
        self.assertAlmostEqual(effect, 0.05714285714285716, places=14)
        self.assertAlmostEqual(se, 0.037189923084200466, places=13)

    def test_or_zero_cell_correction(self):
        effect, se = binary_pair(0, 50, 10, 50, "OR")
        self.assertAlmostEqual(effect, -3.2651937998922436, places=12)
        self.assertAlmostEqual(se, 1.462782086799263, places=12)
        self.assertTrue(math.isfinite(effect))

    def test_rr_zero_cell_correction(self):
        effect, se = binary_pair(0, 50, 10, 50, "RR")
        self.assertAlmostEqual(effect, -3.044522437723423, places=12)
        self.assertAlmostEqual(se, 1.433883680416088, places=12)

    def test_rd_zero_cell_no_correction(self):
        effect, se = binary_pair(0, 50, 10, 50, "RD")
        self.assertAlmostEqual(effect, -0.2, places=14)
        self.assertTrue(se > 0.0)

    def test_or_no_correction_when_no_zero(self):
        effect, _ = binary_pair(40, 200, 30, 210, "OR", correct=False)
        self.assertAlmostEqual(effect, 0.4054651081081644, places=13)

    def test_or_zero_without_correction_raises(self):
        with self.assertRaises(NMAEffectError):
            binary_pair(0, 50, 10, 50, "OR", correct=False)

    def test_invalid_measure(self):
        with self.assertRaises(NMAEffectError):
            binary_pair(1, 2, 1, 2, "MD")

    def test_events_exceed_n(self):
        with self.assertRaises(NMAEffectError):
            binary_pair(11, 10, 5, 10, "OR")

    def test_negative_events(self):
        with self.assertRaises(NMAEffectError):
            binary_pair(-1, 10, 5, 10, "OR")

    def test_zero_n(self):
        with self.assertRaises(NMAEffectError):
            binary_pair(1, 0, 5, 10, "OR")

    def test_non_finite(self):
        with self.assertRaises(NMAEffectError):
            binary_pair(float("nan"), 10, 5, 10, "OR")

    def test_symmetric_orientation(self):
        forward, _ = binary_pair(40, 200, 30, 210, "OR")
        reverse, _ = binary_pair(30, 210, 40, 200, "OR")
        self.assertAlmostEqual(forward, -reverse, places=14)

    def test_same_arm_zero_effect(self):
        effect, _ = binary_pair(10, 100, 10, 100, "OR")
        self.assertAlmostEqual(effect, 0.0, places=14)


class TestContinuousPair(unittest.TestCase):
    def test_md_known(self):
        effect, se = continuous_pair(50, 10, 60, 46, 10, 62, "MD")
        self.assertEqual(effect, 4.0)
        self.assertAlmostEqual(se, 1.810958280158082, places=13)

    def test_md_orientation(self):
        effect, _ = continuous_pair(46, 10, 62, 50, 10, 60, "MD")
        self.assertEqual(effect, -4.0)

    def test_md_zero_variance_raises(self):
        with self.assertRaises(NMAEffectError):
            continuous_pair(50, 0, 60, 46, 0, 62, "MD")

    def test_md_negative_sd_raises(self):
        with self.assertRaises(NMAEffectError):
            continuous_pair(50, -1, 60, 46, 10, 62, "MD")

    def test_md_zero_n_raises(self):
        with self.assertRaises(NMAEffectError):
            continuous_pair(50, 1, 0, 46, 1, 62, "MD")

    def test_invalid_measure(self):
        with self.assertRaises(NMAEffectError):
            continuous_pair(50, 10, 60, 46, 10, 62, "OR")

    def test_smd_known(self):
        effect, se = hedges_g(52, 9, 55, 47, 10, 58)
        self.assertAlmostEqual(effect, 0.5212887522473276, places=13)
        self.assertAlmostEqual(se, 0.1914858956271895, places=13)

    def test_smd_matches_netmeta_convention(self):
        # R meta::metacont(..., method.smd="Hedges") with exact.smd=TRUE.
        effect, se = hedges_g(50, 10, 60, 46, 10, 62)
        self.assertAlmostEqual(effect, 0.397493907392, places=11)
        self.assertAlmostEqual(se, 0.182931058065, places=11)

    def test_smd_zero_difference(self):
        effect, _ = hedges_g(50, 10, 60, 50, 10, 60)
        self.assertEqual(effect, 0.0)

    def test_smd_small_sample_raises(self):
        with self.assertRaises(NMAEffectError):
            hedges_g(50, 10, 2, 46, 10, 2)

    def test_smd_zero_sd_raises(self):
        with self.assertRaises(NMAEffectError):
            hedges_g(50, 0, 60, 46, 0, 62)

    def test_smd_orientation(self):
        forward, _ = hedges_g(52, 9, 55, 47, 10, 58)
        reverse, _ = hedges_g(47, 10, 58, 52, 9, 55)
        self.assertAlmostEqual(forward, -reverse, places=13)

    def test_multiarm_known(self):
        effect, se = hedges_g_multiarm(50, 45, 80, 82, 9.6698670681, 237)
        self.assertAlmostEqual(effect, 0.5154318752512786, places=12)
        self.assertAlmostEqual(se, 0.1589332397492407, places=12)

    def test_multiarm_invalid_sd(self):
        with self.assertRaises(NMAEffectError):
            hedges_g_multiarm(50, 45, 80, 82, 0.0, 237)

    def test_multiarm_invalid_df(self):
        with self.assertRaises(NMAEffectError):
            hedges_g_multiarm(50, 45, 80, 82, 10.0, 2.0)


if __name__ == "__main__":
    unittest.main()
