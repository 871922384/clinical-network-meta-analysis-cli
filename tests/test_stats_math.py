"""Tests for distribution functions and deterministic formatting."""

from __future__ import annotations

import math
import unittest

from _helpers import ROOT  # noqa: F401

from clinical_nma.stats_math import chi2_sf, fmt, fmt_p, gamma_q, norm_cdf, norm_ppf, norm_sf, quantize, two_sided_p


class TestNormPpf(unittest.TestCase):
    def test_median(self):
        self.assertAlmostEqual(norm_ppf(0.5), 0.0, places=15)

    def test_975(self):
        self.assertAlmostEqual(norm_ppf(0.975), 1.959963984540054, places=13)

    def test_025(self):
        self.assertAlmostEqual(norm_ppf(0.025), -1.959963984540054, places=13)

    def test_001(self):
        self.assertAlmostEqual(norm_ppf(0.001), -3.090232306167813, places=13)

    def test_tiny(self):
        self.assertAlmostEqual(norm_ppf(1e-10), -6.361340902404056, places=12)

    def test_999(self):
        self.assertAlmostEqual(norm_ppf(0.999), 3.090232306167813, places=13)

    def test_symmetry(self):
        for p in (0.01, 0.1, 0.3, 0.4):
            self.assertAlmostEqual(norm_ppf(p), -norm_ppf(1 - p), places=13)

    def test_rejects_zero(self):
        with self.assertRaises(ValueError):
            norm_ppf(0.0)

    def test_rejects_one(self):
        with self.assertRaises(ValueError):
            norm_ppf(1.0)

    def test_rejects_negative(self):
        with self.assertRaises(ValueError):
            norm_ppf(-0.1)


class TestNormCdf(unittest.TestCase):
    def test_zero(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=15)

    def test_symmetry(self):
        for x in (-3.0, -1.0, 0.5, 2.0):
            self.assertAlmostEqual(norm_cdf(x) + norm_cdf(-x), 1.0, places=14)

    def test_known(self):
        self.assertAlmostEqual(norm_cdf(1.959963984540054), 0.975, places=14)

    def test_survival(self):
        self.assertAlmostEqual(norm_sf(0.0), 0.5, places=15)

    def test_sf_complement(self):
        for x in (-2.0, 0.0, 1.5):
            self.assertAlmostEqual(norm_cdf(x) + norm_sf(x), 1.0, places=14)

    def test_two_sided(self):
        self.assertAlmostEqual(two_sided_p(1.959963984540054), 0.05, places=13)

    def test_two_sided_zero(self):
        self.assertAlmostEqual(two_sided_p(0.0), 1.0, places=15)

    def test_round_trip(self):
        for p in (1e-8, 0.01, 0.2, 0.5, 0.9, 0.999):
            self.assertAlmostEqual(norm_cdf(norm_ppf(p)), p, places=12)


class TestChiSquare(unittest.TestCase):
    def test_known_1df(self):
        self.assertAlmostEqual(chi2_sf(3.841458820694124, 1), 0.05, places=12)

    def test_known_4df(self):
        self.assertAlmostEqual(chi2_sf(9.487729036781154, 4), 0.05, places=12)

    def test_zero_statistic(self):
        self.assertEqual(chi2_sf(0.0, 4), 1.0)

    def test_negative_statistic(self):
        self.assertEqual(chi2_sf(-1.0, 4), 1.0)

    def test_invalid_df(self):
        self.assertTrue(math.isnan(chi2_sf(1.0, 0)))

    def test_large_statistic(self):
        self.assertLess(chi2_sf(100.0, 2), 1e-20)

    def test_monotone(self):
        self.assertGreater(chi2_sf(1.0, 3), chi2_sf(2.0, 3))

    def test_gamma_q_exponential(self):
        self.assertAlmostEqual(gamma_q(1.0, 2.0), math.exp(-2.0), places=14)

    def test_gamma_q_zero_x(self):
        self.assertEqual(gamma_q(2.0, 0.0), 1.0)

    def test_gamma_q_invalid(self):
        with self.assertRaises(ValueError):
            gamma_q(0.0, 1.0)


class TestQuantize(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(quantize(0.0), 0.0)

    def test_inf(self):
        self.assertIsNone(quantize(float("inf")))

    def test_nan(self):
        self.assertIsNone(quantize(float("nan")))

    def test_significant_digits(self):
        self.assertEqual(quantize(1.234567890123456), 1.23456789012)

    def test_negative(self):
        self.assertEqual(quantize(-1.234567890123456), -1.23456789012)

    def test_small(self):
        self.assertEqual(quantize(1.23456789e-9), 1.23456789e-09)

    def test_custom_sig(self):
        self.assertEqual(quantize(3.14159265, 4), 3.142)


class TestFormat(unittest.TestCase):
    def test_fixed_digits(self):
        self.assertEqual(fmt(1.23456, 2), "1.23")

    def test_negative_zero(self):
        self.assertEqual(fmt(-0.0001, 2), "0.00")

    def test_inf(self):
        self.assertEqual(fmt(float("inf")), "NA")

    def test_nan(self):
        self.assertEqual(fmt(float("nan")), "NA")

    def test_zero_digits(self):
        self.assertEqual(fmt(2.6, 0), "3")

    def test_fmt_p_threshold(self):
        self.assertEqual(fmt_p(0.00001), "<0.0001")

    def test_fmt_p_normal(self):
        self.assertEqual(fmt_p(0.04567), "0.0457")

    def test_fmt_p_na(self):
        self.assertEqual(fmt_p(float("nan")), "NA")

    def test_fmt_p_boundary(self):
        self.assertEqual(fmt_p(0.0001), "0.0001")


if __name__ == "__main__":
    unittest.main()
