"""Tests for byte-deterministic SVG figures."""

from __future__ import annotations

import re
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

from _helpers import ARM_CSV, ROOT

from clinical_nma import fit_network, forest_svg, load_network, network_geometry_svg, pscore_forest_svg, rankogram_svg, write_svg


class TestSVGBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fit = fit_network(cls.net, model="re")

    def test_network_well_formed(self):
        dom = xml.dom.minidom.parseString(network_geometry_svg(self.net))
        self.assertEqual(dom.documentElement.tagName, "svg")

    def test_forest_well_formed(self):
        dom = xml.dom.minidom.parseString(forest_svg(self.fit))
        self.assertEqual(dom.documentElement.tagName, "svg")

    def test_rankogram_well_formed(self):
        dom = xml.dom.minidom.parseString(rankogram_svg(self.fit))
        self.assertEqual(dom.documentElement.tagName, "svg")

    def test_pscore_forest_alias(self):
        self.assertEqual(pscore_forest_svg(self.fit), forest_svg(self.fit))

    def test_network_deterministic(self):
        self.assertEqual(network_geometry_svg(self.net), network_geometry_svg(self.net))

    def test_forest_deterministic(self):
        self.assertEqual(forest_svg(self.fit), forest_svg(self.fit))

    def test_rankogram_deterministic(self):
        self.assertEqual(rankogram_svg(self.fit), rankogram_svg(self.fit))

    def test_no_nan(self):
        for text in (network_geometry_svg(self.net), forest_svg(self.fit), rankogram_svg(self.fit)):
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)

    def test_svg_header(self):
        text = forest_svg(self.fit)
        self.assertTrue(text.startswith('<?xml version="1.0" encoding="UTF-8"?>'))

    def test_coordinates_two_decimals(self):
        pattern = re.compile(r'(?:x|y|cx|cy|x1|y1|x2|y2|width|height|r)="(-?\d+\.\d+)"')
        for text in (network_geometry_svg(self.net), forest_svg(self.fit), rankogram_svg(self.fit)):
            for match in pattern.finditer(text):
                self.assertLessEqual(len(match.group(1).split(".")[1]), 2, match.group(0))

    def test_ampersand_escaped(self):
        text = rankogram_svg(self.fit)
        self.assertNotIn("Rücker &", text)

    def test_write_svg_creates_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "figure.svg"
            write_svg(rankogram_svg(self.fit), target)
            self.assertTrue(target.exists())
            xml.dom.minidom.parse(str(target))


class TestNetworkSVG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.text = network_geometry_svg(cls.net)

    def test_treatment_labels(self):
        for name in ("Placebo", "Drug_A", "Drug_B", "Drug_C", "Drug_D"):
            self.assertIn(name, self.text)

    def test_sample_sizes(self):
        self.assertIn("n=1320", self.text)
        self.assertIn("n=270", self.text)

    def test_edge_labels(self):
        self.assertIn("k=3", self.text)

    def test_multiarm_dashed(self):
        self.assertIn("stroke-dasharray", self.text)

    def test_multiarm_label(self):
        self.assertIn("S12", self.text)

    def test_legend(self):
        self.assertIn("Legend", self.text)

    def test_disclaimer(self):
        self.assertIn("Synthetic teaching data only", self.text)

    def test_gallery_matches(self):
        expected = (ROOT / "gallery" / "network_geometry_demo.svg").read_text(encoding="utf-8")
        self.assertEqual(expected, self.text)


class TestForestSVG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_network(load_network(ARM_CSV), model="re")
        cls.text = forest_svg(cls.fit)

    def test_title(self):
        self.assertIn("NMA forest plot vs Placebo", self.text)

    def test_pscore_column(self):
        self.assertIn("P-score", self.text)

    def test_reference_row(self):
        self.assertIn("reference", self.text)

    def test_tau2(self):
        self.assertIn("0.0442", self.text)

    def test_treatment_labels(self):
        for name in ("Drug_A", "Drug_B", "Drug_C", "Drug_D"):
            self.assertIn(name, self.text)

    def test_gallery_matches(self):
        expected = (ROOT / "gallery" / "forest_demo.svg").read_text(encoding="utf-8")
        self.assertEqual(expected, self.text)

    def test_linear_scale(self):
        fit = fit_network(load_network(ARM_CSV, measure="RD"), model="fe")
        text = forest_svg(fit)
        self.assertIn("linear scale", text)


class TestRankogramSVG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_network(load_network(ARM_CSV), model="re")
        cls.text = rankogram_svg(cls.fit)

    def test_ranks(self):
        for rank in ("#1", "#2", "#3", "#4", "#5"):
            self.assertIn(rank, self.text)

    def test_best_treatment(self):
        self.assertIn("Drug_D", self.text)

    def test_pscore_values(self):
        self.assertIn("0.9464", self.text)

    def test_title(self):
        self.assertIn("Rankogram", self.text)

    def test_gallery_matches(self):
        expected = (ROOT / "gallery" / "rankogram_demo.svg").read_text(encoding="utf-8")
        self.assertEqual(expected, self.text)

    def test_small_values_note(self):
        self.assertIn("small values are favourable", self.text)


if __name__ == "__main__":
    unittest.main()
