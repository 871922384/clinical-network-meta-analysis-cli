"""Tests for the methods-paragraph generator."""

from __future__ import annotations

import unittest

from _helpers import ARM_CSV

from clinical_nma import fit_network, load_network, method_references, methods_paragraph, node_split
from clinical_nma.methods import METHOD_REFERENCES


class TestMethodsParagraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fit = fit_network(cls.net, model="re")
        cls.text = methods_paragraph(cls.fit, version="1.0.0")

    def test_mentions_treatments(self):
        self.assertIn("5 treatments", self.text)

    def test_mentions_studies(self):
        self.assertIn("12 studies", self.text)

    def test_mentions_comparisons(self):
        self.assertIn("14 pairwise comparisons", self.text)

    def test_mentions_tau2(self):
        self.assertIn("0.044178", self.text)

    def test_mentions_q_total(self):
        self.assertIn("Q = 14.225", self.text)

    def test_mentions_q_within(self):
        self.assertIn("Within-design heterogeneity was Q = 6.903", self.text)

    def test_mentions_q_between(self):
        self.assertIn("between-design inconsistency was Q = 7.322", self.text)

    def test_mentions_best_treatment(self):
        self.assertIn("Drug_D", self.text)
        self.assertIn("0.9464", self.text)

    def test_mentions_software_version(self):
        self.assertIn("clinical-nma 1.0.0", self.text)

    def test_mentions_multarm(self):
        self.assertIn("1 multi-arm trial was down-weighted", self.text)

    def test_random_effects_wording(self):
        self.assertIn("random-effects model", self.text)

    def test_fixed_effects_wording(self):
        fe = fit_network(self.net, model="fe")
        self.assertIn("common-effect", methods_paragraph(fe))

    def test_nodesplit_optional(self):
        rows = node_split(self.net, model="fe")
        text = methods_paragraph(self.fit, nodesplit=rows)
        self.assertIn("node-splitting", text)
        self.assertIn(f"{len(rows)} comparisons", text)

    def test_nodesplit_empty(self):
        text = methods_paragraph(self.fit, nodesplit=[])
        self.assertIn("not applicable", text)

    def test_data_note(self):
        text = methods_paragraph(self.fit, data_note="All data were synthetic")
        self.assertIn("All data were synthetic.", text)

    def test_deterministic(self):
        self.assertEqual(self.text, methods_paragraph(self.fit, version="1.0.0"))

    def test_no_clinical_advice(self):
        lowered = self.text.lower()
        for phrase in ("should prescribe", "we recommend treating", "diagnose or treat"):
            self.assertNotIn(phrase, lowered)

    def test_has_no_placeholder(self):
        for token in ("TODO", "TBD", "XXX", "{", "}"):
            self.assertNotIn(token, self.text)


class TestReferences(unittest.TestCase):
    def test_count(self):
        self.assertEqual(len(METHOD_REFERENCES), 2)

    def test_rucker_2012_doi(self):
        self.assertIn("10.1002/jrsm.1058", METHOD_REFERENCES[0])

    def test_rucker_2015_doi(self):
        self.assertIn("10.1186/s12874-015-0060-8", METHOD_REFERENCES[1])

    def test_numbered_output(self):
        text = method_references()
        self.assertTrue(text.startswith("1. "))
        self.assertIn("\n2. ", text)


if __name__ == "__main__":
    unittest.main()
