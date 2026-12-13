"""Tests for deterministic table and report formatting."""

from __future__ import annotations

import csv
import io
import json
import unittest

from _helpers import ARM_CSV, CONT_WIDE_CSV

from clinical_nma import fit_network, load_network, node_split
from clinical_nma.formatters import (
    estimates_csv,
    fit_report,
    heterogeneity_table,
    league_table,
    nodesplit_table,
    pscore_table,
)


class TestLeagueTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fit = fit_network(cls.net, model="re")

    def test_markdown_header(self):
        text = league_table(self.fit, "md")
        self.assertIn("| Treatment |", text)
        self.assertIn("Drug_A", text)

    def test_markdown_direct(self):
        text = league_table(self.fit, "md", show_direct=True)
        self.assertIn("Placebo", text)

    def test_latex(self):
        text = league_table(self.fit, "latex")
        self.assertIn(r"\toprule", text)
        self.assertIn(r"\bottomrule", text)
        self.assertIn(r"Drug\_A", text)

    def test_html(self):
        text = league_table(self.fit, "html")
        self.assertIn('<table class="league">', text)
        self.assertIn("<th scope=\"row\">", text)

    def test_csv_dimensions(self):
        rows = list(csv.reader(io.StringIO(league_table(self.fit, "csv"))))
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(rows[0]), 6)

    def test_json_schema(self):
        payload = json.loads(league_table(self.fit, "json", show_direct=True))
        self.assertEqual(payload["schema"], "clinical-nma/league/v1")
        self.assertEqual(payload["treatments"][0], "Placebo")

    def test_direct_cell_orientation(self):
        payload = json.loads(league_table(self.fit, "json", show_direct=True))
        upper = payload["matrix"][0][1]
        lower = payload["matrix"][1][0]
        self.assertEqual(upper["kind"], "direct")
        self.assertEqual(lower["kind"], "nma")
        self.assertGreater(upper["effect"], 1.0)
        self.assertLess(lower["effect"], 1.0)

    def test_or_back_transformed(self):
        payload = json.loads(league_table(self.fit, "json"))
        cell = payload["matrix"][1][0]
        self.assertAlmostEqual(cell["effect"], 0.61, places=2)

    def test_markdown_deterministic(self):
        self.assertEqual(league_table(self.fit, "md"), league_table(self.fit, "md"))

    def test_latex_escapes_underscore(self):
        text = league_table(self.fit, "latex")
        self.assertIn(r"Drug\_A", text)

    def test_unsupported_format(self):
        with self.assertRaises(ValueError):
            league_table(self.fit, "docx")

    def test_rd_digits(self):
        fit = fit_network(load_network(ARM_CSV, measure="RD"), model="fe")
        text = league_table(fit, "md")
        self.assertIn("(", text)

    def test_smd_linear(self):
        fit = fit_network(load_network(CONT_WIDE_CSV, measure="SMD"), model="re")
        payload = json.loads(league_table(fit, "json"))
        self.assertFalse(payload["log_scale"])


class TestReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_network(load_network(ARM_CSV), model="re")

    def test_markdown_report(self):
        text = fit_report(self.fit, "md")
        self.assertIn("network meta-analysis", text.lower())
        self.assertIn("P-score", text)
        self.assertIn("League table", text)

    def test_latex_report(self):
        text = fit_report(self.fit, "latex")
        self.assertIn(r"\documentclass", text)
        self.assertIn(r"\begin{document}", text)

    def test_html_report(self):
        text = fit_report(self.fit, "html")
        self.assertIn("<!DOCTYPE html>", text)
        self.assertIn("</html>", text)

    def test_csv_report(self):
        text = fit_report(self.fit, "csv")
        header = text.splitlines()[0]
        self.assertIn("treat1,treat2", header)

    def test_json_report(self):
        payload = json.loads(fit_report(self.fit, "json"))
        self.assertEqual(payload["schema"], "clinical-nma/v1")

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            fit_report(self.fit, "rtf")

    def test_estimates_csv_rows(self):
        rows = list(csv.reader(io.StringIO(estimates_csv(self.fit))))
        self.assertEqual(len(rows), 11)
        self.assertEqual(len(rows[0]), 11)

    def test_report_deterministic(self):
        self.assertEqual(fit_report(self.fit, "md"), fit_report(self.fit, "md"))


class TestHeterogeneity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_network(load_network(ARM_CSV), model="re")

    def test_markdown(self):
        text = heterogeneity_table(self.fit, "md")
        self.assertIn("Total", text)
        self.assertIn("Within designs", text)
        self.assertIn("Between designs", text)

    def test_csv(self):
        rows = list(csv.reader(io.StringIO(heterogeneity_table(self.fit, "csv"))))
        self.assertEqual(len(rows), 4)

    def test_json(self):
        payload = json.loads(heterogeneity_table(self.fit, "json"))
        self.assertEqual(len(payload["parts"]), 3)

    def test_html(self):
        text = heterogeneity_table(self.fit, "html")
        self.assertIn("<table", text)

    def test_latex(self):
        text = heterogeneity_table(self.fit, "latex")
        self.assertIn(r"\toprule", text)

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            heterogeneity_table(self.fit, "yaml")


class TestPscoreTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_network(load_network(ARM_CSV), model="re")

    def test_markdown(self):
        text = pscore_table(self.fit, "md")
        self.assertIn("P-score", text)
        self.assertIn("Drug_D", text)

    def test_csv(self):
        rows = list(csv.reader(io.StringIO(pscore_table(self.fit, "csv"))))
        self.assertEqual(rows[0], ["rank", "treatment", "p_score"])
        self.assertEqual(len(rows), 6)

    def test_json(self):
        payload = json.loads(pscore_table(self.fit, "json"))
        self.assertEqual(payload["ranking"][0]["treatment"], "Drug_D")

    def test_html(self):
        self.assertIn("<table", pscore_table(self.fit, "html"))

    def test_latex(self):
        self.assertIn(r"\toprule", pscore_table(self.fit, "latex"))

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            pscore_table(self.fit, "txt")


class TestNodeSplitTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fit = fit_network(cls.net, model="fe")
        cls.rows = node_split(cls.net, model="fe")

    def test_markdown(self):
        text = nodesplit_table(self.rows, self.fit, "md")
        self.assertIn("Direct", text)
        self.assertIn("Indirect", text)

    def test_json(self):
        payload = json.loads(nodesplit_table(self.rows, self.fit, "json"))
        self.assertEqual(len(payload["rows"]), len(self.rows))
        self.assertIn("analysis_diff", payload["rows"][0])

    def test_latex(self):
        self.assertIn(r"\toprule", nodesplit_table(self.rows, self.fit, "latex"))

    def test_html(self):
        self.assertIn("<table", nodesplit_table(self.rows, self.fit, "html"))

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            nodesplit_table(self.rows, self.fit, "docx")

    def test_json_deterministic(self):
        self.assertEqual(
            nodesplit_table(self.rows, self.fit, "json"),
            nodesplit_table(self.rows, self.fit, "json"),
        )


if __name__ == "__main__":
    unittest.main()
