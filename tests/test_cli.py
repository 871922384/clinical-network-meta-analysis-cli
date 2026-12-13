"""End-to-end tests for the clinical-nma command line interface."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

from _helpers import ARM_CSV, CONT_WIDE_CSV, ROOT, run_cli

from clinical_nma import __version__


class TestCLIBasics(unittest.TestCase):
    def test_version(self):
        result = run_cli("--version")
        self.assertEqual(result.returncode, 0)
        self.assertIn(__version__, result.stdout)

    def test_help(self):
        result = run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("network meta-analysis", result.stdout.lower())

    def test_no_command(self):
        result = run_cli()
        self.assertEqual(result.returncode, 2)

    def test_unknown_command(self):
        result = run_cli("bogus")
        self.assertEqual(result.returncode, 2)


class TestFitCommand(unittest.TestCase):
    def test_markdown(self):
        result = run_cli("fit", str(ARM_CSV), "--format", "md")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("P-score", result.stdout)

    def test_latex(self):
        result = run_cli("fit", str(ARM_CSV), "--format", "latex")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(r"\documentclass", result.stdout)

    def test_html(self):
        result = run_cli("fit", str(ARM_CSV), "--format", "html")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("<!DOCTYPE html>", result.stdout)

    def test_csv(self):
        result = run_cli("fit", str(ARM_CSV), "--format", "csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("treat1,treat2", result.stdout)

    def test_json(self):
        result = run_cli("fit", str(ARM_CSV), "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["schema"], "clinical-nma/v1")

    def test_json_deterministic(self):
        first = run_cli("fit", str(ARM_CSV), "--format", "json")
        second = run_cli("fit", str(ARM_CSV), "--format", "json")
        self.assertEqual(first.stdout, second.stdout)

    def test_writes_three_svgs(self):
        with tempfile.TemporaryDirectory() as tmp:
            net = Path(tmp) / "net.svg"
            forest = Path(tmp) / "forest.svg"
            rank = Path(tmp) / "rank.svg"
            result = run_cli(
                "fit", str(ARM_CSV), "--format", "json",
                "--network-svg", str(net),
                "--forest-svg", str(forest),
                "--rankogram-svg", str(rank),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in (net, forest, rank):
                self.assertTrue(path.exists())
                xml.dom.minidom.parse(str(path))

    def test_custom_reference(self):
        result = run_cli("fit", str(ARM_CSV), "--reference", "Drug_B", "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["reference"], "Drug_B")

    def test_smd(self):
        result = run_cli("fit", str(CONT_WIDE_CSV), "--measure", "SMD", "--format", "md")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Hedges", result.stdout)

    def test_methods_flag(self):
        result = run_cli("fit", str(ARM_CSV), "--methods")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("## Methods", result.stdout)
        self.assertIn("Rücker", result.stdout)

    def test_data_note(self):
        result = run_cli("fit", str(ARM_CSV), "--methods", "--data-note", "Only synthetic data were used")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Only synthetic data were used.", result.stdout)

    def test_exp_flag(self):
        result = run_cli("fit", str(ARM_CSV), "--exp", "--format", "md")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("direct estimate", result.stdout.lower())

    def test_fe_model(self):
        result = run_cli("fit", str(ARM_CSV), "--model", "fe", "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["model"], "fe")


class TestOtherCommands(unittest.TestCase):
    def test_league(self):
        result = run_cli("league", str(ARM_CSV), "--format", "csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("treatment,Placebo", result.stdout)

    def test_league_exp(self):
        result = run_cli("league", str(ARM_CSV), "--exp", "--format", "md")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| Treatment |", result.stdout)

    def test_nodesplit(self):
        result = run_cli("nodesplit", str(ARM_CSV), "--model", "fe", "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["schema"], "clinical-nma/nodesplit/v1")
        self.assertEqual(len(payload["rows"]), 8)

    def test_methods_command(self):
        result = run_cli("methods", str(ARM_CSV))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("frequentist", result.stdout)
        self.assertIn("τ²", result.stdout)

    def test_methods_references(self):
        result = run_cli("methods", str(ARM_CSV), "--references")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("## References", result.stdout)
        self.assertIn("10.1002/jrsm.1058", result.stdout)

    def test_diagnostics_json(self):
        result = run_cli("diagnostics", str(ARM_CSV), "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["connectivity"]["connected"])

    def test_diagnostics_markdown(self):
        result = run_cli("diagnostics", str(ARM_CSV))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Connected", result.stdout)

    def test_diagnostics_csv(self):
        result = run_cli("diagnostics", str(ARM_CSV), "--format", "csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("field,value", result.stdout)


class TestCLIErrors(unittest.TestCase):
    def test_missing_file(self):
        result = run_cli("fit", "/tmp/definitely-missing-nma.csv")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not found", result.stderr)

    def test_invalid_measure(self):
        result = run_cli("fit", str(ARM_CSV), "--measure", "OR", "--model", "fe")
        self.assertEqual(result.returncode, 0)
        result = run_cli("fit", str(ARM_CSV), "--measure", "SMD")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not compatible", result.stderr)

    def test_disconnected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text(
                "studlab,treat1,treat2,TE,seTE\n"
                "S1,A,B,0.1,0.2\n"
                "S2,C,D,0.1,0.2\n",
                encoding="utf-8",
            )
            result = run_cli("fit", str(path))
            self.assertEqual(result.returncode, 2)
            self.assertIn("disconnected", result.stderr)

    def test_invalid_reference(self):
        result = run_cli("fit", str(ARM_CSV), "--reference", "Drug_Z")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not in the network", result.stderr)


if __name__ == "__main__":
    unittest.main()
