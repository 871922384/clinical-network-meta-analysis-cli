"""Cross-check the Python engine against the independent R implementation."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from _helpers import ARM_CSV, ROOT

from clinical_nma import fit_network, load_network, node_split


@unittest.skipUnless(shutil.which("Rscript"), "Rscript is not available")
class TestRCrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp()
        cls.json_path = Path(cls.tmpdir) / "r_reference.json"
        script = ROOT / "tests" / "r_verify.R"
        result = subprocess.run(
            ["Rscript", str(script), str(ARM_CSV), str(cls.json_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AssertionError(f"R verification failed:\n{result.stdout}\n{result.stderr}")
        cls.log = result.stdout
        cls.reference = json.loads(cls.json_path.read_text(encoding="utf-8"))
        cls.net = load_network(ARM_CSV)
        cls.fe = fit_network(cls.net, model="fe")
        cls.re = fit_network(cls.net, model="re")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_r_version(self):
        self.assertIn("4.6", self.reference["r_version"])

    def test_netmeta_available(self):
        if self.reference["netmeta_version"] is None:
            self.skipTest("netmeta is not installed; base-R verification still ran")
        self.assertIsNotNone(self.reference["netmeta_version"])

    def test_netmeta_precision(self):
        if self.reference["netmeta_max_abs_diff"] is None:
            self.skipTest("netmeta is not installed")
        self.assertLessEqual(self.reference["netmeta_max_abs_diff"], 1e-8)

    def test_tau2(self):
        self.assertAlmostEqual(self.reference["tau2"], self.re.tau2, places=10)

    def test_total_q(self):
        self.assertAlmostEqual(self.reference["Q"], self.fe.Q, places=10)

    def test_q_within(self):
        self.assertAlmostEqual(self.reference["Q_within"], self.fe.Q_within, places=10)

    def test_q_between(self):
        self.assertAlmostEqual(self.reference["Q_between"], self.fe.Q_between, places=10)

    def test_degrees_of_freedom(self):
        self.assertEqual(self.reference["df_Q"], self.fe.df)
        self.assertEqual(self.reference["df_within"], self.fe.df_within)
        self.assertEqual(self.reference["df_between"], self.fe.df_between)

    def test_theta_fe(self):
        for name in self.fe.treatments:
            self.assertAlmostEqual(self.reference["theta_fe"][name], self.fe.theta[name], places=10)

    def test_theta_re(self):
        for name in self.re.treatments:
            self.assertAlmostEqual(self.reference["theta_re"][name], self.re.theta[name], places=10)

    def test_pscore_fe(self):
        for name in self.fe.treatments:
            self.assertAlmostEqual(self.reference["pscore_fe"][name], self.fe.pscores[name], places=10)

    def test_pscore_re(self):
        for name in self.re.treatments:
            self.assertAlmostEqual(self.reference["pscore_re"][name], self.re.pscores[name], places=10)

    def test_nodesplit_fe(self):
        rows = {(r.treat1, r.treat2): r for r in node_split(self.net, model="fe")}
        for item in self.reference["nodesplit_fe"]:
            key = (item["treat1"], item["treat2"])
            self.assertIn(key, rows)
            got = rows[key]
            self.assertAlmostEqual(item["direct"], got.direct, places=10)
            self.assertAlmostEqual(item["indirect"], got.indirect, places=10)
            self.assertAlmostEqual(item["diff"], got.diff, places=10)
            self.assertAlmostEqual(item["p"], got.p, places=10)

    def test_committed_reference_matches(self):
        committed = json.loads((ROOT / "tests" / "r_reference_nma.json").read_text(encoding="utf-8"))
        self.assertEqual(committed["treatments"], self.reference["treatments"])
        self.assertAlmostEqual(committed["tau2"], self.reference["tau2"], places=12)


if __name__ == "__main__":
    unittest.main()
