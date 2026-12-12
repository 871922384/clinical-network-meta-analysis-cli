"""Test suite for clinical-network-meta-analysis-cli.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nma_calc import (  # noqa: E402
    NMAError,
    __version__,
    bucher_indirect,
    fit_network,
    load_network,
    load_network_rows,
    node_split,
)
from nma_calc import graph_nma, linalg  # noqa: E402
from nma_calc.formatters import fit_report, league_table, nodesplit_table  # noqa: E402
from nma_calc.stats_math import chi2_sf, fmt, norm_cdf, norm_ppf, quantize  # noqa: E402
from nma_calc.svg_plots import network_geometry_svg, pscore_forest_svg  # noqa: E402

ARM_CSV = ROOT / "data" / "network_nma_synthetic.csv"
CONTRAST_CSV = ROOT / "data" / "contrast_level_synthetic.csv"
SITEMAP_DIR = Path(
    os.environ.get("JIKEYAN_SITEMAP_DIR", "/Users/rex/code/astro_junshian/site-icon18/dist/jikeyan")
)
URL_RE = re.compile(r"https://jikeyan\.cn/[^\s\)\"'<>\]]*")


def arm_rows():
    rows = []
    with ARM_CSV.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(ln for ln in fh if not ln.lstrip().startswith("#")):
            rows.append(row)
    return rows


def contrast_rows():
    rows = []
    with CONTRAST_CSV.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(ln for ln in fh if not ln.lstrip().startswith("#")):
            rows.append(row)
    return rows


def run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "nma_calc.cli", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def repo_text_files():
    skip = {".git", "build", "dist", "__pycache__", ".ruff_cache", "node_modules"}
    out = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip for part in path.parts):
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".whl", ".pyc", ".zip"}:
            continue
        out.append(path)
    return sorted(out)


class TestLinearAlgebra(unittest.TestCase):
    def test_pinv_symmetric_inverse(self) -> None:
        a = [[2.0, 1.0], [1.0, 2.0]]
        inv = linalg.pinv_symmetric(a)
        prod = linalg.matmul(a, inv)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(prod[i][j], 1.0 if i == j else 0.0, places=12)

    def test_pinv_symmetric_singular(self) -> None:
        a = [[1.0, 1.0], [1.0, 1.0]]
        pinv = linalg.pinv_symmetric(a)
        recon = linalg.matmul(linalg.matmul(a, pinv), a)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(recon[i][j], a[i][j], places=12)

    def test_general_pinv_rectangular(self) -> None:
        a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        pinv = linalg.pinv(a)
        recon = linalg.matmul(linalg.matmul(a, pinv), a)
        for i in range(3):
            for j in range(2):
                self.assertAlmostEqual(recon[i][j], a[i][j], places=10)

    def test_svd_reconstructs(self) -> None:
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]
        u, s, vt = linalg.svd(a)
        for i in range(3):
            for j in range(3):
                value = sum(u[i][k] * s[k] * vt[k][j] for k in range(3))
                self.assertAlmostEqual(value, a[i][j], places=10)

    def test_eigh_reconstructs(self) -> None:
        a = [[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, 5.0]]
        vals, vecs = linalg.eigh(a)
        for i in range(3):
            for j in range(3):
                value = sum(vecs[i][k] * vals[k] * vecs[j][k] for k in range(3))
                self.assertAlmostEqual(value, a[i][j], places=10)


class TestStatsMath(unittest.TestCase):
    def test_ppf_reference_values(self) -> None:
        cases = {
            0.5: 0.0,
            0.975: 1.959963984540054,
            0.025: -1.959963984540054,
            0.001: -3.090232306167813,
            1e-10: -6.361340902404056,
        }
        for p, expected in cases.items():
            self.assertAlmostEqual(norm_ppf(p), expected, places=12)

    def test_round_trip(self) -> None:
        for p in (1e-8, 0.01, 0.2, 0.5, 0.9, 0.999):
            self.assertAlmostEqual(norm_cdf(norm_ppf(p)), p, places=12)

    def test_chi2_tail(self) -> None:
        self.assertAlmostEqual(chi2_sf(3.841458820694124, 1), 0.05, places=12)
        self.assertAlmostEqual(chi2_sf(0.0, 4), 1.0, places=15)
        self.assertAlmostEqual(chi2_sf(9.487729036781154, 4), 0.05, places=12)

    def test_quantize(self) -> None:
        self.assertEqual(quantize(0.0), 0.0)
        self.assertEqual(quantize(float("inf")), None)
        self.assertEqual(quantize(1.234567890123456), 1.23456789012)
        self.assertEqual(fmt(-0.0001, 2), "0.00")


class TestNetwork(unittest.TestCase):
    def test_demo_network_shape(self) -> None:
        net = load_network(ARM_CSV)
        self.assertEqual(net.K, 5)
        self.assertEqual(net.n_studies, 12)
        self.assertEqual(net.n_comparisons, 14)
        self.assertEqual(net.multi_arm_studies, ["S12"])
        self.assertEqual(len(net.edge_studies), 8)
        self.assertEqual(net.reference, "Placebo")
        self.assertEqual(net.treatments[0], "Placebo")

    def test_disconnected_network_is_rejected(self) -> None:
        rows = [
            {"study": "A", "treat1": "T1", "treat2": "T2", "effect": "0.1", "se": "0.2"},
            {"study": "B", "treat1": "T3", "treat2": "T4", "effect": "0.1", "se": "0.2"},
        ]
        with self.assertRaises(NMAError):
            load_network_rows(rows)

    def test_missing_reference_is_rejected(self) -> None:
        with self.assertRaises(NMAError):
            load_network(ARM_CSV, reference="Drug_Z")

    def test_bad_csv_layout(self) -> None:
        with self.assertRaises(NMAError):
            load_network_rows([{"foo": "1", "bar": "2"}])

    def test_zero_cell_continuity_correction(self) -> None:
        rows = [
            {"study": "Z1", "treat": "A", "events": "0", "n": "50"},
            {"study": "Z1", "treat": "B", "events": "10", "n": "50"},
        ]
        net = load_network_rows(rows)
        effect = net.blocks[0].contrasts[0].effect
        self.assertTrue(math.isfinite(effect))
        self.assertLess(effect, 0.0)


class TestMultiArm(unittest.TestCase):
    def setUp(self) -> None:
        self.net = load_network(ARM_CSV)

    def test_adjustment_matches_r_netmeta_values(self) -> None:
        block = next(b for b in self.net.blocks if b.study == "S12")
        self.assertEqual(block.arms, ("Drug_A", "Drug_C", "Placebo"))
        adjusted = graph_nma.adjust_multiarm(block.variances, block.k)
        expected = [0.11656979, 0.08431712, 0.09081356]
        for got, want in zip(adjusted, expected):
            self.assertAlmostEqual(got, want, places=8)

    def test_adjustment_inflates_edges(self) -> None:
        block = next(b for b in self.net.blocks if b.study == "S12")
        adjusted = graph_nma.adjust_multiarm(block.variances, block.k)
        for raw, adj in zip(block.variances, adjusted):
            self.assertGreater(adj, raw)

    def test_dof_uses_independent_contrasts(self) -> None:
        fit = fit_network(self.net, model="fe")
        # 14 pairwise rows minus one redundant contrast for the 3-arm trial,
        # but the residual df is 13 - (K - 1) = 9.
        self.assertEqual(fit.df, 9)

    def test_naive_independence_would_double_count(self) -> None:
        blocks = list(self.net.blocks)
        raw = [list(b.variances) for b in blocks]
        x, y, w, _ = graph_nma._stack(self.net, raw)
        naive = graph_nma._wls(x, y, w, self.net.K)
        fit = fit_network(self.net, model="fe")
        self.assertGreater(abs(naive.q - fit.Q), 0.2)

    def test_arm_level_and_contrast_level_agree(self) -> None:
        a = fit_network(load_network(ARM_CSV), model="re")
        b = fit_network(load_network(CONTRAST_CSV), model="re")
        self.assertAlmostEqual(a.tau2, b.tau2, places=11)
        self.assertAlmostEqual(a.Q, b.Q, places=10)
        for name in a.treatments:
            self.assertAlmostEqual(a.theta[name], b.theta[name], places=11)
            self.assertAlmostEqual(a.pscores[name], b.pscores[name], places=10)


class TestFit(unittest.TestCase):
    def setUp(self) -> None:
        self.net = load_network(ARM_CSV)
        self.fe = fit_network(self.net, model="fe")
        self.re = fit_network(self.net, model="re")

    def test_reference_values(self) -> None:
        self.assertAlmostEqual(self.re.tau2, 0.044178224425813, places=13)
        self.assertAlmostEqual(self.fe.Q, 14.2253002679895, places=11)
        self.assertAlmostEqual(self.fe.Q_within, 6.903297982163117, places=10)
        self.assertAlmostEqual(self.fe.Q_between, 7.322002285826386, places=10)

    def test_q_decomposition_identity(self) -> None:
        for fit in (self.fe, self.re):
            self.assertAlmostEqual(fit.Q, fit.Q_within + fit.Q_between, places=12)
            self.assertEqual(fit.df, fit.df_within + fit.df_between)

    def test_p_scores(self) -> None:
        for fit in (self.fe, self.re):
            self.assertAlmostEqual(sum(fit.pscores.values()), self.net.K / 2.0, places=12)
            for value in fit.pscores.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
        ranking = [name for _, name, _ in self.re.p_score_rows()]
        self.assertEqual(ranking[0], "Drug_D")
        self.assertEqual(ranking[-1], "Placebo")

    def test_small_values_direction(self) -> None:
        flip = fit_network(self.net, model="re", small_values="bad")
        for name in self.net.treatments:
            self.assertAlmostEqual(flip.pscores[name], 1.0 - self.re.pscores[name], places=12)

    def test_confidence_intervals_are_ordered(self) -> None:
        for i, a in enumerate(self.re.treatments):
            for b in self.re.treatments[i + 1 :]:
                effect, se, low, high = self.re.estimate(a, b)
                self.assertLess(low, effect)
                self.assertLess(effect, high)
                self.assertGreater(se, 0.0)

    def test_tau2_zero_when_q_below_df(self) -> None:
        rows = [
            {"study": f"S{i}", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "0.2"}
            for i in range(4)
        ]
        fit = fit_network(load_network_rows(rows), model="re")
        self.assertEqual(fit.tau2, 0.0)

    def test_fit_report_formats(self) -> None:
        for fmt in ("md", "latex", "html"):
            text = fit_report(self.re, fmt)
            self.assertIn("network", text.lower())
            self.assertIn("P-score", text)
        self.assertEqual(json.loads(fit_report(self.re, "json"))["schema"], "nma-calc/v1")
        self.assertIn("treat1,treat2,model", fit_report(self.re, "csv").splitlines()[0])


class TestLeague(unittest.TestCase):
    def setUp(self) -> None:
        self.net = load_network(ARM_CSV)
        self.fit = fit_network(self.net, model="re")

    def test_formats(self) -> None:
        md = league_table(self.fit, output_format="md", show_direct=True)
        self.assertIn("| Treatment |", md)
        self.assertIn("Drug_A", md)
        latex = league_table(self.fit, output_format="latex")
        self.assertIn(r"\toprule", latex)
        self.assertIn(r"\bottomrule", latex)
        html = league_table(self.fit, output_format="html")
        self.assertIn('<table class="league">', html)
        rows = list(csv.reader(io.StringIO(league_table(self.fit, output_format="csv"))))
        self.assertEqual(len(rows), 6)
        payload = json.loads(league_table(self.fit, output_format="json", show_direct=True))
        self.assertEqual(payload["treatments"][0], "Placebo")

    def test_direct_cell_orientation(self) -> None:
        payload = json.loads(league_table(self.fit, output_format="json", show_direct=True))
        cell = payload["matrix"][0][1]  # Placebo vs Drug_A
        self.assertEqual(cell["kind"], "direct")
        self.assertGreater(cell["effect"], 1.0)  # placebo has more events than drug A
        lower = payload["matrix"][1][0]
        self.assertEqual(lower["kind"], "nma")
        self.assertLess(lower["effect"], 1.0)


class TestNodeSplit(unittest.TestCase):
    def setUp(self) -> None:
        self.net = load_network(ARM_CSV)

    def test_demo_values_match_netmeta(self) -> None:
        rows = {f"{r.treat1}|{r.treat2}": r for r in node_split(self.net, model="fe")}
        self.assertEqual(len(rows), 8)
        row = rows["Drug_A|Placebo"]
        self.assertAlmostEqual(row.studies, 3, places=12)
        self.assertAlmostEqual(row.direct, -0.655020156, places=8)
        self.assertAlmostEqual(row.indirect, -0.196086885, places=8)
        self.assertAlmostEqual(row.diff, -0.458933271, places=8)
        self.assertAlmostEqual(row.p, 0.08003096, places=7)

    def test_consistent_network_has_zero_difference(self) -> None:
        rows = [
            {"study": "X", "treat1": "A", "treat2": "B", "effect": "1.0", "se": "0.2"},
            {"study": "Y", "treat1": "A", "treat2": "C", "effect": "1.5", "se": "0.25"},
            {"study": "Z", "treat1": "B", "treat2": "C", "effect": "0.5", "se": "0.3"},
        ]
        net = load_network_rows(rows)
        for model in ("fe", "re"):
            for row in node_split(net, model=model):
                self.assertAlmostEqual(row.diff, 0.0, places=12)

    def test_bucher_triangle_closed_form(self) -> None:
        rows = [
            {"study": "X", "treat1": "A", "treat2": "B", "effect": "1.0", "se": "0.2"},
            {"study": "Y", "treat1": "A", "treat2": "C", "effect": "1.5", "se": "0.25"},
            {"study": "Z", "treat1": "B", "treat2": "C", "effect": "0.7", "se": "0.3"},
        ]
        net = load_network_rows(rows)
        expected_effect, expected_se = bucher_indirect((1.0, 0.2), (1.5, 0.25), (0.7, 0.3))
        self.assertAlmostEqual(expected_effect, 0.8, places=14)
        self.assertAlmostEqual(expected_se, math.sqrt(0.25 ** 2 + 0.3 ** 2), places=14)
        row = next(r for r in node_split(net, model="fe") if (r.treat1, r.treat2) == ("A", "B"))
        self.assertAlmostEqual(row.indirect, expected_effect, places=12)
        self.assertAlmostEqual(row.se_indirect, expected_se, places=12)
        self.assertAlmostEqual(row.diff, 1.0 - expected_effect, places=12)

    def test_nodesplit_table(self) -> None:
        fit = fit_network(self.net, model="fe")
        rows = node_split(self.net, model="fe")
        md = nodesplit_table(rows, fit, "md")
        self.assertIn("Direct", md)
        payload = json.loads(nodesplit_table(rows, fit, "json"))
        self.assertEqual(len(payload["rows"]), 8)
        self.assertIn("log_diff", payload["rows"][0])


class TestSVG(unittest.TestCase):
    def setUp(self) -> None:
        self.net = load_network(ARM_CSV)
        self.fit = fit_network(self.net, model="re")

    def test_well_formed(self) -> None:
        for text in (network_geometry_svg(self.net), pscore_forest_svg(self.fit)):
            dom = xml.dom.minidom.parseString(text)
            self.assertEqual(dom.documentElement.tagName, "svg")

    def test_byte_deterministic(self) -> None:
        self.assertEqual(network_geometry_svg(self.net), network_geometry_svg(self.net))
        self.assertEqual(pscore_forest_svg(self.fit), pscore_forest_svg(self.fit))
        for name, text in (
            ("network_geometry_demo.svg", network_geometry_svg(self.net)),
            ("pscore_forest_demo.svg", pscore_forest_svg(self.fit)),
        ):
            self.assertEqual((ROOT / "gallery" / name).read_text(encoding="utf-8"), text)

    def test_content(self) -> None:
        svg = network_geometry_svg(self.net)
        for label in ("Placebo", "Drug_A", "Drug_D", "k=3", "multi-arm", "S12"):
            self.assertIn(label, svg)
        forest = pscore_forest_svg(self.fit)
        self.assertIn("P-score", forest)
        self.assertIn("Drug_D", forest)


class TestCLI(unittest.TestCase):
    def test_version(self) -> None:
        result = run_cli("--version")
        self.assertEqual(result.returncode, 0)
        self.assertIn(__version__, result.stdout)

    def test_fit_all_formats(self) -> None:
        for fmt in ("md", "latex", "html", "csv", "json"):
            result = run_cli("fit", str(ARM_CSV), "--format", fmt)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertGreater(len(result.stdout), 50)

    def test_fit_writes_svgs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            net_svg = Path(tmp) / "net.svg"
            forest_svg = Path(tmp) / "forest.svg"
            result = run_cli(
                "fit", str(ARM_CSV), "--format", "json",
                "--network-svg", str(net_svg), "--forest-svg", str(forest_svg),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(net_svg.exists())
            self.assertTrue(forest_svg.exists())
            xml.dom.minidom.parse(str(net_svg))

    def test_league_and_nodesplit(self) -> None:
        result = run_cli("league", str(ARM_CSV), "--exp", "--format", "md")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| Treatment |", result.stdout)
        result = run_cli("nodesplit", str(ARM_CSV), "--model", "fe", "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)["rows"]), 8)

    def test_errors_exit_2(self) -> None:
        result = run_cli("fit", "/tmp/does-not-exist-nma.csv")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not found", result.stderr)

    def test_json_is_deterministic_and_quantized(self) -> None:
        first = run_cli("fit", str(ARM_CSV), "--format", "json")
        second = run_cli("fit", str(ARM_CSV), "--format", "json")
        self.assertEqual(first.stdout, second.stdout)
        self.assertIn('"tau2": 0.0441782244258', first.stdout)


class TestSyntheticData(unittest.TestCase):
    def test_marker(self) -> None:
        for path in (ARM_CSV, CONTRAST_CSV):
            text = path.read_text(encoding="utf-8")
            self.assertIn("synthetic_demo_only", text)

    def test_counts(self) -> None:
        rows = arm_rows()
        self.assertEqual(len({r["study"] for r in rows}), 12)
        self.assertEqual(len(rows), 25)
        contrasts = contrast_rows()
        self.assertEqual(len(contrasts), 14)
        self.assertEqual(len({r["study"] for r in contrasts}), 12)
        s12 = [r for r in contrasts if r["study"] == "S12"]
        self.assertEqual(len(s12), 3)


@unittest.skipUnless(SITEMAP_DIR.exists(), "local jikeyan sitemap not available")
class TestJikeyanUrls(unittest.TestCase):
    @staticmethod
    def sitemap_urls() -> set[str]:
        found: set[str] = set()
        for path in sorted(SITEMAP_DIR.glob("sitemap-*.xml")):
            text = path.read_text(encoding="utf-8", errors="replace")
            found.update(re.findall(r"<loc>([^<]+)</loc>", text))
        return found

    def test_every_url_exists(self) -> None:
        known = self.sitemap_urls()
        self.assertGreater(len(known), 50000)
        bad = []
        for path in repo_text_files():
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for url in URL_RE.findall(text):
                url = url.rstrip(".,;")
                if url not in known:
                    bad.append((str(path.relative_to(ROOT)), url))
        self.assertEqual(bad, [], f"{len(bad)} dead jikeyan.cn URLs: {bad[:10]}")

    def test_readme_has_links(self) -> None:
        urls = URL_RE.findall((ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertGreater(len(urls), 8)


class TestCompliance(unittest.TestCase):
    BANNED = [
        (r"(?i)\bSCI-?Hub\b", "piracy/paywall bypass"),
        (r"(?i)\bzotero\b", "Zotero endorsement"),
        (r"(?i)\bJCR\b", "JCR quartile claim"),
        (r"中科院(分区|文献情报)", "CAS partition claim"),
        (r"(?i)impact\s+factor\s*(of|=|:|is)?\s*\d", "impact factor value"),
        (r"(?i)影响因子\s*(为|是|=|:)?\s*\d", "impact factor value"),
        (r"(?i)\b(salary|pay\s*scale|compensation\s+package)\b", "salary content"),
        (r"工资|薪酬|待遇", "salary content"),
        (r"(?i)officially\s+endorsed\s+by\s+(the\s+)?hospital", "hospital endorsement"),
        (r"医院官方(背书|推荐)", "hospital endorsement"),
        (r"(?i)\bdiagnose\s+(and|&)\s+treat\b", "clinical advice"),
        (r"(?i)\bprescribe\s+(this|the)\s+drug\b", "drug recommendation"),
    ]

    def test_no_banned_patterns(self) -> None:
        hits = []
        for path in repo_text_files():
            if path.name == "test_nma_calc.py":
                continue  # the banned-pattern list itself contains the patterns
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pattern, label in self.BANNED:
                for match in re.finditer(pattern, text):
                    line = text.count("\n", 0, match.start()) + 1
                    hits.append((str(path.relative_to(ROOT)), line, label))
        self.assertEqual(hits, [], f"compliance hits: {hits[:10]}")


@unittest.skipUnless(shutil.which("Rscript"), "Rscript not available")
class TestRCrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.json_path = Path(cls.tmpdir) / "r_reference.json"
        script = ROOT / "examples" / "r_nma_cross_check.R"
        result = subprocess.run(
            ["Rscript", str(script), str(ARM_CSV), str(cls.json_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AssertionError(f"R cross-check failed:\n{result.stdout}\n{result.stderr}")
        cls.reference = json.loads(cls.json_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_r_version(self) -> None:
        self.assertIn("4.6.1", self.reference["r_version"])

    def test_global_quantities(self) -> None:
        net = load_network(ARM_CSV)
        fe = fit_network(net, model="fe")
        re = fit_network(net, model="re")
        self.assertAlmostEqual(self.reference["tau2"], re.tau2, places=10)
        self.assertAlmostEqual(self.reference["Q"], fe.Q, places=10)
        self.assertAlmostEqual(self.reference["Q_within"], fe.Q_within, places=10)
        self.assertAlmostEqual(self.reference["Q_between"], fe.Q_between, places=10)
        self.assertEqual(self.reference["df_Q"], fe.df)

    def test_estimates(self) -> None:
        net = load_network(ARM_CSV)
        fe = fit_network(net, model="fe")
        re = fit_network(net, model="re")
        for name in fe.treatments:
            self.assertAlmostEqual(self.reference["theta_fe"][name], fe.theta[name], places=10)
            self.assertAlmostEqual(self.reference["theta_re"][name], re.theta[name], places=10)
            self.assertAlmostEqual(self.reference["pscore_fe"][name], fe.pscores[name], places=10)
            self.assertAlmostEqual(self.reference["pscore_re"][name], re.pscores[name], places=10)

    def test_nodesplit(self) -> None:
        net = load_network(ARM_CSV)
        rows = {(r.treat1, r.treat2): r for r in node_split(net, model="fe")}
        self.assertEqual(len(self.reference["nodesplit_fe"]), len(rows))
        for item in self.reference["nodesplit_fe"]:
            key = (item["treat1"], item["treat2"])
            self.assertIn(key, rows)
            got = rows[key]
            self.assertAlmostEqual(item["direct"], got.direct, places=10)
            self.assertAlmostEqual(item["indirect"], got.indirect, places=10)
            self.assertAlmostEqual(item["diff"], got.diff, places=10)
            self.assertAlmostEqual(item["p"], got.p, places=10)


if __name__ == "__main__":
    unittest.main()
