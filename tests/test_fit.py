"""Tests for the graph-theoretical fitting engine."""

from __future__ import annotations

import json
import math
import unittest

from _helpers import (
    ARM_CSV,
    CONTRAST_CSV,
    CONT_LONG_CSV,
    CONT_WIDE_CSV,
    ROOT,
    WIDE_BINARY_CSV,
)

from clinical_nma import (
    NMAError,
    adjust_multiarm,
    bucher_indirect,
    fit_network,
    fit_payload,
    league_payload,
    load_network,
    load_network_rows,
    node_split,
)


class TestReferenceFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fe = fit_network(cls.net, model="fe")
        cls.re = fit_network(cls.net, model="re")

    def test_tau2(self):
        self.assertAlmostEqual(self.re.tau2, 0.044178224425813, places=13)

    def test_total_q(self):
        self.assertAlmostEqual(self.fe.Q, 14.2253002679895, places=11)

    def test_q_within(self):
        self.assertAlmostEqual(self.fe.Q_within, 6.903297982163117, places=10)

    def test_q_between(self):
        self.assertAlmostEqual(self.fe.Q_between, 7.322002285826386, places=10)

    def test_degrees_of_freedom(self):
        self.assertEqual(self.fe.df, 9)
        self.assertEqual(self.fe.df_within, 3)
        self.assertEqual(self.fe.df_between, 6)

    def test_q_decomposition_identity(self):
        for fit in (self.fe, self.re):
            self.assertAlmostEqual(fit.Q, fit.Q_within + fit.Q_between, places=12)
            self.assertEqual(fit.df, fit.df_within + fit.df_between)

    def test_i2_total(self):
        self.assertAlmostEqual(self.fe.I2, (self.fe.Q - self.fe.df) / self.fe.Q, places=13)

    def test_i2_within(self):
        self.assertAlmostEqual(
            self.fe.I2_within, (self.fe.Q_within - self.fe.df_within) / self.fe.Q_within, places=13
        )

    def test_i2_between(self):
        self.assertAlmostEqual(
            self.fe.I2_between, (self.fe.Q_between - self.fe.df_between) / self.fe.Q_between, places=13
        )

    def test_p_values_in_range(self):
        for p in (self.fe.p_Q, self.fe.p_within, self.fe.p_between):
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_theta_centred_on_reference(self):
        self.assertEqual(self.re.theta["Placebo"], 0.0)
        self.assertEqual(self.fe.theta["Placebo"], 0.0)

    def test_theta_drug_a(self):
        self.assertAlmostEqual(self.re.theta["Drug_A"], -0.5013213502525797, places=12)

    def test_theta_drug_d(self):
        self.assertAlmostEqual(self.re.theta["Drug_D"], -1.0410198347091013, places=12)

    def test_pscores_reference(self):
        expected = {
            "Placebo": 0.0015333435985686059,
            "Drug_A": 0.47837695785448775,
            "Drug_B": 0.37548586531754635,
            "Drug_C": 0.6981691124849667,
            "Drug_D": 0.9464347207444306,
        }
        for name, value in expected.items():
            self.assertAlmostEqual(self.re.pscores[name], value, places=12)

    def test_pscores_bounds(self):
        for fit in (self.fe, self.re):
            for value in fit.pscores.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_pscores_sum(self):
        for fit in (self.fe, self.re):
            self.assertAlmostEqual(sum(fit.pscores.values()), self.net.K / 2.0, places=12)

    def test_pscore_ranking(self):
        ranking = [name for _, name, _ in self.re.p_score_rows()]
        self.assertEqual(ranking[0], "Drug_D")
        self.assertEqual(ranking[-1], "Placebo")

    def test_small_values_flip(self):
        flip = fit_network(self.net, model="re", small_values="bad")
        for name in self.net.treatments:
            self.assertAlmostEqual(flip.pscores[name], 1.0 - self.re.pscores[name], places=12)

    def test_tau_method(self):
        self.assertIn("DerSimonian", self.re.tau_method)

    def test_q_parts(self):
        parts = self.re.q_parts()
        self.assertEqual([p.label for p in parts], ["Total", "Within designs", "Between designs"])


class TestEstimates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fit = fit_network(cls.net, model="re")

    def test_estimate_known(self):
        effect, se, low, high = self.fit.estimate("Drug_A", "Placebo")
        self.assertAlmostEqual(effect, -0.5013213502525797, places=12)
        self.assertAlmostEqual(se, 0.15852347026645058, places=12)
        self.assertLess(low, effect)
        self.assertGreater(high, effect)

    def test_ci_ordered_all_pairs(self):
        for i, a in enumerate(self.fit.treatments):
            for b in self.fit.treatments[i + 1:]:
                effect, se, low, high = self.fit.estimate(a, b)
                self.assertLess(low, effect)
                self.assertLess(effect, high)
                self.assertGreater(se, 0.0)

    def test_estimate_antisymmetry(self):
        for i, a in enumerate(self.fit.treatments):
            for b in self.fit.treatments[i + 1:]:
                forward = self.fit.estimate(a, b)[0]
                reverse = self.fit.estimate(b, a)[0]
                self.assertAlmostEqual(forward, -reverse, places=14)

    def test_se_diff_symmetry(self):
        self.assertAlmostEqual(self.fit.se_diff("Drug_A", "Placebo"), self.fit.se_diff("Placebo", "Drug_A"), places=15)

    def test_reference_argument(self):
        reordered = fit_network(self.net, model="re", reference="Drug_B")
        self.assertEqual(reordered.theta["Drug_B"], 0.0)
        self.assertAlmostEqual(
            reordered.theta["Placebo"] - reordered.theta["Drug_A"],
            self.fit.theta["Placebo"] - self.fit.theta["Drug_A"],
            places=12,
        )

    def test_fe_vs_re(self):
        fe = fit_network(self.net, model="fe")
        self.assertNotAlmostEqual(fe.theta["Drug_A"], self.fit.theta["Drug_A"], places=6)

    def test_invalid_model(self):
        with self.assertRaises(NMAError):
            fit_network(self.net, model="bayes")

    def test_invalid_small_values(self):
        with self.assertRaises(NMAError):
            fit_network(self.net, small_values="neutral")


class TestMultiArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)

    def test_adjustment_values(self):
        block = next(b for b in self.net.blocks if b.study == "S12")
        adjusted = adjust_multiarm(block.variances, block.k)
        expected = [0.11656979, 0.08431712, 0.09081356]
        for got, want in zip(adjusted, expected):
            self.assertAlmostEqual(got, want, places=8)

    def test_adjustment_inflates(self):
        block = next(b for b in self.net.blocks if b.study == "S12")
        for raw, adjusted in zip(block.variances, adjust_multiarm(block.variances, block.k)):
            self.assertGreater(adjusted, raw)

    def test_two_arm_unchanged(self):
        block = self.net.blocks[0]
        self.assertEqual(adjust_multiarm(block.variances, block.k), block.variances)

    def test_four_arm_adjustment_length(self):
        block = load_network_rows(
            [
                {"study": "M", "treat": "A", "events": 10, "n": 100},
                {"study": "M", "treat": "B", "events": 12, "n": 100},
                {"study": "M", "treat": "C", "events": 14, "n": 100},
                {"study": "M", "treat": "D", "events": 16, "n": 100},
            ]
        ).blocks[0]
        adjusted = adjust_multiarm(block.variances, block.k)
        self.assertEqual(len(adjusted), 6)
        self.assertTrue(all(value > 0 for value in adjusted))

    def test_four_arm_fit(self):
        net = load_network_rows(
            [
                {"study": "M", "treat": "A", "events": 10, "n": 100},
                {"study": "M", "treat": "B", "events": 12, "n": 100},
                {"study": "M", "treat": "C", "events": 14, "n": 100},
                {"study": "M", "treat": "D", "events": 16, "n": 100},
            ]
        )
        fit = fit_network(net, model="fe")
        self.assertEqual(fit.df, 0)
        self.assertEqual(fit.tau2, 0.0)

    def test_dof_uses_independent_contrasts(self):
        fit = fit_network(self.net, model="fe")
        self.assertEqual(fit.df, 9)

    def test_naive_independence_differs(self):
        blocks = list(self.net.blocks)
        raw = [list(b.variances) for b in blocks]
        from clinical_nma import graph_nma

        x, y, w, _ = graph_nma._stack(self.net, raw)
        naive = graph_nma._wls(x, y, w, self.net.K)
        fit = fit_network(self.net, model="fe")
        self.assertGreater(abs(naive.q - fit.Q), 0.2)

    def test_arm_and_contrast_agree(self):
        a = fit_network(load_network(ARM_CSV), model="re")
        b = fit_network(load_network(CONTRAST_CSV, measure="OR"), model="re")
        self.assertAlmostEqual(a.tau2, b.tau2, places=11)
        self.assertAlmostEqual(a.Q, b.Q, places=10)
        for name in a.treatments:
            self.assertAlmostEqual(a.theta[name], b.theta[name], places=11)

    def test_wide_and_long_binary_agree(self):
        a = fit_network(load_network(ARM_CSV), model="re")
        b = fit_network(load_network(WIDE_BINARY_CSV), model="re")
        self.assertAlmostEqual(a.tau2, b.tau2, places=14)
        self.assertAlmostEqual(a.Q, b.Q, places=12)
        for name in a.treatments:
            self.assertAlmostEqual(a.theta[name], b.theta[name], places=13)

    def test_wide_and_long_continuous_agree(self):
        a = fit_network(load_network(CONT_WIDE_CSV), model="re")
        b = fit_network(load_network(CONT_LONG_CSV), model="re")
        self.assertAlmostEqual(a.tau2, b.tau2, places=14)
        self.assertAlmostEqual(a.Q, b.Q, places=12)


class TestModels(unittest.TestCase):
    def test_rr_fit(self):
        net = load_network(ARM_CSV, measure="RR")
        fit = fit_network(net, model="re")
        self.assertEqual(net.measure, "RR")
        self.assertTrue(math.isfinite(fit.tau2))

    def test_rd_fit(self):
        net = load_network(ARM_CSV, measure="RD")
        fit = fit_network(net, model="fe")
        self.assertEqual(net.measure, "RD")
        self.assertTrue(math.isfinite(fit.Q))

    def test_md_fit(self):
        fit = fit_network(load_network(CONT_WIDE_CSV), model="re")
        self.assertAlmostEqual(fit.tau2, 0.0, places=14)
        self.assertGreater(fit.Q, 0.0)

    def test_smd_fit(self):
        fit = fit_network(load_network(CONT_WIDE_CSV, measure="SMD"), model="re")
        self.assertTrue(math.isfinite(fit.tau2))
        self.assertTrue(math.isfinite(fit.Q))

    def test_tau2_zero_when_q_below_df(self):
        rows = [
            {"study": f"S{i}", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "0.2"}
            for i in range(4)
        ]
        fit = fit_network(load_network_rows(rows), model="re")
        self.assertEqual(fit.tau2, 0.0)

    def test_two_arm_network(self):
        rows = [
            {"study": "S1", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "0.2"},
            {"study": "S2", "treat1": "A", "treat2": "B", "effect": "0.3", "se": "0.2"},
        ]
        fit = fit_network(load_network_rows(rows), model="re")
        self.assertEqual(fit.network.K, 2)
        self.assertEqual(fit.df, 1)

    def test_weights_positive(self):
        fit = fit_network(load_network(ARM_CSV), model="fe")
        self.assertTrue(all(w > 0 for w in fit.weights))

    def test_adjusted_variances_keys(self):
        fit = fit_network(load_network(ARM_CSV), model="re")
        self.assertEqual(set(fit.adjusted_variances), {b.study for b in fit.network.blocks})

    def test_treatments_match(self):
        fit = fit_network(load_network(ARM_CSV), model="re")
        self.assertEqual(fit.treatments, fit.network.treatments)


class TestNodeSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)

    def test_demo_values(self):
        rows = {f"{r.treat1}|{r.treat2}": r for r in node_split(self.net, model="fe")}
        row = rows["Drug_A|Placebo"]
        self.assertEqual(row.studies, 3)
        self.assertAlmostEqual(row.direct, -0.6550201555001445, places=10)
        self.assertAlmostEqual(row.indirect, -0.19608688453322948, places=10)
        self.assertAlmostEqual(row.diff, -0.458933270966915, places=10)
        self.assertAlmostEqual(row.p, 0.08003095871764562, places=8)

    def test_row_count(self):
        self.assertEqual(len(node_split(self.net, model="fe")), 8)

    def test_consistent_network_zero_diff(self):
        rows = [
            {"study": "X", "treat1": "A", "treat2": "B", "effect": "1.0", "se": "0.2"},
            {"study": "Y", "treat1": "A", "treat2": "C", "effect": "1.5", "se": "0.25"},
            {"study": "Z", "treat1": "B", "treat2": "C", "effect": "0.5", "se": "0.3"},
        ]
        net = load_network_rows(rows)
        for model in ("fe", "re"):
            for row in node_split(net, model=model):
                self.assertAlmostEqual(row.diff, 0.0, places=12)

    def test_bucher_closed_form(self):
        expected = bucher_indirect((1.0, 0.2), (1.5, 0.25), (0.7, 0.3))
        self.assertAlmostEqual(expected[0], 0.8, places=14)
        self.assertAlmostEqual(expected[1], math.sqrt(0.25 ** 2 + 0.3 ** 2), places=14)

    def test_bucher_used_by_nodesplit(self):
        rows = [
            {"study": "X", "treat1": "A", "treat2": "B", "effect": "1.0", "se": "0.2"},
            {"study": "Y", "treat1": "A", "treat2": "C", "effect": "1.5", "se": "0.25"},
            {"study": "Z", "treat1": "B", "treat2": "C", "effect": "0.7", "se": "0.3"},
        ]
        net = load_network_rows(rows)
        expected = bucher_indirect((1.0, 0.2), (1.5, 0.25), (0.7, 0.3))
        row = next(r for r in node_split(net, model="fe") if (r.treat1, r.treat2) == ("A", "B"))
        self.assertAlmostEqual(row.indirect, expected[0], places=12)
        self.assertAlmostEqual(row.se_indirect, expected[1], places=12)

    def test_p_values_in_range(self):
        for row in node_split(self.net, model="re"):
            self.assertGreaterEqual(row.p, 0.0)
            self.assertLessEqual(row.p, 1.0)

    def test_z_direction(self):
        for row in node_split(self.net, model="fe"):
            if row.se_diff > 0:
                self.assertAlmostEqual(row.z, row.diff / row.se_diff, places=12)


class TestPayloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network(ARM_CSV)
        cls.fit = fit_network(cls.net, model="re")

    def test_fit_payload_schema(self):
        payload = fit_payload(self.fit)
        self.assertEqual(payload["schema"], "clinical-nma/v1")
        self.assertEqual(payload["measure"], "OR")
        self.assertTrue(payload["log_scale"])
        self.assertTrue(payload["synthetic_demo_only"])

    def test_fit_payload_heterogeneity(self):
        payload = fit_payload(self.fit)
        het = payload["heterogeneity"]
        self.assertEqual(het["df_total"], 9)
        self.assertAlmostEqual(het["Q_total"], 14.22530026799, places=8)

    def test_fit_payload_estimates(self):
        payload = fit_payload(self.fit)
        self.assertEqual(len(payload["estimates"]), 10)
        first = payload["estimates"][0]
        self.assertIn("effect", first)
        self.assertIn("ci_low", first)

    def test_fit_payload_deterministic(self):
        first = json.dumps(fit_payload(self.fit), sort_keys=True)
        second = json.dumps(fit_payload(self.fit), sort_keys=True)
        self.assertEqual(first, second)

    def test_fit_payload_quantized(self):
        text = json.dumps(fit_payload(self.fit))
        self.assertIn('"tau2": 0.0441782244258', text)

    def test_league_payload_shape(self):
        payload = league_payload(self.fit, show_direct=True)
        self.assertEqual(payload["schema"], "clinical-nma/league/v1")
        self.assertEqual(len(payload["matrix"]), 5)
        self.assertEqual(payload["matrix"][0][0]["kind"], "name")

    def test_league_payload_symmetry(self):
        payload = league_payload(self.fit)
        matrix = payload["matrix"]
        for i in range(5):
            for j in range(i + 1, 5):
                upper = matrix[i][j]
                lower = matrix[j][i]
                if upper["kind"] == "nma":
                    self.assertAlmostEqual(upper["analysis_effect"], -lower["analysis_effect"], places=12)

    def test_league_payload_direct(self):
        payload = league_payload(self.fit, show_direct=True)
        cell = payload["matrix"][0][1]
        self.assertEqual(cell["kind"], "direct")
        self.assertGreater(cell["effect"], 1.0)

    def test_connectivity_in_payload(self):
        payload = fit_payload(self.fit)
        self.assertTrue(payload["network"]["connectivity"]["connected"])


if __name__ == "__main__":
    unittest.main()
