"""Tests for input parsing, layout detection and network assembly."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from _helpers import (
    ARM_CSV,
    CONTRAST_CSV,
    CONTRAST_JSON,
    CONT_LONG_CSV,
    CONT_WIDE_CSV,
    ROOT,
    WIDE_BINARY_CSV,
    read_rows,
)

from clinical_nma import NMAError, connectivity_report, load_json_rows, load_network, load_network_rows


def rows(*items):
    return [dict(item) for item in items]


class TestLoaders(unittest.TestCase):
    def test_long_arm_network(self):
        net = load_network(ARM_CSV)
        self.assertEqual(net.K, 5)
        self.assertEqual(net.n_studies, 12)
        self.assertEqual(net.n_comparisons, 14)
        self.assertEqual(net.multi_arm_studies, ["S12"])
        self.assertEqual(net.measure, "OR")
        self.assertEqual(net.reference, "Placebo")
        self.assertEqual(net.treatments[0], "Placebo")

    def test_contrast_network(self):
        net = load_network(CONTRAST_CSV)
        self.assertEqual(net.measure, "GEN")
        self.assertEqual(net.n_comparisons, 14)
        self.assertEqual(net.multi_arm_studies, ["S12"])

    def test_contrast_json(self):
        net = load_network(CONTRAST_JSON)
        self.assertEqual(net.measure, "GEN")
        self.assertEqual(net.K, 5)

    def test_wide_binary_network(self):
        net = load_network(WIDE_BINARY_CSV)
        self.assertEqual(net.measure, "OR")
        self.assertEqual(net.multi_arm_studies, ["S12"])
        self.assertEqual(net.n_comparisons, 14)

    def test_wide_continuous_network(self):
        net = load_network(CONT_WIDE_CSV)
        self.assertEqual(net.measure, "MD")
        self.assertEqual(net.K, 4)
        self.assertEqual(net.multi_arm_studies, ["C08"])

    def test_long_continuous_network(self):
        net = load_network(CONT_LONG_CSV)
        self.assertEqual(net.measure, "MD")
        self.assertEqual(net.n_comparisons, 10)

    def test_measure_override(self):
        net = load_network(WIDE_BINARY_CSV, measure="RR")
        self.assertEqual(net.measure, "RR")

    def test_smd_override(self):
        net = load_network(CONT_WIDE_CSV, measure="SMD")
        self.assertEqual(net.measure, "SMD")

    def test_contrast_measure_override(self):
        net = load_network(CONTRAST_CSV, measure="OR")
        self.assertEqual(net.measure, "OR")

    def test_custom_reference(self):
        net = load_network(ARM_CSV, reference="Drug_B")
        self.assertEqual(net.reference, "Drug_B")
        self.assertEqual(net.treatments[0], "Drug_B")

    def test_missing_reference(self):
        with self.assertRaises(NMAError):
            load_network(ARM_CSV, reference="Drug_Z")

    def test_missing_file(self):
        with self.assertRaises(NMAError):
            load_network(ROOT / "data" / "does_not_exist.csv")

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.csv"
            path.write_text("\n\n", encoding="utf-8")
            with self.assertRaises(NMAError):
                load_network(path)

    def test_header_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "header.csv"
            path.write_text("studlab,treat1,treat2,TE,seTE\n", encoding="utf-8")
            with self.assertRaises(NMAError):
                load_network(path)

    def test_json_wrapper_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            path.write_text(
                json.dumps(
                    {
                        "rows": [
                            {"studlab": "A", "treat1": "T1", "treat2": "T2", "TE": 0.1, "seTE": 0.2},
                            {"studlab": "B", "treat1": "T2", "treat2": "T3", "TE": 0.2, "seTE": 0.3},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            net = load_network(path)
            self.assertEqual(net.K, 3)

    def test_json_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(NMAError):
                load_network(path)

    def test_json_empty_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(NMAError):
                load_network(path)

    def test_json_non_object_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(NMAError):
                load_network(path)

    def test_json_unknown_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"foo": []}', encoding="utf-8")
            with self.assertRaises(NMAError):
                load_network(path)

    def test_load_json_rows_helper(self):
        rows_in = load_json_rows(CONTRAST_JSON)
        self.assertEqual(len(rows_in), 14)


class TestAliases(unittest.TestCase):
    def test_studlab_te_sete(self):
        net = load_network_rows(
            rows(
                {"studlab": "S1", "treat1": "A", "treat2": "B", "TE": 0.1, "seTE": 0.2},
                {"studlab": "S2", "treat1": "B", "treat2": "C", "TE": 0.2, "seTE": 0.3},
            )
        )
        self.assertEqual(net.K, 3)

    def test_study_effect_se(self):
        net = load_network_rows(
            rows(
                {"study": "S1", "treatment1": "A", "treatment2": "B", "effect": 0.1, "se": 0.2},
                {"study": "S2", "treatment1": "B", "treatment2": "C", "effect": 0.2, "se": 0.3},
            )
        )
        self.assertEqual(net.K, 3)

    def test_event_total_aliases(self):
        net = load_network_rows(
            rows(
                {"study": "S1", "treat": "A", "event": 10, "total": 50},
                {"study": "S1", "treat": "B", "event": 20, "total": 60},
            )
        )
        self.assertEqual(net.measure, "OR")

    def test_wide_aliases(self):
        net = load_network_rows(
            rows(
                {"studlab": "S1", "treat1": "A", "treat2": "B", "e1": 10, "n1": 50, "e2": 20, "n2": 60},
                {"studlab": "S2", "treat1": "B", "treat2": "C", "e1": 20, "n1": 60, "e2": 30, "n2": 70},
            )
        )
        self.assertEqual(net.K, 3)

    def test_continuous_aliases(self):
        net = load_network_rows(
            rows(
                {"studlab": "S1", "treat1": "A", "treat2": "B", "m1": 10, "s1": 2, "n1": 50, "m2": 12, "s2": 2, "n2": 60},
                {"studlab": "S2", "treat1": "B", "treat2": "C", "m1": 12, "s1": 2, "n1": 60, "m2": 15, "s2": 2, "n2": 70},
            )
        )
        self.assertEqual(net.measure, "MD")

    def test_case_and_separator_insensitive(self):
        net = load_network_rows(
            rows(
                {"Study": "S1", "Treat1": "A", "Treat2": "B", "TE": 0.1, "seTE": 0.2},
                {"Study": "S2", "Treat1": "B", "Treat2": "C", "TE": 0.2, "seTE": 0.3},
            )
        )
        self.assertEqual(net.K, 3)


class TestParsingErrors(unittest.TestCase):
    def test_unrecognised_layout(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"foo": 1, "bar": 2}))

    def test_no_rows(self):
        with self.assertRaises(NMAError):
            load_network_rows([])

    def test_empty_study(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "", "treat1": "A", "treat2": "B", "effect": 0.1, "se": 0.2}))

    def test_non_numeric_effect(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat1": "A", "treat2": "B", "effect": "x", "se": "0.2"}))

    def test_non_finite_effect(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat1": "A", "treat2": "B", "effect": "inf", "se": "0.2"}))

    def test_zero_se(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "0"}))

    def test_negative_se(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "-0.2"}))

    def test_same_arm(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat1": "A", "treat2": "A", "effect": "0.1", "se": "0.2"}))

    def test_single_treatment(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat": "A", "events": 1, "n": 10}))

    def test_duplicate_comparison(self):
        with self.assertRaises(NMAError):
            load_network_rows(
                rows(
                    {"study": "S", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "0.2"},
                    {"study": "S", "treat1": "B", "treat2": "A", "effect": "0.1", "se": "0.2"},
                )
            )

    def test_multarm_contrast_missing_pair(self):
        with self.assertRaises(NMAError):
            load_network_rows(
                rows(
                    {"study": "S", "treat1": "A", "treat2": "B", "effect": "0.1", "se": "0.2"},
                    {"study": "S", "treat1": "A", "treat2": "C", "effect": "0.2", "se": "0.2"},
                )
            )

    def test_duplicate_arm_long(self):
        with self.assertRaises(NMAError):
            load_network_rows(
                rows(
                    {"study": "S", "treat": "A", "events": 1, "n": 10},
                    {"study": "S", "treat": "A", "events": 2, "n": 10},
                )
            )

    def test_single_arm_long(self):
        with self.assertRaises(NMAError):
            load_network_rows(rows({"study": "S", "treat": "A", "events": 1, "n": 10}))

    def test_inconsistent_wide_arm(self):
        with self.assertRaises(NMAError):
            load_network_rows(
                rows(
                    {"study": "S", "treat1": "A", "treat2": "B", "event1": 1, "n1": 10, "event2": 2, "n2": 10},
                    {"study": "S", "treat1": "A", "treat2": "C", "event1": 5, "n1": 10, "event2": 2, "n2": 10},
                )
            )

    def test_duplicate_wide_pair(self):
        with self.assertRaises(NMAError):
            load_network_rows(
                rows(
                    {"study": "S", "treat1": "A", "treat2": "B", "event1": 1, "n1": 10, "event2": 2, "n2": 10},
                    {"study": "S", "treat1": "A", "treat2": "B", "event1": 1, "n1": 10, "event2": 2, "n2": 10},
                )
            )

    def test_binary_measure_on_continuous(self):
        with self.assertRaises(NMAError):
            load_network(CONT_WIDE_CSV, measure="OR")

    def test_continuous_measure_on_binary(self):
        with self.assertRaises(NMAError):
            load_network(ARM_CSV, measure="MD")

    def test_disconnected_network(self):
        with self.assertRaises(NMAError) as ctx:
            load_network_rows(
                rows(
                    {"study": "A", "treat1": "T1", "treat2": "T2", "effect": 0.1, "se": 0.2},
                    {"study": "B", "treat1": "T3", "treat2": "T4", "effect": 0.1, "se": 0.2},
                )
            )
        self.assertIn("disconnected", str(ctx.exception))

    def test_zero_cell_binary(self):
        net = load_network_rows(
            rows(
                {"study": "Z1", "treat": "A", "events": 0, "n": 50},
                {"study": "Z1", "treat": "B", "events": 10, "n": 50},
            )
        )
        self.assertTrue(math_isfinite(net.blocks[0].contrasts[0].effect))


def math_isfinite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


class TestNetworkProperties(unittest.TestCase):
    def setUp(self):
        self.net = load_network(ARM_CSV)

    def test_designs(self):
        designs = self.net.designs
        self.assertEqual(len(designs), 9)
        self.assertIn(("Drug_A", "Drug_C", "Placebo"), designs)

    def test_edge_studies(self):
        self.assertEqual(len(self.net.edge_studies), 8)
        self.assertEqual(len(self.net.edge_studies[("Drug_A", "Placebo")]), 3)

    def test_n_by_treatment(self):
        self.assertEqual(self.net.n_by_treatment["Placebo"], 1320.0)
        self.assertEqual(self.net.n_by_treatment["Drug_D"], 270.0)

    def test_components(self):
        self.assertEqual(len(self.net.components()), 1)

    def test_connected(self):
        self.assertTrue(self.net.connected("Placebo", "Drug_D"))

    def test_subset(self):
        subset = self.net.subset(self.net.blocks[:2], reference="Placebo")
        self.assertEqual(subset.K, 2)

    def test_pair_key(self):
        self.assertEqual(self.net.pair_key("B", "A"), ("A", "B"))
        self.assertEqual(self.net.pair_key("A", "B"), ("A", "B"))

    def test_index(self):
        self.assertEqual(self.net.index("Placebo"), 0)

    def test_measure_info(self):
        self.assertEqual(self.net.measure_info.code, "OR")
        self.assertTrue(self.net.measure_info.log_scale)

    def test_connectivity_report(self):
        report = connectivity_report(self.net)
        self.assertTrue(report["connected"])
        self.assertEqual(report["n_components"], 1)
        self.assertEqual(report["isolated"], [])

    def test_n_comparisons(self):
        self.assertEqual(self.net.n_comparisons, 14)


if __name__ == "__main__":
    unittest.main()
