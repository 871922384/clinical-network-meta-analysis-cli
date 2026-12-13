"""Compliance, packaging and repository-hygiene checks."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from _helpers import ROOT, repo_text_files

from clinical_nma import __version__


class TestCompliance(unittest.TestCase):
    BANNED = [
        (r"(?i)\bSCI-?Hub\b", "piracy/paywall bypass"),
        (r"(?i)\bzotero\b", "reference-manager endorsement"),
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
        (r"(?i)\bguaranteed\s+cure\b", "cure claim"),
    ]

    def test_no_banned_patterns(self):
        hits = []
        for path in repo_text_files():
            if path.name == "test_compliance.py":
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pattern, label in self.BANNED:
                for match in re.finditer(pattern, text):
                    line = text.count("\n", 0, match.start()) + 1
                    hits.append((str(path.relative_to(ROOT)), line, label))
        self.assertEqual(hits, [], f"compliance hits: {hits[:10]}")

    def test_no_byte_order_mark(self):
        bad = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts:
                continue
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".whl", ".pyc", ".zip"}:
                continue
            if path.read_bytes().startswith(b"\xef\xbb\xbf"):
                bad.append(str(path.relative_to(ROOT)))
        self.assertEqual(bad, [])

    def test_no_absolute_local_paths(self):
        bad = []
        for path in repo_text_files():
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if ("/" + "Users/") in text or ("C:" + "\\Users") in text:
                bad.append(str(path.relative_to(ROOT)))
        self.assertEqual(bad, [])

    def test_no_third_party_imports(self):
        forbidden = ("numpy", "scipy", "pandas", "statsmodels", "matplotlib", "seaborn", "networkx")
        bad = []
        for path in (ROOT / "src").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for name in forbidden:
                if re.search(rf"^\s*(import|from)\s+{name}\b", text, re.MULTILINE):
                    bad.append((str(path.relative_to(ROOT)), name))
        self.assertEqual(bad, [])

    def test_synthetic_marker(self):
        for name in (
            "network_nma_synthetic.csv",
            "contrast_level_synthetic.csv",
            "binary_wide_synthetic.csv",
            "continuous_wide_synthetic.csv",
            "continuous_long_synthetic.csv",
        ):
            text = (ROOT / "data" / name).read_text(encoding="utf-8")
            self.assertIn("synthetic_demo_only", text)

    def test_gallery_has_synthetic_marker(self):
        for path in (ROOT / "gallery").glob("*.md"):
            self.assertIn("synthetic_demo_only", path.read_text(encoding="utf-8"))

    def test_no_secret_like_files(self):
        for name in (".env", "secrets.json", "id_rsa"):
            self.assertFalse((ROOT / name).exists())


class TestPackaging(unittest.TestCase):
    def test_version_consistency(self):
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(f'version = "{__version__}"', pyproject)

    def test_citation_version(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f'version: "{__version__}"', text)

    def test_license_mit(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)

    def test_no_runtime_dependencies(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("dependencies = []", text)

    def test_entry_point(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('clinical-nma = "clinical_nma.cli:main"', text)

    def test_python_requires(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('requires-python = ">=3.10"', text)

    def test_citation_repository(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("github.com/871922384/clinical-network-meta-analysis-cli", text)

    def test_readme_english_and_chinese(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Network meta-analysis", text)
        self.assertIn("中文", text)

    def test_readme_references(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("10.1002/jrsm.1058", text)
        self.assertIn("10.1186/s12874-015-0060-8", text)

    def test_ci_matrix(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for version in ('"3.10"', '"3.11"', '"3.12"'):
            self.assertIn(version, text)

    def test_ci_r_job(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("r_verify.R", text)
        self.assertIn("Rscript", text)

    def test_package_imports_stdlib_only(self):
        import clinical_nma

        self.assertTrue(hasattr(clinical_nma, "fit_network"))
        self.assertTrue(hasattr(clinical_nma, "methods_paragraph"))

    def test_py_typed_present(self):
        self.assertTrue((ROOT / "src" / "clinical_nma" / "py.typed").exists())

    def test_test_count_at_least_250(self):
        count = 0
        for path in (ROOT / "tests").glob("test_*.py"):
            count += len(re.findall(r"^\s+def test_", path.read_text(encoding="utf-8"), re.MULTILINE))
        self.assertGreaterEqual(count, 250)


if __name__ == "__main__":
    unittest.main()
