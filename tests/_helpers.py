"""Shared helpers for the unittest suite (not collected as a test module)."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ARM_CSV = ROOT / "data" / "network_nma_synthetic.csv"
CONTRAST_CSV = ROOT / "data" / "contrast_level_synthetic.csv"
CONTRAST_JSON = ROOT / "data" / "contrast_level_synthetic.json"
WIDE_BINARY_CSV = ROOT / "data" / "binary_wide_synthetic.csv"
CONT_WIDE_CSV = ROOT / "data" / "continuous_wide_synthetic.csv"
CONT_LONG_CSV = ROOT / "data" / "continuous_long_synthetic.csv"

SKIP_PARTS = {".git", "build", "dist", "__pycache__", ".ruff_cache", ".pytest_cache", "node_modules"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return [row for row in csv.DictReader(ln for ln in fh if not ln.lstrip().startswith("#"))]


def run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, "-m", "clinical_nma.cli", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def repo_text_files() -> list[Path]:
    out = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".whl", ".pyc", ".zip", ".svg"}:
            continue
        out.append(path)
    return sorted(out)
