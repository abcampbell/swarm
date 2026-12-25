"""Smoke test for benchmarks/: checks the harness runs, not how fast."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

RUN = Path(__file__).resolve().parents[1] / "benchmarks" / "run.py"
TINY = "--warmup 1 --window 1 --batch 2 --seq 16 --dim 32 --layers 1 --heads 2 --vocab 64"


def test_run_writes_a_row(tmp_path):
    out = tmp_path / "results.csv"
    subprocess.run(
        [sys.executable, str(RUN), "--label", "smoke", "--out", str(out),
         "--train-seconds", "1", "--train-args", TINY],
        check=True,
    )
    with out.open() as f:
        (row,) = csv.DictReader(f)
    assert float(row["train_tps_1"]) > 0
    assert row["errors"] == ""
