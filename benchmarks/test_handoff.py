"""Smoke checks for reporting. No network, real benchmark, model or large files."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent
import fleet


class HandoffTest(unittest.TestCase):
    def test_partial_report_and_collection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id = uuid.uuid4().hex

            def run(args):
                self.assertNotIn("--train", args)
                self.assertNotIn("--disk-dir", args)
                self.assertNotIn("--ai", args)
                output = Path(args[args.index("--local") + 1])
                row = dict(run_id=run_id, schema=fleet.SCHEMA, hostname="test",
                           training_status="skipped", errors=["test error"])
                (output / (run_id + ".json")).write_text(json.dumps(row))
                return type("Result", (), {"returncode": 1})

            with patch.object(sys, "argv", ["agent.py", "--skip-disk", "--out", folder]), \
                 patch.object(agent.shutil, "which", return_value=None), \
                 patch.object(agent.subprocess, "run", side_effect=run), \
                 patch.object(agent, "forward_rate", return_value={"examples_per_second": 1.25}):
                self.assertEqual(agent.main(), 1)
            with zipfile.ZipFile(root / (run_id + ".zip")) as archive:
                self.assertEqual(set(archive.namelist()), {run_id + ".json", "summary.csv"})
                data = json.loads(archive.read(run_id + ".json"))
                self.assertEqual(data["errors"], ["test error"])
                self.assertEqual(data["disk_status"], "skipped")
                self.assertEqual(len(data["kit_sha256"]), 64)
                self.assertEqual(data["dense_512_examples_s"], 1.25)
                self.assertEqual(archive.read("summary.csv"), (root / run_id / "summary.csv").read_bytes())
            fleet.collect(root, root / "combined.csv")
            with (root / "combined.csv").open(newline="", encoding="utf-8") as f:
                row, = csv.DictReader(f)
            self.assertEqual(row["train_tps_1"], "")
            self.assertEqual(row["gpu_prompt_tps"], "")
            self.assertEqual(row["errors"], "test error")

    def test_no_implicit_training(self):
        opts = agent.parser().parse_args([])
        self.assertFalse(opts.train)
        self.assertFalse(opts.skip_disk)
        self.assertIsNone(opts.model)


if __name__ == "__main__":
    unittest.main()
