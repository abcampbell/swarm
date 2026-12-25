"""Run the portable benchmark and prepare a local submission. No automatic uploads."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import fleet

HERE = Path(__file__).resolve().parent
MODEL = "llama-2-7b.Q4_0.gguf"
FILES = ("agent.py", "fleet.py", "run.py", "train_bench.py", "select_gpu.py")
WIDTHS = (64, 256, 512)


def version():
    hashes = {name: hashlib.sha256((HERE / name).read_text(encoding="utf-8").encode()).hexdigest()
              for name in FILES}
    commit = ""
    if (HERE.parent / ".git").exists() and shutil.which("git"):
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True,
                stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {"git_commit": commit, "files_sha256": hashes,
            "kit_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def forward_rate(width):
    """Time a small deterministic CPU-only neural network, independent of any GGUF."""
    rng = random.Random(1337)
    scale = 1 / math.sqrt(width)
    weights = [[rng.uniform(-scale, scale) for _ in range(width)] for _ in range(width)]
    output = [rng.uniform(-scale, scale) for _ in range(width)]
    inputs = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(16)]

    def forward(x):
        return sum(v * math.tanh(sum(a * b for a, b in zip(w, x)))
                   for v, w in zip(output, weights))

    checksum = sum(forward(x) for x in inputs)
    start = time.perf_counter()
    count = 0
    while True:
        checksum += forward(inputs[count % len(inputs)])
        count += 1
        elapsed = time.perf_counter() - start
        if elapsed >= 2:
            break
    if not math.isfinite(checksum):
        raise ArithmeticError("Nonfinite network output")
    return {"examples_per_second": round(count / elapsed, 2), "examples": count,
            "seconds": elapsed, "checksum": checksum, "parameters": width * (width + 1)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results", help="local output folder")
    p.add_argument("--label", help="override the host label before measurement")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--disk-dir", type=Path, help="local scratch folder, defaults to OS temp")
    group.add_argument("--skip-disk", action="store_true")
    p.add_argument("--model", type=Path, help="authorized GGUF file")
    p.add_argument("--llama-bench", default=os.getenv("LLAMA_BENCH", "llama-bench"))
    p.add_argument("--gpu0-only", action="store_true", help="one NVIDIA GPU plus an NVIDIA NPU")
    p.add_argument("--train", action="store_true", help="opt in to reference training")
    p.add_argument("--ai-python", default=sys.executable)
    return p


def main():
    a = parser().parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    provenance = version()
    model = a.model
    if not model and shutil.which(a.llama_bench):
        model = next((path for path in (Path.cwd() / MODEL, HERE / MODEL, HERE.parent / MODEL)
                      if path.is_file()), None)
    with tempfile.TemporaryDirectory(dir=a.out, prefix=".run-") as td:
        args = [sys.executable, str(HERE / "fleet.py"), "--local", td]
        if a.label:
            args += ["--label", a.label]
        if not a.skip_disk:
            args += ["--disk-dir", str(a.disk_dir or tempfile.gettempdir())]
        if model or a.train:
            args += ["--ai", "--ai-python", a.ai_python]
            if a.gpu0_only:
                args += ["--gpu0-only"]
            if model:
                args += ["--model", str(model), "--llama-bench", a.llama_bench]
            if a.train:
                args += ["--train"]
        rc = subprocess.run(args).returncode
        files = list(Path(td).glob("*.json"))
        if len(files) != 1:
            raise RuntimeError(f"Core tests exited {rc} without a report")
        path = files[0]
        row = json.loads(path.read_text(encoding="utf-8"))
        row.update(provenance)
        row["disk_status"] = ("skipped" if a.skip_disk else
                              "completed" if "disk_read_mib_s" in row else "failed")
        row["llm_status"] = ("skipped (no local model and engine pair)" if not model
                             else "completed" if row.get("cpu_gen_tps") and row.get("gpu_gen_tps")
                             else "partial" if row.get("cpu_gen_tps") or row.get("gpu_gen_tps")
                             else "failed")
        row["portable_inference"] = {"profile": "python-dense-v1"}
        for width in WIDTHS:
            print(f"CPU dense inference, width {width}", flush=True)
            try:
                sample = forward_rate(width)
                row["portable_inference"][str(width)] = sample
                row[f"dense_{width}_examples_s"] = sample["examples_per_second"]
            except Exception as exc:
                row["errors"].append(f"Dense {width}: {exc}")
        if version()["kit_sha256"] != provenance["kit_sha256"]:
            row["errors"].append("Code changed during measurement. Rerun before comparing.")
        path.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
        csv_path = Path(td) / "summary.csv"
        fleet.collect(Path(td), csv_path)
        dest = a.out / row["run_id"]
        dest.mkdir()
        report = dest / path.name
        summary = dest / csv_path.name
        path.rename(report)
        csv_path.rename(summary)
    bundle = a.out / (row["run_id"] + ".zip")
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for f in (report, summary):
            archive.write(f, f.name)
    print(summary.read_text(encoding="utf-8").rstrip())
    print("Review before sharing:", bundle.resolve())
    return int(bool(rc or row["errors"]))


if __name__ == "__main__":
    sys.exit(main())
