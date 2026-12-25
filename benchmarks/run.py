"""Run the CPU, GPU and training benchmarks and append one CSV row per run."""

import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = [
    "label", "utc", "os", "cpu", "ram_gb", "threads", "gpu", "gpu_count", "gpu_mem_gb",
    "model", "model_sha256", "llama_build",
    "cpu_prompt_tps", "cpu_gen_tps", "gpu_prompt_tps", "gpu_gen_tps",
    "train_device", "train_precision", "torch", "train_tps_1", "train_tps_all",
    "train_scaling", "train_last_over_first", "gpu_watts_avg", "train_tokens_per_joule",
    "usd_per_hour", "train_mtokens_per_usd", "errors",
]


def output(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} exited {r.returncode}: {r.stderr.strip()[-600:]}")
    return r.stdout


def physical_cores():
    try:
        if sys.platform == "darwin":
            return int(output(["sysctl", "-n", "hw.physicalcpu"]))
        if sys.platform == "win32":
            return int(output(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor | "
                "Measure-Object NumberOfCores -Sum).Sum"]))
        cores = set()
        for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
            f = dict(
                (k.strip(), v.strip())
                for k, _, v in (line.partition(":") for line in block.splitlines())
            )
            if "core id" in f:
                cores.add((f.get("physical id"), f["core id"]))
        if cores:
            return len(cores)
    except Exception:
        pass
    return os.cpu_count()


def ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, ValueError):
        return ""


def nvidia(query):
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = output(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    except RuntimeError:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


class PowerSampler:
    """Total NVIDIA board power, sampled once a second."""

    def __enter__(self):
        self.samples, self.done = [], threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while not self.done.wait(1):
            try:
                self.samples.append(sum(float(x) for x in nvidia("power.draw")))
            except ValueError:
                pass

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()

    @property
    def watts(self):
        s = [x for x in self.samples if x > 0]
        return sum(s) / len(s) if s else None


def llama(a, extra):
    """Return (prompt tok/s, generation tok/s, raw rows)."""
    cmd = [a.llama_bench, "-m", a.model, "-p", str(a.n_prompt), "-n", str(a.n_gen),
           "-r", str(a.reps), "-o", "json", *extra]
    rows = json.loads(output(cmd))
    pp = next(r for r in rows if r["n_prompt"] and not r["n_gen"])
    tg = next(r for r in rows if r["n_gen"] and not r["n_prompt"])
    return round(pp["avg_ts"], 2), round(tg["avg_ts"], 2), rows


def train(a, device, gpus):
    cmd = [sys.executable]
    if gpus > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
    cmd += [str(HERE / "train_bench.py"), "--device", device,
            "--seconds", str(a.train_seconds), "--threads", str(a.threads), *a.train_args.split()]
    return json.loads(output(cmd).strip().splitlines()[-1])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True, help="name for this machine")
    p.add_argument("--model", help="GGUF file; omit to skip the llama-bench tests")
    p.add_argument("--llama-bench", default=shutil.which("llama-bench") or "llama-bench")
    p.add_argument("--n-prompt", type=int, default=512)
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--threads", type=int, default=physical_cores())
    p.add_argument("--train-seconds", type=float, default=600)
    p.add_argument("--train-args", default="", help="extra train_bench.py flags, as one string")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--usd-per-hour", type=float)
    p.add_argument("--out", default=str(HERE / "results" / "results.csv"))
    a = p.parse_args()

    gpus = nvidia("name,memory.total")
    now = datetime.datetime.now(datetime.timezone.utc)
    row = dict.fromkeys(FIELDS, "")
    row.update(
        label=a.label, utc=now.isoformat(timespec="seconds"), os=platform.platform(),
        cpu=platform.processor() or platform.machine(), ram_gb=ram_gb(), threads=a.threads,
        gpu=";".join(sorted({g.rsplit(",", 1)[0] for g in gpus})), gpu_count=len(gpus),
        gpu_mem_gb=round(sum(float(g.rsplit(",", 1)[1]) for g in gpus) / 1024, 1) if gpus else "",
        usd_per_hour=a.usd_per_hour if a.usd_per_hour is not None else "",
    )
    raw, errors = {}, []

    def attempt(name, fn):
        print(f"running {name} ...", file=sys.stderr, flush=True)
        try:
            return fn()
        except Exception as e:  # one failed stage must not lose the others
            errors.append(f"{name}: {e}")
            print(errors[-1], file=sys.stderr)

    if a.model:
        row["model"] = Path(a.model).name
        row["model_sha256"] = attempt("model hash", lambda: sha256(a.model)) or ""
        res = attempt("llama-bench cpu", lambda: llama(
            a, ["-ngl", "0", "-dev", "none", "-t", str(a.threads)]))
        if res:
            row["cpu_prompt_tps"], row["cpu_gen_tps"], raw["cpu"] = res
            row["cpu"] = raw["cpu"][0].get("cpu_info") or row["cpu"]
        devices = attempt("device list", lambda: output([a.llama_bench, "--list-devices"])) or ""
        # CPU-only builds list no accelerator, so there is no GPU run to report.
        if any(x in devices for x in ("CUDA", "MTL", "Metal", "Vulkan", "ROCm", "SYCL")):
            res = attempt("llama-bench gpu", lambda: llama(a, ["-ngl", "99"]))
            if res:
                row["gpu_prompt_tps"], row["gpu_gen_tps"], raw["gpu"] = res
                row["gpu"] = row["gpu"] or raw["gpu"][0].get("gpu_info", "")
        if raw:
            row["llama_build"] = next(iter(raw.values()))[0].get("build_commit", "")

    if not a.skip_train:
        with PowerSampler() as power:
            one = attempt("training, 1 device", lambda: train(a, "auto", 1))
        if one:
            raw["train_1"] = one
            row.update(train_device=one["device"], train_precision=one["precision"],
                       torch=one["torch"], train_tps_1=one["tokens_per_sec"])
            best = one
            count = len(gpus)
            if one["device"] == "cuda":
                import torch
                count = torch.cuda.device_count()
            if one["device"] == "cuda" and count > 1:
                with PowerSampler() as all_power:
                    many = attempt(f"training, {count} GPUs", lambda: train(a, "cuda", count))
                if many:
                    raw["train_all"] = best = many
                    power = all_power
                    row["train_tps_all"] = many["tokens_per_sec"]
                    row["train_scaling"] = round(
                        many["tokens_per_sec"] / (count * one["tokens_per_sec"]), 3)
            row["train_last_over_first"] = round(
                best["last_tokens_per_sec"] / best["first_tokens_per_sec"], 3)
            # With one GPU the sample includes only that board; idle boards on a
            # multi-GPU box inflate the figure if the all-GPU run failed.
            if best["device"] == "cuda" and power.watts and (count <= 1 or "train_all" in raw):
                row["gpu_watts_avg"] = round(power.watts, 1)
                row["train_tokens_per_joule"] = round(best["tokens_per_sec"] / power.watts, 1)
            if a.usd_per_hour:
                row["train_mtokens_per_usd"] = round(
                    best["tokens_per_sec"] * 3600 / a.usd_per_hour / 1e6, 2)

    row["errors"] = " | ".join(errors).replace("\n", " ")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in a.label)
    (out.parent / f"{safe}-{now:%Y%m%dT%H%M%SZ}.json").write_text(
        json.dumps({"row": row, "raw": raw}, indent=2))
    print(json.dumps(row, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
