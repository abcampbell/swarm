import argparse
import concurrent.futures as futures
import csv
import datetime as dt
import json
import mmap
import os
from pathlib import Path
import platform
import random
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
import zlib

HERE = Path(__file__).resolve().parent
MIB = 1024**2
SCHEMA = "swarm-lan-1"
AI_KEYS = "model model_sha256 llama_build threads gpu gpu_count gpu_mem_gb cpu_prompt_tps cpu_gen_tps gpu_prompt_tps gpu_gen_tps train_device train_precision torch train_tps_1 train_tps_all train_scaling train_last_over_first gpu_watts_avg train_tokens_per_joule".split()
COLUMNS = "run_id hostname utc git_commit kit_sha256 system arch cpu ram_bytes python zlib workers cpu_1_mib_s cpu_all_mib_s ram_copy_gib_s disk_status disk_label disk_mode disk_write_mib_s disk_read_mib_s dense_64_examples_s dense_256_examples_s dense_512_examples_s llm_status ai_status training_status".split() + AI_KEYS + ["errors"]


def total_memory():
    try:
        if os.name == "nt":
            import ctypes as ct
            class Mem(ct.Structure):
                _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32), ("physical", ct.c_uint64), ("other", ct.c_uint64 * 6)]
            m = Mem()
            m.length = ct.sizeof(m)
            if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(m)):
                return m.physical
            return None
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None


def cpu(workers):
    # The native zlib compressor releases Python's GIL on long inputs.
    block = random.Random(1337).randbytes(MIB // 2) + bytes(MIB // 2)
    def worker(deadline):
        count = 0
        while time.perf_counter() < deadline:
            zlib.compress(block, 1)
            count += 1
        return count
    with futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker, [time.perf_counter() + 0.5] * workers))
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            total = sum(pool.map(worker, [start + 3] * workers))
            samples.append(total / (time.perf_counter() - start))
    return samples


def memory():
    n = 256 * MIB
    src = bytearray(b'X') * n
    dst = bytearray(n)
    dst[:] = src
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(8):
            dst[:] = src
        samples.append(8 * n / 2**30 / (time.perf_counter() - start))
    if src != dst:
        raise ValueError("RAM copy validation failed")
    return samples


def open_disk(path, writing):
    # Bypass the OS file cache or fail explicitly. Never substitute cached I/O.
    if os.name == "nt":
        import ctypes as ct
        import ctypes.wintypes as wt
        import msvcrt
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p,
                           wt.DWORD, wt.DWORD, wt.HANDLE]
        create.restype = wt.HANDLE
        handle = create(str(path), 0x40000000 if writing else 0x80000000,
                        0, None, 1 if writing else 3,
                        0x20000000 | (0x80000000 if writing else 0), None)
        if handle == wt.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_WRONLY if writing else os.O_RDONLY))
        except Exception:
            kernel.CloseHandle(wt.HANDLE(handle))
            raise
    import fcntl
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL if writing else os.O_RDONLY
    if sys.platform.startswith("linux"):
        return os.open(path, flags | os.O_DIRECT, 0o600)
    if sys.platform == "darwin":
        fd = os.open(path, flags, 0o600)
        try:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        except Exception:
            os.close(fd)
            raise
        return fd
    raise OSError("Uncached I/O unavailable")


def disk(directory, count=256):
    import io
    directory = directory.resolve(strict=True)
    if os.name == "nt":
        import ctypes as ct
        if ct.windll.kernel32.GetDriveTypeW(directory.anchor) != 3:
            raise ValueError("Choose a local fixed drive")
    if shutil.disk_usage(directory).free < 5 * 2**30 + count * 4 * MIB:
        raise ValueError("Insufficient free disk space")
    size = 4 * MIB
    with tempfile.TemporaryDirectory(prefix="swarm-test-", dir=directory) as d, mmap.mmap(-1, size) as buf:
        path = Path(d) / "scratch.bin"
        buf[:] = os.urandom(size)
        rates = []
        for writing in (True, False):
            with io.FileIO(open_disk(path, writing), "wb" if writing else "rb") as f:
                start = time.perf_counter()
                for i in range(count):
                    if writing:
                        buf[:8] = i.to_bytes(8, 'little')
                        n = f.write(buf)
                    else:
                        n = f.readinto(buf)
                    if n != size or int.from_bytes(buf[:8], 'little') != i:
                        raise IOError("Short transfer or disk verification failure")
                if writing:
                    os.fsync(f.fileno())
                rates.append(count * size / MIB / (time.perf_counter() - start))
    return rates


def run_ai(a, record):
    with tempfile.TemporaryDirectory(prefix="swarm-ai-") as td:
        args = [a.ai_python]
        if a.gpu0_only:
            args += [str(HERE / 'select_gpu.py')]
        args += [str(HERE / 'run.py'), "--label", record["hostname"], "--out", str(Path(td) / "results.csv")]
        if a.model:
            args += ["--model", str(a.model.resolve()), "--llama-bench", a.llama_bench]
        if not a.train or (record["ram_bytes"] is not None and record["ram_bytes"] < 12 * 2**30):
            record["training_status"] = "skipped by default" if not a.train else "skipped below 12 GiB"
            print(record["training_status"])
            args.append("--skip-train")
        rc = subprocess.run(args).returncode
        files = list(Path(td).glob("*.json"))
        if len(files) != 1:
            raise RuntimeError(f"AI harness exited {rc} without a report")
        raw = json.loads(files[0].read_text())
        record["ai"] = raw
        if "--skip-train" not in args:
            record["training_status"] = "completed" if raw["row"]["train_tps_1"] != "" else "failed"
        row = raw["row"]
        record.update({k: row[k] for k in AI_KEYS})
        if row["errors"] or rc:
            raise RuntimeError(row["errors"] or f"exit {rc}")
        record["ai_status"] = "completed"


def publish(report, share):
    # A unique filename per run, with a temporary suffix until the copy completes.
    name = report.name
    if not share.is_dir():
        raise OSError("Drop folder unavailable")
    dest = share / name
    if dest.exists():
        if dest.read_bytes() != report.read_bytes():
            raise FileExistsError(name)
        return
    tmp = share / (name + "." + uuid.uuid4().hex + ".part")
    with tmp.open("xb") as f:
        f.write(report.read_bytes())
    tmp.rename(dest)


def collect(folder, out):
    seen = set()
    with out.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for p in sorted([*folder.glob('*.json'), *folder.glob('*/*.json')]):
            try:
                if p.stat().st_size > 8 * MIB:
                    raise ValueError("Oversized report")
                obj = json.loads(p.read_bytes())
                if obj["schema"] != SCHEMA or uuid.UUID(obj["run_id"]).hex != p.stem:
                    raise ValueError("Wrong schema or report ID")
                if obj["run_id"] in seen:
                    continue
                row = {k: obj.get(k, '') for k in COLUMNS}
                row["errors"] = " | ".join(obj["errors"])
                for k, value in row.items():
                    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
                        row[k] = "'" + value
                writer.writerow(row)
                seen.add(obj["run_id"])
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                print(f"Skipping {p.name}: {exc}", file=sys.stderr)
    print(f"{len(seen)} reports in {out}")


def main():
    p = argparse.ArgumentParser(description="Run on a local machine, or collect separate JSON reports into a new CSV.")
    p.add_argument("--local", type=Path, default=Path.home() / "swarm-reports")
    p.add_argument('--label', help='optional host alias')
    p.add_argument("--drop", type=Path, help="existing writable folder for completed reports")
    p.add_argument("--resend", action="store_true")
    p.add_argument("--collect", type=Path)
    p.add_argument("--csv", type=Path, default=Path("fleet.csv"))
    p.add_argument("--disk-label", default="", help="volume identifier for comparisons")
    p.add_argument("--disk-dir", type=Path, help="explicit local folder to test, writes a 1 GiB temporary file")
    p.add_argument("--ai", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--llama-bench", default="llama-bench")
    p.add_argument("--ai-python", default=sys.executable)
    p.add_argument("--gpu0-only", action="store_true", help="only for one CUDA GPU plus an NVIDIA NPU")
    p.add_argument("--train", action="store_true", help="opt in to the reference training test (requires --ai)")
    p.add_argument("--skip-train", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.collect:
        collect(a.collect, a.csv)
        return 0
    if a.resend:
        if not a.drop:
            p.error("--resend requires --drop")
        for path in a.local.glob("*.json"):
            if len(path.stem) == 32 and all(c in "0123456789abcdef" for c in path.stem) and json.loads(path.read_bytes()).get("schema") == SCHEMA:
                publish(path, a.drop)
        return 0
    if a.train and (not a.ai or a.skip_train):
        p.error("Use --train only with --ai and without --skip-train")
    if a.ai and not (a.model or a.train):
        p.error("Specify --model for inference or explicitly enable --train")
    if a.model and not a.ai:
        p.error("Use --ai with --model")
    a.local.mkdir(exist_ok=True, parents=True)
    workers = min(256, os.cpu_count() or 1)
    row = dict(schema=SCHEMA, run_id=uuid.uuid4().hex, hostname=a.label or socket.gethostname(),
               utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               system=platform.platform(), arch=platform.machine(), cpu=platform.processor(), ram_bytes=total_memory(), python=platform.python_version(),
               zlib=zlib.ZLIB_RUNTIME_VERSION, workers=workers, training_status="skipped", ai_status="skipped", errors=[], samples={})
    for name, fn in [('cpu_1_mib_s', lambda: cpu(1)), ('cpu_all_mib_s', lambda: cpu(workers)), ('ram_copy_gib_s', memory)]:
        print(name, flush=True)
        try:
            samples = fn()
            row['samples'][name] = samples
            row[name] = round(statistics.median(samples), 2)
        except Exception as exc:
            row["errors"].append(f"{name}: {exc}")
    if a.disk_dir:
        print("disk", flush=True)
        try:
            write, read = disk(a.disk_dir)
            row.update(disk_label=a.disk_label or a.disk_dir.resolve().anchor, disk_write_mib_s=round(write, 2), disk_read_mib_s=round(read, 2),
                       disk_mode="1GiB sequential 4MiB QD1 " + {"win32":"no-buffering write-through","darwin":"F_NOCACHE"}.get(sys.platform,"O_DIRECT"))
        except Exception as exc:
            row["errors"].append(f"disk: {exc}")
    if a.ai:
        row["ai_status"] = "failed"
        try:
            run_ai(a, row)
        except Exception as exc:
            row["errors"].append(f"AI: {exc}")
    path = a.local / (row['run_id'] + '.json')
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding='utf-8')
    tmp.rename(path)
    print(path)
    if a.drop:
        try:
            publish(path, a.drop)
        except OSError as exc:
            print(f"Saved locally. Retry with --resend --drop. {exc}", file=sys.stderr)
            return 2
    for err in row["errors"]:
        print(err, file=sys.stderr)
    return int(bool(row["errors"]))


if __name__ == "__main__":
    sys.exit(main())
