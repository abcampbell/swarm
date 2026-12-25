# Swarm network benchmark prototype

Use one copy per machine. A client benchmarks itself, writes its own JSON, then optionally copies the completed file to a shared folder. One operator turns those reports into a CSV. No agent service, network scanning, shared CSV locks or administrator privileges are needed for the core tests.

For inference and training sweeps, phone support and capacity.csv, read [CAPACITY.md](CAPACITY.md). Start with [phone.html](phone.html) for a common browser test.

## Start locally

Run these commands in the benchmarks directory. The portable Windows ZIP includes the Python 3.13.17 embedded runtimes and license files for ARM64 and x64. Source checkouts use an installed Python 3.10+ interpreter. This prototype has not been signed. Follow the machine's application controls.

```powershell
.\fleet.cmd --disk-dir "$env:TEMP" --disk-label system
```

The default report directory is `swarm-reports` under the user's home folder. A disk test runs only with an explicit directory. Choose a local directory on the drive being tested. Each run creates a unique scratch directory, writes and reads 1 GiB, then removes its own scratch file. It requires 6 GiB free and leaves existing files alone. Run again with a different directory and label to measure another drive. Avoid cloud-synced folders, network volumes and deduplicated volumes. An interrupted run can leave a scratch directory.

For Linux or macOS, use `python3 fleet.py` with Python 3.10 or newer and the same flags. Use a native interpreter. The non-Windows paths are untested.

## Collect on the LAN

1. Put the kit on a read-only distribution share. Give each machine a separate writable subfolder on an existing authenticated SMB share. Give the collector read access to all subfolders. Each client needs permission to create, rename and read back its own files. Use OS permissions, never a password in a command or report.
2. Replace the example server, share and host paths with real ones. The following Windows example assumes the administrator has already created one subfolder per computer.
3. Start a run while plugged in and idle. Use the same power mode and kit version across machines. Stage models locally before timing. Collect after the clients finish.

```powershell
$drop = "\\server\reports\$env:COMPUTERNAME"
.\fleet.cmd --disk-dir "$env:TEMP" --disk-label system --drop $drop
```

Reports have random IDs. The client saves locally first and renames each uploaded file from a temporary suffix after the copy completes. An unavailable share leaves the local copy in place. Replay only the reports you want to share by using a dedicated local directory per campaign with `--local` on both run and resend.

```powershell
.\fleet.cmd --resend --drop $drop
.\fleet.cmd --collect "\\server\reports" --csv ".\fleet-$(Get-Date -Format yyyyMMdd-HHmmss).csv"
```

The collector reads the selected directory and one subdirectory level. It ignores unfinished files and skips duplicate run IDs. Output must be a new file. Repeated runs have different IDs. The collector assumes trusted participants. Hostnames are labels, not authenticated identities. Review errors before sharing reports because tool diagnostics can include paths. Upload only to a trusted folder. No credentials, models or scratch files are needed in that folder.

## Optional AI workload

The included run.py and train_bench.py are unchanged copies of the supplied harness. Follow AGENTS.md for preparation. Inference only needs a compatible llama-bench binary and a locally authorized model. Training is disabled by default. For training, add --train with --ai and supply --ai-python pointing to a local Python environment with PyTorch and NumPy. These are hardware-specific and are excluded from this small ZIP. On hosts with a single CUDA GPU plus an NVIDIA NPU, add `--gpu0-only` to route nvidia-smi queries to GPU 0. Omit that flag on multi-GPU machines. Leave training off with less than 12 GiB of RAM. The launcher also skips training automatically if it detects that condition.

```powershell
.\fleet.cmd --disk-dir "$env:TEMP" --disk-label system --ai --llama-bench "C:\bench\llama-bench.exe" --model "C:\bench\llama-2-7b.Q4_0.gguf" --drop $drop
```

With --ai --train and no model, the harness attempts training only. Without --train, AI runs inference only and the training fields stay empty. Raw AI results are embedded in the host JSON. Blank metrics mean skipped, unavailable or failed. Inspect errors and the raw record before using a row. Exit codes are 0 for completed requested tests, 1 for failed stages and 2 for an upload failure or invalid arguments. The harness uses its original benchmark defaults. For automatic offline AI deployment, package separate tested runtime bundles per OS, CPU architecture and accelerator, each with a signed manifest and checksums. Keep the licensed GGUF in an access-controlled cache. Validate the model and runtime locally before running. Driver changes should always be a separate operator decision.

## What to compare

| Field | Measurement |
| --- | --- |
| cpu_1_mib_s and cpu_all_mib_s | Median throughput of three 3-second zlib level 1 runs after warmup. Each 1 MiB input contains 512 KiB of repeatable pseudorandom bytes followed by zeros. Compare like Python and zlib builds. Worker count is capped at 256. |
| ram_bytes and ram_copy_gib_s | Physical memory visible to the OS and single-thread copy payload rate. Median of five passes of eight 256 MiB copies. This measures a memory copy workload, not peak bus bandwidth. |
| disk_write_mib_s and disk_read_mib_s | Sequential 4 MiB operations at queue depth one, 1 GiB total per direction. Write timing includes a flush. Uses Windows unbuffered write-through, Linux O_DIRECT or macOS F_NOCACHE. Block sequence markers are checked on read. The device's own cache may affect results. Compare like modes. |
| CPU and GPU inference | Same GGUF hash, llama.cpp commit and test sizes. Report prompt and generation separately. |
| Training | Match PyTorch, device type and precision. Compare the same number of devices. Keep raw samples, error messages and power data. |

For a fleet comparison, repeat the complete run three times per machine. Keep every row, compare medians within matching configurations and investigate outliers. Never substitute a zero for an unavailable measurement.
