# Model capacity and phone reports

Use a separate row per **device, backend, workload and model level**. Capacity means the largest tested level that completed and met the operator's requirements for speed, memory and stability. Always show the measured throughput and the next failed or untested level. Never extrapolate a maximum model size from installed memory or a smaller test.

## Native inference on Windows, macOS or Linux

Use a local llama-bench binary on each host. The portable Windows ZIP includes Python for inference. Source checkouts use a local Python 3.10+ interpreter. On macOS and Linux use Python 3.10+ and replace capacity.cmd with python3 capacity.py. Put each GGUF on the local machine and use the same file hashes and llama.cpp commit. No download is initiated. Start small, use only models you have rights to, and set the largest level individually for each host. As one possible ladder, test a common family at roughly 0.5B, 1.5B, 3B, 7B and 14B with consistent quantization. Keep the original Llama 2 reference result separate when comparing across families.

```powershell
.\capacity.cmd --backend gpu --llama-bench "C:\bench\llama-bench.exe" --model "small=C:\models\small.gguf" --model "medium=C:\models\medium.gguf" --model "large=C:\models\large.gguf" --drop "\\server\capacity\$env:COMPUTERNAME"
```

```sh
python3 capacity.py --backend cpu --llama-bench /opt/bench/llama-bench --model small=/models/small.gguf --model medium=/models/medium.gguf --drop "/Volumes/Reports/$(hostname)"
```

Repeat with the other backend as needed. CPU uses zero offload and physical cores. GPU requests 99 layers and checks the accelerator list. Inspect the raw device and layer details to distinguish mixed CPU/GPU runs. Prompt processing uses 512 tokens, generation uses 128 and each test runs five repetitions. Each supplied file gets its SHA-256 and a row with prompt and generation rates or the actual error. A load failure can have many causes. Record it as a failure until investigated. Constrain the file list before starting on a low-memory machine. These sweeps do not protect the operating system from memory pressure.

## Synthetic GPT training on native hosts

Use a **PyTorch-enabled** interpreter on that device. The Windows embedded runtime does not include PyTorch. Each level is a new process with a fresh synthetic GPT, FP32 weights, AdamW, 8192 vocabulary entries, batch 2, sequence length 256, three warmups and at least 60 seconds of timed training. The wrapper imports the architecture only. It does not change the 10-minute reference test. These custom levels measure training steps on random tokens, not fine-tuning of the GGUF files.

| Level | Width | Layers | Heads |
| --- | ---: | ---: | ---: |
| S | 256 | 4 | 4 |
| M | 512 | 8 | 8 |
| L | 768 | 12 | 12 |
| XL | 1024 | 24 | 16 |

```sh
python capacity.py --train-through M --device auto
```

The default device is CUDA when available, then Apple MPS, then CPU. Start with S and check memory headroom before selecting a higher limit. Training stops at the first failure or timeout. The JSON includes actual parameter count, tokens/s and CUDA peak tensor memory where available. Other device memory fields are left blank. For cross-device comparisons match level, precision, backend and framework build. Record distributed training separately.

## Phones, tablets and a common browser comparison

Open phone.html in a modern browser or serve the single file from an approved internal HTTPS site. A file-preview app may show the HTML without running JavaScript. No external scripts or network calls are required. Use a short stable device label, keep the tab visible, and tap **Run on this device**. Save or share the resulting JSON to the capacity folder using the OS file picker. The page has no access to the device hostname or a remote share unless the user chooses a destination.

Training is opt-in. Leave the checkbox clear for inference, memory and storage only. Browser training is a small synthetic test and does not establish native LLM training support. Run the same page on desktop browsers for a common baseline. It tests a CPU-only dense neural network with one tanh hidden layer at widths 64, 256 and 512, in forward and SGD training modes. Each timing window lasts at least two seconds. It reports examples/s, a 32 MiB typed-array copy test, and 16 MiB IndexedDB write/read transaction rates. Browser storage includes caching, serialization and transaction overhead. It cannot report raw SSD speeds. Discard interrupted runs. Do not compare this profile to native token rates or use it to infer LLM fit. A native phone app with a matching llama.cpp build and identical GGUF files would be needed for the same LLM benchmark on mobile. Leave phone LLM throughput empty until measured.

## One collector for both model profiles

Keep the capacity folder separate from fleet inventory. Use the same share permissions as in FLEET.md. Copy saved phone reports into it. A disconnected native client saves locally in the home directory under swarm-capacity. To retry, copy the JSON into the share without editing it.

```powershell
.\capacity.cmd --collect "\\server\capacity" --csv ".\capacity-$(Get-Date -Format yyyyMMdd-HHmmss).csv"
```

Use the profile, kind, level and backend columns to group like measurements. Filter to completed rows and compare by the relevant speed column. Keep failed rows visible in a separate table with their errors. Keep the original JSON for auditing. The shared folder and website are deployment options. This kit does not create a server or remotely start jobs on other devices.
