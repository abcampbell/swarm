# Benchmark task (for a local agent)

Goal: measure this machine's CPU inference, GPU inference and training
throughput, and append one row to `benchmarks/results/results.csv`.

## Rules
- Do not change `run.py`, `train_bench.py` or the default sizes. Changed sizes
  make rows incomparable. If something fails, report the error.
- Ask the user before installing system packages or drivers.
- The training test peaked at about 8 GB of memory in a CPU run. On machines with
  less than 12 GB, pass `--skip-train` and say so.
- Close other heavy programs first, and keep laptops plugged in.
- Report only numbers the script printed. Leave missing values empty.

## Setup
1. Python 3.10+ and PyTorch. Use a virtualenv:
   `python -m venv .venv && . .venv/bin/activate && pip install torch numpy`
   On NVIDIA, check `python -c "import torch; print(torch.cuda.is_available())"`
   prints `True`; if not, pick the matching build at https://pytorch.org.
2. llama.cpp, the same commit on every machine:
   ```
   git clone https://github.com/ggml-org/llama.cpp
   cd llama.cpp && git checkout 237d044
   cmake -B build -DCMAKE_BUILD_TYPE=Release   # NVIDIA: add -DGGML_CUDA=ON
   cmake --build build -j --target llama-bench
   ```
   Metal is on by default on Apple Silicon.
3. Model: `llama-2-7b.Q4_0.gguf` (about 3.8 GB) from
   https://huggingface.co/TheBloke/Llama-2-7B-GGUF . Copy the same file to
   every machine; the CSV records its hash.

## Windows
- Activate the virtualenv with `.venv\Scripts\activate`.
- A source build needs Visual Studio's C++ tools and puts the program in
  `llama.cpp\build\bin\Release\llama-bench.exe`.
- If you can't install those, use a prebuilt zip from
  https://github.com/ggml-org/llama.cpp/releases (CUDA build for NVIDIA). Unzip
  it into a user folder. The CSV records its commit in `llama_build`; compare
  rows only when that matches, and tell the user which release you used.
- Pass the full path of `llama-bench.exe` to `--llama-bench`, and put the run
  command on one line (PowerShell does not accept `\` line breaks).

## Run (from the repo root)
```
python benchmarks/run.py --label <machine-name> \
  --llama-bench llama.cpp/build/bin/llama-bench \
  --model llama-2-7b.Q4_0.gguf
```
Add `--usd-per-hour <rate>` for rented machines. Training takes 10 minutes per
pass, and multi-GPU machines do two passes (one GPU, then all).

## Check and report
- The exit code is 0 and the `errors` column is empty.
- `gpu_prompt_tps` is filled on any machine with a GPU. If it is empty,
  llama.cpp was built without GPU support.
- `train_last_over_first` below about 0.9 suggests thermal or power throttling.
- Send the CSV row and the JSON file next to it.

## Reading the numbers
- `*_prompt_tps` mostly reflects compute; `*_gen_tps` mostly memory bandwidth.
- `train_tps_*` comes from a small custom model on random tokens. Compare it
  only with other rows from this script, at the same precision.
- `gpu_watts_avg` is NVIDIA board power only, not whole-system power.
- llama-bench uses one request at a time, so it does not show serving capacity.
