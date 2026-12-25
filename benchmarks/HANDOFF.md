# Run and return a Swarm benchmark

Start here for a fleet request. Run only on the device the requester identified. Use the scripts from this folder. The reference test in AGENTS.md is an optional stage of this workflow. Its comparison rules apply whenever the model or training is enabled.

## Get the kit from GitHub

Use a fresh local directory. This public branch can be read without GitHub write access.

```sh
git clone --depth 1 --single-branch --branch benchmarks https://github.com/abcampbell/swarm.git swarm-benchmark
cd swarm-benchmark
git rev-parse HEAD
```

If Git is unavailable, [download the branch source](https://github.com/abcampbell/swarm/archive/refs/heads/benchmarks.zip) and extract it. Follow the device's security policy. The GitHub source includes no Python runtime, model weights or llama.cpp executables. Use Python 3.10+ for desktop tests. The [phone test](phone.html) runs independently in a browser after you download the HTML file.

**Return the JSON directly.** The GitHub repository is public. Keep results off GitHub unless the requester explicitly approves publishing them. A local path alone will not reach the requesting agent.

## One run

1. Extract the kit locally or use a fresh checkout. Work from the directory containing `benchmarks`. Plug in laptops and let background downloads and other heavy work finish. Avoid closing programs with unsaved work. Ask before installing system packages or drivers. Never disable OS protections.
2. Check for a local scratch directory with 6 GiB free. The disk test creates a unique temporary file, writes and reads 1 GiB and cleans it up. Use `--disk-dir PATH` for a specific local drive or `--skip-disk` if inappropriate. Do not choose a network mount or cloud sync folder. Running without a label uses the machine hostname. Use `--label device-03` for a nonidentifying alias.
3. Run the matching command. The portable Windows ZIP contains native ARM64 and x64 Python. A source checkout and macOS or Linux require Python 3.10+ with the standard library. There is no pip step for the basic tests.

| Device | Command |
| --- | --- |
| Windows | `benchmarks\agent.cmd` in Command Prompt or `.\benchmarks\agent.cmd` in PowerShell |
| macOS or Linux | `python3 benchmarks/agent.py` |
| Any system with Python 3.10+ | `python benchmarks/agent.py` |
| Phone or browser only | Open `benchmarks/phone.html` in a browser. Keep training unchecked. Enter a label, run, and save or share the downloaded JSON. If a file preview blocks scripts, use an approved HTTPS host for this single HTML file. |

The desktop command measures CPU compression, memory copies, sequential disk write/read and three small CPU neural networks. The networks time one hidden layer with tanh activation and widths 64, 256 and 512. They report examples/s. Browser measurements have their own profile. Compare like profiles and code hashes. Never convert a synthetic score to language-model tokens/s.

## Optional model and training stages

If a compatible llama-bench is on PATH and the authorized file `llama-2-7b.Q4_0.gguf` is present in the working directory, the kit folder or its parent, the agent command runs the unchanged LLM benchmark too. Otherwise pass both `--llama-bench PATH` and `--model FILE` when available. The reference model SHA-256 is `78b8f9777dd620ad29cd2cffb6653b17fa8a5b1fddc1b8821180d60eedd24d48`. Match build `237d044` for direct comparison. On one NVIDIA GPU plus an NVIDIA NPU use `--gpu0-only`. Leave missing metrics empty and explain skipped stages. Do not download a model or change drivers just to complete the optional stage without authorization.

Training is off by default. Only use `--train --ai-python PATH` if the requester asks for it, the target has at least 12 GiB RAM and that Python environment has compatible PyTorch and NumPy. More model sizes are available through [CAPACITY.md](CAPACITY.md). For a phone use the browser profile and report actual browser results only.

## Return the result

- The last printed path points to `benchmarks/results/<run-id>.zip`. It contains only the JSON with samples and the CSV row. The same files are unpacked next to it under `<run-id>/`. Exit code 1 can still produce a usable partial report. Preserve failed stages and blank metrics. If the script exits before creating a ZIP, provide its output and the error.
- Check the report for hostnames, private paths or other identifiers before sharing. If needed, rerun with a neutral label. Never send credentials, model files or virtual environments. Report the test version, device, completed stages, missing stages and errors. Attach `benchmarks/results/<run-id>/<run-id>.json` or the downloaded phone JSON to your reply. Include the CSV if useful. If attachments are unavailable, paste the reviewed JSON in a code block.
- If the requester authorized a repository submission, use the specified destination, a unique branch such as `bench-results/<run-id>` and an individual `reports/<run-id>/<run-id>.json`. Copy just the original JSON after review. A phone report uses its internal run_id for the filename. Commit only that file, push the new branch, open a pull request against the requested base and return the URL. Do not overwrite another result, push straight to the base branch or merge the PR. If publication is unauthorized or access fails, use the attachment route. Never publish machine details to a public repository without explicit permission.
- On the receiving machine, collect standard reports with `python benchmarks/fleet.py --collect reports --csv fleet.csv`. Use `python benchmarks/capacity.py --collect reports --csv capacity.csv` for browser and model sweeps. Both read the selected folder and one directory level below it. Choose new CSV filenames on repeat runs. See [FLEET.md](FLEET.md) for a shared folder alternative.

## If a revision is needed

Preserve the first report. Reproduce the failure, make a minimal portability fix on a separate branch or in a copy, and rerun on the same device. Keep the supplied run.py, train_bench.py and default sizes unchanged. For an intentional new workload, create a separate named profile. Add a regression test for any fix, run the tests and explain what changed. Return the diff or a separate pull request plus both reports. A Git checkout records the current commit. The JSON also records source file hashes so local edits can be distinguished before commit. Never fix a result by hand.
