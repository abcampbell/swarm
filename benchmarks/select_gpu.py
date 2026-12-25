"""Select the CUDA GPU for nvidia-smi queries on Windows systems with an NPU."""
import runpy
import subprocess
import sys
original_run = subprocess.run
def run_for_gpu(args, *positional, **options):
    if isinstance(args, list) and args[0] == "nvidia-smi":
        args = [args[0], "--id=0", *args[1:]]
    return original_run(args, *positional, **options)
subprocess.run = run_for_gpu
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
