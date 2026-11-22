"""Step 0: hardware and software check. Read-only: installs and downloads nothing.

Run from the repo root:   python scripts/00_check_env.py
Writes results/env_check.json and prints a readable summary.
"""
import importlib
import json
import pathlib
import platform
import shutil
import subprocess
import sys

report = {}


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # tool missing, timeout, etc.
        return f"NOT AVAILABLE ({type(e).__name__})"


report["os"] = platform.platform()
report["python"] = sys.version.split()[0]
report["python_executable"] = sys.executable
report["cpu"] = platform.processor()
total, used, free = shutil.disk_usage(pathlib.Path.home())
report["disk_free_gb_home_drive"] = round(free / 2**30, 1)

try:
    import psutil
    report["ram_total_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    report["ram_available_gb"] = round(psutil.virtual_memory().available / 2**30, 1)
except ImportError:
    report["ram_total_gb"] = "psutil not installed"

report["nvidia_smi"] = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                            "--format=csv,noheader"])
report["java"] = run(["java", "-version"]).splitlines()[0] if "NOT AVAILABLE" not in run(["java", "-version"]) else "NOT AVAILABLE"
report["git"] = run(["git", "--version"])

packages = {}
for name in ["torch", "transformers", "accelerate", "bitsandbytes", "sklearn", "numpy",
             "matplotlib", "scienceworld", "pytest", "yaml"]:
    try:
        mod = importlib.import_module(name)
        packages[name] = getattr(mod, "__version__", "installed")
    except Exception as e:
        packages[name] = f"missing ({type(e).__name__})"
report["packages"] = packages

try:
    import torch
    report["torch_cuda_available"] = torch.cuda.is_available()
    report["torch_cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["vram_free_gb"] = round(free_b / 2**30, 2)
        report["vram_total_gb"] = round(total_b / 2**30, 2)
        report["bf16_supported"] = torch.cuda.is_bf16_supported()
except Exception as e:
    report["torch_error"] = f"{type(e).__name__}: {e}"

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
(out / "env_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("\nSaved to results/env_check.json")
