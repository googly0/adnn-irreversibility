"""Step 1 check: does the GPU work, and does 4-bit (bitsandbytes) work on it?
Downloads nothing. Takes under a minute.

Run inside the adnn environment, from the repo root:
    python scripts/02_gpu_smoke_test.py
Writes results/gpu_smoke_test.json
"""
import json
import pathlib
import sys
import time

report = {"python": sys.version.split()[0], "ok": False}
try:
    import torch
    report["torch"] = torch.__version__
    report["torch_cuda_build"] = torch.version.cuda
    report["cuda_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see the GPU (CPU-only build or driver problem)")

    dev = torch.device("cuda")
    report["gpu"] = torch.cuda.get_device_name(0)
    report["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    free_b, total_b = torch.cuda.mem_get_info()
    report["vram_free_gb_at_start"] = round(free_b / 2**30, 2)
    report["vram_total_gb"] = round(total_b / 2**30, 2)
    report["bf16_supported"] = torch.cuda.is_bf16_supported()

    # 1) plain fp16 matmul on the GPU
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        b = a @ a
    torch.cuda.synchronize()
    report["fp16_matmul_tflops"] = round(20 * 2 * 2048**3 / (time.time() - t0) / 1e12, 1)
    report["matmul_finite"] = bool(torch.isfinite(b).all())

    # 2) 4-bit NF4 linear layer via bitsandbytes
    import bitsandbytes as bnb
    report["bitsandbytes"] = bnb.__version__
    torch.manual_seed(0)
    ref = torch.nn.Linear(1024, 1024, bias=False).half()
    q = bnb.nn.Linear4bit(1024, 1024, bias=False, compute_dtype=torch.float16, quant_type="nf4")
    q.load_state_dict(ref.state_dict())
    ref, q = ref.to(dev), q.to(dev)          # moving to GPU quantises the weights
    x = torch.randn(8, 1024, device=dev, dtype=torch.float16)
    with torch.no_grad():
        y_ref, y_q = ref(x), q(x)
    rel_err = ((y_q - y_ref).norm() / y_ref.norm()).item()
    report["nf4_relative_error"] = round(rel_err, 4)
    report["nf4_weight_bytes"] = int(q.weight.numel() * q.weight.element_size())
    report["fp16_weight_bytes"] = int(ref.weight.numel() * ref.weight.element_size())
    report["ok"] = bool(torch.isfinite(y_q).all()) and rel_err < 0.3 and report["matmul_finite"]
except Exception as e:
    report["error"] = f"{type(e).__name__}: {e}"

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
(out / "gpu_smoke_test.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("\nPASS" if report["ok"] else "\nFAIL - paste this output")
