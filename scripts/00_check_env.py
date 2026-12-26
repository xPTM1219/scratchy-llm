#!/usr/bin/env python3
"""Check the ROCm/PyTorch environment and benchmark a bf16 matmul.

Prints torch version, HIP version, GPU availability/name, free VRAM, and the
measured TFLOPS of a 4096x4096 bf16 matmul. Falls back to CPU when no GPU is
available (it prints a clear warning).
"""
import sys
import time

import torch


def main():
    print(f"torch: {torch.__version__}")
    print(f"hip: {torch.version.hip}")
    available = torch.cuda.is_available()
    print(f"cuda.is_available: {available}")
    if available:
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        print(f"device: {name}")
        print(f"gfx/arch: {getattr(props, 'gcnArchName', 'n/a')}")
        print(f"vram: free={free / 1e9:.2f} GB total={total / 1e9:.2f} GB")
        arch = getattr(props, "gcnArchName", "")
        if "gfx1201" not in arch:
            print(
                f"ERROR: device 0 is {arch} ({name}), not gfx1201 (RX 9070 XT). "
                "Set HIP_VISIBLE_DEVICES=0 to select the RX 9070 XT; device 1 is "
                "the gfx1036 iGPU, which has no kernels in the gfx1201 wheel."
            )
        device, dtype = "cuda", torch.bfloat16
    else:
        print("WARNING: no ROCm/CUDA GPU visible; running the matmul on CPU")
        if "hip" not in torch.__version__ and torch.version.hip is None:
            print("WARNING: this torch build has no ROCm support")
        device, dtype = "cpu", torch.bfloat16

    n = 4096
    x = torch.randn(n, n, device=device, dtype=dtype)
    # warm up
    for _ in range(3):
        y = x @ x
    if available:
        torch.cuda.synchronize()
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        y = x @ x
    if available:
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = 2 * n * n * n / dt / 1e12
    print(f"matmul 4096^3 bf16 on {device}: {dt * 1e3:.2f} ms, {tflops:.2f} TFLOPS")
    print(f"mean of result: {y.float().mean().item():.6f}")

    if device == "cuda":
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        ok = (
            torch.version.hip is not None
            and available
            and "9070" in name
            and "gfx1201" in arch
            and tflops > 5
        )
    else:
        ok = False
    print(f"env_check: {'OK' if ok else 'NOT_READY'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
