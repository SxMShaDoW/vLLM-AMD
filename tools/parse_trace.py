#!/usr/bin/env python3
"""Summarize GPU kernel time from a vLLM PyTorch CUDA/HIP profiler trace (.json or .json.gz)."""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict


def load_trace(path: str) -> dict:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def categorize(name: str) -> str:
    n = name.lower()
    if "moe_mx" in n or "moe_wmma" in n or "clamped_relu2" in n or "moe_combine" in n or "moe_align" in n or "sigmoid_bias_topk" in n:
        return "MoE (MXFP4/router)"
    if "w8_gemv" in n or "w8_dequant" in n or "w8_i8_wmma" in n or "w4_gemv" in n or "w4_g128" in n:
        return "Strix W8/W4 linear"
    if "allreduce" in n or "usb4" in n or "tbstream" in n or "ring" in n:
        return "USB4 AllReduce"
    if "wide_read" in n or "wide_residual" in n or "rms_norm" in n or "layernorm" in n:
        return "WideRes / Norms"
    if "gated_delta" in n or "conv1d" in n or "chunk_" in n or "fused_recurrent" in n or "log_decay" in n or "gdp" in n:
        return "GDP LinearAttn"
    if "sparse_mqa" in n or "fp8_gather" in n or "write_fp8" in n or "mqa" in n:
        return "Sparse MQA"
    if "indexer" in n or "topk" in n:
        return "DSA Indexer"
    if "gemm" in n or "cijk" in n or "cublas" in n or "hipblas" in n or "rocblas" in n or "tensile" in n or "gemv" in n:
        return "hipBLASLt BF16 GEMM"
    if "copy" in n or "memcpy" in n or "cat" in n or "elementwise" in n or "vectorized" in n or "index" in n:
        return "Elementwise / Copy"
    return "Other"


def analyze(path: str):
    data = load_trace(path)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    by_name = defaultdict(lambda: [0, 0.0])  # count, us
    by_cat = defaultdict(lambda: [0, 0.0])
    total_us = 0.0
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if "kernel" not in cat and "gpu_memcpy" not in cat:
            continue
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        name = ev.get("name", "")
        by_name[name][0] += 1
        by_name[name][1] += dur
        c = categorize(name)
        by_cat[c][0] += 1
        by_cat[c][1] += dur
        total_us += dur
    print(f"=== Trace: {os.path.basename(path)} | Total GPU kernel time: {total_us/1000:.2f} ms ===")
    print("\n--- By Category ---")
    for c, (cnt, us) in sorted(by_cat.items(), key=lambda x: -x[1][1]):
        print(f"  {c:22s}: {us/1000:8.2f} ms ({100*us/max(total_us,1):5.1f}%) | {cnt:6d} calls")
    print("\n--- Top 25 Kernels ---")
    for name, (cnt, us) in sorted(by_name.items(), key=lambda x: -x[1][1])[:25]:
        short = name if len(name) <= 90 else name[:87] + "..."
        print(f"  {us/1000:7.2f} ms ({100*us/max(total_us,1):4.1f}%) | {cnt:5d}x ({us/cnt:6.1f} us) | {short}")


if __name__ == "__main__":
    target = sys.argv[1]
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.json*")), key=os.path.getmtime)
        for f in files[-2:]:
            analyze(f)
    else:
        analyze(target)
