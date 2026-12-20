#!/usr/bin/env python3
"""Unit test & microbenchmark for strix::sparse_mqa_bf16 vs Triton triton_sparse_mqa_fwd."""
import math
import torch
import vllm_strix.ops as sops
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fwd


def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    torch.manual_seed(0)
    device = "cuda"
    H, D, topk = 8, 256, 2048
    scale = 1.0 / math.sqrt(D)

    for T, num_kv, label in [(128, 512, "T=128 small"), (2048, 2048, "T=2048 causal"), (3475, 3475, "T=3475 prefill")]:
        q = (torch.randn(T, H, D, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        kv = (torch.randn(num_kv, 1, 2 * D, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        indices = torch.randint(0, num_kv, (T, 1, topk), dtype=torch.int32, device=device)
        # Put some -1s and varying topk_length to test edge cases
        topk_len = torch.clamp(torch.arange(1, T + 1, dtype=torch.int32, device=device), max=topk)
        if T == 128:
            topk_len[0] = 0  # test empty row (+inf lse, -inf max_logits, 0 out)
            indices[1, 0, 5:10] = -1

        out_hip, max_hip, lse_hip = sops.sparse_mqa_bf16_fwd(q, kv, indices, scale, topk_len)
        out_tri, max_tri, lse_tri = triton_sparse_mqa_fwd(q, kv, indices, scale, None, topk_len)

        diff = (out_hip.float() - out_tri.float()).abs()
        cos = torch.nn.functional.cosine_similarity(out_hip.float().flatten(), out_tri.float().flatten(), dim=0).item()
        lse_ok = torch.allclose(
            torch.nan_to_num(lse_hip, posinf=1e6, neginf=-1e6),
            torch.nan_to_num(lse_tri, posinf=1e6, neginf=-1e6),
            atol=1e-2, rtol=1e-2,
        )
        max_ok = torch.allclose(
            torch.nan_to_num(max_hip, posinf=1e6, neginf=-1e6),
            torch.nan_to_num(max_tri, posinf=1e6, neginf=-1e6),
            atol=1e-2, rtol=1e-2,
        )
        assert cos > 0.9999 and lse_ok and max_ok, f"FAIL {label}: cos={cos} max={diff.max()} lse_ok={lse_ok} max_ok={max_ok}"

        ms_tri = bench(lambda: triton_sparse_mqa_fwd(q, kv, indices, scale, None, topk_len), iters=5, warmup=2)
        ms_hip = bench(lambda: sops.sparse_mqa_bf16_fwd(q, kv, indices, scale, topk_len), iters=10, warmup=3)
        print(
            f"  {label:16s}: Triton {ms_tri:6.2f} ms -> HIP WMMA {ms_hip:5.2f} ms ({ms_tri/ms_hip:5.2f}x faster!) | "
            f"cos={cos:.6f} max_diff={diff.max().item():.4f} lse_ok={lse_ok}"
        )


if __name__ == "__main__":
    main()
