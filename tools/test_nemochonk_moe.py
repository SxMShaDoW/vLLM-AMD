#!/usr/bin/env python3
"""Unit test + microbenchmark for Mistral 5 NemoChonk non-gated MXFP4 MoE on gfx1151."""
import time
import torch
import vllm_strix.ops  # noqa: F401
from vllm_strix.ops import _mx_dequant


def ref_moe_mxfp4_clamped_relu2(x, topk_weights, topk_ids, w1, s1, w2, s2, limit=16.0):
    T, H = x.shape
    top_k = topk_ids.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    for t in range(T):
        for s in range(top_k):
            e = int(topk_ids[t, s].item())
            w = float(topk_weights[t, s].item())
            W1 = _mx_dequant(w1[e], s1[e], x.dtype)  # [I, H]
            W2 = _mx_dequant(w2[e], s2[e], x.dtype)  # [H, I]
            h = (x[t : t + 1] @ W1.t()).float()
            clamped = (limit * torch.tanh(h / limit)).to(x.dtype)
            act = torch.nn.functional.relu(clamped).square().to(x.dtype)
            y = (act @ W2.t()).float() * w
            out[t] += y.squeeze(0)
    return out.to(x.dtype)


def bench(fn, iters=30, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters * 1000.0  # us


def main():
    torch.manual_seed(42)
    device = "cuda"
    E, H, I, top_k = 64, 768, 2048, 10
    limit = 16.0

    # Random MXFP4 weights (E2M1 nibbles 0..15, E8M0 exponents around 120..126)
    w1 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(120, 127, (E, I, H // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    s2 = torch.randint(120, 127, (E, H, I // 32), dtype=torch.uint8, device=device)

    for T, label in [(1, "T=1 single"), (4, "T=4 MTP-k3 dedup"), (64, "T=64 WMMA"), (512, "T=512 WMMA")]:
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        # Realistic repeated experts across tokens for T=4
        if T == 4:
            base = torch.randperm(E, device=device)[:14]
            ids = torch.stack([base[torch.randperm(14, device=device)[:top_k]] for _ in range(T)]).to(torch.int32)
        else:
            ids = torch.stack([torch.randperm(E, device=device)[:top_k] for _ in range(T)]).to(torch.int32)
        tw = torch.softmax(torch.randn(T, top_k, device=device), dim=-1) * 3.16

        out = torch.ops.strix.moe_mxfp4(x, tw, ids, w1, s1, w2, s2, None, limit, 0.0, 0.0, True)
        if T <= 64:
            ref = ref_moe_mxfp4_clamped_relu2(x, tw, ids, w1, s1, w2, s2, limit)
            diff = (out.float() - ref.float()).abs()
            rel = diff.max() / (ref.float().abs().max() + 1e-6)
            cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"FAIL {label}: cos={cos} max={diff.max()}"
            acc_str = f"cos={cos:.6f} max={diff.max().item():.4f} rel={rel.item():.5f}"
        else:
            acc_str = "(speed test)"

        us = bench(lambda: torch.ops.strix.moe_mxfp4(x, tw, ids, w1, s1, w2, s2, None, limit, 0.0, 0.0, True))
        uniq = int(ids.unique().numel())
        bytes_read = uniq * (I * (H // 2 + H // 32) + H * (I // 2 + I // 32))
        gbps = bytes_read / (us * 1e-6) / 1e9
        print(f"  {label:18s}: {us:7.1f} us | uniqE={uniq:2d} | {gbps:6.1f} GB/s | {acc_str}")


if __name__ == "__main__":
    main()
