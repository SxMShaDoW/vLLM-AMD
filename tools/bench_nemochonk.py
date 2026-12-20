#!/usr/bin/env python3
"""Benchmark and quality/KLD harness for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)."""
import argparse
import json
import math
import re
import time
import urllib.request

BASE = "http://127.0.0.1:8080"


def post_json(path: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_text(path: str) -> str:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return r.read().decode()


def get_model_name() -> str:
    data = json.loads(get_text("/v1/models"))
    return data["data"][0]["id"]


def parse_metrics() -> dict[str, float]:
    txt = get_text("/metrics")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\\-]+)$", line)
        if m:
            k, v = m.group(1), float(m.group(2))
            if any(
                s in k
                for s in (
                    "spec_decode_num_drafts",
                    "spec_decode_num_draft_tokens",
                    "spec_decode_num_accepted_tokens",
                    "prompt_tokens_total",
                    "generation_tokens_total",
                    "time_to_first_token",
                    "inter_token_latency",
                )
            ):
                out[k] = out.get(k, 0.0) + v
    return out


def stream_chat(
    model: str,
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    extra: dict | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    if temperature > 0:
        payload["top_p"] = 1.0
        payload["min_p"] = 0.005
    if extra:
        payload.update(extra)
    m0 = parse_metrics()
    t0 = time.perf_counter()
    t_first = None
    content = []
    reasoning = []
    usage = None
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning") or delta.get("reasoning_content")
                if (c or rc) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content.append(c)
                if rc:
                    reasoning.append(rc)
    t_end = time.perf_counter()
    m1 = parse_metrics()
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", 0)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    tok_s = max(ctok - 1, 0) / gen_s if ctok > 1 else 0.0
    prefill_s = ptok / max(ttft, 1e-6)
    drafts = sum(v for k, v in m1.items() if "spec_decode_num_drafts_total" in k) - sum(
        v for k, v in m0.items() if "spec_decode_num_drafts_total" in k
    )
    acc = sum(v for k, v in m1.items() if "spec_decode_num_accepted_tokens_total" in k) - sum(
        v for k, v in m0.items() if "spec_decode_num_accepted_tokens_total" in k
    )
    mean_acc = (acc / drafts) if drafts > 0 else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": ttft,
        "gen_s": gen_s,
        "prefill_tok_s": prefill_s,
        "decode_tok_s": tok_s,
        "drafts": int(drafts),
        "accepted": int(acc),
        "mean_accept": mean_acc,
        "tok_per_step": 1.0 + mean_acc,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
    }


def make_long_prompt(target_words: int, tag: str) -> str:
    # Unique filler per run so prefix cache doesn't distort cold prefill measurement
    paras = []
    for i in range(target_words // 30 + 1):
        paras.append(
            f"[{tag}-{i}] The distributed telemetry pipeline recorded sensor batch {i * 17 + 3} "
            f"with throughput {100 + (i % 97)}.{(i * 7) % 10} MB/s across channels alpha, beta, "
            f"gamma and delta while maintaining strict deterministic checksum ordering."
        )
    return "\n".join(paras) + "\n\nRespond with exactly one word: OK."


def capture_kld_trace(model: str) -> list[dict]:
    prompts = [
        "Write a concise Python function implementing A* shortest path on a 2D grid with obstacles.",
        "Explain why RDNA 3.5 wave32 WMMA instructions require coalesced 64-byte memory loads for peak bandwidth.",
        "Solve step by step: find all integers n such that n^2 + 19n + 92 is a perfect square.",
    ]
    traces = []
    for p in prompts:
        resp = post_json(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "logprobs": True,
                "top_logprobs": 16,
            },
        )
        choice = resp["choices"][0]
        lp = (choice.get("logprobs") or {}).get("content") or []
        tokens = []
        for item in lp:
            tokens.append(
                {
                    "token": item["token"],
                    "logprob": item["logprob"],
                    "top": {t["token"]: t["logprob"] for t in item.get("top_logprobs", [])},
                }
            )
        traces.append({"prompt": p, "tokens": tokens})
    return traces


def compare_kld(ref: list[dict], cur: list[dict]) -> dict:
    total_kld = 0.0
    n_pos = 0
    exact_match = 0
    total_tok = 0
    for r_tr, c_tr in zip(ref, cur):
        rt, ct = r_tr["tokens"], c_tr["tokens"]
        for a, b in zip(rt, ct):
            total_tok += 1
            if a["token"] == b["token"]:
                exact_match += 1
            # Match prefix only for fair next-token distribution KLD
        # Compare token-by-token up to first divergence (teacher-forced prefix)
        for a, b in zip(rt, ct):
            p_map = a["top"]
            q_map = b["top"]
            # Renormalize p over ref top-k
            z_p = sum(math.exp(v) for v in p_map.values())
            floor_q = min(q_map.values()) - 2.0 if q_map else -20.0
            kl = 0.0
            for tok, lp in p_map.items():
                p = math.exp(lp) / max(z_p, 1e-12)
                lq = q_map.get(tok, floor_q)
                kl += p * max(lp - lq, 0.0)
            total_kld += kl
            n_pos += 1
            if a["token"] != b["token"]:
                break
    return {
        "kld_prefix": total_kld / max(n_pos, 1),
        "prefix_positions": n_pos,
        "exact_match": exact_match,
        "total_tokens": total_tok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-ref", help="Save baseline KLD trace JSON")
    ap.add_argument("--compare-ref", help="Compare against baseline KLD trace JSON")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-kld", action="store_true")
    args = ap.parse_args()

    model = get_model_name()
    print(f"Model: {model}")

    # Warmup
    w = stream_chat(model, [{"role": "user", "content": "Say hi in 3 words."}], max_tokens=32, temperature=0.0, reasoning_effort="low")
    print(f"Warmup: {w['completion_tokens']} tok, {w['decode_tok_s']:.1f} tok/s, accept {w['mean_accept']:.2f}")

    # Decode suite
    cases = [
        ("code_low_t0", "Write a complete, clean Python LRU cache with TTL expiration and O(1) get/put using a doubly linked list and dict. Include unit tests.", 512, 0.0, "low"),
        ("prose_low_t1", "Write a clear, detailed technical overview of how unified memory architectures on modern APUs change LLM inference optimization compared to discrete GPUs.", 512, 1.0, "low"),
        ("math_high_t0", "Find the number of ordered pairs of positive integers (a, b) such that 1/a + 1/b = 1/2026. Show your complete derivation.", 512, 0.0, "high"),
    ]
    print("\n=== DECODE BENCHMARKS (c=1) ===")
    for name, prompt, mt, temp, eff in cases:
        r = stream_chat(model, [{"role": "user", "content": prompt}], max_tokens=mt, temperature=temp, reasoning_effort=eff)
        print(
            f"  {name:14s}: {r['decode_tok_s']:6.1f} tok/s | {r['completion_tokens']:4d} tok in {r['gen_s']:5.2f}s | "
            f"TTFT {r['ttft_s']*1000:6.0f} ms | accept {r['mean_accept']:.2f} ({r['tok_per_step']:.2f} tok/step)"
        )

    if not args.skip_prefill:
        print("\n=== COLD PREFILL BENCHMARKS (c=1) ===")
        tag = f"pf{int(time.time())}"
        for label, words in [("~2K", 1200), ("~4K", 2500), ("~8K", 5100), ("~16K", 10200)]:
            p = make_long_prompt(words, f"{tag}_{label}")
            r = stream_chat(model, [{"role": "user", "content": p}], max_tokens=16, temperature=0.0, reasoning_effort="low")
            print(
                f"  prefill {label:4s} ({r['prompt_tokens']:5d} tok): {r['prefill_tok_s']:7.1f} tok/s | TTFT {r['ttft_s']:6.2f}s"
            )

    if not args.skip_kld and (args.save_ref or args.compare_ref):
        print("\n=== KLD & GREEDY TRACE ===")
        tr = capture_kld_trace(model)
        if args.save_ref:
            with open(args.save_ref, "w") as f:
                json.dump(tr, f)
            print(f"Saved reference trace ({sum(len(x['tokens']) for x in tr)} tokens) -> {args.save_ref}")
        if args.compare_ref:
            ref = json.load(open(args.compare_ref))
            res = compare_kld(ref, tr)
            print(f"KLD vs ref: {res['kld_prefix']:.5f} over {res['prefix_positions']} prefix pos | greedy match {res['exact_match']}/{res['total_tokens']}")


if __name__ == "__main__":
    main()
