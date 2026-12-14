# SPDX-License-Identifier: Apache-2.0
"""Prepare one rank's DeepSeek-V4.1 Engram tables for the NVMe row reader.

Each Engram layer (1, 14) has 24 hash heads (n-gram 2..4 x 8 heads); head h owns a contiguous block of
primes[h] rows. A row is 256 FP8-E4M3 values + 8 E8M0 scales (per 32) = 264 bytes ("row264"). The GE2
DeepSeek GGUF already holds these rows losslessly in exactly that interleaved layout, so this tool only
locates byte ranges; it never decodes GGUF tensor data.

  --mode extract : copy this rank's heads into <out>/engram-L<layer>.bin (row264, heads back to back)
  --mode inplace : no copy; the manifest points into the source file

Both write <out>/engram_manifest.json {layer: {row_bytes, heads: [{head, rows, path, offset}]}} and,
with --verify N, compare N random rows per layer byte-for-byte with the official safetensors
(layers.L.engram.embed.weight / .scale, fetched by HTTP range request).

  python -I ds41_engram_extract.py --gguf Q2.gguf --heads 0-11 --out DIR [--mode extract|inplace] [--verify 512]
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import struct
import sys
import time

ROW = 264
HEADS = 24


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for i in range(3, math.isqrt(n) + 1, 2):
        if n % i == 0:
            return False
    return True


def engram_primes_from_config(cfg: dict) -> tuple[list[int], dict[int, list[int]]]:
    """Deterministic Engram head primes matching vllm/models/deepseek_v41/common/engram.py."""
    tc = cfg.get("text_config", cfg)
    layer_ids = list(tc["engram_layer_ids"])
    max_ngram = int(tc.get("engram_max_ngram_size", 4))
    n_heads = int(tc.get("engram_n_heads", 8))
    vocab = int(tc.get("engram_vocab_size", 16000000))
    seen: set[int] = set()
    out: dict[int, list[int]] = {}
    for layer in layer_ids:
        lp: list[int] = []
        for _ in range(max_ngram - 1):
            cand = vocab
            for _ in range(n_heads):
                while not _is_prime(cand) or cand in seen:
                    cand += 1
                seen.add(cand)
                lp.append(cand)
                cand += 1
        out[layer] = lp
    expected = tc.get("engram_num_embeddings")
    if expected:
        for layer, exp_n in zip(layer_ids, expected):
            assert sum(out[layer]) == exp_n, (layer, sum(out[layer]), exp_n)
    return layer_ids, out


def gguf_meta(path):
    """Minimal GGUF v3 header walk: returns (kv dict for deepseek41.engram.*, {tensor: (abs_offset, nbytes_hint)})."""
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    assert f.read(4) == b"GGUF"
    ver = rd("I")
    assert ver == 3, ver
    n_t, n_kv = rd("Q"), rd("Q")
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rstr():
        return f.read(rd("Q")).decode()

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [rval(et) for _ in range(n)]
        return rd(sizes[t])

    kv, align = {}, 32
    for _ in range(n_kv):
        k = rstr()
        v = rval(rd("I"))
        if k.startswith("deepseek41.engram."):
            kv[k] = v
        if k == "general.alignment":
            align = v
    tens = {}
    for _ in range(n_t):
        name = rstr()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        rd("I")  # type
        off = rd("Q")
        tens[name] = (off, dims)
    base = f.tell()
    base += -base % align
    return kv, {k: (base + o, d) for k, (o, d) in tens.items()}


def parse_heads(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    assert all(0 <= h < HEADS for h in out) and len(set(out)) == len(out), s
    return out


def official_rows(layer, rows, src_headers, repo=None, rev=None):
    """Byte-exact row264 for the given row ids from the official checkpoint (range requests)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ds41_fetch_rank import Remote

    rem = Remote(repo, rev) if (repo and rev) else Remote()
    h = json.load(open(src_headers))
    out = {}
    for shard, v in h.items():
        w = v["tensors"].get(f"layers.{layer}.engram.embed.weight")
        sc = v["tensors"].get(f"layers.{layer}.engram.embed.scale")
        if not w:
            continue
        for r in rows:
            a = v["base"] + w["data_offsets"][0] + r * 256
            b = v["base"] + sc["data_offsets"][0] + r * 8
            out[r] = rem.read(shard, a, a + 256) + rem.read(shard, b, b + 8)
    return out


def extract_from_hf(a, heads):
    """Stream this rank's Engram heads directly from HF safetensors shards into row264 .bin files."""
    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ds41_fetch_rank import Remote, headers

    rem = Remote(a.from_hf, a.rev)
    cfg_path = os.path.join(a.out, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else json.loads(rem.get_file("config.json"))
    layers, primes_by_layer = engram_primes_from_config(cfg)

    src_idx = os.path.join(a.out, "src_model.safetensors.index.json")
    if os.path.exists(src_idx):
        wmap = json.load(open(src_idx))["weight_map"]
    else:
        wmap = json.loads(rem.get_file("model.safetensors.index.json"))["weight_map"]

    eng_shards = sorted({wmap[f"layers.{layer}.engram.embed.weight"] for layer in layers} |
                        {wmap[f"layers.{layer}.engram.embed.scale"] for layer in layers})
    hdrs_path = a.src_headers or os.path.join(a.out, "src_headers.json")
    hdrs = headers(rem, eng_shards, hdrs_path) if not os.path.exists(hdrs_path) else json.load(open(hdrs_path))
    missing = [s for s in eng_shards if s not in hdrs]
    if missing:
        hdrs.update(headers(rem, missing, hdrs_path + ".engram"))

    man = {"encoding": "e4m3_e8m0_32_row264", "row_bytes": ROW,
           "source": f"hf://{a.from_hf}@{a.rev}", "layers": {}}

    for layer in layers:
        lp = primes_by_layer[layer]
        starts = [sum(lp[:h]) for h in range(len(lp))]
        w_name = f"layers.{layer}.engram.embed.weight"
        s_name = f"layers.{layer}.engram.embed.scale"
        w_shard, s_shard = wmap[w_name], wmap[s_name]
        wt, st = hdrs[w_shard]["tensors"][w_name], hdrs[s_shard]["tensors"][s_name]
        assert wt["dtype"] == "F8_E4M3" and wt["shape"] == [sum(lp), 256], (w_name, wt)
        assert st["dtype"] == "F8_E8M0" and st["shape"] == [sum(lp), 8], (s_name, st)
        w_base = hdrs[w_shard]["base"] + wt["data_offsets"][0]
        s_base = hdrs[s_shard]["base"] + st["data_offsets"][0]

        dst = os.path.join(a.out, f"engram-L{layer}.bin")
        ent, pos = [], 0
        for h in heads:
            ent.append({"head": h, "rows": lp[h], "first_row": starts[h], "path": dst, "offset": pos})
            pos += lp[h] * ROW
        expected_bytes = pos

        if os.path.exists(dst) and os.path.getsize(dst) == expected_bytes:
            print(f"L{layer}: {dst} already complete ({expected_bytes / 1e9:.2f} GB), skipping", flush=True)
        else:
            # Build ordered list of (first_row, count) chunks across all requested heads (coalescing adjacent heads)
            spans = []
            for e in ent:
                if spans and spans[-1][0] + spans[-1][1] == e["first_row"]:
                    spans[-1] = (spans[-1][0], spans[-1][1] + e["rows"])
                else:
                    spans.append((e["first_row"], e["rows"]))
            chunks = []
            for r0, nrows in spans:
                off = 0
                while off < nrows:
                    c = min(a.chunk_rows, nrows - off)
                    chunks.append((r0 + off, c))
                    off += c

            def fetch_chunk(rc):
                r0, c = rc
                wb = rem.read(w_shard, w_base + r0 * 256, w_base + (r0 + c) * 256)
                sb = rem.read(s_shard, s_base + r0 * 8, s_base + (r0 + c) * 8)
                out = np.empty((c, ROW), dtype=np.uint8)
                out[:, :256] = np.frombuffer(wb, dtype=np.uint8).reshape(c, 256)
                out[:, 256:] = np.frombuffer(sb, dtype=np.uint8).reshape(c, 8)
                return out.tobytes()

            tmp = dst + ".part"
            t0, written = time.time(), 0
            # Bounded-window prefetch so memory stays <= ~2 * workers * chunk_bytes (~260 MiB)
            window = max(2, a.workers * 2)
            with open(tmp, "wb") as o, cf.ThreadPoolExecutor(a.workers) as ex:
                inflight = {}
                next_sub = 0
                for idx in range(len(chunks)):
                    while next_sub < len(chunks) and len(inflight) < window:
                        inflight[next_sub] = ex.submit(fetch_chunk, chunks[next_sub])
                        next_sub += 1
                    blob = inflight.pop(idx).result()
                    o.write(blob)
                    written += len(blob)
                    if (idx + 1) % 64 == 0 or idx + 1 == len(chunks):
                        el = max(time.time() - t0, 1e-6)
                        print(f"{time.strftime('%T')} L{layer} {written / 1e9:.2f}/{expected_bytes / 1e9:.2f} GB "
                              f"({written / el / 1e6:.1f} MB/s)", flush=True)
                o.flush()
                os.fsync(o.fileno())
            assert os.path.getsize(tmp) == expected_bytes, (os.path.getsize(tmp), expected_bytes)
            os.replace(tmp, dst)

        man["layers"][str(layer)] = {"primes": lp, "heads": ent}
        if a.verify:
            rng = random.Random(layer)
            pick = [(e, rng.randrange(e["rows"])) for e in ent for _ in range(max(1, a.verify // len(ent)))]
            ref = official_rows(layer, [e["first_row"] + r for e, r in pick], hdrs_path, a.from_hf, a.rev)
            bad = 0
            for e, r in pick:
                with open(e["path"], "rb") as f:
                    f.seek(e["offset"] + r * ROW)
                    bad += f.read(ROW) != ref[e["first_row"] + r]
            print(f"L{layer} verify: {len(pick) - bad}/{len(pick)} rows identical to the official checkpoint", flush=True)
            assert bad == 0

    json.dump(man, open(os.path.join(a.out, "engram_manifest.json"), "w"), indent=1)
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="")
    ap.add_argument("--from-hf", default="", help="HF repo id to stream Engram tables directly from safetensors")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--heads", required=True, help="hash heads this rank serves, e.g. 0-11")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("extract", "inplace"), default="extract")
    ap.add_argument("--verify", type=int, default=0)
    ap.add_argument("--src-headers", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-rows", type=int, default=65536)
    a = ap.parse_args()
    heads = parse_heads(a.heads)
    os.makedirs(a.out, exist_ok=True)
    if a.from_hf:
        extract_from_hf(a, heads)
        return
    if not a.gguf:
        ap.error("provide either --gguf or --from-hf")
    kv, tens = gguf_meta(a.gguf)
    assert kv["deepseek41.engram.encoding"] == "e4m3_e8m0_32_row264", kv.get("deepseek41.engram.encoding")
    layers, primes = kv["deepseek41.engram.layer_ids"], kv["deepseek41.engram.primes"]
    assert len(primes) == HEADS * len(layers)
    os.makedirs(a.out, exist_ok=True)
    man = {"encoding": "e4m3_e8m0_32_row264", "row_bytes": ROW, "source": os.path.abspath(a.gguf), "layers": {}}
    for li, layer in enumerate(layers):
        lp = primes[li * HEADS:(li + 1) * HEADS]
        off, dims = tens[f"blk.{layer}.engram_embd.weight"]
        assert dims == [ROW, sum(lp)], (layer, dims, sum(lp))
        starts = [sum(lp[:h]) for h in range(HEADS)]
        ent = []
        dst = os.path.join(a.out, f"engram-L{layer}.bin")
        if a.mode == "extract":
            tmp, pos = dst + ".part", 0
            with open(a.gguf, "rb") as src, open(tmp, "wb") as o:
                for h in heads:
                    src.seek(off + starts[h] * ROW)
                    left = lp[h] * ROW
                    while left:
                        buf = src.read(min(left, 256 << 20))
                        o.write(buf)
                        left -= len(buf)
                    ent.append({"head": h, "rows": lp[h], "first_row": starts[h], "path": dst, "offset": pos})
                    pos += lp[h] * ROW
                    print(f"L{layer} head {h}: {lp[h]} rows", flush=True)
                o.flush()
                os.fsync(o.fileno())
            os.replace(tmp, dst)
        else:
            for h in heads:
                ent.append({"head": h, "rows": lp[h], "first_row": starts[h], "path": os.path.abspath(a.gguf),
                            "offset": off + starts[h] * ROW})
        man["layers"][str(layer)] = {"primes": lp, "heads": ent}
        if a.verify:
            rng = random.Random(layer)
            pick = [(e, rng.randrange(e["rows"])) for e in ent for _ in range(max(1, a.verify // len(ent)))]
            ref = official_rows(layer, [e["first_row"] + r for e, r in pick], a.src_headers)
            bad = 0
            for e, r in pick:
                with open(e["path"], "rb") as f:
                    f.seek(e["offset"] + r * ROW)
                    bad += f.read(ROW) != ref[e["first_row"] + r]
            print(f"L{layer} verify: {len(pick) - bad}/{len(pick)} rows identical to the official checkpoint", flush=True)
            assert bad == 0
    json.dump(man, open(os.path.join(a.out, "engram_manifest.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
