# SPDX-License-Identifier: Apache-2.0
"""Add DeepSeek-V4.1's vision tower to a per-rank strix checkpoint (ds41_fetch_rank.py skipped it).

Fetches every vision.* / aligner.* / image_* tensor (BF16, ~1 GB, replicated: vLLM shards them itself) from the
pinned official shards with HTTP range requests, writes DIR/vision.safetensors and registers the tensors in
DIR/model.safetensors.index.json.  python -I tools/ds41_fetch_vision.py DIR [--repo REPO] [--rev REV]
"""
import argparse
import concurrent.futures as cf
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds41_fetch_rank import Remote, headers

REPO, REV = "deepseek-ai/DeepSeek-V4.1-Flash-1017", "08c8657f"
PREFIXES = ("vision.", "aligner.", "image_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--rev", default=REV)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out_dir = a.out_dir
    remote = Remote(a.repo, a.rev)

    src_idx = os.path.join(out_dir, "src_model.safetensors.index.json")
    if os.path.exists(src_idx):
        index = json.load(open(src_idx))["weight_map"]
    else:
        index = json.loads(remote.get_file("model.safetensors.index.json"))["weight_map"]
    want = {k: f for k, f in index.items() if k.startswith(PREFIXES)}
    hdrs = headers(remote, sorted(set(want.values())), os.path.join(out_dir, "src_headers.json"))

    tasks = []
    for f in sorted(set(want.values())):
        info = hdrs[f]
        base, hdr = info["base"], info["tensors"]
        for k in sorted((k for k in hdr if k in want), key=lambda k: hdr[k]["data_offsets"][0]):
            s, e = hdr[k]["data_offsets"]
            tasks.append((k, hdr[k]["dtype"], hdr[k]["shape"], f, base + s, base + e))

    def fetch_one(t):
        k, dt, shape, f, s, e = t
        return k, dt, shape, remote.read(f, s, e)

    tensors = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, dt, shape, data in ex.map(fetch_one, tasks):
            tensors[k] = (dt, shape, data)

    meta, off, parts = {"__metadata__": {"format": "pt", "source_repo": a.repo, "source_rev": a.rev}}, 0, []
    for k in sorted(tensors):
        dt, shape, data = tensors[k]
        meta[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        parts.append(data)
        off += len(data)
    h = json.dumps(meta, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = os.path.join(out_dir, "vision.safetensors.part")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)))
        fh.write(h)
        for p in parts:
            fh.write(p)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, os.path.join(out_dir, "vision.safetensors"))
    ip = os.path.join(out_dir, "model.safetensors.index.json")
    idx = json.load(open(ip))
    for k in tensors:
        idx["weight_map"][k] = "vision.safetensors"
    json.dump(idx, open(ip + ".tmp", "w"), indent=1)
    os.replace(ip + ".tmp", ip)
    print(f"wrote {len(tensors)} tensors ({off / 1e9:.2f} GB) to {out_dir}/vision.safetensors; index updated", flush=True)


if __name__ == "__main__":
    main()
