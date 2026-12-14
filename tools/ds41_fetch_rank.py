# SPDX-License-Identifier: Apache-2.0
"""Fetch one tensor-parallel rank's share of DeepSeek-V4.1-Flash-1017 with HTTP range requests.

Routed experts (MXFP4: I8 packed E2M1 pairs + E8M0 scale per 32) are split along the intermediate
dimension, unevenly if asked (--rows0 = rank 0's rows, multiple of 32): w1/w3 rows are contiguous byte
ranges, w2 is fetched whole and its columns sliced here. Everything else the text model needs is
copied whole (replicated); vision/aligner tensors and the two Engram tables (layers.N.engram.embed.*,
~101 GB each, handled by ds41_engram_extract.py) are skipped.

Output: <out>/strix-00001.safetensors ... (original tensor names, original dtypes, byte-exact slices),
strix_shard.json (rank, row split, source revision) and SHA256SUMS. Resumable: finished output files
are skipped; an interrupted file is refetched.

  python -I ds41_fetch_rank.py --rank 0 --out DIR [--rows0 1056] [--dry-run]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time

import requests

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REV = "08c8657f02291e11b6f6b63e0e16014f8e748518"  # = 1bae0e10 weights + chat template
INTER = 2304
SKIP = re.compile(r"^(vision\.|aligner\.|image_)|\.engram\.embed\.")
EXPERT = re.compile(r"\.ffn\.experts\.\d+\.(w[123])\.(weight|scale)$")
OUT_BYTES = 4 << 30

_tls = threading.local()


def _token():
    for p in (os.environ.get("HF_TOKEN_PATH", ""), os.path.expanduser("~/.cache/huggingface/token")):
        if p and os.path.exists(p):
            return open(p).read().strip()
    return os.environ.get("HF_TOKEN")


class Remote:
    """Range reads from the repo's shards; resolves each shard's CDN URL once and refreshes it on expiry."""

    def __init__(self, repo=REPO, rev=REV):
        self.repo = repo
        self.rev = rev
        tok = _token()
        self.auth = {"Authorization": f"Bearer {tok}"} if tok else {}
        self.cdn = {}
        self.lock = threading.Lock()

    def _sess(self):
        if not hasattr(_tls, "s"):
            _tls.s = requests.Session()
        return _tls.s

    def _url(self, shard, refresh=False):
        with self.lock:
            if shard in self.cdn and not refresh:
                return self.cdn[shard]
        u = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{shard}"
        r = self._sess().get(u, headers={**self.auth, "Range": "bytes=0-0"}, allow_redirects=False, timeout=60)
        loc = r.headers.get("Location") if r.status_code in (301, 302, 307, 308) else u
        if loc.startswith("/"):
            loc = "https://huggingface.co" + loc
        with self.lock:
            self.cdn[shard] = loc
        return loc

    def get_file(self, path):
        u = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{path}"
        for attempt in range(8):
            try:
                r = self._sess().get(u, headers=self.auth, timeout=180)
                if r.status_code == 200:
                    return r.content
                err = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                err = repr(e)
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"{path}: {err}")

    def _reset_sess(self):
        if hasattr(_tls, "s"):
            try:
                _tls.s.close()
            except Exception:
                pass
            delattr(_tls, "s")

    def read(self, shard, start, end):  # [start, end)
        n = end - start
        for attempt in range(8):
            try:
                url = self._url(shard, refresh=attempt > 0)
                hdr = {"Range": f"bytes={start}-{end - 1}"}
                if url.startswith("https://huggingface.co"):
                    hdr.update(self.auth)
                r = self._sess().get(url, headers=hdr, timeout=(15, 30))
                if r.status_code == 206 and len(r.content) == n:
                    return r.content
                err = f"HTTP {r.status_code} len {len(r.content)} want {n}"
                self._reset_sess()
            except requests.RequestException as e:
                err = repr(e)
                self._reset_sess()
            time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"{shard} [{start},{end}): {err}")


def headers(remote, shards, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    out = {}

    def one(s):
        n = struct.unpack("<Q", remote.read(s, 0, 8))[0]
        h = json.loads(remote.read(s, 8, 8 + n))
        h.pop("__metadata__", None)
        return s, 8 + n, h

    with cf.ThreadPoolExecutor(16) as ex:
        for s, base, h in ex.map(one, shards):
            out[s] = {"base": base, "tensors": h}
    tmp = cache + ".part"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, cache)
    return out


def plan(hdrs, wmap, rank, rows0):
    """-> list of (name, dtype, out_shape, shard, [(start, end)], post) where post slices w2 columns."""
    lo, hi = (0, rows0) if rank == 0 else (rows0, INTER)
    items = []
    for name in sorted(wmap, key=lambda k: (wmap[k], hdrs[wmap[k]]["tensors"][k]["data_offsets"][0])):
        if SKIP.search(name):
            continue
        shard = wmap[name]
        t = hdrs[shard]["tensors"][name]
        base = hdrs[shard]["base"]
        a, b = t["data_offsets"]
        shape, dt = list(t["shape"]), t["dtype"]
        m = EXPERT.search(name)
        if not m:
            items.append((name, dt, shape, shard, [(base + a, base + b)], None))
            continue
        w, kind = m.groups()
        rows, cols = shape
        if w in ("w1", "w3"):  # [INTER, *]: contiguous row range
            assert rows == INTER, (name, shape)
            rb = (b - a) // rows
            items.append((name, dt, [hi - lo, cols], shard, [(base + a + lo * rb, base + a + hi * rb)], None))
        else:  # w2 [hidden, INTER/2 bytes] or scale [hidden, INTER/32]: whole, columns sliced
            per = INTER // cols  # elements of the intermediate dim per stored column (2 or 32)
            assert lo % per == 0 and hi % per == 0, (name, shape)
            items.append((name, dt, [rows, (hi - lo) // per], shard, [(base + a, base + b)],
                          (rows, cols, lo // per, hi // per)))
    return items


def nbytes_out(item):
    _, _, _, _, rng, post = item
    if post:
        rows, cols, c0, c1 = post
        return rows * (c1 - c0)
    return sum(e - s for s, e in rng)


def fetch_item(remote, item):
    name, _, _, shard, rng, post = item
    data = b"".join(remote.read(shard, s, e) for s, e in rng)
    if post:
        rows, cols, c0, c1 = post
        assert len(data) == rows * cols, name
        mv = memoryview(data)
        data = b"".join(mv[r * cols + c0:r * cols + c1] for r in range(rows))
    return data


def write_safetensors(path, items, blobs, meta):
    hdr, off = {"__metadata__": meta}, 0
    for (name, dt, shape, *_), blob in zip(items, blobs):
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(blob)]}
        off += len(blob)
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    h = hashlib.sha256()
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        for chunk in (struct.pack("<Q", len(hj)), hj, *blobs):
            f.write(chunk)
            h.update(chunk)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--rev", default=REV)
    ap.add_argument("--rank", type=int, required=True, choices=(0, 1))
    ap.add_argument("--rows0", type=int, default=1056)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="")
    ap.add_argument("--fetch-meta", action="store_true",
                    help="also download config.json, tokenizer files, chat_template.jinja, and encoding/ into --out")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    assert a.rows0 % 32 == 0 and 0 < a.rows0 < INTER
    os.makedirs(a.out, exist_ok=True)
    remote = Remote(a.repo, a.rev)
    if a.fetch_meta:
        for rel in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                    "encoding/README.md", "encoding/encoding.py"):
            dst = os.path.join(a.out, rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(remote.get_file(rel))
    index_path = a.index
    if index_path and os.path.exists(index_path):
        wmap = json.load(open(index_path))["weight_map"]
    else:
        src_idx = os.path.join(a.out, "src_model.safetensors.index.json")
        if not os.path.exists(src_idx):
            with open(src_idx, "wb") as f:
                f.write(remote.get_file("model.safetensors.index.json"))
        wmap = json.load(open(src_idx))["weight_map"]
    hdrs = headers(remote, sorted(set(wmap.values())), os.path.join(a.out, "src_headers.json"))
    items = plan(hdrs, wmap, a.rank, a.rows0)

    groups, cur, size = [], [], 0  # output files of ~OUT_BYTES, in source order
    for it in items:
        n = nbytes_out(it)
        if cur and size + n > OUT_BYTES:
            groups.append(cur)
            cur, size = [], 0
        cur.append(it)
        size += n
    groups.append(cur)
    dl = sum(e - s for it in items for s, e in it[4])
    st = sum(nbytes_out(it) for it in items)
    print(f"rank {a.rank} rows {a.rows0 if a.rank == 0 else INTER - a.rows0}/{INTER}: {len(items)} tensors, "
          f"download {dl / 1e9:.1f} GB, stored {st / 1e9:.1f} GB in {len(groups)} files", flush=True)
    if a.dry_run:
        return

    meta = {"format": "pt", "strix_rank": str(a.rank), "strix_rows0": str(a.rows0), "source_rev": a.rev}
    json.dump({"repo": a.repo, "revision": a.rev, "rank": a.rank, "rows0": a.rows0, "inter": INTER,
               "expert_rows": [0, a.rows0] if a.rank == 0 else [a.rows0, INTER], "files": len(groups)},
              open(os.path.join(a.out, "strix_shard.json"), "w"), indent=1)
    sums_path = os.path.join(a.out, "SHA256SUMS")
    done = {}
    if os.path.exists(sums_path):
        for line in open(sums_path):
            h, f = line.split()
            done[f] = h
    t0, got = time.time(), 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for gi, g in enumerate(groups):
            fn = f"strix-{gi + 1:05d}-of-{len(groups):05d}.safetensors"
            path = os.path.join(a.out, fn)
            if fn in done and os.path.exists(path):
                continue
            blobs = list(ex.map(lambda it: fetch_item(remote, it), g))
            for it, blob in zip(g, blobs):
                assert len(blob) == nbytes_out(it), it[0]
            digest = write_safetensors(path, g, blobs, meta)
            with open(sums_path, "a") as f:
                f.write(f"{digest}  {fn}\n")
            got += sum(e - s for it in g for s, e in it[4])
            el = time.time() - t0
            print(f"{time.strftime('%T')} {fn} done; {got / 1e9:.1f} GB in {el:.0f}s ({got / el / 1e6:.0f} MB/s)", flush=True)
    idx = {"metadata": {"total_size": st}, "weight_map": {}}
    for gi, g in enumerate(groups):
        for it in g:
            idx["weight_map"][it[0]] = f"strix-{gi + 1:05d}-of-{len(groups):05d}.safetensors"
    json.dump(idx, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    print("complete", flush=True)


if __name__ == "__main__":
    sys.exit(main())
