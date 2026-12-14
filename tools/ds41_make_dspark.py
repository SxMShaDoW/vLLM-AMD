# SPDX-License-Identifier: Apache-2.0
"""Create a lightweight DSpark draft-model directory pointing at a pre-sharded DS4.1 checkpoint.

Symlinks metadata files and only the safetensors shards containing `mtp.*` tensors (typically the
last 2 shards) and writes a filtered `model.safetensors.index.json` so vLLM's DSpark loader does
not re-scan all 35-40 target shards at startup.

  python tools/ds41_make_dspark.py --src /home/caf/models/DeepSeek-V4.1-Flash-1214-strix \
                                   --out /home/caf/models/DeepSeek-V4.1-Flash-1214-dspark
"""
import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to DeepSeek-V4.1-Flash-*-strix directory")
    ap.add_argument("--out", required=True, help="output DSpark symlink directory")
    a = ap.parse_args()

    src = os.path.abspath(a.src)
    out = os.path.abspath(a.out)
    idx_path = os.path.join(src, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(idx_path)

    idx = json.load(open(idx_path))
    wmap = idx["weight_map"]
    mtp_map = {k: v for k, v in wmap.items() if k.startswith("mtp.")}
    if not mtp_map:
        raise RuntimeError(f"no mtp.* tensors found in {idx_path}")

    os.makedirs(out, exist_ok=True)
    shards = sorted(set(mtp_map.values()))
    meta_files = (
        "chat_template.jinja",
        "config.json",
        "encoding",
        "engram_manifest.json",
        "strix_shard.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    for name in (*meta_files, *shards):
        target = os.path.join(src, name)
        if not os.path.exists(target):
            continue
        link = os.path.join(out, name)
        if os.path.lexists(link):
            os.unlink(link)
        os.symlink(target, link)

    out_idx = {"metadata": idx.get("metadata", {}), "weight_map": mtp_map}
    tmp = os.path.join(out, "model.safetensors.index.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out_idx, f, indent=1)
    os.replace(tmp, os.path.join(out, "model.safetensors.index.json"))
    print(f"DSpark dir ready at {out}: {len(mtp_map)} mtp.* tensors across {len(shards)} shard(s): {shards}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
