# SPDX-License-Identifier: Apache-2.0
"""vllm-strix: vLLM plugin for AMD Strix Halo (gfx1151).

* vllm.platform_plugins -> vllm_strix.platform:register (ROCm platform + USB4 communicator)
* vllm.general_plugins  -> vllm_strix:register_general (quantization methods)
"""

__version__ = "0.1.0"


def register_general() -> None:
    import os

    _patch_distributed_timeout()
    sd = int(os.environ.get("VLLM_STRIX_STACK_DUMP", "0"))
    if sd > 0:  # diagnosis: dump every thread's stack every sd seconds to stderr
        import faulthandler
        import sys

        faulthandler.dump_traceback_later(sd, repeat=True, file=sys.stderr)
    if os.environ.get("VLLM_STRIX_LOAD_CLONE", "0") == "1" or os.environ.get("VLLM_STRIX_USB4_LOAD", "1") != "0":
        _patch_weight_clone()
    from vllm_strix import dbo

    dbo.register()  # independent of the quant kernels
    from vllm_strix import arfuse

    arfuse.register()
    cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
    if os.path.isdir(cfg):  # gfx1151-tuned Triton fused-MoE configs (tests/tune_moe.py)
        os.environ.setdefault("VLLM_TUNED_CONFIG_FOLDER", cfg)
    if os.environ.get("VLLM_STRIX_QUANT", "1") == "0":
        return
    from vllm_strix.platform import _has_gfx1151

    if not _has_gfx1151():
        return
    from vllm_strix import mem_guard

    mem_guard.start()
    import vllm_strix.quant.w4  # noqa: F401  (registers strix_awq / strix_gptq)
    import vllm_strix.quant.humming  # noqa: F401  (registers strix_humming W4A16 MoE)
    import vllm_strix.quant.mlx4  # noqa: F401  (registers strix_mlx4 affine W4A16)
    import vllm_strix.quant.mlx_mxfp4  # noqa: F401  (registers strix_mlx_mxfp4 MXFP4 + affine W8/W4)
    from vllm_strix.quant import w8

    w8.register()
    from vllm_strix import attn

    attn.register()
    from vllm_strix import mla_prefill

    mla_prefill.register()
    from vllm_strix import kda_pad

    kda_pad.register()
    from vllm_strix import ds41

    ds41.register()
    from vllm_strix import inkling2

    inkling2.register()
    from vllm_strix import hy4flash

    hy4flash.register()
    from vllm_strix import glm53

    glm53.register()
    from vllm_strix import glm53_reap

    glm53_reap.register()
    from vllm_strix import kimi_k31

    kimi_k31.register()
    from vllm_strix import qwen38

    qwen38.register()
    from vllm_strix import ernie55

    ernie55.register()
    from vllm_strix import glimmer

    glimmer.register()
    from vllm_strix import nemochonk

    nemochonk.register()


def _patch_distributed_timeout() -> None:
    """Let implicit group timeouts inherit vLLM's configured startup timeout.

    vLLM creates CPU groups with timeout=None even when --distributed-timeout-seconds
    is set. Their message-queue barrier can expire while another rank loads over sshfs.
    Explicit per-group timeouts and PyTorch's unconfigured default are preserved.
    """
    from functools import wraps

    import torch.distributed as dist

    if getattr(dist.new_group, "_strix_timeout", False):
        return
    orig = dist.new_group

    @wraps(orig)
    def new_group(ranks=None, timeout=None, *args, **kwargs):
        if timeout is None:
            from vllm.distributed.utils import get_distributed_timeout_or_none

            timeout = get_distributed_timeout_or_none()
        return orig(ranks, timeout, *args, **kwargs)

    new_group._strix_timeout = True
    dist.new_group = new_group


def _patch_weight_clone() -> None:
    """Give every CPU weight tensor its own allocation before vLLM copies it to the GPU.

    Eager safetensors loading hands out views into one multi-GB buffer per shard; the per-expert
    .to(device) copies from those views grew GPU-visible (GTT) memory by ~35 GiB per shard on
    gfx1151 / ROCm 10.2 (2026-11-25, OOM while loading Qwen3-235B over sshfs). Small private
    copies keep each transfer's source small and short-lived."""
    import os

    import vllm.model_executor.model_loader.default_loader as dl

    if getattr(dl, "_strix_clone", False):
        return
    orig = dl.safetensors_weights_iterator
    # Distilled 3-bit experts come from the MLX checkpoint (VLLM_STRIX_W3_MLX): the main checkpoint's
    # routed experts (~95% of its bytes) would only be loaded to be discarded, so skip them and tell
    # vLLM's load tracking that the expert parameters are accounted for.
    skip_experts = bool(os.environ.get("VLLM_STRIX_W3_MLX"))
    if skip_experts:
        orig_track = dl.DefaultModelLoader.track_weights_loading

        def track_weights_loading(self, model, loaded_weights, quantized=False):
            if loaded_weights is not None:
                loaded_weights = set(loaded_weights) | {n for n, _ in model.named_parameters() if ".mlp.experts." in n}
            return orig_track(self, model, loaded_weights, quantized)

        dl.DefaultModelLoader.track_weights_loading = track_weights_loading

    def _iter_remote_shards(remote_items):
        import json
        import struct
        import urllib.request
        import torch
        from vllm.logger import init_logger

        log = init_logger("vllm.strix.load")
        st_dtypes = {
            "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
            "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
            "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
            "I16": torch.int16, "U16": torch.uint16, "F16": torch.float16, "BF16": torch.bfloat16,
            "I32": torch.int32, "U32": torch.uint32, "F32": torch.float32,
            "I64": torch.int64, "U64": torch.uint64, "F64": torch.float64,
        }

        def _read_into_exact(stream, mv: memoryview) -> None:
            got = 0
            total = len(mv)
            while got < total:
                end = min(got + (64 << 20), total)
                n = stream.readinto(mv[got:end])
                if not n:
                    raise EOFError(f"Unexpected EOF after {got}/{total} bytes")
                got += n

        def _read_exact(stream, n: int) -> bytes:
            out = bytearray(n)
            _read_into_exact(stream, memoryview(out))
            return bytes(out)

        # Stream each remote safetensors shard tensor-by-tensor directly into CPU tensors:
        # peak RAM is 1 tensor (~1.2 GiB max) instead of 3x shard size (~33 GiB).
        for idx, (fname, url) in enumerate(remote_items):
            with urllib.request.urlopen(url, timeout=600) as resp:
                hdr_len = struct.unpack("<Q", _read_exact(resp, 8))[0]
                header = json.loads(_read_exact(resp, hdr_len).decode("utf-8"))
                items = sorted(
                    ((m["data_offsets"][0], m["data_offsets"][1], k, m["dtype"], m["shape"])
                     for k, m in header.items() if k != "__metadata__"),
                    key=lambda x: x[0],
                )
                total_mb = (items[-1][1] if items else 0) / (1 << 20)
                log.info("strix load: streaming remote shard %d/%d (%s, %.1f MiB, %d tensors)",
                         idx + 1, len(remote_items), fname, total_mb, len(items))
                pos = 0
                for start, end, name, dt_s, shape in items:
                    if start > pos:
                        _read_exact(resp, start - pos)
                    nbytes = end - start
                    buf = torch.empty(nbytes, dtype=torch.uint8)
                    if nbytes > 0:
                        _read_into_exact(resp, memoryview(buf.numpy()))
                    pos = end
                    t = buf.view(st_dtypes[dt_s]).reshape(shape)
                    yield name, t
                    del buf, t
            torch.cuda.empty_cache()

    def _try_usb4_remote_shards(base_dir: str, remote_items: list[tuple[str, str]]):
        """Stream split-NVMe remote shards over the already-paired dual USB4 tbstream0..3
        channels (~3-4 GB/s, zero HTTP/LAN traffic). Returns a generator if USB4 pair is active
        and both peers hold each other's missing shards locally; otherwise returns None."""
        if os.environ.get("VLLM_STRIX_USB4_LOAD", "1") == "0":
            return None
        try:
            import torch
            import torch.distributed as dist
            from vllm_strix import communicator as _sc
        except Exception:
            return None
        if not dist.is_initialized():
            return None
        with _sc._lock:
            entry = None
            global_ranks = None
            for gr, ent in _sc._channels.items():
                if len(gr) == 2:
                    global_ranks, entry = gr, ent
                    break
        if entry is None or global_ranks is None:
            return None
        ch = entry["ch"]
        cpu_group = entry["group"]
        rank = int(entry["rank"])
        my_needs = [fname for fname, _url in remote_items]
        all_needs: list[list[str] | None] = [None, None]
        dist.all_gather_object(all_needs, my_needs, group=cpu_group)
        if not any(all_needs):
            return None
        peer_needs = all_needs[1 - rank] or []
        my_ok = all(
            os.path.isfile(os.path.join(base_dir, fn)) and os.path.getsize(os.path.join(base_dir, fn)) > 0
            for fn in peer_needs
        )
        all_ok = [False, False]
        dist.all_gather_object(all_ok, my_ok, group=cpu_group)
        if not (all_ok[0] and all_ok[1]):
            return None

        def _gen():
            import json
            import struct
            import time
            from vllm.logger import init_logger

            log = init_logger("vllm.strix.load")
            st_dtypes = {
                "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
                "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
                "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
                "I16": torch.int16, "U16": torch.uint16, "F16": torch.float16, "BF16": torch.bfloat16,
                "I32": torch.int32, "U32": torch.uint32, "F32": torch.float32,
                "I64": torch.int64, "U64": torch.uint64, "F64": torch.float64,
            }

            def _read_into_exact(f, mv: memoryview) -> None:
                got = 0
                total = len(mv)
                while got < total:
                    n = f.readinto(mv[got:])
                    if not n:
                        raise EOFError(f"Unexpected EOF after {got}/{total} bytes")
                    got += n

            def _fadvise_drop(fd: int, offset: int = 0, length: int = 0) -> None:
                try:
                    os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

            chunk_cap = 16 << 20  # 16 MiB per host-direct USB4 transfer across all 4 tbstreams
            cpu_buf = torch.empty(chunk_cap, dtype=torch.uint8)
            use_host_direct = hasattr(ch, "host_send") and hasattr(ch, "host_recv")
            gpu_buf = None if use_host_direct else torch.empty(chunk_cap, dtype=torch.uint8, device="cuda")
            cur_stream = None if use_host_direct else torch.cuda.current_stream()
            stream_id = 0 if use_host_direct else cur_stream.cuda_stream
            host_seq = 0x80000000

            try:
                for sender, receiver in ((0, 1), (1, 0)):
                    fnames = all_needs[receiver] or []
                    if not fnames:
                        continue
                    src_global = int(global_ranks[sender])
                    for idx, fname in enumerate(fnames):
                        t0 = time.perf_counter()
                        if rank == sender:
                            path = os.path.join(base_dir, fname)
                            with open(path, "rb") as f:
                                fd = f.fileno()
                                try:
                                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                                except OSError:
                                    pass
                                hdr_len = struct.unpack("<Q", f.read(8))[0]
                                header = json.loads(f.read(hdr_len).decode("utf-8"))
                                items = sorted(
                                    ((m["data_offsets"][0], m["data_offsets"][1], k, m["dtype"], m["shape"])
                                     for k, m in header.items() if k != "__metadata__"),
                                    key=lambda x: x[0],
                                )
                                total_bytes = items[-1][1] if items else 0
                                dist.broadcast_object_list([items], src=src_global, group=cpu_group)
                                data_base = 8 + hdr_len
                                pos = 0
                                dropped_to = 0
                                for start, end, _name, _dt_s, _shape in items:
                                    if start != pos:
                                        f.seek(data_base + start)
                                        pos = start
                                    rem = end - start
                                    while rem > 0:
                                        c = min(chunk_cap, rem)
                                        _read_into_exact(f, memoryview(cpu_buf[:c].numpy()))
                                        if use_host_direct:
                                            ch.host_send(cpu_buf.data_ptr(), c, host_seq)
                                            host_seq += 1
                                        else:
                                            gpu_buf[:c].copy_(cpu_buf[:c])
                                            ch.send(gpu_buf.data_ptr(), c, stream_id)
                                            cur_stream.synchronize()
                                        rem -= c
                                        pos += c
                                        cur_off = data_base + pos
                                        if cur_off - dropped_to >= (128 << 20):
                                            _fadvise_drop(fd, dropped_to, cur_off - dropped_to)
                                            dropped_to = cur_off
                                _fadvise_drop(fd, 0, 0)
                            dt_s_el = max(time.perf_counter() - t0, 1e-6)
                            log.info("strix load [USB4%s]: sent shard %d/%d (%s, %.1f MiB in %.2fs = %.0f MiB/s)",
                                     "-host" if use_host_direct else "",
                                     idx + 1, len(fnames), fname, total_bytes / (1 << 20), dt_s_el,
                                     (total_bytes / (1 << 20)) / dt_s_el)
                        else:
                            box = [None]
                            dist.broadcast_object_list(box, src=src_global, group=cpu_group)
                            items = box[0]
                            total_bytes = items[-1][1] if items else 0
                            for start, end, name, dt_s, shape in items:
                                nbytes = end - start
                                out = torch.empty(nbytes, dtype=torch.uint8)
                                off = 0
                                while off < nbytes:
                                    c = min(chunk_cap, nbytes - off)
                                    if use_host_direct:
                                        ch.host_recv(out.data_ptr() + off, c, host_seq)
                                        host_seq += 1
                                    else:
                                        ch.recv(gpu_buf.data_ptr(), c, stream_id)
                                        cur_stream.synchronize()
                                        out[off:off + c].copy_(gpu_buf[:c])
                                    off += c
                                t = out.view(st_dtypes[dt_s]).reshape(shape)
                                yield name, t
                                del out, t
                            torch.cuda.empty_cache()
                            dt_s_el = max(time.perf_counter() - t0, 1e-6)
                            log.info("strix load [USB4%s]: recv shard %d/%d (%s, %.1f MiB in %.2fs = %.0f MiB/s)",
                                     "-host" if use_host_direct else "",
                                     idx + 1, len(fnames), fname, total_bytes / (1 << 20), dt_s_el,
                                     (total_bytes / (1 << 20)) / dt_s_el)
            finally:
                del cpu_buf
                if gpu_buf is not None:
                    del gpu_buf
                torch.cuda.empty_cache()
            dist.barrier(group=cpu_group)

        return _gen()

    def safetensors_weights_iterator(*args, **kwargs):
        import json
        import torch
        from vllm.logger import init_logger

        log = init_logger("vllm.strix.load")
        hf_files = args[0] if args else kwargs.get("hf_weights_files", [])
        remote_map = {}
        if hf_files:
            rmap_path = os.path.join(os.path.dirname(os.path.abspath(hf_files[0])), ".strix_remote.json")
            if os.path.isfile(rmap_path):
                with open(rmap_path) as f:
                    remote_map = json.load(f)

        def _drop_file_cache(path: str) -> None:
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

        def _yield_local_files(files):
            for p in files:
                if args:
                    yield from orig([p], *args[1:], **kwargs)
                else:
                    kw = dict(kwargs)
                    kw["hf_weights_files"] = [p]
                    yield from orig(**kw)
                _drop_file_cache(p)

        def _raw_iter():
            if not hf_files:
                yield from orig(*args, **kwargs)
                return
            local_files = [p for p in hf_files if os.path.basename(p) not in remote_map]
            remote_items = [(os.path.basename(p), remote_map[os.path.basename(p)]) for p in hf_files if os.path.basename(p) in remote_map]
            if local_files:
                yield from _yield_local_files(local_files)
            base_dir = os.path.dirname(os.path.abspath(hf_files[0]))
            usb4_gen = _try_usb4_remote_shards(base_dir, remote_items)
            if usb4_gen is not None:
                yield from usb4_gen
            elif remote_items:
                yield from _iter_remote_shards(remote_items)

        clone_small = os.environ.get("VLLM_STRIX_LOAD_CLONE", "0") == "1"
        for i, (name, t) in enumerate(_raw_iter()):
            if skip_experts and ".mlp.experts." in name:
                continue
            yield name, (t.clone() if (clone_small and t.device.type == "cpu" and t.nbytes < (256 << 20)) else t)
            if i % 256 == 255:
                alloc_b = torch.cuda.memory_allocated()
                res_b = torch.cuda.memory_reserved()
                if res_b - alloc_b > (2 << 30):
                    torch.cuda.empty_cache()
                    log.info("strix load: %d tensors, allocated %.1f GiB, reserved %.1f -> %.1f GiB (%s)", i + 1,
                             alloc_b / 2**30, res_b / 2**30, torch.cuda.memory_reserved() / 2**30, name)
                elif i % 4096 == 4095:
                    log.info("strix load: %d tensors, allocated %.1f GiB, reserved %.1f GiB (%s)", i + 1,
                             alloc_b / 2**30, res_b / 2**30, name)

    dl.safetensors_weights_iterator = safetensors_weights_iterator

    # Avoid safe_open() on 0-byte remote HTTP placeholder shards inside vLLM's
    # filter_safetensors_files_by_weight_name: consult model.safetensors.index.json instead.
    from vllm.model_executor.model_loader import weight_utils as wu

    orig_filter_st = getattr(dl, "filter_safetensors_files_by_weight_name", None)
    if orig_filter_st is not None:
        def _filter_st_remote_safe(hf_weights_files, is_unused_weight):
            import json
            from collections import defaultdict

            if hf_weights_files:
                base_dir = os.path.dirname(os.path.abspath(hf_weights_files[0]))
                rmap_path = os.path.join(base_dir, ".strix_remote.json")
                idx_path = next(
                    (
                        p
                        for p in (
                            os.path.join(base_dir, "model.safetensors.index.json"),
                            os.path.join(base_dir, "consolidated.safetensors.index.json"),
                        )
                        if os.path.isfile(p)
                    ),
                    None,
                )
                if os.path.isfile(rmap_path) and idx_path is not None:
                    with open(idx_path) as f:
                        wm = json.load(f).get("weight_map", {})
                    by_shard = defaultdict(list)
                    for k, shard in wm.items():
                        by_shard[shard].append(k)
                    kept = [
                        p for p in hf_weights_files
                        if not all(is_unused_weight(k) for k in by_shard.get(os.path.basename(p), ()))
                    ]
                    return kept if kept else hf_weights_files
            return orig_filter_st(hf_weights_files, is_unused_weight)

        dl.filter_safetensors_files_by_weight_name = _filter_st_remote_safe
        wu.filter_safetensors_files_by_weight_name = _filter_st_remote_safe

    # Skip 0-byte remote USB4 placeholder shards when vLLM inspects safetensors headers
    # (e.g. VL->MTP draft ModelConfig dtype inference on text_config without torch_dtype).
    try:
        from vllm.transformers_utils import config as _tu_cfg, utils as _tu_utils

        _orig_parse_st = _tu_utils.parse_safetensors_file_metadata
        if not getattr(_orig_parse_st, "_strix_zero_safe", False):
            def _parse_st_zero_safe(path):
                try:
                    if os.path.getsize(path) == 0:
                        return {}
                except OSError:
                    pass
                return _orig_parse_st(path)

            _parse_st_zero_safe._strix_zero_safe = True  # type: ignore[attr-defined]
            _tu_utils.parse_safetensors_file_metadata = _parse_st_zero_safe
            _tu_cfg.parse_safetensors_file_metadata = _parse_st_zero_safe
    except Exception:
        pass

    # Filter safetensors shards when loading MTP / bundled DSpark draft models so neither rank
    # re-reads all main checkpoint shards just to pick out draft / embed / lm_head tensors.
    orig_load = dl.DefaultModelLoader.load_weights
    orig_prep = dl.DefaultModelLoader._prepare_weights

    def _load_weights(self, model, model_config):
        self._strix_loading_model = model
        try:
            return orig_load(self, model, model_config)
        finally:
            self._strix_loading_model = None

    def _prepare_weights(self, *args, **kwargs):
        hf_folder, hf_weights_files, use_safetensors, index_file = orig_prep(self, *args, **kwargs)
        model = getattr(self, "_strix_loading_model", None)
        mname = type(model).__name__ if model is not None else ""
        if (
            model is not None
            and use_safetensors
            and len(hf_weights_files) > 1
            and ("MTP" in mname or "DSpark" in mname)
        ):
            import json
            from vllm.logger import init_logger

            idx_path = os.path.join(hf_folder, index_file)
            if os.path.isfile(idx_path):
                with open(idx_path) as f:
                    wm = json.load(f).get("weight_map", {})
                mtp_start = getattr(getattr(model, "model", None), "mtp_start_layer_idx", None)
                if mtp_start is None:
                    mtp_start = getattr(model, "mtp_start_layer_idx", None)
                if mtp_start is None:
                    mtp_start = getattr(getattr(model, "config", None), "num_hidden_layers", None)
                need_shards = set()
                ckpt_used_fn = getattr(model, "is_checkpoint_tensor_used", None)
                for k, shard in wm.items():
                    if callable(ckpt_used_fn):
                        if ckpt_used_fn(k):
                            need_shards.add(shard)
                    elif ("mtp" in k or "embed_tokens" in k or "word_embeddings" in k or "tok_embeddings" in k or "lm_head" in k or k == "output.weight" or "shared_head" in k or "multimax" in k):
                        need_shards.add(shard)
                    elif mtp_start is not None and ".layers." in k:
                        part = k.split(".layers.", 1)[1].split(".", 1)[0]
                        if part.isdigit() and int(part) >= int(mtp_start):
                            need_shards.add(shard)
                if need_shards:
                    filtered = [p for p in hf_weights_files if os.path.basename(p) in need_shards]
                    if filtered:
                        init_logger("vllm.strix.load").info(
                            "strix load: draft shard filter kept %d/%d shards for %s",
                            len(filtered), len(hf_weights_files), mname,
                        )
                        hf_weights_files = filtered
        return hf_folder, hf_weights_files, use_safetensors, index_file

    dl.DefaultModelLoader.load_weights = _load_weights
    dl.DefaultModelLoader._prepare_weights = _prepare_weights
    dl._strix_clone = True
