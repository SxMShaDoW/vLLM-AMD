# SPDX-License-Identifier: Apache-2.0
"""Two-rank device communicator over the USB4 tbstreams.

Every collective is two kernels on the current stream plus a CPU progress thread (see
csrc/usb4/channel.hip), so it works eagerly, under torch.compile (vLLM wraps the calls in its own
custom ops) and inside captured CUDA/HIP graphs.

Lifecycle rules that keep the Thunderbolt host interfaces healthy:
  * open every stream once, then rendezvous over the gloo CPU group before anything is written
    (frames sent before the peer opened are what strands TX credits);
  * never close a stream on an error path while the peer may still be writing;
  * shut down with a goodbye barrier on the streams, then close all of them together.
"""

from __future__ import annotations

import atexit
import os
import secrets
import socket
import threading
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.logger import init_logger

logger = init_logger("vllm.strix." + __name__.rsplit(".", 1)[-1])

_DTYPES = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2, torch.int8: 3}
# Under vLLM dual-batch overlap (--enable-dbo) all-reduces at least this big run on the comm
# stream while the other microbatch computes.
_DBO_MIN_BYTES = int(os.environ.get("VLLM_STRIX_DBO_MIN_BYTES", str(1 << 20)))
_DEFAULT_DEVICES = "/dev/tbstream0,/dev/tbstream1,/dev/tbstream2,/dev/tbstream3"

_lock = threading.Lock()
_channels: dict[tuple[int, ...], dict] = {}


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


def _wanted(cpu_group: ProcessGroup, global_ranks) -> bool:
    if os.environ.get("VLLM_STRIX_USB4", "1") == "0":
        return False
    if global_ranks is not None:  # stateless (elastic EP) groups: not a torch ProcessGroup
        return False
    if dist.get_world_size(cpu_group) != 2:
        return False
    hosts: list[str | None] = [None, None]
    dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
    return hosts[0] != hosts[1]


def _discover_cable_first_devices() -> list[str]:
    """Order /dev/tbstream* round-robin across physical USB4 cables via configfs.

    Ensures 2-part messages (e.g. 16-32 KiB spec-verify all-reduces) always stripe
    across both physical cables even if a replug/reboot renumbers stream indices.
    """
    root = "/sys/kernel/config/thunderbolt/stream"
    try:
        cables = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    except OSError:
        return _DEFAULT_DEVICES.split(",")
    per_cable: list[list[str]] = []
    for cable in cables:
        cdir = os.path.join(root, cable)
        devs: list[str] = []
        try:
            chans = sorted(d for d in os.listdir(cdir) if os.path.isdir(os.path.join(cdir, d)))
        except OSError:
            continue
        for ch in chans:
            idx_path = os.path.join(cdir, ch, "index")
            try:
                idx = int(open(idx_path).read().strip())
            except (OSError, ValueError):
                continue
            dev = f"/dev/tbstream{idx}"
            if os.path.exists(dev):
                devs.append(dev)
        if devs:
            per_cable.append(devs)
    if len(per_cable) < 2:
        return _DEFAULT_DEVICES.split(",")
    ordered: list[str] = []
    depth = max(len(c) for c in per_cable)
    for slot in range(depth):
        for c in per_cable:
            if slot < len(c):
                ordered.append(c[slot])
    return ordered if ordered else _DEFAULT_DEVICES.split(",")


def _read_sysfs_text(path: str) -> str:
    try:
        with open(path) as f:
            return f.readline().strip()
    except OSError:
        return ""


def _leading_float(text: str) -> float:
    parts = text.split()
    if not parts:
        return 0.0
    try:
        return float(parts[0])
    except ValueError:
        return 0.0


def _probe_usb4_cable_health() -> list[dict]:
    """Inspect active USB4 configfs cables via sysfs (adapted from Kirei #1498 usb4_sysfs).

    Reports negotiated rx/tx Gbps, link mode (usb4 vs legacy tbt), and driver CLx state so
    degraded TBT3 fallback (no RS-FEC) or half-rate cables surface loudly at startup.
    """
    cfg_root = "/sys/kernel/config/thunderbolt/stream"
    sys_root = "/sys/bus/thunderbolt/devices"
    results: list[dict] = []
    try:
        cables = sorted(d for d in os.listdir(cfg_root) if os.path.isdir(os.path.join(cfg_root, d)))
    except OSError:
        return results
    for cable in cables:
        xdomain = cable.split(".", 1)[0]  # e.g. "0-2.1" -> "0-2"
        xdir = os.path.join(sys_root, xdomain)
        rx_gbps = _leading_float(_read_sysfs_text(os.path.join(xdir, "rx_speed"))) * max(
            1.0, _leading_float(_read_sysfs_text(os.path.join(xdir, "rx_lanes")))
        )
        tx_gbps = _leading_float(_read_sysfs_text(os.path.join(xdir, "tx_speed"))) * max(
            1.0, _leading_float(_read_sysfs_text(os.path.join(xdir, "tx_lanes")))
        )
        gbps = min(rx_gbps, tx_gbps) if (rx_gbps > 0 and tx_gbps > 0) else max(rx_gbps, tx_gbps)
        link_mode = "unknown"
        if "-" in xdomain:
            dom = xdomain.split("-", 1)[0]
            router_dir = os.path.join(sys_root, f"{dom}-0")
            try:
                for entry in sorted(os.listdir(router_dir)):
                    if entry.startswith("usb4_port"):
                        lm = _read_sysfs_text(os.path.join(router_dir, entry, "link"))
                        if lm:
                            link_mode = lm
                            break
            except OSError:
                pass
        results.append(
            {
                "cable": cable,
                "xdomain": xdomain,
                "rx_gbps": rx_gbps,
                "tx_gbps": tx_gbps,
                "gbps": gbps,
                "link": link_mode,
            }
        )
    return results


def _acquire(cpu_group: ProcessGroup, rank: int, global_ranks: tuple[int, ...]):
    from vllm_strix import _C

    with _lock:
        entry = _channels.get(global_ranks)
        if entry is not None:
            entry["refs"] += 1
            return entry["ch"]
        env_devs = os.environ.get("VLLM_STRIX_USB4_DEVICES", "").strip()
        devices = [d.strip() for d in env_devs.split(",") if d.strip()] if env_devs else _discover_cable_first_devices()
        link_info = _probe_usb4_cable_health()
        if link_info:
            clx = _read_sysfs_text("/sys/module/thunderbolt/parameters/clx") or "unknown"
            summary = ", ".join(
                f"{c['xdomain']}(link={c['link']}, rx={c['rx_gbps']:.0f}G, tx={c['tx_gbps']:.0f}G)"
                for c in link_info
            )
            logger.info("USB4 link health (rank %d, clx=%s): %s", rank, clx, summary)
            for c in link_info:
                if c["link"] == "tbt":
                    logger.warning(
                        "USB4 cable %s negotiated legacy TBT3 mode (link=tbt, no RS-FEC) — "
                        "high risk of mid-run RX CRC errors; replug cable to renegotiate native usb4",
                        c["xdomain"],
                    )
                elif 0 < c["gbps"] < 35.0:
                    logger.warning(
                        "USB4 cable %s running degraded at %.0f Gb/s (expected 40 Gb/s)",
                        c["xdomain"],
                        c["gbps"],
                    )
        capacity = _env_int("VLLM_STRIX_USB4_CAPACITY_MB", 64) << 20
        # 1. Open locally. Nothing is written yet.
        ch = _C.Channel(devices, rank, capacity, _env_int("VLLM_STRIX_USB4_OPEN_TIMEOUT_MS", 60000))
        # 2. Both ranks have their RX rings posted before either side writes a byte.
        dist.barrier(group=cpu_group)
        nonce = [secrets.randbits(63) if rank == 0 else 0]
        dist.broadcast_object_list(nonce, src=global_ranks[0], group=cpu_group)
        # 3. Hellos: verify the peer and the stream pairing (rank 1 remaps crossed cables).
        desc = ch.pair(int(nonce[0]), _env_int("VLLM_STRIX_USB4_PAIR_TIMEOUT_MS", 60000))
        logger.info("USB4 pair up (rank %d of %s, devices=%s): %s", rank, list(global_ranks), ",".join(devices), desc)
        _channels[global_ranks] = {"ch": ch, "refs": 1, "group": cpu_group, "rank": rank}
        return ch


def _release(global_ranks: tuple[int, ...], graceful: bool = True) -> None:
    with _lock:
        entry = _channels.get(global_ranks)
        if entry is None:
            return
        entry["refs"] -= 1
        if entry["refs"] > 0:
            return
        del _channels[global_ranks]
    _shutdown(entry, graceful)


def _shutdown(entry: dict, graceful: bool) -> None:
    ch = entry["ch"]
    timeout = _env_int("VLLM_STRIX_USB4_CLOSE_TIMEOUT_MS", 10000)
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001 - shutting down anyway
            pass
    if not ch.quiesce(timeout):
        logger.warning("USB4 channel did not drain (%s); keeping streams open", ch.error())
        return
    peer_closing = False
    if graceful:
        # Write the goodbye frames only once the peer is provably closing too: a bye nobody
        # reads would be exactly the stranded TX this lifecycle exists to avoid.
        try:
            dist.monitored_barrier(group=entry["group"], timeout=timedelta(milliseconds=timeout))
            peer_closing = True
        except Exception as e:  # noqa: BLE001
            logger.warning("USB4 close: peer not at the barrier (%s); closing without goodbye", e)
    if peer_closing and ch.goodbye(timeout):
        ch.close()
        logger.info("USB4 pair closed cleanly (%s)", ch.stats())
    elif peer_closing:
        logger.warning("USB4 goodbye failed (%s); leaving streams to process exit", ch.error())
    else:
        # Everything we published has completed (quiesce), so nothing of ours is in flight.
        ch.close()
        logger.info("USB4 pair closed without goodbye (%s)", ch.stats())


@atexit.register
def _close_all_at_exit() -> None:
    with _lock:
        entries = list(_channels.values())
        _channels.clear()
    for entry in entries:
        try:
            _shutdown(entry, graceful=False)
        except Exception:  # noqa: BLE001
            pass


class StrixCommunicator(CudaCommunicator):
    """CudaCommunicator subclass (GroupCoordinator.graph_capture requires one) whose two-rank,
    cross-host groups run over USB4. Every other group is a plain CudaCommunicator."""

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group=None,
        use_all2all: bool = False,
    ):
        self._usb4 = None
        if not _wanted(cpu_group, global_ranks):
            super().__init__(cpu_group, device, device_group, unique_name, global_ranks, global_world_size,
                             tcp_store_group, use_all2all)
            return
        DeviceCommunicatorBase.__init__(self, cpu_group, device, device_group, unique_name, global_ranks,
                                        global_world_size, use_all2all=use_all2all)
        # Attributes the rest of vLLM reads from a CudaCommunicator.
        self.use_custom_allreduce = False
        self.use_torch_symm_mem = False
        self.use_flashinfer_allreduce = False
        self.use_flashinfer_pcie_ipc_allreduce = False
        self.use_aiter_allreduce = False
        self.pynccl_comm = None
        self.ca_comm = None
        self.qr_comm = None
        self.symm_mem_comm = None
        self.fi_ar_comm = None
        self.fi_pcie_ipc_ar_comm = None
        self.aiter_ar_comm = None
        self.use_aiter_ag_rs = False
        self.use_aiter_tp_all_gather = False
        self._key = tuple(self.ranks)
        self._usb4 = _acquire(cpu_group, self.rank_in_group, self._key)

    # -- helpers ----------------------------------------------------------------------------
    def _stream(self) -> int:
        cur = torch.cuda.current_stream()
        prev = getattr(self, "_last_stream", None)
        if not torch.cuda.is_current_stream_capturing():
            if prev is not None and prev.cuda_stream != cur.cuda_stream:
                cur.wait_stream(prev)
            self._last_stream = cur
        return cur.cuda_stream

    def _swap(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        self._usb4.swap(dst.data_ptr(), src.data_ptr(), src.numel() * src.element_size(), self._stream())

    # -- collectives --------------------------------------------------------------------------
    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self._usb4 is None:
            return super().all_reduce(input_)
        x = input_.contiguous()
        dt = _DTYPES.get(x.dtype)
        if dt is None:
            raise TypeError(f"USB4 all_reduce: unsupported dtype {x.dtype}")
        if x.numel() * x.element_size() >= _DBO_MIN_BYTES:
            from vllm.v1.worker import ubatching

            if ubatching.dbo_enabled():
                return self._all_reduce_overlapped(x, dt, ubatching)
        out = torch.empty_like(x)
        self._usb4.all_reduce(out.data_ptr(), x.data_ptr(), x.numel(), dt, self._stream())
        return out

    def _all_reduce_overlapped(self, x: torch.Tensor, dt: int, ub) -> torch.Tensor:
        """Dual-batch overlap: issue the reduction on the comm stream (after this microbatch's
        compute), hand the CPU to the other microbatch so its compute overlaps the USB4 transfer,
        and make this microbatch's compute stream wait for the result when it resumes. Both ranks
        run the same deterministic microbatch schedule, so the channel sees the same op order."""
        logger.info_once("USB4 all-reduce overlapped with the other microbatch (dual-batch overlap)")
        compute = torch.cuda.current_stream()
        ub.dbo_switch_to_comm_sync()
        comm = torch.cuda.current_stream()
        x.record_stream(comm)
        out = torch.empty_like(x)
        out.record_stream(compute)
        # one-block wait kernel: a pending reduction must not occupy the other microbatch's CUs
        self._usb4.all_reduce(out.data_ptr(), x.data_ptr(), x.numel(), dt, comm.cuda_stream, True)
        ub.dbo_yield_and_switch_from_comm_to_compute()
        return out

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self._usb4 is None:
            return super().all_gather(input_, dim)
        if dim < 0:
            dim += input_.dim()
        x = input_.contiguous()
        size = x.size()
        out = torch.empty((2,) + tuple(size), dtype=x.dtype, device=x.device)
        r = self.rank_in_group
        self._swap(out[1 - r], x)
        out[r].copy_(x)
        out = out.movedim(0, dim)
        return out.reshape(size[:dim] + (2 * size[dim],) + size[dim + 1 :])

    def all_gatherv(self, input_, dim: int = 0, sizes=None):
        if self._usb4 is None:
            return super().all_gatherv(input_, dim, sizes)
        if isinstance(input_, list):
            return [self.all_gatherv(t, dim, sizes) for t in input_]
        if sizes is None or sizes[0] == sizes[1]:
            return self.all_gather(input_, dim)
        if dim < 0:
            dim += input_.dim()
        r = self.rank_in_group
        s0, s1 = int(sizes[0]), int(sizes[1])
        m = max(s0, s1)
        x = input_.contiguous()
        if x.shape[dim] < m:
            pad_shape = list(x.shape)
            pad_shape[dim] = m
            padded = torch.empty(pad_shape, dtype=x.dtype, device=x.device)
            padded.narrow(dim, 0, x.shape[dim]).copy_(x)
            x = padded
        full = self.all_gather(x, dim)
        return torch.cat((full.narrow(dim, 0, s0), full.narrow(dim, m, s1)), dim=dim).contiguous()

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self._usb4 is None:
            return super().reduce_scatter(input_, dim)
        if dim < 0:
            dim += input_.dim()
        assert input_.shape[dim] % 2 == 0, "reduce_scatter needs an even split"
        x = input_.movedim(dim, 0).contiguous()
        half = x.shape[0] // 2
        r = self.rank_in_group
        mine = x[r * half : (r + 1) * half]
        theirs = x[(1 - r) * half : (2 - r) * half].contiguous()
        recv = torch.empty_like(theirs)
        self._swap(recv, theirs)
        return (mine + recv).movedim(0, dim).contiguous()

    def reduce_scatterv(self, input_: torch.Tensor, dim: int = -1, sizes=None):
        if self._usb4 is None:
            return super().reduce_scatterv(input_, dim, sizes)
        if sizes is not None and sizes[0] != sizes[1]:
            raise NotImplementedError("USB4 reduce_scatterv with unequal sizes")
        return self.reduce_scatter(input_, dim)

    def gather(self, input_: torch.Tensor, dst: int = 0, dim: int = -1):
        if self._usb4 is None:
            return super().gather(input_, dst, dim)
        out = self.all_gather(input_, dim)
        return out if self.rank_in_group == dst else None

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        if self._usb4 is None:
            return super().send(tensor, dst)
        t = tensor.contiguous()
        self._usb4.send(t.data_ptr(), t.numel() * t.element_size(), self._stream())

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
        if self._usb4 is None:
            return super().recv(size, dtype, src)
        t = torch.empty(size, dtype=dtype, device=self.device)
        self._usb4.recv(t.data_ptr(), t.numel() * t.element_size(), self._stream())
        return t

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self._usb4 is None:
            return super().broadcast(tensor, src)
        if self.rank_in_group == src:
            t = tensor.contiguous()
            self._usb4.send(t.data_ptr(), t.numel() * t.element_size(), self._stream())
        else:
            assert tensor.is_contiguous()
            self._usb4.recv(tensor.data_ptr(), tensor.numel() * tensor.element_size(), self._stream())
        return tensor

    def destroy(self) -> None:
        if self._usb4 is None:
            return super().destroy()
        _release(self._key, graceful=True)
        self._usb4 = None
