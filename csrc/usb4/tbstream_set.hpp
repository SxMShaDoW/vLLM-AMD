// SPDX-License-Identifier: Apache-2.0
// Host transport over the thunderbolt_stream character devices (/dev/tbstreamN).
//
// Wire contract & lifecycle informed by Strix Engine (hyukudan/strix-halo-engine-lab,
// usb4_host transport, Apache-2.0; see NOTICE). Uses mainline Linux thunderbolt_stream
// POSIX read()/write()/poll() only (no custom ioctls or kernel module code).
//
// The driver contract this relies on (drivers/thunderbolt/stream.c, host mode):
//  - read()/write() are a plain byte stream per device; no ioctls, no mmap.
//  - write() queues 4 KiB frames and returns without waiting for the peer to read; a frame
//    completes only when the peer has an RX buffer posted (mandatory E2E credits), and the peer
//    reposts one only when its userspace read() consumes the frame.
//  - closing a device while written frames are still unconsumed leaves credit-starved TX in
//    flight, which on AMD v1 NHIs can hang the host interface until a reboot.
//
// So this class never writes before the caller has confirmed (out of band) that the peer has
// opened its devices, never closes on an error path by itself, and ends with a goodbye barrier
// that consumes everything both sides wrote before the descriptors are closed.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix_usb4 {

struct StreamStats {
  std::uint64_t messages = 0;
  std::uint64_t bytes_out = 0;
  std::uint64_t bytes_in = 0;
  std::uint64_t polls = 0;
  std::uint64_t stream_bytes[8] = {};  // payload bytes carried per stream (both directions), for cable checks
};

class TbStreamSet {
 public:
  // Opens every device (O_RDWR|O_NONBLOCK). Waits up to open_timeout_ms for each peer service.
  TbStreamSet(std::vector<std::string> paths, int rank, int open_timeout_ms);
  // Test form: adopt already-open nonblocking descriptors (e.g. socketpair ends).
  TbStreamSet(std::vector<int> fds, int rank);
  ~TbStreamSet();
  TbStreamSet(const TbStreamSet&) = delete;
  TbStreamSet& operator=(const TbStreamSet&) = delete;

  // Call only after both ranks have opened (e.g. after a gloo barrier). Exchanges one hello per
  // stream, checks the peer identity and remaps rank 1's streams so that position i on both
  // ranks is the same physical link. Returns a human-readable pairing description.
  std::string pair(std::uint64_t nonce, int timeout_ms);

  // Symmetric exchange: both ranks send `bytes` from tx and receive `bytes` into rx.
  // Returns false (and sets error()) on failure; the descriptors stay open.
  bool exchange(const void* tx, void* rx, std::size_t bytes, std::uint64_t seq, int timeout_ms);
  // One-way transfer (pipeline parallel): exactly one rank sends, the other receives.
  bool send(const void* tx, std::size_t bytes, std::uint64_t seq, int timeout_ms);
  bool recv(void* rx, std::size_t bytes, std::uint64_t seq, int timeout_ms);

  // Goodbye barrier: send a bye on every stream and consume the peer's. After this nothing
  // either side wrote is left unread. Safe to call once; close() follows.
  bool goodbye(int timeout_ms);
  void close();

  const std::string& error() const { return error_; }
  bool failed() const { return !error_.empty(); }
  std::size_t num_streams() const { return fds_.size(); }
  std::size_t opened_streams() const { return opened_; }  // still valid after close(), for the stats line
  const StreamStats& stats() const { return stats_; }

  // Tunables (env: VLLM_STRIX_USB4_MIN_PART, VLLM_STRIX_USB4_SPIN_US, VLLM_STRIX_USB4_CRC,
  //           VLLM_STRIX_USB4_THREAD_MIN, VLLM_STRIX_USB4_WEIGHTS, VLLM_STRIX_USB4_WORKER_CPUS).
  std::size_t min_part = 8192;  // smallest per-stream part when striping
  int spin_us = 2000;           // busy-poll this long without progress before falling to poll()
  bool crc = false;             // CRC-32C over every part's payload
  std::size_t thread_min = 32768;   // exchanges at least this big run one persistent worker per stream
  // Per-stream relative weights in rank-0 canonical stream order (all 1s = equal split).
  std::vector<std::uint32_t> weights;
  // Optional CPU core IDs for extra stream worker threads (VLLM_STRIX_USB4_WORKER_CPUS=c0,c1,...).
  std::vector<int> worker_cpus;

 private:
  struct Part;
  struct Worker;
  void init_tunables(std::size_t n_streams);
  void ensure_workers(std::size_t count);
  void stop_workers();
  bool run(std::vector<Part>& parts, int timeout_ms);
  bool run_range(Part* parts, std::size_t n, int timeout_ms, std::string& err, std::uint64_t& polls,
                 std::atomic<bool>* peer_abort = nullptr) const;
  void plan(std::size_t bytes, std::uint64_t seq, std::vector<std::pair<std::size_t, std::size_t>>& out) const;

  std::vector<int> fds_;
  std::size_t opened_ = 0;
  std::vector<std::string> paths_;
  std::vector<Part> scratch_parts_;                              // reused: no allocation per op
  std::vector<std::pair<std::size_t, std::size_t>> scratch_plan_;
  std::vector<std::unique_ptr<Worker>> workers_;
  std::atomic<bool> workers_stop_{false};
  std::uint64_t worker_gen_ = 0;
  int rank_;
  std::string error_;
  StreamStats stats_;
  bool said_goodbye_ = false;
};

std::uint32_t crc32c(const void* data, std::size_t n, std::uint32_t crc = 0);

}  // namespace strix_usb4
