// SPDX-License-Identifier: Apache-2.0
#include "tbstream_set.hpp"

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <nmmintrin.h>
#endif

namespace strix_usb4 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kPartMagic = 0x34425355u;   // "USB4"
constexpr std::uint32_t kHelloMagic = 0x4f4c4548u;  // "HELO"
constexpr std::uint32_t kByeMagic = 0x20455942u;    // "BYE "

// 16-byte header in front of every part on the wire. Both ranks derive the part sizes from
// (bytes, seq), so the header is only a desync check, never needed to parse the stream.
struct PartHeader {
  std::uint32_t magic;
  std::uint32_t seq;   // low 32 bits of the message sequence
  std::uint32_t len;   // payload bytes of this part
  std::uint32_t crc;   // CRC-32C of the payload, or 0 when CRC is off
};
static_assert(sizeof(PartHeader) == 16);

struct Hello {
  std::uint32_t magic;
  std::uint32_t rank;
  std::uint32_t index;   // position of this stream in the sender's device list
  std::uint32_t count;   // number of streams the sender opened
  std::uint64_t nonce;   // shared by both ranks for this pairing (from the control plane)
  std::uint64_t pad;
};
static_assert(sizeof(Hello) == 32);

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : fallback;
}

std::uint32_t crc_table[8][256];
bool crc_ready = [] {
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
    crc_table[0][i] = c;
  }
  for (std::uint32_t i = 0; i < 256; ++i)
    for (int t = 1; t < 8; ++t)
      crc_table[t][i] = (crc_table[t - 1][i] >> 8) ^ crc_table[0][crc_table[t - 1][i] & 0xFF];
  return true;
}();

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2")))
std::uint32_t crc32c_hw(const std::uint8_t* p, std::size_t n, std::uint32_t crc) {
  std::uint64_t c = static_cast<std::uint64_t>(~crc);
  while (n >= 8) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    c = _mm_crc32_u64(c, v);
    p += 8;
    n -= 8;
  }
  std::uint32_t c32 = static_cast<std::uint32_t>(c);
  if (n >= 4) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    c32 = _mm_crc32_u32(c32, v);
    p += 4;
    n -= 4;
  }
  while (n--) c32 = _mm_crc32_u8(c32, *p++);
  return ~c32;
}

const bool kHasSse42Crc = [] {
  __builtin_cpu_init();
  return __builtin_cpu_supports("sse4.2") != 0;
}();
#endif

}  // namespace

std::uint32_t crc32c(const void* data, std::size_t n, std::uint32_t crc) {
  const auto* p = static_cast<const std::uint8_t*>(data);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (kHasSse42Crc) return crc32c_hw(p, n, crc);
#endif
  crc = ~crc;
  while (n >= 8) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    v ^= crc;
    crc = crc_table[7][v & 0xFF] ^ crc_table[6][(v >> 8) & 0xFF] ^ crc_table[5][(v >> 16) & 0xFF] ^
          crc_table[4][(v >> 24) & 0xFF] ^ crc_table[3][(v >> 32) & 0xFF] ^
          crc_table[2][(v >> 40) & 0xFF] ^ crc_table[1][(v >> 48) & 0xFF] ^ crc_table[0][v >> 56];
    p += 8;
    n -= 8;
  }
  while (n--) crc = (crc >> 8) ^ crc_table[0][(crc ^ *p++) & 0xFF];
  return ~crc;
}

// One direction of one stream: a header followed by a payload, moved with nonblocking I/O.
struct TbStreamSet::Part {
  int fd = -1;
  bool sending = false;
  PartHeader hdr{};
  std::uint8_t* payload = nullptr;
  std::size_t len = 0;   // payload length
  std::size_t done = 0;  // bytes moved, header included
  std::size_t total() const { return sizeof(PartHeader) + len; }
  bool finished() const { return done == total(); }
};

// One persistent worker per extra stream (streams 1..N-1) so multi-stream exchanges never spawn/join OS threads.
struct alignas(64) TbStreamSet::Worker {
  std::atomic<std::uint64_t> job_seq{0};
  std::atomic<std::uint64_t> done_seq{0};
  Part* parts = nullptr;
  std::size_t n_parts = 0;
  int timeout_ms = 0;
  std::atomic<bool>* peer_abort = nullptr;
  std::string err;
  std::uint64_t polls = 0;
  std::thread th;
};

void TbStreamSet::init_tunables(std::size_t n_streams) {
  const int mp = env_int("VLLM_STRIX_USB4_MIN_PART", 8192);
  if (mp < 64) throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_MIN_PART must be >= 64");
  min_part = static_cast<std::size_t>(mp);  // measured: 8 KiB parts give the lowest small-message latency
  spin_us = env_int("VLLM_STRIX_USB4_SPIN_US", 2000);
  if (spin_us < 0) throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_SPIN_US must be >= 0");
  crc = env_int("VLLM_STRIX_USB4_CRC", 0) != 0;
  const int tm = env_int("VLLM_STRIX_USB4_THREAD_MIN", 32768);
  if (tm < 0) throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_THREAD_MIN must be >= 0");
  thread_min = static_cast<std::size_t>(tm);

  weights.assign(n_streams, 1u);
  if (const char* ws = std::getenv("VLLM_STRIX_USB4_WEIGHTS"); ws && *ws) {
    std::vector<std::uint32_t> parsed;
    const char* p = ws;
    while (*p) {
      char* end = nullptr;
      const long v = std::strtol(p, &end, 10);
      if (end == p || v <= 0 || v > 1000)
        throw std::invalid_argument(std::string("strix_usb4: invalid VLLM_STRIX_USB4_WEIGHTS: ") + ws);
      parsed.push_back(static_cast<std::uint32_t>(v));
      if (*end == ',') ++end;
      else if (*end != '\0')
        throw std::invalid_argument(std::string("strix_usb4: invalid VLLM_STRIX_USB4_WEIGHTS: ") + ws);
      p = end;
    }
    if (parsed.size() != n_streams)
      throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_WEIGHTS length must match stream count");
    weights = std::move(parsed);
  }

  worker_cpus.clear();
  if (const char* cs = std::getenv("VLLM_STRIX_USB4_WORKER_CPUS"); cs && *cs) {
    std::string_view list(cs);
    for (;;) {
      const auto comma = list.find(',');
      const auto tok = list.substr(0, comma);
      int cpu = -1;
      const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), cpu);
      if (res.ec != std::errc{} || res.ptr != tok.data() + tok.size() || cpu < 0 || cpu >= CPU_SETSIZE)
        throw std::invalid_argument(std::string("strix_usb4: invalid VLLM_STRIX_USB4_WORKER_CPUS: ") + cs);
      worker_cpus.push_back(cpu);
      if (comma == std::string_view::npos) break;
      list.remove_prefix(comma + 1);
    }
  }
}

TbStreamSet::TbStreamSet(std::vector<std::string> paths, int rank, int open_timeout_ms)
    : paths_(std::move(paths)), rank_(rank) {
  if (paths_.empty()) throw std::invalid_argument("strix_usb4: no tbstream devices given");
  init_tunables(paths_.size());
  const auto deadline = Clock::now() + std::chrono::milliseconds(open_timeout_ms);
  for (const auto& path : paths_) {
    int fd = -1;
    for (;;) {
      fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
      if (fd >= 0) break;
      // EAGAIN: the peer's stream service is not attached yet. Anything else is fatal, but the
      // devices opened so far have written nothing, so closing them is safe.
      if (errno != EAGAIN || Clock::now() > deadline) {
        const int err = errno;
        for (int f : fds_) ::close(f);
        fds_.clear();
        throw std::runtime_error("strix_usb4: open " + path + ": " + std::strerror(err));
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    fds_.push_back(fd);
    opened_ = fds_.size();
  }
}

TbStreamSet::TbStreamSet(std::vector<int> fds, int rank) : fds_(std::move(fds)), opened_(fds_.size()), rank_(rank) {
  if (fds_.empty()) throw std::invalid_argument("strix_usb4: no tbstream fds given");
  init_tunables(fds_.size());
  for (std::size_t i = 0; i < fds_.size(); ++i) {
    paths_.push_back("fd" + std::to_string(fds_[i]));
    ::fcntl(fds_[i], F_SETFL, ::fcntl(fds_[i], F_GETFL) | O_NONBLOCK);
  }
}

TbStreamSet::~TbStreamSet() { close(); }

void TbStreamSet::ensure_workers(std::size_t count) {
  if (workers_.size() >= count) return;
  workers_stop_.store(false, std::memory_order_relaxed);
  while (workers_.size() < count) {
    const std::size_t worker_idx = workers_.size();
    auto w = std::make_unique<Worker>();
    Worker* wp = w.get();
    wp->th = std::thread([this, wp, worker_idx] {
      // Pin to the configured CPU if VLLM_STRIX_USB4_WORKER_CPUS is set; otherwise clear any
      // single-core affinity inherited from the progress thread ONCE at startup.
      cpu_set_t set;
      CPU_ZERO(&set);
      if (!worker_cpus.empty()) {
        const int cpu = worker_cpus[worker_idx % worker_cpus.size()];
        CPU_SET(static_cast<unsigned>(cpu), &set);
      } else {
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        for (long c = 0; c < ncpu && c < CPU_SETSIZE; ++c) CPU_SET(c, &set);
      }
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      std::uint64_t last = 0;
      auto last_work = Clock::now();
      while (!workers_stop_.load(std::memory_order_acquire)) {
        const std::uint64_t seq = wp->job_seq.load(std::memory_order_acquire);
        if (seq == last) {
          if (Clock::now() - last_work > std::chrono::microseconds(spin_us))
            std::this_thread::sleep_for(std::chrono::microseconds(50));
          else
            __builtin_ia32_pause();
          continue;
        }
        wp->err.clear();
        wp->polls = 0;
        run_range(wp->parts, wp->n_parts, wp->timeout_ms, wp->err, wp->polls, wp->peer_abort);
        last = seq;
        wp->done_seq.store(seq, std::memory_order_release);
        last_work = Clock::now();
      }
    });
    workers_.push_back(std::move(w));
  }
}

void TbStreamSet::stop_workers() {
  if (workers_.empty()) return;
  workers_stop_.store(true, std::memory_order_release);
  for (auto& w : workers_)
    if (w->th.joinable()) w->th.join();
  workers_.clear();
}

void TbStreamSet::close() {
  stop_workers();
  for (int fd : fds_) ::close(fd);
  fds_.clear();
}

std::string TbStreamSet::pair(std::uint64_t nonce, int timeout_ms) {
  const std::size_t n = fds_.size();
  std::vector<Hello> mine(n), theirs(n);
  std::vector<Part> parts;
  parts.reserve(2 * n);
  // Hellos travel as the payload of a normal part so the same I/O loop moves them.
  for (std::size_t i = 0; i < n; ++i) {
    mine[i] = Hello{kHelloMagic, static_cast<std::uint32_t>(rank_), static_cast<std::uint32_t>(i),
                    static_cast<std::uint32_t>(n), nonce, 0};
    Part tx;
    tx.fd = fds_[i];
    tx.sending = true;
    tx.hdr = PartHeader{kHelloMagic, 0, sizeof(Hello), 0};
    tx.payload = reinterpret_cast<std::uint8_t*>(&mine[i]);
    tx.len = sizeof(Hello);
    Part rx;
    rx.fd = fds_[i];
    rx.payload = reinterpret_cast<std::uint8_t*>(&theirs[i]);
    rx.len = sizeof(Hello);
    parts.push_back(tx);
    parts.push_back(rx);
  }
  if (!run(parts, timeout_ms)) throw std::runtime_error("strix_usb4: pairing failed: " + error_);

  std::vector<int> remap(n, -1);
  std::string desc;
  for (std::size_t i = 0; i < n; ++i) {
    const Hello& h = theirs[i];
    if (h.magic != kHelloMagic || h.nonce != nonce || h.count != n ||
        h.rank == static_cast<std::uint32_t>(rank_) || h.index >= n) {
      error_ = "unexpected hello on " + paths_[i] + " (stale data or a peer from another run)";
      throw std::runtime_error("strix_usb4: " + error_);
    }
    remap[h.index] = static_cast<int>(i);
    desc += paths_[i] + "<->peer#" + std::to_string(h.index) + (i + 1 < n ? ", " : "");
  }
  // Rank 0's numbering is the reference: rank 1 reorders its descriptors so that position i
  // on both ranks is the same physical stream (handles crossed cables or renumbered devices).
  if (rank_ == 1) {
    std::vector<int> fds(n);
    std::vector<std::string> paths(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (remap[i] < 0) throw std::runtime_error("strix_usb4: peer stream index missing");
      fds[i] = fds_[remap[i]];
      paths[i] = paths_[remap[i]];
    }
    fds_.swap(fds);
    paths_.swap(paths);
  }
  return desc;
}

// Split `bytes` over the streams: parts of at least min_part bytes (64-byte aligned), placed on
// consecutive streams starting at a seq-rotated stream so small messages spread across cables.
// When all streams are active and non-uniform weights are configured (VLLM_STRIX_USB4_WEIGHTS),
// distribute proportionally in rank-0 canonical stream order.
void TbStreamSet::plan(std::size_t bytes, std::uint64_t seq,
                       std::vector<std::pair<std::size_t, std::size_t>>& out) const {
  out.clear();
  const std::size_t n = fds_.size();
  const std::size_t parts =
      std::max<std::size_t>(1, std::min(n, (bytes + min_part - 1) / std::max<std::size_t>(min_part, 1)));
  bool weighted = (parts == n && weights.size() == n);
  if (weighted) {
    weighted = std::any_of(weights.begin(), weights.end(), [&](std::uint32_t w) { return w != weights[0]; });
  }
  if (weighted && bytes >= 64 * n) {
    std::uint64_t total_w = 0;
    for (std::uint32_t w : weights) total_w += w;
    std::size_t off = 0;
    for (std::size_t p = 0; p < n; ++p) {
      std::size_t len = 0;
      if (p + 1 == n) {
        len = bytes - off;
      } else {
        const std::size_t rem_streams = n - 1 - p;
        const std::size_t max_len = bytes - off - rem_streams * 64;
        len = static_cast<std::size_t>((static_cast<__uint128_t>(bytes) * weights[p]) / total_w);
        len = (len + 32) & ~std::size_t{63};
        len = std::clamp<std::size_t>(len, 64, max_len);
      }
      out.emplace_back(p, len);
      off += len;
    }
    return;
  }
  const std::size_t chunk = ((bytes + parts - 1) / parts + 63) & ~std::size_t{63};
  const std::size_t first = parts == n ? 0 : static_cast<std::size_t>(seq % n);
  std::size_t off = 0;
  for (std::size_t p = 0; p < parts; ++p) {
    const std::size_t len = std::min(chunk, bytes - off);
    if (len == 0) break;
    out.emplace_back((first + p) % n, len);
    off += len;
  }
}

bool TbStreamSet::exchange(const void* tx, void* rx, std::size_t bytes, std::uint64_t seq,
                           int timeout_ms) {
  if (failed()) return false;
  auto& layout = scratch_plan_;
  plan(bytes, seq, layout);
  auto& parts = scratch_parts_;
  parts.clear();
  std::size_t off = 0;
  for (auto [stream, len] : layout) {
    Part s;
    s.fd = fds_[stream];
    s.sending = true;
    s.payload = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(tx)) + off;
    s.len = len;
    s.hdr = PartHeader{kPartMagic, static_cast<std::uint32_t>(seq), static_cast<std::uint32_t>(len),
                       crc ? crc32c(s.payload, len) : 0u};
    Part r;
    r.fd = fds_[stream];
    r.payload = static_cast<std::uint8_t*>(rx) + off;
    r.len = len;
    parts.push_back(s);
    parts.push_back(r);
    off += len;
  }
  // Multi-stream exchange: dispatch streams 1..G-1 to persistent workers so kernel-side copies
  // run on separate cores with zero thread spawn/join overhead.
  if (bytes >= thread_min && layout.size() > 1) {
    const std::size_t groups = layout.size();
    ensure_workers(groups - 1);
    std::atomic<bool> sibling_failed{false};
    const std::uint64_t gen = ++worker_gen_;
    for (std::size_t g = 1; g < groups; ++g) {
      Worker* w = workers_[g - 1].get();
      w->parts = parts.data() + 2 * g;
      w->n_parts = 2;
      w->timeout_ms = timeout_ms;
      w->peer_abort = &sibling_failed;
      w->job_seq.store(gen, std::memory_order_release);
    }
    std::string err0;
    std::uint64_t polls0 = 0;
    run_range(parts.data(), 2, timeout_ms, err0, polls0, &sibling_failed);
    stats_.polls += polls0;
    if (!err0.empty() && error_.empty()) error_ = err0;
    for (std::size_t g = 1; g < groups; ++g) {
      Worker* w = workers_[g - 1].get();
      while (w->done_seq.load(std::memory_order_acquire) < gen) __builtin_ia32_pause();
      stats_.polls += w->polls;
      if (!w->err.empty() && error_.empty()) error_ = w->err;
    }
    if (!error_.empty()) return false;
  } else if (!run(parts, timeout_ms)) {
    return false;
  }
  for (const Part& p : parts) {
    if (p.sending) continue;
    if (p.hdr.magic != kPartMagic || p.hdr.seq != static_cast<std::uint32_t>(seq) || p.hdr.len != p.len) {
      error_ = "desync: expected seq " + std::to_string(static_cast<std::uint32_t>(seq)) + " len " +
               std::to_string(p.len) + ", got magic " + std::to_string(p.hdr.magic) + " seq " +
               std::to_string(p.hdr.seq) + " len " + std::to_string(p.hdr.len);
      return false;
    }
    if (crc && p.hdr.crc != crc32c(p.payload, p.len)) {
      error_ = "crc mismatch at seq " + std::to_string(seq);
      return false;
    }
  }
  ++stats_.messages;
  stats_.bytes_out += bytes;
  stats_.bytes_in += bytes;
  for (auto [stream, len] : layout) stats_.stream_bytes[stream & 7] += 2 * len;
  return true;
}

bool TbStreamSet::send(const void* tx, std::size_t bytes, std::uint64_t seq, int timeout_ms) {
  if (failed()) return false;
  auto& layout = scratch_plan_;
  plan(bytes, seq, layout);
  auto& parts = scratch_parts_;
  parts.clear();
  std::size_t off = 0;
  for (auto [stream, len] : layout) {
    Part s;
    s.fd = fds_[stream];
    s.sending = true;
    s.payload = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(tx)) + off;
    s.len = len;
    s.hdr = PartHeader{kPartMagic, static_cast<std::uint32_t>(seq), static_cast<std::uint32_t>(len),
                       crc ? crc32c(s.payload, len) : 0u};
    parts.push_back(s);
    off += len;
  }
  if (!run(parts, timeout_ms)) return false;
  ++stats_.messages;
  stats_.bytes_out += bytes;
  for (auto [stream, len] : layout) stats_.stream_bytes[stream & 7] += len;
  return true;
}

bool TbStreamSet::recv(void* rx, std::size_t bytes, std::uint64_t seq, int timeout_ms) {
  if (failed()) return false;
  auto& layout = scratch_plan_;
  plan(bytes, seq, layout);
  auto& parts = scratch_parts_;
  parts.clear();
  std::size_t off = 0;
  for (auto [stream, len] : layout) {
    Part r;
    r.fd = fds_[stream];
    r.payload = static_cast<std::uint8_t*>(rx) + off;
    r.len = len;
    parts.push_back(r);
    off += len;
  }
  if (!run(parts, timeout_ms)) return false;
  for (const Part& p : parts) {
    if (p.hdr.magic != kPartMagic || p.hdr.seq != static_cast<std::uint32_t>(seq) || p.hdr.len != p.len) {
      error_ = "desync on recv at seq " + std::to_string(seq);
      return false;
    }
    if (crc && p.hdr.crc != crc32c(p.payload, p.len)) {
      error_ = "crc mismatch at seq " + std::to_string(seq);
      return false;
    }
  }
  ++stats_.messages;
  stats_.bytes_in += bytes;
  for (auto [stream, len] : layout) stats_.stream_bytes[stream & 7] += len;
  return true;
}

bool TbStreamSet::goodbye(int timeout_ms) {
  if (said_goodbye_ || fds_.empty()) return true;
  said_goodbye_ = true;
  if (failed()) return false;  // a desynced stream cannot be drained reliably
  const std::size_t n = fds_.size();
  std::vector<std::uint64_t> bye(n, kByeMagic), peer(n, 0);
  std::vector<Part> parts;
  for (std::size_t i = 0; i < n; ++i) {
    Part s;
    s.fd = fds_[i];
    s.sending = true;
    s.hdr = PartHeader{kByeMagic, 0, 8, 0};
    s.payload = reinterpret_cast<std::uint8_t*>(&bye[i]);
    s.len = 8;
    Part r;
    r.fd = fds_[i];
    r.payload = reinterpret_cast<std::uint8_t*>(&peer[i]);
    r.len = 8;
    parts.push_back(s);
    parts.push_back(r);
  }
  if (!run(parts, timeout_ms)) return false;
  for (std::size_t i = 0; i < n; ++i)
    if (peer[i] != kByeMagic) {
      error_ = "bad goodbye on " + paths_[i];
      return false;
    }
  return true;
}

// Moves every part to completion with nonblocking writev/readv, interleaving directions so two
// ranks that both send first can never deadlock. Busy-polls for spin_us after the last progress
// (the driver's interrupt wake-up after idle costs ~0.6 ms), then sleeps in poll() in 1 ms slices.
bool TbStreamSet::run(std::vector<Part>& parts, int timeout_ms) {
  return run_range(parts.data(), parts.size(), timeout_ms, error_, stats_.polls);
}

bool TbStreamSet::run_range(Part* parts_begin, std::size_t n_parts, int timeout_ms, std::string& err,
                            std::uint64_t& polls, std::atomic<bool>* peer_abort) const {
  auto last_progress = Clock::now();
  const auto spin = std::chrono::microseconds(spin_us);
  const auto timeout = std::chrono::milliseconds(timeout_ms);
  std::vector<pollfd> pfds;
  auto fail_out = [&](std::string msg) {
    err = std::move(msg);
    if (peer_abort) peer_abort->store(true, std::memory_order_relaxed);
    return false;
  };
  for (;;) {
    if (peer_abort && peer_abort->load(std::memory_order_relaxed)) {
      return false;  // sibling stream already recorded the root cause
    }
    bool all_done = true;
    bool progressed = false;
    for (std::size_t pi = 0; pi < n_parts; ++pi) {
      Part& p = parts_begin[pi];
      while (!p.finished()) {
        iovec iov[2];
        int cnt = 0;
        auto* hdr = reinterpret_cast<std::uint8_t*>(&p.hdr);
        if (p.done < sizeof(PartHeader)) {
          iov[cnt++] = {hdr + p.done, sizeof(PartHeader) - p.done};
          if (p.len) iov[cnt++] = {p.payload, p.len};
        } else {
          iov[cnt++] = {p.payload + (p.done - sizeof(PartHeader)), p.total() - p.done};
        }
        const ssize_t r = p.sending ? ::writev(p.fd, iov, cnt) : ::readv(p.fd, iov, cnt);
        if (r > 0) {
          p.done += static_cast<std::size_t>(r);
          progressed = true;
          continue;
        }
        if (r == 0 && !p.sending) {
          return fail_out("peer closed the stream");
        }
        if (r < 0 && errno == EINTR) continue;
        if (r < 0 && (errno == EAGAIN || errno == ENOBUFS)) break;
        return fail_out(std::string(p.sending ? "write: " : "read: ") + std::strerror(r < 0 ? errno : EIO));
      }
      if (!p.finished()) all_done = false;
    }
    if (all_done) return true;
    const auto now = Clock::now();
    if (progressed) {
      last_progress = now;
      continue;
    }
    if (now - last_progress > timeout) {
      return fail_out("no progress within " + std::to_string(timeout_ms) + " ms");
    }
    if (now - last_progress < spin) continue;
    pfds.clear();
    for (std::size_t pi = 0; pi < n_parts; ++pi) {
      const Part& p = parts_begin[pi];
      if (!p.finished()) pfds.push_back({p.fd, static_cast<short>(p.sending ? POLLOUT : POLLIN), 0});
    }
    ++polls;
    const int pr = ::poll(pfds.data(), pfds.size(), 1);
    if (pr < 0 && errno != EINTR) {
      return fail_out(std::string("poll: ") + std::strerror(errno));
    }
    // POLLERR is also what busy_poll mode always reports; the next read/write tells the truth.
  }
}

}  // namespace strix_usb4
