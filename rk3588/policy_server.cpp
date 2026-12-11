// RK3588 C++17 Multi-Threaded Async Policy Server (POSIX TCP + libjpeg-turbo + RGA)
//
// Zero external networking dependencies (native <sys/socket.h>, TCP_NODELAY).
// Three-thread pipeline matching our SmolVLA 450M RK3588 architecture:
//   [1] Receiver + Preprocess Thread: recv VLA1 frame -> libjpeg-turbo (NEON) -> RGA resize
//   [2] Inference Thread: Mock (Phase 1) or 3-core pinned RKNN + ORT fallback (Phase 3)
//   [3] Sender Thread: send VLA2 JSON telemetry + float32[chunk_size, 6] actions
//
// Board discipline: cross-compile in WSL via `rk3588/build.sh`, upload ONLY to `~/learn202609/vla/`.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <jpeglib.h>

#ifdef USE_RGA
#include "im2d.h"
#include "rga.h"
#endif

namespace {

constexpr uint32_t kMagicReq = 0x564C4131u;   // 'VLA1'
constexpr uint32_t kMagicResp = 0x564C4132u;  // 'VLA2'
constexpr int kTargetW = 512;
constexpr int kTargetH = 512;
constexpr int kActionDim = 6;

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool recv_exact(int fd, void* dst, size_t n) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t got = 0;
  while (got < n) {
    ssize_t r = ::recv(fd, p + got, n - got, 0);
    if (r <= 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

bool send_exact(int fd, const void* src, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
    if (w <= 0) return false;
    sent += static_cast<size_t>(w);
  }
  return true;
}

// Read VmRSS and VmHWM (MB) from /proc/self/status for RK3588 4 GB memory telemetry.
void read_proc_mem_mb(double& rss_mb, double& hwm_mb) {
  rss_mb = 0.0;
  hwm_mb = 0.0;
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      long kb = 0;
      if (std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb) == 1) rss_mb = kb / 1024.0;
    } else if (line.rfind("VmHWM:", 0) == 0) {
      long kb = 0;
      if (std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb) == 1) hwm_mb = kb / 1024.0;
    }
  }
}

// Minimal fast JSON field extractors (avoids third-party JSON dependencies on board).
int parse_json_int(const std::string& json, const char* key, int fallback) {
  std::string needle = std::string("\"") + key + "\":";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return fallback;
  return std::atoi(json.c_str() + pos + needle.size());
}

void parse_json_qpos(const std::string& json, float out[kActionDim]) {
  for (int i = 0; i < kActionDim; ++i) out[i] = 0.0f;
  size_t pos = json.find("\"qpos\":");
  if (pos == std::string::npos) return;
  size_t lb = json.find('[', pos);
  size_t rb = json.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return;
  std::string arr = json.substr(lb + 1, rb - lb - 1);
  const char* p = arr.c_str();
  for (int i = 0; i < kActionDim && *p; ++i) {
    char* end = nullptr;
    out[i] = std::strtof(p, &end);
    if (end == p) break;
    p = end;
    while (*p == ',' || *p == ' ') ++p;
  }
}

// Decode JPEG in-memory with libjpeg-turbo (NEON) into RGB24 buffer.
bool decode_jpeg_rgb(const std::vector<uint8_t>& jpg, std::vector<uint8_t>& out_rgb, int& w, int& h) {
  jpeg_decompress_struct cinfo{};
  jpeg_error_mgr jerr{};
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, jpg.data(), static_cast<unsigned long>(jpg.size()));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    return false;
  }
  cinfo.out_color_space = JCS_RGB;
  cinfo.dct_method = JDCT_IFAST;
  jpeg_start_decompress(&cinfo);
  w = static_cast<int>(cinfo.output_width);
  h = static_cast<int>(cinfo.output_height);
  const int stride = w * 3;
  out_rgb.resize(static_cast<size_t>(h) * stride);
  while (cinfo.output_scanline < cinfo.output_height) {
    uint8_t* row_ptr = out_rgb.data() + static_cast<size_t>(cinfo.output_scanline) * stride;
    jpeg_read_scanlines(&cinfo, &row_ptr, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return true;
}

// Hardware RGA resize/pass to target 512x512 RGB24.
// Note (Pitfall #9): src and dst BOTH use RK_FORMAT_RGB_888 so byte order is preserved without R/B swap.
bool rga_prepare_512(const std::vector<uint8_t>& src_rgb, int src_w, int src_h,
                     std::vector<uint8_t>& dst_rgb, bool force_rga_pass) {
  dst_rgb.resize(static_cast<size_t>(kTargetW) * kTargetH * 3);
#ifdef USE_RGA
  if (force_rga_pass || src_w != kTargetW || src_h != kTargetH) {
    rga_buffer_t src = wrapbuffer_virtualaddr(
        const_cast<uint8_t*>(src_rgb.data()), src_w, src_h, RK_FORMAT_RGB_888);
    rga_buffer_t dst = wrapbuffer_virtualaddr(
        dst_rgb.data(), kTargetW, kTargetH, RK_FORMAT_RGB_888);
    IM_STATUS st = imresize(src, dst);
    if (st == IM_STATUS_SUCCESS || st == IM_STATUS_NOERROR) {
      return true;
    }
    std::fprintf(stderr, "[rga] imresize failed status=%d, falling back to memcpy\n", static_cast<int>(st));
  }
#else
  (void)force_rga_pass;
#endif
  if (src_w == kTargetW && src_h == kTargetH) {
    std::memcpy(dst_rgb.data(), src_rgb.data(), dst_rgb.size());
    return true;
  }
  // Nearest-neighbor CPU fallback when compiled without RGA
  for (int y = 0; y < kTargetH; ++y) {
    int sy = (y * src_h) / kTargetH;
    for (int x = 0; x < kTargetW; ++x) {
      int sx = (x * src_w) / kTargetW;
      const uint8_t* sp = src_rgb.data() + (sy * src_w + sx) * 3;
      uint8_t* dp = dst_rgb.data() + (y * kTargetW + x) * 3;
      dp[0] = sp[0];
      dp[1] = sp[1];
      dp[2] = sp[2];
    }
  }
  return true;
}

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : cap_(cap) {}

  void push(T item) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_not_full_.wait(lk, [&] { return closed_ || q_.size() < cap_; });
    if (closed_) return;
    q_.push(std::move(item));
    cv_not_empty_.notify_one();
  }

  bool pop(T& out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_not_empty_.wait(lk, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop();
    cv_not_full_.notify_one();
    return true;
  }

  void close() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
  }

 private:
  size_t cap_;
  std::mutex mu_;
  std::condition_variable cv_not_empty_;
  std::condition_variable cv_not_full_;
  std::queue<T> q_;
  bool closed_ = false;
};

struct DecodedPacket {
  int obs_step_id = 0;
  int task_id = 0;
  int chunk_size = 50;
  float qpos[kActionDim]{};
  std::vector<uint8_t> top_rgb;
  std::vector<uint8_t> wrist_rgb;
  double decode_rga_ms = 0.0;
  Clock::time_point t_recv;
};

struct OutPacket {
  std::string resp_json;
  std::vector<float> actions;
};

void handle_client(int client_fd, double sim_infer_ms, bool force_rga_pass) {
  int flag = 1;
  ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

  BoundedQueue<DecodedPacket> infer_q(4);
  BoundedQueue<OutPacket> send_q(4);
  std::atomic<bool> alive{true};

  // Thread 2: Inference Thread (Mock in Phase 1; 3-core pinned RKNN + ORT in Phase 3)
  std::thread infer_thread([&]() {
    DecodedPacket pkt;
    while (infer_q.pop(pkt)) {
      auto t0 = Clock::now();
      if (sim_infer_ms > 0.0) {
        std::this_thread::sleep_for(
            std::chrono::microseconds(static_cast<int64_t>(sim_infer_ms * 1000.0)));
      }
      // Phase 1 Mock chunk: gentle hold around current qpos with tiny shoulder_pan sine
      OutPacket out;
      out.actions.resize(static_cast<size_t>(pkt.chunk_size) * kActionDim);
      for (int i = 0; i < pkt.chunk_size; ++i) {
        float t_s = static_cast<float>(i) / 20.0f;
        for (int j = 0; j < kActionDim; ++j) {
          out.actions[i * kActionDim + j] = pkt.qpos[j];
        }
        out.actions[i * kActionDim + 0] += 0.04f * std::sin(2.0f * 3.1415926f * 0.25f * t_s);
      }
      auto t1 = Clock::now();
      double infer_ms = elapsed_ms(t0, t1);
      double total_ms = elapsed_ms(pkt.t_recv, t1);
      double rss_mb = 0.0, hwm_mb = 0.0;
      read_proc_mem_mb(rss_mb, hwm_mb);

      char buf[512];
      std::snprintf(
          buf, sizeof(buf),
          "{\"obs_step_id\":%d,\"chunk_size\":%d,\"action_dim\":%d,"
          "\"decode_rga_ms\":%.3f,\"infer_ms\":%.3f,\"server_total_ms\":%.3f,"
          "\"rss_mb\":%.2f,\"vmhwm_mb\":%.2f,\"mode\":\"%s\"}",
          pkt.obs_step_id, pkt.chunk_size, kActionDim, pkt.decode_rga_ms, infer_ms, total_ms,
          rss_mb, hwm_mb,
#ifdef USE_RGA
          "rk3588_mock_rga"
#else
          "rk3588_mock_cpu"
#endif
      );
      out.resp_json = buf;
      send_q.push(std::move(out));
    }
    send_q.close();
  });

  // Thread 3: Sender Thread
  std::thread send_thread([&]() {
    OutPacket out;
    while (send_q.pop(out)) {
      uint32_t hdr[3] = {
          htonl(kMagicResp),
          htonl(static_cast<uint32_t>(out.resp_json.size())),
          htonl(static_cast<uint32_t>(out.actions.size() * sizeof(float))),
      };
      if (!send_exact(client_fd, hdr, sizeof(hdr)) ||
          !send_exact(client_fd, out.resp_json.data(), out.resp_json.size()) ||
          !send_exact(client_fd, out.actions.data(), out.actions.size() * sizeof(float))) {
        alive.store(false);
        break;
      }
    }
  });

  // Thread 1 (current): Receiver + libjpeg-turbo + RGA Preprocess
  std::vector<uint8_t> top_jpg, wrist_jpg, top_raw, wrist_raw;
  uint64_t req_cnt = 0;
  while (alive.load()) {
    uint32_t hdr[4];
    if (!recv_exact(client_fd, hdr, sizeof(hdr))) break;
    uint32_t magic = ntohl(hdr[0]);
    uint32_t meta_len = ntohl(hdr[1]);
    uint32_t top_len = ntohl(hdr[2]);
    uint32_t wrist_len = ntohl(hdr[3]);
    if (magic != kMagicReq || meta_len > (1u << 20) || top_len > (8u << 20) ||
        wrist_len > (8u << 20)) {
      std::fprintf(stderr, "[policy_server] Invalid header magic=0x%08x\n", magic);
      break;
    }

    auto t_recv = Clock::now();
    std::string meta_str(meta_len, '\0');
    top_jpg.resize(top_len);
    wrist_jpg.resize(wrist_len);
    if (!recv_exact(client_fd, &meta_str[0], meta_len) ||
        !recv_exact(client_fd, top_jpg.data(), top_len) ||
        !recv_exact(client_fd, wrist_jpg.data(), wrist_len)) {
      break;
    }

    auto t_dec0 = Clock::now();
    int tw = 0, th = 0, ww = 0, wh = 0;
    DecodedPacket pkt;
    pkt.t_recv = t_recv;
    pkt.obs_step_id = parse_json_int(meta_str, "obs_step_id", 0);
    pkt.task_id = parse_json_int(meta_str, "task_id", 0);
    pkt.chunk_size = parse_json_int(meta_str, "chunk_size", 50);
    parse_json_qpos(meta_str, pkt.qpos);

    if (!decode_jpeg_rgb(top_jpg, top_raw, tw, th) ||
        !decode_jpeg_rgb(wrist_jpg, wrist_raw, ww, wh)) {
      std::fprintf(stderr, "[policy_server] JPEG decode failed\n");
      break;
    }
    rga_prepare_512(top_raw, tw, th, pkt.top_rgb, force_rga_pass);
    rga_prepare_512(wrist_raw, ww, wh, pkt.wrist_rgb, force_rga_pass);
    auto t_dec1 = Clock::now();
    pkt.decode_rga_ms = elapsed_ms(t_dec0, t_dec1);

    if (++req_cnt % 10 == 1) {
      std::printf("[policy_server] req#%llu step=%d jpg=(%u+%u B) dec+rga=%.2f ms\n",
                  static_cast<unsigned long long>(req_cnt), pkt.obs_step_id, top_len, wrist_len,
                  pkt.decode_rga_ms);
      std::fflush(stdout);
    }
    infer_q.push(std::move(pkt));
  }

  infer_q.close();
  infer_thread.join();
  send_thread.join();
}

}  // namespace

int main(int argc, char** argv) {
  int port = 5555;
  double sim_infer_ms = 0.0;
  bool force_rga_pass = true;  // exercise RGA hardware pass even on 512x512 inputs

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
      port = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--sim-infer-ms") == 0 && i + 1 < argc) {
      sim_infer_ms = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "--no-force-rga") == 0) {
      force_rga_pass = false;
    }
  }

  int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (srv_fd < 0) {
    std::perror("socket");
    return 1;
  }
  int reuse = 1;
  ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("bind");
    ::close(srv_fd);
    return 1;
  }
  if (::listen(srv_fd, 4) < 0) {
    std::perror("listen");
    ::close(srv_fd);
    return 1;
  }

  std::printf("[proto] policy_server port=%d sim_infer_ms=%.1f rga=%s force_rga=%d\n", port,
              sim_infer_ms,
#ifdef USE_RGA
              "ON"
#else
              "OFF"
#endif
              ,
              force_rga_pass ? 1 : 0);
  std::fflush(stdout);

  while (true) {
    sockaddr_in cli{};
    socklen_t cli_len = sizeof(cli);
    int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &cli_len);
    if (cfd < 0) continue;
    char ip[64]{};
    ::inet_ntop(AF_INET, &cli.sin_addr, ip, sizeof(ip));
    std::printf("[policy_server] Client connected from %s:%d\n", ip, ntohs(cli.sin_port));
    std::fflush(stdout);
    handle_client(cfd, sim_infer_ms, force_rga_pass);
    ::close(cfd);
    std::printf("[policy_server] Client disconnected\n");
    std::fflush(stdout);
  }
  ::close(srv_fd);
  return 0;
}
