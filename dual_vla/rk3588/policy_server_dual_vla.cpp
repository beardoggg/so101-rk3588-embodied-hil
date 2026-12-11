// DualVLA-Edge RK3588 C++17 Dual-Core NPU Policy Server (POSIX TCP + libjpeg-turbo + RGA + RKNN 2.5)
//
// Architecture (strictly obeying RK3588 4 GB RAM / swap=0 & single-core pinning redlines):
//   - NPU Core 0 (RKNN_NPU_CORE_0): `yoloe_11s_savpe3_512_int8_rk3588.rknn` (split 4-output head)
//   - NPU Core 1 (RKNN_NPU_CORE_1): `act_vprompt_phase2_{fp16|int8}_rk3588.rknn` (4-ch top + 3-ch wrist + 8D state)
//   - Hardware RGA (`imresize`, RK_FORMAT_RGB_888): resizes ONLY 3-channel RGB (512 -> 256);
//     CPU normalizes RGB and concatenates 4th-channel binary Mask (zero RGA 4-ch stride bugs).
//   - Supports BOTH `--controller=act` (Core 0 YOLOE + Core 1/2 ACT) and `--controller=geo_ik`
//     (`skip_act=true`: Core 0 YOLOE + native on-board C++17 5-DoF Geo-IK trajectory planning, 0 Core 1/2 cost).
//   - Built-in `--bench_only` + `--verify_bin` silicon audit for Core 0/1 latency, 4-part memory ledger,
//     and exact RK3588 NPU vs PyTorch FP32 radian parity verification.
//
// Cross-compile in WSL via `dual_vla/rk3588/build_dual_vla.sh`.
// Deploy ONLY to `quark@192.168.66.2:~/learn202609/vla/dual_vla/` with `LD_LIBRARY_PATH=~/learn202609/vla/lib`.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <jpeglib.h>
#include "rknn_api.h"
#include "geo_ik_rk3588.hpp"

#ifdef USE_RGA
#include "im2d.h"
#include "rga.h"
#endif

namespace {

constexpr uint32_t kMagicReq = 0x564C4131u;   // 'VLA1'
constexpr uint32_t kMagicResp = 0x564C4132u;  // 'VLA2'
constexpr int kYoloeSz = 512;
constexpr int kActSz = 256;
constexpr int kProtoSz = 128;
constexpr int kNumAnchors = 5376;
constexpr int kNumClasses = 6;
constexpr int kNumMaskCoeffs = 32;
constexpr int kChunkSize = 40;
constexpr int kActionDim = 6;

const char* kClassNames[kNumClasses] = {
    "red cube", "green cube", "yellow cube",
    "blue bowl", "white plate", "cardboard box",
};

constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};

// Locked Phase 2 norm_stats.json (can also be overridden via --norm_stats <json>)
struct NormStats {
  float state_mean[6] = {
      -0.073576346f, -0.315398753f, 0.331887990f,
      1.427225232f, -1.611136436f, 0.523625195f,
  };
  float state_std[6] = {
      0.683937669f, 0.383495152f, 0.367767036f,
      0.159912050f, 0.431258827f, 0.242710531f,
  };
  float action_mean[6] = {
      -0.073678687f, -0.312264234f, 0.330177456f,
      1.426917553f, -1.611162901f, 0.461885661f,
  };
  float action_std[6] = {
      0.686180294f, 0.379480153f, 0.368005633f,
      0.160089657f, 0.431362122f, 0.303364456f,
  };
};

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline float fast_sigmoid(float x) {
  if (x > 20.0f) return 1.0f;
  if (x < -20.0f) return 0.0f;
  return 1.0f / (1.0f + std::exp(-x));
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

void read_proc_mem_mb(double& rss_mb, double& hwm_mb) {
  rss_mb = 0.0;
  hwm_mb = 0.0;
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    long kb = 0;
    if (line.rfind("VmRSS:", 0) == 0 && std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb) == 1) {
      rss_mb = kb / 1024.0;
    } else if (line.rfind("VmHWM:", 0) == 0 && std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb) == 1) {
      hwm_mb = kb / 1024.0;
    }
  }
}

// ---------- Minimal Zero-Dependency JSON Helpers ----------
int json_get_int(const std::string& j, const char* key, int def_val) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = j.find(needle);
  if (pos == std::string::npos) return def_val;
  pos = j.find(':', pos + needle.size());
  if (pos == std::string::npos) return def_val;
  return std::atoi(j.c_str() + pos + 1);
}

bool json_get_bool(const std::string& j, const char* key, bool def_val) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = j.find(needle);
  if (pos == std::string::npos) return def_val;
  pos = j.find(':', pos + needle.size());
  if (pos == std::string::npos) return def_val;
  size_t s = j.find_first_not_of(" \t\r\n", pos + 1);
  if (s == std::string::npos) return def_val;
  if (j.compare(s, 4, "true") == 0) return true;
  if (j.compare(s, 5, "false") == 0) return false;
  return def_val;
}

std::string json_get_str(const std::string& j, const char* key, const std::string& def_val) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = j.find(needle);
  if (pos == std::string::npos) return def_val;
  pos = j.find(':', pos + needle.size());
  if (pos == std::string::npos) return def_val;
  size_t q1 = j.find('"', pos + 1);
  if (q1 == std::string::npos) return def_val;
  size_t q2 = j.find('"', q1 + 1);
  if (q2 == std::string::npos) return def_val;
  return j.substr(q1 + 1, q2 - q1 - 1);
}

bool json_get_float_array(const std::string& j, const char* key, float* out, int n) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = j.find(needle);
  if (pos == std::string::npos) return false;
  size_t lb = j.find('[', pos + needle.size());
  size_t rb = j.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return false;
  std::string arr = j.substr(lb + 1, rb - lb - 1);
  const char* p = arr.c_str();
  for (int i = 0; i < n && *p; ++i) {
    char* end = nullptr;
    out[i] = std::strtof(p, &end);
    if (end == p) return false;
    p = end;
    while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
  }
  return true;
}

bool load_norm_stats_file(const std::string& path, NormStats& ns) {
  std::ifstream f(path);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  bool ok = true;
  ok &= json_get_float_array(s, "state_mean_6d", ns.state_mean, 6);
  ok &= json_get_float_array(s, "state_std_6d", ns.state_std, 6);
  ok &= json_get_float_array(s, "action_mean_6d", ns.action_mean, 6);
  ok &= json_get_float_array(s, "action_std_6d", ns.action_std, 6);
  return ok;
}

// ---------- Base64 + Stored-Zlib (Zero libz dep, 100% Python zlib.decompress compatible!) ----------
std::string base64_encode(const uint8_t* data, size_t len) {
  static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
    if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back((i + 1 < len) ? tbl[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < len) ? tbl[v & 63] : '=');
  }
  return out;
}

std::string pack_mask_256_zlib_b64(const std::vector<uint8_t>& mask_256) {
  // Pack 256*256 bits -> 8192 bytes (MSB first, matching numpy.packbits)
  constexpr size_t kRawLen = (kActSz * kActSz) / 8;  // 8192
  std::vector<uint8_t> packed(kRawLen, 0);
  for (size_t i = 0; i < kRawLen; ++i) {
    uint8_t b = 0;
    const uint8_t* p = mask_256.data() + i * 8;
    for (int k = 0; k < 8; ++k) {
      if (p[k]) b |= static_cast<uint8_t>(1u << (7 - k));
    }
    packed[i] = b;
  }
  // Wrap in valid RFC-1950 zlib stream with single stored DEFLATE block (LEN=8192 < 65535)
  std::vector<uint8_t> zbuf;
  zbuf.reserve(kRawLen + 11);
  zbuf.push_back(0x78);  // CMF: deflate, 32K window
  zbuf.push_back(0x01);  // FLG: no dict, check bits valid (0x7801 % 31 == 0)
  zbuf.push_back(0x01);  // BFINAL=1, BTYPE=00 (stored)
  uint16_t len16 = static_cast<uint16_t>(kRawLen);
  uint16_t nlen16 = static_cast<uint16_t>(~len16);
  zbuf.push_back(static_cast<uint8_t>(len16 & 0xFF));
  zbuf.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFF));
  zbuf.push_back(static_cast<uint8_t>(nlen16 & 0xFF));
  zbuf.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFF));
  zbuf.insert(zbuf.end(), packed.begin(), packed.end());
  // Adler-32 checksum (big-endian)
  uint32_t s1 = 1, s2 = 0;
  for (uint8_t v : packed) {
    s1 = (s1 + v) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  uint32_t adler = (s2 << 16) | s1;
  zbuf.push_back(static_cast<uint8_t>((adler >> 24) & 0xFF));
  zbuf.push_back(static_cast<uint8_t>((adler >> 16) & 0xFF));
  zbuf.push_back(static_cast<uint8_t>((adler >> 8) & 0xFF));
  zbuf.push_back(static_cast<uint8_t>(adler & 0xFF));
  return base64_encode(zbuf.data(), zbuf.size());
}

// ---------- libjpeg-turbo + Hardware RGA 3-Channel RGB Resize ----------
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

bool rga_resize_rgb(const uint8_t* src_rgb, int src_w, int src_h,
                    std::vector<uint8_t>& dst_rgb, int dst_w, int dst_h) {
  dst_rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3);
  if (src_w == dst_w && src_h == dst_h) {
    std::memcpy(dst_rgb.data(), src_rgb, dst_rgb.size());
    return true;
  }
#ifdef USE_RGA
  rga_buffer_t src = wrapbuffer_virtualaddr(const_cast<uint8_t*>(src_rgb), src_w, src_h, RK_FORMAT_RGB_888);
  rga_buffer_t dst = wrapbuffer_virtualaddr(dst_rgb.data(), dst_w, dst_h, RK_FORMAT_RGB_888);
  IM_STATUS st = imresize(src, dst);
  if (st == IM_STATUS_SUCCESS || st == IM_STATUS_NOERROR) return true;
#endif
  // Fast 2x2 box-filter fallback for 512 -> 256 (exact match with cv2.INTER_AREA!)
  if (src_w == dst_w * 2 && src_h == dst_h * 2) {
    for (int y = 0; y < dst_h; ++y) {
      const uint8_t* r0 = src_rgb + (2 * y) * src_w * 3;
      const uint8_t* r1 = src_rgb + (2 * y + 1) * src_w * 3;
      uint8_t* dp = dst_rgb.data() + y * dst_w * 3;
      for (int x = 0; x < dst_w; ++x) {
        int i0 = 6 * x;
        int i1 = 6 * x + 3;
        dp[3 * x + 0] = static_cast<uint8_t>((r0[i0 + 0] + r0[i1 + 0] + r1[i0 + 0] + r1[i1 + 0] + 2) >> 2);
        dp[3 * x + 1] = static_cast<uint8_t>((r0[i0 + 1] + r0[i1 + 1] + r1[i0 + 1] + r1[i1 + 1] + 2) >> 2);
        dp[3 * x + 2] = static_cast<uint8_t>((r0[i0 + 2] + r0[i1 + 2] + r1[i0 + 2] + r1[i1 + 2] + 2) >> 2);
      }
    }
    return true;
  }
  for (int y = 0; y < dst_h; ++y) {
    int sy = (y * src_h) / dst_h;
    for (int x = 0; x < dst_w; ++x) {
      int sx = (x * src_w) / dst_w;
      const uint8_t* sp = src_rgb + (sy * src_w + sx) * 3;
      uint8_t* dp = dst_rgb.data() + (y * dst_w + x) * 3;
      dp[0] = sp[0];
      dp[1] = sp[1];
      dp[2] = sp[2];
    }
  }
  return true;
}

// ---------- Exact 2D Rotating Calipers minAreaRect (zero OpenCV dependency!) ----------
struct Pt2 {
  float x, y;
};

float compute_min_area_rect_angle_deg(const std::vector<uint8_t>& mask_256) {
  // Collect boundary pixels on 256x256 mask
  std::vector<Pt2> pts;
  pts.reserve(512);
  for (int y = 1; y < kActSz - 1; ++y) {
    const uint8_t* row = mask_256.data() + y * kActSz;
    const uint8_t* up = row - kActSz;
    const uint8_t* dn = row + kActSz;
    for (int x = 1; x < kActSz - 1; ++x) {
      if (row[x] && (!row[x - 1] || !row[x + 1] || !up[x] || !dn[x])) {
        pts.push_back({static_cast<float>(x), static_cast<float>(y)});
      }
    }
  }
  if (pts.size() < 4) return 0.0f;

  // Andrew's monotone chain convex hull
  std::sort(pts.begin(), pts.end(), [](const Pt2& a, const Pt2& b) {
    return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
  });
  auto cross = [](const Pt2& o, const Pt2& a, const Pt2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  };
  std::vector<Pt2> hull;
  hull.reserve(pts.size());
  for (const auto& p : pts) {
    while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0.0f) hull.pop_back();
    hull.push_back(p);
  }
  size_t lower = hull.size() + 1;
  for (int i = static_cast<int>(pts.size()) - 2; i >= 0; --i) {
    while (hull.size() >= lower && cross(hull[hull.size() - 2], hull.back(), pts[i]) <= 0.0f) hull.pop_back();
    hull.push_back(pts[i]);
  }
  if (hull.size() > 1) hull.pop_back();
  if (hull.size() < 3) return 0.0f;

  // Test each hull edge orientation to find minimum-area enclosing rectangle
  float best_area = std::numeric_limits<float>::max();
  float best_ang = 0.0f;
  size_t m = hull.size();
  for (size_t i = 0; i < m; ++i) {
    Pt2 p0 = hull[i];
    Pt2 p1 = hull[(i + 1) % m];
    float dx = p1.x - p0.x;
    float dy = p1.y - p0.y;
    float len = std::hypot(dx, dy);
    if (len < 1e-4f) continue;
    float ux = dx / len, uy = dy / len;
    float vx = -uy, vy = ux;
    float min_u = 1e9f, max_u = -1e9f, min_v = 1e9f, max_v = -1e9f;
    for (const auto& q : hull) {
      float pu = q.x * ux + q.y * uy;
      float pv = q.x * vx + q.y * vy;
      if (pu < min_u) min_u = pu;
      if (pu > max_u) max_u = pu;
      if (pv < min_v) min_v = pv;
      if (pv > max_v) max_v = pv;
    }
    float area = (max_u - min_u) * (max_v - min_v);
    if (area < best_area) {
      best_area = area;
      float ang = std::atan2(uy, ux) * (180.0f / 3.1415926535f);
      // Normalize to [0, 90) matching OpenCV 4 minAreaRect 4-fold cube symmetry
      while (ang < 0.0f) ang += 90.0f;
      while (ang >= 90.0f) ang -= 90.0f;
      best_ang = ang;
    }
  }
  return best_ang;
}

// ---------- RKNN Context Wrapper (Single-Core Pinned) ----------
struct RknnContextWrap {
  std::string name;
  rknn_context ctx = 0;
  rknn_input_output_num io_num{};
  std::vector<rknn_tensor_attr> in_attrs;
  std::vector<rknn_tensor_attr> out_attrs;
  rknn_mem_size mem_size{};

  bool load(const std::string& label, const std::string& path, rknn_core_mask core) {
    name = label;
    int ret = rknn_init(&ctx, const_cast<char*>(path.c_str()), 0, 0, nullptr);
    if (ret < 0) {
      std::fprintf(stderr, "[ERROR] rknn_init(%s) failed ret=%d\n", path.c_str(), ret);
      return false;
    }
    ret = rknn_set_core_mask(ctx, core);
    if (ret < 0) {
      std::fprintf(stderr, "[WARN] rknn_set_core_mask(%s, %d) ret=%d\n", label.c_str(), static_cast<int>(core), ret);
    }
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &mem_size, sizeof(mem_size));

    in_attrs.resize(io_num.n_input);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
      in_attrs[i].index = i;
      rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(rknn_tensor_attr));
    }
    out_attrs.resize(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      out_attrs[i].index = i;
      rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr));
    }
    std::printf(
        "[RKNN] %-16s core=%d in=%u out=%u weight=%.2fMB internal=%.2fMB dma=%.2fMB\n",
        name.c_str(), static_cast<int>(core), io_num.n_input, io_num.n_output,
        mem_size.total_weight_size / 1048576.0, mem_size.total_internal_size / 1048576.0,
        mem_size.total_dma_allocated_size / 1048576.0);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
      std::printf("       in[%u] %-18s fmt=%d type=%d dims=(%u,%u,%u,%u) elems=%u\n",
                  i, in_attrs[i].name, static_cast<int>(in_attrs[i].fmt), static_cast<int>(in_attrs[i].type),
                  in_attrs[i].dims[0], in_attrs[i].dims[1], in_attrs[i].dims[2], in_attrs[i].dims[3],
                  in_attrs[i].n_elems);
    }
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      std::printf("       out[%u] %-24s type=%d dims=(%u,%u,%u,%u) elems=%u\n",
                  i, out_attrs[i].name, static_cast<int>(out_attrs[i].type),
                  out_attrs[i].dims[0], out_attrs[i].dims[1], out_attrs[i].dims[2], out_attrs[i].dims[3],
                  out_attrs[i].n_elems);
    }
    std::fflush(stdout);
    return true;
  }

  ~RknnContextWrap() {
    if (ctx) rknn_destroy(ctx);
  }
};

// ---------- System 2B: C++ Port of `YoloeSavpeTracker` on NPU Core 0 ----------
struct DetItem {
  int cls_id;
  float conf;
  float x1, y1, x2, y2;
  std::vector<uint8_t> mask_256;
  int px_256 = 0;
};

struct YoloeResult {
  std::vector<uint8_t> mask_256;
  std::string source = "empty";
  float conf = 0.0f;
  float bbox[4] = {0, 0, 0, 0};
  int mask_px = 0;
  float centroid_uv[2] = {0, 0};
  float rect_angle_deg = 0.0f;
  std::string support_container = "table";
  double yoloe_ms = 0.0;
};

class YoloeCore0Tracker {
 public:
  explicit YoloeCore0Tracker(RknnContextWrap& mod) : mod_(mod) {
    last_mask_.assign(kActSz * kActSz, 0);
  }

  void reset_cache() {
    active_key_.clear();
    has_last_ = false;
    last_px_ = 0;
    last_conf_ = 0.0f;
    last_step_ = -1000000;
    std::fill(last_mask_.begin(), last_mask_.end(), 0);
  }

  static int label_to_class_id(const std::string& lbl) {
    for (int i = 0; i < kNumClasses; ++i) {
      if (lbl == kClassNames[i]) return i;
    }
    return -1;
  }

  // Runs RKNN Core 0 inference and decodes ALL detections above `conf_min` (with per-class NMS)
  bool run_npu_and_decode(const std::vector<uint8_t>& top_rgb_512, float conf_min,
                          std::vector<DetItem>& out_dets, double& npu_ms) {
    auto t0 = Clock::now();
    rknn_input in{};
    in.index = 0;
    in.buf = const_cast<uint8_t*>(top_rgb_512.data());
    in.size = static_cast<uint32_t>(top_rgb_512.size());
    in.type = RKNN_TENSOR_UINT8;
    in.fmt = RKNN_TENSOR_NHWC;
    in.pass_through = 0;
    if (rknn_inputs_set(mod_.ctx, 1, &in) < 0) return false;
    if (rknn_run(mod_.ctx, nullptr) < 0) return false;

    rknn_output outs[4]{};
    for (int i = 0; i < 4; ++i) {
      outs[i].index = i;
      outs[i].want_float = 1;
    }
    if (rknn_outputs_get(mod_.ctx, 4, outs, nullptr) < 0) return false;

    const float* boxes = static_cast<const float*>(outs[0].buf);        // [4, 5376]
    const float* scores = static_cast<const float*>(outs[1].buf);       // [6, 5376]
    const float* mcoeffs = static_cast<const float*>(outs[2].buf);      // [32, 5376]
    const float* protos = static_cast<const float*>(outs[3].buf);       // [32, 128, 128]

    struct RawCand {
      int anchor;
      int cls_id;
      float conf;
      float x1, y1, x2, y2;
    };
    std::vector<RawCand> per_cls[kNumClasses];
    for (int a = 0; a < kNumAnchors; ++a) {
      int best_c = -1;
      float best_s = conf_min;
      for (int c = 0; c < kNumClasses; ++c) {
        float s = scores[c * kNumAnchors + a];
        if (s >= best_s) {
          best_s = s;
          best_c = c;
        }
      }
      if (best_c < 0) continue;
      float cx = boxes[0 * kNumAnchors + a];
      float cy = boxes[1 * kNumAnchors + a];
      float bw = boxes[2 * kNumAnchors + a];
      float bh = boxes[3 * kNumAnchors + a];
      float x1 = std::max(0.0f, std::min(511.0f, cx - 0.5f * bw));
      float y1 = std::max(0.0f, std::min(511.0f, cy - 0.5f * bh));
      float x2 = std::max(0.0f, std::min(511.0f, cx + 0.5f * bw));
      float y2 = std::max(0.0f, std::min(511.0f, cy + 0.5f * bh));
      per_cls[best_c].push_back({a, best_c, best_s, x1, y1, x2, y2});
    }

    out_dets.clear();
    constexpr int kProtoPixels = kProtoSz * kProtoSz;
    for (int c = 0; c < kNumClasses; ++c) {
      auto& vec = per_cls[c];
      if (vec.empty()) continue;
      std::sort(vec.begin(), vec.end(), [](const RawCand& a, const RawCand& b) { return a.conf > b.conf; });
      std::vector<bool> suppressed(vec.size(), false);
      int kept_cnt = 0;
      for (size_t i = 0; i < vec.size() && kept_cnt < 4; ++i) {
        if (suppressed[i]) continue;
        const auto& ci = vec[i];
        float area_i = std::max(0.0f, ci.x2 - ci.x1) * std::max(0.0f, ci.y2 - ci.y1);
        for (size_t j = i + 1; j < vec.size(); ++j) {
          if (suppressed[j]) continue;
          const auto& cj = vec[j];
          float ix1 = std::max(ci.x1, cj.x1), iy1 = std::max(ci.y1, cj.y1);
          float ix2 = std::min(ci.x2, cj.x2), iy2 = std::min(ci.y2, cj.y2);
          float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
          float area_j = std::max(0.0f, cj.x2 - cj.x1) * std::max(0.0f, cj.y2 - cj.y1);
          if (inter / std::max(area_i + area_j - inter, 1e-6f) > 0.45f) suppressed[j] = true;
        }
        // Reconstruct 128x128 mask inside bounding box and upsample 2x to 256x256
        float coeff[kNumMaskCoeffs];
        for (int k = 0; k < kNumMaskCoeffs; ++k) coeff[k] = mcoeffs[k * kNumAnchors + ci.anchor];

        int bx1 = std::max(0, static_cast<int>(std::floor(ci.x1 * 0.25f)));
        int by1 = std::max(0, static_cast<int>(std::floor(ci.y1 * 0.25f)));
        int bx2 = std::min(kProtoSz - 1, static_cast<int>(std::ceil(ci.x2 * 0.25f)));
        int by2 = std::min(kProtoSz - 1, static_cast<int>(std::ceil(ci.y2 * 0.25f)));

        DetItem item;
        item.cls_id = ci.cls_id;
        item.conf = ci.conf;
        item.x1 = ci.x1;
        item.y1 = ci.y1;
        item.x2 = ci.x2;
        item.y2 = ci.y2;
        item.mask_256.assign(kActSz * kActSz, 0);
        int px = 0;
        for (int py = by1; py <= by2; ++py) {
          int row_off = py * kProtoSz;
          for (int p_x = bx1; p_x <= bx2; ++p_x) {
            float acc = 0.0f;
            int idx = row_off + p_x;
            for (int k = 0; k < kNumMaskCoeffs; ++k) {
              acc += coeff[k] * protos[k * kProtoPixels + idx];
            }
            if (acc > 0.0f) {  // sigmoid(acc) > 0.5 <=> acc > 0.0!
              int y256 = py * 2;
              int x256 = p_x * 2;
              item.mask_256[(y256 + 0) * kActSz + (x256 + 0)] = 1;
              item.mask_256[(y256 + 0) * kActSz + (x256 + 1)] = 1;
              item.mask_256[(y256 + 1) * kActSz + (x256 + 0)] = 1;
              item.mask_256[(y256 + 1) * kActSz + (x256 + 1)] = 1;
              px += 4;
            }
          }
        }
        item.px_256 = px;
        out_dets.push_back(std::move(item));
        ++kept_cnt;
      }
    }

    rknn_outputs_release(mod_.ctx, 4, outs);
    npu_ms = elapsed_ms(t0, Clock::now());
    return true;
  }

  YoloeResult segment_target(const std::vector<uint8_t>& top_rgb_512,
                             const std::string& target_label,
                             const std::string& skill_op,
                             int step_in_skill,
                             bool force_reset,
                             bool enforce_ik_reach = false) {
    std::string key = skill_op + "|" + target_label;
    if (force_reset || key != active_key_) {
      reset_cache();
      active_key_ = key;
    }

    YoloeResult out;
    out.mask_256.assign(kActSz * kActSz, 0);

    // Special case: `place(table)` — pick open wooden tabletop spot ONCE at skill start & lock it
    if (target_label == "table") {
      if (has_last_) {
        out.mask_256 = last_mask_;
        out.source = "table_spot";
        out.conf = 1.0f;
        std::memcpy(out.bbox, last_bbox_, sizeof(last_bbox_));
        out.mask_px = last_px_;
        out.yoloe_ms = 0.0;
        fill_geometry(out, nullptr, target_label);
        return out;
      }
      std::vector<DetItem> dets;
      run_npu_and_decode(top_rgb_512, 0.06f, dets, out.yoloe_ms);
      select_open_table_spot(top_rgb_512, dets, out.mask_256, out.bbox, out.mask_px, enforce_ik_reach);
      last_mask_ = out.mask_256;
      std::memcpy(last_bbox_, out.bbox, sizeof(last_bbox_));
      last_px_ = out.mask_px;
      last_conf_ = 1.0f;
      last_step_ = step_in_skill;
      has_last_ = true;
      out.source = "table_spot";
      out.conf = 1.0f;
      fill_geometry(out, nullptr, target_label);
      return out;
    }

    int target_cid = label_to_class_id(target_label);
    float run_conf = (!has_last_) ? 0.06f : 0.16f;
    float min_target_conf = (skill_op == "place" && !has_last_) ? 0.06f : 0.16f;
    std::vector<DetItem> dets;
    run_npu_and_decode(top_rgb_512, run_conf, dets, out.yoloe_ms);

    const DetItem* best = nullptr;
    for (const auto& d : dets) {
      if (d.cls_id != target_cid) continue;
      if (d.conf < min_target_conf) continue;
      if (!passes_roi_and_area(d)) continue;
      if (!passes_color_sanity(d, top_rgb_512)) continue;
      if (d.px_256 < 60) continue;
      if (!best || d.conf > best->conf) best = &d;
    }

    if (best) {
      bool use_fresh = true;
      if (skill_op == "place" && has_last_ && best->px_256 < static_cast<int>(0.55f * last_px_) &&
          (step_in_skill - last_step_) <= 60) {
        use_fresh = false;
      }
      if (use_fresh) {
        last_mask_ = best->mask_256;
        last_bbox_[0] = best->x1;
        last_bbox_[1] = best->y1;
        last_bbox_[2] = best->x2;
        last_bbox_[3] = best->y2;
        last_px_ = best->px_256;
        last_conf_ = best->conf;
        last_step_ = step_in_skill;
        has_last_ = true;
        out.mask_256 = best->mask_256;
        out.source = "yoloe";
        out.conf = best->conf;
        std::memcpy(out.bbox, last_bbox_, sizeof(last_bbox_));
        out.mask_px = best->px_256;
        fill_geometry(out, &dets, target_label);
        return out;
      }
    }

    int ttl = (skill_op == "place") ? 60 : 35;
    if (has_last_ && (step_in_skill - last_step_) <= ttl) {
      out.mask_256 = last_mask_;
      out.source = "hold_ttl";
      out.conf = last_conf_;
      std::memcpy(out.bbox, last_bbox_, sizeof(last_bbox_));
      out.mask_px = last_px_;
      fill_geometry(out, &dets, target_label);
      return out;
    }
    return out;
  }

 private:
  static bool passes_roi_and_area(const DetItem& d) {
    int area_512 = d.px_256 * 4;
    if (d.cls_id <= 2) {
      if (area_512 < 240 || area_512 > 6500) return false;
    } else {
      if (area_512 < 2200 || area_512 > 40000) return false;
    }
    double sx = 0.0, sy = 0.0;
    int cnt = 0;
    for (int y = 0; y < kActSz; ++y) {
      const uint8_t* row = d.mask_256.data() + y * kActSz;
      for (int x = 0; x < kActSz; ++x) {
        if (row[x]) {
          sx += x;
          sy += y;
          ++cnt;
        }
      }
    }
    if (cnt == 0) return false;
    double cx512 = (sx / cnt) * 2.0;
    double cy512 = (sy / cnt) * 2.0;
    return (cx512 >= 8.0 && cx512 <= 504.0 && cy512 >= 105.0 && cy512 <= 485.0);
  }

  static bool passes_color_sanity(const DetItem& d, const std::vector<uint8_t>& rgb512) {
    double sr = 0, sg = 0, sb = 0;
    int cnt = 0, blue_ok = 0, white_ok = 0;
    for (int y = 0; y < kActSz; ++y) {
      const uint8_t* mrow = d.mask_256.data() + y * kActSz;
      const uint8_t* rrow = rgb512.data() + (y * 2) * kYoloeSz * 3;
      for (int x = 0; x < kActSz; ++x) {
        if (!mrow[x]) continue;
        const uint8_t* p = rrow + (x * 2) * 3;
        int r = p[0], g = p[1], b = p[2];
        sr += r;
        sg += g;
        sb += b;
        if (b - r >= 15) ++blue_ok;
        int mn = std::min(r, std::min(g, b));
        int mx = std::max(r, std::max(g, b));
        if (mn >= 125 && (mx - mn) <= 38) ++white_ok;
        ++cnt;
      }
    }
    if (cnt < 20) return true;
    double r = sr / cnt, g = sg / cnt, b = sb / cnt;
    if (d.cls_id == 0) return (r - g) >= 18.0 && (r - b) >= 18.0;                                 // red cube
    if (d.cls_id == 1) return (g - r) >= 12.0 && (g - b) >= 10.0;                                 // green cube
    if (d.cls_id == 2) return (r - b) >= 28.0 && (g - b) >= 22.0 && std::fabs(r - g) <= 65.0;     // yellow cube
    if (d.cls_id == 3) return (static_cast<double>(blue_ok) / cnt) >= 0.25;                       // blue bowl
    if (d.cls_id == 4) return (static_cast<double>(white_ok) / cnt) >= 0.25;                      // white plate
    return true;
  }

  static void fill_geometry(YoloeResult& out, const std::vector<DetItem>* dets, const std::string& target_label) {
    double sx = 0, sy = 0;
    int cnt = 0;
    for (int y = 0; y < kActSz; ++y) {
      const uint8_t* row = out.mask_256.data() + y * kActSz;
      for (int x = 0; x < kActSz; ++x) {
        if (row[x]) {
          sx += x;
          sy += y;
          ++cnt;
        }
      }
    }
    if (cnt == 0) return;
    float cx256 = static_cast<float>(sx / cnt);
    float cy256 = static_cast<float>(sy / cnt);
    out.centroid_uv[0] = cx256 * 2.0f;
    out.centroid_uv[1] = cy256 * 2.0f;
    out.rect_angle_deg = compute_min_area_rect_angle_deg(out.mask_256);

    // Pure-YOLOE support container detection for cubes (cls_id 0..2)
    int tcid = label_to_class_id(target_label);
    if (tcid >= 0 && tcid <= 2 && dets != nullptr) {
      float cx512 = out.centroid_uv[0], cy512 = out.centroid_uv[1];
      float best_ov = 0.0f;
      for (const auto& d : *dets) {
        if (d.cls_id < 3) continue;  // containers only
        float pad = (d.cls_id == 5) ? 14.0f : 6.0f;
        if (cx512 < d.x1 - pad || cx512 > d.x2 + pad || cy512 < d.y1 - pad || cy512 > d.y2 + pad) continue;
        // Dilated-7px overlap on 256x256
        int inter = 0;
        for (int y = 0; y < kActSz; ++y) {
          const uint8_t* mrow = out.mask_256.data() + y * kActSz;
          for (int x = 0; x < kActSz; ++x) {
            if (!mrow[x]) continue;
            bool hit = false;
            int y0 = std::max(0, y - 7), y1 = std::min(kActSz - 1, y + 7);
            int x0 = std::max(0, x - 7), x1 = std::min(kActSz - 1, x + 7);
            for (int yy = y0; yy <= y1 && !hit; yy += 2) {
              const uint8_t* crow = d.mask_256.data() + yy * kActSz;
              for (int xx = x0; xx <= x1; xx += 2) {
                if (crow[xx]) {
                  hit = true;
                  break;
                }
              }
            }
            if (hit) ++inter;
          }
        }
        float ov = static_cast<float>(inter) / static_cast<float>(cnt);
        if (ov >= 0.45f && ov > best_ov) {
          best_ov = ov;
          out.support_container = kClassNames[d.cls_id];
        }
      }
    }
  }

  static void select_open_table_spot(const std::vector<uint8_t>& rgb512,
                                     const std::vector<DetItem>& dets,
                                     std::vector<uint8_t>& mask_256,
                                     float bbox[4],
                                     int& out_px,
                                     bool enforce_ik_reach = false) {
    // 256x256 reachable tabletop free map matching yoloe_wrapper._select_open_table_spot
    std::vector<uint8_t> occ(kActSz * kActSz, 0);
    for (int y = 0; y < kActSz; ++y) {
      const uint8_t* rrow = rgb512.data() + (y * 2) * kYoloeSz * 3;
      for (int x = 0; x < kActSz; ++x) {
        const uint8_t* p = rrow + (x * 2) * 3;
        int r = p[0], g = p[1], b = p[2];
        bool is_wood = (r >= 150 && r <= 245 && g >= 125 && g <= 228 && b >= 95 && b <= 198 &&
                        (r - b) >= 18 && (r - b) <= 68 && (r - g) >= 5 && (r - g) <= 38);
        if (!is_wood) occ[y * kActSz + x] = 1;
      }
    }
    for (const auto& d : dets) {
      if (enforce_ik_reach && d.cls_id == 5) {
        // Inflate tall 5.4 cm cardboard box by +10 px (~2 cm) so dropped cubes stay clear of open jaws
        int bx1 = std::max(0, static_cast<int>(d.x1 * 0.5f) - 10);
        int by1 = std::max(0, static_cast<int>(d.y1 * 0.5f) - 10);
        int bx2 = std::min(kActSz - 1, static_cast<int>(d.x2 * 0.5f) + 10);
        int by2 = std::min(kActSz - 1, static_cast<int>(d.y2 * 0.5f) + 10);
        for (int y = by1; y <= by2; ++y) {
          for (int x = bx1; x <= bx2; ++x) occ[y * kActSz + x] = 1;
        }
      } else {
        for (int i = 0; i < kActSz * kActSz; ++i) {
          if (d.mask_256[i]) occ[i] = 1;
        }
      }
    }
    // Exclude outside re-pickable envelope & robot base semicircle (128, 46, r=64)
    for (int y = 0; y < kActSz; ++y) {
      for (int x = 0; x < kActSz; ++x) {
        int dx = x - 128, dy = y - 46;
        if (y < 78 || y >= 178 || x < 34 || x >= 222 || (dx * dx + dy * dy <= 64 * 64)) {
          occ[y * kActSz + x] = 1;
        }
      }
    }
    // Fast 2-pass Chamfer L1/L2 distance transform strictly against REAL physical obstacles!
    std::vector<int> dist(kActSz * kActSz, 10000);
    for (int i = 0; i < kActSz * kActSz; ++i) {
      if (occ[i]) dist[i] = 0;
    }
    for (int y = 1; y < kActSz - 1; ++y) {
      for (int x = 1; x < kActSz - 1; ++x) {
        int idx = y * kActSz + x;
        if (dist[idx] == 0) continue;
        int d = dist[idx];
        d = std::min(d, dist[idx - 1] + 2);
        d = std::min(d, dist[idx - kActSz] + 2);
        d = std::min(d, dist[idx - kActSz - 1] + 3);
        d = std::min(d, dist[idx - kActSz + 1] + 3);
        dist[idx] = d;
      }
    }
    int best_d = -1, bx = 128, by = 135;
    int best_any_d = -1, ax = 128, ay = 135;
    for (int y = kActSz - 2; y >= 1; --y) {
      for (int x = kActSz - 2; x >= 1; --x) {
        int idx = y * kActSz + x;
        if (dist[idx] == 0) continue;
        int d = dist[idx];
        d = std::min(d, dist[idx + 1] + 2);
        d = std::min(d, dist[idx + kActSz] + 2);
        d = std::min(d, dist[idx + kActSz - 1] + 3);
        d = std::min(d, dist[idx + kActSz + 1] + 3);
        dist[idx] = d;
        if (d > best_any_d) {
          best_any_d = d;
          ax = x;
          ay = y;
        }
        bool reach_ok = true;
        if (enforce_ik_reach) {
          double wx = 0.0, wy = 0.0;
          if (geo_ik::unproject_top_cam_uv_to_world_xy(x * 2.0, y * 2.0, 0.002, wx, wy)) {
            double r_sh = std::hypot(wx - so101_kin::kShoulderXY[0], wy - so101_kin::kShoulderXY[1]);
            double ang = std::fabs(std::atan2(wy - so101_kin::kShoulderXY[1], wx - so101_kin::kShoulderXY[0]));
            if (r_sh < 0.138 || r_sh > 0.220 || ang > 74.0 * (geo_ik::kPi / 180.0)) {
              reach_ok = false;
            }
          }
        }
        if (reach_ok && d > best_d) {
          best_d = d;
          bx = x;
          by = y;
        }
      }
    }
    if (best_d < 0 && best_any_d >= 0) {
      bx = ax;
      by = ay;
    }
    // Draw 26-px radius disk mask matching training `render_table_spot_mask`
    constexpr int kR = 26;
    mask_256.assign(kActSz * kActSz, 0);
    out_px = 0;
    for (int y = std::max(0, by - kR); y <= std::min(kActSz - 1, by + kR); ++y) {
      for (int x = std::max(0, bx - kR); x <= std::min(kActSz - 1, bx + kR); ++x) {
        if ((x - bx) * (x - bx) + (y - by) * (y - by) <= kR * kR) {
          mask_256[y * kActSz + x] = 1;
          ++out_px;
        }
      }
    }
    bbox[0] = std::max(0.0f, (bx - kR) * 2.0f);
    bbox[1] = std::max(0.0f, (by - kR) * 2.0f);
    bbox[2] = std::min(511.0f, (bx + kR) * 2.0f);
    bbox[3] = std::min(511.0f, (by + kR) * 2.0f);
  }

  RknnContextWrap& mod_;
  std::string active_key_;
  std::vector<uint8_t> last_mask_;
  float last_bbox_[4] = {0, 0, 0, 0};
  int last_px_ = 0;
  float last_conf_ = 0.0f;
  int last_step_ = -1000000;
  bool has_last_ = false;
};

// ---------- System 1: 4-Channel ACT on NPU Core 1 ----------
class ActCore1Runner {
 public:
  ActCore1Runner(RknnContextWrap& mod, const NormStats& ns) : mod_(mod), ns_(ns) {
    top_4ch_.resize(4 * kActSz * kActSz, 0.0f);
    wrist_3ch_.resize(3 * kActSz * kActSz, 0.0f);
  }

  // Builds interleaved NHWC float32 inputs directly matching RKNN internal NHWC layout
  // (zero CPU NCHW->NHWC transpose inside rknn_inputs_set!): RGA scaled 3-ch RGB (256x256) + CPU 4th-ch Mask
  void prepare_inputs_nhwc(const std::vector<uint8_t>& top_rgb_256,
                           const std::vector<uint8_t>& wrist_rgb_256,
                           const std::vector<uint8_t>& mask_256,
                           const float q_obs_6d[6],
                           bool is_pick) {
    constexpr int kHW = kActSz * kActSz;
    constexpr float kInv255 = 1.0f / 255.0f;
    float* tp = top_4ch_.data();
    float* wp = wrist_3ch_.data();

    const float inv_s0 = kInv255 / kImgStd[0], b0 = -kImgMean[0] / kImgStd[0];
    const float inv_s1 = kInv255 / kImgStd[1], b1 = -kImgMean[1] / kImgStd[1];
    const float inv_s2 = kInv255 / kImgStd[2], b2 = -kImgMean[2] / kImgStd[2];

    for (int i = 0; i < kHW; ++i) {
      int p3 = i * 3;
      int p4 = i * 4;
      tp[p4 + 0] = top_rgb_256[p3 + 0] * inv_s0 + b0;
      tp[p4 + 1] = top_rgb_256[p3 + 1] * inv_s1 + b1;
      tp[p4 + 2] = top_rgb_256[p3 + 2] * inv_s2 + b2;
      tp[p4 + 3] = mask_256[i] ? 1.0f : 0.0f;

      wp[p3 + 0] = wrist_rgb_256[p3 + 0] * inv_s0 + b0;
      wp[p3 + 1] = wrist_rgb_256[p3 + 1] * inv_s1 + b1;
      wp[p3 + 2] = wrist_rgb_256[p3 + 2] * inv_s2 + b2;
    }

    for (int j = 0; j < 6; ++j) {
      state_8d_[j] = (q_obs_6d[j] - ns_.state_mean[j]) / ns_.state_std[j];
    }
    state_8d_[6] = is_pick ? 1.0f : 0.0f;
    state_8d_[7] = is_pick ? 0.0f : 1.0f;
  }

  bool infer_raw(const float* top_ptr, const float* wrist_ptr, const float* state_ptr,
                 rknn_tensor_format img_fmt, std::vector<float>& out_actions_rad, double& npu_ms) {
    auto t0 = Clock::now();
    rknn_input ins[3]{};
    ins[0].index = 0;
    ins[0].buf = const_cast<float*>(top_ptr);
    ins[0].size = static_cast<uint32_t>(4 * kActSz * kActSz * sizeof(float));
    ins[0].type = RKNN_TENSOR_FLOAT32;
    ins[0].fmt = img_fmt;
    ins[0].pass_through = 0;

    ins[1].index = 1;
    ins[1].buf = const_cast<float*>(wrist_ptr);
    ins[1].size = static_cast<uint32_t>(3 * kActSz * kActSz * sizeof(float));
    ins[1].type = RKNN_TENSOR_FLOAT32;
    ins[1].fmt = img_fmt;
    ins[1].pass_through = 0;

    ins[2].index = 2;
    ins[2].buf = const_cast<float*>(state_ptr);
    ins[2].size = static_cast<uint32_t>(8 * sizeof(float));
    ins[2].type = RKNN_TENSOR_FLOAT32;
    ins[2].fmt = mod_.in_attrs[2].fmt;
    ins[2].pass_through = 0;

    if (rknn_inputs_set(mod_.ctx, 3, ins) < 0) return false;
    if (rknn_run(mod_.ctx, nullptr) < 0) return false;

    rknn_output out{};
    out.index = 0;
    out.want_float = 1;
    if (rknn_outputs_get(mod_.ctx, 1, &out, nullptr) < 0) return false;

    const float* pred_norm = static_cast<const float*>(out.buf);
    out_actions_rad.resize(kChunkSize * kActionDim);
    for (int t = 0; t < kChunkSize; ++t) {
      for (int j = 0; j < kActionDim; ++j) {
        out_actions_rad[t * kActionDim + j] =
            pred_norm[t * kActionDim + j] * ns_.action_std[j] + ns_.action_mean[j];
      }
    }
    rknn_outputs_release(mod_.ctx, 1, &out);
    npu_ms = elapsed_ms(t0, Clock::now());
    return true;
  }

  bool infer(std::vector<float>& out_actions_rad, double& npu_ms) {
    return infer_raw(top_4ch_.data(), wrist_3ch_.data(), state_8d_, RKNN_TENSOR_NHWC, out_actions_rad, npu_ms);
  }

 private:
  RknnContextWrap& mod_;
  NormStats ns_;
  std::vector<float> top_4ch_;
  std::vector<float> wrist_3ch_;
  float state_8d_[8] = {};
};

// ---------- On-Board Silicon Benchmark & Parity Verification ----------
int run_bench_only(RknnContextWrap& yoloe_mod, RknnContextWrap& act_mod,
                   const NormStats& ns, int warmup, int runs,
                   const std::string& verify_bin) {
  std::vector<uint8_t> dummy_img(kYoloeSz * kYoloeSz * 3, 128);
  std::vector<uint8_t> dummy_256(kActSz * kActSz * 3, 128);
  std::vector<uint8_t> dummy_mask(kActSz * kActSz, 0);
  float dummy_q[6] = {0, -1.2f, 0.9f, 1.3f, -1.5f, 0.78f};

  YoloeCore0Tracker y_tracker(yoloe_mod);
  ActCore1Runner a_runner(act_mod, ns);
  a_runner.prepare_inputs_nhwc(dummy_256, dummy_256, dummy_mask, dummy_q, true);

  // Optional silicon accuracy verification against real PyTorch FP32 sample binary (stored in NCHW, convert to NHWC!)
  if (!verify_bin.empty()) {
    std::ifstream vf(verify_bin, std::ios::binary);
    if (vf) {
      std::vector<float> vtop_chw(4 * kActSz * kActSz);
      std::vector<float> vwrist_chw(3 * kActSz * kActSz);
      std::vector<float> vstate(8);
      std::vector<float> vref_rad(kChunkSize * kActionDim);
      vf.read(reinterpret_cast<char*>(vtop_chw.data()), vtop_chw.size() * sizeof(float));
      vf.read(reinterpret_cast<char*>(vwrist_chw.data()), vwrist_chw.size() * sizeof(float));
      vf.read(reinterpret_cast<char*>(vstate.data()), vstate.size() * sizeof(float));
      vf.read(reinterpret_cast<char*>(vref_rad.data()), vref_rad.size() * sizeof(float));
      constexpr int kHW = kActSz * kActSz;
      std::vector<float> vtop_hwc(4 * kHW), vwrist_hwc(3 * kHW);
      for (int i = 0; i < kHW; ++i) {
        for (int c = 0; c < 4; ++c) vtop_hwc[i * 4 + c] = vtop_chw[c * kHW + i];
        for (int c = 0; c < 3; ++c) vwrist_hwc[i * 3 + c] = vwrist_chw[c * kHW + i];
      }
      std::vector<float> pred_rad;
      double t_v = 0.0;
      if (a_runner.infer_raw(vtop_hwc.data(), vwrist_hwc.data(), vstate.data(), RKNN_TENSOR_NHWC, pred_rad, t_v)) {
        double l1 = 0.0, mx = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < pred_rad.size(); ++i) {
          double d = std::fabs(pred_rad[i] - vref_rad[i]);
          l1 += d;
          if (d > mx) mx = d;
          dot += pred_rad[i] * vref_rad[i];
          na += pred_rad[i] * pred_rad[i];
          nb += vref_rad[i] * vref_rad[i];
        }
        l1 /= static_cast<double>(pred_rad.size());
        double cos_sim = dot / std::max(std::sqrt(na * nb), 1e-12);
        std::printf("[VERIFY-SILICON-NHWC] ACT vs PyTorch FP32: mean_l1=%.5f rad (%.3f deg) | max=%.5f rad | cos=%.6f | ms=%.2f\n",
                    l1, l1 * 180.0 / 3.1415926535, mx, cos_sim, t_v);
      }
    }
  }

  std::vector<DetItem> dets;
  std::vector<float> acts;
  double ms = 0.0;
  for (int i = 0; i < warmup; ++i) {
    y_tracker.run_npu_and_decode(dummy_img, 0.16f, dets, ms);
    a_runner.infer(acts, ms);
  }

  std::vector<double> y_ms, a_ms, par_ms;
  for (int i = 0; i < runs; ++i) {
    double ym = 0.0, am = 0.0;
    y_tracker.run_npu_and_decode(dummy_img, 0.16f, dets, ym);
    a_runner.infer(acts, am);
    y_ms.push_back(ym);
    a_ms.push_back(am);

    auto tp0 = Clock::now();
    std::thread th_y([&]() {
      std::vector<DetItem> d_loc;
      double t_loc = 0.0;
      y_tracker.run_npu_and_decode(dummy_img, 0.16f, d_loc, t_loc);
    });
    std::thread th_a([&]() {
      std::vector<float> a_loc;
      double t_loc = 0.0;
      a_runner.infer(a_loc, t_loc);
    });
    th_y.join();
    th_a.join();
    par_ms.push_back(elapsed_ms(tp0, Clock::now()));
  }

  auto stats = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double p50 = v[v.size() / 2];
    double p95 = v[static_cast<size_t>(v.size() * 0.95)];
    return std::array<double, 4>{mean, p50, p95, v.back()};
  };
  auto ys = stats(y_ms);
  auto as = stats(a_ms);
  auto ps = stats(par_ms);
  double rss = 0.0, hwm = 0.0;
  read_proc_mem_mb(rss, hwm);

  std::printf(
      "\n=== [RK3588 SILICON BENCHMARK] (%d runs, Core0=YOLOE-INT8, Core1=ACT) ===\n"
      "  Core 0 YOLOE-11s-seg INT8 : mean=%.2f ms | p50=%.2f | p95=%.2f | max=%.2f\n"
      "  Core 1 ACT 4-ch           : mean=%.2f ms | p50=%.2f | p95=%.2f | max=%.2f\n"
      "  Sequential (Y + A)        : mean=%.2f ms\n"
      "  Parallel   (Core0 || Core1): mean=%.2f ms | p95=%.2f\n"
      "  Process Memory            : VmRSS=%.2f MB | VmHWM=%.2f MB\n"
      "=========================================================================\n",
      runs, ys[0], ys[1], ys[2], ys[3], as[0], as[1], as[2], as[3],
      ys[0] + as[0], ps[0], ps[2], rss, hwm);
  return 0;
}

// ---------- VLA1 / VLA2 Client Session Handler ----------
void handle_client(int client_fd, YoloeCore0Tracker& y_tracker, ActCore1Runner& a_runner,
                   const std::string& act_tag) {
  int flag = 1;
  ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
  std::printf("[DualVLA-RK3588] Client connected.\n");
  std::fflush(stdout);

  std::vector<uint8_t> top_jpg, wrist_jpg, top_rgb, wrist_rgb, top_256, wrist_256;
  std::vector<float> actions;
  uint64_t req_cnt = 0;

  while (true) {
    uint32_t hdr[4];
    if (!recv_exact(client_fd, hdr, sizeof(hdr))) break;
    uint32_t magic = ntohl(hdr[0]);
    uint32_t meta_len = ntohl(hdr[1]);
    uint32_t top_len = ntohl(hdr[2]);
    uint32_t wrist_len = ntohl(hdr[3]);
    if (magic != kMagicReq || meta_len > 2 * 1024 * 1024 || top_len > 8 * 1024 * 1024 ||
        wrist_len > 8 * 1024 * 1024) {
      std::fprintf(stderr, "[ERROR] Invalid VLA1 frame magic=0x%08x\n", magic);
      break;
    }

    auto t_total0 = Clock::now();
    std::string meta_str(meta_len, '\0');
    top_jpg.resize(top_len);
    wrist_jpg.resize(wrist_len);
    if (!recv_exact(client_fd, &meta_str[0], meta_len) ||
        !recv_exact(client_fd, top_jpg.data(), top_len) ||
        !recv_exact(client_fd, wrist_jpg.data(), wrist_len)) {
      break;
    }

    int step_id = json_get_int(meta_str, "step_id", 0);
    int step_in_skill = json_get_int(meta_str, "step_in_skill", 0);
    std::string skill_op = json_get_str(meta_str, "skill_op", "pick");
    std::string target_label = json_get_str(meta_str, "target_label", "red cube");
    bool reset_tracker = json_get_bool(meta_str, "reset_mask_tracker", false);
    bool return_mask = json_get_bool(meta_str, "return_mask", false);
    bool skip_act = json_get_bool(meta_str, "skip_act", false);
    bool scan_only = json_get_bool(meta_str, "scan_only", false);
    bool run_geo_ik = skip_act && !scan_only;
    float q_obs[6] = {0};
    json_get_float_array(meta_str, "state", q_obs, 6);

    auto t_dec0 = Clock::now();
    int tw = 0, th = 0, ww = 0, wh = 0;
    if (!decode_jpeg_rgb(top_jpg, top_rgb, tw, th) || !decode_jpeg_rgb(wrist_jpg, wrist_rgb, ww, wh)) {
      std::fprintf(stderr, "[ERROR] JPEG decode failed\n");
      break;
    }
    if (tw != kYoloeSz || th != kYoloeSz) {
      std::vector<uint8_t> tmp;
      rga_resize_rgb(top_rgb.data(), tw, th, tmp, kYoloeSz, kYoloeSz);
      top_rgb.swap(tmp);
    }
    double decode_ms = elapsed_ms(t_dec0, Clock::now());

    // System 2B on NPU Core 0: YOLOE-11s-seg SAVPE INT8 + postproc + minAreaRect + support_container
    YoloeResult yres = y_tracker.segment_target(
        top_rgb, target_label, skill_op, step_in_skill, reset_tracker, run_geo_ik);

    double rga_ms = 0.0;
    double act_ms = 0.0;
    double ik_ms = 0.0;
    bool geo_ik_ok = false;
    double geo_tx = 0.0;
    double geo_ty = 0.0;
    double geo_plane_z = 0.0;
    int out_chunk = 1;
    if (skip_act) {
      if (run_geo_ik && yres.mask_px > 0) {
        auto t_ik0 = Clock::now();
        geo_ik::GeoIkPlanResult plan = geo_ik::plan_geo_ik_skill_trajectory(
            q_obs,
            skill_op,
            target_label,
            static_cast<double>(yres.centroid_uv[0]),
            static_cast<double>(yres.centroid_uv[1]),
            static_cast<double>(yres.rect_angle_deg),
            yres.support_container,
            5);
        ik_ms = elapsed_ms(t_ik0, Clock::now());
        if (plan.ok && plan.num_steps > 0) {
          actions = std::move(plan.traj_flat);
          out_chunk = plan.num_steps;
          geo_ik_ok = true;
          geo_tx = plan.tx;
          geo_ty = plan.ty;
          geo_plane_z = plan.plane_z;
        } else {
          actions.assign(kActionDim, 0.0f);
          out_chunk = 1;
          geo_ik_ok = false;
        }
      } else {
        actions.assign(kActionDim, 0.0f);
        out_chunk = 1;
        geo_ik_ok = false;
      }
    } else {
      auto t_rga0 = Clock::now();
      rga_resize_rgb(top_rgb.data(), kYoloeSz, kYoloeSz, top_256, kActSz, kActSz);
      rga_resize_rgb(wrist_rgb.data(), ww, wh, wrist_256, kActSz, kActSz);
      a_runner.prepare_inputs_nhwc(top_256, wrist_256, yres.mask_256, q_obs, (skill_op == "pick"));
      rga_ms = elapsed_ms(t_rga0, Clock::now());

      if (!a_runner.infer(actions, act_ms)) {
        std::fprintf(stderr, "[ERROR] ACT Core 1 inference failed\n");
        break;
      }
      out_chunk = kChunkSize;
    }

    double total_ms = elapsed_ms(t_total0, Clock::now());
    double rss_mb = 0.0, hwm_mb = 0.0;
    read_proc_mem_mb(rss_mb, hwm_mb);

    std::ostringstream oss;
    oss << "{"
        << "\"step_id\":" << step_id
        << ",\"chunk_size\":" << out_chunk
        << ",\"action_dim\":" << kActionDim
        << ",\"active_op\":\"" << skill_op << "\""
        << ",\"active_target\":\"" << target_label << "\""
        << ",\"mask_source\":\"" << yres.source << "\""
        << ",\"yoloe_conf\":" << yres.conf
        << ",\"yoloe_bbox\":[" << yres.bbox[0] << "," << yres.bbox[1] << "," << yres.bbox[2] << "," << yres.bbox[3] << "]"
        << ",\"mask_px\":" << yres.mask_px
        << ",\"centroid_uv_512\":[" << yres.centroid_uv[0] << "," << yres.centroid_uv[1] << "]"
        << ",\"rect_angle_deg\":" << yres.rect_angle_deg
        << ",\"support_container\":\"" << yres.support_container << "\""
        << ",\"decode_ms\":" << decode_ms
        << ",\"rga_prep_ms\":" << rga_ms
        << ",\"yoloe_ms\":" << yres.yoloe_ms
        << ",\"act_ms\":" << act_ms
        << ",\"ik_ms\":" << ik_ms
        << ",\"geo_ik_ok\":" << (geo_ik_ok ? "true" : "false")
        << ",\"geo_tx\":" << geo_tx
        << ",\"geo_ty\":" << geo_ty
        << ",\"geo_plane_z\":" << geo_plane_z
        << ",\"total_ms\":" << total_ms
        << ",\"rss_mb\":" << rss_mb
        << ",\"vmhwm_mb\":" << hwm_mb
        << ",\"backend\":\"rk3588_" << act_tag << "\"";
    if (return_mask) {
      oss << ",\"pred_mask_b64\":\"" << pack_mask_256_zlib_b64(yres.mask_256) << "\"";
    }
    oss << "}";
    std::string resp_json = oss.str();

    uint32_t rhdr[3] = {
        htonl(kMagicResp),
        htonl(static_cast<uint32_t>(resp_json.size())),
        htonl(static_cast<uint32_t>(actions.size() * sizeof(float))),
    };
    if (!send_exact(client_fd, rhdr, sizeof(rhdr)) ||
        !send_exact(client_fd, resp_json.data(), resp_json.size()) ||
        !send_exact(client_fd, actions.data(), actions.size() * sizeof(float))) {
      break;
    }

    ++req_cnt;
    if (req_cnt <= 3 || (req_cnt % 100 == 0)) {
      std::printf(
          "[req #%llu] op=%s(%s) skip_act=%d geo_ik=%d(ok=%d,N=%d) src=%s px=%d | dec=%.1fms rga=%.1fms Y=%.1fms A=%.1fms IK=%.2fms tot=%.1fms | RSS=%.1fMB HWM=%.1fMB\n",
          static_cast<unsigned long long>(req_cnt), skill_op.c_str(), target_label.c_str(),
          skip_act ? 1 : 0, run_geo_ik ? 1 : 0, geo_ik_ok ? 1 : 0, out_chunk,
          yres.source.c_str(), yres.mask_px, decode_ms, rga_ms, yres.yoloe_ms,
          act_ms, ik_ms, total_ms, rss_mb, hwm_mb);
      std::fflush(stdout);
    }
  }
  std::printf("[DualVLA-RK3588] Client disconnected after %llu requests.\n",
              static_cast<unsigned long long>(req_cnt));
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  std::string yoloe_path = "models/yoloe_11s_savpe3_512_int8_rk3588.rknn";
  std::string act_path = "models/act_vprompt_phase2_fp16_rk3588.rknn";
  std::string norm_path = "models/act_norm_stats.json";
  std::string verify_bin;
  int port = 5560;
  int act_core_id = 1;
  bool bench_only = false;
  int bench_runs = 20;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--yoloe" && i + 1 < argc) yoloe_path = argv[++i];
    else if (a == "--act" && i + 1 < argc) act_path = argv[++i];
    else if (a == "--norm_stats" && i + 1 < argc) norm_path = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    else if (a == "--act_core" && i + 1 < argc) act_core_id = std::atoi(argv[++i]);
    else if (a == "--bench_only") bench_only = true;
    else if (a == "--runs" && i + 1 < argc) bench_runs = std::atoi(argv[++i]);
    else if (a == "--verify_bin" && i + 1 < argc) verify_bin = argv[++i];
  }

  NormStats ns;
  if (load_norm_stats_file(norm_path, ns)) {
    std::printf("[init] Loaded norm_stats from %s\n", norm_path.c_str());
  } else {
    std::printf("[init] Using built-in locked Phase 2 norm_stats\n");
  }

  rknn_core_mask act_mask = (act_core_id == 2) ? RKNN_NPU_CORE_2 : RKNN_NPU_CORE_1;
  RknnContextWrap yoloe_mod, act_mod;
  if (!yoloe_mod.load("YOLOE-11s-INT8", yoloe_path, RKNN_NPU_CORE_0)) return 1;
  if (!act_mod.load("ACT-Phase2", act_path, act_mask)) return 1;

  double rss = 0.0, hwm = 0.0;
  read_proc_mem_mb(rss, hwm);
  std::printf("[init] Dual-core contexts pinned (Core0=YOLOE, Core1=ACT) | VmRSS=%.2fMB VmHWM=%.2fMB\n", rss, hwm);
  std::fflush(stdout);

  if (bench_only) {
    return run_bench_only(yoloe_mod, act_mod, ns, 5, bench_runs, verify_bin);
  }

  std::string act_tag = (act_path.find("int8") != std::string::npos) ? "int8" : "fp16";
  YoloeCore0Tracker y_tracker(yoloe_mod);
  ActCore1Runner a_runner(act_mod, ns);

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
  std::printf("[DualVLA-RK3588] Listening on 0.0.0.0:%d (act=%s, RGA=%d)\n", port, act_tag.c_str(),
#ifdef USE_RGA
              1
#else
              0
#endif
  );
  std::fflush(stdout);

  while (true) {
    int cfd = ::accept(srv_fd, nullptr, nullptr);
    if (cfd < 0) continue;
    y_tracker.reset_cache();
    handle_client(cfd, y_tracker, a_runner, act_tag);
    ::close(cfd);
  }
  ::close(srv_fd);
  return 0;
}
