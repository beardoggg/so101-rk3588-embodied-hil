// E2E-VLA · SmolVLA v4 RK3588 C++17 3-Core Pinned NPU Policy Server (POSIX TCP + libjpeg-turbo + RGA + RKNN 2.5)
//
// Strictly 3-Core Pinned Pure-NPU Execution (0 CPU Fallback, 4 GB RAM / swap=0 safe):
//   - NPU Core 0 (RKNN_NPU_CORE_0): `vision_encoder_fp16_rk3588.rknn` (`top_cam`, 512x512 RGB24 -> [1,64,960])
//   - NPU Core 1 (RKNN_NPU_CORE_1): `vision_encoder_fp16_rk3588.rknn` (`wrist_cam`, 512x512 RGB24 -> [1,64,960])
//     -> Core 0 & Core 1 execute in TRUE PARALLEL via std::thread!
//   - NPU Core 2 (RKNN_NPU_CORE_2): `vlm_prefix_fp16_rk3588.rknn` + `action_expert_step_fp16_rk3588.rknn`
//     (N-step Euler Flow-Matching denoising loop, supports num_steps=3/5/10 dynamically per request!)
//
// Cross-compile in WSL via `smolvla_v4_rknn/rk3588/build_smolvla_v4.sh`.
// Deploy strictly to `quark@192.168.66.2:~/learn202609/vla/smolvla_v4/` with `LD_LIBRARY_PATH=~/learn202609/vla/lib`.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <jpeglib.h>
#include "rknn_api.h"

#ifdef USE_RGA
#include "im2d.h"
#include "rga.h"
#endif

namespace {

constexpr uint32_t kMagicReq = 0x564C4131u;   // 'VLA1'
constexpr uint32_t kMagicResp = 0x564C4132u;  // 'VLA2'
constexpr int kImgSz = 512;
constexpr int kNumTasks = 3;
constexpr int kNVis = 64;
constexpr int kLangLen = 48;
constexpr int kLPref = 177;
constexpr int kChunk = 50;
constexpr int kHVlm = 960;
constexpr int kHExp = 720;
constexpr int kDHalf = 32;
constexpr int kMaxStateDim = 32;
constexpr int kMaxActionDim = 32;
constexpr int kActionDim = 6;
constexpr int kKvElems = 16 * kLPref * 5 * 64;  // 906,240 floats per K or V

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

// ---------- Minimal Zero-Dependency JSON Extractors ----------
int json_get_int(const std::string& j, const char* key, int def_val) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = j.find(needle);
  if (pos == std::string::npos) return def_val;
  pos = j.find(':', pos + needle.size());
  if (pos == std::string::npos) return def_val;
  size_t s = j.find_first_not_of(" \t\r\n", pos + 1);
  if (s == std::string::npos || j.compare(s, 4, "null") == 0) return def_val;
  return std::atoi(j.c_str() + s);
}

bool json_has_non_null(const std::string& j, const char* key) {
  std::string needle = std::string("\"") + key + "\"";
  size_t pos = j.find(needle);
  if (pos == std::string::npos) return false;
  pos = j.find(':', pos + needle.size());
  if (pos == std::string::npos) return false;
  size_t s = j.find_first_not_of(" \t\r\n", pos + 1);
  if (s == std::string::npos) return false;
  return j.compare(s, 4, "null") != 0;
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

int map_task_to_id(const std::string& task_str, int explicit_tid) {
  if (explicit_tid >= 0 && explicit_tid < kNumTasks) return explicit_tid;
  std::string low = task_str;
  for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (low.find("green") != std::string::npos || low.find("box") != std::string::npos ||
      task_str.find("绿") != std::string::npos || task_str.find("箱") != std::string::npos) {
    return 1;
  }
  if (low.find("yellow") != std::string::npos || low.find("gray") != std::string::npos ||
      task_str.find("黄") != std::string::npos || task_str.find("灰") != std::string::npos) {
    return 2;
  }
  return 0;  // default: red cube -> blue tray
}

// ---------- JPEG + Hardware RGA 512x512 ----------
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

void ensure_rgb_512(std::vector<uint8_t>& rgb, int w, int h) {
  if (w == kImgSz && h == kImgSz) return;
  std::vector<uint8_t> dst(kImgSz * kImgSz * 3);
#ifdef USE_RGA
  rga_buffer_t s = wrapbuffer_virtualaddr(rgb.data(), w, h, RK_FORMAT_RGB_888);
  rga_buffer_t d = wrapbuffer_virtualaddr(dst.data(), kImgSz, kImgSz, RK_FORMAT_RGB_888);
  IM_STATUS st = imresize(s, d);
  if (st == IM_STATUS_SUCCESS || st == IM_STATUS_NOERROR) {
    rgb.swap(dst);
    return;
  }
#endif
  for (int y = 0; y < kImgSz; ++y) {
    int sy = (y * h) / kImgSz;
    for (int x = 0; x < kImgSz; ++x) {
      int sx = (x * w) / kImgSz;
      std::memcpy(dst.data() + (y * kImgSz + x) * 3, rgb.data() + (sy * w + sx) * 3, 3);
    }
  }
  rgb.swap(dst);
}

// ---------- Static Binary Assets Bundle (`smolvla_v4_assets.bin`) ----------
struct SmolVlaAssets {
  float state_mean[6]{};
  float state_std[6]{};
  float action_mean[6]{};
  float action_std[6]{};
  std::vector<float> lang_tokens;  // [3, 48, 960]
  std::vector<float> pref_bias;    // [3, 1, 177, 177]
  std::vector<float> rc_pref;      // [3, 177, 1, 32]
  std::vector<float> rs_pref;      // [3, 177, 1, 32]
  std::vector<float> self_bias;    // [3, 1, 50, 227]
  std::vector<float> cross_bias;   // [3, 1, 50, 177]
  std::vector<float> rc_self;      // [3, 50, 1, 32]
  std::vector<float> rs_self;      // [3, 50, 1, 32]
  std::vector<float> time_10;      // [10, 720]
  std::vector<float> time_5;       // [5, 720]
  std::vector<float> time_3;       // [3, 720]

  bool load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4]{};
    f.read(magic, 4);
    if (std::memcmp(magic, "SV4A", 4) != 0) return false;

    auto read_vec = [&](std::vector<float>& v, size_t n) {
      v.resize(n);
      f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
    };
    f.read(reinterpret_cast<char*>(state_mean), 6 * sizeof(float));
    f.read(reinterpret_cast<char*>(state_std), 6 * sizeof(float));
    f.read(reinterpret_cast<char*>(action_mean), 6 * sizeof(float));
    f.read(reinterpret_cast<char*>(action_std), 6 * sizeof(float));

    read_vec(lang_tokens, kNumTasks * kLangLen * kHVlm);
    read_vec(pref_bias, kNumTasks * 1 * kLPref * kLPref);
    read_vec(rc_pref, kNumTasks * kLPref * 1 * kDHalf);
    read_vec(rs_pref, kNumTasks * kLPref * 1 * kDHalf);
    read_vec(self_bias, kNumTasks * 1 * kChunk * (kLPref + kChunk));
    read_vec(cross_bias, kNumTasks * 1 * kChunk * kLPref);
    read_vec(rc_self, kNumTasks * kChunk * 1 * kDHalf);
    read_vec(rs_self, kNumTasks * kChunk * 1 * kDHalf);
    read_vec(time_10, 10 * kHExp);
    read_vec(time_5, 5 * kHExp);
    read_vec(time_3, 3 * kHExp);
    return static_cast<bool>(f);
  }
};

// ---------- RKNN Module Wrapper ----------
struct RknnMod {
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
      std::fprintf(stderr, "[ERROR] rknn_init(%s) ret=%d\n", path.c_str(), ret);
      return false;
    }
    rknn_set_core_mask(ctx, core);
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
    std::printf("[RKNN] %-16s core=%d in=%u out=%u weight=%.2fMB internal=%.2fMB dma=%.2fMB\n",
                name.c_str(), static_cast<int>(core), io_num.n_input, io_num.n_output,
                mem_size.total_weight_size / 1048576.0, mem_size.total_internal_size / 1048576.0,
                mem_size.total_dma_allocated_size / 1048576.0);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
      std::printf("       in[%u] %-16s fmt=%d type=%d n_dims=%u dims=(%u,%u,%u,%u) elems=%u\n",
                  i, in_attrs[i].name, static_cast<int>(in_attrs[i].fmt), static_cast<int>(in_attrs[i].type),
                  in_attrs[i].n_dims, in_attrs[i].dims[0], in_attrs[i].dims[1],
                  in_attrs[i].dims[2], in_attrs[i].dims[3], in_attrs[i].n_elems);
    }
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      std::printf("      out[%u] %-16s fmt=%d type=%d n_dims=%u dims=(%u,%u,%u,%u) elems=%u\n",
                  i, out_attrs[i].name, static_cast<int>(out_attrs[i].fmt), static_cast<int>(out_attrs[i].type),
                  out_attrs[i].n_dims, out_attrs[i].dims[0], out_attrs[i].dims[1],
                  out_attrs[i].dims[2], out_attrs[i].dims[3], out_attrs[i].n_elems);
    }
    std::fflush(stdout);
    return true;
  }

  ~RknnMod() {
    if (ctx) rknn_destroy(ctx);
  }
};

// ---------- Full 3-Core SmolVLA v4 Inference Engine ----------
class SmolVla3CoreEngine {
 public:
  static void nchw_to_nhwc(const float* src, float* dst, int N, int C, int H, int W) {
    for (int n = 0; n < N; ++n) {
      const float* sn = src + static_cast<size_t>(n) * C * H * W;
      float* dn = dst + static_cast<size_t>(n) * H * W * C;
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          float* d_hw = dn + (static_cast<size_t>(h) * W + w) * C;
          for (int c = 0; c < C; ++c) {
            d_hw[c] = sn[(static_cast<size_t>(c) * H + h) * W + w];
          }
        }
      }
    }
  }

  SmolVla3CoreEngine(RknnMod& vis_top, RknnMod& vis_wrist, RknnMod& pref, RknnMod& exp, const SmolVlaAssets& assets)
      : vis_top_(vis_top), vis_wrist_(vis_wrist), pref_(pref), exp_(exp), a_(assets) {
    top_tok_.resize(kNVis * kHVlm);
    wrist_tok_.resize(kNVis * kHVlm);
    kv_k_.resize(kKvElems);
    kv_v_.resize(kKvElems);
    kv_k_nhwc_.resize(kKvElems);
    kv_v_nhwc_.resize(kKvElems);
    xt_.resize(kChunk * kMaxActionDim);

    // Pre-transpose static 4D RoPE tables from ONNX NCHW [1, L, 1, 32] -> RKNN NHWC [1, 1, 32, L]
    rc_pref_nhwc_.resize(a_.rc_pref.size());
    rs_pref_nhwc_.resize(a_.rs_pref.size());
    rc_self_nhwc_.resize(a_.rc_self.size());
    rs_self_nhwc_.resize(a_.rs_self.size());
    for (int t = 0; t < kNumTasks; ++t) {
      size_t op = static_cast<size_t>(t) * kLPref * kDHalf;
      nchw_to_nhwc(a_.rc_pref.data() + op, rc_pref_nhwc_.data() + op, 1, kLPref, 1, kDHalf);
      nchw_to_nhwc(a_.rs_pref.data() + op, rs_pref_nhwc_.data() + op, 1, kLPref, 1, kDHalf);
      size_t os = static_cast<size_t>(t) * kChunk * kDHalf;
      nchw_to_nhwc(a_.rc_self.data() + os, rc_self_nhwc_.data() + os, 1, kChunk, 1, kDHalf);
      nchw_to_nhwc(a_.rs_self.data() + os, rs_self_nhwc_.data() + os, 1, kChunk, 1, kDHalf);
    }
  }

  bool run_vision(RknnMod& mod, const uint8_t* rgb_512, std::vector<float>& out_tok) {
    rknn_input in{};
    in.index = 0;
    in.buf = const_cast<uint8_t*>(rgb_512);
    in.size = kImgSz * kImgSz * 3;
    in.type = RKNN_TENSOR_UINT8;
    in.fmt = RKNN_TENSOR_NHWC;
    in.pass_through = 0;
    if (rknn_inputs_set(mod.ctx, 1, &in) < 0) return false;
    if (rknn_run(mod.ctx, nullptr) < 0) return false;
    rknn_output out{};
    out.index = 0;
    out.want_float = 1;
    if (rknn_outputs_get(mod.ctx, 1, &out, nullptr) < 0) return false;
    std::memcpy(out_tok.data(), out.buf, out_tok.size() * sizeof(float));
    rknn_outputs_release(mod.ctx, 1, &out);
    return true;
  }

  // Note: for 4D tensors whose RKNN internal fmt is NHWC (fmt==1), passing RKNN_TENSOR_NCHW tells
  // librknnrt to transpose from our NCHW arrays seamlessly; for 2D/3D (fmt==3), pass attr.fmt directly!
  static rknn_tensor_format input_fmt_for_nchw(const rknn_tensor_attr& attr) {
    return (attr.fmt == RKNN_TENSOR_NHWC) ? RKNN_TENSOR_NCHW : attr.fmt;
  }

  struct Timings {
    double vision_ms = 0.0;
    double prefix_ms = 0.0;
    double expert_ms = 0.0;
    double infer_ms = 0.0;
  };

  bool predict_chunk(const uint8_t* top_rgb, const uint8_t* wrist_rgb, const float qpos[6],
                     int task_id, int num_steps, const float* external_noise_50x32,
                     int noise_seed, bool has_noise_seed,
                     std::vector<float>& out_actions_50x6, Timings& tm) {
    auto t_all0 = Clock::now();

    // 1. Parallel Dual-Camera SigLIP Vision Encoder: Core 0 || Core 1!
    auto t_v0 = Clock::now();
    bool ok0 = false, ok1 = false;
    std::thread th0([&]() { ok0 = run_vision(vis_top_, top_rgb, top_tok_); });
    std::thread th1([&]() { ok1 = run_vision(vis_wrist_, wrist_rgb, wrist_tok_); });
    th0.join();
    th1.join();
    tm.vision_ms = elapsed_ms(t_v0, Clock::now());
    if (!ok0 || !ok1) return false;

    // 2. VLM Prefix on Core 2 -> fills kv_keys, kv_vals [16, 177, 5, 64]
    auto t_p0 = Clock::now();
    float state_32[kMaxStateDim]{};
    for (int i = 0; i < 6; ++i) {
      state_32[i] = (qpos[i] - a_.state_mean[i]) / (a_.state_std[i] + 1e-8f);
    }

    const float* lang_ptr = a_.lang_tokens.data() + static_cast<size_t>(task_id) * kLangLen * kHVlm;
    const float* pb_ptr = a_.pref_bias.data() + static_cast<size_t>(task_id) * kLPref * kLPref;
    const bool pref_rc_nhwc = (pref_.in_attrs[5].fmt == RKNN_TENSOR_NHWC);
    const float* rcp_ptr = (pref_rc_nhwc ? rc_pref_nhwc_.data() : a_.rc_pref.data()) + static_cast<size_t>(task_id) * kLPref * kDHalf;
    const float* rsp_ptr = (pref_rc_nhwc ? rs_pref_nhwc_.data() : a_.rs_pref.data()) + static_cast<size_t>(task_id) * kLPref * kDHalf;

    rknn_input pins[7]{};
    const void* pbufs[7] = {top_tok_.data(), wrist_tok_.data(), lang_ptr, state_32, pb_ptr, rcp_ptr, rsp_ptr};
    const uint32_t psizes[7] = {
        static_cast<uint32_t>(top_tok_.size() * sizeof(float)),
        static_cast<uint32_t>(wrist_tok_.size() * sizeof(float)),
        static_cast<uint32_t>(kLangLen * kHVlm * sizeof(float)),
        static_cast<uint32_t>(kMaxStateDim * sizeof(float)),
        static_cast<uint32_t>(kLPref * kLPref * sizeof(float)),
        static_cast<uint32_t>(kLPref * kDHalf * sizeof(float)),
        static_cast<uint32_t>(kLPref * kDHalf * sizeof(float)),
    };
    for (int i = 0; i < 7; ++i) {
      pins[i].index = i;
      pins[i].buf = const_cast<void*>(pbufs[i]);
      pins[i].size = psizes[i];
      pins[i].type = RKNN_TENSOR_FLOAT32;
      pins[i].fmt = pref_.in_attrs[i].fmt;
      pins[i].pass_through = 0;
    }
    if (rknn_inputs_set(pref_.ctx, 7, pins) < 0) return false;
    if (rknn_run(pref_.ctx, nullptr) < 0) return false;

    rknn_output pouts[2]{};
    pouts[0].index = 0;
    pouts[0].want_float = 1;
    pouts[1].index = 1;
    pouts[1].want_float = 1;
    if (rknn_outputs_get(pref_.ctx, 2, pouts, nullptr) < 0) return false;
    std::memcpy(kv_k_.data(), pouts[0].buf, kv_k_.size() * sizeof(float));
    std::memcpy(kv_v_.data(), pouts[1].buf, kv_v_.size() * sizeof(float));
    rknn_outputs_release(pref_.ctx, 2, pouts);

    // Transpose VLM-Prefix NCHW outputs [16, 177, 5, 64] -> Action-Expert NHWC inputs [16, 5, 64, 177] once!
    const bool exp_kv_nhwc = (exp_.in_attrs[2].fmt == RKNN_TENSOR_NHWC);
    if (exp_kv_nhwc) {
      nchw_to_nhwc(kv_k_.data(), kv_k_nhwc_.data(), 16, kLPref, 5, 64);
      nchw_to_nhwc(kv_v_.data(), kv_v_nhwc_.data(), 16, kLPref, 5, 64);
    }
    tm.prefix_ms = elapsed_ms(t_p0, Clock::now());

    // 3. Action Expert Euler Flow-Matching Loop on Core 2 (num_steps = 5 default, or 3 / 10)
    auto t_e0 = Clock::now();
    if (external_noise_50x32 != nullptr) {
      std::memcpy(xt_.data(), external_noise_50x32, xt_.size() * sizeof(float));
    } else {
      std::mt19937 rng(has_noise_seed ? static_cast<uint32_t>(noise_seed) : std::random_device{}());
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (float& v : xt_) v = nd(rng);
    }

    int steps = (num_steps == 10 || num_steps == 3 || num_steps == 5) ? num_steps : 5;
    const float* ttbl = (steps == 10) ? a_.time_10.data() : ((steps == 3) ? a_.time_3.data() : a_.time_5.data());
    const float dt = -1.0f / static_cast<float>(steps);

    const float* sb_ptr = a_.self_bias.data() + static_cast<size_t>(task_id) * kChunk * (kLPref + kChunk);
    const float* cb_ptr = a_.cross_bias.data() + static_cast<size_t>(task_id) * kChunk * kLPref;
    const bool exp_rc_nhwc = (exp_.in_attrs[6].fmt == RKNN_TENSOR_NHWC);
    const float* rcs_ptr = (exp_rc_nhwc ? rc_self_nhwc_.data() : a_.rc_self.data()) + static_cast<size_t>(task_id) * kChunk * kDHalf;
    const float* rss_ptr = (exp_rc_nhwc ? rs_self_nhwc_.data() : a_.rs_self.data()) + static_cast<size_t>(task_id) * kChunk * kDHalf;
    const float* kv_k_in = exp_kv_nhwc ? kv_k_nhwc_.data() : kv_k_.data();
    const float* kv_v_in = exp_kv_nhwc ? kv_v_nhwc_.data() : kv_v_.data();

    for (int s = 0; s < steps; ++s) {
      const float* te_ptr = ttbl + static_cast<size_t>(s) * kHExp;
      rknn_input eins[8]{};
      const void* ebufs[8] = {xt_.data(), te_ptr, kv_k_in, kv_v_in, sb_ptr, cb_ptr, rcs_ptr, rss_ptr};
      const uint32_t esizes[8] = {
          static_cast<uint32_t>(xt_.size() * sizeof(float)),
          static_cast<uint32_t>(kHExp * sizeof(float)),
          static_cast<uint32_t>(kv_k_.size() * sizeof(float)),
          static_cast<uint32_t>(kv_v_.size() * sizeof(float)),
          static_cast<uint32_t>(kChunk * (kLPref + kChunk) * sizeof(float)),
          static_cast<uint32_t>(kChunk * kLPref * sizeof(float)),
          static_cast<uint32_t>(kChunk * kDHalf * sizeof(float)),
          static_cast<uint32_t>(kChunk * kDHalf * sizeof(float)),
      };
      for (int i = 0; i < 8; ++i) {
        eins[i].index = i;
        eins[i].buf = const_cast<void*>(ebufs[i]);
        eins[i].size = esizes[i];
        eins[i].type = RKNN_TENSOR_FLOAT32;
        eins[i].fmt = exp_.in_attrs[i].fmt;
        eins[i].pass_through = 0;
      }
      if (rknn_inputs_set(exp_.ctx, 8, eins) < 0) return false;
      if (rknn_run(exp_.ctx, nullptr) < 0) return false;

      rknn_output eout{};
      eout.index = 0;
      eout.want_float = 1;
      if (rknn_outputs_get(exp_.ctx, 1, &eout, nullptr) < 0) return false;
      const float* vt = static_cast<const float*>(eout.buf);
      for (size_t k = 0; k < xt_.size(); ++k) {
        xt_[k] += dt * vt[k];
      }
      rknn_outputs_release(exp_.ctx, 1, &eout);
    }
    tm.expert_ms = elapsed_ms(t_e0, Clock::now());

    // 4. Unnormalize [50, 6] actions
    out_actions_50x6.resize(kChunk * kActionDim);
    for (int t = 0; t < kChunk; ++t) {
      for (int j = 0; j < kActionDim; ++j) {
        out_actions_50x6[t * kActionDim + j] =
            xt_[t * kMaxActionDim + j] * (a_.action_std[j] + 1e-8f) + a_.action_mean[j];
      }
    }
    tm.infer_ms = elapsed_ms(t_all0, Clock::now());
    return true;
  }

  void print_debug_stats() const {
    auto stat = [](const char* nm, const std::vector<float>& v) {
      float mn = 1e30f, mx = -1e30f;
      double sum_abs = 0.0;
      int n_bad = 0;
      for (float x : v) {
        if (!std::isfinite(x)) { ++n_bad; continue; }
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        sum_abs += std::fabs(x);
      }
      std::printf("  [diag] %-10s n=%zu min=%.3f max=%.3f mean|x|=%.4f bad=%d\n",
                  nm, v.size(), mn, mx, sum_abs / std::max<size_t>(v.size(), 1), n_bad);
    };
    stat("top_tok", top_tok_);
    stat("wrist_tok", wrist_tok_);
    stat("kv_k", kv_k_);
    stat("kv_v", kv_v_);
  }

 private:
  RknnMod& vis_top_;
  RknnMod& vis_wrist_;
  RknnMod& pref_;
  RknnMod& exp_;
  const SmolVlaAssets& a_;
  std::vector<float> top_tok_;
  std::vector<float> wrist_tok_;
  std::vector<float> kv_k_;
  std::vector<float> kv_v_;
  std::vector<float> kv_k_nhwc_;
  std::vector<float> kv_v_nhwc_;
  std::vector<float> rc_pref_nhwc_;
  std::vector<float> rs_pref_nhwc_;
  std::vector<float> rc_self_nhwc_;
  std::vector<float> rs_self_nhwc_;
  std::vector<float> xt_;
};

int run_verify_e2e(SmolVla3CoreEngine& eng, const std::string& verify_path, int bench_runs) {
  std::ifstream f(verify_path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "[ERROR] Cannot open verify bin: %s\n", verify_path.c_str());
    return 1;
  }
  char magic[4]{};
  f.read(magic, 4);
  if (std::memcmp(magic, "SV4V", 4) != 0) {
    std::fprintf(stderr, "[ERROR] Bad verify magic\n");
    return 1;
  }
  std::vector<uint8_t> top_rgb(kImgSz * kImgSz * 3), wrist_rgb(kImgSz * kImgSz * 3);
  float qpos[6]{};
  std::vector<float> noise(kChunk * kMaxActionDim), ref_acts(kChunk * kActionDim);
  f.read(reinterpret_cast<char*>(top_rgb.data()), top_rgb.size());
  f.read(reinterpret_cast<char*>(wrist_rgb.data()), wrist_rgb.size());
  f.read(reinterpret_cast<char*>(qpos), 6 * sizeof(float));
  f.read(reinterpret_cast<char*>(noise.data()), noise.size() * sizeof(float));
  f.read(reinterpret_cast<char*>(ref_acts.data()), ref_acts.size() * sizeof(float));

  std::vector<float> pred;
  SmolVla3CoreEngine::Timings tm;
  if (!eng.predict_chunk(top_rgb.data(), wrist_rgb.data(), qpos, 0, 5, noise.data(), 0, false, pred, tm)) {
    std::fprintf(stderr, "[ERROR] E2E verify inference failed\n");
    return 1;
  }
  eng.print_debug_stats();
  double l1 = 0.0, mx = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < pred.size(); ++i) {
    double d = std::fabs(pred[i] - ref_acts[i]);
    l1 += d;
    if (d > mx) mx = d;
    dot += pred[i] * ref_acts[i];
    na += pred[i] * pred[i];
    nb += ref_acts[i] * ref_acts[i];
  }
  l1 /= static_cast<double>(pred.size());
  double cos_sim = dot / std::max(std::sqrt(na * nb), 1e-12);
  std::printf(
      "[VERIFY-E2E-SILICON] SmolVLA v4 (5-step FP16 3-Core) vs PyTorch FP32:\n"
      "  mean_l1=%.5f rad (%.3f deg) | max_abs=%.5f rad | cos=%.6f\n"
      "  first_run: vis=%.1fms pref=%.1fms exp5=%.1fms total=%.1fms\n",
      l1, l1 * 180.0 / 3.1415926535, mx, cos_sim, tm.vision_ms, tm.prefix_ms, tm.expert_ms, tm.infer_ms);

  std::vector<double> v_ms, p_ms, e_ms, t_ms;
  for (int i = 0; i < bench_runs; ++i) {
    eng.predict_chunk(top_rgb.data(), wrist_rgb.data(), qpos, i % 3, 5, noise.data(), 0, false, pred, tm);
    v_ms.push_back(tm.vision_ms);
    p_ms.push_back(tm.prefix_ms);
    e_ms.push_back(tm.expert_ms);
    t_ms.push_back(tm.infer_ms);
  }
  auto mean_of = [](const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / std::max<size_t>(v.size(), 1);
  };
  double rss = 0, hwm = 0;
  read_proc_mem_mb(rss, hwm);
  std::printf(
      "\n=== [RK3588 SMOLVLA V4 3-CORE BENCH (%d runs, num_steps=5)] ===\n"
      "  Vision (Core0 || Core1) : mean=%.2f ms\n"
      "  VLM Prefix (Core2)      : mean=%.2f ms\n"
      "  Expert 5-step (Core2)   : mean=%.2f ms\n"
      "  Total Chunk (50 steps)  : mean=%.2f ms (20 Hz budget = 2500.0 ms)\n"
      "  Process Memory          : VmRSS=%.2f MB | VmHWM=%.2f MB\n"
      "=================================================================\n",
      bench_runs, mean_of(v_ms), mean_of(p_ms), mean_of(e_ms), mean_of(t_ms), rss, hwm);
  return 0;
}

void handle_client(int cfd, SmolVla3CoreEngine& eng, int default_num_steps) {
  int flag = 1;
  ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
  std::printf("[SmolVLA-v4-RK3588] Client connected.\n");
  std::fflush(stdout);

  std::vector<uint8_t> top_jpg, wrist_jpg, top_rgb, wrist_rgb;
  std::vector<float> actions;
  uint64_t req_cnt = 0;

  while (true) {
    uint32_t hdr[4];
    if (!recv_exact(cfd, hdr, sizeof(hdr))) break;
    uint32_t magic = ntohl(hdr[0]);
    uint32_t meta_len = ntohl(hdr[1]);
    uint32_t top_len = ntohl(hdr[2]);
    uint32_t wrist_len = ntohl(hdr[3]);
    if (magic != kMagicReq || meta_len > 2 * 1024 * 1024 || top_len > 8 * 1024 * 1024 || wrist_len > 8 * 1024 * 1024) {
      std::fprintf(stderr, "[ERROR] Invalid VLA1 magic=0x%08x\n", magic);
      break;
    }

    auto t_tot0 = Clock::now();
    std::string meta(meta_len, '\0');
    top_jpg.resize(top_len);
    wrist_jpg.resize(wrist_len);
    if (!recv_exact(cfd, &meta[0], meta_len) ||
        !recv_exact(cfd, top_jpg.data(), top_len) ||
        !recv_exact(cfd, wrist_jpg.data(), wrist_len)) {
      break;
    }

    int obs_step_id = json_get_int(meta, "obs_step_id", 0);
    int explicit_tid = json_get_int(meta, "task_id", -1);
    std::string task_str = json_get_str(meta, "task", "");
    int task_id = map_task_to_id(task_str, explicit_tid);
    int num_steps = json_get_int(meta, "num_steps", default_num_steps);
    bool has_seed = json_has_non_null(meta, "noise_seed");
    int noise_seed = has_seed ? json_get_int(meta, "noise_seed", 0) : 0;
    float qpos[6]{};
    if (!json_get_float_array(meta, "qpos", qpos, 6)) {
      json_get_float_array(meta, "state", qpos, 6);
    }

    auto t_dec0 = Clock::now();
    int tw = 0, th = 0, ww = 0, wh = 0;
    if (!decode_jpeg_rgb(top_jpg, top_rgb, tw, th) || !decode_jpeg_rgb(wrist_jpg, wrist_rgb, ww, wh)) {
      std::fprintf(stderr, "[ERROR] JPEG decode failed\n");
      break;
    }
    ensure_rgb_512(top_rgb, tw, th);
    ensure_rgb_512(wrist_rgb, ww, wh);
    double decode_ms = elapsed_ms(t_dec0, Clock::now());

    SmolVla3CoreEngine::Timings tm;
    if (!eng.predict_chunk(top_rgb.data(), wrist_rgb.data(), qpos, task_id, num_steps,
                           nullptr, noise_seed, has_seed, actions, tm)) {
      std::fprintf(stderr, "[ERROR] SmolVLA v4 inference failed\n");
      break;
    }

    double total_ms = elapsed_ms(t_tot0, Clock::now());
    double rss_mb = 0.0, hwm_mb = 0.0;
    read_proc_mem_mb(rss_mb, hwm_mb);

    char resp_buf[512];
    std::snprintf(
        resp_buf, sizeof(resp_buf),
        "{\"obs_step_id\":%d,\"chunk_size\":%d,\"action_dim\":%d,\"task_id\":%d,\"num_steps\":%d,"
        "\"decode_ms\":%.2f,\"vision_ms\":%.2f,\"prefix_ms\":%.2f,\"expert_ms\":%.2f,"
        "\"infer_ms\":%.2f,\"server_total_ms\":%.2f,\"rss_mb\":%.2f,\"vmhwm_mb\":%.2f,"
        "\"backend\":\"rk3588_smolvla_v4_fp16\"}",
        obs_step_id, kChunk, kActionDim, task_id, num_steps,
        decode_ms, tm.vision_ms, tm.prefix_ms, tm.expert_ms,
        tm.infer_ms, total_ms, rss_mb, hwm_mb);
    std::string resp_json(resp_buf);

    uint32_t rhdr[3] = {
        htonl(kMagicResp),
        htonl(static_cast<uint32_t>(resp_json.size())),
        htonl(static_cast<uint32_t>(actions.size() * sizeof(float))),
    };
    if (!send_exact(cfd, rhdr, sizeof(rhdr)) ||
        !send_exact(cfd, resp_json.data(), resp_json.size()) ||
        !send_exact(cfd, actions.data(), actions.size() * sizeof(float))) {
      break;
    }

    ++req_cnt;
    if (req_cnt <= 3 || (req_cnt % 10 == 0)) {
      std::printf(
          "[req #%llu] tid=%d ns=%d | dec=%.1fms vis=%.1fms pref=%.1fms exp=%.1fms tot=%.1fms | RSS=%.1fMB HWM=%.1fMB\n",
          static_cast<unsigned long long>(req_cnt), task_id, num_steps,
          decode_ms, tm.vision_ms, tm.prefix_ms, tm.expert_ms, total_ms, rss_mb, hwm_mb);
      std::fflush(stdout);
    }
  }
  std::printf("[SmolVLA-v4-RK3588] Client disconnected after %llu requests.\n",
              static_cast<unsigned long long>(req_cnt));
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  std::string vis_path = "models/vision_encoder_fp16_rk3588.rknn";
  std::string pref_path = "models/vlm_prefix_fp16_rk3588.rknn";
  std::string exp_path = "models/action_expert_step_fp16_rk3588.rknn";
  std::string assets_path = "models/smolvla_v4_assets.bin";
  std::string verify_bin;
  int port = 5561;
  int default_num_steps = 5;
  int bench_runs = 5;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--vision" && i + 1 < argc) vis_path = argv[++i];
    else if (a == "--prefix" && i + 1 < argc) pref_path = argv[++i];
    else if (a == "--expert" && i + 1 < argc) exp_path = argv[++i];
    else if (a == "--assets" && i + 1 < argc) assets_path = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    else if (a == "--num_steps" && i + 1 < argc) default_num_steps = std::atoi(argv[++i]);
    else if (a == "--verify_bin" && i + 1 < argc) verify_bin = argv[++i];
    else if (a == "--runs" && i + 1 < argc) bench_runs = std::atoi(argv[++i]);
  }

  SmolVlaAssets assets;
  if (!assets.load(assets_path)) {
    std::fprintf(stderr, "[ERROR] Failed to load SmolVLA v4 assets from %s\n", assets_path.c_str());
    return 1;
  }
  std::printf("[init] Loaded SmolVLA v4 assets from %s (state_mean[0]=%.4f action_mean[0]=%.4f)\n",
              assets_path.c_str(), assets.state_mean[0], assets.action_mean[0]);

  RknnMod vis_top, vis_wrist, pref, exp;
  if (!vis_top.load("Vision-Top", vis_path, RKNN_NPU_CORE_0)) return 1;
  if (!vis_wrist.load("Vision-Wrist", vis_path, RKNN_NPU_CORE_1)) return 1;
  if (!pref.load("VLM-Prefix", pref_path, RKNN_NPU_CORE_2)) return 1;
  if (!exp.load("Action-Expert", exp_path, RKNN_NPU_CORE_2)) return 1;

  double rss = 0, hwm = 0;
  read_proc_mem_mb(rss, hwm);
  std::printf("[init] 3-Core SmolVLA v4 pinned (Core0=Top, Core1=Wrist, Core2=Prefix+Expert) | VmRSS=%.2fMB VmHWM=%.2fMB\n",
              rss, hwm);
  std::fflush(stdout);

  SmolVla3CoreEngine eng(vis_top, vis_wrist, pref, exp, assets);

  if (!verify_bin.empty()) {
    return run_verify_e2e(eng, verify_bin, bench_runs);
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
  std::printf("[SmolVLA-v4-RK3588] Listening on 0.0.0.0:%d (default_num_steps=%d)\n", port, default_num_steps);
  std::fflush(stdout);

  while (true) {
    int cfd = ::accept(srv_fd, nullptr, nullptr);
    if (cfd < 0) continue;
    handle_client(cfd, eng, default_num_steps);
    ::close(cfd);
  }
  ::close(srv_fd);
  return 0;
}
