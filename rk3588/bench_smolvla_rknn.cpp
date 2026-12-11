// RK3588 3-Core Pinned SmolVLA Smoke Benchmark (RKNN C API)
//
// Core allocation (based on W7 explicit core-pinning measurement):
//   - Core 0 (RKNN_NPU_CORE_0): vision_encoder context #0 (`top_cam`)
//   - Core 1 (RKNN_NPU_CORE_1): vision_encoder context #1 (`wrist_cam`) -> parallel dual-cam!
//   - Core 2 (RKNN_NPU_CORE_2): vlm_prefix + action_expert_step (10-step Flow Matching loop)
//
// Measures W6-style 4-part memory ledger (weight / internal / dma / VmHWM)
// and per-stage latency (vision_parallel_ms, prefix_ms, expert_10steps_ms, total_chunk_ms).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "rknn_api.h"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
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

struct RknnModule {
  std::string name;
  rknn_context ctx = 0;
  rknn_input_output_num io_num{};
  std::vector<rknn_tensor_attr> in_attrs;
  std::vector<rknn_tensor_attr> out_attrs;
  std::vector<std::vector<uint8_t>> in_bufs;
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
      std::fprintf(stderr, "[WARN] rknn_set_core_mask(%s, %d) ret=%d\n", label.c_str(),
                   static_cast<int>(core), ret);
    }
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &mem_size, sizeof(mem_size));

    in_attrs.resize(io_num.n_input);
    in_bufs.resize(io_num.n_input);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
      in_attrs[i].index = i;
      rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(rknn_tensor_attr));
      size_t bytes = (in_attrs[i].type == RKNN_TENSOR_UINT8)
                         ? static_cast<size_t>(in_attrs[i].n_elems)
                         : static_cast<size_t>(in_attrs[i].n_elems) * sizeof(float);
      in_bufs[i].assign(bytes, 0);
    }
    out_attrs.resize(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      out_attrs[i].index = i;
      rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr));
    }

    std::printf(
        "[load] %-14s core=%d in=%u out=%u weight=%.2fMB internal=%.2fMB dma=%.2fMB\n",
        name.c_str(), static_cast<int>(core), io_num.n_input, io_num.n_output,
        mem_size.total_weight_size / 1048576.0, mem_size.total_internal_size / 1048576.0,
        mem_size.total_dma_allocated_size / 1048576.0);
    return true;
  }

  bool run_once() {
    std::vector<rknn_input> inputs(io_num.n_input);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
      std::memset(&inputs[i], 0, sizeof(rknn_input));
      inputs[i].index = i;
      inputs[i].buf = in_bufs[i].data();
      inputs[i].size = static_cast<uint32_t>(in_bufs[i].size());
      inputs[i].type = (in_attrs[i].type == RKNN_TENSOR_UINT8) ? RKNN_TENSOR_UINT8 : RKNN_TENSOR_FLOAT32;
      inputs[i].fmt = in_attrs[i].fmt;
      inputs[i].pass_through = 0;
    }
    if (rknn_inputs_set(ctx, io_num.n_input, inputs.data()) < 0) return false;
    if (rknn_run(ctx, nullptr) < 0) return false;
    std::vector<rknn_output> outputs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      std::memset(&outputs[i], 0, sizeof(rknn_output));
      outputs[i].index = i;
      outputs[i].want_float = 1;
    }
    if (rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr) < 0) return false;
    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
    return true;
  }

  ~RknnModule() {
    if (ctx) rknn_destroy(ctx);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s <vision.rknn> <vlm_prefix.rknn> <action_expert.rknn> [rounds=10] [flow_steps=10]\n",
                 argv[0]);
    return 2;
  }
  const std::string vis_path = argv[1];
  const std::string pref_path = argv[2];
  const std::string exp_path = argv[3];
  const int rounds = (argc >= 5) ? std::atoi(argv[4]) : 10;
  const int flow_steps = (argc >= 6) ? std::atoi(argv[5]) : 10;

  double rss0 = 0.0, hwm0 = 0.0;
  read_proc_mem_mb(rss0, hwm0);

  RknnModule vis_top, vis_wrist, vlm_pref, act_exp;
  if (!vis_top.load("vision_top", vis_path, RKNN_NPU_CORE_0)) return 1;
  if (!vis_wrist.load("vision_wrist", vis_path, RKNN_NPU_CORE_1)) return 1;
  if (!vlm_pref.load("vlm_prefix", pref_path, RKNN_NPU_CORE_2)) return 1;
  if (!act_exp.load("action_expert", exp_path, RKNN_NPU_CORE_2)) return 1;

  // Warmup 2 rounds (with per-stage diagnostics)
  for (int w = 0; w < 2; ++w) {
    bool ok0 = false, ok1 = false;
    std::thread t0([&] { ok0 = vis_top.run_once(); });
    std::thread t1([&] { ok1 = vis_wrist.run_once(); });
    t0.join();
    t1.join();
    std::printf("[warmup %d] vision_top=%d vision_wrist=%d\n", w, ok0, ok1);
    std::fflush(stdout);
    bool ok_p = vlm_pref.run_once();
    std::printf("[warmup %d] vlm_prefix=%d\n", w, ok_p);
    std::fflush(stdout);
    bool ok_e = act_exp.run_once();
    std::printf("[warmup %d] action_expert=%d\n", w, ok_e);
    std::fflush(stdout);
    if (!ok0 || !ok1 || !ok_p || !ok_e) {
      std::fprintf(stderr, "[ERROR] Warmup failed (vis=%d/%d pref=%d exp=%d)\n", ok0, ok1, ok_p, ok_e);
      return 1;
    }
    for (int s = 1; s < flow_steps; ++s) {
      if (!act_exp.run_once()) return 1;
    }
  }

  double sum_vis = 0.0, sum_pref = 0.0, sum_exp = 0.0, sum_tot = 0.0;
  for (int r = 0; r < rounds; ++r) {
    auto t0 = Clock::now();
    bool ok0 = false, ok1 = false;
    std::thread th0([&] { ok0 = vis_top.run_once(); });
    std::thread th1([&] { ok1 = vis_wrist.run_once(); });
    th0.join();
    th1.join();
    auto t1 = Clock::now();
    bool ok_p = vlm_pref.run_once();
    auto t2 = Clock::now();
    bool ok_e = true;
    for (int s = 0; s < flow_steps; ++s) {
      ok_e = ok_e && act_exp.run_once();
    }
    auto t3 = Clock::now();
    if (!ok0 || !ok1 || !ok_p || !ok_e) {
      std::fprintf(stderr, "[ERROR] Round %d failed\n", r);
      return 1;
    }
    double ms_v = elapsed_ms(t0, t1);
    double ms_p = elapsed_ms(t1, t2);
    double ms_e = elapsed_ms(t2, t3);
    double ms_t = elapsed_ms(t0, t3);
    sum_vis += ms_v;
    sum_pref += ms_p;
    sum_exp += ms_e;
    sum_tot += ms_t;
    std::printf("[round %02d] vis_2cam_par=%.2fms prefix=%.2fms expert_%dstep=%.2fms total=%.2fms\n",
                r, ms_v, ms_p, flow_steps, ms_e, ms_t);
  }

  double rss_end = 0.0, hwm_end = 0.0;
  read_proc_mem_mb(rss_end, hwm_end);
  double npu_total_mb =
      (vis_top.mem_size.total_weight_size + vis_top.mem_size.total_internal_size +
       vis_wrist.mem_size.total_weight_size + vis_wrist.mem_size.total_internal_size +
       vlm_pref.mem_size.total_weight_size + vlm_pref.mem_size.total_internal_size +
       act_exp.mem_size.total_weight_size + act_exp.mem_size.total_internal_size) /
      1048576.0;

  std::printf(
      "\n=== SMOLVLA RK3588 3-CORE SMOKE SUMMARY (mean over %d rounds) ===\n"
      "  vision_2cam_parallel (Core 0+1): %.2f ms\n"
      "  vlm_prefix           (Core 2)  : %.2f ms\n"
      "  action_expert x%02d    (Core 2)  : %.2f ms\n"
      "  TOTAL CHUNK LATENCY            : %.2f ms (async budget @20Hz 40%% queue = 1000 ms)\n"
      "  NPU weight+internal sum        : %.2f MB\n"
      "  Process VmRSS / VmHWM          : %.2f / %.2f MB (budget <= 2500 MB)\n",
      rounds, sum_vis / rounds, sum_pref / rounds, flow_steps, sum_exp / rounds, sum_tot / rounds,
      npu_total_mb, rss_end, hwm_end);
  return 0;
}
