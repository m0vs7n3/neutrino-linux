#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "engine_cpu.hpp"
#include "fv51_weights.hpp"
#include "vulkan_backend.hpp"

using namespace n2;

static double cos_sim(const float* a, const float* b, size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int main(int argc, char** argv) {
  const char* env_w = std::getenv("NEUTRINO_WEIGHTS");
  std::string wpath = argc > 1 ? argv[1] : (env_w ? env_w : "models/neutrino-2-mac.weights");
  FV51Weights w;
  std::string err;
  if (!w.load(wpath, err)) { std::printf("load failed: %s\n", err.c_str()); return 1; }
  VulkanBackend vk;
  if (!vk.init(w, err)) { std::printf("vk init failed: %s\n", err.c_str()); return 1; }
  std::printf("vk init: %s\n", vk.info().c_str());
  if (!vk.graph_init(w, 64, err)) { std::printf("graph init failed: %s\n", err.c_str()); return 1; }
  std::printf("graph init: %s\n", vk.graph_info().c_str());

  EngineCPU cpu;
  if (!cpu.init(&w, 64, 6, err)) { std::printf("cpu init failed: %s\n", err.c_str()); return 1; }

  const uint32_t V = w.cfg().unpadded_vocab_size;
  std::vector<uint32_t> toks = {0, 9707, 13};
  if (argc > 2) toks = {static_cast<uint32_t>(std::atoi(argv[2]))};
  bool all_ok = true;
  for (size_t i = 0; i < toks.size(); ++i) {
    std::vector<float> lg(V, 0.0f), lc(V, 0.0f);
    if (!vk.graph_step(w, toks[i], i, lg.data(), err)) { std::printf("graph step failed: %s\n", err.c_str()); return 1; }
    double gms = vk.graph_last_step_ms();
    auto c0 = std::chrono::steady_clock::now();
    if (!cpu.step(toks[i], lc.data(), err)) { std::printf("cpu step failed: %s\n", err.c_str()); return 1; }
    auto c1 = std::chrono::steady_clock::now();
    double cms = std::chrono::duration<double>(c1 - c0).count() * 1e3;
    float md = 0.0f; size_t arg = 0;
    for (uint32_t j = 0; j < V; ++j) { float d = std::fabs(lg[j] - lc[j]); if (d > md) { md = d; arg = j; } }
    // top-5 compare
    std::vector<uint32_t> idx(V); std::iota(idx.begin(), idx.end(), 0);
    std::vector<uint32_t> idx2 = idx;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
    std::partial_sort(idx2.begin(), idx2.begin() + 5, idx2.end(), [&](uint32_t a, uint32_t b) { return lc[a] > lc[b]; });
    bool top_eq = (idx[0] == idx2[0]);
    double cs = cos_sim(lg.data(), lc.data(), V);
    std::printf("step %zu tok %u: maxdiff %.3e (argmax %zu gpu %.4f cpu %.4f) cos %.7f top1eq %d | graph %.2f ms cpu %.1f ms\n",
                i, toks[i], md, arg, lg[arg], lc[arg], cs, top_eq ? 1 : 0, gms, cms);
    std::printf("  gpu top5:");
    for (int k = 0; k < 5; ++k) std::printf(" %u(%.3f)", idx[k], lg[idx[k]]);
    std::printf("\n  cpu top5:");
    for (int k = 0; k < 5; ++k) std::printf(" %u(%.3f)", idx2[k], lc[idx2[k]]);
    std::printf("\n");
    // The Vulkan graph uses compressed K4/V2 global KV (approximate relative to
    // the fp32 CPU reference); require identical greedy argmax and high cosine.
    if (!top_eq || cs < 0.998 || md > 3.0f) all_ok = false;
  }
  std::printf("%s\n", all_ok ? "GRAPH PARITY PASS (compressed-KV tolerance)" : "GRAPH PARITY FAIL");
  return all_ok ? 0 : 1;
}
