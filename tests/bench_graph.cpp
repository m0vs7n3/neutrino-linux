#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sys/resource.h>

#include "engine_cpu.hpp"
#include "fv51_weights.hpp"
#include "vulkan_backend.hpp"

using namespace n2;
int main(int argc, char** argv) {
  uint32_t max_seq = argc > 1 ? std::atoi(argv[1]) : 1024;
  uint32_t nfill = argc > 2 ? std::atoi(argv[2]) : 0;
  uint32_t ndec = argc > 3 ? std::atoi(argv[3]) : 10;
  uint32_t start_pos = argc > 4 ? std::atoi(argv[4]) : 0;
  if (max_seq < 2 || max_seq > 1048576u) { std::printf("invalid ctx %u (allowed 2..1048576)\n", max_seq); return 2; }
  if (ndec == 0) { std::printf("ndec must be >= 1\n"); return 2; }
  FV51Weights w; std::string err;
  const char* env_w = std::getenv("NEUTRINO_WEIGHTS");
  std::string wp = env_w ? env_w : "models/neutrino-2-mac.weights";
  if (!w.load(wp, err)) { std::printf("load: %s\n", err.c_str()); return 1; }
  VulkanBackend vk;
  if (!vk.init(w, err)) { std::printf("vk init: %s\n", err.c_str()); return 1; }
  auto g0 = std::chrono::steady_clock::now();
  if (!vk.graph_init(w, max_seq, err)) { std::printf("graph init: %s\n", err.c_str()); return 1; }
  auto g1 = std::chrono::steady_clock::now();
  std::printf("graph init %.2fs: %s\n", std::chrono::duration<double>(g1-g0).count(), vk.graph_info().c_str());
  std::vector<float> logits(200058);
  auto step = [&](uint32_t tok, uint32_t pos, bool want_logits = true) {
    if (!vk.graph_step(w, tok, pos, want_logits ? logits.data() : nullptr, err)) {
      std::printf("step: %s\n", err.c_str()); std::exit(1);
    }
  };
  uint32_t pos = start_pos;
  uint32_t warmup = 2;
  if (uint64_t(pos) + nfill + warmup + ndec > max_seq) warmup = 0;
  if (uint64_t(pos) + nfill + warmup + ndec > max_seq) {
    std::printf("context overflow: start_pos=%u nfill=%u warmup=%u ndec=%u > max_seq=%u\n",
                pos, nfill, warmup, ndec, max_seq);
    return 2;
  }
  // Fill context (prefill) without logits, matching prompt processing in the engine.
  auto p0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < nfill; ++i) step(100 + (i % 50), pos++, false);
  auto p1 = std::chrono::steady_clock::now();
  if (nfill) std::printf("prefill %u tokens: %.2f s -> %.2f tok/s (gpu last %.1f ms)\n", nfill,
      std::chrono::duration<double>(p1-p0).count(), nfill / std::chrono::duration<double>(p1-p0).count(), vk.graph_last_step_ms());
  // warmup
  for (uint32_t i = 0; i < warmup; ++i) step(7, pos++);
  auto d0 = std::chrono::steady_clock::now();
  std::vector<double> each;
  for (uint32_t i = 0; i < ndec; ++i) { step(7 + (i % 3), pos++); each.push_back(vk.graph_last_step_ms()); }
  auto d1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(d1-d0).count();
  double sum = 0; for (double v : each) sum += v;
  std::printf("decode %u tokens at ctx=%u: %.3f s -> %.2f tok/s | gpu avg %.1f ms min %.1f max %.1f\n",
              ndec, pos-ndec, sec, ndec / sec, sum / ndec, *std::min_element(each.begin(), each.end()), *std::max_element(each.begin(), each.end()));
  struct rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  std::printf("peak_rss_mib %.1f\n", ru.ru_maxrss / 1024.0);
  return 0;
}
