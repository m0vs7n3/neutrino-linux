#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <sys/resource.h>

#include "engine_cpu.hpp"
#include "fv51_weights.hpp"
#include "vulkan_backend.hpp"

namespace {

long peak_rss_kb() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_maxrss;
}

void print_top(const float* logits, uint32_t V, int k = 8) {
  std::vector<int> idx(V);
  for (uint32_t i = 0; i < V; ++i) idx[i] = static_cast<int>(i);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
    return logits[a] > logits[b];
  });
  for (int i = 0; i < k; ++i) {
    std::printf("  %d: tok=%d logit=%.4f\n", i, idx[i], logits[idx[i]]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* env_w = std::getenv("NEUTRINO_WEIGHTS");
  std::string weights = env_w ? env_w : "models/neutrino-2-mac.weights";
  uint32_t ctx = 8192;
  uint32_t threads = 8;
  int bench = 0;
  bool want_logits = true;
  std::string backend = "auto";
  std::vector<uint32_t> tokens;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--ctx" && i + 1 < argc) ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--threads" && i + 1 < argc) threads = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--bench" && i + 1 < argc) bench = std::stoi(argv[++i]);
    else if (a == "--no-logits") want_logits = false;
    else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--tokens" && i + 1 < argc) {
      std::string s = argv[++i];
      for (size_t p = 0; p < s.size();) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        tokens.push_back(static_cast<uint32_t>(std::stoul(s.substr(p, q - p))));
        p = q + 1;
      }
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }

  using clock = std::chrono::steady_clock;
  n2::FV51Weights w;
  std::string err;
  auto t0 = clock::now();
  if (!w.load(weights, err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  n2::EngineCPU eng;
  std::unique_ptr<n2::VulkanBackend> vk;
  std::string backend_info = "CPU";
  if (backend == "vulkan" || backend == "auto") {
    vk = std::make_unique<n2::VulkanBackend>();
    std::string verr;
    auto v0 = clock::now();
    if (vk->init(w, verr, backend == "vulkan")) {
      backend_info = vk->info();
    } else if (backend == "vulkan") {
      std::fprintf(stderr, "vulkan init failed: %s\n", verr.c_str());
      return 1;
    } else {
      backend_info = "CPU (vulkan unavailable: " + verr + ")";
      vk.reset();
    }
    auto v1 = clock::now();
    std::fprintf(stderr, "vulkan init %.2f s\n", std::chrono::duration<double>(v1 - v0).count());
  }
  if (vk) eng.set_vulkan(vk.get(), backend == "vulkan");   // before init(), which starts the graph
  if (!eng.init(&w, ctx, threads, err)) {
    std::fprintf(stderr, "init failed: %s\n", err.c_str());
    return 1;
  }
  if (!eng.graph_error().empty()) std::fprintf(stderr, "no GPU graph, slow hybrid path: %s\n", eng.graph_error().c_str());
  auto t1 = clock::now();
  std::printf("Loaded %s (ctx=%u threads=%u kv=%.1f MiB backend=%s: %s) in %.2f s\n", weights.c_str(), ctx,
              threads, eng.kv_bytes() / 1048576.0, backend.c_str(), backend_info.c_str(),
              std::chrono::duration<double>(t1 - t0).count());

  if (bench > 0) {
    std::vector<float> logits(w.cfg().unpadded_vocab_size);
    std::string e;
    auto w0 = clock::now();
    if (!eng.step(0, nullptr, e)) {
      std::fprintf(stderr, "warmup step failed: %s\n", e.c_str());
      return 1;
    }
    eng.reset();
    auto w1 = clock::now();
    for (int i = 0; i < bench; ++i) {
      if (!eng.step(0, logits.data(), e)) {
        std::fprintf(stderr, "bench step failed: %s\n", e.c_str());
        return 1;
      }
    }
    auto w2 = clock::now();
    double sec = std::chrono::duration<double>(w2 - w1).count();
    std::printf("bench: %d steps, %.3f s, %.3f tok/s (%.2f ms/tok, warmup %.2f s), peak RSS %.0f MiB\n",
                bench, sec, bench / sec, sec / bench * 1000.0,
                std::chrono::duration<double>(w1 - w0).count(), peak_rss_kb() / 1024.0);
    return 0;
  }

  if (tokens.empty()) {
    std::printf("No --tokens supplied; use --tokens 1,2,3 or --bench N\n");
    return 0;
  }
  std::vector<float> logits(w.cfg().unpadded_vocab_size);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool last = (i + 1 == tokens.size());
    std::string e;
    auto s0 = clock::now();
    if (!eng.step(tokens[i], (last && want_logits) ? logits.data() : nullptr, e)) {
      std::fprintf(stderr, "step failed at token %zu: %s\n", i, e.c_str());
      return 1;
    }
    auto s1 = clock::now();
    std::printf("token[%zu]=%u pos=%u %.2f ms%s\n", i, tokens[i], eng.pos() - 1,
                std::chrono::duration<double>(s1 - s0).count() * 1000.0,
                (vk && i + 1 == tokens.size()) ? (" [gpu_wait=" + std::to_string(vk->wait_ms_total()) + "ms batches=" + std::to_string(vk->batch_count()) + "]").c_str() : "");
  }
  if (want_logits) {
    std::printf("Top logits after %zu prompt tokens:\n", tokens.size());
    print_top(logits.data(), w.cfg().unpadded_vocab_size, 8);
  }
  std::printf("peak RSS %.0f MiB\n", peak_rss_kb() / 1024.0);
  return 0;
}
