#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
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

constexpr const char* kVersion = "0.3.0";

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

void print_usage(std::FILE* out) {
  std::fprintf(out,
      "Usage: neutrino_cpu [OPTIONS]\n"
      "Native low-level Neutrino-2 CLI (CPU or Vulkan backend).\n\n"
      "Options:\n"
      "  --weights PATH   model weights file (default: $NEUTRINO_WEIGHTS, else\n"
      "                   $NEUTRINO_ROOT/models/neutrino-2-mac.weights, else\n"
      "                   ./models/neutrino-2-mac.weights)\n"
      "  --ctx N          KV context length (default 8192, minimum 2)\n"
      "  --threads N      CPU worker threads (default 8, minimum 1)\n"
      "  --backend MODE   auto | cpu | vulkan (default auto)\n"
      "  --tokens LIST    comma-separated token IDs (required unless --bench)\n"
      "  --bench N        run N benchmark steps after warmup (N >= 1)\n"
      "  --no-logits      skip printing top logits after --tokens\n"
      "  -h, --help       print this help and exit\n"
      "  --version        print version and exit\n");
}

bool parse_u32(const std::string& s, uint32_t min_value, const std::string& flag,
               uint32_t& out, std::string& err) {
  if (s.empty() || s[0] == '-') {
    err = "invalid " + flag + " value '" + s + "' (expected integer >= " +
          std::to_string(min_value) + ")";
    return false;
  }
  errno = 0;
  char* end = nullptr;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno == ERANGE || end == s.c_str() || *end != '\0' || v > UINT32_MAX) {
    err = "invalid " + flag + " value '" + s + "' (expected integer >= " +
          std::to_string(min_value) + ")";
    return false;
  }
  if (v < min_value) {
    err = "invalid " + flag + " value '" + s + "' (expected integer >= " +
          std::to_string(min_value) + ")";
    return false;
  }
  out = static_cast<uint32_t>(v);
  return true;
}

bool parse_tokens(const std::string& s, std::vector<uint32_t>& tokens, std::string& err) {
  if (s.empty()) {
    err = "invalid --tokens value '' (expected comma-separated token IDs)";
    return false;
  }
  for (size_t p = 0; p < s.size();) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    std::string part = s.substr(p, q - p);
    uint32_t tid = 0;
    if (!parse_u32(part, 0, "--tokens item", tid, err)) return false;
    tokens.push_back(tid);
    if (q == s.size()) break;
    p = q + 1;
    if (p == s.size()) {
      err = "invalid --tokens value '" + s + "' (trailing comma)";
      return false;
    }
  }
  return true;
}

std::string default_weights_path() {
  if (const char* env_w = std::getenv("NEUTRINO_WEIGHTS"); env_w && *env_w) return env_w;
  if (const char* env_r = std::getenv("NEUTRINO_ROOT"); env_r && *env_r) {
    std::string root = env_r;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    return root + "/models/neutrino-2-mac.weights";
  }
  return "models/neutrino-2-mac.weights";
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights = default_weights_path();
  uint32_t ctx = 8192;
  uint32_t threads = 8;
  uint32_t bench = 0;
  bool want_logits = true;
  std::string backend = "auto";
  std::vector<uint32_t> tokens;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage(stdout);
      return 0;
    }
    if (a == "--version") {
      std::printf("neutrino_cpu %s\n", kVersion);
      return 0;
    }
    if (a == "--no-logits") {
      want_logits = false;
      continue;
    }
    if (a == "--weights" || a == "--ctx" || a == "--threads" || a == "--backend" ||
        a == "--tokens" || a == "--bench") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s requires a value\nTry 'neutrino_cpu --help'.\n",
                     a.c_str());
        return 2;
      }
      std::string v = argv[++i];
      std::string err;
      if (a == "--weights") {
        if (v.empty()) {
          std::fprintf(stderr, "error: invalid --weights value '' (expected path)\n");
          return 2;
        }
        weights = v;
      } else if (a == "--ctx") {
        if (!parse_u32(v, 2, a, ctx, err)) {
          std::fprintf(stderr, "error: %s\n", err.c_str());
          return 2;
        }
      } else if (a == "--threads") {
        if (!parse_u32(v, 1, a, threads, err)) {
          std::fprintf(stderr, "error: %s\n", err.c_str());
          return 2;
        }
      } else if (a == "--backend") {
        if (v != "auto" && v != "cpu" && v != "vulkan") {
          std::fprintf(stderr,
                       "error: invalid --backend value '%s' (expected auto, cpu, or vulkan)\n",
                       v.c_str());
          return 2;
        }
        backend = v;
      } else if (a == "--tokens") {
        if (!parse_tokens(v, tokens, err)) {
          std::fprintf(stderr, "error: %s\n", err.c_str());
          return 2;
        }
      } else if (a == "--bench") {
        if (!parse_u32(v, 1, a, bench, err)) {
          std::fprintf(stderr, "error: %s\n", err.c_str());
          return 2;
        }
      }
      continue;
    }
    std::fprintf(stderr, "error: unknown argument: %s\nTry 'neutrino_cpu --help'.\n", a.c_str());
    return 2;
  }

  if (bench == 0 && tokens.empty()) {
    std::fprintf(stderr,
                 "error: --tokens ID,ID,... or --bench N is required\n"
                 "Try 'neutrino_cpu --help'.\n");
    return 2;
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
    for (uint32_t i = 0; i < bench; ++i) {
      if (!eng.step(0, logits.data(), e)) {
        std::fprintf(stderr, "bench step failed: %s\n", e.c_str());
        return 1;
      }
    }
    auto w2 = clock::now();
    double sec = std::chrono::duration<double>(w2 - w1).count();
    std::printf("bench: %u steps, %.3f s, %.3f tok/s (%.2f ms/tok, warmup %.2f s), peak RSS %.0f MiB\n",
                bench, sec, bench / sec, sec / bench * 1000.0,
                std::chrono::duration<double>(w1 - w0).count(), peak_rss_kb() / 1024.0);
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
