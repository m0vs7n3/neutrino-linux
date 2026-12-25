#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "engine_cpu.hpp"
#include "fv51_weights.hpp"
#include "vulkan_backend.hpp"

// Opaque engine handle for the Python frontend (ctypes).
struct N2Engine {
  n2::FV51Weights weights;
  std::unique_ptr<n2::VulkanBackend> vk;
  n2::EngineCPU engine;
  std::string last_error;
  int backend = 0;  // 0 = CPU, 1 = Vulkan Aurora
  std::string backend_info;
};

static N2Engine* create_impl(const char* weights_path, uint32_t max_seq, uint32_t n_threads,
                             int use_vulkan, char* errbuf, size_t errlen) {
  auto* h = new N2Engine();
  std::string err;
  if (!h->weights.load(weights_path ? weights_path : "", err)) {
    h->last_error = err;
    if (errbuf && errlen) std::snprintf(errbuf, errlen, "%s", err.c_str());
    delete h;
    return nullptr;
  }
  // Allocate the Vulkan weight/KV-global state before the CPU KV vectors so
  // large-context requests (e.g. 32K) don't fragment unified memory.
  if (use_vulkan) {
    auto vk = std::make_unique<n2::VulkanBackend>();
    if (vk->init(h->weights, err)) {
      h->backend_info = vk->info();
      h->backend = 1;
      h->vk = std::move(vk);
    } else if (use_vulkan == 1) {
      h->last_error = "vulkan init failed: " + err;
      if (errbuf && errlen) std::snprintf(errbuf, errlen, "%s", h->last_error.c_str());
      delete h;
      return nullptr;
    } else {
      h->backend_info = "CPU (Vulkan unavailable: " + err + ")";
      h->backend = 0;
    }
  } else {
    h->backend_info = "CPU";
    h->backend = 0;
  }
  if (h->vk) h->engine.set_vulkan(h->vk.get());
  if (!h->engine.init(&h->weights, max_seq, n_threads, err)) {
    h->last_error = err;
    if (errbuf && errlen) std::snprintf(errbuf, errlen, "%s", err.c_str());
    delete h;
    return nullptr;
  }
  if (errbuf && errlen) errbuf[0] = '\0';
  return h;
}

extern "C" {

N2Engine* n2_create(const char* weights_path, uint32_t max_seq, uint32_t n_threads,
                    char* errbuf, size_t errlen) {
  return create_impl(weights_path, max_seq, n_threads, 0, errbuf, errlen);
}

// use_vulkan: 0 = CPU, 1 = require Vulkan, 2 = try Vulkan then fall back to CPU.
N2Engine* n2_create_backend(const char* weights_path, uint32_t max_seq, uint32_t n_threads,
                            int use_vulkan, char* errbuf, size_t errlen) {
  return create_impl(weights_path, max_seq, n_threads, use_vulkan, errbuf, errlen);
}

void n2_destroy(N2Engine* h) { delete h; }

void n2_reset(N2Engine* h) {
  if (h) h->engine.reset();
}

uint32_t n2_pos(N2Engine* h) { return h ? h->engine.pos() : 0; }

uint32_t n2_max_seq(N2Engine* h) { return h ? h->engine.max_seq() : 0; }

uint64_t n2_kv_bytes(N2Engine* h) { return h ? h->engine.kv_bytes() : 0; }

int n2_backend(N2Engine* h) { return h ? h->backend : -1; }

const char* n2_backend_info(N2Engine* h) { return h ? h->backend_info.c_str() : "null"; }

int n2_step(N2Engine* h, uint32_t token, float* logits) {
  if (!h) return -1;
  std::string err;
  if (!h->engine.step(token, logits, err)) {
    h->last_error = err;
    return -1;
  }
  return 0;
}

const char* n2_last_error(N2Engine* h) {
  if (!h) return "null engine";
  return h->last_error.c_str();
}

}  // extern "C"
