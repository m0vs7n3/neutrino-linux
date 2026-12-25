#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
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

static void set_err(char* errbuf, size_t errlen, const std::string& msg) {
  if (errbuf && errlen) std::snprintf(errbuf, errlen, "%s", msg.c_str());
}

static N2Engine* create_impl(const char* weights_path, uint32_t max_seq, uint32_t n_threads,
                             int use_vulkan, char* errbuf, size_t errlen) {
  try {
    auto h = std::make_unique<N2Engine>();
    std::string err;
    if (!h->weights.load(weights_path ? weights_path : "", err)) {
      set_err(errbuf, errlen, err);
      return nullptr;
    }
    // Allocate the Vulkan weight/KV-global state before the CPU KV vectors so
    // large-context requests (e.g. 32K) don't fragment unified memory.
    if (use_vulkan) {
      auto vk = std::make_unique<n2::VulkanBackend>();
      if (vk->init(h->weights, err, use_vulkan == 1)) {
        h->backend_info = vk->info();
        h->backend = 1;
        h->vk = std::move(vk);
      } else if (use_vulkan == 1) {
        set_err(errbuf, errlen, "vulkan init failed: " + err);
        return nullptr;
      } else {
        h->backend_info = "CPU (Vulkan unavailable: " + err + ")";
        h->backend = 0;
      }
    } else {
      h->backend_info = "CPU";
      h->backend = 0;
    }
    if (h->vk) h->engine.set_vulkan(h->vk.get(), use_vulkan == 1);
    if (!h->engine.init(&h->weights, max_seq, n_threads, err)) {
      set_err(errbuf, errlen, err);
      return nullptr;
    }
    if (!h->engine.graph_error().empty())
      h->backend_info += " [slow hybrid path, no GPU graph: " + h->engine.graph_error() + "]";
    if (errbuf && errlen) errbuf[0] = '\0';
    return h.release();
  } catch (const std::exception& e) {
    set_err(errbuf, errlen, std::string("native exception: ") + e.what());
    return nullptr;
  } catch (...) {
    set_err(errbuf, errlen, "unknown native exception");
    return nullptr;
  }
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

void n2_destroy(N2Engine* h) {
  try { delete h; } catch (...) {}
}

void n2_reset(N2Engine* h) {
  try { if (h) h->engine.reset(); } catch (const std::exception& e) {
    if (h) h->last_error = std::string("reset failed: ") + e.what();
  } catch (...) {
    if (h) h->last_error = "reset failed: unknown native exception";
  }
}

uint32_t n2_pos(N2Engine* h) {
  try { return h ? h->engine.pos() : 0; } catch (...) { return 0; }
}

uint32_t n2_max_seq(N2Engine* h) {
  try { return h ? h->engine.max_seq() : 0; } catch (...) { return 0; }
}

int n2_save_state(N2Engine* h) {
  if (!h) return -1;
  try {
    std::string err;
    if (!h->engine.save_state(err)) {
      h->last_error = err;
      return -1;
    }
    return 0;
  } catch (const std::exception& e) {
    h->last_error = std::string("save_state failed: ") + e.what();
    return -1;
  } catch (...) {
    h->last_error = "save_state failed: unknown native exception";
    return -1;
  }
}

int n2_restore_state(N2Engine* h) {
  if (!h) return -1;
  try {
    std::string err;
    if (!h->engine.restore_state(err)) {
      h->last_error = err;
      return -1;
    }
    return 0;
  } catch (const std::exception& e) {
    h->last_error = std::string("restore_state failed: ") + e.what();
    return -1;
  } catch (...) {
    h->last_error = "restore_state failed: unknown native exception";
    return -1;
  }
}

int n2_has_saved_state(N2Engine* h) {
  try { return h && h->engine.has_saved_state() ? 1 : 0; } catch (...) { return 0; }
}

uint32_t n2_saved_pos(N2Engine* h) {
  try { return h ? h->engine.saved_pos() : 0; } catch (...) { return 0; }
}

uint64_t n2_kv_bytes(N2Engine* h) {
  try { return h ? h->engine.kv_bytes() : 0; } catch (...) { return 0; }
}

int n2_backend(N2Engine* h) { return h ? h->backend : -1; }

const char* n2_backend_info(N2Engine* h) { return h ? h->backend_info.c_str() : "null"; }

int n2_step(N2Engine* h, uint32_t token, float* logits) {
  if (!h) return -1;
  try {
    std::string err;
    if (!h->engine.step(token, logits, err)) {
      h->last_error = err;
      return -1;
    }
    return 0;
  } catch (const std::exception& e) {
    h->last_error = std::string("step failed: ") + e.what();
    return -1;
  } catch (...) {
    h->last_error = "step failed: unknown native exception";
    return -1;
  }
}

const char* n2_last_error(N2Engine* h) {
  if (!h) return "null engine";
  return h->last_error.c_str();
}

}  // extern "C"
