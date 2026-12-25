#pragma once

#include <cstdint>
#include <string>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "fv51_weights.hpp"

namespace n2 {

// Vulkan Aurora compute backend. Needed weight tensors are uploaded once into
// a few storage-buffer chunks (maxStorageBufferRange is ~2 GiB); the host
// orchestrates small vector ops on the CPU and batches the large matvecs on
// the GPU. Scratch and output buffers are persistently mapped unified memory.
class VulkanBackend {
 public:
  VulkanBackend();
  ~VulkanBackend();
  VulkanBackend(const VulkanBackend&) = delete;
  VulkanBackend& operator=(const VulkanBackend&) = delete;

  // Without allow_software, a software driver such as llvmpipe is refused: it is slower than the CPU path.
  bool init(const FV51Weights& w, std::string& err, bool allow_software = true);
  void shutdown();
  bool ok() const { return ok_; }
  const std::string& info() const { return info_; }
  uint64_t weight_bytes() const { return weight_bytes_; }
  double wait_ms_total() const { return wait_ms_total_; }
  uint64_t batch_count() const { return batch_count_; }
  void reset_stats() { wait_ms_total_ = 0.0; batch_count_ = 0; }

  bool attn_projections(const LayerWeights& lw, const float* x_all, uint32_t n_channels,
                        uint32_t xch_k, uint32_t xch_v,
                        float* q_raw, float* og_raw, float* rel_raw,
                        float* k_raw, float* v_raw, std::string& err);
  bool oproj(const LayerWeights& lw, const float* o_rot, float* o_raw, std::string& err);
  bool moe_gu(const LayerWeights& lw, const float* x_rot, const uint32_t* experts,
              const uint32_t* r_gu, const uint32_t* off_gu, std::string& err);
  bool moe_dn(const LayerWeights& lw, const float* dn_rot8, const uint32_t* experts,
              const uint32_t* r_dn, const uint32_t* off_dn, std::string& err);
  // Writes raw head rows t1/t2/t3 to out_floats()[0 .. n4+n3+nt-1].
  bool lm_head_raw(const FV51Weights& w, const float* xr, std::string& err);
  const float* out_floats() const { return out_map_; }
  // Full GPU-resident token graph (single command buffer per token).
  bool graph_init(const FV51Weights& w, uint32_t max_seq, std::string& err);
  bool graph_step(const FV51Weights& w, uint32_t token_id, uint32_t pos, float* logits_out,
                  std::string& err);
  void graph_reset();
  bool graph_save_state(std::string& err);
  bool graph_restore_state(std::string& err);
  uint64_t graph_kv_bytes() const;
  double graph_last_step_ms() const;
  std::string graph_info() const;
  bool graph_ok() const { return graph_ok_; }


 private:
  struct GpuSpan {
    uint32_t chunk = 0;
    uint32_t off = 0;
    uint64_t bytes = 0;
  };
  struct Impl;
  const GpuSpan* span_of(const void* host_ptr, std::string& err) const;

  Impl* impl_ = nullptr;
  bool ok_ = false;
  std::string info_;
  uint64_t weight_bytes_ = 0;
  double wait_ms_total_ = 0.0;
  uint64_t batch_count_ = 0;
  std::unordered_map<const void*, GpuSpan> spans_;
  float* out_map_ = nullptr;
  bool graph_ok_ = false;
  std::string graph_info_;
};

}  // namespace n2
