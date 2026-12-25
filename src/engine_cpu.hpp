#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fv51_weights.hpp"
#include "kernels_cpu.hpp"

namespace n2 {

class VulkanBackend;

class EngineCPU {
 public:
  EngineCPU();
  ~EngineCPU();

  // max_seq: maximum number of positions (prompt + generated tokens). Local
  // sliding-window layers always use a 1024-slot ring; the 8 global passes use
  // max_seq slots each.
  bool init(const FV51Weights* weights, uint32_t max_seq, uint32_t n_threads, std::string& err);
  void reset();

  // Optional Vulkan backend acceleration for the large matvecs. Pointer must
  // outlive the engine.
  // With require_graph, init() fails when the full GPU graph cannot start.
  void set_vulkan(VulkanBackend* vk, bool require_graph = false) {
    vk_ = vk;
    require_graph_ = require_graph;
  }
  // Why the full GPU graph is not used (empty when it is, or without Vulkan).
  const std::string& graph_error() const { return graph_error_; }
  VulkanBackend* vulkan() const { return vk_; }

  uint32_t pos() const { return pos_; }
  uint32_t max_seq() const { return max_seq_; }
  size_t kv_bytes() const;
  // Prompt-state snapshot: saves/restores local KV rings and per-pass recurrent
  // states at the current position. Global KV slots below pos stay in place.
  bool save_state(std::string& err);
  bool restore_state(std::string& err);
  bool has_saved_state() const { return has_snapshot_; }
  uint32_t saved_pos() const { return snapshot_pos_; }
  // Count of positions currently in the context.
  bool step(uint32_t token_id, float* logits_out, std::string& err);

 private:
  struct PassKV {
    bool is_local = true;
    uint32_t cap = 0;
    std::vector<fp16_t> k;  // cap * 1024
    std::vector<fp16_t> v;  // cap * 1024
    std::vector<float> k_state;  // 1024 * 3
    std::vector<float> v_state;  // 1024 * 3
    std::vector<float> o_state;  // 2304 * 3
    std::vector<float> m_state;  // 2304 * 3
  };

  bool layer_forward(uint32_t phys, uint32_t slot, bool has_mg, uint32_t msg_idx,
                     uint32_t pos, std::string& err);

  const FV51Weights* w_ = nullptr;
  VulkanBackend* vk_ = nullptr;
  bool graph_ = false;
  bool require_graph_ = false;
  std::string graph_error_;
  uint32_t max_seq_ = 0;
  uint32_t pos_ = 0;
  uint32_t n_blocks_ = 0;
  std::unique_ptr<ThreadPool> pool_;
  std::vector<PassKV> passes_;
  bool has_snapshot_ = false;
  uint32_t snapshot_pos_ = 0;
  std::vector<float> snapshot_states_;
  std::vector<fp16_t> snapshot_local_kv_;

  // Per-token scratch.
  std::vector<float> partial_;
  std::vector<float> bs_buf_;       // 4 * 2304
  std::vector<float> msgs12_;       // 12 * 4 * 2304
  std::vector<float> h_in_;         // 3 * 2304
  std::vector<float> h_qkv_;        // 3 * 2304
  std::vector<float> x_norm_;       // 3 * 2304
  std::vector<float> x_rot_;        // 3 * 2304 (fp32 values of fp16-rounded vectors)
  std::vector<fp16_t> x_rot_h_;     // 3 * 2304
  std::vector<float> q_raw_, og_raw_, rel_raw_;
  std::vector<float> k_raw_, v_raw_;
  std::vector<float> q_ready_, rel_ready_;
  std::vector<float> rel_bias_;     // 24 * 1024
  std::vector<float> sink_;         // 24
  std::vector<float> k_out_, v_out_;
  std::vector<float> attn_scores_;  // max_seq
  std::vector<float> o_unrot_;      // 3072
  std::vector<fp16_t> o_unrot_h_;   // 3072
  std::vector<float> o_mid_;        // 3072
  std::vector<float> o_rot_;        // 3072
  std::vector<fp16_t> o_rot_h_;     // 3072
  std::vector<float> o_raw_;
  std::vector<float> o_sconv_;
  std::vector<float> h_mlp_, mg_tmp_;
  std::vector<float> mlp_xnorm_, mlp_xrot_, mlp_xrot_h32_;
  std::vector<fp16_t> mlp_xrot_h_;
  std::vector<float> router_scores_, router_biased_;
  std::vector<float> gu_, act_, dn_rot_, dn_, moe_out_, mlp_sconv_;
  std::vector<fp16_t> dn_rot_h_;
  std::vector<float> h_final_, xnorm_head_, xrot_head_;
  std::vector<fp16_t> xrot_head_h_;
  std::vector<float> dn_rot8_;  // 8 * 1152 for GPU MoE DN batch
};

}  // namespace n2
