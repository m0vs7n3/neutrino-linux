#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace n2 {

using fp16_t = _Float16;

// Embedding table sizes derived from the validated tensor shapes.
inline constexpr uint32_t kEmbedVocabSize = 200058;
inline constexpr uint32_t kEmbedTierRows[4] = {16384, 32768, 150848, 58};
inline uint32_t embed_row_limit(uint32_t tier) {
  return tier < 4 ? kEmbedTierRows[tier] : 0;
}

struct TensorView {
  const uint8_t* ptr = nullptr;
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  std::string dtype;
  std::vector<int64_t> shape;

  bool valid() const { return ptr != nullptr; }
  const float* f32() const { return reinterpret_cast<const float*>(ptr); }
  const fp16_t* f16() const { return reinterpret_cast<const fp16_t*>(ptr); }
  const uint32_t* u32() const { return reinterpret_cast<const uint32_t*>(ptr); }
  const uint8_t* u8() const { return ptr; }
  const int8_t* i8() const { return reinterpret_cast<const int8_t*>(ptr); }
};

struct ModelConfig {
  uint32_t hidden_size = 2304;
  uint32_t num_hidden_layers = 24;
  uint32_t num_attention_heads = 24;
  uint32_t num_key_value_heads = 8;
  uint32_t head_dim = 128;
  uint32_t d_rel = 16;
  uint32_t rel_extent = 1024;
  uint32_t sliding_window_size = 1024;
  uint32_t sconv_kernel_size = 4;
  uint32_t n_layers_per_attn_res_block = 6;
  uint32_t n_routed_experts = 128;
  uint32_t num_experts_per_tok = 8;
  uint32_t intermediate_size = 1152;
  uint32_t unpadded_vocab_size = 200058;
  uint32_t eos_token_id = 200006;
  uint32_t core_start = 6;
  uint32_t core_end = 18;
  uint32_t num_loop_passes = 3;
  uint32_t gate_rank = 64;
  uint32_t local_layer_mask = 0;

  float rms_norm_eps = 1e-6f;
  float qk_l2_clip = 22.627416997969522f;
  float rel_l2_clip = 8.0f;
  float log_scaling_n_floor = 8192.0f;
  float log_scaling_alpha = 0.1f;
  float final_logit_softcap = 30.0f;
  float mlp_gate_softcap = 4.0f;
  float mlp_up_softcap = 25.0f;
  float route_scale = 8.0f;

  uint32_t head_n4 = 32768;
  uint32_t head_n3 = 65536;
  uint32_t head_nt = 101696;
  uint32_t head_n0 = 58;
  uint32_t embed_tail_r = 7;

  bool is_local(uint32_t phys) const { return (local_layer_mask >> phys) & 1u; }
  bool is_boundary(uint32_t phys) const {
    return (phys % n_layers_per_attn_res_block) == 0;
  }
  bool is_loop(uint32_t phys) const { return phys >= core_start && phys < core_end; }
  uint32_t num_total_passes() const {
    return core_start + (core_end - core_start) * num_loop_passes +
           (num_hidden_layers - core_end);
  }
};

struct MsgGateWeights {
  const fp16_t* down_proj = nullptr;    // [64, 4608]
  const fp16_t* forget_proj = nullptr;  // [2304, 64]
  const fp16_t* msg_proj = nullptr;     // [2304, 64]
};

struct LayerWeights {
  uint32_t phys = 0;
  bool is_local = true;
  bool is_boundary = false;
  bool is_loop = false;
  bool kv_is_nf5 = false;

  // R51 rotations
  const float* sg_attn_in = nullptr;  // [2304]
  const float* Q_attn_in = nullptr;   // [9, 9]
  const float* sg_o_in = nullptr;     // [3072]
  const float* Q_o_in = nullptr;      // [3, 3]
  const float* sg_gu = nullptr;       // [2304]
  const float* Q_gu = nullptr;        // [9, 9]
  const float* sg_dn = nullptr;       // [1152]
  const float* Q_dn = nullptr;        // [9, 9]

  // Attention quantized linear weights
  const uint8_t* q_pay = nullptr;
  const fp16_t* q_sc = nullptr;
  const uint8_t* og_pay = nullptr;
  const fp16_t* og_sc = nullptr;
  const uint8_t* rel_pay = nullptr;
  const fp16_t* rel_sc = nullptr;
  const uint8_t* k_pay = nullptr;
  const fp16_t* k_sc = nullptr;
  const uint8_t* v_pay = nullptr;
  const fp16_t* v_sc = nullptr;
  const uint8_t* o_pay = nullptr;
  const fp16_t* o_sc = nullptr;

  // Optional EoRA (L06..L17)
  const fp16_t* q_eora_A = nullptr;  // [3072, 32]
  const fp16_t* q_eora_B = nullptr;  // [32, 2304]
  const fp16_t* o_eora_A = nullptr;  // [2304, 32]
  const fp16_t* o_eora_B = nullptr;  // [32, 3072]

  // Attn side weights
  const float* attn_in_query = nullptr;     // [2304] local (null for L00) or [3, 2304] global
  const float* mlp_in_query = nullptr;      // [2304]
  const float* input_ln = nullptr;          // [2304] local
  const float* q_input_ln = nullptr;        // [2304] global
  const float* k_input_ln = nullptr;        // [2304] global
  const float* v_input_ln = nullptr;        // [2304] global
  const float* post_attn_ln = nullptr;      // [2304]
  const float* q_norm_scale = nullptr;      // [24, 128]
  const float* rel_norm_scale = nullptr;    // [24, 16]
  const float* rel_proj = nullptr;          // [16, 1024]
  const float* sink_proj = nullptr;         // [24, 2304]
  const float* k_sconv_w = nullptr;         // [1024, 4] local
  const float* v_sconv_w = nullptr;         // [1024, 4] local
  const float* k_sconv_sw = nullptr;        // [4, 1024] global
  const float* k_sconv_wp = nullptr;        // [32, 2304] global
  const float* v_sconv_sw = nullptr;        // [4, 1024] global
  const float* v_sconv_wp = nullptr;        // [32, 2304] global
  const float* post_attn_sconv_w = nullptr; // [2304, 4]
  const float* post_mlp_sconv_w = nullptr;  // [2304, 4]

  // Message gates (L06..L17): 0=q, 1=k, 2=v, 3=mlp
  MsgGateWeights mg[4];

  // MoE
  const fp16_t* router_w = nullptr;       // [128, 2304]
  const float* router_bias = nullptr;     // [128]
  const uint8_t* moe_gu_pay = nullptr;
  const fp16_t* moe_gu_al = nullptr;      // [128, 2304]
  const uint8_t* moe_dn_pay = nullptr;
  const fp16_t* moe_dn_al = nullptr;      // [128, 2304]
  const uint32_t* moe_meta = nullptr;     // [128, 4]: {r_gu, r_dn, off_gu, off_dn}
};

struct EmbedWeights {
  const uint8_t* tier_of_tok = nullptr;
  const uint32_t* row_of_tok = nullptr;
  const uint8_t* q4_q = nullptr;     // [16384, 1152]
  const fp16_t* q4_sc = nullptr;     // [16384, 18]
  const uint8_t* q3_q = nullptr;     // [32768, 864]
  const fp16_t* q3_sc = nullptr;     // [32768, 18]
  const uint8_t* tail_p = nullptr;   // [150848, 4, 126]
  const fp16_t* tail_al = nullptr;   // [150848]
  const float* t0_w = nullptr;       // [58, 2304]
  const float* sg = nullptr;         // [2304]
  const float* Q = nullptr;          // [9, 9]
  const float* embed_norm = nullptr; // [2304]
};

struct HeadWeights {
  const uint8_t* t1_pay = nullptr;
  const fp16_t* t1_sc = nullptr;
  const uint8_t* t2_pay = nullptr;
  const fp16_t* t2_sc = nullptr;
  const uint8_t* t3_pay = nullptr;
  const fp16_t* t3_al = nullptr;
  const fp16_t* t0_w = nullptr;      // [58, 2304]
  const uint32_t* inv_perm = nullptr;// [200058]
  const float* sg = nullptr;         // [2304]
  const float* Q = nullptr;          // [9, 9]
  const float* final_query = nullptr;// [2304]
  const float* final_norm = nullptr; // [2304]
};

class FV51Weights {
 public:
  FV51Weights() = default;
  ~FV51Weights();
  FV51Weights(const FV51Weights&) = delete;
  FV51Weights& operator=(const FV51Weights&) = delete;

  bool load(const std::string& path, std::string& err);

  const ModelConfig& cfg() const { return cfg_; }
  const EmbedWeights& embed() const { return embed_; }
  const HeadWeights& head() const { return head_; }
  const LayerWeights& layer(uint32_t phys) const { return layers_[phys]; }
  const float* message_input_query() const { return message_input_query_; } // [12, 4, 2304]
  const uint8_t* mapped_base() const { return map_base_; }
  size_t mapped_size() const { return map_size_; }
  // inverse of manifest head.inv_perm: raw logit slot p -> real vocabulary id
  const uint32_t* head_fwd_perm() const { return head_fwd_perm_.data(); }

  // Derived codebooks (built on load, tiny: < 2 MiB total)
  const float* cb32_f32() const { return cb32_f32_.data(); }               // [4096 * 4]
  const float* vocab_cb128k_f32() const { return vocab_cb128k_f32_.data(); } // [16384 * 4]
  const float* vocab_lut_exp_f32() const { return vocab_lut_exp_f32_.data(); } // [65536 * 4]
  // Pre-expanded 16-bit code -> signed 4-float weight tables for the two
  // hybrid VQ codebooks (hash permutation + sign flips already applied).
  const float* hyb_lut32_f32() const { return hyb_lut32_f32_.data(); }       // [65536 * 4]
  const float* hyb_lut128k_f32() const { return hyb_lut128k_f32_.data(); }   // [65536 * 4]

  const TensorView* find(const std::string& name) const;

 private:
  const uint8_t* map_base_ = nullptr;
  size_t map_size_ = 0;
  int fd_ = -1;

  ModelConfig cfg_;
  std::unordered_map<std::string, TensorView> entries_;
  EmbedWeights embed_;
  HeadWeights head_;
  std::vector<LayerWeights> layers_;
  const float* message_input_query_ = nullptr;

  std::vector<float> cb32_f32_;
  std::vector<float> vocab_cb128k_f32_;
  std::vector<float> vocab_lut_exp_f32_;
  std::vector<float> hyb_lut32_f32_;
  std::vector<float> hyb_lut128k_f32_;
  std::vector<uint32_t> head_fwd_perm_;
};

// Shared exact lookup tables
extern const float kNF4_F32[16];
extern const float kNF4_H_F32[16];
extern const float kNF3_F32[8];
extern const float kNF3_H_F32[8];
extern const float kNF5_H_F32[32];

}  // namespace n2
