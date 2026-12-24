#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "fv51_weights.hpp"

namespace n2 {

// Lightweight persistent thread pool (avoids fork/join overhead per layer).
class ThreadPool {
 public:
  explicit ThreadPool(uint32_t n_threads);
  ~ThreadPool();

  uint32_t size() const { return static_cast<uint32_t>(threads_.size()) + 1; }
  void parallel_for(uint32_t count, const std::function<void(uint32_t, uint32_t)>& fn);

 private:
  void worker_loop(uint32_t tid);

  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  const std::function<void(uint32_t, uint32_t)>* cur_fn_ = nullptr;
  uint32_t cur_count_ = 0;
  uint64_t gen_ = 0;
  std::atomic<uint32_t> next_idx_{0};
  uint32_t active_workers_ = 0;
  bool stop_ = false;
};

// Math helpers
void fwht_8(float* x);
void fwht_128(float* x);
void fwht_256(float* x);

// RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * (w ? w[i] : 1.0f)
void rmsnorm(const float* x, const float* w, uint32_t n, float eps, float* out);

// R51 rotations
void r51_rotate_256(const float* x, const float* sg, const float* Q9, float* out_f32);
void r51_rotate_128(const float* x, const float* sg, const float* Q9, float* out_f32);
void o_h8q3_rotate(const float* o_mid, const float* Q3, float* o_rot_f32);

// Embed
void decode_embed_and_norm(const FV51Weights& w, uint32_t tok_id, float* out);

// Block AttnRes
void block_attn_res(const float* bs_buf, uint32_t n_blocks, const float* partial,
                    const float* query, uint32_t n_q, uint32_t dim, float eps, float* out);
void block_attn_res_msgs12(const float* bs_buf, uint32_t n_blocks, const float* partial,
                           const float* query12, float eps, float* out12);

// Message gate (single channel)
void message_gate_apply(const float* h_in, const float* msg_in, const MsgGateWeights& mg,
                        uint32_t dim, uint32_t rank, float eps, float* out);

// Quantized matvecs (scalar reference + NEON fast path)
void matvec_nf4_g128_scalar(const uint8_t* pay, const fp16_t* sc, const float* x,
                            uint32_t out_dim, uint32_t in_dim, float* out);
void matvec_nf4_g128(const uint8_t* pay, const fp16_t* sc, const float* x,
                     uint32_t out_dim, uint32_t in_dim, float* out,
                     ThreadPool* pool = nullptr);

void matvec_nf5_g64_scalar(const uint8_t* pay, const fp16_t* sc, const float* x,
                           uint32_t out_dim, uint32_t in_dim, float* out);
void matvec_nf5_g64(const uint8_t* pay, const fp16_t* sc, const float* x,
                    uint32_t out_dim, uint32_t in_dim, float* out,
                    ThreadPool* pool = nullptr);

void matvec_nf3_g128_scalar(const uint8_t* pay, const fp16_t* sc, const float* x,
                            uint32_t out_dim, uint32_t in_dim, float* out);
void matvec_nf3_g128(const uint8_t* pay, const fp16_t* sc, const float* x,
                     uint32_t out_dim, uint32_t in_dim, float* out,
                     ThreadPool* pool = nullptr);

// Hybrid VQ (cb32 for MoE, cb128k for LM head t3)
uint16_t hyb_perm_h(uint16_t c, uint16_t& h_out);
void hyb_unpack_tile_codes(const uint8_t* slice, uint32_t r, uint32_t row, uint16_t out_codes[144]);

void matvec_hyb_cb32_scalar(const uint8_t* pay, const fp16_t* al, const float* cb32,
                            uint32_t r, uint32_t out_dim, uint32_t in_dim,
                            const float* x, float* out);
void matvec_hyb_cb32(const uint8_t* pay, const fp16_t* al, const float* cb32,
                     uint32_t r, uint32_t out_dim, uint32_t in_dim,
                     const float* x, float* out, ThreadPool* pool = nullptr);

void matvec_hyb_cb128k_scalar(const uint8_t* pay, const fp16_t* al, const float* cb128k,
                              uint32_t out_dim, uint32_t in_dim,
                              const float* x, float* out);
void matvec_hyb_cb128k(const uint8_t* pay, const fp16_t* al, const float* cb128k,
                       uint32_t out_dim, uint32_t in_dim,
                       const float* x, float* out, ThreadPool* pool = nullptr);

// FP16 matrix-vector: out[r] = dot(W[r, 0..in_dim-1], x)
void matvec_f16(const fp16_t* W, const float* x, uint32_t out_dim, uint32_t in_dim,
                float* out, bool accumulate = false);

// SConv helpers (state has 3*dim floats: oldest..newest)
void sconv_static_step(const float* cur, const float* w_row4, float* state,
                       uint32_t dim, float* out);
void sconv_dynamic_step(const float* cur, const float* sw_4xd, const float* wp,
                        const float* x_norm_kv, float* state,
                        uint32_t n_kv_heads, uint32_t head_dim, uint32_t h_dim,
                        float* out);

// Attention & MoE sub-kernels
void attn_gqa_f16(const float* q, const fp16_t* k_cache, const fp16_t* v_cache,
                  const float* rel_bias, const float* sink, const float* og_raw,
                  const float* sg_o_in, uint32_t pos, uint32_t max_len,
                  uint32_t kv_cap, bool is_sliding, float* o_unrot, float* o_mid,
                  ThreadPool* pool = nullptr);

void router_top8(const float* scores, const float* biased, uint32_t n_experts,
                 uint32_t topk, float route_scale, uint32_t* out_idx, float* out_w);

void swiglu_r51_dn(const float* gu, const float* sg_dn, const float* Q_dn,
                   float* h_rot_f32);

}  // namespace n2
