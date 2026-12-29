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

// Persistent fork/join pool used by the CPU backend. Kept deliberately small:
// all heavy work is partitioned into contiguous row ranges by the caller.
class ThreadPool {
 public:
  explicit ThreadPool(uint32_t n_threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  uint32_t size() const { return n_threads_; }
  // fn(begin, end) is invoked concurrently for disjoint contiguous ranges.
  void parallel_for(uint32_t count, const std::function<void(uint32_t, uint32_t)>& fn);

 private:
  void worker(uint32_t tid);
  void run_range(uint32_t tid);

  uint32_t n_threads_ = 1;
  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  const std::function<void(uint32_t, uint32_t)>* fn_ = nullptr;
  uint32_t count_ = 0;
  uint64_t gen_ = 0;
  uint32_t remaining_ = 0;
  bool stop_ = false;
};

// ---------------------------------------------------------------------------
// Small math primitives
// ---------------------------------------------------------------------------
void fwht_inplace(float* x, uint32_t n);
// Local KV ring slot (reference uses capacity sliding_window_size + 128 = 1152).
uint32_t local_kv_slot(uint32_t pos);
// Map logical pass slot (48 passes) to physical layer id.
inline uint32_t slot_to_phys(uint32_t slot) {
  if (slot < 24) return slot;
  if (slot < 36) return slot - 24 + 6;
  return slot - 36 + 6;
}
// Global-layer log scaling applied to Q and relative-bias vectors.
float global_log_scale(uint32_t pos, float floor_n, float alpha);
void rmsnorm(const float* x, const float* w, uint32_t n, float eps, float* out);

// R51 rotation: blocks = n / block (n=2304,block=256; n=1152,block=128).
// z[k,i] = sg[k*block+i] * x[k*block+i]; y[b,i] = sum_k Q[b*blocks+k] * z[k,i];
// out_f32[b*block+i] = FWHT_block(y[b]) / sqrt(block).
void r51_rotate(const float* x, const float* sg, const float* Q,
                uint32_t n, uint32_t block, float* out_f32);
void r51_rotate_f16(const float* x, const float* sg, const float* Q,
                    uint32_t n, uint32_t block, fp16_t* out_f16);

// Block attention residual over candidates [bs_buf[0..n_blocks-1], partial].
// For each query q in [0,n_q): softmax_k(dot(q, cand[k]) / (||cand[k]||*sqrt(D)))
// then out[q] = sum_k prob[k] * cand[k] * inv_rms[k].
// With n_blocks == 0 this normalizes partial and copies it to every query slot.
void block_attn_res(const float* bs_buf, uint32_t n_blocks, const float* partial,
                    const float* query, uint32_t n_q, uint32_t dim,
                    float eps, float* out);

// Message gate (fp16 weights). h_in / msg_in are float[D].
void message_gate_apply(const float* h_in, const float* msg_in,
                        const MsgGateWeights& mg, uint32_t dim,
                        float eps, float* out);

// Prediction-error / depthwise causal conv helpers (dim taps in state, 4 weights).
void sconv_step(float* state3, const float* cur, const float* w4,
                uint32_t dim, float norm_scale, float* out);
// Dynamic sconv: d_t = sw[t*dim + i] + dot(wp[(head*4+t)*D], x_norm[head*..])
// for head 0..Hkv-1, i 0..127.
void sconv_dynamic_step(float* state3, const float* cur,
                        const float* sw_4xd, const float* wp_32x2304,
                        const float* x_norm_2304, uint32_t n_kv_heads, float* out);

// Scalar reference helpers (exported for unit tests).
void matvec_nf4_g128_rows(const uint8_t* pay, const fp16_t* sc, const float* x,
                          uint32_t row_begin, uint32_t row_end,
                          uint32_t in_dim, float* out);
void matvec_nf5_g64_rows(const uint8_t* pay, const fp16_t* sc, const float* x,
                         uint32_t row_begin, uint32_t row_end,
                         uint32_t in_dim, float* out);
void matvec_nf3_g128_rows(const uint8_t* pay, const fp16_t* sc, const float* x,
                          uint32_t row_begin, uint32_t row_end,
                          uint32_t in_dim, float* out);
// Builds the 144 sliding 16-bit codes for one row of a hybrid tile.
void hyb_tile_row_codes(const uint8_t* tile, uint32_t r, uint32_t row,
                        uint16_t codes[144]);
// lut is the pre-expanded [65536][4] signed weight table for the codebook.
void matvec_hyb_rows(const uint8_t* pay, const fp16_t* al, const float* lut,
                     uint32_t r,
                     uint32_t row_begin, uint32_t row_end,
                     uint32_t in_dim, const float* x, float* out);
// Full-output parallel wrappers.
void matvec_nf4_g128(const uint8_t* pay, const fp16_t* sc, const float* x,
                     uint32_t out_dim, uint32_t in_dim, float* out, ThreadPool* pool);
void matvec_nf5_g64(const uint8_t* pay, const fp16_t* sc, const float* x,
                    uint32_t out_dim, uint32_t in_dim, float* out, ThreadPool* pool);
void matvec_nf3_g128(const uint8_t* pay, const fp16_t* sc, const float* x,
                     uint32_t out_dim, uint32_t in_dim, float* out, ThreadPool* pool);
void matvec_hyb(const uint8_t* pay, const fp16_t* al, const float* lut,
                uint32_t r, uint32_t out_dim, uint32_t in_dim,
                const float* x, float* out, ThreadPool* pool);

// Embedding: decodes tier 0/1/2/3 for tok, applies the Q/FWHT/sign mix (skipped
// for tier 3) and returns RMSNorm(embed_norm.weight). Writes 2304 floats.
void decode_embed_and_norm(const FV51Weights& w, uint32_t tok, float* out);

// Low-rank helpers (EoRA)
// u[rank] = B[rank, in_dim] * x[in_dim] (B fp16, x fp32/half).
// A term: out[out_dim] += A[out_dim, rank] * u[rank] (A fp16, u fp32 or fp16).
void eora_b_matvec(const fp16_t* B, const float* x_f32, uint32_t rank,
                   uint32_t in_dim, float* u_out);
void eora_b_matvec_f16(const fp16_t* B, const fp16_t* x_f16, uint32_t rank,
                       uint32_t in_dim, float* u_out);
void eora_a_accum(const fp16_t* A, const float* u, uint32_t out_dim,
                  uint32_t rank, float* out, bool u_is_f16_rounded);

// Final LM head. x_norm is float[2304], x_rot is fp16[2304].
// Writes softcapped logits in real vocabulary order (length 200058).
void lm_head_logits(const FV51Weights& w, const float* x_norm,
                    const fp16_t* x_rot, float* logits, ThreadPool* pool);

}  // namespace n2
