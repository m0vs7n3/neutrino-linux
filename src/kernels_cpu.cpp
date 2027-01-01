#include "kernels_cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace n2 {

namespace {

inline float load_f16(const fp16_t* p) { return static_cast<float>(*p); }
inline uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline uint16_t load_u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline float round_f16(float x) { return static_cast<float>(static_cast<fp16_t>(x)); }

// Walsh-Hadamard butterfly (natural order, unnormalised).
inline void fwht_pow2(float* x, uint32_t n) {
  for (uint32_t len = 1; len < n; len <<= 1) {
    for (uint32_t i = 0; i < n; i += (len << 1)) {
      for (uint32_t j = 0; j < len; ++j) {
        float a = x[i + j];
        float b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
}

inline uint16_t hyb_hash(uint16_t c, uint16_t& h_out) {
  uint16_t h = static_cast<uint16_t>(c ^ (c >> 8));
  h = static_cast<uint16_t>(h * 34997u);
  h = static_cast<uint16_t>(h ^ (h >> 7));
  h = static_cast<uint16_t>(h * 56109u);
  uint16_t p = static_cast<uint16_t>(h ^ (h >> 9));
  h_out = h;
  return p;
}

#if defined(__aarch64__)
struct F16Tables16 {
  uint8x16x2_t tab;
  explicit F16Tables16(const float* levels) {
    alignas(16) float16_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = static_cast<float16_t>(levels[i]);
    tab = vld2q_u8(reinterpret_cast<const uint8_t*>(v));
  }
};

struct F16Tables8 {
  uint8x16_t lo, hi;
  explicit F16Tables8(const float* levels) {
    alignas(16) uint8_t l[16] = {0}, h[16] = {0};
    for (int i = 0; i < 8; ++i) {
      const float16_t v = static_cast<float16_t>(levels[i]);
      uint16_t u;
      std::memcpy(&u, &v, 2);
      l[i] = static_cast<uint8_t>(u & 0xff);
      h[i] = static_cast<uint8_t>(u >> 8);
    }
    lo = vld1q_u8(l);
    hi = vld1q_u8(h);
  }
};

struct F16Tables32 {
  uint8x16x2_t lo, hi;
  explicit F16Tables32(const float* levels) {
    alignas(16) uint8_t l[32], h[32];
    for (int i = 0; i < 32; ++i) {
      const float16_t v = static_cast<float16_t>(levels[i]);
      uint16_t u;
      std::memcpy(&u, &v, 2);
      l[i] = static_cast<uint8_t>(u & 0xff);
      h[i] = static_cast<uint8_t>(u >> 8);
    }
    lo.val[0] = vld1q_u8(l);
    lo.val[1] = vld1q_u8(l + 16);
    hi.val[0] = vld1q_u8(h);
    hi.val[1] = vld1q_u8(h + 16);
  }
};

inline void fma8_f16(float32x4_t& a0, float32x4_t& a1, float16x8_t w, const float* xp) {
  a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(w)), vld1q_f32(xp));
  a1 = vfmaq_f32(a1, vcvt_high_f32_f16(w), vld1q_f32(xp + 4));
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
// ThreadPool
// ---------------------------------------------------------------------------
ThreadPool::ThreadPool(uint32_t n_threads) : n_threads_(std::max<uint32_t>(1, n_threads)) {
  for (uint32_t i = 1; i < n_threads_; ++i) threads_.emplace_back(&ThreadPool::worker, this, i);
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_start_.notify_all();
  for (auto& t : threads_) t.join();
}

void ThreadPool::run_range(uint32_t tid) {
  uint32_t begin = static_cast<uint32_t>((uint64_t)tid * count_ / n_threads_);
  uint32_t end = static_cast<uint32_t>((uint64_t)(tid + 1) * count_ / n_threads_);
  if (begin < end) (*fn_)(begin, end);
}

void ThreadPool::worker(uint32_t tid) {
  uint64_t seen = 0;
  for (;;) {
    const std::function<void(uint32_t, uint32_t)>* fn = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_start_.wait(lk, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      fn = fn_;
    }
    if (fn) run_range(tid);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (--remaining_ == 0) cv_done_.notify_all();
    }
  }
}

void ThreadPool::parallel_for(uint32_t count, const std::function<void(uint32_t, uint32_t)>& fn) {
  if (count == 0) return;
  if (n_threads_ == 1) {
    fn(0, count);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    fn_ = &fn;
    count_ = count;
    remaining_ = n_threads_;  // main + workers each decrement exactly once
    ++gen_;
  }
  cv_start_.notify_all();
  // Main thread participates using the same range partition as workers.
  {
    uint32_t begin = 0;
    uint32_t end = static_cast<uint32_t>((uint64_t)count / n_threads_);
    if (begin < end) fn(begin, end);
  }
  {
    std::unique_lock<std::mutex> lk(mu_);
    if (--remaining_ == 0) cv_done_.notify_all();
    cv_done_.wait(lk, [&] { return remaining_ == 0; });
    fn_ = nullptr;
  }
}

// ---------------------------------------------------------------------------
// Small math
// ---------------------------------------------------------------------------
void fwht_inplace(float* x, uint32_t n) { fwht_pow2(x, n); }

uint32_t local_kv_slot(uint32_t pos) { return pos % 1152u; }

float global_log_scale(uint32_t pos, float floor_n, float alpha) {
  const float n = static_cast<float>(pos + 1);
  if (n <= floor_n) return 1.0f;
  return 1.0f + alpha * std::log(n / floor_n);
}

void rmsnorm(const float* x, const float* w, uint32_t n, float eps, float* out) {
  float sum = 0.0f;
  for (uint32_t i = 0; i < n; ++i) sum += x[i] * x[i];
  float inv = 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
  if (w) {
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
  } else {
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv;
  }
}

void r51_rotate(const float* x, const float* sg, const float* Q,
                uint32_t n, uint32_t block, float* out) {
  const uint32_t blocks = n / block;
  for (uint32_t b = 0; b < blocks; ++b) {
    float* y = out + b * block;
    for (uint32_t i = 0; i < block; ++i) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < blocks; ++k) {
        const uint32_t idx = k * block + i;
        const float z = sg[idx] * x[idx];
        acc += Q[b * blocks + k] * z;
      }
      y[i] = acc;
    }
    fwht_pow2(y, block);
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));
    for (uint32_t i = 0; i < block; ++i) y[i] *= scale;
  }
}

void r51_rotate_f16(const float* x, const float* sg, const float* Q,
                    uint32_t n, uint32_t block, fp16_t* out) {
  float tmp[2304];
  r51_rotate(x, sg, Q, n, block, tmp);
  for (uint32_t i = 0; i < n; ++i) out[i] = static_cast<fp16_t>(tmp[i]);
}

void block_attn_res(const float* bs_buf, uint32_t n_blocks, const float* partial,
                    const float* query, uint32_t n_q, uint32_t dim,
                    float eps, float* out) {
  if (n_blocks == 0) {
    float sum = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) sum += partial[d] * partial[d];
    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
    for (uint32_t q = 0; q < n_q; ++q) {
      float* o = out + static_cast<size_t>(q) * dim;
      for (uint32_t d = 0; d < dim; ++d) o[d] = partial[d] * inv;
    }
    return;
  }

  const uint32_t nc = n_blocks + 1;
  const float* cand[8];
  for (uint32_t k = 0; k < n_blocks; ++k) cand[k] = bs_buf + static_cast<size_t>(k) * dim;
  cand[n_blocks] = partial;
  float inv_rms[8];
  for (uint32_t k = 0; k < nc; ++k) {
    float sum = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) sum += cand[k][d] * cand[k][d];
    inv_rms[k] = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
  }
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));

  for (uint32_t q = 0; q < n_q; ++q) {
    const float* qp = query + static_cast<size_t>(q) * dim;
    float logits[8];
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t k = 0; k < nc; ++k) {
      float dot = 0.0f;
      for (uint32_t d = 0; d < dim; ++d) dot += qp[d] * cand[k][d];
      logits[k] = dot * inv_rms[k] * inv_sqrt_d;
      mx = std::max(mx, logits[k]);
    }
    float probs[8];
    float denom = 0.0f;
    for (uint32_t k = 0; k < nc; ++k) {
      probs[k] = std::exp(logits[k] - mx);
      denom += probs[k];
    }
    float* o = out + static_cast<size_t>(q) * dim;
    for (uint32_t d = 0; d < dim; ++d) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < nc; ++k) {
        acc += (probs[k] / denom) * cand[k][d] * inv_rms[k];
      }
      o[d] = acc;
    }
  }
}

void message_gate_apply(const float* h_in, const float* msg_in,
                        const MsgGateWeights& mg, uint32_t dim,
                        float eps, float* out) {
  // hn / mn are RMS-normalised then rounded to fp16 (matching fv51_mg_down_f16).
  float sum_h = 0.0f, sum_m = 0.0f;
  for (uint32_t i = 0; i < dim; ++i) {
    sum_h += h_in[i] * h_in[i];
    sum_m += msg_in[i] * msg_in[i];
  }
  const float inv_h = 1.0f / std::sqrt(sum_h / static_cast<float>(dim) + eps);
  const float inv_m = 1.0f / std::sqrt(sum_m / static_cast<float>(dim) + eps);
  float hn[2304], mn[2304];
  for (uint32_t i = 0; i < dim; ++i) {
    hn[i] = round_f16(h_in[i] * inv_h);
    mn[i] = round_f16(msg_in[i] * inv_m);
  }
  // z[64] = down_proj @ concat(hn, mn), rounded to fp16.
  const uint32_t rank = 64;
  float z[64];
  for (uint32_t r = 0; r < rank; ++r) {
    const fp16_t* wr = mg.down_proj + static_cast<size_t>(r) * (2 * dim);
    float acc = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
      acc += load_f16(wr + i) * hn[i];
      acc += load_f16(wr + dim + i) * mn[i];
    }
    z[r] = round_f16(acc);
  }
  for (uint32_t i = 0; i < dim; ++i) {
    const fp16_t* fg_w = mg.forget_proj + static_cast<size_t>(i) * rank;
    const fp16_t* mg_w = mg.msg_proj + static_cast<size_t>(i) * rank;
    float fg = 0.0f, gg = 0.0f;
    for (uint32_t r = 0; r < rank; ++r) {
      fg += load_f16(fg_w + r) * z[r];
      gg += load_f16(mg_w + r) * z[r];
    }
    const float fg_t = std::tanh(round_f16(fg));
    const float mg_t = std::tanh(round_f16(gg));
    out[i] = (1.0f - fg_t) * h_in[i] + mg_t * msg_in[i];
  }
}

void sconv_step(float* state3, const float* cur, const float* w4,
                uint32_t dim, float norm_scale, float* out) {
  for (uint32_t i = 0; i < dim; ++i) {
    float* st = state3 + static_cast<size_t>(i) * 3;
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const float c = cur[i];
    const float* w = w4 + static_cast<size_t>(i) * 4;
    float v = c * w[3] + c;
    v += s2 * w[2];
    v += s1 * w[1];
    v += s0 * w[0];
    out[i] = v * norm_scale;
    st[0] = s1;
    st[1] = s2;
    st[2] = c;
  }
}

void sconv_dynamic_step(float* state3, const float* cur,
                        const float* sw_4xd, const float* wp_32x2304,
                        const float* x_norm_2304, uint32_t n_kv_heads, float* out) {
  const uint32_t dim = n_kv_heads * 128;
  float dp[32];
  for (uint32_t i = 0; i < n_kv_heads * 4; ++i) {
    const float* w = wp_32x2304 + static_cast<size_t>(i) * 2304;
    float acc = 0.0f;
    for (uint32_t j = 0; j < 2304; ++j) acc += w[j] * x_norm_2304[j];
    dp[i] = acc;
  }
  for (uint32_t g = 0; g < dim; ++g) {
    const uint32_t head = g / 128;
    float* st = state3 + static_cast<size_t>(g) * 3;
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const float c = cur[g];
    const float d0 = sw_4xd[0 * dim + g] + dp[head * 4 + 0];
    const float d1 = sw_4xd[1 * dim + g] + dp[head * 4 + 1];
    const float d2 = sw_4xd[2 * dim + g] + dp[head * 4 + 2];
    const float d3 = sw_4xd[3 * dim + g] + dp[head * 4 + 3];
    // Dynamic global sconv uses reversed tap order (confirmed by
    // fv51_pf_kv_sconv_store.ll): cur*d0 + s2*d1 + s1*d2 + s0*d3 + cur.
    float v = c * d0 + c;
    v += s2 * d1;
    v += s1 * d2;
    v += s0 * d3;
    out[g] = v * (1.0f / 3.0f);
    st[0] = s1;
    st[1] = s2;
    st[2] = c;
  }
}

// ---------------------------------------------------------------------------
// Quantised matrix-vector kernels
// ---------------------------------------------------------------------------
void matvec_nf4_g128_rows(const uint8_t* pay, const fp16_t* sc, const float* x,
                          uint32_t row_begin, uint32_t row_end,
                          uint32_t in_dim, float* out) {
#if defined(__aarch64__)
  const F16Tables16 tbl(kNF4_H_F32);
  const uint8x16_t nibble = vdupq_n_u8(15);
#endif
  const uint32_t n_groups = in_dim / 128;
  for (uint32_t row = row_begin; row < row_end; ++row) {
    const uint32_t rb = row >> 5;
    const uint32_t r = row & 31;
    float total = 0.0f;
    for (uint32_t g = 0; g < n_groups; ++g) {
      const uint32_t tile_idx = rb * n_groups + g;
      const uint8_t* tile = pay + static_cast<size_t>(tile_idx) * 2048 + r * 16;
      const float* xg = x + static_cast<size_t>(g) * 128;
#if defined(__aarch64__)
      float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
      const float* xp = xg;
      for (uint32_t c = 0; c < 4; ++c) {
        const uint8x16_t b = vld1q_u8(tile + c * 512);
        const uint8x16_t lo = vandq_u8(b, nibble), hi = vshrq_n_u8(b, 4);
        for (uint32_t half = 0; half < 2; ++half) {
          const uint8x16_t code = half ? vzip2q_u8(lo, hi) : vzip1q_u8(lo, hi);
          const uint8x16_t l = vqtbl1q_u8(tbl.tab.val[0], code);
          const uint8x16_t h = vqtbl1q_u8(tbl.tab.val[1], code);
          const float16x8_t p = vreinterpretq_f16_u8(vzip1q_u8(l, h));
          const float16x8_t q = vreinterpretq_f16_u8(vzip2q_u8(l, h));
          fma8_f16(a0, a1, p, xp);
          fma8_f16(a2, a3, q, xp + 8);
          xp += 16;
        }
      }
      const float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
      total += acc * load_f16(sc + static_cast<size_t>(tile_idx) * 32 + r);
#else
      float acc = 0.0f;
      for (uint32_t c = 0; c < 4; ++c) {
        const uint8_t* cp = tile + c * 512;
        for (uint32_t w = 0; w < 4; ++w) {
          const uint32_t v = load_u32(cp + w * 4);
          const float* xp = xg + c * 32 + w * 8;
          for (uint32_t b = 0; b < 4; ++b) {
            const uint8_t byte = static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
            acc += kNF4_H_F32[byte & 15] * xp[b * 2];
            acc += kNF4_H_F32[byte >> 4] * xp[b * 2 + 1];
          }
        }
      }
      total += acc * load_f16(sc + static_cast<size_t>(tile_idx) * 32 + r);
#endif
    }
    out[row] = total;
  }
}

void matvec_nf5_g64_rows(const uint8_t* pay, const fp16_t* sc, const float* x,
                         uint32_t row_begin, uint32_t row_end,
                         uint32_t in_dim, float* out) {
#if defined(__aarch64__)
  const F16Tables32 tbl(kNF5_H_F32);
  alignas(8) static const uint8_t kBitMask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x8_t bitmask = vld1_u8(kBitMask);
  const uint8x8_t low_nibble = vdup_n_u8(15);
  const uint8x8_t high_bit = vdup_n_u8(0x10);
#endif
  const uint32_t n_groups = in_dim / 64;
  for (uint32_t row = row_begin; row < row_end; ++row) {
    const uint32_t rb = row >> 5;
    const uint32_t r = row & 31;
    float total = 0.0f;
    for (uint32_t g = 0; g < n_groups; ++g) {
      const uint32_t tile_idx = rb * n_groups + g;
      const uint8_t* tile = pay + static_cast<size_t>(tile_idx) * 1280;
      const float* xg = x + static_cast<size_t>(g) * 64;
#if defined(__aarch64__)
      float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
      for (uint32_t c = 0; c < 2; ++c) {
        const uint8_t* lo = tile + c * 512 + r * 16;
        const uint32_t hw = load_u32(tile + 1024 + r * 8 + c * 4);
        for (uint32_t w = 0; w < 4; w += 2) {
          const uint32x2_t vpair = {load_u32(lo + w * 4), load_u32(lo + (w + 1) * 4)};
          const uint8x8_t b8 = vreinterpret_u8_u32(vpair);
          const uint8x8_t b_lo = vand_u8(b8, low_nibble);
          const uint8x8_t b_hi = vshr_n_u8(b8, 4);
          const uint8x8x2_t z = vzip_u8(b_lo, b_hi);
          uint8x16_t codes = vcombine_u8(z.val[0], z.val[1]);
          const uint8_t h0 = static_cast<uint8_t>((hw >> (w * 8)) & 0xffu);
          const uint8_t h1 = static_cast<uint8_t>((hw >> ((w + 1) * 8)) & 0xffu);
          const uint8x8_t hb0 = vand_u8(vtst_u8(vdup_n_u8(h0), bitmask), high_bit);
          const uint8x8_t hb1 = vand_u8(vtst_u8(vdup_n_u8(h1), bitmask), high_bit);
          codes = vorrq_u8(codes, vcombine_u8(hb0, hb1));
          const uint8x16_t l = vqtbl2q_u8(tbl.lo, codes);
          const uint8x16_t h = vqtbl2q_u8(tbl.hi, codes);
          const uint8x16x2_t qz = vzipq_u8(l, h);
          const float16x8_t p = vreinterpretq_f16_u8(qz.val[0]);
          const float16x8_t q = vreinterpretq_f16_u8(qz.val[1]);
          const float* xp = xg + c * 32 + w * 8;
          fma8_f16(a0, a1, p, xp);
          fma8_f16(a2, a3, q, xp + 8);
        }
      }
      const float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
      total += acc * load_f16(sc + static_cast<size_t>(tile_idx) * 32 + r);
#else
      float acc = 0.0f;
      for (uint32_t c = 0; c < 2; ++c) {
        const uint8_t* lo = tile + c * 512 + r * 16;
        const uint32_t hw = load_u32(tile + 1024 + r * 8 + c * 4);
        for (uint32_t w = 0; w < 4; ++w) {
          const uint32_t v = load_u32(lo + w * 4);
          const uint32_t hbyte = (hw >> (w * 8)) & 0xFFu;
          const float* xp = xg + c * 32 + w * 8;
          for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t code = ((v >> (4 * j)) & 15u) | (((hbyte >> j) & 1u) << 4);
            acc += kNF5_H_F32[code] * xp[j];
          }
        }
      }
      total += acc * load_f16(sc + static_cast<size_t>(tile_idx) * 32 + r);
#endif
    }
    out[row] = total;
  }
}

void matvec_nf3_g128_rows(const uint8_t* pay, const fp16_t* sc, const float* x,
                          uint32_t row_begin, uint32_t row_end,
                          uint32_t in_dim, float* out) {
#if defined(__aarch64__)
  const F16Tables8 tbl(kNF3_H_F32);
  alignas(8) static const uint8_t kBitMask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x8_t bitmask = vld1_u8(kBitMask);
  const uint8x8_t mask3 = vdup_n_u8(3);
  // Precompute 8 lanes of 0/4 for each byte of the high-bit plane.
  static const auto kBitTo4 = [] {
    std::array<std::array<uint8_t, 8>, 256> t{};
    for (int b = 0; b < 256; ++b)
      for (int j = 0; j < 8; ++j) t[b][j] = ((b >> j) & 1) ? 4 : 0;
    return t;
  }();
#endif
  const uint32_t n_groups = in_dim / 128;
  for (uint32_t row = row_begin; row < row_end; ++row) {
    const uint32_t rb = row >> 5;
    const uint32_t r = row & 31;
    float total = 0.0f;
    for (uint32_t g = 0; g < n_groups; ++g) {
      const uint32_t tile_idx = rb * n_groups + g;
      const uint8_t* tile = pay + static_cast<size_t>(tile_idx) * 1536;
      const float* xg = x + static_cast<size_t>(g) * 128;
#if defined(__aarch64__)
      const uint8_t* lo0 = tile + r * 16;
      const uint8_t* lo1 = tile + 512 + r * 16;
      const uint8_t* hip = tile + 1024 + r * 16;
      float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
      for (uint32_t w = 0; w < 8; ++w) {
        const uint32_t lv = load_u32(w < 4 ? lo0 + w * 4 : lo1 + (w - 4) * 4);
        const uint32_t hw = (load_u32(hip + (w >> 1) * 4) >> ((w & 1) * 16)) & 0xFFFFu;
        const uint32x2_t vpair = {lv, 0u};
        const uint8x8_t b8 = vreinterpret_u8_u32(vpair);
        const uint8x8_t nl = vand_u8(b8, vdup_n_u8(15));
        const uint8x8_t nh = vshr_n_u8(b8, 4);
        const uint8x8x2_t nz = vzip_u8(nl, nh);
        const uint8x8_t nibs = nz.val[0];
        const uint8x8_t even2 = vand_u8(nibs, mask3);
        const uint8x8_t odd2 = vshr_n_u8(nibs, 2);
        const uint8x8x2_t ez = vzip_u8(even2, odd2);
        uint8x16_t codes = vcombine_u8(ez.val[0], ez.val[1]);
        const uint8x8_t hlo = vld1_u8(kBitTo4[hw & 0xffu].data());
        const uint8x8_t hhi = vld1_u8(kBitTo4[(hw >> 8) & 0xffu].data());
        codes = vorrq_u8(codes, vcombine_u8(hlo, hhi));
        const uint8x16_t l = vqtbl1q_u8(tbl.lo, codes);
        const uint8x16_t h = vqtbl1q_u8(tbl.hi, codes);
        const uint8x16x2_t qz = vzipq_u8(l, h);
        const float16x8_t p = vreinterpretq_f16_u8(qz.val[0]);
        const float16x8_t q = vreinterpretq_f16_u8(qz.val[1]);
        const float* xp = xg + w * 16;
        fma8_f16(a0, a1, p, xp);
        fma8_f16(a2, a3, q, xp + 8);
      }
      const float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
      total += acc * load_f16(sc + static_cast<size_t>(tile_idx) * 32 + r);
#else
      uint32_t lo[8];
      for (uint32_t w = 0; w < 4; ++w) {
        lo[w] = load_u32(tile + r * 16 + w * 4);
        lo[4 + w] = load_u32(tile + 512 + r * 16 + w * 4);
      }
      uint32_t hi[4];
      for (uint32_t w = 0; w < 4; ++w) hi[w] = load_u32(tile + 1024 + r * 16 + w * 4);
      float acc = 0.0f;
      for (uint32_t w = 0; w < 8; ++w) {
        const uint32_t lv = lo[w];
        const uint32_t hw = (hi[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        const float* xp = xg + w * 16;
        for (uint32_t n = 0; n < 8; ++n) {
          const uint32_t nib = (lv >> (4 * n)) & 15u;
          const uint32_t h2 = (hw >> (2 * n)) & 3u;
          const uint32_t ce = (nib & 3u) | ((h2 & 1u) << 2);
          const uint32_t co = ((nib >> 2) & 3u) | (((h2 >> 1) & 1u) << 2);
          acc += kNF3_H_F32[ce] * xp[2 * n];
          acc += kNF3_H_F32[co] * xp[2 * n + 1];
        }
      }
      total += acc * load_f16(sc + static_cast<size_t>(tile_idx) * 32 + r);
#endif
    }
    out[row] = total;
  }
}

void hyb_tile_row_codes(const uint8_t* tile, uint32_t r, uint32_t row,
                        uint16_t codes[144]) {
  // 9 iterations x 2r bytes per row = 18r bytes = 144 r-bit ring (+2 wrap bytes).
  uint8_t ring[160];
  uint32_t pos = 0;
  auto push_u32 = [&](uint32_t v) {
    ring[pos++] = static_cast<uint8_t>((v >> 24) & 0xFF);
    ring[pos++] = static_cast<uint8_t>((v >> 16) & 0xFF);
    ring[pos++] = static_cast<uint8_t>((v >> 8) & 0xFF);
    ring[pos++] = static_cast<uint8_t>(v & 0xFF);
  };
  auto push_u16 = [&](uint16_t v) {
    ring[pos++] = static_cast<uint8_t>((v >> 8) & 0xFF);
    ring[pos++] = static_cast<uint8_t>(v & 0xFF);
  };
  if (r == 8) {
    for (uint32_t it = 0; it < 9; ++it) {
      const uint8_t* base = tile + it * 512 + row * 16;
      push_u32(load_u32(base + 0));
      push_u32(load_u32(base + 4));
      push_u32(load_u32(base + 8));
      push_u32(load_u32(base + 12));
    }
  } else {
    const uint32_t iter_bytes = 64u * r;  // 32 rows * 2r bytes
    for (uint32_t it = 0; it < 9; ++it) {
      const uint8_t* base = tile + it * iter_bytes;
      push_u32(load_u32(base + row * 8));
      push_u32(load_u32(base + row * 8 + 4));
      if (r == 5) {
        push_u16(load_u16(base + 256 + row * 2));
      } else if (r == 6) {
        push_u32(load_u32(base + 256 + row * 4));
      } else if (r == 7) {
        push_u32(load_u32(base + 256 + row * 4));
        push_u16(load_u16(base + 384 + row * 2));
      }
    }
  }
  // Ring bytes plus the first two bytes repeated so a 16-bit window can always
  // be read from three consecutive bytes without a wrap check.
  const uint32_t total_bytes = 18 * r;
  ring[total_bytes] = ring[0];
  ring[total_bytes + 1] = ring[1];
  const int total_bits = 144 * static_cast<int>(r);
  int start = total_bits - (16 - static_cast<int>(r));
  for (int t = 0; t < 144; ++t) {
    const uint32_t bi = static_cast<uint32_t>(start >> 3);
    const uint32_t off = static_cast<uint32_t>(start & 7);
    const uint32_t v = (static_cast<uint32_t>(ring[bi]) << 16) |
                       (static_cast<uint32_t>(ring[bi + 1]) << 8) |
                       static_cast<uint32_t>(ring[bi + 2]);
    codes[t] = static_cast<uint16_t>((v >> (8 - off)) & 0xFFFFu);
    start += static_cast<int>(r);
    if (start >= total_bits) start -= total_bits;
  }
}

void matvec_hyb_rows(const uint8_t* pay, const fp16_t* al, const float* lut,
                     uint32_t r,
                     uint32_t row_begin, uint32_t row_end,
                     uint32_t in_dim, const float* x, float* out) {
  const uint32_t n_slices = in_dim / 576;
  const size_t tile_bytes = static_cast<size_t>(576) * r;
  for (uint32_t row = row_begin; row < row_end; ++row) {
    const uint32_t rb = row >> 5;
    const uint32_t rr = row & 31;
    float total = 0.0f;
    for (uint32_t s = 0; s < n_slices; ++s) {
      const size_t tile_idx = static_cast<size_t>(rb) * n_slices + s;
      const uint8_t* tile = pay + tile_idx * tile_bytes;
      uint16_t codes[144];
      hyb_tile_row_codes(tile, r, rr, codes);
      const float* xs = x + static_cast<size_t>(s) * 576;
      float acc = 0.0f;
      for (uint32_t t = 0; t < 144; ++t) {
        const float* w = lut + static_cast<size_t>(codes[t]) * 4;
        const float* xp = xs + t * 4;
        acc += w[0] * xp[0] + w[1] * xp[1] + w[2] * xp[2] + w[3] * xp[3];
      }
      total += acc;
    }
    out[row] = total * (8.0f / 9.0f) * load_f16(al + row);
  }
}

using NfRowsFn = void (*)(const uint8_t*, const fp16_t*, const float*,
                          uint32_t, uint32_t, uint32_t, float*);
static void matvec_nf_rows(NfRowsFn rows, const uint8_t* pay, const fp16_t* sc,
                           const float* x, uint32_t out_dim, uint32_t in_dim,
                           float* out, ThreadPool* pool) {
  if (pool && out_dim >= 128) {
    pool->parallel_for(out_dim, [&](uint32_t b, uint32_t e) {
      rows(pay, sc, x, b, e, in_dim, out);
    });
  } else {
    rows(pay, sc, x, 0, out_dim, in_dim, out);
  }
}

void matvec_nf4_g128(const uint8_t* pay, const fp16_t* sc, const float* x,
                     uint32_t out_dim, uint32_t in_dim, float* out, ThreadPool* pool) {
  matvec_nf_rows(matvec_nf4_g128_rows, pay, sc, x, out_dim, in_dim, out, pool);
}

void matvec_nf5_g64(const uint8_t* pay, const fp16_t* sc, const float* x,
                    uint32_t out_dim, uint32_t in_dim, float* out, ThreadPool* pool) {
  matvec_nf_rows(matvec_nf5_g64_rows, pay, sc, x, out_dim, in_dim, out, pool);
}

void matvec_nf3_g128(const uint8_t* pay, const fp16_t* sc, const float* x,
                     uint32_t out_dim, uint32_t in_dim, float* out, ThreadPool* pool) {
  matvec_nf_rows(matvec_nf3_g128_rows, pay, sc, x, out_dim, in_dim, out, pool);
}

void matvec_hyb(const uint8_t* pay, const fp16_t* al, const float* lut,
                uint32_t r, uint32_t out_dim, uint32_t in_dim,
                const float* x, float* out, ThreadPool* pool) {
  if (pool && out_dim >= 128) {
    pool->parallel_for(out_dim / 32, [&](uint32_t b, uint32_t e) {
      matvec_hyb_rows(pay, al, lut, r, b * 32, e * 32, in_dim, x, out);
    });
  } else {
    matvec_hyb_rows(pay, al, lut, r, 0, out_dim, in_dim, x, out);
  }
}

// ---------------------------------------------------------------------------
// EoRA helpers
// ---------------------------------------------------------------------------
static void eora_b_rows(const fp16_t* B, const fp16_t* x_f16, const float* x_f32,
                        uint32_t rank, uint32_t in_dim, float* u_out) {
  for (uint32_t r = 0; r < rank; ++r) {
    const fp16_t* row = B + static_cast<size_t>(r) * in_dim;
    float acc = 0.0f;
    for (uint32_t i = 0; i < in_dim; ++i) {
      acc += load_f16(row + i) * (x_f16 ? load_f16(x_f16 + i) : x_f32[i]);
    }
    u_out[r] = acc;
  }
}

void eora_b_matvec(const fp16_t* B, const float* x_f32, uint32_t rank,
                   uint32_t in_dim, float* u_out) {
  eora_b_rows(B, nullptr, x_f32, rank, in_dim, u_out);
}

void eora_b_matvec_f16(const fp16_t* B, const fp16_t* x_f16, uint32_t rank,
                       uint32_t in_dim, float* u_out) {
  eora_b_rows(B, x_f16, nullptr, rank, in_dim, u_out);
}

void eora_a_accum(const fp16_t* A, const float* u, uint32_t out_dim,
                  uint32_t rank, float* out, bool u_is_f16_rounded) {
  float ur[64];
  for (uint32_t j = 0; j < rank; ++j) ur[j] = u_is_f16_rounded ? round_f16(u[j]) : u[j];
  for (uint32_t row = 0; row < out_dim; ++row) {
    const fp16_t* a = A + static_cast<size_t>(row) * rank;
    float acc = 0.0f;
    for (uint32_t j = 0; j < rank; ++j) acc += load_f16(a + j) * ur[j];
    out[row] += acc;
  }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
void decode_embed_and_norm(const FV51Weights& w, uint32_t tok, float* out) {
  const ModelConfig& cfg = w.cfg();
  const EmbedWeights& ew = w.embed();
  constexpr uint32_t D = 2304;
  float dec[2304];
  auto lookup = [&](uint32_t t, uint32_t& tier, uint32_t& row) -> bool {
    if (t >= cfg.unpadded_vocab_size || t >= kEmbedVocabSize ||
        !ew.tier_of_tok || !ew.row_of_tok)
      return false;
    tier = ew.tier_of_tok[t];
    row = ew.row_of_tok[t];
    return tier < 4 && row < embed_row_limit(tier);
  };
  if (tok >= cfg.unpadded_vocab_size) tok = 0;
  uint32_t tier = 0, row = 0;
  if (!lookup(tok, tier, row) && !lookup(0, tier, row)) {
    // Defensive fallback; the loader rejects malformed tables before this runs.
    if (!ew.t0_w || !ew.embed_norm) {
      std::memset(out, 0, D * sizeof(float));
      return;
    }
    std::memset(dec, 0, sizeof(dec));
    rmsnorm(dec, ew.embed_norm, D, cfg.rms_norm_eps, out);
    return;
  }

  if (tier == 3) {
    std::memcpy(dec, ew.t0_w + static_cast<size_t>(row) * D, D * sizeof(float));
  } else if (tier == 0) {
    const uint8_t* qrow = ew.q4_q + static_cast<size_t>(row) * 1152;
    const fp16_t* srow = ew.q4_sc + static_cast<size_t>(row) * 18;
    for (uint32_t g = 0; g < 18; ++g) {
      const float s = load_f16(srow + g);
      const uint8_t* src = qrow + g * 64;
      for (uint32_t i = 0; i < 128; i += 4) {
        const uint8_t b0 = src[i >> 1];
        const uint8_t b1 = src[(i >> 1) + 1];
        dec[g * 128 + i + 0] = kNF4_F32[b0 & 15] * s;
        dec[g * 128 + i + 1] = kNF4_F32[b0 >> 4] * s;
        dec[g * 128 + i + 2] = kNF4_F32[b1 & 15] * s;
        dec[g * 128 + i + 3] = kNF4_F32[b1 >> 4] * s;
      }
    }
  } else if (tier == 1) {
    const uint8_t* qrow = ew.q3_q + static_cast<size_t>(row) * 864;
    const fp16_t* srow = ew.q3_sc + static_cast<size_t>(row) * 18;
    for (uint32_t g = 0; g < 18; ++g) {
      const float s = load_f16(srow + g);
      const uint8_t* src = qrow + g * 48;
      for (uint32_t j = 0; j < 16; ++j) {
        const uint32_t v = static_cast<uint32_t>(src[j * 3]) |
                           (static_cast<uint32_t>(src[j * 3 + 1]) << 8) |
                           (static_cast<uint32_t>(src[j * 3 + 2]) << 16);
        for (uint32_t c = 0; c < 8; ++c) {
          dec[g * 128 + j * 8 + c] = kNF3_F32[(v >> (3 * c)) & 7u] * s;
        }
      }
    }
  } else {  // tier 2: hybrid codebook tail
    const uint32_t r = cfg.embed_tail_r;  // 7
    const uint32_t n_pad = (16 + r - 1) / r;
    const float al = load_f16(ew.tail_al + row);
    const float* lut = w.vocab_lut_exp_f32();
    const uint8_t* rowp = ew.tail_p + static_cast<size_t>(row) * (4 * 18 * r);
    for (uint32_t s = 0; s < 4; ++s) {
      uint32_t ring[160];
      const uint8_t* sp = rowp + s * (18 * r);
      for (uint32_t chunk = 0; chunk < 18; ++chunk) {
        uint64_t v = 0;
        for (uint32_t b = 0; b < r; ++b) v = (v << 8) | sp[chunk * r + b];
        const uint32_t dst = n_pad + chunk * 8;
        for (uint32_t j = 0; j < 8; ++j) {
          ring[dst + j] = static_cast<uint32_t>((v >> (r * (7 - j))) & ((1u << r) - 1u));
        }
      }
      for (uint32_t j = 0; j < n_pad; ++j) ring[j] = ring[144 + j];
      for (uint32_t k = 0; k < 144; ++k) {
        const uint32_t code21 = (ring[k] << 14) | (ring[k + 1] << 7) | ring[k + 2];
        const uint32_t idx = code21 & 0xFFFFu;
        const float* wv = lut + static_cast<size_t>(idx) * 4;
        float* dst = dec + s * 576 + k * 4;
        dst[0] = wv[0] * al;
        dst[1] = wv[1] * al;
        dst[2] = wv[2] * al;
        dst[3] = wv[3] * al;
      }
    }
  }

  if (tier != 3) {
    // Q^T mix across the 9 blocks of 256, FWHT-256, signs.
    float tmp[2304];
    const float* Q = ew.Q;
    for (uint32_t b = 0; b < 9; ++b) {
      float* y = tmp + b * 256;
      for (uint32_t i = 0; i < 256; ++i) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < 9; ++k) acc += Q[k * 9 + b] * dec[k * 256 + i];
        y[i] = acc;
      }
      fwht_pow2(y, 256);
      const float* sg = ew.sg + b * 256;
      for (uint32_t i = 0; i < 256; ++i) y[i] *= 0.0625f * sg[i];
    }
    std::memcpy(dec, tmp, sizeof(dec));
  }
  rmsnorm(dec, ew.embed_norm, D, cfg.rms_norm_eps, out);
}

// ---------------------------------------------------------------------------
// Final LM head
// ---------------------------------------------------------------------------
void lm_head_logits(const FV51Weights& w, const float* x_norm,
                    const fp16_t* x_rot, float* logits, ThreadPool* pool) {
  const ModelConfig& cfg = w.cfg();
  const HeadWeights& h = w.head();
  const uint32_t D = 2304;
  const uint32_t V = cfg.unpadded_vocab_size;  // 200058
  float xr[2304];
  for (uint32_t i = 0; i < D; ++i) xr[i] = load_f16(x_rot + i);

  std::vector<float> raw(V);
  // Tier 1: NF4 g128, 32768 rows.
  if (pool && cfg.head_n4 >= 128) {
    pool->parallel_for(cfg.head_n4, [&](uint32_t b, uint32_t e) {
      matvec_nf4_g128_rows(h.t1_pay, h.t1_sc, xr, b, e, D, raw.data());
    });
  } else {
    matvec_nf4_g128_rows(h.t1_pay, h.t1_sc, xr, 0, cfg.head_n4, D, raw.data());
  }
  // Tier 2: NF3 g128, 65536 rows.
  if (pool && cfg.head_n3 >= 128) {
    pool->parallel_for(cfg.head_n3, [&](uint32_t b, uint32_t e) {
      matvec_nf3_g128_rows(h.t2_pay, h.t2_sc, xr, b, e, D, raw.data() + cfg.head_n4);
    });
  } else {
    matvec_nf3_g128_rows(h.t2_pay, h.t2_sc, xr, 0, cfg.head_n3, D, raw.data() + cfg.head_n4);
  }
  // Tier 3: hybrid cb128k, 101696 rows (r=8).
  const uint32_t nb3 = cfg.head_nt / 32;
  if (pool && nb3 > 1) {
    pool->parallel_for(nb3, [&](uint32_t b, uint32_t e) {
      matvec_hyb_rows(h.t3_pay, h.t3_al, w.hyb_lut128k_f32(), 8,
                      b * 32, e * 32, D, xr, raw.data() + cfg.head_n4 + cfg.head_n3);
    });
  } else {
    matvec_hyb_rows(h.t3_pay, h.t3_al, w.hyb_lut128k_f32(), 8,
                    0, cfg.head_nt, D, xr, raw.data() + cfg.head_n4 + cfg.head_n3);
  }
  // Tier 0: 58 rows of raw fp16 weights dotted with fp16-rounded x_norm.
  const uint32_t base0 = cfg.head_n4 + cfg.head_n3 + cfg.head_nt;
  for (uint32_t r = 0; r < cfg.head_n0; ++r) {
    const fp16_t* row = h.t0_w + static_cast<size_t>(r) * D;
    float acc = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
      acc += load_f16(row + i) * round_f16(x_norm[i]);
    }
    raw[base0 + r] = acc;
  }


  const float cap = cfg.final_logit_softcap;
  const uint32_t* fwd = w.head_fwd_perm();
  for (uint32_t p = 0; p < V; ++p) {
    const uint32_t dst = fwd[p];
    logits[dst] = cap * std::tanh(raw[p] / cap);
  }
}

}  // namespace n2
