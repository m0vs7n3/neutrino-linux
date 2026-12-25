#include "engine_cpu.hpp"
#include "vulkan_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstdio>
#include <cstdlib>

namespace n2 {

namespace {
constexpr uint32_t kD = 2304;
constexpr uint32_t kHq = 24;
constexpr uint32_t kHkv = 8;
constexpr uint32_t kDh = 128;
constexpr uint32_t kQ = 3072;
constexpr uint32_t kK = 1024;
constexpr uint32_t kRel = 384;
constexpr uint32_t kI = 1152;
constexpr float kInvSqrt5 = 0.44721359549995793f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt8 = 0.3535533905932738f;

inline float round_f16(float x) { return static_cast<float>(static_cast<fp16_t>(x)); }

inline float sigmoidf(float x) {
  if (x >= 0.0f) {
    const float e = std::exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

uint32_t slot_to_phys(uint32_t slot) {
  if (slot < 24) return slot;                 // pre-loop 0..5, iter0 6..17, tail 18..23
  if (slot < 36) return slot - 24 + 6;        // loop iter 1: 6..17
  return slot - 36 + 6;                       // loop iter 2: 6..17
}
}  // namespace

EngineCPU::EngineCPU() = default;
EngineCPU::~EngineCPU() = default;

bool EngineCPU::init(const FV51Weights* weights, uint32_t max_seq, uint32_t n_threads,
                     std::string& err) {
  if (!weights) {
    err = "null weights";
    return false;
  }
  if (max_seq < 16) {
    err = "max_seq too small";
    return false;
  }
  w_ = weights;
  max_seq_ = max_seq;
  pos_ = 0;
  n_blocks_ = 0;
  pool_ = std::make_unique<ThreadPool>(n_threads);

  partial_.assign(kD, 0.0f);
  bs_buf_.assign(4 * kD, 0.0f);
  msgs12_.assign(12 * 4 * kD, 0.0f);
  h_in_.assign(3 * kD, 0.0f);
  h_qkv_.assign(3 * kD, 0.0f);
  x_norm_.assign(3 * kD, 0.0f);
  x_rot_.assign(3 * kD, 0.0f);
  x_rot_h_.assign(3 * kD, 0);
  q_raw_.assign(kQ, 0.0f);
  og_raw_.assign(kQ, 0.0f);
  rel_raw_.assign(kRel, 0.0f);
  k_raw_.assign(kK, 0.0f);
  v_raw_.assign(kK, 0.0f);
  q_ready_.assign(kQ, 0.0f);
  rel_ready_.assign(kRel, 0.0f);
  rel_bias_.assign(kHq * 1024, 0.0f);
  sink_.assign(kHq, 0.0f);
  k_out_.assign(kK, 0.0f);
  v_out_.assign(kK, 0.0f);
  attn_scores_.assign(max_seq_, 0.0f);
  o_unrot_.assign(kQ, 0.0f);
  o_unrot_h_.assign(kQ, 0);
  o_mid_.assign(kQ, 0.0f);
  o_rot_.assign(kQ, 0.0f);
  o_rot_h_.assign(kQ, 0);
  o_raw_.assign(kD, 0.0f);
  o_sconv_.assign(kD, 0.0f);
  h_mlp_.assign(kD, 0.0f);
  mg_tmp_.assign(kD, 0.0f);
  mlp_xnorm_.assign(kD, 0.0f);
  mlp_xrot_.assign(kD, 0.0f);
  mlp_xrot_h32_.assign(kD, 0.0f);
  mlp_xrot_h_.assign(kD, 0);
  router_scores_.assign(128, 0.0f);
  router_biased_.assign(128, 0.0f);
  gu_.assign(kD, 0.0f);
  act_.assign(kI, 0.0f);
  dn_rot_.assign(kI, 0.0f);
  dn_rot_h_.assign(kI, 0);
  dn_.assign(kD, 0.0f);
  moe_out_.assign(kD, 0.0f);
  mlp_sconv_.assign(kD, 0.0f);
  h_final_.assign(kD, 0.0f);
  xnorm_head_.assign(kD, 0.0f);
  xrot_head_.assign(kD, 0.0f);
  xrot_head_h_.assign(kD, 0);
  dn_rot8_.assign(8 * kI, 0.0f);

  has_snapshot_ = false;
  snapshot_pos_ = 0;
  snapshot_states_.clear();
  snapshot_states_.shrink_to_fit();
  snapshot_local_kv_.clear();
  snapshot_local_kv_.shrink_to_fit();
  graph_ = false;
  graph_error_.clear();
  if (vk_ && vk_->ok()) {
    graph_ = vk_->graph_init(*w_, max_seq_, graph_error_);
    if (graph_) {
      graph_error_.clear();
    } else if (require_graph_) {
      err = "the full GPU graph cannot start: " + graph_error_;
      return false;
    }
  }
  passes_.clear();
  passes_.resize(48);
  for (uint32_t s = 0; s < 48; ++s) {
    const uint32_t phys = slot_to_phys(s);
    const uint32_t layer_id = phys;  // physical layer for this pass
    const bool local = w_->cfg().is_local(layer_id);
    PassKV& kv = passes_[s];
    kv.is_local = local;
    // The reference runtime sizes sliding-window caches to W + 128 = 1152
    // slots and indexes them with pos % 1152 (attention window is still 1024).
    kv.cap = local ? 1152u : max_seq_;
    if (graph_) continue;
    const size_t kv_elems = static_cast<size_t>(kv.cap) * kK;
    kv.k.assign(kv_elems, 0);
    kv.v.assign(kv_elems, 0);
    kv.k_state.assign(kK * 3, 0.0f);
    kv.v_state.assign(kK * 3, 0.0f);
    kv.o_state.assign(kD * 3, 0.0f);
    kv.m_state.assign(kD * 3, 0.0f);
  }
  return true;
}

void EngineCPU::reset() {
  pos_ = 0;
  n_blocks_ = 0;
  has_snapshot_ = false;
  snapshot_pos_ = 0;
  if (graph_ && vk_) vk_->graph_reset();
  for (auto& kv : passes_) {
    std::fill(kv.k_state.begin(), kv.k_state.end(), 0.0f);
    std::fill(kv.v_state.begin(), kv.v_state.end(), 0.0f);
    std::fill(kv.o_state.begin(), kv.o_state.end(), 0.0f);
    std::fill(kv.m_state.begin(), kv.m_state.end(), 0.0f);
  }
}

bool EngineCPU::save_state(std::string& err) {
  if (!w_) { err = "engine not initialized"; return false; }
  if (graph_ && vk_) {
    if (!vk_->graph_save_state(err)) return false;
    snapshot_pos_ = pos_;
    has_snapshot_ = true;
    return true;
  }
  size_t state_need = 0, kv_need = 0;
  for (const auto& kv : passes_) {
    state_need += kv.k_state.size() + kv.v_state.size() + kv.o_state.size() + kv.m_state.size();
    if (kv.is_local) kv_need += kv.k.size() + kv.v.size();
  }
  snapshot_states_.resize(state_need);
  snapshot_local_kv_.resize(kv_need);
  size_t so = 0, ko = 0;
  for (const auto& kv : passes_) {
    auto put_state = [&](const std::vector<float>& src) {
      if (!src.empty()) std::memcpy(snapshot_states_.data() + so, src.data(),
                                    src.size() * sizeof(float));
      so += src.size();
    };
    put_state(kv.k_state);
    put_state(kv.v_state);
    put_state(kv.o_state);
    put_state(kv.m_state);
    if (kv.is_local) {
      if (!kv.k.empty()) std::memcpy(snapshot_local_kv_.data() + ko, kv.k.data(),
                                    kv.k.size() * sizeof(fp16_t));
      ko += kv.k.size();
      if (!kv.v.empty()) std::memcpy(snapshot_local_kv_.data() + ko, kv.v.data(),
                                    kv.v.size() * sizeof(fp16_t));
      ko += kv.v.size();
    }
  }
  snapshot_pos_ = pos_;
  has_snapshot_ = true;
  return true;
}

bool EngineCPU::restore_state(std::string& err) {
  if (!w_) { err = "engine not initialized"; return false; }
  if (!has_snapshot_) { err = "no saved prompt state"; return false; }
  if (graph_ && vk_) {
    if (!vk_->graph_restore_state(err)) return false;
    pos_ = snapshot_pos_;
    n_blocks_ = 0;
    return true;
  }
  size_t state_need = 0, kv_need = 0;
  for (const auto& kv : passes_) {
    state_need += kv.k_state.size() + kv.v_state.size() + kv.o_state.size() + kv.m_state.size();
    if (kv.is_local) kv_need += kv.k.size() + kv.v.size();
  }
  if (snapshot_states_.size() != state_need || snapshot_local_kv_.size() != kv_need) {
    err = "saved prompt state does not match engine layout";
    return false;
  }
  size_t so = 0, ko = 0;
  for (auto& kv : passes_) {
    auto get_state = [&](std::vector<float>& dst) {
      if (!dst.empty()) std::memcpy(dst.data(), snapshot_states_.data() + so,
                                    dst.size() * sizeof(float));
      so += dst.size();
    };
    get_state(kv.k_state);
    get_state(kv.v_state);
    get_state(kv.o_state);
    get_state(kv.m_state);
    if (kv.is_local) {
      if (!kv.k.empty()) std::memcpy(kv.k.data(), snapshot_local_kv_.data() + ko,
                                    kv.k.size() * sizeof(fp16_t));
      ko += kv.k.size();
      if (!kv.v.empty()) std::memcpy(kv.v.data(), snapshot_local_kv_.data() + ko,
                                    kv.v.size() * sizeof(fp16_t));
      ko += kv.v.size();
    }
  }
  pos_ = snapshot_pos_;
  n_blocks_ = 0;
  return true;
}

size_t EngineCPU::kv_bytes() const {
  if (graph_ && vk_) return static_cast<size_t>(vk_->graph_kv_bytes());
  size_t total = 0;
  for (const auto& kv : passes_) {
    total += kv.k.capacity() * sizeof(fp16_t) + kv.v.capacity() * sizeof(fp16_t);
    total += kv.k_state.capacity() * sizeof(float) + kv.v_state.capacity() * sizeof(float);
    total += kv.o_state.capacity() * sizeof(float) + kv.m_state.capacity() * sizeof(float);
  }
  return total;
}

bool EngineCPU::layer_forward(uint32_t phys, uint32_t slot, bool has_mg, uint32_t msg_idx,
                              uint32_t pos, std::string& err) {
  const ModelConfig& cfg = w_->cfg();
  const LayerWeights& lw = w_->layer(phys);
  PassKV& kv = passes_[slot];
  const bool local = lw.is_local;
  const float eps = cfg.rms_norm_eps;

  // ------------------------------------------------------------------
  // 1. Attention input (block attention residual)
  // ------------------------------------------------------------------
  const uint32_t n_q = local ? 1u : 3u;
  if (phys == 0) {
    std::memcpy(h_in_.data(), partial_.data(), kD * sizeof(float));
  } else {
    block_attn_res(bs_buf_.data(), n_blocks_, partial_.data(), lw.attn_in_query,
                   n_q, kD, eps, h_in_.data());
  }

  // ------------------------------------------------------------------
  // 2. Message gate (loop iterations 1 & 2) / channel setup
  // ------------------------------------------------------------------
  const bool shared_q = local && !has_mg;
  if (has_mg) {
    for (uint32_t c = 0; c < 3; ++c) {
      const float* hbase = local ? h_in_.data() : (h_in_.data() + c * kD);
      const float* msg = msgs12_.data() + (static_cast<size_t>(msg_idx) * 4 + c) * kD;
      message_gate_apply(hbase, msg, lw.mg[c], kD, eps, h_qkv_.data() + c * kD);
    }
  } else {
    for (uint32_t c = 0; c < 3; ++c) {
      const float* src = local ? h_in_.data() : (h_in_.data() + c * kD);
      std::memcpy(h_qkv_.data() + c * kD, src, kD * sizeof(float));
    }
  }

  // ------------------------------------------------------------------
  // 3. Pre-attention RMSNorm + R51 rotation
  // ------------------------------------------------------------------
  if (shared_q) {
    rmsnorm(h_qkv_.data(), lw.input_ln, kD, eps, x_norm_.data());
    r51_rotate_f16(x_norm_.data(), lw.sg_attn_in, lw.Q_attn_in, kD, 256,
                   x_rot_h_.data());
    for (uint32_t i = 0; i < kD; ++i) x_rot_[i] = static_cast<float>(x_rot_h_[i]);
  } else {
    for (uint32_t c = 0; c < 3; ++c) {
      const float* nw;
      if (local) {
        nw = lw.input_ln;
      } else if (c == 0) {
        nw = lw.q_input_ln;
      } else if (c == 1) {
        nw = lw.k_input_ln;
      } else {
        nw = lw.v_input_ln;
      }
      rmsnorm(h_qkv_.data() + c * kD, nw, kD, eps, x_norm_.data() + c * kD);
      r51_rotate_f16(x_norm_.data() + c * kD, lw.sg_attn_in, lw.Q_attn_in,
                     kD, 256, x_rot_h_.data() + c * kD);
      for (uint32_t i = 0; i < kD; ++i) {
        x_rot_[c * kD + i] = static_cast<float>(x_rot_h_[c * kD + i]);
      }
    }
  }

  // EoRA low-rank path for the looped core layers.
  float u_q[32] = {0.0f};
  float u_o[32] = {0.0f};
  if (lw.is_loop) {
    float xnh[kD];
    for (uint32_t i = 0; i < kD; ++i) xnh[i] = round_f16(x_norm_[i]);
    eora_b_matvec(lw.q_eora_B, xnh, 32, kD, u_q);
  }

  // ------------------------------------------------------------------
  // 4. QKV / ogate / rel projections
  // ------------------------------------------------------------------
  const bool use_vk = (vk_ != nullptr && vk_->ok());
  if (use_vk) {
    if (!vk_->attn_projections(lw, x_rot_.data(), shared_q ? 1u : 3u, shared_q ? 0u : 1u,
                               shared_q ? 0u : 2u, q_raw_.data(), og_raw_.data(),
                               rel_raw_.data(), k_raw_.data(), v_raw_.data(), err)) {
      return false;
    }
    if (lw.is_loop) eora_a_accum(lw.q_eora_A, u_q, kQ, 32, q_raw_.data(), false);
  } else {
    matvec_nf4_g128(lw.q_pay, lw.q_sc, x_rot_.data(), kQ, kD, q_raw_.data(), pool_.get());
    if (lw.is_loop) eora_a_accum(lw.q_eora_A, u_q, kQ, 32, q_raw_.data(), false);
    matvec_nf4_g128(lw.og_pay, lw.og_sc, x_rot_.data(), kQ, kD, og_raw_.data(), pool_.get());
    matvec_nf4_g128(lw.rel_pay, lw.rel_sc, x_rot_.data(), kRel, kD, rel_raw_.data(), pool_.get());
    const float* xk = shared_q ? x_rot_.data() : (x_rot_.data() + kD);
    const float* xv = shared_q ? x_rot_.data() : (x_rot_.data() + 2 * kD);
    if (lw.kv_is_nf5) {
      matvec_nf5_g64(lw.k_pay, lw.k_sc, xk, kK, kD, k_raw_.data(), pool_.get());
      matvec_nf5_g64(lw.v_pay, lw.v_sc, xv, kK, kD, v_raw_.data(), pool_.get());
    } else {
      matvec_nf4_g128(lw.k_pay, lw.k_sc, xk, kK, kD, k_raw_.data(), pool_.get());
      matvec_nf4_g128(lw.v_pay, lw.v_sc, xv, kK, kD, v_raw_.data(), pool_.get());
    }
  }

  // ------------------------------------------------------------------
  // 5. QKV preparation and KV cache store
  // ------------------------------------------------------------------
  const float log_sc = local ? 1.0f
                             : global_log_scale(pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha);
  // Q per-head scaled L2 clip.
  for (uint32_t h = 0; h < kHq; ++h) {
    const float* qr = q_raw_.data() + h * kDh;
    const float* qs = lw.q_norm_scale + h * kDh;
    float tmp[kDh];
    float l2 = 0.0f;
    for (uint32_t d = 0; d < kDh; ++d) {
      tmp[d] = qr[d] * qs[d];
      l2 += tmp[d] * tmp[d];
    }
    const float fac = std::min(1.0f, cfg.qk_l2_clip / (std::sqrt(l2) + 1e-6f)) * log_sc;
    for (uint32_t d = 0; d < kDh; ++d) q_ready_[h * kDh + d] = tmp[d] * fac;
  }
  // Relative position bias: per-head 16-dim vector, scaled L2 clip, linear proj.
  for (uint32_t h = 0; h < kHq; ++h) {
    float tmp[16];
    float l2 = 0.0f;
    for (uint32_t d = 0; d < 16; ++d) {
      tmp[d] = rel_raw_[h * 16 + d] * lw.rel_norm_scale[h * 16 + d];
      l2 += tmp[d] * tmp[d];
    }
    const float fac = std::min(1.0f, cfg.rel_l2_clip / (std::sqrt(l2) + 1e-6f)) * log_sc;
    for (uint32_t d = 0; d < 16; ++d) rel_ready_[h * 16 + d] = tmp[d] * fac;
  }
  std::fill(rel_bias_.begin(), rel_bias_.end(), 0.0f);
  const uint32_t rel_len = std::min<uint32_t>(pos + 1, 1024);
  for (uint32_t h = 0; h < kHq; ++h) {
    const float* rr = rel_ready_.data() + h * 16;
    float* rb = rel_bias_.data() + h * 1024;
    for (uint32_t d = 0; d < rel_len; ++d) {
      float acc = 0.0f;
      for (uint32_t i = 0; i < 16; ++i) acc += rr[i] * lw.rel_proj[i * 1024 + d];
      rb[d] = acc;
    }
  }
  // Attention sinks: dot(x_norm[0], sink_proj[h]) in fp32.
  for (uint32_t h = 0; h < kHq; ++h) {
    const float* sw = lw.sink_proj + h * kD;
    float acc = 0.0f;
    for (uint32_t i = 0; i < kD; ++i) acc += x_norm_[i] * sw[i];
    sink_[h] = acc;
  }

  // K/V sconv.
  if (local) {
    sconv_step(kv.k_state.data(), k_raw_.data(), lw.k_sconv_w, kK, kInvSqrt5, k_out_.data());
    sconv_step(kv.v_state.data(), v_raw_.data(), lw.v_sconv_w, kK, kInvSqrt5, v_out_.data());
  } else {
    sconv_dynamic_step(kv.k_state.data(), k_raw_.data(), lw.k_sconv_sw, lw.k_sconv_wp,
                       x_norm_.data() + kD, kHkv, k_out_.data());
    sconv_dynamic_step(kv.v_state.data(), v_raw_.data(), lw.v_sconv_sw, lw.v_sconv_wp,
                       x_norm_.data() + 2 * kD, kHkv, v_out_.data());
  }
  // Store K (per-head L2 clipped) and V (per-head unweighted RMSNorm) as fp16.
  uint32_t cache_slot;
  if (local) {
    cache_slot = local_kv_slot(pos);
  } else {
    if (pos >= kv.cap) {
      err = "position exceeds max_seq";
      return false;
    }
    cache_slot = pos;
  }
  fp16_t* kcache = kv.k.data() + static_cast<size_t>(cache_slot) * kK;
  fp16_t* vcache = kv.v.data() + static_cast<size_t>(cache_slot) * kK;
  for (uint32_t hkv = 0; hkv < kHkv; ++hkv) {
    const uint32_t base = hkv * kDh;
    float l2 = 0.0f, sq = 0.0f;
    for (uint32_t d = 0; d < kDh; ++d) {
      l2 += k_out_[base + d] * k_out_[base + d];
      sq += v_out_[base + d] * v_out_[base + d];
    }
    const float kfac = std::min(1.0f, cfg.qk_l2_clip / (std::sqrt(l2) + 1e-6f));
    const float vfac = 1.0f / std::sqrt(sq / static_cast<float>(kDh) + eps);
    for (uint32_t d = 0; d < kDh; ++d) {
      kcache[base + d] = static_cast<fp16_t>(k_out_[base + d] * kfac);
      vcache[base + d] = static_cast<fp16_t>(v_out_[base + d] * vfac);
    }
  }

  // ------------------------------------------------------------------
  // 6. GQA attention + sink + ogate + FWHT128 + H8Q3 mix
  // ------------------------------------------------------------------
  const uint32_t start = local ? (pos >= 1023u ? pos - 1023u : 0u) : 0u;
  for (uint32_t h = 0; h < kHq; ++h) {
    const uint32_t hkv = h / 3;
    const float* qp = q_ready_.data() + h * kDh;
    const float* rb = rel_bias_.data() + h * 1024;
    float mx = sink_[h];
    const uint32_t kbase = hkv * kDh;
    for (uint32_t t = start; t <= pos; ++t) {
      const uint32_t cslot = local ? local_kv_slot(t) : t;
      const fp16_t* kk = kv.k.data() + static_cast<size_t>(cslot) * kK + kbase;
      float dot = 0.0f;
      for (uint32_t d = 0; d < kDh; ++d) dot += qp[d] * static_cast<float>(kk[d]);
      float sc = dot * kInvSqrt128;
      const uint32_t dist = pos - t;
      if (dist < 1024) sc += rb[dist];
      attn_scores_[t - start] = sc;
      if (sc > mx) mx = sc;
    }
    float denom = std::exp(sink_[h] - mx);
    float oacc[kDh] = {0.0f};
    for (uint32_t t = start; t <= pos; ++t) {
      const float wgt = std::exp(attn_scores_[t - start] - mx);
      denom += wgt;
      const uint32_t cslot = local ? local_kv_slot(t) : t;
      const fp16_t* vv = kv.v.data() + static_cast<size_t>(cslot) * kK + kbase;
      for (uint32_t d = 0; d < kDh; ++d) oacc[d] += wgt * static_cast<float>(vv[d]);
    }
    const float inv_denom = 1.0f / denom;
    float unrot[kDh];
    for (uint32_t d = 0; d < kDh; ++d) {
      const float u = oacc[d] * inv_denom * sigmoidf(og_raw_[h * kDh + d]);
      unrot[d] = u;
      o_unrot_[h * kDh + d] = u;
      o_unrot_h_[h * kDh + d] = static_cast<fp16_t>(u);
    }
    // o_mid = FWHT128(o_unrot * sg_o_in) / sqrt(128)
    for (uint32_t d = 0; d < kDh; ++d) {
      unrot[d] *= lw.sg_o_in[h * kDh + d];
    }
    fwht_inplace(unrot, kDh);
    for (uint32_t d = 0; d < kDh; ++d) {
      o_mid_[h * kDh + d] = unrot[d] * kInvSqrt128;
    }
  }

  // EoRA B_o @ fp16(o_unrot), rounded to fp16 (u_o is stored as half in Metal).
  if (lw.is_loop) {
    eora_b_matvec_f16(lw.o_eora_B, o_unrot_h_.data(), 32, kQ, u_o);
    for (uint32_t r = 0; r < 32; ++r) u_o[r] = round_f16(u_o[r]);
  }

  // o_h8q3: per head-dim FWHT8 over groups of 8 heads, then 3x3 Q mix.
  for (uint32_t d = 0; d < kDh; ++d) {
    float arr[3][8];
    for (uint32_t g = 0; g < 3; ++g) {
      for (uint32_t j = 0; j < 8; ++j) arr[g][j] = o_mid_[(g * 8 + j) * kDh + d];
      fwht_inplace(arr[g], 8);
      for (uint32_t j = 0; j < 8; ++j) arr[g][j] *= kInvSqrt8;
    }
    for (uint32_t g2 = 0; g2 < 3; ++g2) {
      for (uint32_t j = 0; j < 8; ++j) {
        float v = 0.0f;
        for (uint32_t g = 0; g < 3; ++g) v += lw.Q_o_in[g2 * 3 + g] * arr[g][j];
        const uint32_t idx = (g2 * 8 + j) * kDh + d;
        const fp16_t hv = static_cast<fp16_t>(v);
        o_rot_h_[idx] = hv;
        o_rot_[idx] = static_cast<float>(hv);
      }
    }
  }

  // ------------------------------------------------------------------
  // 7. O projection + post-attention sconv + boundary residual
  // ------------------------------------------------------------------
  if (use_vk) {
    if (!vk_->oproj(lw, o_rot_.data(), o_raw_.data(), err)) return false;
  } else {
    matvec_nf4_g128(lw.o_pay, lw.o_sc, o_rot_.data(), kD, kQ, o_raw_.data(), pool_.get());
  }
  if (lw.is_loop) eora_a_accum(lw.o_eora_A, u_o, kD, 32, o_raw_.data(), false);
  sconv_step(kv.o_state.data(), o_raw_.data(), lw.post_attn_sconv_w, kD, kInvSqrt5,
             o_sconv_.data());
  if (lw.is_boundary) {
    if (n_blocks_ >= 4) {
      err = "block attention residual overflow";
      return false;
    }
    std::memcpy(bs_buf_.data() + static_cast<size_t>(n_blocks_) * kD, partial_.data(),
                kD * sizeof(float));
    ++n_blocks_;
    std::memcpy(partial_.data(), o_sconv_.data(), kD * sizeof(float));
  } else {
    for (uint32_t i = 0; i < kD; ++i) partial_[i] += o_sconv_[i];
  }

  // ------------------------------------------------------------------
  // 8. MoE sublayer
  // ------------------------------------------------------------------
  block_attn_res(bs_buf_.data(), n_blocks_, partial_.data(), lw.mlp_in_query, 1, kD, eps,
                 h_mlp_.data());
  if (has_mg) {
    const float* msg = msgs12_.data() + (static_cast<size_t>(msg_idx) * 4 + 3) * kD;
    message_gate_apply(h_mlp_.data(), msg, lw.mg[3], kD, eps, mg_tmp_.data());
    std::memcpy(h_mlp_.data(), mg_tmp_.data(), kD * sizeof(float));
  }
  rmsnorm(h_mlp_.data(), lw.post_attn_ln, kD, eps, mlp_xnorm_.data());
  r51_rotate_f16(mlp_xnorm_.data(), lw.sg_gu, lw.Q_gu, kD, 256, mlp_xrot_h_.data());
  for (uint32_t i = 0; i < kD; ++i) mlp_xrot_[i] = static_cast<float>(mlp_xrot_h_[i]);
  // Router scores: sigmoid(fp16(dot(router_w[e], fp16(x_norm)))).
  float xnh[kD];
  for (uint32_t i = 0; i < kD; ++i) xnh[i] = round_f16(mlp_xnorm_[i]);
  for (uint32_t e = 0; e < 128; ++e) {
    const fp16_t* rw = lw.router_w + static_cast<size_t>(e) * kD;
    float acc = 0.0f;
    for (uint32_t i = 0; i < kD; ++i) acc += static_cast<float>(rw[i]) * xnh[i];
    const float sc = sigmoidf(round_f16(acc));
    router_scores_[e] = sc;
    router_biased_[e] = sc + lw.router_bias[e];
  }
  // Top-8 by biased score (ties -> lower index).
  uint32_t top_idx[8];
  bool used[128] = {false};
  for (uint32_t k = 0; k < 8; ++k) {
    float best = -std::numeric_limits<float>::infinity();
    uint32_t best_e = 0;
    for (uint32_t e = 0; e < 128; ++e) {
      if (used[e]) continue;
      if (router_biased_[e] > best) {
        best = router_biased_[e];
        best_e = e;
      }
    }
    used[best_e] = true;
    top_idx[k] = best_e;
  }
  float wsum = 0.0f;
  float top_w[8];
  for (uint32_t k = 0; k < 8; ++k) wsum += router_scores_[top_idx[k]];
  for (uint32_t k = 0; k < 8; ++k) {
    top_w[k] = router_scores_[top_idx[k]] * 8.0f / (wsum + 1e-20f);
  }

  std::fill(moe_out_.begin(), moe_out_.end(), 0.0f);
  uint32_t r_gu8[8], off_gu8[8], r_dn8[8], off_dn8[8];
  for (uint32_t k = 0; k < 8; ++k) {
    const uint32_t* meta = lw.moe_meta + static_cast<size_t>(top_idx[k]) * 4;
    r_gu8[k] = meta[0]; r_dn8[k] = meta[1]; off_gu8[k] = meta[2]; off_dn8[k] = meta[3];
  }
  if (use_vk) {
    // GU for all 8 experts in one command buffer, then activation/R51 on CPU,
    // then DN for all 8 experts in a second command buffer.
    if (!vk_->moe_gu(lw, mlp_xrot_.data(), top_idx, r_gu8, off_gu8, err)) return false;
    // GU partials are layout [expert k][slice s=0..3][2304]; sum slices.
    const float* gu_part = vk_->out_floats();
    for (uint32_t k = 0; k < 8; ++k) {
      const float* g0 = gu_part + static_cast<size_t>(k) * 4 * kD;
      for (uint32_t i = 0; i < kI; ++i) {
        const float g = g0[i] + g0[kD + i] + g0[2 * kD + i] + g0[3 * kD + i];
        const uint32_t iu = kI + i;
        const float u = g0[iu] + g0[kD + iu] + g0[2 * kD + iu] + g0[3 * kD + iu];
        act_[i] = 100.0f * std::tanh(g * 0.25f) * sigmoidf(g) * std::tanh(u * 0.04f);
      }
      r51_rotate_f16(act_.data(), lw.sg_dn, lw.Q_dn, kI, 128, dn_rot_h_.data());
      for (uint32_t i = 0; i < kI; ++i) dn_rot8_[k * kI + i] = static_cast<float>(dn_rot_h_[i]);
    }
    if (!vk_->moe_dn(lw, dn_rot8_.data(), top_idx, r_dn8, off_dn8, err)) return false;
    // DN partials are layout [expert k][slice s=0..1][2304].
    const float* dn_part = vk_->out_floats();
    for (uint32_t k = 0; k < 8; ++k) {
      const float wk = top_w[k];
      const float* d0 = dn_part + static_cast<size_t>(k) * 2 * kD;
      for (uint32_t i = 0; i < kD; ++i) moe_out_[i] += wk * (d0[i] + d0[kD + i]);
    }
  } else {
    for (uint32_t k = 0; k < 8; ++k) {
      const uint32_t e = top_idx[k];
      const fp16_t* gu_al = lw.moe_gu_al + static_cast<size_t>(e) * kD;
      matvec_hyb(lw.moe_gu_pay + off_gu8[k], gu_al, w_->hyb_lut32_f32(), r_gu8[k],
                 kD, kD, mlp_xrot_.data(), gu_.data(), pool_.get());
      for (uint32_t i = 0; i < kI; ++i) {
        const float g = gu_[i];
        const float u = gu_[kI + i];
        act_[i] = 100.0f * std::tanh(g * 0.25f) * sigmoidf(g) * std::tanh(u * 0.04f);
      }
      // R51_128 with dn signs folded into the rotation (sg_dn passed here).
      r51_rotate_f16(act_.data(), lw.sg_dn, lw.Q_dn, kI, 128, dn_rot_h_.data());
      for (uint32_t i = 0; i < kI; ++i) dn_rot_[i] = static_cast<float>(dn_rot_h_[i]);
      const fp16_t* dn_al = lw.moe_dn_al + static_cast<size_t>(e) * kD;
      matvec_hyb(lw.moe_dn_pay + off_dn8[k], dn_al, w_->hyb_lut32_f32(), r_dn8[k],
                 kD, kI, dn_rot_.data(), dn_.data(), pool_.get());
      const float wk = top_w[k];
      for (uint32_t i = 0; i < kD; ++i) moe_out_[i] += wk * dn_[i];
    }
  }
  sconv_step(kv.m_state.data(), moe_out_.data(), lw.post_mlp_sconv_w, kD, kInvSqrt5,
             mlp_sconv_.data());
  for (uint32_t i = 0; i < kD; ++i) partial_[i] += mlp_sconv_[i];
  return true;
}

bool EngineCPU::step(uint32_t token_id, float* logits_out, std::string& err) {
  if (!w_ || pos_ >= max_seq_) {
    err = "context length exceeded (or engine not initialized)";
    return false;
  }
  const ModelConfig& cfg = w_->cfg();
  const float eps = cfg.rms_norm_eps;
  const uint32_t pos = pos_;
  if (graph_ && vk_) {
    if (!vk_->graph_step(*w_, token_id, pos, logits_out, err)) return false;
    ++pos_;
    return true;
  }

  decode_embed_and_norm(*w_, token_id, partial_.data());
  n_blocks_ = 0;

  // Pre-loop physical layers 0..5.
  for (uint32_t phys = 0; phys < 6; ++phys) {
    if (!layer_forward(phys, phys, false, 0, pos, err)) return false;
  }
  float pre_loop_partial[kD];
  std::memcpy(pre_loop_partial, partial_.data(), sizeof(pre_loop_partial));

  // Loop iteration 0: physical 6..17, no message gate.
  for (uint32_t phys = 6; phys < 18; ++phys) {
    if (!layer_forward(phys, phys, false, 0, pos, err)) return false;
  }

  // Loop iterations 1 and 2: compute messages from the previous iteration,
  // restore the pre-loop residual and run physical 6..17 with message gates.
  for (uint32_t iter = 1; iter <= 2; ++iter) {
    const float* mq = w_->message_input_query();
    // The reference kernel runs msgs12 with cfg.base = 2, cfg.count = 1 over
    // bs_buf[2] (sum of L06..L11 of the previous loop pass) and partial
    // (sum of L12..L17 of the previous loop pass). bs_buf[0]/[1] are excluded.
    for (uint32_t k = 0; k < 12; ++k) {
      for (uint32_t q = 0; q < 4; ++q) {
        const float* qp = mq + (static_cast<size_t>(k) * 4 + q) * kD;
        float* mo = msgs12_.data() + (static_cast<size_t>(k) * 4 + q) * kD;
        block_attn_res(bs_buf_.data() + 2 * kD, 1, partial_.data(), qp, 1, kD, eps, mo);
      }
    }
    std::memcpy(partial_.data(), pre_loop_partial, sizeof(pre_loop_partial));
    n_blocks_ = 1;
    const uint32_t slot_base = (iter == 1) ? 24u : 36u;
    for (uint32_t phys = 6; phys < 18; ++phys) {
      const uint32_t slot = slot_base + (phys - 6);
      if (!layer_forward(phys, slot, true, phys - 6, pos, err)) return false;
    }
  }

  // Tail physical layers 18..23.
  for (uint32_t phys = 18; phys < 24; ++phys) {
    if (!layer_forward(phys, phys, false, 0, pos, err)) return false;
  }

  // Final block attention residual + RMSNorm + R51 + LM head.
  block_attn_res(bs_buf_.data(), n_blocks_, partial_.data(), w_->head().final_query, 1,
                 kD, eps, h_final_.data());
  rmsnorm(h_final_.data(), w_->head().final_norm, kD, eps, xnorm_head_.data());
  r51_rotate_f16(xnorm_head_.data(), w_->head().sg, w_->head().Q, kD, 256,
                 xrot_head_h_.data());

  if (logits_out) {
    if (vk_ && vk_->ok()) {
      for (uint32_t i = 0; i < kD; ++i) xrot_head_[i] = static_cast<float>(xrot_head_h_[i]);
      if (!vk_->lm_head_raw(*w_, xrot_head_.data(), err)) return false;
      const float* raw = vk_->out_floats();
      const uint32_t* fwd = w_->head_fwd_perm();
      const float cap = cfg.final_logit_softcap;
      for (uint32_t p = 0; p < 98304; ++p) {
        logits_out[fwd[p]] = cap * std::tanh(raw[p] / cap);
      }
      // Tier 3 is split into 4 slices of 101696 partial sums.
      const float* t3part = raw + 98304;
      for (uint32_t p = 0; p < cfg.head_nt; ++p) {
        const float v = t3part[p] + t3part[cfg.head_nt + p] + t3part[2 * cfg.head_nt + p] +
                        t3part[3 * cfg.head_nt + p];
        logits_out[fwd[98304 + p]] = cap * std::tanh(v / cap);
      }
      const fp16_t* t0w = w_->head().t0_w;
      for (uint32_t r = 0; r < cfg.head_n0; ++r) {
        const fp16_t* row = t0w + static_cast<size_t>(r) * kD;
        float acc = 0.0f;
        for (uint32_t i = 0; i < kD; ++i) {
          acc += static_cast<float>(row[i]) * round_f16(xnorm_head_[i]);
        }
        logits_out[fwd[200000 + r]] = cap * std::tanh(acc / cap);
      }
    } else {
      lm_head_logits(*w_, xnorm_head_.data(), xrot_head_h_.data(), logits_out, pool_.get());
    }
  }
  ++pos_;
  return true;
}

}  // namespace n2
