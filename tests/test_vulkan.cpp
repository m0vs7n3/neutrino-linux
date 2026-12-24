// Verifies Vulkan matvec kernels against the CPU reference on real weights.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fv51_weights.hpp"
#include "kernels_cpu.hpp"
#include "vulkan_backend.hpp"

using namespace n2;

static float maxdiff(const float* a, const float* b, size_t n, size_t* arg = nullptr) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float d = std::fabs(a[i] - b[i]);
    if (d > m) { m = d; if (arg) *arg = i; }
  }
  return m;
}
static double cos_sim(const float* a, const float* b, size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int main(int argc, char** argv) {
  std::string wpath = argc > 1 ? argv[1] : "/home/johann/Projects/neutrino-linux/models/neutrino-2-mac.weights";
  FV51Weights w;
  std::string err;
  if (!w.load(wpath, err)) { std::printf("load failed: %s\n", err.c_str()); return 1; }
  std::printf("weights loaded\n");
  VulkanBackend vk;
  auto t0 = std::chrono::steady_clock::now();
  if (!vk.init(w, err)) { std::printf("vulkan init failed: %s\n", err.c_str()); return 1; }
  auto t1 = std::chrono::steady_clock::now();
  std::printf("vulkan init: %s (%.2f s)\n", vk.info().c_str(), std::chrono::duration<double>(t1 - t0).count());

  std::mt19937 rng(42);
  auto randf = [&](size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) x = ((int)(rng() % 2001) - 1000) * 0.001f;
    return v;
  };
  // Use fp16-rounded x to match engine contract (x_rot values).
  auto round16 = [](float x) { return (float)(fp16_t)x; };

  // --- Attention projections (loop layer 6 has EoRA weights and NF5 k/v) ---
  for (uint32_t phys : {0u, 6u, 11u, 23u}) {
    const LayerWeights& lw = w.layer(phys);
    std::vector<float> xall = randf(3 * 2304);
    for (auto& x : xall) x = round16(x);
    std::vector<float> q(3072), og(3072), rel(384), k(1024), v(1024);
    auto a0 = std::chrono::steady_clock::now();
    if (!vk.attn_projections(lw, xall.data(), 3, 1, 2, q.data(), og.data(), rel.data(), k.data(), v.data(), err)) {
      std::printf("attn_projections failed: %s\n", err.c_str()); return 1;
    }
    auto a1 = std::chrono::steady_clock::now();
    std::vector<float> qc(3072), ogc(3072), relc(384), kc(1024), vc(1024);
    auto c0 = std::chrono::steady_clock::now();
    matvec_nf4_g128_rows(lw.q_pay, lw.q_sc, xall.data(), 0, 3072, 2304, qc.data());
    matvec_nf4_g128_rows(lw.og_pay, lw.og_sc, xall.data(), 0, 3072, 2304, ogc.data());
    matvec_nf4_g128_rows(lw.rel_pay, lw.rel_sc, xall.data(), 0, 384, 2304, relc.data());
    if (lw.kv_is_nf5) {
      matvec_nf5_g64_rows(lw.k_pay, lw.k_sc, xall.data() + 2304, 0, 1024, 2304, kc.data());
      matvec_nf5_g64_rows(lw.v_pay, lw.v_sc, xall.data() + 4608, 0, 1024, 2304, vc.data());
    } else {
      matvec_nf4_g128_rows(lw.k_pay, lw.k_sc, xall.data() + 2304, 0, 1024, 2304, kc.data());
      matvec_nf4_g128_rows(lw.v_pay, lw.v_sc, xall.data() + 4608, 0, 1024, 2304, vc.data());
    }
    auto c1 = std::chrono::steady_clock::now();
    double gpu_ms = std::chrono::duration<double>(a1 - a0).count() * 1e3;
    double cpu_ms = std::chrono::duration<double>(c1 - c0).count() * 1e3;
    std::printf("L%02u attn: q %.2e og %.2e rel %.2e k %.2e v %.2e | cos q %.6f | gpu %.2f ms cpu %.1f ms\n",
                phys, maxdiff(q.data(), qc.data(), q.size()), maxdiff(og.data(), ogc.data(), og.size()),
                maxdiff(rel.data(), relc.data(), rel.size()), maxdiff(k.data(), kc.data(), k.size()),
                maxdiff(v.data(), vc.data(), v.size()), cos_sim(q.data(), qc.data(), q.size()), gpu_ms, cpu_ms);
  }

  // --- O projection ---
  {
    const LayerWeights& lw = w.layer(6);
    auto x = randf(3072); for (auto& a : x) a = round16(a);
    std::vector<float> o(2304), oc(2304);
    if (!vk.oproj(lw, x.data(), o.data(), err)) { std::printf("oproj failed: %s\n", err.c_str()); return 1; }
    matvec_nf4_g128_rows(lw.o_pay, lw.o_sc, x.data(), 0, 2304, 3072, oc.data());
    std::printf("L06 oproj: maxdiff %.2e cos %.6f\n", maxdiff(o.data(), oc.data(), 2304), cos_sim(o.data(), oc.data(), 2304));
  }

  // --- MoE GU + DN for 8 experts of layer 6 (mixed r) ---
  {
    const LayerWeights& lw = w.layer(6);
    auto x = randf(2304); for (auto& a : x) a = round16(a);
    auto dnrot = randf(8 * 1152); for (auto& a : dnrot) a = round16(a);
    uint32_t experts[8] = {0, 7, 33, 64, 70, 99, 120, 127};
    uint32_t rgu[8], rgd[8], ogu[8], odn[8];
    for (int i = 0; i < 8; ++i) {
      const uint32_t* meta = lw.moe_meta + experts[i] * 4;
      rgu[i] = meta[0]; rgd[i] = meta[1]; ogu[i] = meta[2]; odn[i] = meta[3];
    }
    auto g0 = std::chrono::steady_clock::now();
    if (!vk.moe_gu(lw, x.data(), experts, rgu, ogu, err)) { std::printf("moe_gu failed: %s\n", err.c_str()); return 1; }
    auto g1 = std::chrono::steady_clock::now();
    const float* gu_raw = vk.out_floats();
    std::vector<float> gu_gpu(8 * 2304, 0.0f);
    for (int i = 0; i < 8; ++i)
      for (int r = 0; r < 2304; ++r)
        gu_gpu[i * 2304 + r] = gu_raw[(i * 4 + 0) * 2304 + r] + gu_raw[(i * 4 + 1) * 2304 + r] +
                               gu_raw[(i * 4 + 2) * 2304 + r] + gu_raw[(i * 4 + 3) * 2304 + r];
    float worst_gu = 0.0f, worst_cos = 1.0f;
    std::vector<float> cpu_gu(8 * 2304);
    auto cg0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 8; ++i) {
      matvec_hyb_rows(lw.moe_gu_pay + ogu[i], lw.moe_gu_al + (size_t)experts[i] * 2304, w.hyb_lut32_f32(),
                      rgu[i], 0, 2304, 2304, x.data(), cpu_gu.data() + i * 2304);
      float d_i = maxdiff(gu_gpu.data() + i * 2304, cpu_gu.data() + i * 2304, 2304);
      float c_i = (float)cos_sim(gu_gpu.data() + i * 2304, cpu_gu.data() + i * 2304, 2304);
      std::printf("  gu[%d] e=%u r=%u maxdiff=%.3e cos=%.4f gpu0=%.4f cpu0=%.4f\n", i, experts[i], rgu[i], d_i, c_i, gu_gpu[i*2304], cpu_gu[i*2304]);
      worst_gu = std::max(worst_gu, d_i);
      worst_cos = std::min(worst_cos, c_i);
    }
    auto cg1 = std::chrono::steady_clock::now();
    auto d0 = std::chrono::steady_clock::now();
    if (!vk.moe_dn(lw, dnrot.data(), experts, rgd, odn, err)) { std::printf("moe_dn failed: %s\n", err.c_str()); return 1; }
    auto d1 = std::chrono::steady_clock::now();
    const float* dn_raw = vk.out_floats();
    std::vector<float> dn_gpu(8 * 2304, 0.0f);
    for (int i = 0; i < 8; ++i)
      for (int r = 0; r < 2304; ++r)
        dn_gpu[i * 2304 + r] = dn_raw[(i * 2 + 0) * 2304 + r] + dn_raw[(i * 2 + 1) * 2304 + r];
    float worst_dn = 0.0f, worst_dcos = 1.0f;
    std::vector<float> cpu_dn(8 * 2304);
    auto cd0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 8; ++i) {
      matvec_hyb_rows(lw.moe_dn_pay + odn[i], lw.moe_dn_al + (size_t)experts[i] * 2304, w.hyb_lut32_f32(),
                      rgd[i], 0, 2304, 1152, dnrot.data() + i * 1152, cpu_dn.data() + i * 2304);
      worst_dn = std::max(worst_dn, maxdiff(dn_gpu.data() + i * 2304, cpu_dn.data() + i * 2304, 2304));
      worst_dcos = std::min(worst_dcos, (float)cos_sim(dn_gpu.data() + i * 2304, cpu_dn.data() + i * 2304, 2304));
    }
    auto cd1 = std::chrono::steady_clock::now();
    std::printf("L06 moe gu: maxdiff %.2e mincos %.6f | gpu %.2f ms cpu(1t) %.1f ms\n",
                worst_gu, worst_cos, std::chrono::duration<double>(g1 - g0).count() * 1e3,
                std::chrono::duration<double>(cg1 - cg0).count() * 1e3);
    std::printf("L06 moe dn: maxdiff %.2e mincos %.6f | gpu %.2f ms cpu(1t) %.1f ms\n",
                worst_dn, worst_dcos, std::chrono::duration<double>(d1 - d0).count() * 1e3,
                std::chrono::duration<double>(cd1 - cd0).count() * 1e3);
  }

  // --- LM head t1/t2/t3 ---
  {
    auto xr = randf(2304); for (auto& a : xr) a = round16(a);
    auto h0 = std::chrono::steady_clock::now();
    if (!vk.lm_head_raw(w, xr.data(), err)) { std::printf("lm_head_raw failed: %s\n", err.c_str()); return 1; }
    auto h1 = std::chrono::steady_clock::now();
    const float* gpu_raw = vk.out_floats();
    std::vector<float> gpu(200000, 0.0f);
    for (int p = 0; p < 98304; ++p) gpu[p] = gpu_raw[p];
    for (int p = 0; p < 101696; ++p)
      gpu[98304 + p] = gpu_raw[98304 + p] + gpu_raw[98304 + 101696 + p] + gpu_raw[98304 + 2 * 101696 + p] + gpu_raw[98304 + 3 * 101696 + p];
    const HeadWeights& h = w.head();
    std::vector<float> c1(32768), c2(65536), c3(101696);
    auto ch0 = std::chrono::steady_clock::now();
    matvec_nf4_g128_rows(h.t1_pay, h.t1_sc, xr.data(), 0, 32768, 2304, c1.data());
    matvec_nf3_g128_rows(h.t2_pay, h.t2_sc, xr.data(), 0, 65536, 2304, c2.data());
    matvec_hyb_rows(h.t3_pay, h.t3_al, w.hyb_lut128k_f32(), 8, 0, 101696, 2304, xr.data(), c3.data());
    auto ch1 = std::chrono::steady_clock::now();
    float d1 = maxdiff(gpu.data(), c1.data(), 32768);
    float d2 = maxdiff(gpu.data() + 32768, c2.data(), 65536);
    float d3 = maxdiff(gpu.data() + 98304, c3.data(), 101696);
    std::printf("head t1 %.2e t2 %.2e t3 %.2e | cos t1 %.6f t2 %.6f t3 %.6f | gpu %.2f ms cpu(1t) %.1f ms\n",
                d1, d2, d3, cos_sim(gpu.data(), c1.data(), 32768), cos_sim(gpu.data() + 32768, c2.data(), 65536),
                cos_sim(gpu.data() + 98304, c3.data(), 101696),
                std::chrono::duration<double>(h1 - h0).count() * 1e3,
                std::chrono::duration<double>(ch1 - ch0).count() * 1e3);
  }
  return 0;
}
