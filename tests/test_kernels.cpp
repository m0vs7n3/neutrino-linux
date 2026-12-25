// Unit tests for CPU kernels. Synthetic tests are NOT a substitute for the
// end-to-end real-weight checks in the Python frontend; they catch layout and
// dequantisation regressions quickly.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fv51_weights.hpp"
#include "kernels_cpu.hpp"

using namespace n2;

static int fails = 0;
#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
      std::printf(__VA_ARGS__);                                 \
      std::printf("\n");                                        \
      ++fails;                                                  \
    }                                                           \
  } while (0)

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

static void test_fwht() {
  std::vector<float> x = {1, 2, 3, 4};
  fwht_inplace(x.data(), 4);
  std::vector<float> r = {10, -2, -4, 0};
  CHECK(max_abs_diff(x, r) < 1e-6f, "fwht4");
  for (int n : {8, 128, 256}) {
    std::vector<float> a(n);
    for (int i = 0; i < n; ++i) a[i] = std::sin(0.37f * i + 0.1f);
    std::vector<float> b = a;
    fwht_inplace(b.data(), n);
    // FWHT is its own inverse up to factor n.
    fwht_inplace(b.data(), n);
    for (int i = 0; i < n; ++i) b[i] /= n;
    CHECK(max_abs_diff(a, b) < 1e-4f, "fwht%d involution", n);
  }
  std::printf("fwht: ok\n");
}

static void test_rmsnorm() {
  std::vector<float> x = {1, -2, 3, -4};
  std::vector<float> w = {0.5f, 1.0f, 2.0f, -1.0f};
  std::vector<float> o(4);
  rmsnorm(x.data(), w.data(), 4, 1e-6f, o.data());
  float ms = (1 + 4 + 9 + 16) / 4.0f;
  float inv = 1.0f / std::sqrt(ms + 1e-6f);
  for (int i = 0; i < 4; ++i) CHECK(std::fabs(o[i] - x[i] * inv * w[i]) < 1e-6f, "rms %d", i);
  std::printf("rmsnorm: ok\n");
}

static void test_block_res() {
  const uint32_t D = 8;
  std::vector<float> bs = {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0};
  std::vector<float> partial = {0, 0, 1, 0, 0, 0, 0, 0};
  std::vector<float> q = {50, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> out(D + 2 * D);
  block_attn_res(bs.data(), 2, partial.data(), q.data(), 1, D, 1e-6f, out.data());
  // block 0 aligns with q -> probability ~1, output is normalized block 0.
  float norm0 = std::sqrt(1.0f / D);
  CHECK(std::fabs(out[0] - std::sqrt((float)D)) < 1e-3f, "block_res out0=%f", out[0]);
  CHECK(std::fabs(out[1]) < 1e-4f, "block_res out1");
  // n_blocks == 0: copies normalized partial to all n_q slots.
  std::vector<float> out2(2 * D);
  block_attn_res(nullptr, 0, partial.data(), q.data(), 2, D, 1e-6f, out2.data());
  CHECK(std::fabs(out2[2] - std::sqrt((float)D)) < 1e-3f, "block_res single");
  CHECK(std::fabs(out2[D + 2] - std::sqrt((float)D)) < 1e-3f, "block_res single q1");
  (void)norm0;
  std::printf("block_attn_res: ok\n");
}

static std::vector<float> ref_nf4(const uint8_t* pay, const fp16_t* sc, const std::vector<float>& x,
                                  uint32_t out_dim, uint32_t in_dim) {
  uint32_t ng = in_dim / 128;
  std::vector<float> out(out_dim, 0.0f);
  for (uint32_t row = 0; row < out_dim; ++row) {
    uint32_t rb = row / 32, r = row % 32;
    float total = 0.0f;
    for (uint32_t g = 0; g < ng; ++g) {
      uint32_t tile = rb * ng + g;
      const uint8_t* tp = pay + (size_t)tile * 2048;
      float acc = 0.0f;
      for (uint32_t c = 0; c < 4; ++c) {
        const uint8_t* bp = tp + c * 512 + r * 16;
        for (int k = 0; k < 16; ++k) {
          uint8_t byte = bp[k];
          acc += kNF4_H_F32[byte & 15] * x[g * 128 + c * 32 + k * 2];
          acc += kNF4_H_F32[byte >> 4] * x[g * 128 + c * 32 + k * 2 + 1];
        }
      }
      total += acc * (float)sc[tile * 32 + r];
    }
    out[row] = total;
  }
  return out;
}

static void test_nf4() {
  const uint32_t out_dim = 64, in_dim = 256, ng = in_dim / 128;
  std::mt19937 rng(123);
  std::vector<uint8_t> pay((out_dim / 32) * ng * 2048);
  for (auto& b : pay) b = rng() & 0xff;
  std::vector<fp16_t> sc((out_dim / 32) * ng * 32);
  for (auto& s : sc) s = (fp16_t)(0.01f + (rng() % 100) * 0.001f);
  std::vector<float> x(in_dim);
  for (auto& v : x) v = ((int)(rng() % 2001) - 1000) * 0.001f;
  std::vector<float> got(out_dim), ref = ref_nf4(pay.data(), sc.data(), x, out_dim, in_dim);
  matvec_nf4_g128_rows(pay.data(), sc.data(), x.data(), 0, out_dim, in_dim, got.data());
  CHECK(max_abs_diff(got, ref) < 1e-3f, "nf4 maxdiff %g", max_abs_diff(got, ref));
  std::printf("nf4: ok (maxdiff %.2e)\n", max_abs_diff(got, ref));
}

static std::vector<float> ref_nf5(const uint8_t* pay, const fp16_t* sc, const std::vector<float>& x,
                                  uint32_t out_dim, uint32_t in_dim) {
  uint32_t ng = in_dim / 64;
  std::vector<float> out(out_dim, 0.0f);
  for (uint32_t row = 0; row < out_dim; ++row) {
    uint32_t rb = row / 32, r = row % 32;
    float total = 0.0f;
    for (uint32_t g = 0; g < ng; ++g) {
      uint32_t tile = rb * ng + g;
      const uint8_t* tp = pay + (size_t)tile * 1280;
      float acc = 0.0f;
      for (uint32_t c = 0; c < 2; ++c) {
        const uint8_t* lo = tp + c * 512 + r * 16;
        uint32_t hw;
        std::memcpy(&hw, tp + 1024 + r * 8 + c * 4, 4);
        for (uint32_t w = 0; w < 4; ++w) {
          uint32_t v;
          std::memcpy(&v, lo + w * 4, 4);
          uint32_t hbyte = (hw >> (w * 8)) & 0xff;
          for (uint32_t j = 0; j < 8; ++j) {
            uint32_t code = ((v >> (4 * j)) & 15u) | (((hbyte >> j) & 1u) << 4);
            acc += kNF5_H_F32[code] * x[g * 64 + c * 32 + w * 8 + j];
          }
        }
      }
      total += acc * (float)sc[tile * 32 + r];
    }
    out[row] = total;
  }
  return out;
}

static void test_nf5() {
  const uint32_t out_dim = 64, in_dim = 128, ng = in_dim / 64;
  std::mt19937 rng(456);
  std::vector<uint8_t> pay((out_dim / 32) * ng * 1280);
  for (auto& b : pay) b = rng() & 0xff;
  std::vector<fp16_t> sc((out_dim / 32) * ng * 32);
  for (auto& s : sc) s = (fp16_t)(0.01f + (rng() % 100) * 0.001f);
  std::vector<float> x(in_dim);
  for (auto& v : x) v = ((int)(rng() % 2001) - 1000) * 0.001f;
  std::vector<float> got(out_dim), ref = ref_nf5(pay.data(), sc.data(), x, out_dim, in_dim);
  matvec_nf5_g64_rows(pay.data(), sc.data(), x.data(), 0, out_dim, in_dim, got.data());
  CHECK(max_abs_diff(got, ref) < 1e-3f, "nf5 maxdiff %g", max_abs_diff(got, ref));
  std::printf("nf5: ok (maxdiff %.2e)\n", max_abs_diff(got, ref));
}

static std::vector<float> ref_nf3(const uint8_t* pay, const fp16_t* sc, const std::vector<float>& x,
                                  uint32_t out_dim, uint32_t in_dim) {
  uint32_t ng = in_dim / 128;
  std::vector<float> out(out_dim, 0.0f);
  for (uint32_t row = 0; row < out_dim; ++row) {
    uint32_t rb = row / 32, r = row % 32;
    float total = 0.0f;
    for (uint32_t g = 0; g < ng; ++g) {
      uint32_t tile = rb * ng + g;
      const uint8_t* tp = pay + (size_t)tile * 1536;
      uint32_t lo[8], hi[4];
      for (uint32_t w = 0; w < 4; ++w) {
        std::memcpy(&lo[w], tp + r * 16 + w * 4, 4);
        std::memcpy(&lo[4 + w], tp + 512 + r * 16 + w * 4, 4);
        std::memcpy(&hi[w], tp + 1024 + r * 16 + w * 4, 4);
      }
      float acc = 0.0f;
      for (uint32_t w = 0; w < 8; ++w) {
        uint32_t hw = (hi[w >> 1] >> ((w & 1) * 16)) & 0xffffu;
        for (uint32_t n = 0; n < 8; ++n) {
          uint32_t nib = (lo[w] >> (4 * n)) & 15u;
          uint32_t h2 = (hw >> (2 * n)) & 3u;
          uint32_t ce = (nib & 3u) | ((h2 & 1u) << 2);
          uint32_t co = ((nib >> 2) & 3u) | (((h2 >> 1) & 1u) << 2);
          acc += kNF3_H_F32[ce] * x[g * 128 + w * 16 + 2 * n];
          acc += kNF3_H_F32[co] * x[g * 128 + w * 16 + 2 * n + 1];
        }
      }
      total += acc * (float)sc[tile * 32 + r];
    }
    out[row] = total;
  }
  return out;
}

static void test_nf3() {
  const uint32_t out_dim = 64, in_dim = 256, ng = in_dim / 128;
  std::mt19937 rng(789);
  std::vector<uint8_t> pay((out_dim / 32) * ng * 1536);
  for (auto& b : pay) b = rng() & 0xff;
  std::vector<fp16_t> sc((out_dim / 32) * ng * 32);
  for (auto& s : sc) s = (fp16_t)(0.01f + (rng() % 100) * 0.001f);
  std::vector<float> x(in_dim);
  for (auto& v : x) v = ((int)(rng() % 2001) - 1000) * 0.001f;
  std::vector<float> got(out_dim), ref = ref_nf3(pay.data(), sc.data(), x, out_dim, in_dim);
  matvec_nf3_g128_rows(pay.data(), sc.data(), x.data(), 0, out_dim, in_dim, got.data());
  CHECK(max_abs_diff(got, ref) < 1e-3f, "nf3 maxdiff %g", max_abs_diff(got, ref));
  std::printf("nf3: ok (maxdiff %.2e)\n", max_abs_diff(got, ref));
}

static void test_hyb_codes() {
  // r=4 tile: pack known 4-bit ring codes and verify generated windows.
  // Build a synthetic one-row-per-iteration bitstream with a simple pattern.
  const uint32_t r = 4;
  std::vector<uint8_t> tile(576 * r, 0);
  // For row 0, each iteration has 8 bytes at offset it*256 + row*8. Put increasing bytes.
  for (uint32_t it = 0; it < 9; ++it) {
    for (uint32_t k = 0; k < 8; ++k) tile[it * 256 + 0 + k] = (uint8_t)(it * 8 + k + 1);
  }
  uint16_t codes[144];
  hyb_tile_row_codes(tile.data(), r, 0, codes);
  // Verify each window by extracting directly from the 72-byte cyclic stream.
  uint8_t stream[72];
  for (uint32_t it = 0; it < 9; ++it) {
    // The IR consumes each little-endian uint32 word MSB-first.
    for (uint32_t q = 0; q < 2; ++q) {
      uint32_t v;
      std::memcpy(&v, tile.data() + it * 256 + q * 4, 4);
      stream[it * 8 + q * 4 + 0] = (uint8_t)(v >> 24);
      stream[it * 8 + q * 4 + 1] = (uint8_t)(v >> 16);
      stream[it * 8 + q * 4 + 2] = (uint8_t)(v >> 8);
      stream[it * 8 + q * 4 + 3] = (uint8_t)(v);
    }
  }
  const int total_bits = 144 * 4;
  for (int t = 0; t < 144; ++t) {
    int start = (total_bits - (16 - 4) + t * 4) % total_bits;
    uint32_t v = 0;
    for (int i = 0; i < 16; ++i) {
      int bp = (start + i) % total_bits;
      v = (v << 1) | ((stream[bp >> 3] >> (7 - (bp & 7))) & 1u);
    }
    CHECK(codes[t] == v, "hyb code t=%d got=%04x want=%04x", t, codes[t], v);
  }
  std::printf("hyb codes r4: %s\n", fails ? "bad" : "ok");
}

static void test_kv_ring_and_logscale() {
  // Reference local KV ring: capacity 1152 (sliding_window_size + 128), slot = pos % 1152.
  CHECK(local_kv_slot(0) == 0, "ring pos0");
  CHECK(local_kv_slot(1151) == 1151, "ring pos1151");
  CHECK(local_kv_slot(1152) == 0, "ring pos1152 wrap");
  CHECK(local_kv_slot(1153) == 1, "ring pos1153");
  CHECK(local_kv_slot(2 * 1152 + 37) == 37, "ring second wrap");
  // The attention window is still 1024: at pos 1151..1153 the oldest visible
  // token is pos+1-1024 = 128..130, whose slot equals (pos - dist) % 1152.
  for (uint32_t pos : {1151u, 1152u, 1153u, 5000u}) {
    const uint32_t start = pos + 1u - 1024u;
    CHECK(start > 0, "window start");
    uint32_t seen = 0;
    bool slots[1152] = {false};
    for (uint32_t t = start; t <= pos; ++t) {
      const uint32_t s = local_kv_slot(t);
      // Every visible token maps to a distinct ring slot.
      CHECK(!slots[s], "ring slot collision pos=%u t=%u slot=%u", pos, t, s);
      slots[s] = true;
      ++seen;
    }
    CHECK(seen == 1024, "window length pos=%u got=%u", pos, seen);
  }
  // Global log scaling: 1.0 through pos = 8191 (n = 8192), then alpha*ln(n/8192).
  const float floor_n = 8192.0f, alpha = 0.1f;
  CHECK(global_log_scale(0, floor_n, alpha) == 1.0f, "logscale pos0");
  CHECK(global_log_scale(8190, floor_n, alpha) == 1.0f, "logscale pos8190");
  CHECK(global_log_scale(8191, floor_n, alpha) == 1.0f, "logscale n=8192 boundary");
  const float s8192 = global_log_scale(8192, floor_n, alpha);
  const float s8193 = global_log_scale(8193, floor_n, alpha);
  CHECK(std::fabs(s8192 - (1.0f + 0.1f * std::log(8193.0f / 8192.0f))) < 1e-7f, "logscale n=8193");
  CHECK(std::fabs(s8193 - (1.0f + 0.1f * std::log(8194.0f / 8192.0f))) < 1e-7f, "logscale n=8194");
  CHECK(s8192 > 1.0f && s8193 > s8192, "logscale monotonic");
  std::printf("kv ring + log scale: ok\n");
}

int main() {
  test_fwht();
  test_rmsnorm();
  test_block_res();
  test_nf4();
  test_nf5();
  test_nf3();
  test_hyb_codes();
  test_kv_ring_and_logscale();
  if (fails) {
    std::printf("%d TEST(S) FAILED\n", fails);
    return 1;
  }
  std::printf("all synthetic kernel tests passed\n");
  return 0;
}
