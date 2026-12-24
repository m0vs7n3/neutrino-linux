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

int main() {
  test_fwht();
  test_rmsnorm();
  test_block_res();
  test_nf4();
  test_hyb_codes();
  if (fails) {
    std::printf("%d TEST(S) FAILED\n", fails);
    return 1;
  }
  std::printf("all synthetic kernel tests passed\n");
  return 0;
}
