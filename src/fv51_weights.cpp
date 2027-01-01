#include "fv51_weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>
#include <unordered_map>
#include <variant>

namespace n2 {

const float kNF4_F32[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
    0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
    1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

const float kNF4_H_F32[16] = {
    float(fp16_t(-2.73242f)), float(fp16_t(-2.06836f)), float(fp16_t(-1.61816f)),
    float(fp16_t(-1.25586f)), float(fp16_t(-0.942382f)), float(fp16_t(-0.656738f)),
    float(fp16_t(-0.387939f)), float(fp16_t(-0.128418f)), float(fp16_t(0.128418f)),
    float(fp16_t(0.387939f)), float(fp16_t(0.656738f)), float(fp16_t(0.942382f)),
    float(fp16_t(1.25586f)), float(fp16_t(1.61816f)), float(fp16_t(2.06836f)),
    float(fp16_t(2.73242f)),
};

const float kNF3_F32[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f,
    0.2450942f,  0.7560053f,  1.3439093f,  2.1519456f,
};

const float kNF3_H_F32[8] = {
    float(fp16_t(-2.15234f)), float(fp16_t(-1.34375f)), float(fp16_t(-0.755859f)),
    float(fp16_t(-0.245117f)), float(fp16_t(0.245117f)), float(fp16_t(0.755859f)),
    float(fp16_t(1.34375f)), float(fp16_t(2.15234f)),
};

const float kNF5_H_F32[32] = {
    float(fp16_t(-3.26172f)), float(fp16_t(-2.69141f)), float(fp16_t(-2.31836f)),
    float(fp16_t(-2.02930f)), float(fp16_t(-1.78809f)), float(fp16_t(-1.57715f)),
    float(fp16_t(-1.38770f)), float(fp16_t(-1.21289f)), float(fp16_t(-1.04980f)),
    float(fp16_t(-0.895507f)), float(fp16_t(-0.748046f)), float(fp16_t(-0.605469f)),
    float(fp16_t(-0.467285f)), float(fp16_t(-0.331787f)), float(fp16_t(-0.198364f)),
    float(fp16_t(-0.065979f)), float(fp16_t(0.065979f)), float(fp16_t(0.198364f)),
    float(fp16_t(0.331787f)), float(fp16_t(0.467285f)), float(fp16_t(0.605469f)),
    float(fp16_t(0.748046f)), float(fp16_t(0.895507f)), float(fp16_t(1.04980f)),
    float(fp16_t(1.21289f)), float(fp16_t(1.38770f)), float(fp16_t(1.57715f)),
    float(fp16_t(1.78809f)), float(fp16_t(2.02930f)), float(fp16_t(2.31836f)),
    float(fp16_t(2.69141f)), float(fp16_t(3.26172f)),
};

namespace {

// Minimal self-contained JSON parser for the FV51MAC1 manifest.
struct JVal {
  using Arr = std::vector<JVal>;
  using Obj = std::map<std::string, JVal>;
  std::variant<std::nullptr_t, bool, double, std::string, Arr, Obj> v = nullptr;

  bool is_obj() const { return std::holds_alternative<Obj>(v); }
  bool is_arr() const { return std::holds_alternative<Arr>(v); }
  bool is_num() const { return std::holds_alternative<double>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }
  const Obj& as_obj() const { return std::get<Obj>(v); }
  const Arr& as_arr() const { return std::get<Arr>(v); }
  double as_num() const { return std::get<double>(v); }
  // Manifest integers must be finite, integral and exactly representable.
  bool to_u64(uint64_t& out) const {
    if (!is_num()) return false;
    const double d = as_num();
    if (!std::isfinite(d) || d < 0.0 || d > 9007199254740991.0 || std::floor(d) != d)
      return false;
    out = static_cast<uint64_t>(d);
    return true;
  }
  bool to_i64(int64_t& out) const {
    if (!is_num()) return false;
    const double d = as_num();
    if (!std::isfinite(d) || d < -9007199254740991.0 || d > 9007199254740991.0 ||
        std::floor(d) != d)
      return false;
    out = static_cast<int64_t>(d);
    return true;
  }
  bool to_u32(uint32_t& out) const {
    uint64_t v = 0;
    if (!to_u64(v) || v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
  }
  bool to_finite_double(double& out) const {
    if (!is_num()) return false;
    const double d = as_num();
    if (!std::isfinite(d)) return false;
    out = d;
    return true;
  }
  const std::string& as_str() const { return std::get<std::string>(v); }
  const JVal* get(const std::string& k) const {
    if (!is_obj()) return nullptr;
    auto& o = as_obj();
    auto it = o.find(k);
    return it == o.end() ? nullptr : &it->second;
  }
};

// Size in bytes of every tensor except the MoE payloads, whose size depends on the expert ranks.
uint64_t expected_bytes(std::string_view name, const ModelConfig& cfg) {
  static const std::unordered_map<std::string_view, uint64_t> kFixed = {
      {"embed.tier_of_tok", 200058}, {"embed.row_of_tok", 800232}, {"embed.q4_q", 18874368},
      {"embed.q4_sc", 589824}, {"embed.q3_q", 28311552}, {"embed.q3_sc", 1179648},
      {"embed.tail_p", 76027392}, {"embed.tail_al", 301696}, {"embed.t0_w", 534528},
      {"embed.sg", 9216}, {"embed.Q", 324}, {"side.embed_tokens.embed_norm.weight", 9216},
      {"head.t1_pay", 37748736}, {"head.t1_sc", 1179648}, {"head.t2_pay", 56623104},
      {"head.t2_sc", 2359296}, {"head.t3_pay", 58576896}, {"head.t3_al", 203392},
      {"head.t0_w", 267264}, {"head.inv_perm", 800232}, {"head.sg", 9216}, {"head.Q", 324},
      {"side.final_input.query", 9216}, {"side.norm.weight", 9216}, {"side.message_input.query", 442368},
      {"router_bias", 12288}, {"exp_cb128k", 131072}, {"vocab_cb128k", 131072}, {"vocab_lut_i8", 4096},
      // the rest without the layer prefix
      {"sg.attn_in", 9216}, {"Q.attn_in", 324}, {"sg.o_in", 12288}, {"Q.o_in", 36}, {"sg.gu", 9216},
      {"Q.gu", 324}, {"sg.dn", 4608}, {"Q.dn", 324}, {"attn.q.pay", 3538944}, {"attn.q.sc", 110592},
      {"attn.og.pay", 3538944}, {"attn.og.sc", 110592}, {"attn.o.pay", 3538944}, {"attn.o.sc", 110592},
      {"attn.rel.pay", 442368}, {"attn.rel.sc", 13824}, {"attn.q.eora_A", 196608}, {"attn.q.eora_B", 147456},
      {"attn.o.eora_A", 147456}, {"attn.o.eora_B", 196608}, {"moe.gu_al", 589824}, {"moe.dn_al", 589824},
      {"moe.meta", 2048}, {"mlp.gate.weight", 589824}, {"mlp_input.query", 9216},
      {"input_layernorm.weight", 9216}, {"q_input_layernorm.weight", 9216}, {"k_input_layernorm.weight", 9216},
      {"v_input_layernorm.weight", 9216}, {"post_attention_layernorm.weight", 9216},
      {"self_attn.k_proj.sconv.conv1d.weight", 16384}, {"self_attn.v_proj.sconv.conv1d.weight", 16384},
      {"self_attn.k_proj.sconv.static_weight", 16384}, {"self_attn.v_proj.sconv.static_weight", 16384},
      {"self_attn.k_proj.sconv.weight_proj.weight", 294912}, {"self_attn.v_proj.sconv.weight_proj.weight", 294912},
      {"self_attn.q_proj.norm.scale", 12288}, {"self_attn.relative_position_bias.norm.scale", 1536},
      {"self_attn.relative_position_bias.proj", 65536}, {"self_attn.sink_proj.weight", 221184},
      {"post_attention_convolution.conv1d.weight", 36864}, {"post_mlp_convolution.conv1d.weight", 36864},
  };
  if (auto it = kFixed.find(name); it != kFixed.end()) return it->second;
  unsigned layer = 0;
  int used = 0;
  const std::string full(name);
  if (std::sscanf(full.c_str(), "L%2u.%n", &layer, &used) < 1 || used == 0)
    if (std::sscanf(full.c_str(), "side.layers.%u.%n", &layer, &used) < 1 || used == 0) return 0;
  const std::string_view rest = name.substr(static_cast<size_t>(used));
  const bool loop = cfg.is_loop(layer);
  if (rest == "attn.k.pay" || rest == "attn.v.pay") return loop ? 1474560 : 1179648;
  if (rest == "attn.k.sc" || rest == "attn.v.sc") return loop ? 73728 : 36864;
  if (rest == "attention_input.query") return cfg.is_local(layer) ? 9216 : 27648;
  if (rest.ends_with("_message_gate.down_proj.weight")) return 589824;
  if (rest.ends_with("_message_gate.forget_gate_proj.weight")) return 294912;
  if (rest.ends_with("_message_gate.message_gate_proj.weight")) return 294912;
  auto it = kFixed.find(rest);
  return it == kFixed.end() ? 0 : it->second;
}

static bool ends_with_sv(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

// Every tensor in the FV51MAC1 container has a fixed dtype for its name.
static std::string_view expected_dtype(std::string_view name) {
  if (ends_with_sv(name, ".pay") || ends_with_sv(name, "_pay") || name == "embed.q3_q" || name == "embed.q4_q" ||
      name == "embed.tail_p" || name == "embed.tier_of_tok")
    return "|u1";
  if (name == "embed.row_of_tok" || name == "head.inv_perm" || ends_with_sv(name, "moe.meta"))
    return "<u4";
  if (name == "exp_lut_i8" || name == "vocab_lut_i8") return "|i1";
  if (ends_with_sv(name, ".sc") || ends_with_sv(name, "_sc") || ends_with_sv(name, "_al") ||
      name == "head.t0_w" ||
      ends_with_sv(name, ".eora_A") || ends_with_sv(name, ".eora_B") ||
      name == "exp_cb128k" || name == "vocab_cb128k" ||
      ends_with_sv(name, "mlp.gate.weight") ||
      ends_with_sv(name, "_message_gate.down_proj.weight") ||
      ends_with_sv(name, "_message_gate.forget_gate_proj.weight") ||
      ends_with_sv(name, "_message_gate.message_gate_proj.weight"))
    return "<f2";
  return "<f4";
}

static uint64_t dtype_size(std::string_view dt) {
  if (dt == "<f4" || dt == "<u4") return 4;
  if (dt == "<f2") return 2;
  if (dt == "|u1" || dt == "|i1") return 1;
  return 0;
}

class JsonParser {
 public:
  JsonParser(const char* s, size_t n) : s_(s), n_(n) {}
  bool parse(JVal& out, std::string& err) {
    skip_ws();
    if (!parse_val(out, err)) return false;
    skip_ws();
    if (p_ != n_) {
      err = "trailing characters after JSON value";
      return false;
    }
    return true;
  }

 private:
  const char* s_;
  size_t n_;
  size_t p_ = 0;
  int depth_ = 0;

  void skip_ws() {
    while (p_ < n_ && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
  }
  bool parse_val(JVal& out, std::string& err) {
    skip_ws();
    if (p_ >= n_) {
      err = "unexpected EOF";
      return false;
    }
    char c = s_[p_];
    if (c == '{' || c == '[') {
      if (depth_ == 32) {
        err = "nested too deeply";
        return false;
      }
      ++depth_;
      const bool ok = c == '{' ? parse_obj(out, err) : parse_arr(out, err);
      --depth_;
      return ok;
    }
    if (c == '"') {
      std::string str;
      if (!parse_str(str, err)) return false;
      out.v = std::move(str);
      return true;
    }
    if (c == 't' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) {
      p_ += 4;
      out.v = true;
      return true;
    }
    if (c == 'f' && p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) {
      p_ += 5;
      out.v = false;
      return true;
    }
    if (c == 'n' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "null", 4) == 0) {
      p_ += 4;
      out.v = nullptr;
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = p_;
      if (s_[p_] == '-') ++p_;
      if (p_ >= n_ || !std::isdigit(static_cast<unsigned char>(s_[p_]))) {
        err = "bad number";
        return false;
      }
      if (s_[p_] == '0') {
        ++p_;
      } else {
        while (p_ < n_ && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
      }
      if (p_ < n_ && s_[p_] == '.') {
        ++p_;
        if (p_ >= n_ || !std::isdigit(static_cast<unsigned char>(s_[p_]))) {
          err = "bad number";
          return false;
        }
        while (p_ < n_ && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
      }
      if (p_ < n_ && (s_[p_] == 'e' || s_[p_] == 'E')) {
        ++p_;
        if (p_ < n_ && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
        if (p_ >= n_ || !std::isdigit(static_cast<unsigned char>(s_[p_]))) {
          err = "bad number";
          return false;
        }
        while (p_ < n_ && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
      }
      const std::string num(s_ + start, p_ - start);
      errno = 0;
      char* end = nullptr;
      const double val = std::strtod(num.c_str(), &end);
      if (end != num.c_str() + num.size() || !std::isfinite(val)) {
        err = "non-finite or invalid number";
        return false;
      }
      out.v = val;
      return true;
    }
    err = std::string("unexpected char: ") + c;
    return false;
  }
  bool parse_str(std::string& out, std::string& err) {
    if (p_ >= n_ || s_[p_] != '"') {
      err = "expected '\"'";
      return false;
    }
    ++p_;
    out.clear();
    while (p_ < n_) {
      char c = s_[p_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (p_ >= n_) {
          err = "unterminated escape";
          return false;
        }
        char e = s_[p_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (p_ + 4 > n_) {
              err = "short \\u escape";
              return false;
            }
            out.push_back('?');
            p_ += 4;
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    err = "unterminated string";
    return false;
  }
  bool parse_arr(JVal& out, std::string& err) {
    ++p_;  // '['
    JVal::Arr arr;
    skip_ws();
    if (p_ < n_ && s_[p_] == ']') {
      ++p_;
      out.v = std::move(arr);
      return true;
    }
    while (true) {
      JVal item;
      if (!parse_val(item, err)) return false;
      arr.push_back(std::move(item));
      skip_ws();
      if (p_ >= n_) {
        err = "unterminated array";
        return false;
      }
      if (s_[p_] == ']') {
        ++p_;
        break;
      }
      if (s_[p_] != ',') {
        err = "expected ',' in array";
        return false;
      }
      ++p_;
    }
    out.v = std::move(arr);
    return true;
  }
  bool parse_obj(JVal& out, std::string& err) {
    ++p_;  // '{'
    JVal::Obj obj;
    skip_ws();
    if (p_ < n_ && s_[p_] == '}') {
      ++p_;
      out.v = std::move(obj);
      return true;
    }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_str(key, err)) return false;
      skip_ws();
      if (p_ >= n_ || s_[p_] != ':') {
        err = "expected ':' in object";
        return false;
      }
      ++p_;
      JVal val;
      if (!parse_val(val, err)) return false;
      obj.emplace(std::move(key), std::move(val));
      skip_ws();
      if (p_ >= n_) {
        err = "unterminated object";
        return false;
      }
      if (s_[p_] == '}') {
        ++p_;
        break;
      }
      if (s_[p_] != ',') {
        err = "expected ',' in object";
        return false;
      }
      ++p_;
    }
    out.v = std::move(obj);
    return true;
  }
};

}  // namespace

FV51Weights::~FV51Weights() {
  if (map_base_ && map_base_ != MAP_FAILED) {
    munmap(const_cast<uint8_t*>(map_base_), map_size_);
  }
  if (fd_ >= 0) close(fd_);
}

const TensorView* FV51Weights::find(const std::string& name) const {
  auto it = entries_.find(name);
  return it == entries_.end() ? nullptr : &it->second;
}

bool FV51Weights::load(const std::string& path, std::string& err) {
  fd_ = open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    err = "failed to open " + path;
    return false;
  }
  struct stat st {};
  if (fstat(fd_, &st) != 0) {
    err = "fstat failed";
    return false;
  }
  map_size_ = static_cast<size_t>(st.st_size);
  if (map_size_ < 16) {
    err = "file too small";
    return false;
  }
  void* p = mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (p == MAP_FAILED) {
    err = "mmap failed";
    return false;
  }
  map_base_ = static_cast<const uint8_t*>(p);

  if (std::memcmp(map_base_, "FV51MAC1", 8) != 0) {
    err = "invalid magic (expected FV51MAC1)";
    return false;
  }
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, map_base_ + 8, 8);
  if (hdr_len > map_size_ - 16) {
    err = "header exceeds file size";
    return false;
  }

  JVal root;
  std::string header(reinterpret_cast<const char*>(map_base_ + 16), hdr_len);
  JsonParser parser(header.c_str(), header.size());
  if (!parser.parse(root, err)) {
    err = "JSON parse error: " + err;
    return false;
  }

  // Parse config (strict finite integral values; malformed numbers fail closed).
  auto bad_num = [&](const char* what) -> bool {
    err = std::string("malformed manifest: invalid numeric value for ") + what;
    return false;
  };
  auto get_u32 = [&](const JVal* obj, const char* k, uint32_t& dst) -> bool {
    const JVal* v = obj->get(k);
    if (!v) return true;
    return v->to_u32(dst) ? true : bad_num(k);
  };
  auto get_f32 = [&](const JVal* obj, const char* k, float& dst) -> bool {
    const JVal* v = obj->get(k);
    if (!v) return true;
    double d = 0.0;
    if (!v->to_finite_double(d) || !std::isfinite(static_cast<float>(d))) return bad_num(k);
    dst = static_cast<float>(d);
    return true;
  };
  if (auto* config = root.get("config")) {
    if (!config->is_obj()) {
      err = "malformed manifest: config must be an object";
      return false;
    }
    if (!get_u32(config, "eos_token_id", cfg_.eos_token_id)) return false;
    if (auto* tc = config->get("text_config")) {
      if (!tc->is_obj()) {
        err = "malformed manifest: text_config must be an object";
        return false;
      }
      for (const auto& [k, dst] : std::initializer_list<std::pair<const char*, uint32_t*>>{
               {"hidden_size", &cfg_.hidden_size}, {"num_hidden_layers", &cfg_.num_hidden_layers},
               {"num_attention_heads", &cfg_.num_attention_heads},
               {"num_key_value_heads", &cfg_.num_key_value_heads}, {"head_dim", &cfg_.head_dim},
               {"d_rel", &cfg_.d_rel}, {"rel_extent", &cfg_.rel_extent},
               {"sliding_window_size", &cfg_.sliding_window_size},
               {"sconv_kernel_size", &cfg_.sconv_kernel_size},
               {"n_layers_per_attn_res_block", &cfg_.n_layers_per_attn_res_block},
               {"n_routed_experts", &cfg_.n_routed_experts},
               {"num_experts_per_tok", &cfg_.num_experts_per_tok},
               {"intermediate_size", &cfg_.intermediate_size},
               {"unpadded_vocab_size", &cfg_.unpadded_vocab_size}}) {
        if (!get_u32(tc, k, *dst)) return false;
      }
      for (const auto& [k, dst] : std::initializer_list<std::pair<const char*, float*>>{
               {"rms_norm_eps", &cfg_.rms_norm_eps},
               {"qk_l2_clip_threshold", &cfg_.qk_l2_clip},
               {"rel_l2_clip_threshold", &cfg_.rel_l2_clip},
               {"log_scaling_n_floor", &cfg_.log_scaling_n_floor},
               {"log_scaling_alpha", &cfg_.log_scaling_alpha},
               {"final_logit_softcapping", &cfg_.final_logit_softcap},
               {"mlp_gate_softcap", &cfg_.mlp_gate_softcap},
               {"mlp_up_softcap", &cfg_.mlp_up_softcap},
               {"route_scale", &cfg_.route_scale}}) {
        if (!get_f32(tc, k, *dst)) return false;
      }
      if (auto* lli = tc->get("local_layer_ids")) {
        if (!lli->is_arr()) {
          err = "malformed manifest: local_layer_ids must be an array";
          return false;
        }
        cfg_.local_layer_mask = 0;
        for (const auto& id : lli->as_arr()) {
          uint32_t lid = 0;
          if (!id.to_u32(lid)) return bad_num("local_layer_ids");
          if (lid < 32) cfg_.local_layer_mask |= (1u << lid);
        }
      }
      if (auto* lc = tc->get("loop_config")) {
        if (!lc->is_obj()) {
          err = "malformed manifest: loop_config must be an object";
          return false;
        }
        if (!get_u32(lc, "core_start", cfg_.core_start)) return false;
        if (!get_u32(lc, "core_end", cfg_.core_end)) return false;
        if (!get_u32(lc, "num_passes", cfg_.num_loop_passes)) return false;
        if (!get_u32(lc, "gate_rank", cfg_.gate_rank)) return false;
      }
    }
  }
  if (auto* hm = root.get("head_meta")) {
    if (!hm->is_obj()) {
      err = "malformed manifest: head_meta must be an object";
      return false;
    }
    if (!get_u32(hm, "n4", cfg_.head_n4)) return false;
    if (!get_u32(hm, "n3", cfg_.head_n3)) return false;
    if (!get_u32(hm, "nt", cfg_.head_nt)) return false;
    if (!get_u32(hm, "n0", cfg_.head_n0)) return false;
  }
  if (auto* em = root.get("embed_meta")) {
    if (!em->is_obj()) {
      err = "malformed manifest: embed_meta must be an object";
      return false;
    }
    if (!get_u32(em, "tail_r", cfg_.embed_tail_r)) return false;
  }
  // The kernels are written for exactly these numbers; others would read outside the tensors.
  using C = ModelConfig;
  for (auto f : {&C::hidden_size, &C::num_hidden_layers, &C::num_attention_heads, &C::num_key_value_heads,
                 &C::head_dim, &C::d_rel, &C::rel_extent, &C::sliding_window_size, &C::sconv_kernel_size,
                 &C::n_layers_per_attn_res_block, &C::n_routed_experts, &C::num_experts_per_tok,
                 &C::intermediate_size, &C::unpadded_vocab_size, &C::core_start, &C::core_end,
                 &C::num_loop_passes, &C::gate_rank, &C::head_n4, &C::head_n3, &C::head_nt, &C::head_n0,
                 &C::embed_tail_r}) {
    if (cfg_.*f != C{}.*f) {
      err = "this model shape is not supported";
      return false;
    }
  }
  if (cfg_.local_layer_mask != 0x7DF7DFu) {  // all layers except 5, 11, 17 and 23
    err = "unexpected local_layer_ids";
    return false;
  }

  // Parse entries
  auto* entries = root.get("entries");
  if (!entries || !entries->is_arr()) {
    err = "missing entries array in manifest";
    return false;
  }
  entries_.reserve(entries->as_arr().size() * 2);
  for (const auto& item : entries->as_arr()) {
    auto* nm = item.get("name");
    auto* off = item.get("offset");
    auto* nb = item.get("nbytes");
    auto* dt = item.get("dtype");
    auto* sh = item.get("shape");
    if (!nm || !off || !nb || !dt) {
      err = "malformed entry in manifest";
      return false;
    }
    if (!nm->is_str() || !off->is_num() || !nb->is_num() || !dt->is_str() ||
        !sh || !sh->is_arr() || sh->as_arr().empty()) {
      err = "malformed entry in manifest";
      return false;
    }
    const std::string& name = nm->as_str();
    TensorView tv;
    int64_t off_i = 0, nb_i = 0;
    if (!off->to_i64(off_i) || !nb->to_i64(nb_i)) {
      err = "malformed offset/size in manifest: " + name;
      return false;
    }
    if (off_i < 0 || nb_i < 0) {
      err = "negative offset/size in manifest: " + name;
      return false;
    }
    tv.offset = static_cast<uint64_t>(off_i);
    tv.nbytes = static_cast<uint64_t>(nb_i);
    tv.dtype = dt->as_str();
    const uint64_t payload_start = 16u + hdr_len;
    if (tv.offset < payload_start ||
        tv.nbytes > map_size_ || tv.offset > map_size_ - tv.nbytes) {
      err = "tensor out of bounds: " + name;
      return false;
    }
    const std::string_view want_dt = expected_dtype(name);
    if (tv.dtype != want_dt) {
      err = "wrong dtype of tensor " + name + " (got " + tv.dtype + ", expected " +
            std::string(want_dt) + ")";
      return false;
    }
    const uint64_t elem = dtype_size(tv.dtype);
    uint64_t shape_elems = 1;
    for (const auto& d : sh->as_arr()) {
      int64_t dim = 0;
      if (!d.to_i64(dim) || dim <= 0 ||
          shape_elems > map_size_ / static_cast<uint64_t>(dim)) {
        err = "bad shape of tensor " + name;
        return false;
      }
      shape_elems *= static_cast<uint64_t>(dim);
      tv.shape.push_back(dim);
    }
    if (elem == 0 || shape_elems > tv.nbytes / elem || shape_elems * elem != tv.nbytes) {
      err = "shape/nbytes mismatch for tensor " + name;
      return false;
    }
    if (entries_.find(name) != entries_.end()) {
      err = "duplicate tensor in manifest: " + name;
      return false;
    }
    tv.ptr = map_base_ + tv.offset;
    entries_.emplace(name, std::move(tv));
  }

  auto req = [&](const std::string& name) -> const TensorView* {
    const TensorView* tv = find(name);
    if (!tv) {
      err = "missing required tensor: " + name;
      return nullptr;
    }
    if (const uint64_t want = expected_bytes(name, cfg_); want && tv->nbytes != want) {
      err = "wrong size of tensor " + name;
      return nullptr;
    }
    return tv;
  };

  // Embed
  auto* t = req("embed.tier_of_tok"); if (!t) return false; embed_.tier_of_tok = t->u8();
  t = req("embed.row_of_tok");        if (!t) return false; embed_.row_of_tok = t->u32();
  // Every token must map to a supported tier and a row that exists in that tier's table.
  for (uint32_t i = 0; i < kEmbedVocabSize; ++i) {
    const uint32_t tier = embed_.tier_of_tok[i];
    if (tier > 3) {
      err = "malformed weights: embed.tier_of_tok[" + std::to_string(i) + "]=" +
            std::to_string(tier) + " (expected 0..3)";
      return false;
    }
    const uint32_t row = embed_.row_of_tok[i];
    const uint32_t limit = embed_row_limit(tier);
    if (row >= limit) {
      err = "malformed weights: embed.row_of_tok[" + std::to_string(i) + "]=" +
            std::to_string(row) + " out of range for tier " + std::to_string(tier) +
            " (limit " + std::to_string(limit) + ")";
      return false;
    }
  }
  t = req("embed.q4_q");              if (!t) return false; embed_.q4_q = t->u8();
  t = req("embed.q4_sc");             if (!t) return false; embed_.q4_sc = t->f16();
  t = req("embed.q3_q");              if (!t) return false; embed_.q3_q = t->u8();
  t = req("embed.q3_sc");             if (!t) return false; embed_.q3_sc = t->f16();
  t = req("embed.tail_p");            if (!t) return false; embed_.tail_p = t->u8();
  t = req("embed.tail_al");           if (!t) return false; embed_.tail_al = t->f16();
  t = req("embed.t0_w");              if (!t) return false; embed_.t0_w = t->f32();
  t = req("embed.sg");                if (!t) return false; embed_.sg = t->f32();
  t = req("embed.Q");                 if (!t) return false; embed_.Q = t->f32();
  t = req("side.embed_tokens.embed_norm.weight"); if (!t) return false; embed_.embed_norm = t->f32();

  // Head
  t = req("head.t1_pay");   if (!t) return false; head_.t1_pay = t->u8();
  t = req("head.t1_sc");    if (!t) return false; head_.t1_sc = t->f16();
  t = req("head.t2_pay");   if (!t) return false; head_.t2_pay = t->u8();
  t = req("head.t2_sc");    if (!t) return false; head_.t2_sc = t->f16();
  t = req("head.t3_pay");   if (!t) return false; head_.t3_pay = t->u8();
  t = req("head.t3_al");    if (!t) return false; head_.t3_al = t->f16();
  t = req("head.t0_w");     if (!t) return false; head_.t0_w = t->f16();
  t = req("head.inv_perm"); if (!t) return false; head_.inv_perm = t->u32();
  t = req("head.sg");       if (!t) return false; head_.sg = t->f32();
  t = req("head.Q");        if (!t) return false; head_.Q = t->f32();
  t = req("side.final_input.query"); if (!t) return false; head_.final_query = t->f32();
  t = req("side.norm.weight");       if (!t) return false; head_.final_norm = t->f32();

  // The manifest's head.inv_perm maps real vocabulary id -> raw logit slot
  // (fv51_create_ex inverts it into the shaders' fwd_perm); build the raw ->
  // real mapping used for output logits.
  head_fwd_perm_.assign(cfg_.unpadded_vocab_size, 0);
  for (uint32_t i = 0; i < cfg_.unpadded_vocab_size; ++i) {
    const uint32_t dst = head_.inv_perm[i];
    if (dst < cfg_.unpadded_vocab_size) head_fwd_perm_[dst] = i;
  }

  t = req("side.message_input.query"); if (!t) return false; message_input_query_ = t->f32();
  t = req("router_bias"); if (!t) return false;
  const float* router_bias_all = t->f32();

  // Codebooks
  t = req("exp_cb128k"); if (!t) return false;
  const fp16_t* exp_cb = t->f16();
  // CRITICAL: cb32 = 4 blocks of 1024 entries from exp_cb128k at entry offsets 0, 4096, 8192, 12288.
  cb32_f32_.resize(4096 * 4);
  for (uint32_t blk = 0; blk < 4; ++blk) {
    uint32_t src_off = blk * 4096 * 4;
    uint32_t dst_off = blk * 1024 * 4;
    for (uint32_t i = 0; i < 1024 * 4; ++i) {
      cb32_f32_[dst_off + i] = static_cast<float>(exp_cb[src_off + i]);
    }
  }

  t = req("vocab_cb128k"); if (!t) return false;
  const fp16_t* voc_cb = t->f16();
  vocab_cb128k_f32_.resize(16384 * 4);
  for (uint32_t i = 0; i < 16384 * 4; ++i) {
    vocab_cb128k_f32_[i] = static_cast<float>(voc_cb[i]);
  }

  // Pre-expand both 16-bit hybrid codebooks: every possible code16 maps to 4
  // signed weights (hash permutation + codebook lookup + sign lanes).
  hyb_lut32_f32_.resize(65536 * 4);
  hyb_lut128k_f32_.resize(65536 * 4);
  for (uint32_t c = 0; c < 65536; ++c) {
    uint16_t h = static_cast<uint16_t>(c ^ (c >> 8));
    h = static_cast<uint16_t>(h * 34997u);
    h = static_cast<uint16_t>(h ^ (h >> 7));
    h = static_cast<uint16_t>(h * 56109u);
    const uint16_t p = static_cast<uint16_t>(h ^ (h >> 9));
    // cb32: 12-bit codebook index from p[11:0] and p[15:14]; signs from h[13:10].
    {
      const uint32_t idx = (p & 0x3FFu) | ((p >> 14) << 10);
      for (uint32_t lane = 0; lane < 4; ++lane) {
        float v = cb32_f32_[idx * 4 + lane];
        if (h & (0x0400u << lane)) v = -v;
        hyb_lut32_f32_[c * 4 + lane] = v;
      }
    }
    // vocab_cb128k: 14-bit codebook index from p[11:0] and p[15:14]; only lanes 2/3 flip.
    {
      const uint32_t idx = (p & 0xFFFu) | ((p >> 14) << 12);
      for (uint32_t lane = 0; lane < 4; ++lane) {
        float v = vocab_cb128k_f32_[idx * 4 + lane];
        if (lane == 2 && (h & 0x1000u)) v = -v;
        if (lane == 3 && (h & 0x2000u)) v = -v;
        hyb_lut128k_f32_[c * 4 + lane] = v;
      }
    }
  }

  // Expand vocab_lut_i8 ([1024, 4] int8) -> vocab_lut_exp_f32 ([65536, 4] float)
  t = req("vocab_lut_i8"); if (!t) return false;
  const int8_t* vlut = t->i8();
  vocab_lut_exp_f32_.resize(65536 * 4);
  for (uint32_t c = 0; c < 65536; ++c) {
    uint16_t h = static_cast<uint16_t>(c ^ (c >> 8));
    h = static_cast<uint16_t>(h * 34997u);
    h = static_cast<uint16_t>(h ^ (h >> 7));
    h = static_cast<uint16_t>(h * 56109u);
    uint16_t p = static_cast<uint16_t>(h ^ (h >> 9));
    uint32_t row = p & 0x3FFu;
    uint32_t rot = (h >> 14) & 3u;
    for (uint32_t lane = 0; lane < 4; ++lane) {
      float v = static_cast<float>(vlut[row * 4 + ((rot + lane) & 3u)]) / 36.0f;
      if (h & (1u << (10u + lane))) v = -v;
      vocab_lut_exp_f32_[c * 4 + lane] = v;
    }
  }

  // Resolve attn_bits map
  const JVal* attn_bits = root.get("attn_bits");

  // Resolve 24 physical layers
  layers_.resize(cfg_.num_hidden_layers);
  char lp[16], sp[64];
  for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
    std::snprintf(lp, sizeof(lp), "L%02u.", L);
    std::snprintf(sp, sizeof(sp), "side.layers.%u.", L);
    std::string LP(lp), SP(sp);

    LayerWeights& lw = layers_[L];
    lw.phys = L;
    lw.is_local = cfg_.is_local(L);
    lw.is_boundary = cfg_.is_boundary(L);
    lw.is_loop = cfg_.is_loop(L);
    lw.kv_is_nf5 = false;
    if (attn_bits) {
      if (auto* b = attn_bits->get(LP + "k")) {
        uint64_t bits = 0;
        if (!b->to_u64(bits)) return bad_num("attn_bits");
        lw.kv_is_nf5 = (bits == 5);
      }
    }

    t = req(LP + "sg.attn_in"); if (!t) return false; lw.sg_attn_in = t->f32();
    t = req(LP + "Q.attn_in");  if (!t) return false; lw.Q_attn_in = t->f32();
    t = req(LP + "sg.o_in");    if (!t) return false; lw.sg_o_in = t->f32();
    t = req(LP + "Q.o_in");     if (!t) return false; lw.Q_o_in = t->f32();
    t = req(LP + "sg.gu");      if (!t) return false; lw.sg_gu = t->f32();
    t = req(LP + "Q.gu");       if (!t) return false; lw.Q_gu = t->f32();
    t = req(LP + "sg.dn");      if (!t) return false; lw.sg_dn = t->f32();
    t = req(LP + "Q.dn");       if (!t) return false; lw.Q_dn = t->f32();

    t = req(LP + "attn.q.pay");   if (!t) return false; lw.q_pay = t->u8();
    t = req(LP + "attn.q.sc");    if (!t) return false; lw.q_sc = t->f16();
    t = req(LP + "attn.og.pay");  if (!t) return false; lw.og_pay = t->u8();
    t = req(LP + "attn.og.sc");   if (!t) return false; lw.og_sc = t->f16();
    t = req(LP + "attn.rel.pay"); if (!t) return false; lw.rel_pay = t->u8();
    t = req(LP + "attn.rel.sc");  if (!t) return false; lw.rel_sc = t->f16();
    t = req(LP + "attn.k.pay");   if (!t) return false; lw.k_pay = t->u8();
    t = req(LP + "attn.k.sc");    if (!t) return false; lw.k_sc = t->f16();
    t = req(LP + "attn.v.pay");   if (!t) return false; lw.v_pay = t->u8();
    t = req(LP + "attn.v.sc");    if (!t) return false; lw.v_sc = t->f16();
    t = req(LP + "attn.o.pay");   if (!t) return false; lw.o_pay = t->u8();
    t = req(LP + "attn.o.sc");    if (!t) return false; lw.o_sc = t->f16();

    if (lw.is_loop) {
      t = req(LP + "attn.q.eora_A"); if (!t) return false; lw.q_eora_A = t->f16();
      t = req(LP + "attn.q.eora_B"); if (!t) return false; lw.q_eora_B = t->f16();
      t = req(LP + "attn.o.eora_A"); if (!t) return false; lw.o_eora_A = t->f16();
      t = req(LP + "attn.o.eora_B"); if (!t) return false; lw.o_eora_B = t->f16();

      static const char* kMgNames[4] = {"q", "k", "v", "mlp"};
      for (int c = 0; c < 4; ++c) {
        std::string mp = SP + kMgNames[c] + "_message_gate.";
        t = req(mp + "down_proj.weight");         if (!t) return false; lw.mg[c].down_proj = t->f16();
        t = req(mp + "forget_gate_proj.weight");  if (!t) return false; lw.mg[c].forget_proj = t->f16();
        t = req(mp + "message_gate_proj.weight"); if (!t) return false; lw.mg[c].msg_proj = t->f16();
      }
    }

    if (L > 0) {
      t = req(SP + "attention_input.query"); if (!t) return false; lw.attn_in_query = t->f32();
    }
    t = req(SP + "mlp_input.query"); if (!t) return false; lw.mlp_in_query = t->f32();
    if (lw.is_local) {
      t = req(SP + "input_layernorm.weight"); if (!t) return false; lw.input_ln = t->f32();
      t = req(SP + "self_attn.k_proj.sconv.conv1d.weight"); if (!t) return false; lw.k_sconv_w = t->f32();
      t = req(SP + "self_attn.v_proj.sconv.conv1d.weight"); if (!t) return false; lw.v_sconv_w = t->f32();
    } else {
      t = req(SP + "q_input_layernorm.weight"); if (!t) return false; lw.q_input_ln = t->f32();
      t = req(SP + "k_input_layernorm.weight"); if (!t) return false; lw.k_input_ln = t->f32();
      t = req(SP + "v_input_layernorm.weight"); if (!t) return false; lw.v_input_ln = t->f32();
      t = req(SP + "self_attn.k_proj.sconv.static_weight");      if (!t) return false; lw.k_sconv_sw = t->f32();
      t = req(SP + "self_attn.k_proj.sconv.weight_proj.weight"); if (!t) return false; lw.k_sconv_wp = t->f32();
      t = req(SP + "self_attn.v_proj.sconv.static_weight");      if (!t) return false; lw.v_sconv_sw = t->f32();
      t = req(SP + "self_attn.v_proj.sconv.weight_proj.weight"); if (!t) return false; lw.v_sconv_wp = t->f32();
    }
    t = req(SP + "post_attention_layernorm.weight");         if (!t) return false; lw.post_attn_ln = t->f32();
    t = req(SP + "self_attn.q_proj.norm.scale");             if (!t) return false; lw.q_norm_scale = t->f32();
    t = req(SP + "self_attn.relative_position_bias.norm.scale"); if (!t) return false; lw.rel_norm_scale = t->f32();
    t = req(SP + "self_attn.relative_position_bias.proj");   if (!t) return false; lw.rel_proj = t->f32();
    t = req(SP + "self_attn.sink_proj.weight");              if (!t) return false; lw.sink_proj = t->f32();
    t = req(SP + "post_attention_convolution.conv1d.weight");if (!t) return false; lw.post_attn_sconv_w = t->f32();
    t = req(SP + "post_mlp_convolution.conv1d.weight");      if (!t) return false; lw.post_mlp_sconv_w = t->f32();

    t = req(SP + "mlp.gate.weight"); if (!t) return false; lw.router_w = t->f16();
    lw.router_bias = router_bias_all + L * cfg_.n_routed_experts;
    t = req(LP + "moe.gu_pay"); if (!t) return false; lw.moe_gu_pay = t->u8();
    t = req(LP + "moe.gu_al");  if (!t) return false; lw.moe_gu_al = t->f16();
    t = req(LP + "moe.dn_pay"); if (!t) return false; lw.moe_dn_pay = t->u8();
    t = req(LP + "moe.dn_al");  if (!t) return false; lw.moe_dn_al = t->f16();
    t = req(LP + "moe.meta");   if (!t) return false; lw.moe_meta = t->u32();
    // Per expert: rank and byte offset of its up (gu) and down (dn) matrix.
    const uint64_t gu_size = find(LP + "moe.gu_pay")->nbytes, dn_size = find(LP + "moe.dn_pay")->nbytes;
    for (uint32_t e = 0; e < 128; ++e) {
      const uint32_t* m = lw.moe_meta + e * 4;
      if (m[0] < 4 || m[0] > 8 || m[1] < 4 || m[1] > 8 || m[2] + uint64_t(m[0]) * 165888 > gu_size ||
          m[3] + uint64_t(m[1]) * 82944 > dn_size) {
        err = "bad expert table in " + LP + "moe.meta";
        return false;
      }
    }
  }

  return true;
}

}  // namespace n2
