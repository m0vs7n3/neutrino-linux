"""A made-up weights file with the real tensor names, types and shapes, but every number is zero.

It lets the native code run without the 4.84 GB model, for example in CI. The answers are meaningless.
All tensors share the same zeros, so the file is 78 MB (about 2 MB on disk where sparse files work).

    python3 fake_weights.py OUTPUT_DIR      writes good.weights and seven damaged files
    ./build/neutrino_cpu --weights OUTPUT_DIR/good.weights --backend cpu --ctx 16 --threads 1 --tokens 0 --no-logits
"""
import json, math, os, struct, sys

LOCAL = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]
VOCAB, D = 200058, 2304
SIZE = {"<f4": 4, "<f2": 2, "<u4": 4, "|u1": 1, "|i1": 1}
META = 1 << 20                                      # the MoE table and the permutation have their own place,
PERM = META + 4096                                  # everything else points at the zeros
ZERO = 2 << 20
END = ZERO + 73 * (1 << 20)


def tensors():
    """(name, type, shape) of every tensor. All experts have rank 4 and share one payload (offset 0 in moe.meta)."""
    f4, f2, u4, u1, i1 = "<f4", "<f2", "<u4", "|u1", "|i1"
    for part, n in (("embed", D), ("head", D)):
        yield f"{part}.sg", f4, [n]; yield f"{part}.Q", f4, [9, 9]
    yield "embed.tier_of_tok", u1, [VOCAB]; yield "embed.row_of_tok", u4, [VOCAB]
    yield "embed.q4_q", u1, [16384, 1152]; yield "embed.q4_sc", f2, [16384, 18]
    yield "embed.q3_q", u1, [32768, 864]; yield "embed.q3_sc", f2, [32768, 18]
    yield "embed.tail_p", u1, [150848, 4, 126]; yield "embed.tail_al", f2, [150848]
    yield "embed.t0_w", f4, [58, D]; yield "side.embed_tokens.embed_norm.weight", f4, [D]
    yield "head.t1_pay", u1, [37748736]; yield "head.t1_sc", f2, [589824]
    yield "head.t2_pay", u1, [56623104]; yield "head.t2_sc", f2, [1179648]
    yield "head.t3_pay", u1, [58576896]; yield "head.t3_al", f2, [101696]
    yield "head.t0_w", f2, [58, D]; yield "head.inv_perm", u4, [VOCAB]
    yield "side.final_input.query", f4, [D]; yield "side.norm.weight", f4, [D]
    yield "side.message_input.query", f4, [12, 4, D]; yield "router_bias", f4, [24, 128]
    for n in ("exp", "vocab"):
        yield f"{n}_lut_i8", i1, [1024, 4]; yield f"{n}_cb128k", f2, [16384, 4]
    for L in range(24):
        P, S, loop, local = f"L{L:02d}.", f"side.layers.{L}.", 6 <= L < 18, L in LOCAL
        for n, k in (("attn_in", D), ("o_in", 3072), ("gu", D), ("dn", 1152)):
            yield P + f"sg.{n}", f4, [k]; yield P + f"Q.{n}", f4, [3, 3] if n == "o_in" else [9, 9]
        kv = (1474560, 36864) if loop else (1179648, 18432)
        for n, (pay, sc) in {"q": (3538944, 55296), "og": (3538944, 55296), "o": (3538944, 55296), "rel": (442368, 6912), "k": kv, "v": kv}.items():
            yield P + f"attn.{n}.pay", u1, [pay]; yield P + f"attn.{n}.sc", f2, [sc]
        if loop:
            yield P + "attn.q.eora_A", f2, [3072, 32]; yield P + "attn.q.eora_B", f2, [32, D]
            yield P + "attn.o.eora_A", f2, [D, 32]; yield P + "attn.o.eora_B", f2, [32, 3072]
            for g in ("q", "k", "v", "mlp"):
                yield S + f"{g}_message_gate.down_proj.weight", f2, [64, 2 * D]
                yield S + f"{g}_message_gate.forget_gate_proj.weight", f2, [D, 64]
                yield S + f"{g}_message_gate.message_gate_proj.weight", f2, [D, 64]
        if L: yield S + "attention_input.query", f4, [D] if local else [3, D]
        for n in ("input_layernorm",) if local else ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm"):
            yield S + n + ".weight", f4, [D]
        for n in ("k", "v"):
            if local: yield S + f"self_attn.{n}_proj.sconv.conv1d.weight", f4, [1024, 1, 4]
            else: yield S + f"self_attn.{n}_proj.sconv.static_weight", f4, [4, 1024]; yield S + f"self_attn.{n}_proj.sconv.weight_proj.weight", f4, [32, D]
        yield S + "mlp_input.query", f4, [D]; yield S + "post_attention_layernorm.weight", f4, [D]
        yield S + "self_attn.q_proj.norm.scale", f4, [24, 128]; yield S + "self_attn.sink_proj.weight", f4, [24, D]
        yield S + "self_attn.relative_position_bias.norm.scale", f4, [24, 16]; yield S + "self_attn.relative_position_bias.proj", f4, [16, 1024]
        yield S + "post_attention_convolution.conv1d.weight", f4, [D, 1, 4]; yield S + "post_mlp_convolution.conv1d.weight", f4, [D, 1, 4]
        yield S + "mlp.gate.weight", f2, [128, D]
        yield P + "moe.gu_pay", u1, [4 * 165888]; yield P + "moe.gu_al", f2, [128, D]
        yield P + "moe.dn_pay", u1, [4 * 82944]; yield P + "moe.dn_al", f2, [128, D]
        yield P + "moe.meta", u4, [128, 4]


def write(path, rank=4, offset=0, config={}, tier=None, row=None, **damage):
    """rank, offset: of every MoE expert. config: wrong model numbers.
    tier/row: optional {token_index: value} embedding-table overrides (tables get dedicated offsets).
    damage: tensor name (_ for .) = (offset, bytes)."""
    dedicated = tier is not None or row is not None
    tier_off = END + 4096
    row_off = tier_off + ((VOCAB + 4095) // 4096) * 4096
    entries = []
    for name, kind, shape in tensors():
        off = META if name.endswith("moe.meta") else PERM if name == "head.inv_perm" else ZERO
        if dedicated and name == "embed.tier_of_tok":
            off = tier_off
        elif dedicated and name == "embed.row_of_tok":
            off = row_off
        if name.replace(".", "_") in damage:
            off, size = damage[name.replace(".", "_")]
            shape = [size // SIZE[kind]]
        entries.append({"name": name, "dtype": kind, "shape": shape, "offset": off, "nbytes": SIZE[kind] * math.prod(shape)})
    head = json.dumps({"format": "fermion_v51_mac_v1", "config": {"text_config": {"local_layer_ids": LOCAL, **config}},
                       "attn_bits": {f"L{L:02d}.{n}": 5 if 6 <= L < 18 else 4 for L in range(24) for n in "kv"},
                       "embed_meta": {"tail_r": 7}, "entries": entries}).encode()
    assert len(head) < min(META, tier_off) - 16
    with open(path, "wb") as f:
        f.write(b"FV51MAC1" + struct.pack("<Q", len(head)) + head)
        f.seek(META); f.write(struct.pack("<4I", rank, rank, offset, offset) * 128)
        f.seek(PERM); f.write(struct.pack(f"<{VOCAB}I", *range(VOCAB)))
        f.truncate(END)
        if dedicated:
            tbuf = bytearray(VOCAB)
            rbuf = bytearray(4 * VOCAB)
            for idx, val in (tier or {}).items():
                if not (0 <= idx < VOCAB and 0 <= int(val) <= 255):
                    raise ValueError("bad tier override")
                tbuf[idx] = int(val)
            for idx, val in (row or {}).items():
                if not (0 <= idx < VOCAB and 0 <= int(val) <= 0xFFFFFFFF):
                    raise ValueError("bad row override")
                struct.pack_into("<I", rbuf, idx * 4, int(val))
            f.seek(tier_off); f.write(tbuf)
            f.seek(row_off); f.write(rbuf)
            f.truncate(row_off + len(rbuf))


BAD = {
    "negative_offset": {"head_inv_perm": (-4096, 8192)},
    "too_small_tensor": {"head_inv_perm": (END - 4, 4)},
    "wrong_vocabulary_size": {"config": {"unpadded_vocab_size": 60_000_000}},
    "rank_9": {"rank": 9},
    "rank_16": {"rank": 16},
    "expert_outside_file": {"offset": 0xFFFFFF00},
}


def make_all(folder):
    """good.weights and one file per kind of damage; returns the file names."""
    write(os.path.join(folder, "good.weights"))
    for name, damage in BAD.items():
        write(os.path.join(folder, name + ".weights"), **damage)
    with open(os.path.join(folder, "deep_nesting.weights"), "wb") as f:
        f.write(b"FV51MAC1" + struct.pack("<Q", 3_000_000) + b"[" * 3_000_000)
    return [n + ".weights" for n in ("good", *BAD, "deep_nesting")]


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    print("\n".join(make_all(sys.argv[1])))
