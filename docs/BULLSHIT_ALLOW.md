# Bullshit scanner allowlist

Only intentional, honest disclosures and documented heuristic false positives
belong here. Every entry needs a reason, an owner, and an expiry; real defects
must be fixed, not allowlisted. Expired entries fail the scanner.

## docs/README.md
- reason: Documentation index honestly labels draft-head notes as unimplemented.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: not_implemented

## README.md
- reason: Honest status and limitation disclosures (speculative decoding, simplified K4/V2, streaming scope) or documentation index labels for the unimplemented draft head.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: not_implemented

## docs/benchmarks.json
- reason: Canonical gate data records speculative decoding as NOT MET rather than hiding the gap.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: not_implemented

## docs/draft_head.md
- reason: Spec-only reverse-engineering notes state that speculative decoding is unimplemented.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: not_implemented

## docs/verification.md
- reason: Historical verification log explicitly records unimplemented features and unmet gates.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: not_implemented

## tools/neutrino.py
- reason: Explicit HTTP 501 for unsupported /v1/responses streaming; honest API disclosure, not a stub.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: not_implemented

## tests/test_harness.py
- reason: Fake-engine test double MultiEngine.reset uses an intentional empty body; not production code.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: stub_body

## src/kernels_cpu.hpp
- reason: Formula documentation comment for the R51 rotation is not commented-out code (scanner false positive).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: commented_code

## tools/neutrino.py
- reason: Single-file frontend intentionally owns tokenizer/parser, validation, HTTP/SSE server, config and CLI; splitting would complicate single-file installer packaging (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/vulkan_backend.cpp
- reason: One translation unit owns Vulkan device/pipeline/graph/fallback state; splitting opaque GPU lifetimes would add risk without runtime benefit (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## tests/test_deep.py
- reason: Explicit offline regression and security scenarios; compressing or merging would risk dropping distinct checks and alter the stable deep-suite entrypoint (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## tests/test_harness.py
- reason: Explicit fake-engine API/CLI and HTTP checks plus stable JSON report schema; splitting/merging risks coverage loss and CI/report contract change (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/kernels_cpu.cpp
- reason: Repeated 5-line row/tile/group scaffold across NF4/NF5/NF3 quant kernels; each body is distinct NEON/scalar specialization and templating hot loops would risk codegen/perf for less than 20 lines (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/g_attn_chunk.comp
- reason: Shared GLSL helpers live in common.glsl/load16.glsl; remaining repeated block is the per-shader include/layout/push-constant preamble shared by graph shaders (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/g_matvec_nf3.comp
- reason: Shared includes/helpers already deduplicated; remaining repeated blocks are deliberate NF3/NF4/NF5 matvec variant structure and preamble (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/matvec_nf3.comp
- reason: Standalone NF3/NF4/NF5 matvec variants repeat the include/header and binding scaffold intentionally for separate SPIR-V specialization (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## tests/test_kernels.cpp
- reason: Independent per-format NF4/NF5/NF3 reference loops and randomized fixtures repeat the same scaffold intentionally so each numerical reference remains standalone (see docs/architecture.md section 10).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/g_attn_merge.comp
- reason: Standard 128-lane shared-memory Walsh-Hadamard butterfly loop repeated in g_swiglu_r51_dn.comp; kept inline per standalone compute shader.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/g_attn_prep.comp
- reason: Descriptor binding layout preamble shared by graph KV shaders (g_block_mg_rot.comp, g_kv_sconv_store.comp).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/g_block_attn_res.comp
- reason: Standard 128-lane shared-memory reduction loop repeated in g_rmsnorm.comp; kept inline per standalone compute shader.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/shaders/g_matvec_nf4.comp
- reason: NF4/NF5/oproj matvec tile reduction epilogue repeated across standalone SPIR-V variants (g_matvec_nf5.comp, g_oproj_fused.comp).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/vulkan_backend.cpp
- reason: Boilerplate end_batch() and wait_ms/batch_count bookkeeping repeated across moe_gu, moe_dn and lm_head_raw.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block
