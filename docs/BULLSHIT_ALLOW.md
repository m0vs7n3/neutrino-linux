# Bullshit scanner allowlist

Only intentional, honest disclosures and documented heuristic false positives
belong here. Every entry needs a reason, an owner, and an expiry; real defects
must be fixed, not allowlisted. Expired entries fail the scanner.

## docs/README.md
- reason: Documentation index honestly labels draft-head notes as unimplemented.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: not_implemented

## README.md
- reason: Honest status and limitation disclosures (speculative decoding, simplified K4/V2, streaming scope) or documentation index labels for the unimplemented draft head.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: not_implemented

## docs/benchmarks.json
- reason: Canonical gate data records speculative decoding as NOT MET rather than hiding the gap.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: not_implemented

## docs/draft_head.md
- reason: Spec-only reverse-engineering notes state that speculative decoding is unimplemented.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: not_implemented

## docs/verification.md
- reason: Historical verification log explicitly records unimplemented features and unmet gates.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: not_implemented

## tools/neutrino.py
- reason: Explicit HTTP 501 for unsupported /v1/responses streaming; honest API disclosure, not a stub.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: not_implemented

## tests/test_harness.py
- reason: Fake-engine test double MultiEngine.reset uses an intentional empty body; not production code.
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: stub_body

## src/kernels_cpu.hpp
- reason: Formula documentation comment for the R51 rotation is not commented-out code (scanner false positive).
- owner: neutrino-lead
- expiry: 2027-06-30
- rule: commented_code
