## Summary

<!-- What does this change and why? Link related issues: Fixes #123 -->

## Type of change

- [ ] Bug fix
- [ ] Feature / compatibility improvement
- [ ] Performance / memory optimization
- [ ] Documentation / licensing / repository polish
- [ ] Tests / CI / build changes

## Verification

- [ ] `./scripts/verify_all.sh` passes (offline build, kernels, frontend, fuzz/security, harness, deep suite, fast server)
- [ ] `./scripts/validate_shaders.sh` passes (if shaders changed)
- [ ] Real-weight GPU tests run serially if applicable (`test_vulkan`, `test_graph`, `test_parity.py`)
- [ ] Real CPU generation tests run if applicable (`RUN_FULL=1 ./scripts/verify_all.sh`)
- [ ] Docs / benchmarks updated with exact commands and measured numbers where claims changed

```text
Paste key test output here
```

## Safety and licensing checklist

- [ ] No model weights, build artifacts, API keys, private prompts or large generated binaries are committed.
- [ ] I kept the CPU engine as the numerical reference and preserved honest limitations in docs.
- [ ] I did not weaken Host/Origin/auth/framing checks or the single-generation, bounded-queue defaults.
- [ ] Bundled model assets/licensing files remain accurate if touched.
