---
name: tinta-engine-dev
description: >-
  Audit, optimize, and extend tinta-engine (pure Rust PDF parser and rasterizer
  in engine/). Use when profiling monsters, adding PDF operators, tuning rayon/SIMD,
  or reducing RSS allocations.
---

# Tinta Engine Development

Use this skill when working on `engine/` (`tinta-engine`), the pure-Rust PDF parser, content interpreter, and coverage rasterizer.

## Role Instructions
Load the specialist guidelines from [engine-architect.md](../../agents/engine-architect.md) (in Hermes, pass them into `delegate_task`; in Antigravity, invoke `engine-architect`).

## Key References
- [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)
- [DECISIONS.md](../../../docs/DECISIONS.md)
- [engine/src/lib.rs](../../../engine/src/lib.rs)

## Guardrails
1. Maintain byte-deterministic output across `rayon` parallel workers.
2. Enforce strict memory and nesting bounds against hostile PDFs.
3. Uphold the strict fallback contract: return `Err(UnsupportedFeature)` instead of silently skipping or misrendering unsupported PDF features.
4. Verify every change with:
   `cargo test -p tinta-engine` and `cargo clippy --workspace --all-targets`.
