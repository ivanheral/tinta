---
name: tinta-arena-benchmark
description: >-
  Run pdf-arena benchmarks, inspect leaderboard scoring formulas, and prioritize
  tinta optimizations by composite score ROI. Use when measuring tinta against
  pdf-arena or analyzing ranking gaps.
---

# Tinta Arena Benchmark

Use this skill to measure `tinta` against `pdf-arena` and rank engineering work by composite score ROI.

## Role Instructions
For deep competitive or ranking analysis, load the full specialist instructions from [arena-strategist.md](../../agents/arena-strategist.md) (in Hermes, pass its contents into `delegate_task`; in Antigravity, invoke `arena-strategist`).

## Scoring Formula
Remember the multiplicative structure in `pdf-arena`:
`nota = media(Rendimiento, Interactividad, Fidelidad, Estabilidad, Conformidad) * media(Páginas corrientes, PDFs reales)`

Always distinguish the pinned version/tag evaluated by `pdf-arena` from `tinta` `HEAD`.

## Workflow
1. Build release binary: `cargo build --release`
2. Run the local benchmark gate:
   `python scripts/bench_arena.py --todos --referencias --puerta`
3. Inspect [BENCH.md](../../../docs/BENCH.md) and [bench_last.json](../../../docs/bench_last.json) for regressions or deltas.
4. Never propose benchmark-specific hacks or special-casing; optimize only general ISO 32000-1 capabilities.
