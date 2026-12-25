---
name: tinta-reader-ux
description: >-
  Audit and improve tinta's interactive reader UX, startup/arena latency path,
  caching, async rendering, MuPDF Cargo features, and CI/release workflows.
---

# Tinta Reader UX & Latency

Use this skill when optimizing `src/` (`app.rs`, `arena.rs`, `pdf/mod.rs`, `layout.rs`, `search.rs`, `outline.rs`), `Cargo.toml`, or `.github/workflows/`.

## Role Instructions
Load the specialist guidelines from [reader-ux-architect.md](../../agents/reader-ux-architect.md) (in Hermes, pass them into `delegate_task`; in Antigravity, invoke `reader-ux-architect`).

## Focus Areas
1. **Cold-start & Arena Latency (`src/arena.rs`, `src/pdf/mod.rs`):** avoid redundant document parsing/opening across MuPDF and `tinta-engine`, add safe cross-page resource/XObject/font caches, and keep fallback fast.
2. **Interactive Viewer (`src/app.rs`, `src/layout.rs`, `src/search.rs`):** async rendering off the UI thread, viewport tiling at high zoom, smooth page jumps, and bounded LRU texture memory.
3. **Build & CI (`.github/workflows/`, `Cargo.toml`):** validate `mupdf` feature flags, LTO/release settings, and cross-platform checks (`cargo fmt --check`, `cargo clippy`, `cargo test`).
