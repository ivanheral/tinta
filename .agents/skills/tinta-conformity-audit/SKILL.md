---
name: tinta-conformity-audit
description: >-
  Audit tinta's ISO 32000-1 conformity, strict fallback contract between
  tinta-engine and MuPDF, Paginas corrientes / PDFs reales accuracy, and
  hostile/fuzzing stability.
---

# Tinta Conformity & Stability Audit

Use this skill to prevent silent rendering regressions, expand ISO 32000-1 compliance, and harden `tinta` against malformed/hostile PDFs.

## Role Instructions
Load the specialist guidelines from [conformity-stability-auditor.md](../../agents/conformity-stability-auditor.md) (in Hermes, pass them into `delegate_task`; in Antigravity, invoke `conformity-stability-auditor`).

## Audit Checklist
1. **Strict Contract Audit (`engine/src/raster/interp.rs`, `font.rs`, `shade.rs`, `xobject.rs`, `gstate.rs`):** verify no operator, colorspace, font encoding, CMap, blend mode, soft mask, clip/fill rule, stroke attribute, or filter is silently ignored when unsupported.
2. **Routing & Fallback (`src/pdf/mod.rs`):** check `PdfDoc::render_arena_rgb` fallback boundaries and `mupdf` feature flags in `Cargo.toml`.
3. **Stability (`file.rs`, `xref.rs`, `lex.rs`, `decompress.rs`, `pages.rs`, `content.rs`):** verify checked arithmetic, stream decode limits, and recursion/depth caps.
4. Run `cargo test --workspace` after any fix.
