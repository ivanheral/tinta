# Changelog

## 0.2.0

- Renamed: folio → **tinta** (repo, crate, binary, app name).
- Arena bench mode: `tinta --arena` (pdf-arena protocol: JSON events + PPM).
- Engine migrated from PDFium to MuPDF: single statically linked binary,
  no bundled native library, no fetch script.
- Relicensed MIT → AGPL-3.0-or-later to match MuPDF's license.

## 0.1.0

### Phase 1 — MVP reader
- Continuous scroll + book (spread) modes with page virtualization and an LRU
  texture cache (byte + count budget).
- Outline (bookmarks) panel with depth-aware display.
- Incremental search (per-frame scan batches) with highlighting, hit
  navigation (wrapping), whole-word option.
- Drag text selection with per-character PDF-point extraction and clipboard
  copy.
- Themes (light / dark / sepia) + night filter; vim-style keys; HiDPI-aware
  rendering.
- Welcome screen with centered "Open PDF" button, drag & drop, recent-files
  list; status bar with goto-page field.
- CLI: `folio [file.pdf] [--page N] [--zoom N] [--theme ...] [--version]`.
- Per-file memory (page + zoom), recent files, theme/mode persistence.
- PDFium binding with bundled/dev/system library lookup; hardened CI fetch
  script (pinned tag fallback, retries).

### Phase 0 — skeleton
- Rust + egui 0.38 + PDFium scaffold; single-page render + page navigation.
- Cross-platform CI (Windows/Linux/macOS) and release workflow.