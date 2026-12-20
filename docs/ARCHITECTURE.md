# Architecture

## Principles

- **One binary, one process.** No embedded browser, no sidecar daemons.
- **The engine never owns the UI.** `pdf::PdfDoc` exposes plain data
  (pixels, page metrics); rendering policy lives in `app`.
- **Only visible pages are rendered.** Page virtualization is a hard
  requirement for 500+ page documents (Phase 1).

## Modules

```
src/
├── main.rs      CLI entry: parse args, launch eframe
├── lib.rs       library root (enables integration tests)
├── app.rs       TintaApp: state machine + egui wiring (input, render, panels)
├── pdf/mod.rs   MuPDF wrapper: open, page metrics, render page → RGBA
├── ui/mod.rs    shared colors / status text helpers
├── input/mod.rs platform-aware modifier handling (Ctrl vs Cmd)
└── config/mod.rs  state.json persistence (recent files, last page, zoom)
```

## Data flow (Phase 0)

```
CLI arg / state.json last_file
        │
        ▼
  PdfDoc::open ──► mupdf crate ──► MuPDF (statically linked)
        │
        ▼
  TintaApp.update()
    1. handle_input()      → page/zoom changes mark `dirty`
    2. ensure_render()     → if dirty or viewport changed:
                             render_rgba(page, target_px_width) → egui texture
    3. panels              → status bar + centered page image
```

`target_pixel_width` multiplies by `ctx.pixels_per_point()` so the bitmap is
rendered at physical resolution → crisp on HiDPI/Retina/4K.

## Phase plan

| Phase | Scope | Exit criteria |
|---|---|---|
| 0 | Skeleton: repo, CI, window, render page 1, HiDPI | Binaries for 3 OS from CI; tests green |
| 1 | MVP: continuous/book modes, outline, search, selection, vim keys, themes, drag&drop, persistence | Read a 500-page paper under 80 MB RAM |
| 2 | Hot reload (LaTeX/Typst), multi-window, non-destructive highlights | — |
| 3 | Packaging: MSI/portable, AppImage/deb, universal dmg + notarization, v0.1.0 | Published release |

## Known limitations

- Rendering runs synchronously on the UI thread (janks on pathological
  PDFs; async rendering is on the roadmap).
- Search is substring / whole-word; no regex.

## Pitfalls (learned the hard way)

- **MuPDF needs UTF-8 paths on Windows.** The `mupdf` crate's `FilePath` is
  a `str` there, and `AsRef<FilePath>` is implemented for `Path` only on
  unix/wasi — `pdf::open_document` converts via `Path::to_str` on Windows and
  passes the `&Path` directly elsewhere.
- **The engine works in device space** (origin top-left, y down);
  `pdf/mod.rs` normalizes every rect it hands to the app to PDF points
  (origin bottom-left, y up).
- **Outline parsing is budgeted:** malformed PDFs with deep or cyclic
  outlines must not hang the UI (depth cap + node budget in `PdfDoc::outline`).
- **egui 0.38 breaking changes:** `eframe::App` now splits `logic()` (input,
  gets `Context`) from `ui()` (painting, gets root `&mut Ui`); panels take
  the `Ui`, not the context; wheel zoom is `InputState::zoom_delta()`
  (multiplicative), not a raw scroll field.

## Phase 1: `tinta-engine` (own lazy parser, crate `engine/`)

MuPDF's page-tree walk is **recursive** (`pdf_load_page_tree_imp` in
`pdf-page.c`): a `/Pages` tree a million levels deep (the arena monster
`infinito`) stack-overflows it (SIGABRT) before a single page renders.
Phase 1 adds `tinta-engine` — a pure-Rust (MIT OR Apache-2.0) parser that
answers structural questions without MuPDF:

- `Doc::open` is O(1): mmap → `startxref` → xref (classic table or
  `/W`-decoded xref stream, `/Prev` chains with cycle guard) → LRU
  object-stream cache (32 MiB budget).
- `page_count` reads the root `/Count` (O(1)); `page_obj` descends
  `/Kids` accumulating counts — **iterative**, step-capped against
  malformed/cyclic trees. `page_metrics` resolves `/MediaBox`∩`/CropBox`,
  `/UserUnit`, `/Rotate` by walking `/Parent` with a visited set.
- `PdfDoc` keeps the engine as an `Option`: on any engine error every call
  falls back to MuPDF exactly as before. Rendering stays with MuPDF until
  the engine's own rasterizer lands (Phase 2+); `infinito` page *content*
  still needs it, but open/count/size no longer crash or hang.
- mimalloc is the global allocator in release builds (gated off for
  debug/test: mupdf-sys forces the release CRT, mimalloc-sys follows the
  cargo profile — mixing them fails the MSVC link, LNK2038).

## Phase 1b: lazy GUI (huge documents)

`app.rs::open()` used to size-scan every page at open, and the layout
built a box per page each frame. Both are quadratic-ish on the arena
monster (a degenerate 1M-level page tree makes every `page_metrics(i)`
descend the whole tree). Phase 1b splits the GUI path by document size:

- **Normal docs (`page_count <= LAZY_THRESHOLD` = 4096):** unchanged —
  dense size scan at open, whole-document layout (`Layout::first == 0`).
- **Huge docs:** `open()` seeds only the first `LAZY_SEED` (64) page
  sizes (their average becomes `default_size`); per frame a window of
  `2 * LAZY_MARGIN + 4` pages around `page_index` is laid out via
  `layout::compute_window(sizes, first, prefix_y, …)`, where
  `prefix_y` is the estimated content offset of page `first` (unknown
  pages charged the default display height). Sizes for window pages are
  filled on demand from the engine (`refresh_lazy_sizes` →
  `Doc::page_metrics`); everything else falls back to `default_size`.

Scrolling in lazy mode is confined to the laid-out window (page jumps /
goto re-anchor the window around the target page); free pixel scrolling
across a 1M-page document is not supported — navigation is by page.