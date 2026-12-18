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
├── app.rs       FolioApp: state machine + egui wiring (input, render, panels)
├── pdf/mod.rs   PDFium wrapper: open, page metrics, render page → RGBA
├── ui/mod.rs    shared colors / status text helpers
├── input/mod.rs platform-aware modifier handling (Ctrl vs Cmd)
└── config/mod.rs  state.json persistence (recent files, last page, zoom)
```

## Data flow (Phase 0)

```
CLI arg / state.json last_file
        │
        ▼
  PdfDoc::open ──► pdfium-render ──► PDFium native lib (runtime-bound)
        │
        ▼
  FolioApp.update()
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

## Known Phase 0 limitations (tracked for Phase 1)

- Single-page viewport only (no continuous scroll, no book mode).
- Synchronous render on the UI thread (fine for one page; needs a worker +
  LRU tile cache for large docs).
- No text layer yet (selection/search need `pdfium-render` text APIs).

## Pitfalls (learned the hard way)

- **`Pdfium` must outlive every `PdfDocument`.** With the default
  `thread_safe` feature, `Pdfium::drop` detaches/destroys the whole library
  when the last handle goes away — documents opened through a dropped
  `Pdfium` crash with `STATUS_ACCESS_VIOLATION` on the next call (and at
  teardown, since field drop order is declaration order). `PdfDoc` therefore
  keeps the handle and declares `doc` before `pdfium`.
- **`PdfDocument<'a>` lifetime is phantom.** It only borrows the `&Pdfium`
  used for loading; all data is owned and bindings are global, so erasing to
  `'static` (`pdf::erase_lifetime`) is sound and avoids self-referential
  structs.
- **egui 0.38 breaking changes:** `eframe::App` now splits `logic()` (input,
  gets `Context`) from `ui()` (painting, gets root `&mut Ui`); panels take
  the `Ui`, not the context; wheel zoom is `InputState::zoom_delta()`
  (multiplicative), not a raw scroll field.