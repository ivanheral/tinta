# Tinta

Minimalist, lightweight, cross-platform PDF reader. **Open the file, read, close.**

No telemetry. No accounts. No AI. No cluttered menus. No perceptible load times.

- **Rendering engine:** [MuPDF](https://mupdf.com/) (AGPL-3.0) via the [`mupdf`](https://crates.io/crates/mupdf) crate (statically linked)
- **Own parser/rasterizer:** [`tinta-engine`](engine/) — a lazy, iterative PDF parser and coverage rasterizer written from scratch in pure Rust (no MuPDF), used for huge/degenerate documents and the arena bench mode
- **UI:** [egui/eframe](https://github.com/emilk/egui) (native, GPU-accelerated, HiDPI-aware)
- **Platforms:** Windows x64 · Linux x64/ARM64 (X11 + Wayland) · macOS (Apple Silicon + x64)
- **License:** AGPL-3.0-or-later (MuPDF's license)

## Why

Most PDF readers are either feature-bloated (tabs, accounts, sync, ads) or
rendering wrappers around one big C library with no path forward when that
library chokes. Tinta aims at the middle: a fast, native-feeling reader whose
core has *two* engines — MuPDF for faithful everyday rendering, and an own
lazy parser + rasterizer (`tinta-engine`) that keeps the app alive on documents
designed to break viewers (million-page trees, 381 km pages, sub-pixel dash
patterns, 100k nested clips). See [`docs/DECISIONS.md`](docs/DECISIONS.md) for
the reasoning behind each choice.

## Features

- Continuous scroll and book (spread) modes, with page virtualization: only
  visible pages are rendered, kept in an LRU texture cache.
- Outline (bookmarks) panel, incremental full-text search with highlighting
  and whole-word option, drag text selection with clipboard copy.
- Vim-style keyboard navigation, zoom (fit-width / percent), light/dark/sepia
  themes plus a night filter.
- Drag & drop a PDF onto the window, or open from the centered button / CLI.
- Remembers page, zoom and theme per file; recent-files list.
- Huge-document support: documents with more than 4096 pages switch to a lazy
  layout (seeded page sizes + windowed layout), so a 1M-page PDF opens and
  navigates like any other.

## Architecture at a glance

Cargo workspace with two crates:

```
tinta/                 the app (egui/eframe UI, MuPDF rendering, arena mode)
├── src/
│   ├── main.rs        CLI entry
│   ├── lib.rs         app wiring
│   ├── app.rs         viewer state, lazy huge-doc layout, texture cache
│   ├── layout.rs      continuous-scroll & book-mode page layout
│   ├── input.rs       keyboard/mouse/wheel handling
│   ├── ui.rs          egui panels (toolbar, outline, search, welcome)
│   ├── pdf/mod.rs     PdfDoc: MuPDF wrapper + engine fallback/render selection
│   ├── arena.rs       hidden pdf-arena bench mode (`--arena`)
│   ├── config.rs      per-file state + recent files
│   └── outline.rs     outline flattening
└── engine/            tinta-engine crate (pure Rust, no MuPDF)
    └── src/
        ├── file.rs    startxref / trailer / xref chain location
        ├── xref.rs    classic xref tables + xref streams
        ├── lex.rs     tokenizer (values, names, arrays, dicts)
        ├── store.rs   object store: streams, object streams, LRU cache
        ├── pages.rs   iterative page tree, inherited attributes, metrics
        ├── content.rs /Contents extraction (+ FlateDecode)
        ├── decompress.rs  flate with byte budgets
        └── raster/
            ├── mod.rs    row-swept coverage rasterizer (sub-pixel exact)
            └── interp.rs content-stream interpreter (graphics state, paths,
            │             clips, duty-cycle dashes) → RGB over white
            └── (text/shadings/images: later phases)
```

Design rules that keep the app honest (full list in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)):

- **Iterative everywhere.** Page trees, outline walks and object references are
  traversed with explicit loops and visited-sets — never recursion. A PDF can
  be a million levels deep; the stack cannot be.
- **f64 geometry.** No float32 anywhere near page coordinates (a 381 km page
  with 0.1 mm detail overflows float32 precision).
- **Bounded everything.** Byte budgets on decompression, device-pixel caps on
  rendering, step caps on tree walks: malformed files degrade, they don't hang
  or OOM.
- **Tolerant parsing.** Malformed content is skipped, never fatal.

### Two rendering paths

| Path | Engine | Used for |
|---|---|---|
| GUI | MuPDF | faithful everyday rendering (AA, text, shadings, transparency) |
| `--arena` | tinta-engine first / MuPDF fallback (per-page selection) | the pdf-arena benchmark: engine survives documents that crash MuPDF; MuPDF keeps quality where the engine's v1 has gaps |

The arena selection is per page: documents with huge/degenerate page trees go
engine-first (MuPDF stack-overflows on them and a crash can't be caught);
content using operators the engine doesn't paint yet (shadings, text, images,
transparency groups) stays on MuPDF. Details in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#phase-3-engine-rasterizer-in-the-render-path--arena).

## Build from source

Requires a stable Rust toolchain (1.85+) and `libclang` (MuPDF's bindings
are generated with bindgen; on Windows install LLVM, or set `LIBCLANG_PATH`
to a directory containing `libclang.dll`).

```sh
cargo run --release -- path/to/file.pdf
```

MuPDF compiles from source on the first build (slow once, cached after);
the result is a single self-contained binary. Release builds use the
[mimalloc](https://crates.io/crates/mimalloc) allocator (cfg-gated off for
debug/test profiles due to an MSVC CRT mismatch with `mupdf-sys`).

The workspace tests cover both crates (including a 1M-level degenerate page
tree built synthetically, and the real `infinito` arena monster when present):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## Usage

```
tinta [file.pdf] [--page N] [--zoom N] [--theme light|dark|sepia]
```

Without a file, tinta reopens the last one (or shows the welcome screen with
the recent-files list).

Hidden bench mode for [pdf-arena](https://github.com/devruso-php-caca/pdf-arena):

```
tinta --arena FICHERO LADO_PX PREFIJO PAGINA [PAGINA...]
```

One open, each requested page drawn with its longest side at `LADO_PX` into
`PREFIJO_pN.ppm`, one JSON line per step on stdout. `scripts/bench_arena.py`
drives it against the monster corpus and scores reference MAE per page
([`docs/BENCH.md`](docs/BENCH.md), results in `docs/bench_last.json`).

## Keyboard

| Key | Action |
|---|---|
| `J` / `↓` / `PgDn` / `Space` | scroll down / next page(s) |
| `K` / `↑` / `PgUp` | scroll up / previous page(s) |
| `Home` / `End` / `g` / `G` | first / last page (`gg` also works) |
| `H` / `L` | previous / next page (book mode) |
| `D` / `U` | half page down / up |
| `n` / `N` | next / previous search hit |
| `/` or `Ctrl`/`Cmd`+`F` | find |
| `Ctrl`/`Cmd`+`O` | open file |
| `Ctrl`/`Cmd`+`C` | copy selection |
| `Ctrl`/`Cmd`+wheel, `+` / `-` / `0` | zoom |
| middle-drag | pan |
| `T` theme · `B` outline · `Esc` close overlay · `q` quit · `F11` fullscreen |

Full list: [`docs/KEYBINDINGS.md`](docs/KEYBINDINGS.md).

## The singularidad corpus

Tinta doubles as a stress-test lab: the [pdf-arena](https://github.com/devruso-php-caca/pdf-arena)
corpus ("singularidad") ships valid PDFs engineered to break viewers —
`fractal` (5^depth nested transparency groups), `abismo` (381 km page,
/UserUnit 75000), `gigapixel` (>2^31 pixels), `infinito` (1M-page degenerate
tree), `malla` (36M triangles), `babel` (10^84 pattern cells), `oraculo`
(per-pixel Mandelbrot in PostScript functions), `enigma` (Feistel-per-pixel),
`guiones` (10^13 sub-pixel dashes), `ovillo` (1M crossing edges), `cebolla`
(100k nested clips). The engine's lazy/iterative/bounded design targets
exactly these failure modes.

## CI / Releases

- `ci.yml`: build + test + clippy + fmt on Windows, Linux and macOS for every push/PR.
- `release.yml`: on `v*` tags, builds packaged binaries for the three
  platforms and publishes them as a GitHub Release (auto-generated notes).

## Roadmap

Phases 0–3 are done (arena hardening, own lazy parser, rasterizer + content
interpreter, engine in the render path, lazy GUI). Next up: engine text
rasterization, shadings and images, trapezoidal (area-exact) vertical AA,
dash subdivision and incremental clip masks — tracked in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## License

AGPL-3.0-or-later — see [LICENSE](LICENSE).

---

*This repository was built locally with Qwen 4 (the app itself contains no AI features).*