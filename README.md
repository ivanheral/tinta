# Tinta

Minimalist, lightweight, cross-platform PDF reader. **Open the file, read, close.**

No telemetry. No accounts. No AI. No cluttered menus. No perceptible load times.

- **Rendering engine:** [MuPDF](https://mupdf.com/) (AGPL-3.0) via the [`mupdf`](https://crates.io/crates/mupdf) crate (statically linked)
- **Own parser/rasterizer:** [`tinta-engine`](engine/) — a lazy, iterative PDF parser and coverage rasterizer written from scratch in pure Rust (no MuPDF), handling everyday vector/text/shading/image/transparency content as well as huge/degenerate documents
- **UI:** [egui/eframe](https://github.com/emilk/egui) (native, GPU-accelerated, HiDPI-aware)
- **Platforms:** Windows x64 · Linux x64/ARM64 (X11 + Wayland) · macOS (Apple Silicon + x64)
- **License:** AGPL-3.0-or-later (MuPDF's license)

## Why

Most PDF readers are either feature-bloated (tabs, accounts, sync, ads) or
rendering wrappers around one big C library with no path forward when that
library chokes. Tinta aims at the middle: a fast, native-feeling reader whose
core has *two* engines — an own lazy parser + rasterizer (`tinta-engine`) that
survives documents designed to break viewers (million-page trees, 381 km pages,
sub-pixel dash patterns, 100k nested clips, PostScript shaders), and MuPDF as
a seamless fallback for features outside the native engine. See
[`docs/DECISIONS.md`](docs/DECISIONS.md) for the reasoning behind each choice.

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
tinta/                 the app (egui/eframe UI, MuPDF fallback, arena mode)
├── src/
│   ├── main.rs        CLI entry
│   ├── lib.rs         app wiring
│   ├── app.rs         viewer state, lazy huge-doc layout, texture cache
│   ├── layout.rs      continuous-scroll & book-mode page layout
│   ├── input/mod.rs   keyboard/mouse/wheel handling
│   ├── ui/mod.rs      egui panels (toolbar, outline, search, welcome)
│   ├── pdf/mod.rs     PdfDoc: tinta-engine + MuPDF fallback/render selection
│   ├── arena.rs       hidden pdf-arena bench mode (`--arena`)
│   ├── config/mod.rs  per-file state + recent files
│   ├── outline.rs     outline flattening
│   ├── search.rs      incremental full-text search
│   └── theme.rs       light/dark/sepia themes & accents
└── engine/            tinta-engine crate (pure Rust, no MuPDF)
    └── src/
        ├── lib.rs     public Doc facade & page bundle assembly
        ├── error.rs   error types (including UnsupportedFeature fallback)
        ├── file.rs    startxref / trailer / xref chain location
        ├── xref.rs    classic xref tables + xref streams
        ├── lex.rs     tokenizer (values, names, arrays, dicts)
        ├── store.rs   object store: streams, object streams, LRU cache
        ├── pages.rs   iterative page tree, inherited attributes, metrics
        ├── content.rs /Contents extraction (+ filter chains)
        ├── decompress.rs  flate/ASCII85/ASCIIHex/RunLength/predictors with byte budgets
        ├── font.rs    embedded font loading & glyph metrics/outlines
        ├── gstate.rs  ExtGState, blend modes, alpha, soft masks
        ├── ocg.rs     Optional Content Groups (/OCG, /OCMD, /OCProperties)
        ├── pattern.rs tiling (Type 1) and shading (Type 2) patterns
        ├── shade.rs   Type 1 (function), axial, radial & mesh shadings
        ├── xobject.rs Form & Image XObjects (streaming & bounded pre-decode)
        └── raster/
            ├── mod.rs    row-swept coverage rasterizer & incremental clip intersection
            ├── func.rs   PDF functions (Type 0/2/3/4) + SIMD, Brent cycles & AVX2 Feistel
            └── interp.rs content-stream interpreter (paths, clips, dashes, text,
                          shadings, patterns, images, transparency groups, knockout)
```

Design rules that keep the app honest (full list in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)):

- **Iterative everywhere.** Page trees, outline walks and object references are
  traversed with explicit loops and visited-sets — never recursion. A PDF can
  be a million levels deep; the stack cannot be.
- **f64 geometry.** No float32 anywhere near page coordinates (a 381 km page
  with 0.1 mm detail overflows float32 precision).
- **Bounded everything.** Byte budgets on decompression, device-pixel caps on
  rendering, clip-stack memory caps, step caps on tree walks: malformed files
  degrade cleanly, they don't hang or OOM.
- **Tolerant parsing.** Malformed content is skipped, never fatal.

### Two rendering paths

| Path | Engine | Used for |
|---|---|---|
| GUI | MuPDF (with `tinta-engine` for structural / huge-doc paths) | faithful everyday rendering and huge-document navigation |
| `--arena` | `tinta-engine` first / MuPDF fallback (per-page selection) | the pdf-arena benchmark: engine renders paths, clips, sub-pixel dashes, text, images/`/SMask`, OCG/OCMD, patterns (Type 1 & 2), shadings (Type 1/2/3/mesh), PostScript functions, isolated groups, page transparency and `FillStroke` knockout; MuPDF handles remaining unsupported features (never deep/cyclic page trees) |

Details in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#phase-3-engine-rasterizer-in-the-render-path--arena).

## Build from source

Requires a stable Rust toolchain (1.89+ for `tinta-engine`, 1.85+ for the app)
and `libclang` (MuPDF's bindings are generated with bindgen; on Windows install
LLVM, or set `LIBCLANG_PATH` to a directory containing `libclang.dll`).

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

Without a file, Tinta reopens the last one (or shows the welcome screen with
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
(per-pixel Mandelbrot in PostScript functions), `firmamento` (Burning Ship
shader), `enigma` (100k-round Feistel-per-pixel), `guiones` (10^13 sub-pixel
dashes), `ovillo` (1M crossing edges), `cebolla` (nested clips with full-page
fills). The engine's lazy/iterative/bounded design targets exactly these
failure modes.

## CI / Releases

- `ci.yml`: build + test + clippy + fmt on Windows, Linux and macOS for every push/PR.
- `release.yml`: on `v*` tags, builds packaged binaries for the three
  platforms and publishes them as a GitHub Release (auto-generated notes).

## Status & Roadmap

`tinta-engine` now renders paths, clips (with incremental span intersection and
deferred opaque interior fills), sub-pixel duty-cycle dashes, embedded fonts,
axial/radial/mesh/Type 1 shadings, tiling & shading patterns (Type 1 & 2),
streaming and bounded pre-decoded images with `/SMask`, Optional Content Groups
(`/OCG`/`/OCMD`), isolated Form XObject caching, page-level transparency groups
and `FillStroke` knockout compositing, plus SIMD/Brent-cycle/AVX2 evaluation
for PostScript Type 4 functions.

Local Windows x64 verification (`v0.5.0`, release LTO, seed `860008013`, 90 s limit):
- **Conformity:** `95 / 99` (4 JBIG2 failures inside MuPDF)
- **Hostile stability:** `136 / 142` (5 MuPDF codec OOMs + `tj_diminuto`)
- **Monsters:** `17 / 17` sessions `ok` (0 timeouts, 0 errors, 0 OOMs) — including
  `fractal` (`0.28 s`), `oraculo` (`7.80 s`, MAE `2.88` @1008 px), `firmamento`
  (`1.77 s`), `enigma` (`3.47 s`), `cebolla` (`26.85 s`), `guiones` (`2.35 s`),
  and `infinito` (`1.02 s` portada / `10.22 s` aleatoria / `10.36 s` honda).

*(Local Windows numbers are not directly comparable to pdf-arena's Apple M1 Pro
leaderboard; official scores are measured by pdf-arena itself.)*

Remaining gaps (handled by MuPDF fallback or tracked for future work): JBIG2
decoding, full JPX/progressive codec limits, and exact-area trapezoidal AA on
million-edge weaves — see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## License

AGPL-3.0-or-later — see [LICENSE](LICENSE).

---

*This repository was built locally with Qwen 4 (the app itself contains no AI features).*