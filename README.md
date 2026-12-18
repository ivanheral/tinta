# Tinta

Minimalist, lightweight, cross-platform PDF reader. **Open the file, read, close.**

No telemetry. No accounts. No AI. No cluttered menus. No perceptible load times.

- **Engine:** [MuPDF](https://mupdf.com/) (AGPL-3.0) via the [`mupdf`](https://crates.io/crates/mupdf) crate (statically linked)
- **UI:** [egui/eframe](https://github.com/emilk/egui) (native, GPU-accelerated, HiDPI-aware)
- **Platforms:** Windows x64 · Linux x64/ARM64 (X11 + Wayland) · macOS (Apple Silicon + x64)
- **License:** AGPL-3.0-or-later (MuPDF's license)

## Features

- Continuous scroll and book (spread) modes, with page virtualization: only
  visible pages are rendered, kept in an LRU texture cache.
- Outline (bookmarks) panel, incremental full-text search with highlighting
  and whole-word option, drag text selection with clipboard copy.
- Vim-style keyboard navigation, zoom (fit-width / percent), light/dark/sepia
  themes plus a night filter.
- Drag & drop a PDF onto the window, or open from the centered button / CLI.
- Remembers page, zoom and theme per file; recent-files list.

## Build from source

Requires a stable Rust toolchain (1.85+) and `libclang` (MuPDF's bindings
are generated with bindgen; on Windows install LLVM, or set `LIBCLANG_PATH`
to a directory containing `libclang.dll`).

```sh
cargo run --release -- path/to/file.pdf
```

MuPDF compiles from source on the first build (slow once, cached after);
the result is a single self-contained binary.

## Usage

```
tinta [file.pdf] [--page N] [--zoom N] [--theme light|dark|sepia]
```

Without a file, tinta reopens the last one (or shows the welcome screen with
the recent-files list).

Hidden bench mode for [pdf-arena](https://github.com/devruso-php-caca/pdf-arena):
`tinta --arena FICHERO LADO_PX PREFIJO PAGINA [PAGINA...]`.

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

Full list: `docs/KEYBINDINGS.md`.

## CI / Releases

- `ci.yml`: build + test + clippy + fmt on Windows, Linux and macOS for every push/PR.
- `release.yml`: on `v*` tags, builds packaged binaries for the three
  platforms and publishes them as a GitHub Release (auto-generated notes).

## License

AGPL-3.0-or-later — see [LICENSE](LICENSE).

---

*This repository was built locally with Qwen 4 (the app itself contains no AI features).*