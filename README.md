# Folio

Minimalist, lightweight, cross-platform PDF reader. **Open the file, read, close.**

No telemetry. No accounts. No AI. No cluttered menus. No perceptible load times.

- **Engine:** [PDFium](https://pdfium.googlesource.com/pdfium/) (BSD-3-Clause, the Chromium PDF engine) via [`pdfium-render`](https://crates.io/crates/pdfium-render)
- **UI:** [egui/eframe](https://github.com/emilk/egui) (native, GPU-accelerated, HiDPI-aware)
- **Platforms:** Windows x64 · Linux x64/ARM64 (X11 + Wayland) · macOS (Apple Silicon + x64)
- **License:** MIT

## Status

Phase 0 — skeleton. Currently: open a PDF from the CLI, render the current
page (HiDPI-crisp), navigate pages, zoom. See `docs/` for architecture and
the phase plan.

## Build from source

Requires a stable Rust toolchain (1.85+).

```sh
# 1. Fetch a prebuilt PDFium library into third_party/pdfium/ (one-time)
bash scripts/fetch-pdfium.sh

# 2. Run
cargo run --release -- path/to/file.pdf
```

The app locates PDFium next to the executable, in `third_party/pdfium/`,
or via the `FOLIO_PDFIUM` environment variable.

## Keyboard (Phase 0 subset)

| Key | Action |
|---|---|
| `J` / `↓` / `PgDn` | next page(s) |
| `K` / `↑` / `PgUp` | previous page(s) |
| `Home` / `End` | first / last page |
| `Ctrl`/`Cmd` + wheel | zoom |

Full keybinding plan (Vim-style, search, fullscreen): `docs/KEYBINDINGS.md`.

## CI / Releases

- `ci.yml`: build + test on Windows, Linux and macOS for every push/PR.
- `release.yml`: on `v*` tags, builds packaged binaries for the three
  platforms as workflow artifacts (installers and notarization land in
  Phase 3).

## License

MIT — see [LICENSE](LICENSE).