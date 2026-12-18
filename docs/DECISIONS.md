# Decisions

## ADR-0001: PDF engine = PDFium

- **Decision:** render with PDFium (BSD-3-Clause) via `pdfium-render`.
- **Why:** Chromium-grade fidelity for LaTeX papers, vectors and embedded
  fonts; license compatible with the repo's MIT; prebuilt binaries available
  for all target platforms (`bblanchon/pdfium-binaries`), so CI never
  compiles C++.
- **Rejected:** MuPDF (AGPL-3.0 — contaminates an MIT repo), Poppler
  (GPL-2.0+), PDF.js (would require a webview — fails the RAM budget).
- **Revision (2026-12-18):** migrated to MuPDF via the `mupdf` crate at the
  maintainer's direction — single static binary, no CI fetch step; the AGPL
  trade-off was accepted explicitly (see ADR-0003 revision).

## ADR-0002: UI = egui/eframe (native, GPU)

- **Decision:** immediate-mode GUI with the `glow` backend (eframe default).
- **Why:** tiny binary, fast cold start, one language for app + engine glue,
  HiDPI handled by winit, works on X11/Wayland/Windows/macOS without
  per-OS UI code.
- **Trade-off:** Wayland support through winit is functional but less
  battle-tested than X11; re-evaluate if fractional-scaling issues appear.

## ADR-0003: License = MIT

- All dependencies must be MIT/Apache/BSD/ISC/Z-lib compatible. PDFium
  (BSD-3) and egui (MIT) comply. Any future dependency is checked against
  this rule before adoption.
- **Revision (2026-12-18):** relicensed MIT → AGPL-3.0-or-later following
  the MuPDF migration; dependencies must now be AGPL-compatible.

## ADR-0004: Persistence = plain JSON in OS config dir

- `state.json` under the standard config directory (AppData / XDG /
  Application Support) via the `directories` crate. Human-readable,
  diffable, no DB dependency. SQLite only if requirements outgrow JSON.

## ADR-0005: No telemetry, ever

- Product philosophy: "open the file, read, close". No analytics, no crash
  reporting, no network access at runtime. The only network use in the whole
  project is the dev/CI script that downloads PDFium binaries (removed with
  the MuPDF migration — nothing in the project touches the network now).