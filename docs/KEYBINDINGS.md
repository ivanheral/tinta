# Keybindings

Convention: `Ctrl` on Windows/Linux, `Cmd` on macOS (handled by
`src/input/mod.rs`).

## Implemented

| Key | Action |
|---|---|
| `J` / `↓` | scroll down one line |
| `K` / `↑` | scroll up one line |
| `PgDn` / `Space` | half-viewport down (+2 pages in book mode) |
| `PgUp` | half-viewport up (-2 pages in book mode) |
| `H` / `L` | previous / next page (book mode) |
| `D` / `U` | half viewport down / up |
| `Home` / `End` | first / last page |
| `g` / `G` | jump to start / end (`gg` = start, vim-style) |
| `/` or `Ctrl`/`Cmd`+`F` | open search bar |
| `n` / `N` | next / previous search hit (Shift+N also works) |
| `Ctrl`/`Cmd`+`O` | open file (native dialog) |
| `Ctrl`/`Cmd`+`C` | copy selected text |
| `Esc` | close search bar / clear selection |
| `Ctrl`/`Cmd` + wheel | zoom in / out |
| `Ctrl`/`Cmd`+`+` / `-` / `0` | zoom in / out / fit width |
| middle-button drag | pan the view |
| `T` | cycle theme (light → dark → sepia) |
| `B` | toggle outline panel |
| `q` | close window |
| `F11` | toggle fullscreen |

Mouse: drag to select text; drop a PDF anywhere on the window to open it;
the status bar has a "goto" page field and a Night filter toggle; the search
bar has a whole-word toggle.

## Planned (Phase 2+)

| Key | Action |
|---|---|
| `Ctrl`/`Cmd`+`T` | new window |
| `:` | command mode |
| `?` | shortcut overlay |
| `Ctrl`/`Cmd` + highlight color keys | annotate |