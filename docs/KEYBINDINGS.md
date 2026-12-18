# Keybindings

Convention: `Ctrl` on Windows/Linux, `Cmd` on macOS (handled by
`src/input/mod.rs`).

## Implemented (Phase 0)

| Key | Action |
|---|---|
| `J` / `↓` | next page |
| `K` / `↑` | previous page |
| `PgDn` / `PgUp` | ±5 pages |
| `Home` / `End` | first / last page |
| `Ctrl`/`Cmd` + wheel | zoom in/out |

## Planned (Phase 1)

| Key | Action |
|---|---|
| `H` / `L` | scroll left/right (book mode) |
| `G` | jump to end; `gg` jump to start |
| `/` | find (with highlight + `n`/`N` next/prev) |
| `F` | fullscreen |
| `Ctrl`/`Cmd` + `O` | open file (native dialog) |
| `Ctrl`/`Cmd` + `+` / `-` / `0` | zoom in / out / fit width |
| `Ctrl`/`Cmd` + `W` | close window |
| `?` | show shortcut overlay |

## Planned (Phase 2)

| Key | Action |
|---|---|
| `Ctrl`/`Cmd` + `T` | new window |
| `Ctrl`/`Cmd` + highlight color keys | annotate |