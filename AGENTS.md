# AGENTS.md — Guía de proyecto y agentes para `tinta`

`tinta` es un lector de PDF minimalista en Rust (`egui`/`eframe` + `mupdf` + `tinta-engine` en Rust puro).

## Comandos principales
- Compilar y probar todo el workspace: `cargo test --workspace`
- Linter y formato: `cargo clippy --workspace --all-targets` y `cargo fmt --check`
- Compilar release: `cargo build --release`
- Benchmark contra `pdf-arena`: `python scripts/bench_arena.py --todos --referencias --puerta` (requiere `../pdf-arena` o `--pdf-arena <DIR>`)

## Reglas críticas de arquitectura
- **Contrato estricto de `tinta-engine` (`engine/`):** nunca ignorar ni aproximar silenciosamente operadores, espacios de color, fuentes, modos de mezcla, máscaras o filtros no soportados. Si algo no está implementado conforme a ISO 32000-1, devolver `Err(UnsupportedFeature)` para activar el fallback a MuPDF (`src/pdf/mod.rs`), salvo en árboles de páginas enormes donde MuPDF haría *stack overflow*.
- **Sin hacks anti-Goodhart:** todas las optimizaciones deben ser ingeniería PDF de propósito general (nunca detectar PDFs del benchmark ni hardcodear casos de `pdf-arena`).
- **Acotación hostil:** toda entrada de archivo debe respetar límites estrictos de memoria, profundidad de recursión/anidamiento y descompresión.

## Agentes especialistas y Skills del repositorio
Este repositorio define **4 especialistas** en `.agents/agents/` y **4 skills portables** (estándar `agentskills.io`) en `.agents/skills/`:

| Especialista | Archivo de rol | Skill asociada | Ámbito |
|---|---|---|---|
| `arena-strategist` | `.agents/agents/arena-strategist.md` | `.agents/skills/tinta-arena-benchmark/SKILL.md` | Ranking `pdf-arena`, fórmula multiplicativa y matriz ROI |
| `engine-architect` | `.agents/agents/engine-architect.md` | `.agents/skills/tinta-engine-dev/SKILL.md` | Rendimiento, SIMD, paralelismo, RSS y precisión de `tinta-engine` |
| `conformity-stability-auditor` | `.agents/agents/conformity-stability-auditor.md` | `.agents/skills/tinta-conformity-audit/SKILL.md` | ISO 32000-1, multiplicador (`Corrientes` × `Reales`), fallback estricto y *fuzzing*/hostiles |
| `reader-ux-architect` | `.agents/agents/reader-ux-architect.md` | `.agents/skills/tinta-reader-ux/SKILL.md` | Latencia interactiva, adaptador `--arena`, caché, visor `egui` y CI |

### Uso en Antigravity (`agy`) y en Hermes Agent
- **Antigravity:** descubre automáticamente `.agents/agents/*.md` (`/agents`, `invoke_subagent`) y `.agents/skills/*/SKILL.md`.
- **Hermes Agent:** descubre este `AGENTS.md` y `.agents/skills/*/SKILL.md`. Cuando necesites delegar trabajo paralelo o especializado con `delegate_task`, lee el archivo correspondiente en `.agents/agents/<especialista>.md` e incluye sus instrucciones y restricciones en el contexto de `delegate_task`.
