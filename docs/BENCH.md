# Benchmark: tinta vs pdf-arena

Local measurement of tinta against the [pdf-arena](https://github.com/devruso-php-caca/pdf-arena)
"singularity" monsters, following the arena's rules: longest side at 1000 px,
5-minute limit per test, one process per test, seed `860008013` (the published
round's seed, so the PDFs are byte-identical).

Reproduce with (needs the arena cloned next to this repo, default `../pdf-arena`):

```
python scripts/bench_arena.py
```

The script generates the cheap monsters, runs `tinta --arena` per monster
(release build), and prints the comparison table below against the published
round's readers (`medir/resultados.jsonl`).

## Results — portada (page 1), 2026-12-19

tinta 0.2.0, release build (LTO), measured on Windows x64. The reference
numbers come from the published round on an Apple M1 Pro 32 GB — different
hardware, so read the table as engine-family comparison, not absolute speed.
TIMEOUT = did not finish in 300 s.

| monster     | tinta   | mupdf   | ghostscript | pdfium  | poppler | pdfjs   | sumatrapdf |
|-------------|---------|---------|-------------|---------|---------|---------|------------|
| fractal     | TIMEOUT | TIMEOUT | TIMEOUT     | OOM     | TIMEOUT | OOM     | TIMEOUT    |
| babel       | TIMEOUT | TIMEOUT | 0.02 s      | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT    |
| oraculo     | 33.9 s  | 37.7 s  | TIMEOUT     | TIMEOUT | TIMEOUT | TIMEOUT | 37.0 s     |
| firmamento  | 97.5 s  | 111.3 s | 0.01 s      | TIMEOUT | 0.00 s  | TIMEOUT | 109.3 s    |
| guiones     | 0.30 s  | 0.27 s  | 0.18 s      | 0.05 s  | TIMEOUT | 0.08 s  | 0.33 s     |
| ovillo      | 238.1 s | 225.0 s | TIMEOUT     | 2.1 s   | 62.9 s  | 267.3 s | 225.0 s    |

Scope: the six cheap monsters only (~8.7 MB total). The heavy ones (gigapixel,
abismo, malla, infinito) need gigabytes of disk and were skipped.

## babel zoom (page 2, × 10²⁰)

tinta exits with an error event: MuPDF tries to malloc ~4.5 PB for the
transformed page and fails (same failure mode as sioyek's arena result; the
mupdf reference guards it with "Overly large image", and most other readers
pass). Known tinta limitation: extreme zoom transforms reach MuPDF unclamped.

## Findings

- tinta sits in the same class as the MuPDF-based readers: faster than the
  mupdf reference on oraculo and firmamento, slightly slower on ovillo, same
  timeouts on fractal and babel (nested patterns / 10²⁰ zoom defeat every
  MuPDF-based reader here).
- The `--arena` mode is tinta's own adapter for the arena protocol (JSON
  events + PPM P6), documented in the README; the arena registers tinta via
  `cargo install --git --tag v0.2.0` (no separate adapter code).

## Resultados automáticos (bench_arena.py)

<!-- BENCH:AUTO:INICIO -->

| monstruo | sesión | páginas | estado | tinta | RSS | CPU | MAE vs ref | meta |
|---|---|---|---|---|---|---|---|---|
| fractal | portada | 1 | TIMEOUT | 300.068 s | 61 MB | 290.41 s | - | ✗ ✗ |
| babel | portada | 1 | OK | 0.020 s | 18 MB | 0.05 s | 103.21 (max 255) | ✗ ✓ |
| oraculo | portada | 1 | OK | 60.311 s | 22 MB | 59.06 s | 3.608 (max 255) | ✗ ✓ |
| firmamento | portada | 1 | OK | 185.794 s | 26 MB | 178.45 s | 14.926 (max 255) | ✗ |
| guiones | portada | 1 | OK | 0.600 s | 16 MB | 0.64 s | 52.28 (max 233) | ✗ |
| ovillo | portada | 1 | OK | 15.523 s | 212 MB | 15.20 s | 51.384 (max 229) | ✗ |

<!-- BENCH:AUTO:FIN -->

lado 1000 px, límite 300 s, semilla 860008013.
