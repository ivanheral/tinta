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

## Known limitations

Two monsters stay out of reach at the 300 s / 1000 px limit, for structural
(not incidental) reasons:

- **cebolla** — 100k nested circular clips, each with a full-page fill under
  it. The clip intersection costs O(area) per clip (~33k page-equivalents of
  mask AND / zeroing / blend), which measures ~658 s real. Tried and rejected:
  fused clip-AND+blend + integer blend (805→658 s); SIMD clip-AND via split
  passes (no gain — splitting breaks the memory locality the fusion won);
  exact-area trapezoidal AA (5× slower). Crossing 300 s would require SIMD on
  the interleaved RGB blend itself — many hours of unsafe intrinsics for an
  estimated ~300-400 s, i.e. still not reliably under. Documented limitation.
- **fractal** — deeply nested patterns; TIMEOUT for every engine in the arena
  table (tinta, mupdf, ghostscript, poppler, sumatrapdf). An outlier the whole
  field fails, not tinta-specific.

Also note **ovillo** passes on time (13 s) but at MAE 130: its million-edge
weave falls back to centre sampling (exact-area AA on 1M edges is O(edges ×
active), far too slow), so its tone is coarser than the MuPDF reference.

## Resultados automáticos (bench_arena.py)

<!-- BENCH:AUTO:INICIO -->

| monstruo | sesión | páginas | estado | tinta | RSS | CPU | MAE vs ref | meta |
|---|---|---|---|---|---|---|---|---|
| fractal | portada | 1 | TIMEOUT | 300.070 s | 60 MB | 278.30 s | - | ✗ ✗ |
| gigapixel | portada | 1 | OK | 50.569 s | 6903 MB | 46.36 s | - | ✗ ✗ |
| abismo | portada | 1 | OK | 26.757 s | 1245 MB | 23.89 s | - | ✗ ✗ |
| malla | portada | 1 | OK | 22.929 s | 981 MB | 21.08 s | - | ✗ ✗ |
| infinito | portada | 1 | OK | 0.003 s | 752 MB | 0.88 s | - | ✓ ✗ |
| babel | portada | 1 | OK | 0.012 s | 16 MB | 0.05 s | 103.21 (max 255) | ✗ ✓ |
| oraculo | portada | 1 | OK | 62.982 s | 21 MB | 60.48 s | 3.608 (max 255) | ✗ ✓ |
| firmamento | portada | 1 | OK | 182.617 s | 25 MB | 176.25 s | 14.926 (max 255) | ✗ |
| enigma | portada | 1 | OK | 296.784 s | 47 MB | 283.80 s | 70.477 (max 255) | ✗ |
| guiones | portada | 1 | OK | 8.474 s | 17 MB | 7.91 s | 15.296 (max 175) | ✗ |
| ovillo | portada | 1 | OK | 15.375 s | 210 MB | 14.06 s | 129.988 (max 255) | ✗ |
| cebolla | portada | 1 | TIMEOUT | 300.023 s | 162 MB | 270.05 s | - | ✗ ✗ |
| infinito | aleatoria | 982335 | OK | 12.554 s | 915 MB | 13.16 s | - | ✗ ✗ |
| infinito | honda | 999999 | OK | 12.889 s | 914 MB | 13.52 s | - | ✗ ✗ |
| babel | zoom | 2 | OK | 0.006 s | 16 MB | 0.02 s | 154.25 (max 254) | ✓ ✓ |

<!-- BENCH:AUTO:FIN -->

lado 1000 px, límite 300 s, semilla 860008013.
