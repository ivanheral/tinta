//! Row-swept coverage rasterizer (Phase 2 core of `tinta-engine`).
//!
//! Device space is y-down (PDF device convention, see docs/ARCHITECTURE.md).
//! v1: sorted-edge active set, per-scanline crossings, and **exact
//! horizontal (sub-pixel) span coverage**; vertical inclusion is sampled at
//! pixel centers. Curves are flattened to segments by the caller. The
//! area-exact trapezoidal refinement (full 2D analytic AA) lands on top of
//! this sweep; the dash duty-cycle, incremental clip and culling subsystems
//! of Phase 2 build on the same structures.

pub mod func;
pub mod interp;

use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FillRule {
    Nonzero,
    EvenOdd,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// Device-space subpath. The caller appends closing segments for closed
/// shapes (the content interpreter does that when it consumes `h`).
#[derive(Clone, Debug, Default)]
pub struct SubPath {
    pub pts: Vec<Point>,
}

impl SubPath {
    pub fn new(pts: Vec<Point>) -> Self {
        Self { pts }
    }
}

/// Directed edge normalized to (ymin..ymax) with x at both ends.
#[derive(Clone, Copy)]
struct Edge {
    ymin: f64,
    ymax: f64,
    x0: f64,
    x1: f64,
    /// +1 when the edge runs upward (y increasing), -1 downward.
    dir: i32,
}

/// Coverage buffer: one byte per pixel, 0..=255.
#[derive(Clone, Debug)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    cov: Vec<u8>,
}

impl Raster {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            cov: vec![0; width as usize * height as usize],
        }
    }

    pub fn coverage(&self) -> &[u8] {
        &self.cov
    }

    pub fn coverage_mut(&mut self) -> &mut [u8] {
        &mut self.cov
    }

    pub fn coverage_at(&self, x: u32, y: u32) -> u8 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        self.cov[y as usize * self.width as usize + x as usize]
    }
}

/// Vertical sampling per pixel row. `SAMPLES=1` = center sampling (the
/// dense-weave case — ovillo — measures closest to the reference here; 4-
/// sample supersampling averaged wildly-divergent sub-scanline windings and
/// drifted ~2.5x further from MuPDF). Analytic (trapezoidal) AA is the
/// roadmap item that would close the gap without the speed cost.
const SAMPLES: usize = 1;

/// Active edge for incremental scanline sweep (`x` updated by `dx_dy` per row).
#[derive(Clone, Copy)]
struct ActiveEdge {
    ymax: f64,
    x: f64,
    dx_dy: f64,
    dir: i32,
}

/// Reusable scratch buffers for bounded rasterization (avoids per-paint heap allocations).
#[derive(Default)]
pub struct RasterScratch {
    edges: Vec<Edge>,
    local: Vec<Edge>,
    active: Vec<ActiveEdge>,
    crossings: Vec<(f64, i32)>,
    rowcov: Vec<f32>,
    pub cov: Vec<u8>,
}

fn par_threads() -> usize {
    static PAR: OnceLock<usize> = OnceLock::new();
    *PAR.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

/// Minimum rows per thread; below that the work stays on one thread (the
/// spawn cost dominates small sweeps — cebolla's late clips and guiones'
/// thin bands never pay for it).
const PAR_ROWS_PER_THREAD: usize = 64;

/// Split rows `[y0, y1)` of a strided buffer (row width `w`) into bands and
/// apply `f(row_start, band)` to each band. Bands touch disjoint rows, so
/// they run on rayon's **persistent** global pool (no per-call thread spawn);
/// small work stays sequential. The result is deterministic: each row depends
/// only on the edges/pixels it covers and its band index, never on scheduling.
pub(crate) fn row_bands<T: Send>(
    data: &mut [T],
    y0: usize,
    y1: usize,
    w: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    use rayon::prelude::*;
    let rows = y1.saturating_sub(y0);
    if rows == 0 || w == 0 {
        return;
    }
    let par = par_threads();
    let threads = par.min(rows / PAR_ROWS_PER_THREAD);
    if threads < 2 {
        f(y0, &mut data[y0 * w..y1 * w]);
        return;
    }
    let band = rows.div_ceil(threads);
    // par_chunks_mut yields ceil(rows/band) <= threads chunks, in order; the
    // row start is derived from the chunk index, so output is scheduling-proof.
    data[y0 * w..y1 * w]
        .par_chunks_mut(band * w)
        .enumerate()
        .for_each(|(i, part)| f(y0 + i * band, part));
}

/// Like `row_bands`, over TWO parallel buffers with their own row strides
/// (color stride `w1`, e.g. 3*width for RGB; alpha stride `w2` = width):
/// the same band split, the closure receives both bands of one row range.
/// Used by the isolated-transparency-group paint paths, where every
/// composite step must update the alpha channel alongside the color.
#[allow(clippy::type_complexity)]
pub(crate) fn row_bands2<T: Send>(
    data: &mut [T],
    data2: &mut [T],
    y0: usize,
    y1: usize,
    w1: usize,
    w2: usize,
    f: &(dyn Fn(usize, &mut [T], &mut [T]) + Sync),
) {
    use rayon::prelude::*;
    let rows = y1.saturating_sub(y0);
    if rows == 0 || w1 == 0 || w2 == 0 {
        return;
    }
    let par = par_threads();
    let threads = par.min(rows / PAR_ROWS_PER_THREAD);
    if threads < 2 {
        f(
            y0,
            &mut data[y0 * w1..y1 * w1],
            &mut data2[y0 * w2..y1 * w2],
        );
        return;
    }
    let band = rows.div_ceil(threads);
    data[y0 * w1..y1 * w1]
        .par_chunks_mut(band * w1)
        .zip(data2[y0 * w2..y1 * w2].par_chunks_mut(band * w2))
        .enumerate()
        .for_each(|(i, (p1, p2))| f(y0 + i * band, p1, p2));
}

/// Sweep scanlines `[ra, rb)` against `edges` (sorted by `ymin`) using an
/// incremental Active Edge Table and emit ONLY maximal spans (`inside` transitions).
/// `bx0..bx1` is the pixel column window `[bx0, bx1)` in `band` (`stride = bx1 - bx0`).
#[allow(clippy::too_many_arguments)]
fn sweep_band_window(
    edges: &[Edge],
    ra: u32,
    rb: u32,
    bx0: usize,
    bx1: usize,
    dx0: f64,
    dx1: f64,
    rule: FillRule,
    band: &mut [u8],
    local: &mut Vec<Edge>,
    active: &mut Vec<ActiveEdge>,
    crossings: &mut Vec<(f64, i32)>,
    rowcov: &mut Vec<f32>,
) {
    let bw = bx1.saturating_sub(bx0);
    if bw == 0 || ra >= rb {
        return;
    }
    let y_lo = ra as f64 + 0.5 / SAMPLES as f64;
    let y_hi = (rb - 1) as f64 + (SAMPLES as f64 - 0.5) / SAMPLES as f64;
    local.clear();
    local.extend(
        edges
            .iter()
            .copied()
            .filter(|e| e.ymin <= y_hi && e.ymax > y_lo),
    );
    active.clear();
    let mut idx = 0;
    if rowcov.len() < bw {
        rowcov.resize(bw, 0.0);
    }
    let rowcov = &mut rowcov[..bw];

    for row in ra..rb {
        rowcov.fill(0.0);
        for k in 0..SAMPLES {
            let yc = row as f64 + (k as f64 + 0.5) / SAMPLES as f64;
            while idx < local.len() && local[idx].ymin <= yc {
                let e = local[idx];
                idx += 1;
                if e.ymax > yc {
                    let dy = e.ymax - e.ymin;
                    let dx_dy = if dy > 0.0 { (e.x1 - e.x0) / dy } else { 0.0 };
                    let x = e.x0 + (yc - e.ymin) * dx_dy;
                    active.push(ActiveEdge {
                        ymax: e.ymax,
                        x,
                        dx_dy,
                        dir: e.dir,
                    });
                }
            }
            active.retain(|e| e.ymax > yc);
            if active.is_empty() {
                continue;
            }
            crossings.clear();
            for ae in active.iter_mut() {
                crossings.push((ae.x, ae.dir));
                ae.x += ae.dx_dy / SAMPLES as f64;
            }
            if crossings.len() <= 64 {
                for i in 1..crossings.len() {
                    let mut j = i;
                    while j > 0 && crossings[j - 1].0 > crossings[j].0 {
                        crossings.swap(j - 1, j);
                        j -= 1;
                    }
                }
            } else {
                crossings.sort_unstable_by(|a, b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            let mut winding: i32 = 0;
            let mut was_inside = false;
            let mut span_start = 0.0f64;
            for &(x, dir) in crossings.iter() {
                winding += dir;
                let now_inside = match rule {
                    FillRule::Nonzero => winding != 0,
                    FillRule::EvenOdd => winding % 2 != 0,
                };
                if !was_inside && now_inside {
                    span_start = x;
                } else if was_inside && !now_inside {
                    accumulate_span_offset(rowcov, bx0, span_start, x, dx0, dx1);
                }
                was_inside = now_inside;
            }
        }
        let base = (row - ra) as usize * bw;
        for x in 0..bw {
            band[base + x] = (rowcov[x] * 255.0 / SAMPLES as f32).round().min(255.0) as u8;
        }
    }
}

/// Bounded bbox rasterization into `scratch.cov` (dimensions `(rx1 - rx0) x (ry1 - ry0)`).
/// Returns `Some((rx0, ry0, rx1, ry1))` when non-empty, or `None` when clipped/empty.
pub fn render_region_bbox(
    sp: &[SubPath],
    width: u32,
    height: u32,
    rule: FillRule,
    bounds: Option<(f64, f64, f64, f64)>,
    scratch: &mut RasterScratch,
) -> Option<(usize, usize, usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let (dx0, dy0, dx1, dy1) = bounds.unwrap_or((0.0, 0.0, width as f64, height as f64));
    let dx0 = dx0.max(0.0);
    let dy0 = dy0.max(0.0);
    let dx1 = dx1.min(width as f64);
    let dy1 = dy1.min(height as f64);
    if dx1 <= dx0 || dy1 <= dy0 {
        return None;
    }
    let rx0 = (dx0.floor() as i64).max(0) as usize;
    let ry0 = (dy0.floor() as i64).max(0) as usize;
    let rx1 = (dx1.ceil() as i64).min(width as i64) as usize;
    let ry1 = (dy1.ceil() as i64).min(height as i64) as usize;
    let bw = rx1.saturating_sub(rx0);
    let bh = ry1.saturating_sub(ry0);
    if bw == 0 || bh == 0 {
        return None;
    }

    scratch.edges.clear();
    let mut ex0 = f64::INFINITY;
    let mut ey0 = f64::INFINITY;
    let mut ex1 = f64::NEG_INFINITY;
    let mut ey1 = f64::NEG_INFINITY;
    for sub in sp {
        let n = sub.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n - 1 {
            push_edge(&mut scratch.edges, sub.pts[i], sub.pts[i + 1]);
        }
    }
    scratch.edges.retain(|e| {
        if e.ymax > dy0 && e.ymin < dy1 {
            ex0 = ex0.min(e.x0.min(e.x1));
            ex1 = ex1.max(e.x0.max(e.x1));
            ey0 = ey0.min(e.ymin);
            ey1 = ey1.max(e.ymax);
            true
        } else {
            false
        }
    });
    if scratch.edges.is_empty() {
        return None;
    }
    // Tighten raster window to the actual active edges' bounding box (massive
    // win for thin horizontal/vertical lines like `guiones`).
    let dx0 = dx0.max(ex0);
    let dy0 = dy0.max(ey0);
    let dx1 = dx1.min(ex1);
    let dy1 = dy1.min(ey1);
    if dx1 <= dx0 || dy1 <= dy0 {
        return None;
    }
    let rx0 = (dx0.floor() as i64).max(0).max(rx0 as i64) as usize;
    let ry0 = (dy0.floor() as i64).max(0).max(ry0 as i64) as usize;
    let rx1 = (dx1.ceil() as i64).min(width as i64).min(rx1 as i64) as usize;
    let ry1 = (dy1.ceil() as i64).min(height as i64).min(ry1 as i64) as usize;
    let bw = rx1.saturating_sub(rx0);
    let bh = ry1.saturating_sub(ry0);
    if bw == 0 || bh == 0 {
        return None;
    }
    if scratch.edges.len() >= 4096 {
        use rayon::prelude::*;
        scratch.edges.par_sort_unstable_by(|a, b| {
            a.ymin
                .partial_cmp(&b.ymin)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    } else {
        scratch.edges.sort_unstable_by(|a, b| {
            a.ymin
                .partial_cmp(&b.ymin)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let total = bw * bh;
    scratch.cov.resize(total, 0);
    scratch.cov.fill(0);

    let edges = &scratch.edges;
    let par = par_threads();
    let threads = if edges.len() >= 512 {
        par.min(bh / PAR_ROWS_PER_THREAD)
    } else {
        1
    };
    if threads < 2 {
        sweep_band_window(
            edges,
            ry0 as u32,
            ry1 as u32,
            rx0,
            rx1,
            dx0,
            dx1,
            rule,
            &mut scratch.cov,
            &mut scratch.local,
            &mut scratch.active,
            &mut scratch.crossings,
            &mut scratch.rowcov,
        );
    } else {
        use rayon::prelude::*;
        let band_rows = bh.div_ceil(threads);
        scratch
            .cov
            .par_chunks_mut(band_rows * bw)
            .enumerate()
            .for_each(|(i, part)| {
                let ra = ry0 + i * band_rows;
                let rb = ra + part.len() / bw;
                let mut local = Vec::new();
                let mut active = Vec::new();
                let mut crossings = Vec::new();
                let mut rowcov = Vec::new();
                sweep_band_window(
                    edges,
                    ra as u32,
                    rb as u32,
                    rx0,
                    rx1,
                    dx0,
                    dx1,
                    rule,
                    part,
                    &mut local,
                    &mut active,
                    &mut crossings,
                    &mut rowcov,
                );
            });
    }
    Some((rx0, ry0, rx1, ry1))
}

/// Deferred opaque interior fill flushed on pixels leaving `acc == 255` while
/// narrowing a clip mask (exact overdraw elimination for nested clips).
pub struct ClipPendingFill<'a> {
    pub rgb: [u8; 3],
    pub out: &'a mut [u8],
    pub ga: Option<&'a mut [u8]>,
}

/// Zero `row_slice[from..to]`; if `pending` is set, flush its opaque RGB onto
/// any pixel whose clip mask was `255` before zeroing it.
#[inline]
pub(crate) fn zero_clip_slice(
    row_slice: &mut [u8],
    row_base: usize,
    from: usize,
    to: usize,
    pending: &mut Option<ClipPendingFill<'_>>,
) {
    if from >= to {
        return;
    }
    let Some(pf) = pending.as_mut() else {
        row_slice[from..to].fill(0);
        return;
    };
    let mut x = from;
    while x + 8 <= to {
        let word = u64::from_ne_bytes(row_slice[x..x + 8].try_into().unwrap());
        if word == 0 {
            x += 8;
            continue;
        }
        for k in 0..8 {
            let xx = x + k;
            let v = row_slice[xx];
            if v != 0 {
                if v == 255 {
                    let idx = row_base + xx;
                    let o = idx * 3;
                    pf.out[o] = pf.rgb[0];
                    pf.out[o + 1] = pf.rgb[1];
                    pf.out[o + 2] = pf.rgb[2];
                    if let Some(g) = pf.ga.as_deref_mut() {
                        g[idx] = 255;
                    }
                }
                row_slice[xx] = 0;
            }
        }
        x += 8;
    }
    while x < to {
        let v = row_slice[x];
        if v != 0 {
            if v == 255 {
                let idx = row_base + x;
                let o = idx * 3;
                pf.out[o] = pf.rgb[0];
                pf.out[o + 1] = pf.rgb[1];
                pf.out[o + 2] = pf.rgb[2];
                if let Some(g) = pf.ga.as_deref_mut() {
                    g[idx] = 255;
                }
            }
            row_slice[x] = 0;
        }
        x += 1;
    }
}

/// Intersect polygon coverage directly into a page-sized clip mask `acc`
/// (`width * height`) without allocating/zeroing a full-page coverage buffer
/// or touching fully-covered interior pixels. Exact equivalent of rendering
/// `sp` inside `region` and multiplying `acc = acc * cov / 255`.
/// When `pending` is `Some`, pixels leaving `acc == 255` receive the deferred
/// opaque fill immediately. When `aa_pixels` is `Some`, every pixel entering
/// `0 < acc < 255` for the first time is recorded (zero duplicates).
/// Returns the tightened non-empty device bbox `(x0, y0, x1, y1)`, or `None`
/// if the clip becomes empty.
#[allow(clippy::too_many_arguments)]
pub fn intersect_clip_spans(
    sp: &[SubPath],
    width: u32,
    height: u32,
    rule: FillRule,
    acc: &mut [u8],
    region: (f64, f64, f64, f64),
    first_clip: bool,
    scratch: &mut RasterScratch,
    mut pending: Option<ClipPendingFill<'_>>,
    mut aa_pixels: Option<&mut Vec<u32>>,
) -> Option<(usize, usize, usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let dx0 = region.0.max(0.0);
    let dy0 = region.1.max(0.0);
    let dx1 = region.2.min(width as f64);
    let dy1 = region.3.min(height as f64);
    if dx1 <= dx0 || dy1 <= dy0 {
        return None;
    }
    scratch.edges.clear();
    let mut ex0 = f64::INFINITY;
    let mut ey0 = f64::INFINITY;
    let mut ex1 = f64::NEG_INFINITY;
    let mut ey1 = f64::NEG_INFINITY;
    for sub in sp {
        let n = sub.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n - 1 {
            push_edge(&mut scratch.edges, sub.pts[i], sub.pts[i + 1]);
        }
    }
    scratch.edges.retain(|e| {
        if e.ymax > dy0 && e.ymin < dy1 {
            ex0 = ex0.min(e.x0.min(e.x1));
            ex1 = ex1.max(e.x0.max(e.x1));
            ey0 = ey0.min(e.ymin);
            ey1 = ey1.max(e.ymax);
            true
        } else {
            false
        }
    });
    if scratch.edges.is_empty() {
        return None;
    }
    let dx0 = dx0.max(ex0);
    let dy0 = dy0.max(ey0);
    let dx1 = dx1.min(ex1);
    let dy1 = dy1.min(ey1);
    if dx1 <= dx0 || dy1 <= dy0 {
        return None;
    }
    let rx0 = (dx0.floor() as i64).max(0) as usize;
    let ry0 = (dy0.floor() as i64).max(0) as usize;
    let rx1 = (dx1.ceil() as i64).min(width as i64) as usize;
    let ry1 = (dy1.ceil() as i64).min(height as i64) as usize;
    if rx1 <= rx0 || ry1 <= ry0 {
        return None;
    }
    scratch.edges.sort_unstable_by(|a, b| {
        a.ymin
            .partial_cmp(&b.ymin)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let w = width as usize;
    let active = &mut scratch.active;
    let crossings = &mut scratch.crossings;
    active.clear();
    let mut idx = 0usize;
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    for row in ry0..ry1 {
        let yc = row as f64 + 0.5;
        while idx < scratch.edges.len() && scratch.edges[idx].ymin <= yc {
            let e = scratch.edges[idx];
            idx += 1;
            if e.ymax > yc {
                let dy = e.ymax - e.ymin;
                let dx_dy = if dy > 0.0 { (e.x1 - e.x0) / dy } else { 0.0 };
                let x = e.x0 + (yc - e.ymin) * dx_dy;
                active.push(ActiveEdge {
                    ymax: e.ymax,
                    x,
                    dx_dy,
                    dir: e.dir,
                });
            }
        }
        active.retain(|e| e.ymax > yc);
        let row_slice = &mut acc[row * w..row * w + w];
        let row_base = row * w;
        if active.is_empty() {
            if !first_clip {
                zero_clip_slice(row_slice, row_base, rx0, rx1, &mut pending);
            }
            continue;
        }
        crossings.clear();
        for ae in active.iter_mut() {
            crossings.push((ae.x, ae.dir));
            ae.x += ae.dx_dy;
        }
        if crossings.len() <= 64 {
            for i in 1..crossings.len() {
                let mut j = i;
                while j > 0 && crossings[j - 1].0 > crossings[j].0 {
                    crossings.swap(j - 1, j);
                    j -= 1;
                }
            }
        } else {
            crossings.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let mut winding = 0i32;
        let mut was_inside = false;
        let mut span_start = 0.0f64;
        // Zero everything strictly before `zero_from` as we walk sorted spans.
        let mut zero_from = rx0;
        // Pending fractional coverage for a single pixel (handles adjacent sub-pixel spans).
        let mut pend_px: usize = usize::MAX;
        let mut pend_cov: f64 = 0.0;
        let mut row_min = usize::MAX;
        let mut row_max = 0usize;
        let flush_pend = |row_slice: &mut [u8],
                          px: usize,
                          cov: f64,
                          first_clip: bool,
                          row_min: &mut usize,
                          row_max: &mut usize,
                          pending: &mut Option<ClipPendingFill<'_>>,
                          aa_pixels: &mut Option<&mut Vec<u32>>| {
            let c8 = (cov * 255.0).round().clamp(0.0, 255.0) as u32;
            if c8 == 0 {
                if !first_clip {
                    if row_slice[px] == 255 {
                        if let Some(pf) = pending.as_mut() {
                            let idx = row_base + px;
                            let o = idx * 3;
                            pf.out[o] = pf.rgb[0];
                            pf.out[o + 1] = pf.rgb[1];
                            pf.out[o + 2] = pf.rgb[2];
                            if let Some(g) = pf.ga.as_deref_mut() {
                                g[idx] = 255;
                            }
                        }
                    }
                    row_slice[px] = 0;
                }
            } else if first_clip {
                row_slice[px] = c8 as u8;
                if c8 < 255 {
                    if let Some(aa) = aa_pixels.as_deref_mut() {
                        aa.push((row_base + px) as u32);
                    }
                }
                *row_min = (*row_min).min(px);
                *row_max = (*row_max).max(px);
            } else if row_slice[px] != 0 {
                let old = row_slice[px];
                let nv = ((old as u32 * c8) / 255) as u8;
                if old == 255 && nv < 255 {
                    if let Some(pf) = pending.as_mut() {
                        let idx = row_base + px;
                        let o = idx * 3;
                        pf.out[o] = pf.rgb[0];
                        pf.out[o + 1] = pf.rgb[1];
                        pf.out[o + 2] = pf.rgb[2];
                        if let Some(g) = pf.ga.as_deref_mut() {
                            g[idx] = 255;
                        }
                    }
                    if nv > 0 {
                        if let Some(aa) = aa_pixels.as_deref_mut() {
                            aa.push((row_base + px) as u32);
                        }
                    }
                }
                row_slice[px] = nv;
                if nv != 0 {
                    *row_min = (*row_min).min(px);
                    *row_max = (*row_max).max(px);
                }
            }
        };
        for &(x, dir) in crossings.iter() {
            winding += dir;
            let now_inside = match rule {
                FillRule::Nonzero => winding != 0,
                FillRule::EvenOdd => winding % 2 != 0,
            };
            if !was_inside && now_inside {
                span_start = x;
            } else if was_inside && !now_inside {
                let xs = span_start.max(dx0);
                let xe = x.min(dx1);
                if xe > xs {
                    let p0 = (xs.floor() as i64).max(rx0 as i64) as usize;
                    let p1 = (xe.floor() as i64).clamp(rx0 as i64, (rx1 - 1) as i64) as usize;
                    if p0 > zero_from {
                        if pend_px != usize::MAX {
                            flush_pend(
                                row_slice,
                                pend_px,
                                pend_cov,
                                first_clip,
                                &mut row_min,
                                &mut row_max,
                                &mut pending,
                                &mut aa_pixels,
                            );
                            if pend_px + 1 > zero_from {
                                zero_from = pend_px + 1;
                            }
                            pend_px = usize::MAX;
                            pend_cov = 0.0;
                        }
                        if !first_clip && p0 > zero_from {
                            zero_clip_slice(row_slice, row_base, zero_from, p0, &mut pending);
                        }
                        zero_from = p0;
                    }
                    if p0 == p1 {
                        let ov = xe - xs;
                        if pend_px == p0 {
                            pend_cov += ov;
                        } else {
                            if pend_px != usize::MAX {
                                flush_pend(
                                    row_slice,
                                    pend_px,
                                    pend_cov,
                                    first_clip,
                                    &mut row_min,
                                    &mut row_max,
                                    &mut pending,
                                    &mut aa_pixels,
                                );
                            }
                            pend_px = p0;
                            pend_cov = ov;
                        }
                        zero_from = zero_from.max(p0 + 1);
                    } else {
                        // Left partial pixel `p0`.
                        let ov_l = (p0 as f64 + 1.0) - xs;
                        if ov_l >= 1.0 - 1e-6 && pend_px != p0 {
                            if pend_px != usize::MAX {
                                flush_pend(
                                    row_slice,
                                    pend_px,
                                    pend_cov,
                                    first_clip,
                                    &mut row_min,
                                    &mut row_max,
                                    &mut pending,
                                    &mut aa_pixels,
                                );
                                pend_px = usize::MAX;
                                pend_cov = 0.0;
                            }
                            if first_clip {
                                row_slice[p0] = 255;
                            }
                            row_min = row_min.min(p0);
                            row_max = row_max.max(p0);
                        } else if pend_px == p0 {
                            pend_cov += ov_l;
                            flush_pend(
                                row_slice,
                                pend_px,
                                pend_cov,
                                first_clip,
                                &mut row_min,
                                &mut row_max,
                                &mut pending,
                                &mut aa_pixels,
                            );
                            pend_px = usize::MAX;
                            pend_cov = 0.0;
                        } else {
                            if pend_px != usize::MAX {
                                flush_pend(
                                    row_slice,
                                    pend_px,
                                    pend_cov,
                                    first_clip,
                                    &mut row_min,
                                    &mut row_max,
                                    &mut pending,
                                    &mut aa_pixels,
                                );
                                pend_px = usize::MAX;
                                pend_cov = 0.0;
                            }
                            flush_pend(
                                row_slice,
                                p0,
                                ov_l,
                                first_clip,
                                &mut row_min,
                                &mut row_max,
                                &mut pending,
                                &mut aa_pixels,
                            );
                        }
                        // Fully-covered interior `[p0 + 1..p1)`: untouched if !first_clip!
                        let full_end = if xe >= p1 as f64 + 1.0 - 1e-6 {
                            p1 + 1
                        } else {
                            p1
                        };
                        if p0 + 1 < full_end {
                            if first_clip {
                                row_slice[p0 + 1..full_end].fill(255);
                            }
                            row_min = row_min.min(p0 + 1);
                            row_max = row_max.max(full_end - 1);
                        }
                        if full_end == p1 {
                            let ov_r = xe - p1 as f64;
                            if ov_r > 0.0 {
                                pend_px = p1;
                                pend_cov = ov_r;
                            }
                            zero_from = zero_from.max(p1 + 1);
                        } else {
                            zero_from = zero_from.max(full_end);
                        }
                    }
                }
            }
            was_inside = now_inside;
        }
        if pend_px != usize::MAX {
            flush_pend(
                row_slice,
                pend_px,
                pend_cov,
                first_clip,
                &mut row_min,
                &mut row_max,
                &mut pending,
                &mut aa_pixels,
            );
            zero_from = zero_from.max(pend_px + 1);
        }
        if !first_clip && zero_from < rx1 {
            zero_clip_slice(row_slice, row_base, zero_from, rx1, &mut pending);
        }
        if row_min <= row_max {
            min_x = min_x.min(row_min);
            max_x = max_x.max(row_max);
            min_y = min_y.min(row);
            max_y = max_y.max(row);
        }
    }
    if min_x <= max_x && min_y <= max_y {
        Some((min_x, min_y, max_x + 1, max_y + 1))
    } else {
        None
    }
}

/// Rasterize subpaths into a coverage buffer (full page).
pub fn render(sp: &[SubPath], width: u32, height: u32, rule: FillRule) -> Raster {
    render_region(sp, width, height, rule, None)
}

/// Bounded render: pixels outside `bounds` (device space) stay 0.
pub fn render_region(
    sp: &[SubPath],
    width: u32,
    height: u32,
    rule: FillRule,
    bounds: Option<(f64, f64, f64, f64)>,
) -> Raster {
    let mut out = Raster::new(width, height);
    let mut scratch = RasterScratch::default();
    let Some((rx0, ry0, rx1, ry1)) =
        render_region_bbox(sp, width, height, rule, bounds, &mut scratch)
    else {
        return out;
    };
    let bw = rx1 - rx0;
    let w = width as usize;
    for y in ry0..ry1 {
        let src = (y - ry0) * bw;
        let dst = y * w + rx0;
        out.cov[dst..dst + bw].copy_from_slice(&scratch.cov[src..src + bw]);
    }
    out
}

fn push_edge(edges: &mut Vec<Edge>, a: Point, b: Point) {
    if a.y == b.y {
        return; // horizontal: never straddles a scanline
    }
    let (ymin, ymax, x0, x1, dir) = if a.y < b.y {
        (a.y, b.y, a.x, b.x, 1)
    } else {
        (b.y, a.y, b.x, a.x, -1)
    };
    edges.push(Edge {
        ymin,
        ymax,
        x0,
        x1,
        dir,
    });
}

/// Exact horizontal coverage of span `[xs, xe)` into `rowcov[..]` whose
/// column 0 corresponds to device pixel `bx0`.
fn accumulate_span_offset(rowcov: &mut [f32], bx0: usize, xs: f64, xe: f64, xlo: f64, xhi: f64) {
    let x_start = xs.max(xlo);
    let x_end = xe.min(xhi);
    if x_end <= x_start {
        return;
    }
    let px0 = (x_start.floor() as i64).max(bx0 as i64) as usize;
    let px1 = (x_end.ceil() as i64).min((bx0 + rowcov.len()) as i64) as usize;
    for px in px0..px1 {
        let overlap = (xe.min(px as f64 + 1.0)) - (xs.max(px as f64));
        if overlap > 0.0 {
            rowcov[px - bx0] += overlap as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f64, y: f64) -> Point {
        Point { x, y }
    }

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> SubPath {
        // Cerrado: el último punto repite el primero (el intérprete de
        // contenido hace lo mismo al consumir `h`).
        SubPath::new(vec![
            pt(x0, y0),
            pt(x1, y0),
            pt(x1, y1),
            pt(x0, y1),
            pt(x0, y0),
        ])
    }

    #[test]
    fn square_fills_completely() {
        let r = render(&[rect(0.0, 0.0, 10.0, 10.0)], 10, 10, FillRule::Nonzero);
        for y in 0..10 {
            for x in 0..10 {
                assert_eq!(r.coverage_at(x, y), 255, "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn half_pixel_column_is_exact() {
        // Rectangle 0.5 px wide: column 0 gets ~50% coverage.
        let r = render(&[rect(0.0, 0.0, 0.5, 10.0)], 10, 10, FillRule::Nonzero);
        assert_eq!(r.coverage_at(0, 5), 128); // 0.5*255 rounded
        assert_eq!(r.coverage_at(1, 5), 0);
    }

    #[test]
    fn full_row_fills_center_sampled() {
        // Center sampling: rect y∈[0,1) fills row 0 (center 0.5), row 1 empty.
        let r = render(&[rect(0.0, 0.0, 10.0, 1.0)], 10, 10, FillRule::Nonzero);
        assert_eq!(r.coverage_at(5, 0), 255);
        assert_eq!(r.coverage_at(5, 1), 0);
    }

    #[test]
    fn overlapping_squares_respect_rule() {
        let a = rect(0.0, 0.0, 4.0, 4.0);
        let b = rect(2.0, 2.0, 6.0, 6.0);
        let nz = render(&[a.clone(), b.clone()], 8, 8, FillRule::Nonzero);
        let eo = render(&[a, b], 8, 8, FillRule::EvenOdd);
        // Union is filled under nonzero; the overlap becomes a hole under even-odd.
        assert_eq!(nz.coverage_at(1, 1), 255);
        assert_eq!(nz.coverage_at(3, 3), 255);
        assert_eq!(eo.coverage_at(1, 1), 255);
        assert_eq!(eo.coverage_at(3, 3), 0);
    }

    #[test]
    fn offscreen_is_empty() {
        let r = render(
            &[rect(100.0, 100.0, 110.0, 110.0)],
            10,
            10,
            FillRule::Nonzero,
        );
        assert!(r.coverage().iter().all(|&c| c == 0));
    }

    #[test]
    fn empty_input_is_empty() {
        let r = render(&[], 10, 10, FillRule::Nonzero);
        assert!(r.coverage().iter().all(|&c| c == 0));
        let r2 = render(
            &[SubPath::new(vec![pt(1.0, 1.0)])],
            10,
            10,
            FillRule::Nonzero,
        );
        assert!(r2.coverage().iter().all(|&c| c == 0));
    }

    #[test]
    fn banded_render_is_exact() {
        // 1200 rows exceed the parallel threshold: exercise the banded path.
        let r = render(&[rect(0.0, 0.0, 10.0, 1200.0)], 10, 1200, FillRule::Nonzero);
        for y in [0, 1, 600, 1198, 1199] {
            assert_eq!(r.coverage_at(5, y), 255, "row {y}");
        }
        // A half-pixel-wide column stays exact at any row (band clamping).
        let h = render(&[rect(0.0, 0.0, 0.5, 1200.0)], 10, 1200, FillRule::Nonzero);
        assert_eq!(h.coverage_at(0, 600), 128);
        assert_eq!(h.coverage_at(1, 600), 0);
    }

    #[test]
    fn horizontal_edge_only_is_empty() {
        // A degenerate subpath (two points, same y) has no straddling edge.
        let r = render(
            &[SubPath::new(vec![pt(0.0, 5.0), pt(10.0, 5.0)])],
            10,
            10,
            FillRule::Nonzero,
        );
        assert!(r.coverage().iter().all(|&c| c == 0));
    }

    #[test]
    fn bbox_scratch_matches_full_render() {
        let tri = SubPath::new(vec![pt(2.0, 2.0), pt(8.5, 3.0), pt(4.0, 9.0), pt(2.0, 2.0)]);
        let full = render(std::slice::from_ref(&tri), 12, 12, FillRule::Nonzero);
        let mut scratch = RasterScratch::default();
        let (rx0, ry0, rx1, ry1) = render_region_bbox(
            &[tri],
            12,
            12,
            FillRule::Nonzero,
            Some((1.0, 1.0, 10.0, 10.0)),
            &mut scratch,
        )
        .unwrap();
        let bw = rx1 - rx0;
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                assert_eq!(
                    scratch.cov[(y - ry0) * bw + (x - rx0)],
                    full.coverage_at(x as u32, y as u32),
                    "({x},{y})"
                );
            }
        }
    }
}
