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
    let par = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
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
    let par = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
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

/// Sweep scanlines `[ra, rb)` against `edges` (sorted by `ymin`) and
/// quantize each row's coverage into `band` (`(rb - ra) * width` bytes).
/// A row's result depends only on the edges straddling its sample line, so
/// banding cannot change the output.
#[allow(clippy::too_many_arguments)]
fn sweep_band(
    edges: &[Edge],
    ra: u32,
    rb: u32,
    width: u32,
    dx0: f64,
    dx1: f64,
    rule: FillRule,
    band: &mut [u8],
) {
    // SAMPLES=1: row r's sample line is r + 0.5. An edge straddles a band
    // row when [e.ymin, e.ymax) meets [ra + 0.5, rb - 0.5].
    let y_lo = ra as f64 + 0.5;
    let y_hi = (rb - 1) as f64 + 0.5;
    let local: Vec<Edge> = edges
        .iter()
        .copied()
        .filter(|e| e.ymin <= y_hi && e.ymax > y_lo)
        .collect();
    let mut active: Vec<Edge> = Vec::new();
    let mut idx = 0;
    let mut crossings: Vec<(f64, i32)> = Vec::new();
    let w = width as usize;
    let mut rowcov = vec![0.0f32; w];
    for row in ra..rb {
        rowcov.fill(0.0);
        for k in 0..SAMPLES {
            let yc = row as f64 + (k as f64 + 0.5) / SAMPLES as f64;
            while idx < local.len() && local[idx].ymin <= yc {
                active.push(local[idx]);
                idx += 1;
            }
            active.retain(|e| e.ymax > yc);
            if active.is_empty() {
                continue;
            }
            crossings.clear();
            for e in &active {
                // Half-open [ymin, ymax): horizontal edges never straddle.
                if yc >= e.ymin && yc < e.ymax {
                    let t = (yc - e.ymin) / (e.ymax - e.ymin);
                    crossings.push((e.x0 + t * (e.x1 - e.x0), e.dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            // Sweep spans; accumulate exact horizontal overlap per pixel.
            let mut winding: i32 = 0;
            let mut span_start: Option<f64> = None;
            let mut first = true;
            for &(x, dir) in &crossings {
                if first {
                    first = false;
                    span_start = Some(x);
                    winding = dir;
                    continue;
                }
                // Span [prev_x, x) with the winding accumulated so far.
                let inside = match rule {
                    FillRule::Nonzero => winding != 0,
                    FillRule::EvenOdd => winding % 2 != 0,
                };
                if let Some(xs) = span_start.take() {
                    if inside {
                        accumulate_span(&mut rowcov, xs, x, dx0, dx1);
                    }
                }
                winding += dir;
                span_start = Some(x);
            }
        }
        // Quantize the row mean (samples already carry the 1/SAMPLES weight).
        let base = (row - ra) as usize * w;
        for x in 0..w {
            band[base + x] = (rowcov[x] * 255.0 / SAMPLES as f32).round().min(255.0) as u8;
        }
    }
}

/// Rasterize subpaths into a coverage buffer (full page).
pub fn render(sp: &[SubPath], width: u32, height: u32, rule: FillRule) -> Raster {
    render_region(sp, width, height, rule, None)
}

/// Bounded render: pixels outside `bounds` (device space) stay 0. Painting
/// outside the active clip is invisible, so cebolla-style content (full-page
/// fills under tiny shrinking clips) costs O(bbox) instead of O(page).
pub fn render_region(
    sp: &[SubPath],
    width: u32,
    height: u32,
    rule: FillRule,
    bounds: Option<(f64, f64, f64, f64)>,
) -> Raster {
    let mut out = Raster::new(width, height);
    if width == 0 || height == 0 {
        return out;
    }
    let (dx0, dy0, dx1, dy1) = bounds.unwrap_or((0.0, 0.0, width as f64, height as f64));
    let dx0 = dx0.max(0.0);
    let dy0 = dy0.max(0.0);
    let dx1 = dx1.min(width as f64);
    let dy1 = dy1.min(height as f64);
    if dx1 <= dx0 || dy1 <= dy0 {
        return out;
    }
    let row0 = (dy0.floor() as i64).max(0) as u32;
    let row1 = (dy1.ceil() as i64).min(height as i64) as u32;

    // Collect edges, dropping anything outside the bounded rows.
    let mut edges: Vec<Edge> = Vec::new();
    for sub in sp {
        let n = sub.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n.saturating_sub(1) {
            push_edge(&mut edges, sub.pts[i], sub.pts[i + 1]);
        }
    }
    edges.retain(|e| e.ymax > dy0 && e.ymin < dy1);
    if edges.is_empty() {
        return out;
    }
    edges.sort_by(|a, b| {
        a.ymin
            .partial_cmp(&b.ymin)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Sweep scanlines in row bands: disjoint rows, so the bands run on
    // separate threads without changing a single output byte.
    let w = width as usize;
    row_bands(
        &mut out.cov,
        row0 as usize,
        row1 as usize,
        w,
        &(|row0, band| {
            let row1 = row0 + band.len() / w;
            sweep_band(
                &edges,
                row0 as u32,
                row1 as u32,
                width,
                dx0,
                dx1,
                rule,
                band,
            );
        }),
    );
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

/// Exact horizontal coverage of span [xs, xe) into the row buffer, clamped
/// to the device x bounds [xlo, xhi): spans within one sub-scanline are
/// disjoint, so plain accumulation is exact; the 1/SAMPLES mean is applied
/// at quantization.
fn accumulate_span(rowcov: &mut [f32], xs: f64, xe: f64, xlo: f64, xhi: f64) {
    let x_start = xs.max(xlo);
    let x_end = xe.min(xhi);
    if x_end <= x_start {
        return;
    }
    let px0 = (x_start.floor() as i64).max(0) as usize;
    let px1 = (x_end.ceil() as i64).min(rowcov.len() as i64) as usize;
    for (i, slot) in rowcov[px0..px1].iter_mut().enumerate() {
        let px = px0 + i;
        let overlap = (xe.min(px as f64 + 1.0)) - (xs.max(px as f64));
        if overlap > 0.0 {
            *slot += overlap as f32;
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
}
