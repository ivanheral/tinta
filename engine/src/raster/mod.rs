//! Row-swept coverage rasterizer (Phase 2 core of `tinta-engine`).
//!
//! Device space is y-down (PDF device convention, see docs/ARCHITECTURE.md).
//! v1: sorted-edge active set, per-scanline crossings, and **exact
//! horizontal (sub-pixel) span coverage**; vertical inclusion is sampled at
//! pixel centers. Curves are flattened to segments by the caller. The
//! area-exact trapezoidal refinement (full 2D analytic AA) lands on top of
//! this sweep; the dash duty-cycle, incremental clip and culling subsystems
//! of Phase 2 build on the same structures.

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

    pub fn coverage_at(&self, x: u32, y: u32) -> u8 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        self.cov[y as usize * self.width as usize + x as usize]
    }
}

/// Rasterize subpaths into a coverage buffer.
pub fn render(sp: &[SubPath], width: u32, height: u32, rule: FillRule) -> Raster {
    let mut out = Raster::new(width, height);
    if width == 0 || height == 0 {
        return out;
    }
    let h = height as f64;

    // Collect edges, dropping anything fully outside the viewport rows.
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
    edges.retain(|e| e.ymax > 0.0 && e.ymin < h);
    if edges.is_empty() {
        return out;
    }
    edges.sort_by(|a, b| {
        a.ymin
            .partial_cmp(&b.ymin)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Sweep scanlines; maintain the active edge set.
    let mut active: Vec<Edge> = Vec::new();
    let mut idx = 0;
    let mut crossings: Vec<(f64, i32)> = Vec::new();
    for row in 0..height {
        let yc = row as f64 + 0.5;
        while idx < edges.len() && edges[idx].ymin <= yc {
            active.push(edges[idx]);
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
                    accumulate_span(&mut out, xs, x, row);
                }
            }
            winding += dir;
            span_start = Some(x);
        }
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

/// Exact horizontal coverage of span [xs, xe) on `row`: each pixel gets the
/// fraction of its column the span covers (max across spans).
fn accumulate_span(out: &mut Raster, xs: f64, xe: f64, row: u32) {
    let x_start = xs.max(0.0);
    let x_end = xe.min(out.width as f64);
    if x_end <= x_start {
        return;
    }
    let px0 = (x_start.floor() as i64).max(0) as u32;
    let px1 = (x_end.ceil() as i64).min(out.width as i64) as u32;
    for px in px0..px1 {
        let overlap = (xe.min(px as f64 + 1.0)) - (xs.max(px as f64));
        if overlap <= 0.0 {
            continue;
        }
        let byte = (overlap * 255.0).round() as u32;
        let byte = byte.min(255) as u8;
        let i = row as usize * out.width as usize + px as usize;
        if byte > out.cov[i] {
            out.cov[i] = byte;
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
