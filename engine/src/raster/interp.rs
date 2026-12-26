//! Content-stream interpreter (Phase 2 core): graphics state + path painting
//! operators consumed into coverage rasterization.
//!
//! v1 scope: DeviceGray/DeviceRGB/DeviceCMYK paint, `f`/`S`/`s`/`B` painting,
//! naive clip masks (incremental `active_clip_bbox` masks — subsystem K —
//! replace them), curves flattened adaptively in device space, solid-line
//! stroke as per-segment quads (the duty-cycle dash engine — subsystem H —
//! replaces the stroke path). Text operators are skipped for now.
//!
//! Everything stays tolerant: malformed content is skipped, never fatal
//! (PDF viewers must degrade, not crash).

use super::func::{cached_level, Func4};
use super::{
    intersect_clip_spans, render_region_bbox, row_bands, row_bands2, zero_clip_slice,
    ClipPendingFill, FillRule, Point, RasterScratch, SubPath,
};
use crate::error::{Error, Result};
use crate::gstate::{ExtGState, BM_NORMAL};
use crate::lex::{Parser, Val};
use crate::pattern::{Pattern, TileBitmap};
use crate::shade::{ShadeFunc, Shading};
use crate::xobject::{ImageX, XObject};
use ab_glyph_rasterizer::{point as rpoint, Point as RPoint, Rasterizer};
use fearless_simd::{f64x4, SimdBase};
use flate2::read::ZlibDecoder;
use owned_ttf_parser::OutlineBuilder;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

/// 2x3 CTM stored row-major: `[a, b, c, d, e, f]`.
/// Point map: `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
#[derive(Clone, Copy, Debug)]
pub struct Ctm(pub [f64; 6]);

impl Ctm {
    pub const ID: Ctm = Ctm([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    /// PDF `cm`: the new CTM is `m` pre-multiplied onto `self` (`m x self`).
    pub fn then(self, m: Ctm) -> Ctm {
        let [a, b, c, d, e, f] = m.0; // specified matrix (left)
        let [p, q, r, s, t, u] = self.0; // old CTM (right)
        Ctm([
            a * p + b * r,
            a * q + b * s,
            c * p + d * r,
            c * q + d * s,
            e * p + f * r + t,
            e * q + f * s + u,
        ])
    }

    pub fn apply(&self, x: f64, y: f64) -> Point {
        Point {
            x: self.0[0] * x + self.0[2] * y + self.0[4],
            y: self.0[1] * x + self.0[3] * y + self.0[5],
        }
    }

    /// Uniform scale estimate (sqrt of the mean squared linear scale) — used
    /// for device-space line widths and curve flattening tolerance. Mean of
    /// the two column norms²: `/2.0` (identity must estimate exactly 1).
    pub fn scale(&self) -> f64 {
        let [a, b, c, d, ..] = self.0;
        (((a * a + b * b) + (c * c + d * d)) / 2.0).sqrt()
    }
}

/// One transformed glyph-outline segment, in device space.
enum GSeg {
    Line(RPoint, RPoint),
    Quad(RPoint, RPoint, RPoint),
    Cubic(RPoint, RPoint, RPoint, RPoint),
}

/// Collects a glyph's outline: maps font-space points to device space by
/// applying, in order, the font->text scale, the text-space rise, the text
/// matrix `Tm` and the page CTM (each a plain point map — composing them with
/// `Ctm::then` inverted the translation), and tracks the device bbox.
struct GlyphCollect {
    scale: Ctm,
    rise: Ctm,
    tm: Ctm,
    ctm: Ctm,
    segs: Vec<GSeg>,
    cur: RPoint,
    start: RPoint,
    minx: f64,
    miny: f64,
    maxx: f64,
    maxy: f64,
}

impl GlyphCollect {
    fn pt(&self, x: f64, y: f64) -> RPoint {
        let p = self.scale.apply(x, y);
        let p = self.rise.apply(p.x, p.y);
        let p = self.tm.apply(p.x, p.y);
        let p = self.ctm.apply(p.x, p.y);
        rpoint(p.x as f32, p.y as f32)
    }
    fn track(&mut self, p: RPoint) {
        self.minx = self.minx.min(p.x as f64);
        self.maxx = self.maxx.max(p.x as f64);
        self.miny = self.miny.min(p.y as f64);
        self.maxy = self.maxy.max(p.y as f64);
    }
}

impl OutlineBuilder for GlyphCollect {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x as f64, y as f64);
        self.cur = p;
        self.start = p;
        self.track(p);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x as f64, y as f64);
        self.segs.push(GSeg::Line(self.cur, p));
        self.cur = p;
        self.track(p);
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let c = self.pt(cx as f64, cy as f64);
        let p = self.pt(x as f64, y as f64);
        self.segs.push(GSeg::Quad(self.cur, c, p));
        self.cur = p;
        self.track(c);
        self.track(p);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let c1 = self.pt(x1 as f64, y1 as f64);
        let c2 = self.pt(x2 as f64, y2 as f64);
        let p = self.pt(x as f64, y as f64);
        self.segs.push(GSeg::Cubic(self.cur, c1, c2, p));
        self.cur = p;
        self.track(c1);
        self.track(c2);
        self.track(p);
    }
    fn close(&mut self) {
        if self.cur != self.start {
            self.segs.push(GSeg::Line(self.cur, self.start));
        }
        self.cur = self.start;
    }
}

#[derive(Clone, Debug)]
struct Color {
    cs: u8, // 0 gray, 1 rgb, 2 cmyk
    v: [f64; 4],
}

impl Color {
    fn rgb(&self) -> [u8; 3] {
        match self.cs {
            0 => {
                let g = (self.v[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                [g, g, g]
            }
            1 => [
                (self.v[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (self.v[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (self.v[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ],
            _ => {
                let [c, m, y, k] = self.v;
                let conv = |x: f64| {
                    ((1.0 - x.clamp(0.0, 1.0)) * (1.0 - k.clamp(0.0, 1.0)) * 255.0).round() as u8
                };
                [conv(c), conv(m), conv(y)]
            }
        }
    }
}

#[derive(Clone)]
struct GState {
    ctm: Ctm,
    line_width: f64,
    /// Dash array, shared via `Arc` so `q`/`Q` save/restore is O(1) (the
    /// arena's `guion_q` monster hammers deep `q` nesting).
    dash: Arc<[f64]>,
    dash_phase: f64,
    cap: i64,
    join: i64,
    miter: f64,
    /// Current fill/stroke colorspace ids (0 gray, 1 rgb, 2 cmyk, 3 pattern),
    /// set by `CS`/`cs` and implicitly by `G`/`RG`/`K` family operators.
    fill_cs: u8,
    stroke_cs: u8,
    fill_pat_base_cs: u8,
    stroke_pat_base_cs: u8,
    fill: Color,
    stroke: Color,
    fill_pattern: Option<Pattern>,
    stroke_pattern: Option<Pattern>,
    /// Fill alpha (`ca`) and stroke alpha (`CA`), set by `gs`. 1.0 = opaque.
    fill_alpha: f64,
    stroke_alpha: f64,
    /// Blend mode id (see `gstate::BM_*`), set by `gs`. 0 = Normal.
    blend: u8,
    /// Rendered soft-mask luminosity (page-sized w*h), set by `gs` when the
    /// ExtGState carries a `/SMask`. None = no soft mask.
    smask: Option<Arc<[u8]>>,
    /// Text state (ISO 32000-1 §9.4): text/line matrices, font size, current
    /// font, char/word spacing, horizontal scale, leading, rise, render mode.
    /// Part of the graphics state, so `q`/`Q` save and restore it.
    tm: Ctm,
    tlm: Ctm,
    tfs: f64,
    font: Option<Arc<crate::font::Font>>,
    tc: f64,
    tw: f64,
    tz: f64,
    tl: f64,
    ts: f64,
    tr: i64,
}

impl Default for GState {
    fn default() -> Self {
        Self {
            ctm: Ctm::ID,
            line_width: 1.0,
            dash: Vec::new().into(),
            dash_phase: 0.0,
            cap: 0,
            join: 0,
            miter: 10.0,
            fill_cs: 0,
            stroke_cs: 0,
            fill_pat_base_cs: 0,
            stroke_pat_base_cs: 0,
            fill: Color {
                cs: 0,
                v: [0.0, 0.0, 0.0, 0.0],
            },
            stroke: Color {
                cs: 0,
                v: [0.0, 0.0, 0.0, 0.0],
            },
            fill_pattern: None,
            stroke_pattern: None,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend: BM_NORMAL,
            smask: None,
            tm: Ctm::ID,
            tlm: Ctm::ID,
            tfs: 1.0,
            font: None,
            tc: 0.0,
            tw: 0.0,
            tz: 100.0,
            tl: 0.0,
            ts: 0.0,
            tr: 0,
        }
    }
}

/// Horizontal/vertical box spec for one output axis slot: partial head slot
/// with fractional weight, a full-weight range, optional partial tail.
/// `total` is the summed weight (the box filter's divisor).
struct AxisSpec {
    j0: usize,
    w0: f64,
    f0: usize,
    f1: usize,
    j1: Option<usize>,
    w1: f64,
    total: f64,
}

impl AxisSpec {
    /// Nearest sampling: a single slot at full weight.
    fn single(j: usize) -> AxisSpec {
        AxisSpec {
            j0: j,
            w0: 1.0,
            f0: 0,
            f1: 0,
            j1: None,
            w1: 0.0,
            total: 1.0,
        }
    }

    /// Box-filter spec from the overlap of `[lo, hi)` with integer slots.
    fn from_span(lo: f64, hi: f64, n: usize) -> AxisSpec {
        let mut pairs: Vec<(usize, f64)> = Vec::new();
        let mut j = (lo.floor() as usize).min(n.saturating_sub(1));
        let j_end = (hi.ceil() as usize).min(n);
        while j < j_end {
            let wgt = hi.min(j as f64 + 1.0) - lo.max(j as f64);
            if wgt > 1e-12 {
                pairs.push((j, wgt));
            }
            j += 1;
        }
        match pairs.len() {
            0 => AxisSpec {
                j0: 0,
                w0: 0.0,
                f0: 0,
                f1: 0,
                j1: None,
                w1: 0.0,
                total: 0.0,
            },
            1 => {
                let (j, w) = pairs[0];
                AxisSpec {
                    j0: j,
                    w0: w,
                    f0: 0,
                    f1: 0,
                    j1: None,
                    w1: 0.0,
                    total: w,
                }
            }
            _ => {
                let last = pairs.len() - 1;
                AxisSpec {
                    j0: pairs[0].0,
                    w0: pairs[0].1,
                    f0: pairs[1].0,
                    f1: pairs[last].0,
                    j1: Some(pairs[last].0),
                    w1: pairs[last].1,
                    total: pairs.iter().map(|(_, w)| w).sum(),
                }
            }
        }
    }
}

/// What a painting operator does.
#[derive(Clone, Copy)]
enum PaintMode {
    Fill(FillRule),
    Stroke,
    FillStroke(FillRule),
}

/// RGB output composited over white (the opaque rendering contract).
#[derive(Clone, Debug)]
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![255; width as usize * height as usize * 3], // white
        }
    }

    pub fn black(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0; width as usize * height as usize * 3], // black (0)
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }
}

/// Saved clip state (accumulated mask + region), for `q`/`Q` snapshots. The
/// mask is an `Arc` so `q` shares it (copy-on-write on the next `W`) instead
/// of deep-copying — and so `q` never drops the active clip.
type ClipSnapshot = (Option<Arc<[u8]>>, Option<(f64, f64, f64, f64)>);

/// Cap on `q` nesting depth. Deep `q`/clip monsters (`guion_q`, `clip_hondo`)
/// must not grow the state/clip stacks without bound; beyond the cap further
/// `q` are no-ops (their matching `Q` still pops what was saved).
const Q_DEPTH_CAP: usize = 4096;

/// Cap on Form-XObject `Do` recursion depth. A self-referencing XObject must
/// not loop forever or overflow the (recursive) `run_into` stack; beyond the
/// cap `Do` errors so the caller falls back to MuPDF.
const XOBJ_DEPTH_CAP: usize = 32;

struct CachedForm {
    w: u32,
    h: u32,
    scale: f64,
    bbox: [f64; 4],
    rgb: Vec<u8>,
    alpha: Vec<u8>,
}

enum FormCacheEntry {
    Seen,
    Ready(CachedForm),
}

type FormCache = std::collections::HashMap<u32, FormCacheEntry>;
const MAX_FORM_CACHE_BYTES: usize = 64 * 1024 * 1024;
type FontList = Arc<Vec<(Vec<u8>, Arc<crate::font::Font>)>>;

pub struct Interp {
    width: u32,
    height: u32,
    gs: GState,
    /// Page base user→device CTM, for soft-mask rendering (independent of the
    /// content CTM at the `gs` point).
    base_ctm: Ctm,
    stack: Vec<GState>,
    /// Accumulated clip coverage: the intersection of every active `W`
    /// (subsystem K, v1 — one full-page mask instead of re-rendering each
    /// clip path per paint; cebolla's 100k clips stay linear). Shared via
    /// `Arc` for O(1) `q`/`Q` save/restore with copy-on-write on `W`.
    clip_mask: Option<Arc<[u8]>>,
    /// Device-space bbox of `clip_mask`; pixels outside are clipped out.
    clip_bbox: Option<(f64, f64, f64, f64)>,
    /// (mask, bbox) snapshots saved by `q`, restored by `Q`.
    clip_stack: Vec<ClipSnapshot>,
    /// Deferred opaque solid fill covering every `clip_mask == 255` pixel.
    /// Pixels with `0 < clip_mask < 255` are always painted immediately (via
    /// `clip_aa_pixels`), so this stays bit-exact with immediate painting.
    pending_fill: Option<[u8; 3]>,
    /// Unique indices of pixels with `0 < clip_mask < 255` (may contain stale
    /// zeros pruned lazily on fill). Valid only while `clip_aa_valid` is true.
    clip_aa_pixels: Vec<u32>,
    clip_aa_valid: bool,
    /// Current subpath being built (user space).
    path: Vec<Point>,
    /// Completed subpaths of the current path.
    subs: Vec<SubPath>,
    /// Pending clip rule set by `W` / `W*`, applied on the next painting op or `n`.
    pending_clip: Option<FillRule>,
    /// Reusable rasterizer scratch buffer (avoids `width * height` allocs per paint).
    scratch: RasterScratch,
    /// Cache for isolated Form XObjects (`fractal` repeated groups), keyed by
    /// indirect PDF object number (reused across nested `Do` calls).
    form_cache: FormCache,
    form_cache_bytes: usize,
    /// The page's resolved shadings (owned; `sh` looks them up by name).
    shadings: Vec<Shading>,
    /// The page's resolved Form XObjects. Shared via `Arc` so nested `Do`
    /// recursion reuses them without deep-cloning content per level.
    xobjects: Arc<Vec<XObject>>,
    /// The page's resolved Image XObjects (streamed from file at `Do` time).
    images: Arc<Vec<ImageX>>,
    /// Source file path: image streams are re-opened and seeked here at paint
    /// time, so a gigapixel stream never touches the mmap'd bytes (RSS bound).
    image_path: Option<PathBuf>,
    /// The page's resolved ExtGState entries (`gs` looks them up by name).
    gstates: Vec<ExtGState>,
    /// The page's resolved embedded fonts (`Tf` looks them up by name).
    fonts: Arc<Vec<(Vec<u8>, Arc<crate::font::Font>)>>,
    /// The page's resolved tiling patterns (`scn`/`SCN` looks them up by name).
    patterns: Arc<Vec<(Vec<u8>, Pattern)>>,
    /// Optional-content `/Resources/Properties` visibility table (`BDC /OC`).
    oc_props: Arc<Vec<(Vec<u8>, Option<bool>)>>,
    /// Marked-content nesting stack (`Some(vis)` for `/OC`, `None` otherwise).
    mc_stack: Vec<Option<bool>>,
    /// Count of active hidden `/OC` marked-content scopes (0 = visible).
    oc_hidden_depth: usize,
    /// Current Form-XObject `Do` recursion depth (capped, see `XOBJ_DEPTH_CAP`).
    xobj_depth: usize,
    /// First hard failure (unsupported shading): `run` propagates it so the
    /// caller can fall back to MuPDF. Tolerant skips never set this.
    err: Option<Error>,
}

impl Interp {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            gs: GState::default(),
            base_ctm: Ctm::ID,
            stack: Vec::new(),
            clip_mask: None,
            clip_bbox: None,
            clip_stack: Vec::new(),
            pending_fill: None,
            clip_aa_pixels: Vec::new(),
            clip_aa_valid: false,
            path: Vec::new(),
            subs: Vec::new(),
            pending_clip: None,
            scratch: RasterScratch::default(),
            form_cache: std::collections::HashMap::new(),
            form_cache_bytes: 0,
            shadings: Vec::new(),
            xobjects: Arc::new(Vec::new()),
            images: Arc::new(Vec::new()),
            image_path: None,
            gstates: Vec::new(),
            fonts: Arc::new(Vec::new()),
            patterns: Arc::new(Vec::new()),
            oc_props: Arc::new(Vec::new()),
            mc_stack: Vec::new(),
            oc_hidden_depth: 0,
            xobj_depth: 0,
            err: None,
        }
    }

    /// Like `new`, with the page's shadings available to `sh`.
    pub fn with_shadings(width: u32, height: u32, shadings: &[Shading]) -> Self {
        Self {
            shadings: shadings.to_vec(),
            ..Self::new(width, height)
        }
    }

    /// Like `with_shadings`, with an initial CTM (the page's user→device
    /// matrix). Lets callers pass the matrix directly instead of serializing a
    /// `cm` operator into the content stream (no ASCII round-trip, no copy).
    pub fn with_initial_ctm(width: u32, height: u32, shadings: &[Shading], ctm: [f64; 6]) -> Self {
        let mut s = Self::with_shadings(width, height, shadings);
        s.gs.ctm = Ctm(ctm);
        s.base_ctm = Ctm(ctm);
        s
    }

    /// Attach the page's resolved Form XObjects for recursive `Do` rendering.
    pub fn with_xobjects(mut self, xobjects: Vec<XObject>) -> Self {
        self.xobjects = Arc::new(xobjects);
        self
    }

    /// Attach the page's resolved Image XObjects for streaming `Do` painting.
    pub fn with_images(mut self, images: Vec<ImageX>) -> Self {
        self.images = Arc::new(images);
        self
    }

    /// Set the source file path: image streams are re-opened and seeked here
    /// at paint time (RSS-safe for huge images).
    pub fn with_image_path(mut self, path: PathBuf) -> Self {
        self.image_path = Some(path);
        self
    }

    /// Attach the page's resolved ExtGState entries for the `gs` operator.
    pub fn with_gstates(mut self, gstates: Vec<ExtGState>) -> Self {
        self.gstates = gstates;
        self
    }

    /// Attach the page's resolved embedded fonts for the `Tf` operator.
    pub fn with_fonts(mut self, fonts: Vec<(Vec<u8>, crate::font::Font)>) -> Self {
        self.fonts = Arc::new(fonts.into_iter().map(|(n, f)| (n, Arc::new(f))).collect());
        self
    }

    /// Attach the page's resolved tiling patterns for `Pattern` colorspaces.
    pub fn with_patterns(mut self, patterns: Vec<(Vec<u8>, Pattern)>) -> Self {
        self.patterns = Arc::new(patterns);
        self
    }

    /// Attach resolved optional-content `/Properties` visibility entries.
    pub fn with_oc_props(mut self, oc_props: Vec<(Vec<u8>, Option<bool>)>) -> Self {
        self.oc_props = Arc::new(oc_props);
        self
    }

    /// Interpret a content stream into an RGB image. Per ISO 32000-1 §11.4.7,
    /// the page is an isolated transparency group starting transparent and
    /// flattened onto opaque white paper at the end (so non-Normal blends such
    /// as `/Difference` over unpainted pixels yield the source color unchanged).
    pub fn run(&mut self, content: &[u8]) -> Result<Rgb> {
        let mut out = Rgb::black(self.width, self.height);
        let n = (self.width as usize).saturating_mul(self.height as usize);
        let mut page_alpha = vec![0u8; n];
        self.run_into(content, &mut out, Some(&mut page_alpha))?;
        for (px, &a) in out
            .data
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(page_alpha.iter())
        {
            if a == 255 {
                continue;
            }
            let inv = 255 - a;
            px[0] = px[0].saturating_add(inv);
            px[1] = px[1].saturating_add(inv);
            px[2] = px[2].saturating_add(inv);
        }
        Ok(out)
    }

    /// Interpret `content` painting directly into the caller's framebuffer
    /// `out`. Nested `Do` recursion reuses this so a Form XObject paints into
    /// the page buffer in device space — no intermediate buffer, no blit.
    /// `ga` is the isolated-group alpha band when rendering a transparency
    /// group (page rendering: `None`).
    fn run_into(&mut self, content: &[u8], out: &mut Rgb, mut ga: Option<&mut [u8]>) -> Result<()> {
        let mut parser = Parser::new(content);
        let mut args: Vec<Val<'_>> = Vec::new();
        while let Some(v) = parser.next_val() {
            match v {
                Val::Op(op) => {
                    self.dispatch(&op, &args, out, ga.as_deref_mut());
                    args.clear();
                    if self.err.is_some() {
                        break; // hard failure: stop parsing, fall back to MuPDF
                    }
                }
                other => args.push(other),
            }
        }
        self.flush_pending_fill(out, ga);
        match self.err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn num(&self, args: &[Val], i: usize) -> Option<f64> {
        args.get(i).and_then(Val::as_f64)
    }

    fn nums(&self, args: &[Val], n: usize) -> Option<[f64; 6]> {
        if args.len() < n || !args.iter().take(n).all(|a| a.as_f64().is_some()) {
            return None;
        }
        let mut out = [0.0; 6];
        for (o, v) in out.iter_mut().zip(args.iter()) {
            *o = v.as_f64()?;
        }
        Some(out)
    }

    fn dispatch(&mut self, op: &[u8], args: &[Val], out: &mut Rgb, mut ga: Option<&mut [u8]>) {
        if self.pending_fill.is_some()
            && !matches!(
                op,
                b"m" | b"l"
                    | b"c"
                    | b"v"
                    | b"y"
                    | b"h"
                    | b"re"
                    | b"W"
                    | b"W*"
                    | b"n"
                    | b"f"
                    | b"F"
                    | b"f*"
                    | b"rg"
                    | b"g"
                    | b"k"
                    | b"cs"
                    | b"sc"
                    | b"scn"
                    | b"RG"
                    | b"G"
                    | b"K"
                    | b"CS"
                    | b"SC"
                    | b"SCN"
                    | b"ri"
                    | b"i"
                    | b"q"
                    | b"Q"
                    | b"BMC"
                    | b"BDC"
                    | b"EMC"
                    | b"cm"
                    | b"w"
                    | b"J"
                    | b"j"
                    | b"M"
                    | b"d"
                    | b"BT"
                    | b"ET"
                    | b"Tf"
                    | b"Tc"
                    | b"Tw"
                    | b"Tz"
                    | b"TL"
                    | b"Tr"
                    | b"Ts"
            )
        {
            self.flush_pending_fill(out, ga.as_deref_mut());
        }
        match op {
            b"m" => {
                if let (Some(x), Some(y)) = (self.num(args, 0), self.num(args, 1)) {
                    self.flush_sub();
                    self.path = vec![Point { x, y }];
                }
            }
            b"l" => {
                if let (Some(x), Some(y)) = (self.num(args, 0), self.num(args, 1)) {
                    self.path.push(Point { x, y });
                }
            }
            b"c" => {
                if let Some([x1, y1, x2, y2, x3, y3]) = self.nums(args, 6) {
                    let start = self.path.last().copied().unwrap_or(Point { x: x1, y: y1 });
                    let c1 = Point { x: x1, y: y1 };
                    let c2 = Point { x: x2, y: y2 };
                    self.flatten_cubic(start, c1, c2, Point { x: x3, y: y3 });
                }
            }
            b"v" | b"y" => {
                // ISO 32000-1 §8.5.2.3 / Table 109: no reflection. `v x2 y2 x3 y3`
                // uses the current point and (x2,y2) as control points;
                // `y x1 y1 x3 y3` uses (x1,y1) and the endpoint (x3,y3), so its
                // second control point coincides with the final point.
                if let Some([a, b, c, d]) = self.nums2(args, 4) {
                    let cur = self.path.last().copied().unwrap_or(Point::default());
                    let end = Point { x: c, y: d };
                    let (c1, c2) = if op == b"v" {
                        (cur, Point { x: a, y: b })
                    } else {
                        (Point { x: a, y: b }, end)
                    };
                    self.flatten_cubic(cur, c1, c2, end);
                }
            }
            b"re" => {
                if let (Some(x), Some(y), Some(w), Some(h)) = (
                    self.num(args, 0),
                    self.num(args, 1),
                    self.num(args, 2),
                    self.num(args, 3),
                ) {
                    self.flush_sub();
                    self.path = vec![
                        Point { x, y },
                        Point { x: x + w, y },
                        Point { x: x + w, y: y + h },
                        Point { x, y: y + h },
                        Point { x, y },
                    ];
                }
            }
            b"h" => {
                if let (Some(first), Some(last)) =
                    (self.path.first().copied(), self.path.last().copied())
                {
                    if self.path.len() == 1 || first.x != last.x || first.y != last.y {
                        self.path.push(first);
                    }
                }
            }
            b"W" | b"W*" => {
                // ISO 32000-1 §8.5.4: defer clip application until the next
                // painting operator (`f`, `S`, `B`, ...) or `n` consumes the path.
                let rule = if op == b"W" {
                    FillRule::Nonzero
                } else {
                    FillRule::EvenOdd
                };
                self.pending_clip = Some(rule);
            }
            b"n" => {
                self.flush_sub();
                if let Some(rule) = self.pending_clip.take() {
                    let device = self.device_subs();
                    self.push_clip(&device, rule, out, ga);
                }
                self.path.clear();
                self.subs.clear();
            }
            b"f" | b"F" => self.paint(out, ga, PaintMode::Fill(FillRule::Nonzero)),
            b"f*" => self.paint(out, ga, PaintMode::Fill(FillRule::EvenOdd)),
            b"S" => self.paint(out, ga, PaintMode::Stroke),
            b"s" => {
                // Close every subpath, then stroke.
                self.flush_sub();
                self.close_subpaths();
                self.paint(out, ga, PaintMode::Stroke);
            }
            b"B" | b"b" => {
                // Close every subpath, then fill and stroke.
                self.flush_sub();
                self.close_subpaths();
                self.paint(out, ga, PaintMode::FillStroke(FillRule::Nonzero));
            }
            b"B*" | b"b*" => {
                self.flush_sub();
                self.close_subpaths();
                self.paint(out, ga, PaintMode::FillStroke(FillRule::EvenOdd));
            }
            b"q" => {
                // Save (share) the current state — clip included — restored
                // by `Q`. The old `clip_mask.take()` dropped the active clip,
                // so paints between `q` and `Q` ignored it. Depth-capped:
                // deeper `q` are no-ops (guion_q/clip_hondo stay bounded).
                if self.stack.len() < Q_DEPTH_CAP {
                    self.stack.push(self.gs.clone());
                    self.clip_stack
                        .push((self.clip_mask.clone(), self.clip_bbox));
                }
            }
            b"Q" => {
                if let Some(gs) = self.stack.pop() {
                    self.gs = gs;
                }
                if let Some((mask, bbox)) = self.clip_stack.pop() {
                    let same = match (&self.clip_mask, &mask) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        _ => false,
                    };
                    if !same {
                        self.flush_pending_fill(out, ga);
                        self.clip_aa_valid = false;
                        self.clip_aa_pixels.clear();
                    }
                    self.clip_mask = mask;
                    self.clip_bbox = bbox;
                }
            }
            b"cm" => {
                if let Some([a, b, c, d, e, f]) = self.nums(args, 6) {
                    let m = Ctm([a, b, c, d, e, f]);
                    self.gs.ctm = self.gs.ctm.then(m);
                }
            }
            b"w" => {
                if let Some(w) = self.num(args, 0) {
                    self.gs.line_width = w;
                }
            }
            b"J" => self.gs.cap = args.first().and_then(Val::as_i64).unwrap_or(0),
            b"j" => self.gs.join = args.first().and_then(Val::as_i64).unwrap_or(0),
            b"M" => {
                if let Some(m) = self.num(args, 0) {
                    self.gs.miter = m;
                }
            }
            b"d" => {
                // Dash array (args[0]) + phase (args[1]); stored for the
                // duty-cycle engine (subsystem H).
                self.gs.dash_phase = self.num(args, 1).unwrap_or(0.0);
                match args.first() {
                    Some(Val::Array(arr)) => {
                        self.gs.dash = arr.iter().filter_map(|v| v.as_f64()).collect()
                    }
                    _ => self.gs.dash = Vec::new().into(),
                }
            }
            b"G" | b"g" => {
                if let Some(gv) = self.num(args, 0) {
                    let c = Color {
                        cs: 0,
                        v: [gv, 0.0, 0.0, 0.0],
                    };
                    if op == b"G" {
                        self.gs.stroke = c;
                        self.gs.stroke_cs = 0;
                    } else {
                        self.gs.fill = c;
                        self.gs.fill_cs = 0;
                    }
                }
            }
            b"RG" | b"rg" => {
                if let Some([r, g, b, ..]) = self.nums3(args) {
                    let c = Color {
                        cs: 1,
                        v: [r, g, b, 0.0],
                    };
                    if op == b"RG" {
                        self.gs.stroke = c;
                        self.gs.stroke_cs = 1;
                    } else {
                        self.gs.fill = c;
                        self.gs.fill_cs = 1;
                    }
                }
            }
            b"K" | b"k" => {
                if let Some([c, m, y, k, ..]) = self.nums3(args) {
                    let c4 = Color {
                        cs: 2,
                        v: [c, m, y, k],
                    };
                    if op == b"K" {
                        self.gs.stroke = c4;
                        self.gs.stroke_cs = 2;
                    } else {
                        self.gs.fill = c4;
                        self.gs.fill_cs = 2;
                    }
                }
            }
            b"CS" | b"cs" => {
                // Set the stroke (CS) / fill (cs) colorspace. Supports device
                // spaces and `Pattern` (or `[/Pattern /Device...]`).
                let mut base_cs = 0u8;
                let cs = match args.first() {
                    Some(Val::Name(n)) => match n.as_ref() {
                        b"DeviceGray" => Some(0),
                        b"DeviceRGB" => Some(1),
                        b"DeviceCMYK" => Some(2),
                        b"Pattern" => Some(3),
                        _ => None,
                    },
                    Some(Val::Array(a)) if matches!(a.first(), Some(Val::Name(n)) if n.as_ref() == b"Pattern") => {
                        match a.get(1) {
                            None => Some(3),
                            Some(Val::Name(n)) => match n.as_ref() {
                                b"DeviceGray" => {
                                    base_cs = 0;
                                    Some(3)
                                }
                                b"DeviceRGB" => {
                                    base_cs = 1;
                                    Some(3)
                                }
                                b"DeviceCMYK" => {
                                    base_cs = 2;
                                    Some(3)
                                }
                                _ => None,
                            },
                            _ => None,
                        }
                    }
                    _ => None,
                };
                match cs {
                    Some(c) => {
                        if op == b"CS" {
                            self.gs.stroke_cs = c;
                            if c == 3 {
                                self.gs.stroke_pat_base_cs = base_cs;
                            }
                        } else {
                            self.gs.fill_cs = c;
                            if c == 3 {
                                self.gs.fill_pat_base_cs = base_cs;
                            }
                        }
                    }
                    None => self.unsupported(op),
                }
            }
            b"SC" | b"sc" | b"SCN" | b"scn" => {
                let stroke = op == b"SC" || op == b"SCN";
                let cs = if stroke {
                    self.gs.stroke_cs
                } else {
                    self.gs.fill_cs
                };
                if cs == 3 {
                    let Some(Val::Name(pname)) = args.last() else {
                        self.unsupported(op);
                        return;
                    };
                    let pname: &[u8] = pname;
                    let Some((_, pat)) = self.patterns.iter().find(|(n, _)| n.as_slice() == pname)
                    else {
                        self.unsupported(op);
                        return;
                    };
                    let pat = pat.clone();
                    if pat.as_shading().is_none() && pat.inner().paint_type == 2 {
                        let base_cs = if stroke {
                            self.gs.stroke_pat_base_cs
                        } else {
                            self.gs.fill_pat_base_cs
                        };
                        let needed = match base_cs {
                            0 => 1,
                            1 => 3,
                            _ => 4,
                        };
                        if args.len() < needed + 1 {
                            self.unsupported(op);
                            return;
                        }
                        let mut v = [0.0; 4];
                        for (i, slot) in v.iter_mut().enumerate().take(needed) {
                            let Some(x) = self.num(args, i) else {
                                self.unsupported(op);
                                return;
                            };
                            *slot = x;
                        }
                        let color = Color { cs: base_cs, v };
                        if stroke {
                            self.gs.stroke = color;
                        } else {
                            self.gs.fill = color;
                        }
                    }
                    if stroke {
                        self.gs.stroke_pattern = Some(pat);
                    } else {
                        self.gs.fill_pattern = Some(pat);
                    }
                    return;
                }
                let n = match cs {
                    0 => 1,
                    1 => 3,
                    _ => 4,
                };
                if args.len() < n {
                    self.unsupported(op);
                    return;
                }
                let mut v = [0.0; 4];
                let mut ok = true;
                for (i, slot) in v.iter_mut().enumerate().take(n) {
                    match self.num(args, i) {
                        Some(x) => *slot = x,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    self.unsupported(op);
                    return;
                }
                let color = Color { cs, v };
                if stroke {
                    self.gs.stroke = color;
                } else {
                    self.gs.fill = color;
                }
            }
            // Inline images fall back cleanly to MuPDF.
            b"BI" | b"ID" | b"EI" => self.unsupported(op),
            b"BMC" => self.mc_stack.push(None),
            b"BDC" => {
                if matches!(args.first(), Some(Val::Name(n)) if n.as_ref() == b"OC") {
                    match args.get(1) {
                        Some(Val::Name(pname)) => {
                            let pname: &[u8] = pname;
                            match self.oc_props.iter().find(|(n, _)| n.as_slice() == pname) {
                                Some((_, Some(vis))) => {
                                    if !*vis {
                                        self.oc_hidden_depth += 1;
                                    }
                                    self.mc_stack.push(Some(*vis));
                                }
                                _ => self.unsupported(b"BDC"),
                            }
                        }
                        _ => self.unsupported(b"BDC"),
                    }
                } else {
                    self.mc_stack.push(None);
                }
            }
            b"EMC" => {
                if let Some(Some(false)) = self.mc_stack.pop() {
                    self.oc_hidden_depth = self.oc_hidden_depth.saturating_sub(1);
                }
            }
            // Text (ISO 32000-1 §9.4). Render mode other than fill (0) falls
            // back to MuPDF.
            b"BT" => {
                self.gs.tm = Ctm::ID;
                self.gs.tlm = Ctm::ID;
            }
            b"ET" => {}
            b"Tf" => self.op_tf(args),
            b"Td" => self.op_td(args, false),
            b"TD" => self.op_td(args, true),
            b"Tm" => {
                if let Some([a, b, c, d, e, f]) = self.nums(args, 6) {
                    let m = Ctm([a, b, c, d, e, f]);
                    self.gs.tlm = m;
                    self.gs.tm = m;
                }
            }
            b"T*" => {
                let mv = Ctm([1.0, 0.0, 0.0, 1.0, 0.0, -self.gs.tl]);
                self.gs.tlm = self.gs.tlm.then(mv);
                self.gs.tm = self.gs.tlm;
            }
            b"Tc" => {
                if let Some(v) = self.num(args, 0) {
                    self.gs.tc = v;
                }
            }
            b"Tw" => {
                if let Some(v) = self.num(args, 0) {
                    self.gs.tw = v;
                }
            }
            b"Tz" => {
                if let Some(v) = self.num(args, 0) {
                    self.gs.tz = v;
                }
            }
            b"TL" => {
                if let Some(v) = self.num(args, 0) {
                    self.gs.tl = v;
                }
            }
            b"Ts" => {
                if let Some(v) = self.num(args, 0) {
                    self.gs.ts = v;
                }
            }
            b"Tr" => {
                self.gs.tr = args.first().and_then(Val::as_i64).unwrap_or(0);
                if self.gs.tr != 0 {
                    self.unsupported(b"Tr");
                }
            }
            b"Tj" => self.op_show(args, out, ga, false),
            b"TJ" => self.op_show(args, out, ga, true),
            b"'" => {
                let mv = Ctm([1.0, 0.0, 0.0, 1.0, 0.0, -self.gs.tl]);
                self.gs.tlm = self.gs.tlm.then(mv);
                self.gs.tm = self.gs.tlm;
                self.op_show(args, out, ga, false);
            }
            b"\"" => {
                if args.len() < 3 {
                    self.unsupported(b"\"");
                    return;
                }
                if let Some(v) = self.num(args, 0) {
                    self.gs.tw = v;
                }
                if let Some(v) = self.num(args, 1) {
                    self.gs.tc = v;
                }
                let mv = Ctm([1.0, 0.0, 0.0, 1.0, 0.0, -self.gs.tl]);
                self.gs.tlm = self.gs.tlm.then(mv);
                self.gs.tm = self.gs.tlm;
                self.op_show(&args[2..], out, ga, false);
            }
            b"gs" => self.op_gs(args),
            b"Do" => self.op_do(args, out, ga),
            b"sh" => self.op_sh(args, out, ga),
            _ => {}
        }
    }

    /// Record the first hard failure (unsupported operator/resource): the
    /// caller reads it from `run` and falls back to MuPDF. Tolerant skips
    /// (malformed tokens) never call this.
    fn unsupported(&mut self, op: &[u8]) {
        if self.err.is_none() {
            self.err = Some(Error(format!(
                "unsupported content feature: {}",
                String::from_utf8_lossy(op)
            )));
        }
    }

    /// `gs`: apply an ExtGState — fill/stroke alpha (`ca`/`CA`). The soft mask
    /// (`/SMask`) and non-Normal blend modes are not composited yet: they
    /// hard-error so the caller falls back to MuPDF instead of blending wrong.
    fn op_gs(&mut self, args: &[Val]) {
        let Some(Val::Name(name)) = args.first() else {
            self.unsupported(b"gs");
            return;
        };
        let name: &[u8] = name;
        let Some(g) = self.gstates.iter().find(|g| g.name.as_slice() == name) else {
            self.unsupported(b"gs");
            return;
        };
        // Soft mask: rasterise the /G source into a luminosity/alpha mask.
        let new_smask = if let Some(sm) = g.smask.as_ref() {
            match sm.form.as_ref() {
                Some(xo) => match self.render_smask(xo, sm.s) {
                    Ok(m) => Some(Arc::from(m)),
                    Err(e) => {
                        if self.err.is_none() {
                            self.err = Some(e);
                        }
                        return;
                    }
                },
                None => {
                    self.unsupported(b"gs");
                    return;
                }
            }
        } else if g.clear_smask {
            None
        } else {
            self.gs.smask.clone()
        };
        self.gs.smask = new_smask;
        // SoftLight lacks an implementation: hard-error (MuPDF fallback).
        if !crate::gstate::blend_supported(g.bm) {
            self.unsupported(b"gs");
            return;
        }
        if g.fill_alpha_set {
            self.gs.fill_alpha = g.fill_alpha;
        }
        if g.stroke_alpha_set {
            self.gs.stroke_alpha = g.stroke_alpha;
        }
        self.gs.blend = g.bm;
    }

    /// Rasterise a soft-mask `/G` source into a page-sized mask.
    /// `/S` 0 = Luminosity (backdrop starts at black `[0, 0, 0]`, ISO 32000-1 §11.6.5.2),
    /// `/S` 1 = Alpha (group alpha channel).
    fn render_smask(&self, xo: &XObject, s: u8) -> Result<Vec<u8>> {
        let ctm = self.gs.ctm.then(Ctm(xo.matrix));
        let (bx0, by0, bx1, by1) = mapped_bbox(ctm, xo.bbox, self.width, self.height);
        let fonts: Vec<(Vec<u8>, Arc<crate::font::Font>)> = xo
            .fonts
            .iter()
            .map(|(n, f)| (n.clone(), Arc::new(f.clone())))
            .collect();
        let mut nested = Interp {
            width: self.width,
            height: self.height,
            gs: GState {
                ctm,
                ..GState::default()
            },
            base_ctm: self.base_ctm,
            stack: Vec::new(),
            clip_mask: None,
            clip_bbox: Some((bx0, by0, bx1, by1)),
            clip_stack: Vec::new(),
            pending_fill: None,
            clip_aa_pixels: Vec::new(),
            clip_aa_valid: false,
            path: Vec::new(),
            subs: Vec::new(),
            pending_clip: None,
            scratch: RasterScratch::default(),
            form_cache: std::collections::HashMap::new(),
            form_cache_bytes: 0,
            shadings: xo.shadings.clone(),
            xobjects: Arc::new(xo.xobjects.clone()),
            images: Arc::new(xo.images.clone()),
            image_path: self.image_path.clone(),
            gstates: xo.gstates.clone(),
            fonts: Arc::new(fonts),
            patterns: Arc::new(xo.patterns.clone()),
            oc_props: Arc::new(Vec::new()),
            mc_stack: Vec::new(),
            oc_hidden_depth: 0,
            xobj_depth: 0,
            err: None,
        };
        let n = (self.width as usize) * (self.height as usize);
        if s == 1 {
            let mut buf = Rgb::black(self.width, self.height);
            let mut galpha = vec![0u8; n];
            nested.run_into(&xo.content, &mut buf, Some(&mut galpha))?;
            zero_outside(&mut galpha, self.width, self.height, (bx0, by0, bx1, by1));
            Ok(galpha)
        } else {
            let mut buf = Rgb::black(self.width, self.height);
            nested.run_into(&xo.content, &mut buf, None)?;
            let mut mask = vec![0u8; n];
            let x0 = (bx0 as usize).min(self.width as usize);
            let y0 = (by0 as usize).min(self.height as usize);
            let x1 = (bx1 as usize).min(self.width as usize);
            let y1 = (by1 as usize).min(self.height as usize);
            let w = self.width as usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let r = buf.data[i * 3] as f64;
                    let g = buf.data[i * 3 + 1] as f64;
                    let b = buf.data[i * 3 + 2] as f64;
                    mask[i] = (0.30 * r + 0.59 * g + 0.11 * b).round().clamp(0.0, 255.0) as u8;
                }
            }
            Ok(mask)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn op_do(&mut self, args: &[Val], out: &mut Rgb, ga: Option<&mut [u8]>) {
        if self.oc_hidden_depth > 0 {
            return;
        }
        let Some(Val::Name(name)) = args.first() else {
            self.unsupported(b"Do");
            return;
        };
        let name: &[u8] = name;
        let Some(xo) = self
            .xobjects
            .iter()
            .find(|x| x.name.as_slice() == name)
            .cloned()
        else {
            if let Some(img) = self
                .images
                .iter()
                .find(|i| i.name.as_slice() == name)
                .cloned()
            {
                if let Err(e) = self.paint_image(&img, out, ga) {
                    if self.err.is_none() {
                        self.err = Some(e);
                    }
                }
                return;
            }
            self.err = Some(Error(format!(
                "unsupported content feature: Do /{}",
                String::from_utf8_lossy(name)
            )));
            return;
        };
        if self.xobj_depth >= XOBJ_DEPTH_CAP {
            self.err = Some(Error(format!(
                "unsupported content feature: Do /{}",
                String::from_utf8_lossy(name)
            )));
            return;
        }
        // CTM x Matrix (`then` puts its argument on the left, as in `op_sh`).
        let ctm = self.gs.ctm.then(Ctm(xo.matrix));
        let bbox_rect = mapped_bbox(ctm, xo.bbox, self.width, self.height);
        // Clip Form XObject content to its /BBox (ISO 32000-1 §8.10.2).
        let form_clip_bbox = match self.clip_bbox {
            Some(c) => (
                c.0.max(bbox_rect.0),
                c.1.max(bbox_rect.1),
                c.2.min(bbox_rect.2),
                c.3.min(bbox_rect.3),
            ),
            None => bbox_rect,
        };
        if form_clip_bbox.2 <= form_clip_bbox.0 || form_clip_bbox.3 <= form_clip_bbox.1 {
            return;
        }
        let xo_fonts: Arc<Vec<(Vec<u8>, Arc<crate::font::Font>)>> = Arc::new(
            xo.fonts
                .iter()
                .map(|(n, f)| (n.clone(), Arc::new(f.clone())))
                .collect(),
        );
        let xo_patterns = Arc::new(xo.patterns.clone());
        if xo.isolated {
            let blend = self.gs.blend;
            let separable = crate::gstate::blend_separable(blend);
            let ca = self.gs.fill_alpha;
            let smask = self.gs.smask.as_deref();
            let clip_mask = self.clip_mask.as_deref();
            let w = self.width as usize;
            let sw = 3 * w;

            // Canonical affine-equivariant cache for repeated isolated Forms:
            // first visit renders directly and records `Seen`; second visit
            // builds a canonical bbox bitmap (shared across nested `Do` calls)
            // and resamples/composites it for every subsequent transform.
            let [bx0, by0, bx1, by1] = xo.bbox;
            let bw_u = bx1 - bx0;
            let bh_u = by1 - by0;
            let lin_scale = ctm.0[0].hypot(ctm.0[1]).max(ctm.0[2].hypot(ctm.0[3]));
            let can_cache = xo.obj_num != 0
                && bw_u.is_finite()
                && bh_u.is_finite()
                && bw_u > 0.0
                && bh_u > 0.0
                && lin_scale.is_finite()
                && lin_scale > 0.0;

            if can_cache {
                let mut hit = false;
                if let Some(FormCacheEntry::Ready(cf)) = self.form_cache.get(&xo.obj_num) {
                    let at_cap = cf.w >= 1024 || cf.h >= 1024;
                    if at_cap || lin_scale <= cf.scale * 1.25 + 1e-6 {
                        if let Some(inv) = invert_ctm(ctm) {
                            composite_cached_form(
                                out,
                                ga,
                                cf,
                                inv,
                                form_clip_bbox,
                                w,
                                sw,
                                clip_mask,
                                smask,
                                ca,
                                blend,
                                separable,
                            );
                        }
                        return;
                    }
                    // Requested at a meaningfully higher scale than cached: rebuild below.
                    hit = true;
                }
                let seen_before =
                    hit || matches!(self.form_cache.get(&xo.obj_num), Some(FormCacheEntry::Seen));
                if seen_before {
                    let cw = (bw_u * lin_scale).ceil().clamp(1.0, 1024.0) as u32;
                    let ch = (bh_u * lin_scale).ceil().clamp(1.0, 1024.0) as u32;
                    let entry_bytes = (cw as usize) * (ch as usize) * 4;
                    if entry_bytes <= MAX_FORM_CACHE_BYTES
                        && self.form_cache_bytes + entry_bytes <= MAX_FORM_CACHE_BYTES
                    {
                        let sx = cw as f64 / bw_u;
                        let sy = ch as f64 / bh_u;
                        let canon_ctm = Ctm([sx, 0.0, 0.0, sy, -bx0 * sx, -by0 * sy]);
                        let mut gbuf = Rgb::black(cw, ch);
                        let mut galpha = vec![0u8; (cw as usize) * (ch as usize)];
                        let taken_cache = std::mem::take(&mut self.form_cache);
                        let taken_bytes = self.form_cache_bytes;
                        let mut nested = Interp {
                            width: cw,
                            height: ch,
                            gs: GState {
                                ctm: canon_ctm,
                                ..GState::default()
                            },
                            base_ctm: canon_ctm,
                            stack: Vec::new(),
                            clip_mask: None,
                            clip_bbox: Some((0.0, 0.0, cw as f64, ch as f64)),
                            clip_stack: Vec::new(),
                            pending_fill: None,
                            clip_aa_pixels: Vec::new(),
                            clip_aa_valid: false,
                            path: Vec::new(),
                            subs: Vec::new(),
                            pending_clip: None,
                            scratch: RasterScratch::default(),
                            form_cache: taken_cache,
                            form_cache_bytes: taken_bytes,
                            shadings: xo.shadings.clone(),
                            xobjects: Arc::new(xo.xobjects.clone()),
                            images: Arc::new(xo.images.clone()),
                            image_path: self.image_path.clone(),
                            gstates: xo.gstates.clone(),
                            fonts: xo_fonts.clone(),
                            patterns: xo_patterns.clone(),
                            oc_props: Arc::new(Vec::new()),
                            mc_stack: Vec::new(),
                            oc_hidden_depth: 0,
                            xobj_depth: self.xobj_depth + 1,
                            err: None,
                        };
                        let res = nested.run_into(&xo.content, &mut gbuf, Some(&mut galpha));
                        self.form_cache = nested.form_cache;
                        self.form_cache_bytes = nested.form_cache_bytes;
                        if let Err(e) = res {
                            if self.err.is_none() {
                                self.err = Some(e);
                            }
                            return;
                        }
                        let cf = CachedForm {
                            w: cw,
                            h: ch,
                            scale: sx.max(sy),
                            bbox: xo.bbox,
                            rgb: gbuf.data,
                            alpha: galpha,
                        };
                        if let Some(inv) = invert_ctm(ctm) {
                            composite_cached_form(
                                out,
                                ga,
                                &cf,
                                inv,
                                form_clip_bbox,
                                w,
                                sw,
                                self.clip_mask.as_deref(),
                                self.gs.smask.as_deref(),
                                ca,
                                blend,
                                separable,
                            );
                        }
                        if self.form_cache_bytes + entry_bytes <= MAX_FORM_CACHE_BYTES {
                            let old_bytes = match self
                                .form_cache
                                .insert(xo.obj_num, FormCacheEntry::Ready(cf))
                            {
                                Some(FormCacheEntry::Ready(old)) => {
                                    (old.w as usize) * (old.h as usize) * 4
                                }
                                _ => 0,
                            };
                            self.form_cache_bytes =
                                self.form_cache_bytes.saturating_sub(old_bytes) + entry_bytes;
                        }
                        return;
                    }
                } else {
                    self.form_cache.insert(xo.obj_num, FormCacheEntry::Seen);
                }
            }

            let n = (self.width as usize) * (self.height as usize);
            let mut gbuf = Rgb::black(self.width, self.height);
            let mut galpha = vec![0u8; n];
            let taken_cache = std::mem::take(&mut self.form_cache);
            let taken_bytes = self.form_cache_bytes;
            let mut nested = Interp {
                width: self.width,
                height: self.height,
                gs: GState {
                    ctm,
                    ..GState::default()
                },
                base_ctm: self.base_ctm,
                stack: Vec::new(),
                clip_mask: self.clip_mask.clone(),
                clip_bbox: Some(form_clip_bbox),
                clip_stack: Vec::new(),
                pending_fill: None,
                clip_aa_pixels: Vec::new(),
                clip_aa_valid: false,
                path: Vec::new(),
                subs: Vec::new(),
                pending_clip: None,
                scratch: RasterScratch::default(),
                form_cache: taken_cache,
                form_cache_bytes: taken_bytes,
                shadings: xo.shadings.clone(),
                xobjects: Arc::new(xo.xobjects.clone()),
                images: Arc::new(xo.images.clone()),
                image_path: self.image_path.clone(),
                gstates: xo.gstates.clone(),
                fonts: xo_fonts,
                patterns: xo_patterns,
                oc_props: Arc::new(Vec::new()),
                mc_stack: Vec::new(),
                oc_hidden_depth: 0,
                xobj_depth: self.xobj_depth + 1,
                err: None,
            };
            let res = nested.run_into(&xo.content, &mut gbuf, Some(&mut galpha));
            self.form_cache = nested.form_cache;
            self.form_cache_bytes = nested.form_cache_bytes;
            if let Err(e) = res {
                if self.err.is_none() {
                    self.err = Some(e);
                }
                return;
            }
            let (gdata, galpha) = (gbuf.data, galpha);
            let y0 = (form_clip_bbox.1 as usize).min(self.height as usize);
            let y1 = (form_clip_bbox.3 as usize).min(self.height as usize);
            let smask = self.gs.smask.as_deref();
            if let Some(ga) = ga {
                row_bands2(
                    &mut out.data,
                    ga,
                    y0,
                    y1,
                    sw,
                    w,
                    &(|row0, band, aband| {
                        group_rows(
                            row0,
                            band,
                            Some(aband),
                            &gdata,
                            &galpha,
                            w,
                            sw,
                            ca,
                            blend,
                            separable,
                            smask,
                        )
                    }),
                );
            } else {
                row_bands(
                    &mut out.data,
                    y0,
                    y1,
                    sw,
                    &(|row0, band| {
                        group_rows(
                            row0, band, None, &gdata, &galpha, w, sw, ca, blend, separable, smask,
                        )
                    }),
                );
            }
            return;
        }
        // Pass-through Form: clip to /BBox and use Form's own resources.
        let taken_cache = std::mem::take(&mut self.form_cache);
        let taken_bytes = self.form_cache_bytes;
        let mut nested = Interp {
            width: self.width,
            height: self.height,
            gs: GState {
                ctm,
                ..self.gs.clone()
            },
            base_ctm: self.base_ctm,
            stack: Vec::new(),
            clip_mask: self.clip_mask.clone(),
            clip_bbox: Some(form_clip_bbox),
            clip_stack: Vec::new(),
            pending_fill: None,
            clip_aa_pixels: Vec::new(),
            clip_aa_valid: false,
            path: Vec::new(),
            subs: Vec::new(),
            pending_clip: None,
            scratch: RasterScratch::default(),
            form_cache: taken_cache,
            form_cache_bytes: taken_bytes,
            shadings: xo.shadings.clone(),
            xobjects: Arc::new(xo.xobjects.clone()),
            images: Arc::new(xo.images.clone()),
            image_path: self.image_path.clone(),
            gstates: xo.gstates.clone(),
            fonts: xo_fonts,
            patterns: xo_patterns,
            oc_props: Arc::new(Vec::new()),
            mc_stack: Vec::new(),
            oc_hidden_depth: 0,
            xobj_depth: self.xobj_depth + 1,
            err: None,
        };
        let res = nested.run_into(&xo.content, out, ga);
        self.form_cache = nested.form_cache;
        self.form_cache_bytes = nested.form_cache_bytes;
        if let Err(e) = res {
            if self.err.is_none() {
                self.err = Some(e);
            }
        }
    }

    /// Paint an Image XObject by streaming its samples from the file: RSS
    /// safe (a gigapixel stream is read band by band, never materialised) and
    /// orientation-correct (device space is y-down and the stream's first row
    /// is the image top — verified against MuPDF). Axis-aligned CTMs only;
    /// rotated CTMs, image alpha/blend and odd geometries fall back to MuPDF.
    fn paint_image(
        &mut self,
        img: &ImageX,
        out: &mut Rgb,
        mut ga: Option<&mut [u8]>,
    ) -> Result<()> {
        // Pre-decoded path (/Indexed, multi-stage filters, /SMask, <= 4 MP):
        // handles arbitrary affine CTM, fill alpha, blend mode, and soft masks.
        if let Some(rgb) = img.decoded_rgb.as_ref() {
            let Some(inv) = invert_ctm(self.gs.ctm) else {
                return Ok(());
            };
            let [a, b, c, d, e, f] = self.gs.ctm.0;
            let xs = [e, a + e, c + e, a + c + e];
            let ys = [f, b + f, d + f, b + d + f];
            let xmin = xs.iter().copied().fold(f64::MAX, f64::min);
            let xmax = xs.iter().copied().fold(f64::MIN, f64::max);
            let ymin = ys.iter().copied().fold(f64::MAX, f64::min);
            let ymax = ys.iter().copied().fold(f64::MIN, f64::max);
            if !(xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite()) {
                return Ok(());
            }
            let dx0 = (xmin.floor().max(0.0)) as usize;
            let dy0 = (ymin.floor().max(0.0)) as usize;
            let dx1 = (xmax.ceil().min(out.width as f64)) as usize;
            let dy1 = (ymax.ceil().min(out.height as f64)) as usize;
            if dx1 <= dx0 || dy1 <= dy0 {
                return Ok(());
            }
            let (w_img, h_img) = (img.w as usize, img.h as usize);
            let (sm_w, sm_h) = (img.smask_size.0 as usize, img.smask_size.1 as usize);
            let sm_buf = img.smask_alpha.as_deref();
            let w_page = out.width as usize;
            let clip = self.clip_mask.as_deref();
            let gs_smask = self.gs.smask.as_deref();
            let alpha = self.gs.fill_alpha;
            let blend = self.gs.blend;
            let separable = crate::gstate::blend_separable(blend);
            let [ia, ib, ic, id, ie, iff] = inv.0;
            for y in dy0..dy1 {
                let cy = y as f64 + 0.5;
                for x in dx0..dx1 {
                    let cx = x as f64 + 0.5;
                    let u = ia * cx + ic * cy + ie;
                    let v = ib * cx + id * cy + iff;
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }
                    let ix = (u * w_img as f64).floor().clamp(0.0, (w_img - 1) as f64) as usize;
                    let iy = ((1.0 - v) * h_img as f64)
                        .floor()
                        .clamp(0.0, (h_img - 1) as f64) as usize;
                    let pidx = y * w_page + x;
                    let mut cov = 255.0;
                    if let (Some(sb), true) = (sm_buf, sm_w > 0 && sm_h > 0) {
                        let sx = (u * sm_w as f64).floor().clamp(0.0, (sm_w - 1) as f64) as usize;
                        let sy = ((1.0 - v) * sm_h as f64)
                            .floor()
                            .clamp(0.0, (sm_h - 1) as f64)
                            as usize;
                        cov *= sb[sy * sm_w + sx] as f64 / 255.0;
                    }
                    if let Some(m) = clip {
                        cov *= m[pidx] as f64 / 255.0;
                    }
                    if let Some(sm) = gs_smask {
                        cov *= sm[pidx] as f64 / 255.0;
                    }
                    cov *= alpha;
                    let ci = cov.round().clamp(0.0, 255.0) as u32;
                    if ci == 0 {
                        continue;
                    }
                    let si = (iy * w_img + ix) * 3;
                    composite_px(
                        &mut out.data,
                        pidx * 3,
                        ga.as_deref_mut(),
                        pidx,
                        [rgb[si], rgb[si + 1], rgb[si + 2]],
                        ci,
                        blend,
                        separable,
                    );
                }
            }
            return Ok(());
        }
        let [a, b, c, d, e, f] = self.gs.ctm.0;
        // Rotated CTM: the unit square maps to a tilted quad whose bbox would
        // overdraw the corners. MuPDF handles it; this path does not.
        if b.abs() > 1e-9 || c.abs() > 1e-9 || a == 0.0 || d == 0.0 {
            self.unsupported(b"Do");
            return Ok(());
        }
        // Opaque Normal without SMask only: alpha/blend/smask on images stay with MuPDF.
        if self.gs.fill_alpha < 1.0 || self.gs.blend != BM_NORMAL || self.gs.smask.is_some() {
            self.unsupported(b"Do");
            return Ok(());
        }
        let Some(path) = self.image_path.clone() else {
            self.unsupported(b"Do");
            return Ok(());
        };
        // Unit square corners -> device bbox (axis-aligned: b == c == 0).
        let xmin = e.min(a + e);
        let xmax = e.max(a + e);
        let ymin = f.min(d + f);
        let ymax = f.max(d + f);
        if !(xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite()) {
            return Ok(());
        }
        let dx0 = (xmin.floor().max(0.0)) as usize;
        let dy0 = (ymin.floor().max(0.0)) as usize;
        let dx1 = (xmax.ceil().min(out.width as f64)) as usize;
        let dy1 = (ymax.ceil().min(out.height as f64)) as usize;
        if dx1 <= dx0 || dy1 <= dy0 {
            return Ok(());
        }
        let (tw, th) = (dx1 - dx0, dy1 - dy0);
        let (w_img, h_img, comps) = (img.w as usize, img.h as usize, img.comps as usize);
        if w_img == 0 || h_img == 0 || comps == 0 {
            return Ok(());
        }
        // Device y -> image-row float. The stream's first row is the image
        // top; device y = d*y_img + f with the page's y flip folded in.
        let jfloat = |y: f64| h_img as f64 - (h_img as f64 / d) * (y - f);
        // Iterate output rows so the source-row start is monotonic (the ring
        // streams forward): d < 0 (page flip) -> ascending Y, else descending.
        let y_order: Vec<usize> = if d < 0.0 {
            (0..th).collect()
        } else {
            (0..th).rev().collect()
        };
        let box_y = img.smooth && h_img as f64 / th as f64 > 1.0;
        let box_x = img.smooth && w_img as f64 / tw as f64 > 1.0;
        // Column specs (random access within a row: no ordering constraint).
        let colmap: Vec<AxisSpec> = (0..tw)
            .map(|ox| {
                if !box_x {
                    let j = (((dx0 + ox) as f64 + 0.5 - e) / a * w_img as f64)
                        .floor()
                        .clamp(0.0, (w_img - 1) as f64) as usize;
                    return AxisSpec::single(j);
                }
                let xa = (dx0 + ox) as f64;
                let clo = (xa - e) / a * w_img as f64;
                let chi = (xa + 1.0 - e) / a * w_img as f64;
                AxisSpec::from_span(clo.min(chi), clo.max(chi), w_img)
            })
            .collect();
        // Stream source from the file handle: the mmap'd bytes are never
        // touched, so a gigapixel image costs one row buffer of RSS.
        let mut file = std::fs::File::open(&path).map_err(|e| Error(format!("image open: {e}")))?;
        file.seek(SeekFrom::Start(img.offset))
            .map_err(|e| Error(format!("image seek: {e}")))?;
        let limited = file.take(img.len);
        let mut src: Box<dyn Read> = if img.flate {
            Box::new(ZlibDecoder::new(BufReader::with_capacity(
                64 * 1024,
                limited,
            )))
        } else {
            Box::new(BufReader::with_capacity(64 * 1024, limited))
        };
        let row_bytes = w_img * comps;
        let expected = (w_img * h_img * comps) as u64;
        let mut read_total: u64 = 0;
        let mut raw = vec![0u8; row_bytes];
        let pred = img.predictor.predictor;
        let mut prev_row = if pred >= 10 {
            vec![0u8; row_bytes]
        } else {
            Vec::new()
        };
        let mut png_row = if pred >= 10 {
            vec![0u8; row_bytes + 1]
        } else {
            Vec::new()
        };
        let mut hrow = vec![0f64; tw * comps];
        let mut acc = vec![0f64; tw * comps];
        let decode = img.decode.as_slice();
        let clip = self.clip_mask.as_deref();
        let w_page = out.width as usize;
        // Horizontally filter one raw row into weighted sums (`hrow`).
        let hproc = |row: &[u8], hrow: &mut [f64]| {
            for (ox, spec) in colmap.iter().enumerate() {
                let base = ox * comps;
                for ch in 0..comps {
                    let mut v = spec.w0 * row[spec.j0 * comps + ch] as f64;
                    let mut idx = spec.f0 * comps + ch;
                    let end = spec.f1 * comps + ch;
                    while idx < end {
                        v += row[idx] as f64;
                        idx += comps;
                    }
                    if let Some(j1) = spec.j1 {
                        v += spec.w1 * row[j1 * comps + ch] as f64;
                    }
                    hrow[base + ch] = v;
                }
            }
        };
        // Circular ring of horizontally filtered rows (box mode), span+2 deep.
        let span_cap = if box_y {
            ((h_img as f64 / th as f64).ceil() as usize + 2).max(2)
        } else {
            1
        };
        let mut ring: Vec<Vec<f64>> = (0..span_cap).map(|_| vec![0f64; tw * comps]).collect();
        let mut next_src: usize = 0;
        let mut rowbuf = vec![0u8; tw * 3];
        for &oy in &y_order {
            let ya = (dy0 + oy) as f64;
            // Source-row span for this output row: box edges (smooth
            // downscale) or the single center-sampled row (nearest). Nearest
            // is the span [j, j+1) at weight 1 — the same machinery as box.
            let (lo, hi) = if box_y {
                let ja = jfloat(ya);
                let jb = jfloat(ya + 1.0);
                (
                    ja.min(jb).clamp(0.0, h_img as f64),
                    ja.max(jb).clamp(0.0, h_img as f64),
                )
            } else {
                let j = jfloat(ya + 0.5).floor().clamp(0.0, (h_img - 1) as f64);
                (j, j + 1.0)
            };
            if hi - lo < 1e-12 {
                continue;
            }
            let i0 = lo.floor() as usize;
            let i1 = (hi.ceil() as usize).min(h_img);
            let row_total = hi - lo;
            // Stream raw rows up to i1 (forward; the ring is circular and
            // span+2 deep, so consumed rows are never read back).
            while next_src < i1 {
                if pred >= 10 {
                    src.read_exact(&mut png_row)
                        .map_err(|e| Error(format!("image: stream truncated: {e}")))?;
                    crate::decompress::unfilter_png_row(
                        png_row[0],
                        &png_row[1..],
                        &prev_row,
                        &mut raw,
                        comps,
                    )?;
                    prev_row.copy_from_slice(&raw);
                } else {
                    src.read_exact(&mut raw)
                        .map_err(|e| Error(format!("image: stream truncated: {e}")))?;
                    if pred == 2 {
                        for i in comps..row_bytes {
                            raw[i] = raw[i].wrapping_add(raw[i - comps]);
                        }
                    }
                }
                read_total += row_bytes as u64;
                if read_total > expected {
                    return Err(Error("image: stream exceeds geometry".into()));
                }
                if box_y {
                    hproc(&raw, &mut ring[next_src % span_cap]);
                } else {
                    hproc(&raw, &mut hrow);
                }
                next_src += 1;
            }
            acc.iter_mut().for_each(|v| *v = 0.0);
            for j in i0..i1 {
                let wgt = hi.min(j as f64 + 1.0) - lo.max(j as f64);
                if wgt <= 0.0 {
                    continue;
                }
                let src_row: &[f64] = if box_y { &ring[j % span_cap] } else { &hrow };
                for (slot, v) in acc.iter_mut().zip(src_row.iter()) {
                    *slot += wgt * v;
                }
            }
            // Decoded row bytes, then blit under the clip.
            for ox in 0..tw {
                let denom = colmap[ox].total * row_total;
                if denom <= 0.0 {
                    continue;
                }
                for ch in 0..comps {
                    let mut v = (acc[ox * comps + ch] / denom).round().clamp(0.0, 255.0);
                    if !decode.is_empty() {
                        let dl = decode[2 * ch];
                        let dh = decode[2 * ch + 1];
                        v = (dl + (v / 255.0) * (dh - dl)).clamp(0.0, 1.0) * 255.0;
                    }
                    let byte = v.round() as u8;
                    rowbuf[ox * 3 + ch] = byte;
                    if comps == 1 {
                        rowbuf[ox * 3 + 1] = byte;
                        rowbuf[ox * 3 + 2] = byte;
                    }
                }
            }
            let row_px = (dy0 + oy) * w_page + dx0;
            let base = row_px * 3;
            match clip {
                None => {
                    out.data[base..base + tw * 3].copy_from_slice(&rowbuf);
                    if let Some(g) = ga.as_deref_mut() {
                        g[row_px..row_px + tw].fill(255);
                    }
                }
                Some(m) => {
                    for ox in 0..tw {
                        let cov = m[row_px + ox] as u32;
                        if cov == 0 {
                            continue;
                        }
                        let src = [rowbuf[ox * 3], rowbuf[ox * 3 + 1], rowbuf[ox * 3 + 2]];
                        composite_px(
                            &mut out.data,
                            base + ox * 3,
                            ga.as_deref_mut(),
                            row_px + ox,
                            src,
                            cov,
                            BM_NORMAL,
                            true,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `sh`: paint a type-1 (function-based) shading. Rows run in parallel
    /// (each pixel's function evaluation is independent); the clip mask ANDs
    /// like every other paint. Unsupported shadings set `err` (MuPDF fallback).
    fn op_sh(&mut self, args: &[Val], out: &mut Rgb, ga: Option<&mut [u8]>) {
        if self.oc_hidden_depth > 0 {
            return;
        }
        let Some(Val::Name(name)) = args.first() else {
            self.err = Some(Error("sh: missing shading name".into()));
            return;
        };
        let name: &[u8] = name;
        let Some(sh) = self.shadings.iter().find(|s| s.name.as_slice() == name) else {
            self.err = Some(Error(format!(
                "sh: unknown shading {}",
                String::from_utf8_lossy(name)
            )));
            return;
        };
        match sh.stype {
            1 => {}
            2 => {
                // Own the shading: `op_sh_axial` takes `&mut self`, while `sh`
                // borrows `self.shadings`. Axial shadings carry a small
                // `Func2`, so the clone is cheap.
                let sh = sh.clone();
                return self.op_sh_axial(&sh, out, ga);
            }
            3 => {
                // Same ownership dance as type 2 (small `Func2` clone).
                let sh = sh.clone();
                return self.op_sh_radial(&sh, out, ga);
            }
            5 => {
                // Type-5 lattice mesh. The `Arc`'d mesh makes the clone cheap;
                // `op_sh_mesh` rasterises the triangles with Gouraud shading.
                let sh = sh.clone();
                return self.op_sh_mesh(&sh, out, ga);
            }
            other => {
                self.err = Some(Error(format!("sh: shading type {other} unsupported")));
                return;
            }
        }
        let Some(ShadeFunc::Ps(func)) = sh.func.as_ref() else {
            self.err = Some(Error("sh: shading without a type-4 function".into()));
            return;
        };
        // Shading space -> user (Matrix) -> device (CTM): Matrix × CTM order
        // via `then` (its argument lands on the left).
        let m = self.gs.ctm.then(Ctm(sh.matrix));
        let Some(inv) = invert_ctm(m) else {
            return; // singular: nothing paintable
        };
        // Device region: /BBox mapped (else the page), intersected with clip.
        let (mut rx0, mut ry0, mut rx1, mut ry1) = match sh.bbox {
            Some(bbox) => mapped_bbox(m, bbox, self.width, self.height),
            None => (0.0, 0.0, self.width as f64, self.height as f64),
        };
        if let Some((a, b, c, d)) = self.clip_bbox {
            rx0 = rx0.max(a);
            ry0 = ry0.max(b);
            rx1 = rx1.min(c);
            ry1 = ry1.min(d);
        }
        if rx1 <= rx0 || ry1 <= ry0 {
            return;
        }
        let x0 = rx0 as usize;
        let y0 = ry0 as usize;
        let x1 = (rx1 as usize).min(self.width as usize);
        let y1 = (ry1 as usize).min(self.height as usize);
        let w = self.width as usize;
        let sw = 3 * w;
        let comps = sh.comps;
        let domain = sh.domain.clone();
        // Type-1 shadings have no `/Extend` (that key belongs to type 2/3);
        // inputs outside the domain are simply not painted.
        let extend = [false, false];
        let mask = self.clip_mask.as_deref();
        // `gs` state a shading must respect: /SMask, `ca`, `BM`.
        let smask = self.gs.smask.as_deref();
        let alpha = self.gs.fill_alpha;
        let blend = self.gs.blend;
        let separable = crate::gstate::blend_separable(blend);
        let mut aborted = std::sync::atomic::AtomicBool::new(false);
        if let Some(ga) = ga {
            if func.simd_safe() && !func.has_feistel() {
                use rayon::prelude::*;
                out.data[y0 * sw..y1 * sw]
                    .par_chunks_mut(sw)
                    .zip(ga[y0 * w..y1 * w].par_chunks_mut(w))
                    .enumerate()
                    .for_each(|(i, (band, aband))| {
                        sh1_band(
                            y0 + i,
                            band,
                            Some(aband),
                            w,
                            sw,
                            x0,
                            x1,
                            inv,
                            func,
                            &domain,
                            extend,
                            comps,
                            mask,
                            smask,
                            alpha,
                            blend,
                            separable,
                            &aborted,
                        )
                    });
            } else {
                row_bands2(
                    &mut out.data,
                    ga,
                    y0,
                    y1,
                    sw,
                    w,
                    &(|row0, band, aband| {
                        sh1_band(
                            row0,
                            band,
                            Some(aband),
                            w,
                            sw,
                            x0,
                            x1,
                            inv,
                            func,
                            &domain,
                            extend,
                            comps,
                            mask,
                            smask,
                            alpha,
                            blend,
                            separable,
                            &aborted,
                        )
                    }),
                );
            }
        } else if func.simd_safe() && !func.has_feistel() {
            use rayon::prelude::*;
            out.data[y0 * sw..y1 * sw]
                .par_chunks_mut(sw)
                .enumerate()
                .for_each(|(i, band)| {
                    sh1_band(
                        y0 + i,
                        band,
                        None,
                        w,
                        sw,
                        x0,
                        x1,
                        inv,
                        func,
                        &domain,
                        extend,
                        comps,
                        mask,
                        smask,
                        alpha,
                        blend,
                        separable,
                        &aborted,
                    )
                });
        } else {
            row_bands(
                &mut out.data,
                y0,
                y1,
                sw,
                &(|row0, band| {
                    sh1_band(
                        row0, band, None, w, sw, x0, x1, inv, func, &domain, extend, comps, mask,
                        smask, alpha, blend, separable, &aborted,
                    )
                }),
            );
        }
        if *aborted.get_mut() {
            self.err = Some(Error("sh: type-4 shading evaluation failed".into()));
        }
    }

    /// `sh` type 2 (axial gradient): project each pixel onto the axis
    /// `/Coords [x0 y0 x1 y1]`, evaluate the exponential function at the
    /// projection parameter, and composite under the clip. Same device-region
    /// / clip machinery as type 1, but the color is a cheap closed form.
    fn op_sh_axial(&mut self, sh: &Shading, out: &mut Rgb, ga: Option<&mut [u8]>) {
        let Some(func) = sh.func.as_ref() else {
            self.err = Some(Error("sh: axial shading missing function".into()));
            return;
        };
        if func.eval_1d(0.0, sh.comps).is_none() {
            self.err = Some(Error(
                "sh: axial shading needs a 1D function (type 0/2/3)".into(),
            ));
            return;
        }
        if sh.coords.len() != 4 {
            self.err = Some(Error("sh: axial shading /Coords malformed".into()));
            return;
        }
        let [ax0, ay0, ax1, ay1] = [sh.coords[0], sh.coords[1], sh.coords[2], sh.coords[3]];
        let dx = ax1 - ax0;
        let dy = ay1 - ay0;
        let denom = dx * dx + dy * dy;
        // Shading space -> user (Matrix) -> device (CTM), as type 1.
        let m = self.gs.ctm.then(Ctm(sh.matrix));
        let Some(inv) = invert_ctm(m) else {
            return; // singular: nothing paintable
        };
        let [ia, ib, ic, id, ie, iff] = inv.0;
        // Device region: /BBox mapped (else the page), intersected with clip.
        let (mut rx0, mut ry0, mut rx1, mut ry1) = match sh.bbox {
            Some(bbox) => mapped_bbox(m, bbox, self.width, self.height),
            None => (0.0, 0.0, self.width as f64, self.height as f64),
        };
        if let Some((a, b, c, d)) = self.clip_bbox {
            rx0 = rx0.max(a);
            ry0 = ry0.max(b);
            rx1 = rx1.min(c);
            ry1 = ry1.min(d);
        }
        if rx1 <= rx0 || ry1 <= ry0 {
            return;
        }
        let px0 = rx0 as usize;
        let py0 = ry0 as usize;
        let px1 = (rx1 as usize).min(self.width as usize);
        let py1 = (ry1 as usize).min(self.height as usize);
        let w = self.width as usize;
        let sw = 3 * w;
        let comps = sh.comps;
        let extend = sh.extend;
        // /Domain [t0 t1] maps the geometric parameter to the function
        // input (default [0 1] = identity).
        let (t0, t1) = if sh.domain.len() >= 2 {
            (sh.domain[0], sh.domain[1])
        } else {
            (0.0, 1.0)
        };
        let mask = self.clip_mask.as_ref();
        // `gs` state a shading must respect: /SMask, `ca`, `BM`.
        let smask = self.gs.smask.as_deref();
        let alpha = self.gs.fill_alpha;
        let blend = self.gs.blend;
        let separable = crate::gstate::blend_separable(blend);
        let paint_band = |row0: usize, band: &mut [u8], mut aband: Option<&mut [u8]>| {
            let rows = band.len() / sw;
            for r in 0..rows {
                let y = (row0 + r) as f64;
                let b_rgb = r * sw;
                for x in px0..px1 {
                    let cx = x as f64 + 0.5;
                    let cy = y + 0.5;
                    let sx = ia * cx + ic * cy + ie;
                    let sy = ib * cx + id * cy + iff;
                    let x_prime = if denom > 0.0 {
                        ((sx - ax0) * dx + (sy - ay0) * dy) / denom
                    } else {
                        0.0
                    };
                    let t = if x_prime < 0.0 {
                        if !extend[0] {
                            continue;
                        }
                        t0
                    } else if x_prime > 1.0 {
                        if !extend[1] {
                            continue;
                        }
                        t1
                    } else {
                        t0 + (t1 - t0) * x_prime
                    };
                    let Some(vals) = func.eval_1d(t, comps) else {
                        continue;
                    };
                    let rgb = Color {
                        cs: match comps {
                            1 => 0,
                            3 => 1,
                            _ => 2,
                        },
                        v: vals,
                    }
                    .rgb();
                    let ci = shade_cov(
                        match mask {
                            Some(mm) => mm[(row0 + r) * w + x],
                            None => 255,
                        } as u32,
                        smask,
                        (row0 + r) * w + x,
                        alpha,
                    );
                    if ci == 0 {
                        continue;
                    }
                    composite_px(
                        band,
                        b_rgb + x * 3,
                        aband.as_deref_mut(),
                        r * w + x,
                        rgb,
                        ci,
                        blend,
                        separable,
                    );
                }
            }
        };
        if let Some(ga) = ga {
            row_bands2(
                &mut out.data,
                ga,
                py0,
                py1,
                sw,
                w,
                &(|row0, band, aband| paint_band(row0, band, Some(aband))),
            );
        } else {
            row_bands(
                &mut out.data,
                py0,
                py1,
                sw,
                &(|row0, band| paint_band(row0, band, None)),
            );
        }
    }

    /// `sh` type 5 (lattice mesh): rasterise the triangles with coverage
    /// accumulation. The arena's lattices are irregular with sub-pixel
    /// triangles, so each triangle contributes a fractional coverage (2x2
    /// supersampled) and a colour-weighted sum to every pixel it touches; the
    /// final colour is the coverage-weighted average, blended over the page.
    fn op_sh_mesh(&mut self, sh: &Shading, out: &mut Rgb, ga: Option<&mut [u8]>) {
        let Some(mesh) = sh.mesh.as_ref() else {
            self.err = Some(Error("sh: mesh shading without mesh data".into()));
            return;
        };
        let vpr = mesh.verts_per_row;
        let n = mesh.coords.len();
        let w = self.width as usize;
        let h = self.height as usize;
        if vpr < 2 || n < vpr * 2 || w == 0 || h == 0 {
            return;
        }
        // Shading space -> user (Matrix) -> device (CTM), as the other types.
        let m = self.gs.ctm.then(Ctm(sh.matrix));
        let (mut rx0, mut ry0, mut rx1, mut ry1) = match sh.bbox {
            Some(bbox) => mapped_bbox(m, bbox, self.width, self.height),
            None => (0.0, 0.0, self.width as f64, self.height as f64),
        };
        if let Some((a, b, c, d)) = self.clip_bbox {
            rx0 = rx0.max(a);
            ry0 = ry0.max(b);
            rx1 = rx1.min(c);
            ry1 = ry1.min(d);
        }
        let bx0 = rx0 as usize;
        let by0 = ry0 as usize;
        let bx1 = (rx1 as usize).min(w);
        let by1 = (ry1 as usize).min(h);
        if bx0 >= bx1 || by0 >= by1 {
            return;
        }
        let bounds = (bx0, by0, bx1, by1);
        // Device-space vertices, kept as f32 to bound the footprint.
        let mut dxs = vec![0.0f32; n];
        let mut dys = vec![0.0f32; n];
        for i in 0..n {
            let p = m.apply(mesh.coords[i].0 as f64, mesh.coords[i].1 as f64);
            dxs[i] = p.x as f32;
            dys[i] = p.y as f32;
        }
        let colors = &mesh.colors;
        let mask = self.clip_mask.as_deref();
        let smask = self.gs.smask.as_deref();
        let alpha = self.gs.fill_alpha;
        let blend = self.gs.blend;
        let separable = crate::gstate::blend_separable(blend);
        let sw = 3 * w;
        let row_pairs = n / vpr;
        let needs_group = blend != crate::gstate::BM_NORMAL || alpha < 1.0 || smask.is_some();
        if !needs_group {
            let mut ga = ga;
            for i in 0..row_pairs.saturating_sub(1) {
                for j in 0..(vpr - 1) {
                    let a = i * vpr + j;
                    let b = a + 1;
                    let c = (i + 1) * vpr + j;
                    let d = c + 1;
                    Self::mesh_paint(
                        &dxs,
                        &dys,
                        colors,
                        a,
                        b,
                        c,
                        bounds,
                        out,
                        ga.as_deref_mut(),
                        w,
                        mask,
                        None,
                        1.0,
                        crate::gstate::BM_NORMAL,
                        true,
                        sw,
                    );
                    Self::mesh_paint(
                        &dxs,
                        &dys,
                        colors,
                        b,
                        d,
                        c,
                        bounds,
                        out,
                        ga.as_deref_mut(),
                        w,
                        mask,
                        None,
                        1.0,
                        crate::gstate::BM_NORMAL,
                        true,
                        sw,
                    );
                }
            }
            return;
        }
        // Rasterize overlapping triangles into an isolated group buffer using
        // Normal mode at unit alpha, then apply blend / fill_alpha / SMask once.
        let mut gbuf = Rgb::black(self.width, self.height);
        let mut galpha = vec![0u8; w * h];
        for i in 0..row_pairs.saturating_sub(1) {
            for j in 0..(vpr - 1) {
                let a = i * vpr + j;
                let b = a + 1;
                let c = (i + 1) * vpr + j;
                let d = c + 1;
                Self::mesh_paint(
                    &dxs,
                    &dys,
                    colors,
                    a,
                    b,
                    c,
                    bounds,
                    &mut gbuf,
                    Some(&mut galpha),
                    w,
                    mask,
                    None,
                    1.0,
                    crate::gstate::BM_NORMAL,
                    true,
                    sw,
                );
                Self::mesh_paint(
                    &dxs,
                    &dys,
                    colors,
                    b,
                    d,
                    c,
                    bounds,
                    &mut gbuf,
                    Some(&mut galpha),
                    w,
                    mask,
                    None,
                    1.0,
                    crate::gstate::BM_NORMAL,
                    true,
                    sw,
                );
            }
        }
        if let Some(ga) = ga {
            row_bands2(
                &mut out.data,
                ga,
                by0,
                by1,
                sw,
                w,
                &(|row0, band, aband| {
                    group_rows(
                        row0,
                        band,
                        Some(aband),
                        &gbuf.data,
                        &galpha,
                        w,
                        sw,
                        alpha,
                        blend,
                        separable,
                        smask,
                    )
                }),
            );
        } else {
            row_bands(
                &mut out.data,
                by0,
                by1,
                sw,
                &(|row0, band| {
                    group_rows(
                        row0, band, None, &gbuf.data, &galpha, w, sw, alpha, blend, separable,
                        smask,
                    )
                }),
            );
        }
    }

    /// Paint one mesh triangle in painter's order: 2x2-supersampled coverage
    /// composites the triangle's flat colour over the destination. Sub-pixel
    /// triangles use the mean vertex colour (the intra-triangle gradient is
    /// negligible at that size).
    #[allow(clippy::too_many_arguments)]
    fn mesh_paint(
        dxs: &[f32],
        dys: &[f32],
        colors: &[[u8; 3]],
        t0: usize,
        t1: usize,
        t2: usize,
        bounds: (usize, usize, usize, usize),
        out: &mut Rgb,
        mut ga: Option<&mut [u8]>,
        w: usize,
        mask: Option<&[u8]>,
        smask: Option<&[u8]>,
        alpha: f64,
        blend: u8,
        separable: bool,
        sw: usize,
    ) {
        let ax = dxs[t0] as f64;
        let ay = dys[t0] as f64;
        let bx = dxs[t1] as f64;
        let by = dys[t1] as f64;
        let cx = dxs[t2] as f64;
        let cy = dys[t2] as f64;
        let (bx0, by0, bx1, by1) = bounds;
        let minx = (ax.min(bx).min(cx).floor().max(0.0) as usize).max(bx0);
        let maxx = (ax.max(bx).max(cx).ceil() as usize).min(bx1.saturating_sub(1));
        let miny = (ay.min(by).min(cy).floor().max(0.0) as usize).max(by0);
        let maxy = (ay.max(by).max(cy).ceil() as usize).min(by1.saturating_sub(1));
        if minx > maxx || miny > maxy || bx0 >= bx1 || by0 >= by1 {
            return;
        }
        let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if area.abs() < 1e-12 {
            return;
        }
        let ca = colors[t0];
        let cb2 = colors[t1];
        let cc = colors[t2];
        let ar = (ca[0] as u32 + cb2[0] as u32 + cc[0] as u32) / 3;
        let ag = (ca[1] as u32 + cb2[1] as u32 + cc[1] as u32) / 3;
        let ab = (ca[2] as u32 + cb2[2] as u32 + cc[2] as u32) / 3;
        const SS: [(f64, f64); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
        for py in miny..=maxy {
            let fy0 = py as f64;
            for px in minx..=maxx {
                let fx0 = px as f64;
                let mut inside = 0u32;
                for &(ox, oy) in &SS {
                    let fx = fx0 + ox;
                    let fy = fy0 + oy;
                    let e0 = (bx - fx) * (cy - fy) - (by - fy) * (cx - fx);
                    let e1 = (cx - fx) * (ay - fy) - (cy - fy) * (ax - fx);
                    let e2 = (ax - fx) * (by - fy) - (ay - fy) * (bx - fx);
                    let hit = if area > 0.0 {
                        e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0
                    } else {
                        e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0
                    };
                    if hit {
                        inside += 1;
                    }
                }
                if inside == 0 {
                    continue;
                }
                let idx = py * w + px;
                let mc = match mask {
                    Some(mm) => mm[idx] as f32 / 255.0,
                    None => 1.0,
                };
                if mc <= 0.0 {
                    continue;
                }
                let mut cf = (inside as f32 / 4.0) * mc;
                if let Some(sm) = smask {
                    cf *= sm[idx] as f32 / 255.0;
                }
                cf *= alpha as f32;
                let ci = (cf * 255.0) as u32;
                if ci == 0 {
                    continue;
                }
                let base = py * sw + px * 3;
                composite_px(
                    &mut out.data,
                    base,
                    ga.as_deref_mut(),
                    idx,
                    [ar as u8, ag as u8, ab as u8],
                    ci,
                    blend,
                    separable,
                );
            }
        }
    }

    /// `sh` type 3 (radial gradient): the spec's model is a painting order —
    /// blend circles `c(s) = c0 + s·(c1−c0)`, `r(s) = r0 + s·(r1−r0)` painted
    /// opaquely for increasing `s`, so a point takes the colour of the
    /// GREATEST admissible `s` whose blend circle passes through it
    /// (§8.7.4.5.4). Inverted per pixel as the quadratic
    /// `a·s² + b·s + c = 0` with `a = |c1−c0|² − dr²`,
    /// `b = −2·(p′·(c1−c0) + r0·dr)`, `c = |p′|² − r0²` (`p′` relative to
    /// `c0`): `a ≈ 0` is the exact-45° cone (linear, not degenerate).
    /// Admissible `s`: `[0, 1]` always, beyond either end only under the
    /// matching `/Extend`, plus `r(s) ≥ 0`. Past the ends the colour is
    /// FLAT at that end (`s` clamped only after admission). Both radii
    /// zero paints nothing (SH34). Same device-region/clip machinery as
    /// the axial path.
    fn op_sh_radial(&mut self, sh: &Shading, out: &mut Rgb, ga: Option<&mut [u8]>) {
        let Some(func) = sh.func.as_ref() else {
            self.err = Some(Error("sh: radial shading missing function".into()));
            return;
        };
        if func.eval_1d(0.0, sh.comps).is_none() {
            self.err = Some(Error(
                "sh: radial shading needs a 1D function (type 0/2/3)".into(),
            ));
            return;
        }
        if sh.coords.len() != 6 {
            self.err = Some(Error("sh: radial shading /Coords malformed".into()));
            return;
        }
        let [cx0, cy0, r0, cx1, cy1, r1] = [
            sh.coords[0],
            sh.coords[1],
            sh.coords[2],
            sh.coords[3],
            sh.coords[4],
            sh.coords[5],
        ];
        // SH34: both radii zero → nothing shall be painted.
        if r0 <= 0.0 && r1 <= 0.0 {
            return;
        }
        let dx = cx1 - cx0;
        let dy = cy1 - cy0;
        let dr = r1 - r0;
        let a = dx * dx + dy * dy - dr * dr;
        // Scale for the a≈0 guard: cancellation happens between terms of
        // this magnitude, so the epsilon must track them.
        let a_scale = (dx * dx + dy * dy + dr * dr).max(1.0);
        // Shading space -> user (Matrix) -> device (CTM), as axial.
        let m = self.gs.ctm.then(Ctm(sh.matrix));
        let Some(inv) = invert_ctm(m) else {
            return; // singular: nothing paintable
        };
        let [ia, ib, ic, id, ie, iff] = inv.0;
        // Device region: /BBox mapped (else the page), intersected with clip.
        let (mut rx0, mut ry0, mut rx1, mut ry1) = match sh.bbox {
            Some(bbox) => mapped_bbox(m, bbox, self.width, self.height),
            None => (0.0, 0.0, self.width as f64, self.height as f64),
        };
        if let Some((a, b, c, d)) = self.clip_bbox {
            rx0 = rx0.max(a);
            ry0 = ry0.max(b);
            rx1 = rx1.min(c);
            ry1 = ry1.min(d);
        }
        if rx1 <= rx0 || ry1 <= ry0 {
            return;
        }
        let px0 = rx0 as usize;
        let py0 = ry0 as usize;
        let px1 = (rx1 as usize).min(self.width as usize);
        let py1 = (ry1 as usize).min(self.height as usize);
        let w = self.width as usize;
        let sw = 3 * w;
        let comps = sh.comps;
        let extend = sh.extend;
        // /Domain [t0 t1] maps the blend parameter to the function input.
        let (t0, t1) = if sh.domain.len() >= 2 {
            (sh.domain[0], sh.domain[1])
        } else {
            (0.0, 1.0)
        };
        let mask = self.clip_mask.as_ref();
        // `gs` state a shading must respect: /SMask, `ca`, `BM`.
        let smask = self.gs.smask.as_deref();
        let alpha = self.gs.fill_alpha;
        let blend = self.gs.blend;
        let separable = crate::gstate::blend_separable(blend);
        let paint_band = |row0: usize, band: &mut [u8], mut aband: Option<&mut [u8]>| {
            let rows = band.len() / sw;
            for r in 0..rows {
                let y = (row0 + r) as f64;
                let b_rgb = r * sw;
                for x in px0..px1 {
                    let cx = x as f64 + 0.5;
                    let cy = y + 0.5;
                    let sx = ia * cx + ic * cy + ie;
                    let sy = ib * cx + id * cy + iff;
                    let qx = sx - cx0;
                    let qy = sy - cy0;
                    let admissible = |s: f64| {
                        (s >= 0.0 || extend[0]) && (s <= 1.0 || extend[1]) && (r0 + s * dr >= 0.0)
                    };
                    let b = -2.0 * (qx * dx + qy * dy + r0 * dr);
                    let c = qx * qx + qy * qy - r0 * r0;
                    let s = if a.abs() <= 1e-12 * a_scale {
                        if b.abs() <= 1e-12 {
                            None
                        } else {
                            let s = -c / b;
                            admissible(s).then_some(s)
                        }
                    } else {
                        let disc = b * b - 4.0 * a * c;
                        if disc < 0.0 {
                            None
                        } else {
                            let root = disc.sqrt();
                            let s1 = (-b + root) / (2.0 * a);
                            let s2 = (-b - root) / (2.0 * a);
                            let (hi, lo) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
                            if admissible(hi) {
                                Some(hi)
                            } else if admissible(lo) {
                                Some(lo)
                            } else {
                                None
                            }
                        }
                    };
                    let Some(s) = s else {
                        continue;
                    };
                    let t = t0 + (t1 - t0) * s.clamp(0.0, 1.0);
                    let Some(vals) = func.eval_1d(t, comps) else {
                        continue;
                    };
                    let rgb = Color {
                        cs: match comps {
                            1 => 0,
                            3 => 1,
                            _ => 2,
                        },
                        v: vals,
                    }
                    .rgb();
                    let ci = shade_cov(
                        match mask {
                            Some(mm) => mm[(row0 + r) * w + x],
                            None => 255,
                        } as u32,
                        smask,
                        (row0 + r) * w + x,
                        alpha,
                    );
                    if ci == 0 {
                        continue;
                    }
                    composite_px(
                        band,
                        b_rgb + x * 3,
                        aband.as_deref_mut(),
                        r * w + x,
                        rgb,
                        ci,
                        blend,
                        separable,
                    );
                }
            }
        };
        if let Some(ga) = ga {
            row_bands2(
                &mut out.data,
                ga,
                py0,
                py1,
                sw,
                w,
                &(|row0, band, aband| paint_band(row0, band, Some(aband))),
            );
        } else {
            row_bands(
                &mut out.data,
                py0,
                py1,
                sw,
                &(|row0, band| paint_band(row0, band, None)),
            );
        }
    }

    // ---- Text (ISO 32000-1 §9.4) ------------------------------------------

    /// `Tf`: set the current font (by resource name) and size. A name the
    /// engine did not resolve (base-14 / non-embedded) errors so the caller
    /// falls back to MuPDF.
    fn op_tf(&mut self, args: &[Val]) {
        let Some(Val::Name(name)) = args.first() else {
            self.unsupported(b"Tf");
            return;
        };
        let name: &[u8] = name;
        let Some((_, font)) = self.fonts.iter().find(|(n, _)| n.as_slice() == name) else {
            self.unsupported(b"Tf");
            return;
        };
        let font = font.clone();
        self.gs.font = Some(font);
        if let Some(sz) = args.get(1).and_then(Val::as_f64) {
            self.gs.tfs = sz;
        }
    }

    /// `Td` / `TD`: move the line matrix by (tx, ty). `TD` also sets the
    /// leading to -ty.
    fn op_td(&mut self, args: &[Val], set_tl: bool) {
        let (Some(tx), Some(ty)) = (self.num(args, 0), self.num(args, 1)) else {
            return;
        };
        if set_tl {
            self.gs.tl = -ty;
        }
        let mv = Ctm([1.0, 0.0, 0.0, 1.0, tx, ty]);
        self.gs.tlm = self.gs.tlm.then(mv);
        self.gs.tm = self.gs.tlm;
    }

    /// `Tj` / `TJ` / `'` / `"`: show a string (or array), rasterising each
    /// glyph and advancing the text matrix. `array` marks `TJ`, whose numbers
    /// are kerning displacements in text space (1/1000 em, negative = tighter).
    fn op_show(&mut self, args: &[Val], out: &mut Rgb, mut ga: Option<&mut [u8]>, array: bool) {
        let Some(font) = self.gs.font.clone() else {
            self.unsupported(b"Tf");
            return;
        };
        if self.gs.tr != 0 {
            self.unsupported(b"Tr");
            return;
        }
        if self.gs.fill_pattern.is_some() || self.gs.fill_cs == 3 {
            self.unsupported(b"Tj");
            return;
        }
        let items: Vec<Val> = match args.first() {
            Some(Val::Str(s)) if !array => vec![Val::Str(s.clone())],
            Some(Val::Array(a)) if array => a.clone(),
            _ => {
                self.unsupported(if array { b"TJ" } else { b"Tj" });
                return;
            }
        };
        let id_h = font.is_identity_h();
        for it in &items {
            match it {
                Val::Str(s) => {
                    if id_h {
                        if s.len() % 2 != 0 {
                            self.unsupported(b"Tj");
                            return;
                        }
                        for pair in s.as_chunks::<2>().0 {
                            let code = u16::from_be_bytes([pair[0], pair[1]]) as u32;
                            let gid = font.glyph(code);
                            if let Some(gid) = gid {
                                self.show_glyph(&font, gid, out, ga.as_deref_mut());
                            }
                            self.advance_tm(&font, code, gid);
                        }
                    } else {
                        for &b in s.iter() {
                            let code = b as u32;
                            let gid = font.glyph(code);
                            if let Some(gid) = gid {
                                self.show_glyph(&font, gid, out, ga.as_deref_mut());
                            }
                            self.advance_tm(&font, code, gid);
                        }
                    }
                }
                _ => {
                    if let Some(n) = it.as_f64() {
                        let disp = -n / 1000.0 * self.gs.tfs * (self.gs.tz / 100.0);
                        let mv = Ctm([1.0, 0.0, 0.0, 1.0, disp, 0.0]);
                        self.gs.tm = self.gs.tm.then(mv);
                    }
                }
            }
        }
    }

    /// Advance the text matrix by one glyph's width (+ char/word spacing, × Tz).
    fn advance_tm(
        &mut self,
        font: &crate::font::Font,
        code: u32,
        gid: Option<owned_ttf_parser::GlyphId>,
    ) {
        let w1000 = font.advance_thousandths(code, gid.unwrap_or(owned_ttf_parser::GlyphId(0)));
        let tw = if !font.is_identity_h() && code == 0x20 {
            self.gs.tw
        } else {
            0.0
        };
        let disp = (w1000 / 1000.0 * self.gs.tfs + self.gs.tc + tw) * (self.gs.tz / 100.0);
        let mv = Ctm([1.0, 0.0, 0.0, 1.0, disp, 0.0]);
        self.gs.tm = self.gs.tm.then(mv);
    }

    /// Rasterise one glyph at the current text matrix and composite it under
    /// the current graphics state (fill colour, `ca`, /BM, /SMask, clip).
    fn show_glyph(
        &mut self,
        font: &crate::font::Font,
        gid: owned_ttf_parser::GlyphId,
        out: &mut Rgb,
        mut ga: Option<&mut [u8]>,
    ) {
        if self.oc_hidden_depth > 0 {
            return;
        }
        let upem = font.upem();
        if upem <= 0.0 {
            return;
        }
        let tfs = self.gs.tfs;
        let sx = tfs / upem * (self.gs.tz / 100.0);
        let sy = tfs / upem;
        let mut col = GlyphCollect {
            scale: Ctm([sx, 0.0, 0.0, sy, 0.0, 0.0]),
            rise: Ctm([1.0, 0.0, 0.0, 1.0, 0.0, self.gs.ts]),
            tm: self.gs.tm,
            ctm: self.gs.ctm,
            segs: Vec::new(),
            cur: rpoint(0.0, 0.0),
            start: rpoint(0.0, 0.0),
            minx: f64::MAX,
            miny: f64::MAX,
            maxx: f64::MIN,
            maxy: f64::MIN,
        };
        font.outline(gid, &mut col);
        if col.segs.is_empty() || !col.minx.is_finite() || !col.maxx.is_finite() {
            return; // no outline (e.g. a space) or degenerate transform
        }
        // Device bbox -> pixel grid. Rasterise oversized glyphs up to a safe
        // pixel cap (clipping the result to the page) instead of silently
        // dropping them; fall back honestly if a glyph exceeds the cap.
        const MAX_GLYPH_PX: usize = 16_000_000;
        let ox = col.minx.floor();
        let oy = col.miny.floor();
        let gw_f = (col.maxx.ceil() - ox).max(0.0);
        let gh_f = (col.maxy.ceil() - oy).max(0.0);
        if !gw_f.is_finite() || !gh_f.is_finite() || gw_f > 16_384.0 || gh_f > 16_384.0 {
            self.unsupported(b"Tj");
            return;
        }
        let gw = gw_f as usize;
        let gh = gh_f as usize;
        if gw == 0 || gh == 0 {
            return;
        }
        if gw.saturating_mul(gh) > MAX_GLYPH_PX {
            self.unsupported(b"Tj");
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let ox_i = ox as isize;
        let oy_i = oy as isize;
        if ox_i + gw as isize <= 0
            || oy_i + gh as isize <= 0
            || ox_i >= w as isize
            || oy_i >= h as isize
        {
            return;
        }
        let mut r = Rasterizer::new(gw, gh);
        let (ox32, oy32) = (ox as f32, oy as f32);
        let off = |p: RPoint| rpoint(p.x - ox32, p.y - oy32);
        for s in &col.segs {
            match s {
                GSeg::Line(a, b) => {
                    let (a, b) = (off(*a), off(*b));
                    r.draw_line(a, b);
                }
                GSeg::Quad(a, b, c) => {
                    let (a, b, c) = (off(*a), off(*b), off(*c));
                    r.draw_quad(a, b, c);
                }
                GSeg::Cubic(a, b, c, d) => {
                    let (a, b, c, d) = (off(*a), off(*b), off(*c), off(*d));
                    r.draw_cubic(a, b, c, d);
                }
            }
        }
        // Coverage pixels -> page positions (clip to the page).
        let mut hits: Vec<(usize, usize, f32)> = Vec::new();
        r.for_each_pixel(|idx, alpha| {
            if alpha <= 0.0 {
                return;
            }
            let px = ox_i + (idx % gw) as isize;
            let py = oy_i + (idx / gw) as isize;
            if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                hits.push((px as usize, py as usize, alpha));
            }
        });
        // Composite under the gs: fill colour × (glyph coverage × clip ×
        // /SMask × ca), with the gs blend mode.
        let fill = self.gs.fill.rgb();
        let blend = self.gs.blend;
        let separable = crate::gstate::blend_separable(blend);
        let ca = self.gs.fill_alpha;
        let smask = self.gs.smask.as_deref();
        let clip = self.clip_mask.as_deref();
        for (px, py, alpha) in hits {
            let pidx = py * w + px;
            let mut cf = alpha as f64;
            if let Some(mm) = clip {
                cf *= mm[pidx] as f64 / 255.0;
            }
            if let Some(sm) = smask {
                cf *= sm[pidx] as f64 / 255.0;
            }
            cf *= ca;
            let ci = (cf * 255.0).round().clamp(0.0, 255.0) as u32;
            if ci == 0 {
                continue;
            }
            composite_px(
                &mut out.data,
                pidx * 3,
                ga.as_deref_mut(),
                pidx,
                fill,
                ci,
                blend,
                separable,
            );
        }
    }

    fn nums2(&self, args: &[Val], n: usize) -> Option<[f64; 4]> {
        if args.len() < n || !args.iter().take(n).all(|a| a.as_f64().is_some()) {
            return None;
        }
        let mut out = [0.0; 4];
        for (o, v) in out.iter_mut().zip(args.iter()) {
            *o = v.as_f64()?;
        }
        Some(out)
    }

    fn nums3(&self, args: &[Val]) -> Option<[f64; 4]> {
        self.nums2(args, 4).or_else(|| {
            if args.len() >= 3 && args.iter().take(3).all(|a| a.as_f64().is_some()) {
                Some([
                    self.num(args, 0)?,
                    self.num(args, 1)?,
                    self.num(args, 2)?,
                    0.0,
                ])
            } else {
                None
            }
        })
    }

    fn flush_sub(&mut self) {
        if self.path.len() >= 2 {
            self.subs.push(SubPath::new(std::mem::take(&mut self.path)));
        } else {
            self.path.clear();
        }
    }

    /// Close every completed subpath (append the first point if open), per
    /// ISO 32000-1 for the `s`/`b`/`B` painting operators.
    fn close_subpaths(&mut self) {
        for s in self.subs.iter_mut() {
            if let (Some(first), Some(last)) = (s.pts.first().copied(), s.pts.last().copied()) {
                if s.pts.len() == 1 || first.x != last.x || first.y != last.y {
                    s.pts.push(first);
                }
            }
        }
    }

    /// Adaptive cubic flattening (0.25 px device-space chord tolerance),
    /// iterative subdivision on an explicit stack.
    fn flatten_cubic(&mut self, p0: Point, c1: Point, c2: Point, p1: Point) {
        let scale = self.gs.ctm.scale().max(f64::MIN_POSITIVE);
        let max_c = [p0.x, p0.y, c1.x, c1.y, c2.x, c2.y, p1.x, p1.y]
            .into_iter()
            .fold(1.0_f64, |acc, v| acc.max(v.abs()));
        // Floor tolerance above f64 rounding noise so extreme zoom (e.g. 1e20)
        // never drives unbounded subdivision.
        let tol = (0.25 / scale).max(max_c * f64::EPSILON * 16.0);
        let mut stack = vec![(p0, c1, c2, p1, 0u8)];
        while let Some((a, b, c, d, depth)) = stack.pop() {
            if depth >= 12 || flat_enough(a, b, c, d, tol) {
                self.path.push(d);
            } else {
                let (l1, l2, m1, m2, mid) = subdivide(a, b, c, d);
                stack.push((mid, m1, m2, d, depth + 1));
                stack.push((a, l1, l2, mid, depth + 1));
            }
        }
    }

    fn transform_subs(&self, subs: &[SubPath]) -> Vec<SubPath> {
        use rayon::prelude::*;
        let ctm = self.gs.ctm;
        // Point transforms are independent: rayon's persistent pool splits big
        // path sets across workers (cebolla/guiones/ovillo). The order-
        // preserving collect keeps the result byte-deterministic.
        if subs.len() >= 256 {
            subs.par_iter()
                .map(|s| SubPath::new(s.pts.iter().map(|p| ctm.apply(p.x, p.y)).collect()))
                .collect()
        } else {
            subs.iter()
                .map(|s| SubPath::new(s.pts.iter().map(|p| ctm.apply(p.x, p.y)).collect()))
                .collect()
        }
    }

    fn device_subs(&self) -> Vec<SubPath> {
        self.transform_subs(&self.subs)
    }

    /// Device-space pixel region of a subpath set, floored/ceiled to the
    /// page. An empty/degenerate region clips everything out.
    fn clip_region(&self, device: &[SubPath]) -> (f64, f64, f64, f64) {
        match subpath_bbox(device) {
            Some((x0, y0, x1, y1)) => {
                let rx0 = x0.floor().max(0.0);
                let ry0 = y0.floor().max(0.0);
                let rx1 = x1.ceil().min(self.width as f64);
                let ry1 = y1.ceil().min(self.height as f64);
                if rx1 > rx0 && ry1 > ry0 {
                    (rx0, ry0, rx1, ry1)
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                }
            }
            None => (0.0, 0.0, self.width as f64, self.height as f64),
        }
    }

    /// Flush any deferred opaque solid fill onto pixels still at `clip_mask == 255`.
    fn flush_pending_fill(&mut self, out: &mut Rgb, mut ga: Option<&mut [u8]>) {
        let Some(rgb) = self.pending_fill.take() else {
            return;
        };
        let Some(mask) = self.clip_mask.as_deref() else {
            return;
        };
        let (bx0, by0, bx1, by1) =
            self.clip_bbox
                .unwrap_or((0.0, 0.0, self.width as f64, self.height as f64));
        let w = self.width as usize;
        let h = self.height as usize;
        let x0 = (bx0.floor().max(0.0) as usize).min(w);
        let y0 = (by0.floor().max(0.0) as usize).min(h);
        let x1 = (bx1.ceil().max(0.0) as usize).min(w);
        let y1 = (by1.ceil().max(0.0) as usize).min(h);
        for y in y0..y1 {
            let row_base = y * w;
            for x in x0..x1 {
                let idx = row_base + x;
                if mask[idx] == 255 {
                    let o = idx * 3;
                    out.data[o] = rgb[0];
                    out.data[o + 1] = rgb[1];
                    out.data[o + 2] = rgb[2];
                    if let Some(g) = ga.as_deref_mut() {
                        g[idx] = 255;
                    }
                }
            }
        }
    }

    /// Intersect a new clip path into the accumulated mask (subsystem K, v1:
    /// full renders + bbox-limited intersection — cebolla's shrinking circles
    /// make later clips cheap; no clip path is ever re-rendered per paint).
    fn push_clip(
        &mut self,
        device: &[SubPath],
        rule: FillRule,
        out: &mut Rgb,
        ga: Option<&mut [u8]>,
    ) {
        let new_region = self.clip_region(device);
        let region = match self.clip_bbox {
            Some(a) => (
                a.0.max(new_region.0),
                a.1.max(new_region.1),
                a.2.min(new_region.2),
                a.3.min(new_region.3),
            ),
            None => new_region,
        };
        if region.2 <= region.0 || region.3 <= region.1 {
            self.flush_pending_fill(out, ga);
            self.clip_bbox = Some((0.0, 0.0, 0.0, 0.0));
            self.clip_aa_valid = false;
            self.clip_aa_pixels.clear();
            return;
        }
        let (width, height) = (self.width, self.height);
        let old_bbox = self.clip_bbox;
        let first_clip = self.clip_mask.is_none();
        // Copy-on-write: if a `q` snapshot shares the mask, copy before
        // mutating so the saved state is untouched. Cap distinct retained
        // clip masks (hostile `clip_hondo`) so we never balloon to gigabytes.
        if !first_clip
            && self
                .clip_mask
                .as_ref()
                .is_some_and(|a| Arc::strong_count(a) > 1)
        {
            const MAX_CLIP_STACK_BYTES: usize = 128 * 1024 * 1024;
            if self.clip_stack.len() >= 64 {
                let mut seen = std::collections::HashSet::new();
                let mut retained = 0usize;
                for (m, _) in &self.clip_stack {
                    if let Some(a) = m.as_ref() {
                        if seen.insert(a.as_ptr() as usize) {
                            retained = retained.saturating_add(a.len());
                        }
                    }
                }
                if retained >= MAX_CLIP_STACK_BYTES {
                    if self.err.is_none() {
                        self.err = Some(Error("clip mask memory budget exceeded".into()));
                    }
                    return;
                }
            }
            let old = self.clip_mask.take().unwrap();
            self.clip_mask = Some(Arc::from(old.to_vec()));
        }
        let tight = if first_clip {
            self.flush_pending_fill(out, ga);
            self.clip_aa_pixels.clear();
            self.clip_aa_valid = true;
            let mut acc = vec![0u8; width as usize * height as usize];
            let t = intersect_clip_spans(
                device,
                width,
                height,
                rule,
                &mut acc,
                region,
                true,
                &mut self.scratch,
                None,
                Some(&mut self.clip_aa_pixels),
            );
            self.clip_mask = Some(Arc::from(acc));
            t
        } else {
            let acc = self
                .clip_mask
                .as_mut()
                .and_then(|a| Arc::get_mut(a))
                .expect("clip mask uniquely owned after COW");
            let mut pending = self.pending_fill.map(|rgb| ClipPendingFill {
                rgb,
                out: out.data.as_mut_slice(),
                ga,
            });
            if let Some(old) = old_bbox {
                zero_between(acc, width, old, region, &mut pending);
            }
            let aa = if self.clip_aa_valid {
                Some(&mut self.clip_aa_pixels)
            } else {
                None
            };
            intersect_clip_spans(
                device,
                width,
                height,
                rule,
                acc,
                region,
                false,
                &mut self.scratch,
                pending,
                aa,
            )
        };
        self.clip_bbox = match tight {
            Some((x0, y0, x1, y1)) => Some((x0 as f64, y0 as f64, x1 as f64, y1 as f64)),
            None => {
                self.pending_fill = None;
                self.clip_aa_pixels.clear();
                Some((0.0, 0.0, 0.0, 0.0))
            }
        };
    }

    /// Sub-pixel dash duty cycle applied only over `cov` (row-major `bw * bh`).
    fn apply_dash_duty_bbox(&mut self, bw: usize, bh: usize) {
        let Some(duty) = self.subpixel_dash_duty() else {
            return;
        };
        let n = bw * bh;
        for c in self.scratch.cov[..n].iter_mut() {
            *c = ((*c as f64) * duty).round() as u8;
        }
    }

    fn normalized_dash(&self) -> Vec<f64> {
        if self.gs.dash.is_empty() {
            return Vec::new();
        }
        let mut d = self.gs.dash.to_vec();
        if d.len() % 2 == 1 {
            d.extend_from_within(..);
        }
        d
    }

    fn max_stroke_scale(&self) -> f64 {
        let [a, b, c, d, _, _] = self.gs.ctm.0;
        a.hypot(b).max(c.hypot(d)).max(self.gs.ctm.scale())
    }

    fn subpixel_dash_duty(&self) -> Option<f64> {
        let dash = self.normalized_dash();
        if dash.is_empty() {
            return None;
        }
        let period: f64 = dash.iter().sum();
        let scale = self.max_stroke_scale();
        if !(period.is_finite() && period > 0.0) || period * scale >= 1.0 {
            return None;
        }
        let on: f64 = dash.iter().step_by(2).sum();
        Some((on / period).clamp(0.0, 1.0))
    }

    // `ga` is reborrowed per paint call below (the as_deref_mut is a
    // two-phase reborrow, not a type change — clippy's no-op lint aside).
    #[allow(clippy::needless_option_as_deref)]
    fn paint(&mut self, out: &mut Rgb, mut ga: Option<&mut [u8]>, mode: PaintMode) {
        // Move the in-progress subpath into `subs` before rendering.
        self.flush_sub();
        let max_s = self.max_stroke_scale();
        let device = if max_s > 1e3 {
            self.clip_user_subs(&self.subs)
        } else {
            self.device_subs()
        };
        if !self.subs.is_empty() && self.oc_hidden_depth == 0 {
            match mode {
                PaintMode::Fill(rule) => {
                    let view_box =
                        self.clip_bbox
                            .unwrap_or((0.0, 0.0, self.width as f64, self.height as f64));
                    if self.gs.fill_cs != 3 && is_full_cover_rect(&device, view_box) {
                        if self.gs.fill_alpha >= 1.0
                            && self.gs.blend == crate::gstate::BM_NORMAL
                            && self.gs.smask.is_none()
                            && self.clip_mask.is_some()
                            && self.clip_aa_valid
                        {
                            let rgb = self.gs.fill.rgb();
                            let mask = self.clip_mask.as_deref().unwrap();
                            let mut ga_ref = ga.as_deref_mut();
                            self.clip_aa_pixels.retain(|&idx_u32| {
                                let idx = idx_u32 as usize;
                                let c = mask[idx];
                                if c == 0 {
                                    return false;
                                }
                                if c < 255 {
                                    composite_px(
                                        &mut out.data,
                                        idx * 3,
                                        ga_ref.as_deref_mut(),
                                        idx,
                                        rgb,
                                        c as u32,
                                        crate::gstate::BM_NORMAL,
                                        true,
                                    );
                                }
                                true
                            });
                            self.pending_fill = Some(rgb);
                        } else {
                            self.flush_pending_fill(out, ga.as_deref_mut());
                            let bx0 =
                                (view_box.0.floor().max(0.0) as usize).min(self.width as usize);
                            let by0 =
                                (view_box.1.floor().max(0.0) as usize).min(self.height as usize);
                            let bx1 =
                                (view_box.2.ceil().max(0.0) as usize).min(self.width as usize);
                            let by1 =
                                (view_box.3.ceil().max(0.0) as usize).min(self.height as usize);
                            if bx1 > bx0 && by1 > by0 {
                                composite_solid_clipped(
                                    out,
                                    ga.as_deref_mut(),
                                    self.width as usize,
                                    (bx0, by0, bx1, by1),
                                    self.clip_mask.as_deref(),
                                    self.gs.smask.as_deref(),
                                    self.gs.fill.rgb(),
                                    self.gs.fill_alpha,
                                    self.gs.blend,
                                );
                            }
                        }
                    } else {
                        self.flush_pending_fill(out, ga.as_deref_mut());
                        if let Some(bounds) = render_region_bbox(
                            &device,
                            self.width,
                            self.height,
                            rule,
                            self.clip_bbox,
                            &mut self.scratch,
                        ) {
                            if self.gs.fill_cs == 3 {
                                let pat = self.gs.fill_pattern.clone();
                                let uncol = self.gs.fill.rgb();
                                let a = self.gs.fill_alpha;
                                let b = self.gs.blend;
                                if let Some(pat) = pat {
                                    self.paint_pattern(
                                        &pat,
                                        uncol,
                                        bounds,
                                        out,
                                        ga.as_deref_mut(),
                                        a,
                                        b,
                                    );
                                } else {
                                    self.unsupported(b"scn");
                                }
                            } else {
                                composite_bbox(
                                    out,
                                    ga.as_deref_mut(),
                                    self.width as usize,
                                    bounds,
                                    &self.scratch.cov,
                                    self.clip_mask.as_deref(),
                                    self.gs.smask.as_deref(),
                                    self.gs.fill.rgb(),
                                    self.gs.fill_alpha,
                                    self.gs.blend,
                                );
                            }
                        }
                    }
                }
                PaintMode::Stroke => {
                    let stroked = self.stroke_polys();
                    if let Some(bounds) = render_region_bbox(
                        &stroked,
                        self.width,
                        self.height,
                        FillRule::Nonzero,
                        self.clip_bbox,
                        &mut self.scratch,
                    ) {
                        let bw = bounds.2 - bounds.0;
                        let bh = bounds.3 - bounds.1;
                        self.apply_dash_duty_bbox(bw, bh);
                        if self.gs.stroke_cs == 3 {
                            let pat = self.gs.stroke_pattern.clone();
                            let uncol = self.gs.stroke.rgb();
                            let a = self.gs.stroke_alpha;
                            let b = self.gs.blend;
                            if let Some(pat) = pat {
                                self.paint_pattern(
                                    &pat,
                                    uncol,
                                    bounds,
                                    out,
                                    ga.as_deref_mut(),
                                    a,
                                    b,
                                );
                            } else {
                                self.unsupported(b"SCN");
                            }
                        } else {
                            composite_bbox(
                                out,
                                ga.as_deref_mut(),
                                self.width as usize,
                                bounds,
                                &self.scratch.cov,
                                self.clip_mask.as_deref(),
                                self.gs.smask.as_deref(),
                                self.gs.stroke.rgb(),
                                self.gs.stroke_alpha,
                                self.gs.blend,
                            );
                        }
                    }
                }
                PaintMode::FillStroke(rule) => {
                    // ISO 32000-1 §11.7.4.4: when fill or stroke is translucent
                    // (solid colors), fill and stroke form one non-isolated
                    // knockout object — stroke knocks out fill in the overlap.
                    if self.gs.fill_cs != 3
                        && self.gs.stroke_cs != 3
                        && (self.gs.fill_alpha < 1.0 || self.gs.stroke_alpha < 1.0)
                    {
                        let fill_data = render_region_bbox(
                            &device,
                            self.width,
                            self.height,
                            rule,
                            self.clip_bbox,
                            &mut self.scratch,
                        )
                        .map(|b| {
                            let len = (b.2 - b.0) * (b.3 - b.1);
                            (b, self.scratch.cov[..len].to_vec())
                        });
                        let stroked = self.stroke_polys();
                        let stroke_bounds = render_region_bbox(
                            &stroked,
                            self.width,
                            self.height,
                            FillRule::Nonzero,
                            self.clip_bbox,
                            &mut self.scratch,
                        );
                        if let Some(sb) = stroke_bounds {
                            self.apply_dash_duty_bbox(sb.2 - sb.0, sb.3 - sb.1);
                        }
                        let union = match (fill_data.as_ref().map(|(b, _)| *b), stroke_bounds) {
                            (Some(a), Some(b)) => {
                                Some((a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))
                            }
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        };
                        if let Some((ux0, uy0, ux1, uy1)) = union {
                            let w = self.width as usize;
                            let fill_rgb = self.gs.fill.rgb();
                            let stroke_rgb = self.gs.stroke.rgb();
                            let ca = self.gs.fill_alpha;
                            let cap_a = self.gs.stroke_alpha;
                            let blend = self.gs.blend;
                            let separable = crate::gstate::blend_separable(blend);
                            let clip_mask = self.clip_mask.as_deref();
                            let smask = self.gs.smask.as_deref();
                            let s_cov_buf = &self.scratch.cov;
                            for y in uy0..uy1 {
                                let row_off = y * w;
                                for x in ux0..ux1 {
                                    let fc = match fill_data.as_ref() {
                                        Some(((fx0, fy0, fx1, fy1), buf))
                                            if x >= *fx0 && x < *fx1 && y >= *fy0 && y < *fy1 =>
                                        {
                                            buf[(y - *fy0) * (*fx1 - *fx0) + (x - *fx0)] as f64
                                                / 255.0
                                        }
                                        _ => 0.0,
                                    };
                                    let sc = match stroke_bounds {
                                        Some((sx0, sy0, sx1, sy1))
                                            if x >= sx0 && x < sx1 && y >= sy0 && y < sy1 =>
                                        {
                                            s_cov_buf[(y - sy0) * (sx1 - sx0) + (x - sx0)] as f64
                                                / 255.0
                                        }
                                        _ => 0.0,
                                    };
                                    if fc == 0.0 && sc == 0.0 {
                                        continue;
                                    }
                                    let af = fc * (1.0 - sc) * ca;
                                    let as_ = sc * cap_a;
                                    let a_tot = af + as_;
                                    if a_tot <= 0.0 {
                                        continue;
                                    }
                                    let pidx = row_off + x;
                                    let mut env = 1.0;
                                    if let Some(m) = clip_mask {
                                        env *= m[pidx] as f64 / 255.0;
                                    }
                                    if let Some(sm) = smask {
                                        env *= sm[pidx] as f64 / 255.0;
                                    }
                                    let ci = (a_tot * env * 255.0).round().clamp(0.0, 255.0) as u32;
                                    if ci == 0 {
                                        continue;
                                    }
                                    let wf = af / a_tot;
                                    let ws = as_ / a_tot;
                                    let rgb = [
                                        (fill_rgb[0] as f64 * wf + stroke_rgb[0] as f64 * ws)
                                            .round()
                                            .clamp(0.0, 255.0)
                                            as u8,
                                        (fill_rgb[1] as f64 * wf + stroke_rgb[1] as f64 * ws)
                                            .round()
                                            .clamp(0.0, 255.0)
                                            as u8,
                                        (fill_rgb[2] as f64 * wf + stroke_rgb[2] as f64 * ws)
                                            .round()
                                            .clamp(0.0, 255.0)
                                            as u8,
                                    ];
                                    composite_px(
                                        &mut out.data,
                                        pidx * 3,
                                        ga.as_deref_mut(),
                                        pidx,
                                        rgb,
                                        ci,
                                        blend,
                                        separable,
                                    );
                                }
                            }
                        }
                    } else {
                        if let Some(bounds) = render_region_bbox(
                            &device,
                            self.width,
                            self.height,
                            rule,
                            self.clip_bbox,
                            &mut self.scratch,
                        ) {
                            if self.gs.fill_cs == 3 {
                                let pat = self.gs.fill_pattern.clone();
                                let uncol = self.gs.fill.rgb();
                                let a = self.gs.fill_alpha;
                                let b = self.gs.blend;
                                if let Some(pat) = pat {
                                    self.paint_pattern(
                                        &pat,
                                        uncol,
                                        bounds,
                                        out,
                                        ga.as_deref_mut(),
                                        a,
                                        b,
                                    );
                                } else {
                                    self.unsupported(b"scn");
                                }
                            } else {
                                composite_bbox(
                                    out,
                                    ga.as_deref_mut(),
                                    self.width as usize,
                                    bounds,
                                    &self.scratch.cov,
                                    self.clip_mask.as_deref(),
                                    self.gs.smask.as_deref(),
                                    self.gs.fill.rgb(),
                                    self.gs.fill_alpha,
                                    self.gs.blend,
                                );
                            }
                        }
                        let stroked = self.stroke_polys();
                        if let Some(bounds) = render_region_bbox(
                            &stroked,
                            self.width,
                            self.height,
                            FillRule::Nonzero,
                            self.clip_bbox,
                            &mut self.scratch,
                        ) {
                            let bw = bounds.2 - bounds.0;
                            let bh = bounds.3 - bounds.1;
                            self.apply_dash_duty_bbox(bw, bh);
                            if self.gs.stroke_cs == 3 {
                                let pat = self.gs.stroke_pattern.clone();
                                let uncol = self.gs.stroke.rgb();
                                let a = self.gs.stroke_alpha;
                                let b = self.gs.blend;
                                if let Some(pat) = pat {
                                    self.paint_pattern(
                                        &pat,
                                        uncol,
                                        bounds,
                                        out,
                                        ga.as_deref_mut(),
                                        a,
                                        b,
                                    );
                                } else {
                                    self.unsupported(b"SCN");
                                }
                            } else {
                                composite_bbox(
                                    out,
                                    ga.as_deref_mut(),
                                    self.width as usize,
                                    bounds,
                                    &self.scratch.cov,
                                    self.clip_mask.as_deref(),
                                    self.gs.smask.as_deref(),
                                    self.gs.stroke.rgb(),
                                    self.gs.stroke_alpha,
                                    self.gs.blend,
                                );
                            }
                        }
                    }
                }
            }
        }
        if let Some(rule) = self.pending_clip.take() {
            self.push_clip(&device, rule, out, ga);
        }
        self.path.clear();
        self.subs.clear();
    }

    /// Clip filled user-space polygons against the inverse-mapped device viewport
    /// before transforming by extreme CTMs (`scale > 1e3`, e.g. 1e20 zoom),
    /// preventing floating-point cancellation in edge scan conversion.
    fn clip_user_subs(&self, subs: &[SubPath]) -> Vec<SubPath> {
        let Some(inv) = invert_ctm_hi(self.gs.ctm) else {
            return self.transform_subs(subs);
        };
        let (rx0, ry0, rx1, ry1) =
            self.clip_bbox
                .unwrap_or((0.0, 0.0, self.width as f64, self.height as f64));
        if rx1 <= rx0 || ry1 <= ry0 {
            return Vec::new();
        }
        let (ux0, uy0, ux1, uy1) = inv_bbox(&inv, rx0 - 2.0, ry0 - 2.0, rx1 + 2.0, ry1 + 2.0);
        let ctm = self.gs.ctm;
        let mut out = Vec::new();
        for sub in subs {
            let clipped = clip_poly_rect(&sub.pts, ux0, uy0, ux1, uy1);
            if clipped.len() >= 3 {
                out.push(SubPath::new(
                    clipped.into_iter().map(|p| ctm.apply(p.x, p.y)).collect(),
                ));
            }
        }
        out
    }

    /// Paint a `PatternType 2` shading pattern (axial Type 2 / radial Type 3)
    /// masked by `shape_cov` over `bounds`.
    #[allow(clippy::too_many_arguments)]
    fn paint_shading_pattern(
        &mut self,
        sh: &Shading,
        pat_mat: [f64; 6],
        background: Option<[u8; 3]>,
        shape_cov: &[u8],
        bounds: (usize, usize, usize, usize),
        out: &mut Rgb,
        mut ga: Option<&mut [u8]>,
        alpha: f64,
        blend: u8,
    ) {
        if !matches!(sh.stype, 2 | 3) {
            self.unsupported(b"scn");
            return;
        }
        let Some(func) = sh.func.as_ref() else {
            self.unsupported(b"scn");
            return;
        };
        if func.eval_1d(0.0, sh.comps).is_none() {
            self.unsupported(b"scn");
            return;
        }
        let m = self.base_ctm.then(Ctm(pat_mat)).then(Ctm(sh.matrix));
        let Some(inv) = invert_ctm(m) else {
            return;
        };
        let (bx0, by0, bx1, by1) = bounds;
        let bw = bx1 - bx0;
        let (mut rx0, mut ry0, mut rx1, mut ry1) = (bx0 as f64, by0 as f64, bx1 as f64, by1 as f64);
        if background.is_none() {
            if let Some(bbox) = sh.bbox {
                let b = mapped_bbox(m, bbox, self.width, self.height);
                rx0 = rx0.max(b.0);
                ry0 = ry0.max(b.1);
                rx1 = rx1.min(b.2);
                ry1 = ry1.min(b.3);
            }
        }
        let bbox_dev = sh
            .bbox
            .map(|bbox| mapped_bbox(m, bbox, self.width, self.height));
        let px0 = (rx0.floor() as usize).max(bx0);
        let py0 = (ry0.floor() as usize).max(by0);
        let px1 = (rx1.ceil() as usize).min(bx1);
        let py1 = (ry1.ceil() as usize).min(by1);
        if px1 <= px0 || py1 <= py0 {
            return;
        }
        let [ia, ib, ic, id, ie, iff] = inv.0;
        let (t0, t1) = if sh.domain.len() >= 2 {
            (sh.domain[0], sh.domain[1])
        } else {
            (0.0, 1.0)
        };
        let comps = sh.comps;
        let cs = match comps {
            1 => 0,
            3 => 1,
            _ => 2,
        };
        let extend = sh.extend;
        let w = self.width as usize;
        let sw = 3 * w;
        let clip_mask = self.clip_mask.as_deref();
        let smask = self.gs.smask.as_deref();
        let separable = crate::gstate::blend_separable(blend);

        let eval_param = |sx: f64, sy: f64| -> Option<f64> {
            if sh.stype == 2 {
                if sh.coords.len() != 4 {
                    return None;
                }
                let [ax0, ay0, ax1, ay1] = [sh.coords[0], sh.coords[1], sh.coords[2], sh.coords[3]];
                let dx = ax1 - ax0;
                let dy = ay1 - ay0;
                let denom = dx * dx + dy * dy;
                let xp = if denom > 0.0 {
                    ((sx - ax0) * dx + (sy - ay0) * dy) / denom
                } else {
                    0.0
                };
                if (xp < 0.0 && !extend[0]) || (xp > 1.0 && !extend[1]) {
                    return None;
                }
                Some(t0 + (t1 - t0) * xp.clamp(0.0, 1.0))
            } else {
                if sh.coords.len() != 6 {
                    return None;
                }
                let [cx0, cy0, r0, cx1, cy1, r1] = [
                    sh.coords[0],
                    sh.coords[1],
                    sh.coords[2],
                    sh.coords[3],
                    sh.coords[4],
                    sh.coords[5],
                ];
                if r0 <= 0.0 && r1 <= 0.0 {
                    return None;
                }
                let dx = cx1 - cx0;
                let dy = cy1 - cy0;
                let dr = r1 - r0;
                let a = dx * dx + dy * dy - dr * dr;
                let a_scale = (dx * dx + dy * dy + dr * dr).max(1.0);
                let qx = sx - cx0;
                let qy = sy - cy0;
                let admissible = |s: f64| {
                    (s >= 0.0 || extend[0]) && (s <= 1.0 || extend[1]) && (r0 + s * dr >= 0.0)
                };
                let b = -2.0 * (qx * dx + qy * dy + r0 * dr);
                let c = qx * qx + qy * qy - r0 * r0;
                let s = if a.abs() <= 1e-12 * a_scale {
                    if b.abs() <= 1e-12 {
                        None
                    } else {
                        let s = -c / b;
                        admissible(s).then_some(s)
                    }
                } else {
                    let disc = b * b - 4.0 * a * c;
                    if disc < 0.0 {
                        None
                    } else {
                        let root = disc.sqrt();
                        let s1 = (-b + root) / (2.0 * a);
                        let s2 = (-b - root) / (2.0 * a);
                        let (hi, lo) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
                        if admissible(hi) {
                            Some(hi)
                        } else if admissible(lo) {
                            Some(lo)
                        } else {
                            None
                        }
                    }
                }?;
                Some(t0 + (t1 - t0) * s.clamp(0.0, 1.0))
            }
        };

        for y in py0..py1 {
            let cy = y as f64 + 0.5;
            let b_cov = (y - by0) * bw;
            let b_page = y * w;
            let row_off = y * sw;
            for x in px0..px1 {
                let raw = shape_cov[b_cov + (x - bx0)];
                if raw == 0 {
                    continue;
                }
                let ci = shade_cov(
                    match clip_mask {
                        Some(mm) => (raw as u32 * mm[b_page + x] as u32) / 255,
                        None => raw as u32,
                    },
                    smask,
                    b_page + x,
                    alpha,
                );
                if ci == 0 {
                    continue;
                }
                let cx = x as f64 + 0.5;
                let cy_f = cy;
                let in_bbox =
                    bbox_dev.is_none_or(|b| cx >= b.0 && cx <= b.2 && cy_f >= b.1 && cy_f <= b.3);
                let rgb = if in_bbox {
                    let sx = ia * cx + ic * cy + ie;
                    let sy = ib * cx + id * cy + iff;
                    match eval_param(sx, sy).and_then(|t| func.eval_1d(t, comps)) {
                        Some(vals) => Color { cs, v: vals }.rgb(),
                        None => match background {
                            Some(bg) => bg,
                            None => continue,
                        },
                    }
                } else {
                    match background {
                        Some(bg) => bg,
                        None => continue,
                    }
                };
                composite_px(
                    &mut out.data,
                    row_off + x * 3,
                    ga.as_deref_mut(),
                    b_page + x,
                    rgb,
                    ci,
                    blend,
                    separable,
                );
            }
        }
    }

    /// Paint a `PatternType 1` tiling pattern masked by `self.scratch.cov` over
    /// `bounds`. Supports sub-pixel area-averaged cutoff (`min_step < 0.75`),
    /// cached tile resampling (`1 px <= step <= 512 px`), and direct viewport-clipped
    /// tile descent (handling 1e20 zoom without precision collapse).
    #[allow(clippy::too_many_arguments)]
    fn paint_pattern(
        &mut self,
        pat: &Pattern,
        uncolored_rgb: [u8; 3],
        bounds: (usize, usize, usize, usize),
        out: &mut Rgb,
        mut ga: Option<&mut [u8]>,
        alpha: f64,
        blend: u8,
    ) {
        let (bx0, by0, bx1, by1) = bounds;
        let bw = bx1 - bx0;
        let bh = by1 - by0;
        if bw == 0 || bh == 0 {
            return;
        }
        let shape_cov = self.scratch.cov[..bw * bh].to_vec();
        if let Some(sp) = pat.as_shading() {
            self.paint_shading_pattern(
                &sp.shading,
                sp.matrix,
                sp.background,
                &shape_cov,
                bounds,
                out,
                ga,
                alpha,
                blend,
            );
            return;
        }
        let inner = pat.inner();
        let pat_ctm = self.base_ctm.then(Ctm(inner.matrix));
        let step_x_px = (pat_ctm.0[0] * inner.xstep).hypot(pat_ctm.0[1] * inner.xstep);
        let step_y_px = (pat_ctm.0[2] * inner.ystep).hypot(pat_ctm.0[3] * inner.ystep);
        if !step_x_px.is_finite() || !step_y_px.is_finite() || step_x_px <= 0.0 || step_y_px <= 0.0
        {
            return;
        }
        let min_step = step_x_px.min(step_y_px);
        let max_step = step_x_px.max(step_y_px);
        let image_path = self.image_path.clone();

        // Regime A: sub-pixel pattern period -> area-averaged color over one period.
        if min_step < 0.75 {
            let Ok(avg) =
                pat.avg_rgba(&|p, tw, th| render_pattern_tile(p, tw, th, image_path.as_ref()))
            else {
                self.unsupported(b"scn");
                return;
            };
            if avg[3] <= 1e-4 {
                return;
            }
            let rgb = if inner.paint_type == 2 {
                uncolored_rgb
            } else {
                [
                    (avg[0] / avg[3] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (avg[1] / avg[3] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (avg[2] / avg[3] * 255.0).round().clamp(0.0, 255.0) as u8,
                ]
            };
            composite_bbox(
                out,
                ga,
                self.width as usize,
                bounds,
                &shape_cov,
                self.clip_mask.as_deref(),
                self.gs.smask.as_deref(),
                rgb,
                alpha * avg[3],
                blend,
            );
            return;
        }

        let Some(inv) = invert_ctm_hi(pat_ctm) else {
            return;
        };
        let (ux0, uy0, ux1, uy1) = inv_bbox(&inv, bx0 as f64, by0 as f64, bx1 as f64, by1 as f64);
        let xs = inner.xstep;
        let ys = inner.ystep;
        let [pbx0, pby0, pbx1, pby1] = inner.bbox;
        let ix_a = ((ux0 - pbx1) / xs).floor() as i64 - 1;
        let ix_b = ((ux1 - pbx0) / xs).ceil() as i64 + 1;
        let (ix_lo, ix_hi) = if xs > 0.0 {
            (ix_a.min(ix_b), ix_a.max(ix_b))
        } else {
            let ra = ((ux0 - pbx0) / xs).ceil() as i64 + 1;
            let rb = ((ux1 - pbx1) / xs).floor() as i64 - 1;
            (ra.min(rb), ra.max(rb))
        };
        let iy_a = ((uy0 - pby1) / ys).floor() as i64 - 1;
        let iy_b = ((uy1 - pby0) / ys).ceil() as i64 + 1;
        let (iy_lo, iy_hi) = if ys > 0.0 {
            (iy_a.min(iy_b), iy_a.max(iy_b))
        } else {
            let ra = ((uy0 - pby0) / ys).ceil() as i64 + 1;
            let rb = ((uy1 - pby1) / ys).floor() as i64 - 1;
            (ra.min(rb), ra.max(rb))
        };

        let mut ixs = Vec::new();
        for ix in ix_lo..=ix_hi {
            if ixs.len() > 4096 {
                break;
            }
            let x_a = pbx0 + ix as f64 * xs;
            let x_b = pbx1 + ix as f64 * xs;
            if x_b > ux0 && x_a < ux1 {
                ixs.push(ix);
            }
        }
        let mut iys = Vec::new();
        for iy in iy_lo..=iy_hi {
            if iys.len() > 4096 {
                break;
            }
            let y_a = pby0 + iy as f64 * ys;
            let y_b = pby1 + iy as f64 * ys;
            if y_b > uy0 && y_a < uy1 {
                iys.push(iy);
            }
        }
        if ixs.is_empty() || iys.is_empty() {
            return;
        }

        let tile_count = (ixs.len() as u64) * (iys.len() as u64);
        let bbox_wider = (pbx1 - pbx0) > xs.abs() * 1.001 || (pby1 - pby0) > ys.abs() * 1.001;
        let w = self.width as usize;
        let sw = 3 * w;
        let separable = crate::gstate::blend_separable(blend);
        let clip_mask = self.clip_mask.as_deref();
        let smask = self.gs.smask.as_deref();

        // Regime C: repeated cell resampling from cached canonical tile.
        if !bbox_wider && max_step <= 512.0 && tile_count > 4 {
            let tw = ((step_x_px * 2.0).ceil() as u32).clamp(16, 256);
            let th = ((step_y_px * 2.0).ceil() as u32).clamp(16, 256);
            let Ok(tile) = pat.cached_tile(tw, th, &|p, w2, h2| {
                render_pattern_tile(p, w2, h2, image_path.as_ref())
            }) else {
                self.unsupported(b"scn");
                return;
            };
            let abs_xs = xs.abs();
            let abs_ys = ys.abs();
            let tw_f = tile.w as f64;
            let th_f = tile.h as f64;
            let tw_i = tile.w as usize;
            let th_i = tile.h as usize;
            for y in by0..by1 {
                let b_cov = (y - by0) * bw;
                let b_page = y * w;
                let mut row_ga = ga.as_deref_mut();
                for x in bx0..bx1 {
                    let raw = shape_cov[b_cov + (x - bx0)];
                    if raw == 0 {
                        continue;
                    }
                    let mut c = raw as u32;
                    if let Some(m) = clip_mask {
                        c = (c * m[b_page + x] as u32) / 255;
                    }
                    if let Some(sm) = smask {
                        c = (c * sm[b_page + x] as u32) / 255;
                    }
                    if c == 0 {
                        continue;
                    }
                    let (u, v) = inv_apply_precise(&inv, x as f64 + 0.5, y as f64 + 0.5);
                    let fx = ((u - pbx0) / abs_xs).rem_euclid(1.0) * tw_f - 0.5;
                    let fy = ((v - pby0) / abs_ys).rem_euclid(1.0) * th_f - 0.5;
                    let x0 = (fx.floor() as isize).rem_euclid(tw_i as isize) as usize;
                    let y0 = (fy.floor() as isize).rem_euclid(th_i as isize) as usize;
                    let x1 = (x0 + 1) % tw_i;
                    let y1 = (y0 + 1) % th_i;
                    let wx = fx - fx.floor();
                    let wy = fy - fy.floor();
                    let i00 = y0 * tw_i + x0;
                    let i10 = y0 * tw_i + x1;
                    let i01 = y1 * tw_i + x0;
                    let i11 = y1 * tw_i + x1;
                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;
                    let ta = w00 * tile.alpha[i00] as f64
                        + w10 * tile.alpha[i10] as f64
                        + w01 * tile.alpha[i01] as f64
                        + w11 * tile.alpha[i11] as f64;
                    if ta <= 0.5 {
                        continue;
                    }
                    let ci = ((c as f64 / 255.0) * alpha * ta).round().clamp(0.0, 255.0) as u32;
                    if ci == 0 {
                        continue;
                    }
                    let src = if inner.paint_type == 2 {
                        uncolored_rgb
                    } else {
                        let sr = w00 * tile.rgb[i00 * 3] as f64
                            + w10 * tile.rgb[i10 * 3] as f64
                            + w01 * tile.rgb[i01 * 3] as f64
                            + w11 * tile.rgb[i11 * 3] as f64;
                        let sg = w00 * tile.rgb[i00 * 3 + 1] as f64
                            + w10 * tile.rgb[i10 * 3 + 1] as f64
                            + w01 * tile.rgb[i01 * 3 + 1] as f64
                            + w11 * tile.rgb[i11 * 3 + 1] as f64;
                        let sb = w00 * tile.rgb[i00 * 3 + 2] as f64
                            + w10 * tile.rgb[i10 * 3 + 2] as f64
                            + w01 * tile.rgb[i01 * 3 + 2] as f64
                            + w11 * tile.rgb[i11 * 3 + 2] as f64;
                        [
                            (sr / ta * 255.0).round().clamp(0.0, 255.0) as u8,
                            (sg / ta * 255.0).round().clamp(0.0, 255.0) as u8,
                            (sb / ta * 255.0).round().clamp(0.0, 255.0) as u8,
                        ]
                    };
                    composite_px(
                        &mut out.data,
                        y * sw + x * 3,
                        row_ga.as_deref_mut(),
                        y * w + x,
                        src,
                        ci,
                        blend,
                        separable,
                    );
                }
            }
            return;
        }

        // Regime B: direct viewport-clipped tile descent into tight bw x bh buffer.
        if tile_count > 1024 {
            self.unsupported(b"scn");
            return;
        }
        let mut tbuf = Rgb::black(bw as u32, bh as u32);
        let mut talpha = vec![0u8; bw * bh];
        let mut pat_fonts: Option<FontList> = None;
        for &iy in &iys {
            for &ix in &ixs {
                let fonts = pat_fonts
                    .get_or_insert_with(|| {
                        Arc::new(
                            inner
                                .fonts
                                .iter()
                                .map(|(n, f)| (n.clone(), Arc::new(f.clone())))
                                .collect(),
                        )
                    })
                    .clone();
                // Translate tile to pattern space `(ix * xs, iy * ys)`, shift device
                // origin to `(bx0, by0)` for the tight `bw x bh` buffer.
                let off_x = ix as f64 * xs;
                let off_y = iy as f64 * ys;
                let tile_ctm = pat_ctm.then(Ctm([1.0, 0.0, 0.0, 1.0, off_x, off_y]));
                let local_ctm = Ctm([
                    tile_ctm.0[0],
                    tile_ctm.0[1],
                    tile_ctm.0[2],
                    tile_ctm.0[3],
                    tile_ctm.0[4] - bx0 as f64,
                    tile_ctm.0[5] - by0 as f64,
                ]);
                let mut gs = GState {
                    ctm: local_ctm,
                    ..GState::default()
                };
                if inner.paint_type == 2 {
                    gs.fill = Color {
                        cs: 1,
                        v: [1.0, 1.0, 1.0, 0.0],
                    };
                    gs.stroke = Color {
                        cs: 1,
                        v: [1.0, 1.0, 1.0, 0.0],
                    };
                    gs.fill_cs = 1;
                    gs.stroke_cs = 1;
                }
                let mut sub = Interp {
                    width: bw as u32,
                    height: bh as u32,
                    gs,
                    base_ctm: local_ctm,
                    stack: Vec::new(),
                    clip_mask: None,
                    clip_bbox: None,
                    clip_stack: Vec::new(),
                    pending_fill: None,
                    clip_aa_pixels: Vec::new(),
                    clip_aa_valid: false,
                    path: Vec::new(),
                    subs: Vec::new(),
                    pending_clip: None,
                    scratch: RasterScratch::default(),
                    form_cache: std::collections::HashMap::new(),
                    form_cache_bytes: 0,
                    shadings: inner.shadings.clone(),
                    xobjects: Arc::new(inner.xobjects.clone()),
                    images: Arc::new(inner.images.clone()),
                    image_path: self.image_path.clone(),
                    gstates: inner.gstates.clone(),
                    fonts,
                    patterns: Arc::new(inner.patterns.clone()),
                    oc_props: Arc::new(Vec::new()),
                    mc_stack: Vec::new(),
                    oc_hidden_depth: 0,
                    xobj_depth: self.xobj_depth + 1,
                    err: None,
                };
                if sub
                    .run_into(&inner.content, &mut tbuf, Some(&mut talpha))
                    .is_err()
                {
                    self.unsupported(b"scn");
                    return;
                }
            }
        }
        for y in by0..by1 {
            let b_cov = (y - by0) * bw;
            let b_page = y * w;
            let mut row_ga = ga.as_deref_mut();
            for x in bx0..bx1 {
                let raw = shape_cov[b_cov + (x - bx0)];
                let ag = talpha[b_cov + (x - bx0)] as u32;
                if raw == 0 || ag == 0 {
                    continue;
                }
                let mut c = (raw as u32 * ag) / 255;
                if let Some(m) = clip_mask {
                    c = (c * m[b_page + x] as u32) / 255;
                }
                if let Some(sm) = smask {
                    c = (c * sm[b_page + x] as u32) / 255;
                }
                let ci = ((c as f64) * alpha).round().clamp(0.0, 255.0) as u32;
                if ci == 0 {
                    continue;
                }
                let src = if inner.paint_type == 2 {
                    uncolored_rgb
                } else {
                    let ti = (b_cov + (x - bx0)) * 3;
                    [
                        ((tbuf.data[ti] as u32 * 255) / ag).min(255) as u8,
                        ((tbuf.data[ti + 1] as u32 * 255) / ag).min(255) as u8,
                        ((tbuf.data[ti + 2] as u32 * 255) / ag).min(255) as u8,
                    ]
                };
                composite_px(
                    &mut out.data,
                    y * sw + x * 3,
                    row_ga.as_deref_mut(),
                    y * w + x,
                    src,
                    ci,
                    blend,
                    separable,
                );
            }
        }
    }

    /// Build stroke outline polygons in user space and map through CTM so
    /// anisotropic scaling, caps (0 butt, 1 round, 2 square), joins (0 miter
    /// with miter_limit, 1 round, 2 bevel), zero-length `1 J` discs, and
    /// viewport-clipped dashes all behave per ISO 32000-1 §8.4.3.
    fn stroke_polys(&self) -> Vec<SubPath> {
        use rayon::prelude::*;
        let ctm = self.gs.ctm;
        let max_scale = self.max_stroke_scale();
        if !max_scale.is_finite() || max_scale <= 0.0 {
            return Vec::new();
        }
        let r_u = if self.gs.line_width > 0.0 {
            self.gs.line_width * 0.5
        } else {
            // Line width 0 in PDF: thinnest 1-device-pixel stroke.
            0.5 / ctm.scale().max(1e-6)
        };
        if !r_u.is_finite() || r_u <= 0.0 {
            return Vec::new();
        }
        let (rx0, ry0, rx1, ry1) =
            self.clip_bbox
                .unwrap_or((0.0, 0.0, self.width as f64, self.height as f64));
        if rx1 <= rx0 || ry1 <= ry0 {
            return Vec::new();
        }
        let dev_r = r_u * max_scale;
        let pad = (dev_r * self.gs.miter.max(1.0) + 4.0).clamp(4.0, 1e6);
        let cbox = (rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad);
        // When zoomed far beyond 1e3x (e.g. 1e20 zoom), clip segments in user
        // space against the inverse-mapped viewport + stroke radius to prevent
        // floating-point cancellation or false offscreen hits.
        let user_cbox = if max_scale > 1e3 {
            invert_ctm_hi(ctm).map(|inv| {
                let (ux0, uy0, ux1, uy1) =
                    inv_bbox(&inv, rx0 - 4.0, ry0 - 4.0, rx1 + 4.0, ry1 + 4.0);
                let up = r_u * self.gs.miter.max(1.0);
                (ux0 - up, uy0 - up, ux1 + up, uy1 + up)
            })
        } else {
            None
        };
        let seg_hits_view = |p0: Point, p1: Point| -> bool {
            if let Some(ub) = user_cbox {
                clip_segment_t(p0, p1, ub.0, ub.1, ub.2, ub.3).is_some()
            } else {
                let da = ctm.apply(p0.x, p0.y);
                let db = ctm.apply(p1.x, p1.y);
                clip_segment_t(da, db, cbox.0, cbox.1, cbox.2, cbox.3).is_some()
            }
        };
        let cap_segs =
            ((2.0 * std::f64::consts::PI * dev_r).sqrt().ceil() as usize * 2).clamp(12, 48);
        let dash = self.normalized_dash();
        let period: f64 = dash.iter().sum();
        let coarse_dash =
            !dash.is_empty() && period.is_finite() && period > 0.0 && period * max_scale >= 1.0;

        let stroke_sub = |sub: &SubPath| -> Vec<SubPath> {
            let mut polys = Vec::new();
            if sub.pts.len() < 2 {
                return polys;
            }
            let first = sub.pts[0];
            let last = sub.pts[sub.pts.len() - 1];
            let is_closed = sub.pts.len() >= 3 && (last.x - first.x).hypot(last.y - first.y) < 1e-7;

            // Collect non-degenerate user-space segments.
            struct Seg {
                p0: Point,
                p1: Point,
                len: f64,
                ux: f64,
                uy: f64,
            }
            let mut segs: Vec<Seg> = Vec::with_capacity(sub.pts.len() - 1);
            let mut total_dev = 0.0f64;
            let mut prev_dev = ctm.apply(first.x, first.y);
            for w in sub.pts.windows(2) {
                let (a, b) = (w[0], w[1]);
                let cur_dev = ctm.apply(b.x, b.y);
                total_dev += (cur_dev.x - prev_dev.x).hypot(cur_dev.y - prev_dev.y);
                prev_dev = cur_dev;
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let len = dx.hypot(dy);
                if len >= 1e-12 {
                    segs.push(Seg {
                        p0: a,
                        p1: b,
                        len,
                        ux: dx / len,
                        uy: dy / len,
                    });
                }
            }
            if segs.is_empty() || total_dev < 1e-6 {
                // Zero-length subpath: round cap (`1 J`) paints a disc/ellipse.
                if self.gs.cap == 1 {
                    let center_d = ctm.apply(first.x, first.y);
                    if center_d.x + dev_r >= cbox.0
                        && center_d.x - dev_r <= cbox.2
                        && center_d.y + dev_r >= cbox.1
                        && center_d.y - dev_r <= cbox.3
                    {
                        let mut pts = Vec::with_capacity(cap_segs + 1);
                        for k in 0..cap_segs {
                            let ang = (k as f64 / cap_segs as f64) * std::f64::consts::TAU;
                            pts.push(
                                ctm.apply(first.x + r_u * ang.cos(), first.y + r_u * ang.sin()),
                            );
                        }
                        if let Some(&f) = pts.first() {
                            pts.push(f);
                        }
                        polys.push(SubPath::new(pts));
                    }
                }
                return polys;
            }

            let emit_quad = |polys: &mut Vec<SubPath>, a: Point, b: Point, ux: f64, uy: f64| {
                let nx = -uy * r_u;
                let ny = ux * r_u;
                let p0 = ctm.apply(a.x + nx, a.y + ny);
                let p1 = ctm.apply(b.x + nx, b.y + ny);
                let p2 = ctm.apply(b.x - nx, b.y - ny);
                let p3 = ctm.apply(a.x - nx, a.y - ny);
                polys.push(SubPath::new(vec![p0, p1, p2, p3, p0]));
            };

            let emit_cap = |polys: &mut Vec<SubPath>, p: Point, dx: f64, dy: f64| {
                if self.gs.cap == 0 {
                    return;
                }
                let nx = -dy * r_u;
                let ny = dx * r_u;
                if self.gs.cap == 2 {
                    let q0 = ctm.apply(p.x + nx, p.y + ny);
                    let q1 = ctm.apply(p.x + dx * r_u + nx, p.y + dy * r_u + ny);
                    let q2 = ctm.apply(p.x + dx * r_u - nx, p.y + dy * r_u - ny);
                    let q3 = ctm.apply(p.x - nx, p.y - ny);
                    polys.push(SubPath::new(vec![q0, q1, q2, q3, q0]));
                    return;
                }
                // Round cap (1): semicircle facing (dx, dy).
                let steps = (cap_segs / 2).max(6);
                let base_ang = ny.atan2(nx);
                let mut pts = Vec::with_capacity(steps + 3);
                let c = ctm.apply(p.x, p.y);
                pts.push(c);
                for k in 0..=steps {
                    let ang = base_ang - (k as f64 / steps as f64) * std::f64::consts::PI;
                    pts.push(ctm.apply(p.x + r_u * ang.cos(), p.y + r_u * ang.sin()));
                }
                pts.push(c);
                polys.push(SubPath::new(pts));
            };

            let emit_join =
                |polys: &mut Vec<SubPath>, p: Point, u0x: f64, u0y: f64, u1x: f64, u1y: f64| {
                    let cross = u0x * u1y - u0y * u1x;
                    let dot = (u0x * u1x + u0y * u1y).clamp(-1.0, 1.0);
                    if (1.0 - dot) < 1e-9 && cross.abs() < 1e-9 {
                        return;
                    }
                    let c = ctm.apply(p.x, p.y);
                    // 180-degree reversal: round draws semicircle; miter/bevel draws nothing extra.
                    if cross.abs() < 1e-12 && dot < 0.0 {
                        if self.gs.join == 1 {
                            let steps = (cap_segs / 2).max(6);
                            let base_ang = u0x.atan2(-u0y);
                            let mut pts = Vec::with_capacity(steps + 3);
                            pts.push(c);
                            for k in 0..=steps {
                                let ang =
                                    base_ang - (k as f64 / steps as f64) * std::f64::consts::PI;
                                pts.push(ctm.apply(p.x + r_u * ang.cos(), p.y + r_u * ang.sin()));
                            }
                            pts.push(c);
                            polys.push(SubPath::new(pts));
                        }
                        return;
                    }
                    let sign = if cross > 0.0 { -1.0 } else { 1.0 };
                    let o0x = -u0y * r_u * sign;
                    let o0y = u0x * r_u * sign;
                    let o1x = -u1y * r_u * sign;
                    let o1y = u1x * r_u * sign;
                    if self.gs.join == 1 {
                        let a0 = o0y.atan2(o0x);
                        let mut a1 = o1y.atan2(o1x);
                        let mut diff = a1 - a0;
                        if cross > 0.0 {
                            while diff < 0.0 {
                                diff += std::f64::consts::TAU;
                            }
                            a1 = a0 + diff;
                        } else {
                            while diff > 0.0 {
                                diff -= std::f64::consts::TAU;
                            }
                            a1 = a0 + diff;
                        }
                        let steps = ((diff.abs() / std::f64::consts::TAU * cap_segs as f64).ceil()
                            as usize)
                            .clamp(2, cap_segs);
                        let mut pts = Vec::with_capacity(steps + 3);
                        pts.push(c);
                        for k in 0..=steps {
                            let ang = a0 + (a1 - a0) * (k as f64 / steps as f64);
                            pts.push(ctm.apply(p.x + r_u * ang.cos(), p.y + r_u * ang.sin()));
                        }
                        pts.push(c);
                        polys.push(SubPath::new(pts));
                        return;
                    }
                    let p_o0 = ctm.apply(p.x + o0x, p.y + o0y);
                    let p_o1 = ctm.apply(p.x + o1x, p.y + o1y);
                    if self.gs.join == 0 && self.gs.miter > 0.0 {
                        let sin2 = (1.0 + dot) * 0.5;
                        let inv_m2 = 1.0 / (self.gs.miter * self.gs.miter);
                        if sin2 + 1e-12 >= inv_m2 && (1.0 + dot) > 1e-12 {
                            let denom = 1.0 + dot;
                            let mx = (o0x + o1x) / denom;
                            let my = (o0y + o1y) / denom;
                            let pm = ctm.apply(p.x + mx, p.y + my);
                            polys.push(SubPath::new(vec![c, p_o0, pm, p_o1, c]));
                            return;
                        }
                    }
                    polys.push(SubPath::new(vec![c, p_o0, p_o1, c]));
                };

            if coarse_dash {
                let mut dist = 0.0f64;
                let mut prev_on_end = false;
                let mut first_on_start = false;
                for (si, seg) in segs.iter().enumerate() {
                    let clip_t = if let Some(ub) = user_cbox {
                        clip_segment_t(seg.p0, seg.p1, ub.0, ub.1, ub.2, ub.3)
                    } else {
                        let da = ctm.apply(seg.p0.x, seg.p0.y);
                        let db = ctm.apply(seg.p1.x, seg.p1.y);
                        clip_segment_t(da, db, cbox.0, cbox.1, cbox.2, cbox.3)
                    };
                    let Some((t0, t1)) = clip_t else {
                        prev_on_end = false;
                        dist += seg.len;
                        continue;
                    };
                    let clip_d0 = dist + seg.len * t0;
                    let clip_len = seg.len * (t1 - t0);
                    let fracts = dash_on_fracts(clip_d0, clip_len, &dash, self.gs.dash_phase);
                    let mut seg_start_on = false;
                    let mut seg_end_on = false;
                    let dx = seg.p1.x - seg.p0.x;
                    let dy = seg.p1.y - seg.p0.y;
                    for &(fa, fb) in &fracts {
                        let ua = t0 + (t1 - t0) * fa;
                        let ub = t0 + (t1 - t0) * fb;
                        if ub <= ua {
                            continue;
                        }
                        if ua <= 1e-7 {
                            seg_start_on = true;
                        }
                        if ub >= 1.0 - 1e-7 {
                            seg_end_on = true;
                        }
                        let qa = Point {
                            x: seg.p0.x + dx * ua,
                            y: seg.p0.y + dy * ua,
                        };
                        let qb = Point {
                            x: seg.p0.x + dx * ub,
                            y: seg.p0.y + dy * ub,
                        };
                        emit_quad(&mut polys, qa, qb, seg.ux, seg.uy);
                        if self.gs.cap != 0 {
                            if ua > 1e-7 || (!is_closed && si == 0) {
                                emit_cap(&mut polys, qa, -seg.ux, -seg.uy);
                            }
                            if ub < 1.0 - 1e-7 || (!is_closed && si + 1 == segs.len()) {
                                emit_cap(&mut polys, qb, seg.ux, seg.uy);
                            }
                        }
                    }
                    if si == 0 {
                        first_on_start = seg_start_on;
                    }
                    if si > 0 && prev_on_end && seg_start_on {
                        let ps = &segs[si - 1];
                        emit_join(&mut polys, seg.p0, ps.ux, ps.uy, seg.ux, seg.uy);
                    }
                    prev_on_end = seg_end_on;
                    dist += seg.len;
                }
                if is_closed && prev_on_end && first_on_start && segs.len() >= 2 {
                    let s_last = &segs[segs.len() - 1];
                    let s_first = &segs[0];
                    let da = ctm.apply(s_first.p0.x, s_first.p0.y);
                    if da.x >= cbox.0 && da.x <= cbox.2 && da.y >= cbox.1 && da.y <= cbox.3 {
                        emit_join(
                            &mut polys, s_first.p0, s_last.ux, s_last.uy, s_first.ux, s_first.uy,
                        );
                    }
                }
                return polys;
            }

            // Solid (or sub-pixel duty-cycled) stroke.
            let mut seg_visible = vec![false; segs.len()];
            for (si, seg) in segs.iter().enumerate() {
                if seg_hits_view(seg.p0, seg.p1) {
                    seg_visible[si] = true;
                    emit_quad(&mut polys, seg.p0, seg.p1, seg.ux, seg.uy);
                }
            }
            for i in 1..segs.len() {
                if seg_visible[i - 1] || seg_visible[i] {
                    emit_join(
                        &mut polys,
                        segs[i].p0,
                        segs[i - 1].ux,
                        segs[i - 1].uy,
                        segs[i].ux,
                        segs[i].uy,
                    );
                }
            }
            if is_closed && segs.len() >= 2 && (seg_visible[segs.len() - 1] || seg_visible[0]) {
                let last_s = &segs[segs.len() - 1];
                emit_join(
                    &mut polys, segs[0].p0, last_s.ux, last_s.uy, segs[0].ux, segs[0].uy,
                );
            } else if !is_closed && self.gs.cap != 0 {
                if seg_visible[0] {
                    emit_cap(&mut polys, segs[0].p0, -segs[0].ux, -segs[0].uy);
                }
                let last_i = segs.len() - 1;
                if seg_visible[last_i] {
                    emit_cap(
                        &mut polys,
                        segs[last_i].p1,
                        segs[last_i].ux,
                        segs[last_i].uy,
                    );
                }
            }
            polys
        };

        if self.subs.len() >= 64 && !coarse_dash {
            self.subs.par_iter().map(stroke_sub).flatten().collect()
        } else {
            let mut polys = Vec::new();
            for sub in &self.subs {
                polys.extend(stroke_sub(sub));
            }
            polys
        }
    }
}

/// True when `subs` is a single closed axis-aligned rectangle strictly
/// covering `bounds` (lets full-page fills under clips skip edge sweeping).
fn is_full_cover_rect(subs: &[SubPath], bounds: (f64, f64, f64, f64)) -> bool {
    if subs.len() != 1 || bounds.2 <= bounds.0 || bounds.3 <= bounds.1 {
        return false;
    }
    let pts = &subs[0].pts;
    if pts.len() != 5 {
        return false;
    }
    if (pts[0].x - pts[4].x).abs() > 1e-6 || (pts[0].y - pts[4].y).abs() > 1e-6 {
        return false;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..4 {
        let (a, b) = (pts[i], pts[i + 1]);
        let dx = (b.x - a.x).abs();
        let dy = (b.y - a.y).abs();
        if dx > 1e-6 && dy > 1e-6 {
            return false;
        }
        min_x = min_x.min(a.x);
        max_x = max_x.max(a.x);
        min_y = min_y.min(a.y);
        max_y = max_y.max(a.y);
    }
    min_x <= bounds.0 && max_x >= bounds.2 && min_y <= bounds.1 && max_y >= bounds.3
}

/// Composite a solid color at full shape coverage (`cov = 255`) over `bounds`
/// masked directly by `clip_mask` and `smask` (avoids rasterizing full-clip rects).
#[allow(clippy::too_many_arguments)]
fn composite_solid_clipped(
    out: &mut Rgb,
    mut ga: Option<&mut [u8]>,
    w: usize,
    bounds: (usize, usize, usize, usize),
    clip_mask: Option<&[u8]>,
    smask: Option<&[u8]>,
    rgb: [u8; 3],
    alpha: f64,
    blend: u8,
) {
    let (x0, y0, x1, y1) = bounds;
    let sw = 3 * w;
    let separable = crate::gstate::blend_separable(blend);
    for y in y0..y1 {
        let b_page = y * w;
        let b_rgb = y * sw;
        let mut x = x0;
        if let Some(m) = clip_mask {
            while x + 8 <= x1 {
                let word = u64::from_ne_bytes(m[b_page + x..b_page + x + 8].try_into().unwrap());
                if word == 0 {
                    x += 8;
                    continue;
                }
                for k in 0..8 {
                    let xx = x + k;
                    let c0 = m[b_page + xx];
                    if c0 == 0 {
                        continue;
                    }
                    let c = match smask {
                        Some(sm) => ((c0 as u32 * sm[b_page + xx] as u32) / 255) as u8,
                        None => c0,
                    };
                    let ci = ((c as f64) * alpha).round().clamp(0.0, 255.0) as u32;
                    if ci == 0 {
                        continue;
                    }
                    composite_px(
                        &mut out.data,
                        b_rgb + xx * 3,
                        ga.as_deref_mut(),
                        b_page + xx,
                        rgb,
                        ci,
                        blend,
                        separable,
                    );
                }
                x += 8;
            }
        }
        while x < x1 {
            let c0 = match clip_mask {
                Some(m) => m[b_page + x],
                None => 255,
            };
            if c0 != 0 {
                let c = match smask {
                    Some(sm) => ((c0 as u32 * sm[b_page + x] as u32) / 255) as u8,
                    None => c0,
                };
                let ci = ((c as f64) * alpha).round().clamp(0.0, 255.0) as u32;
                if ci != 0 {
                    composite_px(
                        &mut out.data,
                        b_rgb + x * 3,
                        ga.as_deref_mut(),
                        b_page + x,
                        rgb,
                        ci,
                        blend,
                        separable,
                    );
                }
            }
            x += 1;
        }
    }
}

/// Composite bbox-local `cov` (`(x1-x0) * (y1-y0)`) directly over `out` (+ `ga`).
#[allow(clippy::too_many_arguments)]
fn composite_bbox(
    out: &mut Rgb,
    ga: Option<&mut [u8]>,
    w: usize,
    bounds: (usize, usize, usize, usize),
    cov: &[u8],
    clip_mask: Option<&[u8]>,
    smask: Option<&[u8]>,
    rgb: [u8; 3],
    alpha: f64,
    blend: u8,
) {
    let (x0, y0, x1, y1) = bounds;
    let bw = x1 - x0;
    let sw = 3 * w;
    let separable = crate::gstate::blend_separable(blend);
    if let Some(ga) = ga {
        row_bands2(
            &mut out.data,
            ga,
            y0,
            y1,
            sw,
            w,
            &(|row0, band, aband| {
                bbox_rows(
                    row0,
                    band,
                    Some(aband),
                    w,
                    x0,
                    x1,
                    y0,
                    bw,
                    cov,
                    clip_mask,
                    smask,
                    rgb,
                    alpha,
                    blend,
                    separable,
                )
            }),
        );
    } else {
        row_bands(
            &mut out.data,
            y0,
            y1,
            sw,
            &(|row0, band| {
                bbox_rows(
                    row0, band, None, w, x0, x1, y0, bw, cov, clip_mask, smask, rgb, alpha, blend,
                    separable,
                )
            }),
        );
    }
}

/// One band of `composite_bbox`: clip-AND + `/SMask` + `ca` + blend in one pass.
#[allow(clippy::too_many_arguments)]
fn bbox_rows(
    row0: usize,
    band: &mut [u8],
    mut ga: Option<&mut [u8]>,
    w: usize,
    x0: usize,
    x1: usize,
    by0: usize,
    bw: usize,
    cov: &[u8],
    mask: Option<&[u8]>,
    smask: Option<&[u8]>,
    rgb: [u8; 3],
    alpha: f64,
    blend: u8,
    separable: bool,
) {
    let sw = 3 * w;
    let rows = band.len() / sw;
    for r in 0..rows {
        let abs_y = row0 + r;
        let b_cov = (abs_y - by0) * bw;
        let b_page = abs_y * w;
        let b_rgb = r * sw;
        for x in x0..x1 {
            let raw = cov[b_cov + (x - x0)];
            if raw == 0 {
                continue;
            }
            let c0 = match mask {
                Some(m) => ((raw as u32 * m[b_page + x] as u32) / 255) as u8,
                None => raw,
            };
            let c = match smask {
                Some(sm) => ((c0 as u32 * sm[b_page + x] as u32) / 255) as u8,
                None => c0,
            };
            let ci = ((c as f64) * alpha).round().clamp(0.0, 255.0) as u32;
            if ci == 0 {
                continue;
            }
            composite_px(
                band,
                b_rgb + x * 3,
                ga.as_deref_mut(),
                r * w + x,
                rgb,
                ci,
                blend,
                separable,
            );
        }
    }
}

/// Liang-Barsky clip of device segment `(a, b)` against axis-aligned box;
/// returns parameter interval `(t0, t1)` in `[0, 1]` or `None`.
fn clip_segment_t(
    a: Point,
    b: Point,
    minx: f64,
    miny: f64,
    maxx: f64,
    maxy: f64,
) -> Option<(f64, f64)> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [
        (-dx, a.x - minx),
        (dx, maxx - a.x),
        (-dy, a.y - miny),
        (dy, maxy - a.y),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return None;
                }
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// High-dynamic-range linear inverse + translation `(e, f)` of a CTM,
/// normalized by max linear magnitude so CTMs up to `1e150` do not overflow
/// determinant computation.
struct InvCtmHi {
    scale: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    det: f64,
    e: f64,
    f: f64,
}

fn invert_ctm_hi(m: Ctm) -> Option<InvCtmHi> {
    let [a, b, c, d, e, f] = m.0;
    let s = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    let an = a / s;
    let bn = b / s;
    let cn = c / s;
    let dn = d / s;
    let det = an * dn - bn * cn;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    Some(InvCtmHi {
        scale: s,
        a: an,
        b: bn,
        c: cn,
        d: dn,
        det,
        e,
        f,
    })
}

#[inline]
fn inv_apply_precise(inv: &InvCtmHi, vx: f64, vy: f64) -> (f64, f64) {
    let dx = vx - inv.e;
    let dy = vy - inv.f;
    let ux = (inv.d * dx - inv.c * dy) / inv.det / inv.scale;
    let uy = (-inv.b * dx + inv.a * dy) / inv.det / inv.scale;
    (ux, uy)
}

fn inv_bbox(inv: &InvCtmHi, rx0: f64, ry0: f64, rx1: f64, ry1: f64) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (vx, vy) in [(rx0, ry0), (rx1, ry0), (rx0, ry1), (rx1, ry1)] {
        let (ux, uy) = inv_apply_precise(inv, vx, vy);
        min_x = min_x.min(ux);
        min_y = min_y.min(uy);
        max_x = max_x.max(ux);
        max_y = max_y.max(uy);
    }
    (min_x, min_y, max_x, max_y)
}

/// Sutherland-Hodgman polygon clip against axis-aligned box `[xmin..xmax, ymin..ymax]`.
fn clip_poly_rect(pts: &[Point], xmin: f64, ymin: f64, xmax: f64, ymax: f64) -> Vec<Point> {
    if pts.len() < 3 {
        return Vec::new();
    }
    let mut poly: Vec<Point> =
        if (pts[0].x - pts[pts.len() - 1].x).hypot(pts[0].y - pts[pts.len() - 1].y) < 1e-12 {
            pts[..pts.len() - 1].to_vec()
        } else {
            pts.to_vec()
        };
    let clip_edge = |poly: Vec<Point>, edge: usize| -> Vec<Point> {
        if poly.is_empty() {
            return poly;
        }
        let inside = |p: Point| -> bool {
            match edge {
                0 => p.x >= xmin,
                1 => p.x <= xmax,
                2 => p.y >= ymin,
                _ => p.y <= ymax,
            }
        };
        let intersect = |a: Point, b: Point| -> Point {
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            match edge {
                0 => {
                    let t = ((xmin - a.x) / dx).clamp(0.0, 1.0);
                    Point {
                        x: xmin,
                        y: a.y + t * dy,
                    }
                }
                1 => {
                    let t = ((xmax - a.x) / dx).clamp(0.0, 1.0);
                    Point {
                        x: xmax,
                        y: a.y + t * dy,
                    }
                }
                2 => {
                    let t = ((ymin - a.y) / dy).clamp(0.0, 1.0);
                    Point {
                        x: a.x + t * dx,
                        y: ymin,
                    }
                }
                _ => {
                    let t = ((ymax - a.y) / dy).clamp(0.0, 1.0);
                    Point {
                        x: a.x + t * dx,
                        y: ymax,
                    }
                }
            }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        let mut prev = *poly.last().unwrap();
        let mut prev_in = inside(prev);
        for &cur in &poly {
            let cur_in = inside(cur);
            if cur_in != prev_in {
                out.push(intersect(prev, cur));
            }
            if cur_in {
                out.push(cur);
            }
            prev = cur;
            prev_in = cur_in;
        }
        out
    };
    for e in 0..4 {
        poly = clip_edge(poly, e);
        if poly.is_empty() {
            return poly;
        }
    }
    if let Some(&f) = poly.first() {
        poly.push(f);
    }
    poly
}

/// Render one canonical period `[x0..x0+|XStep|, y0..y0+|YStep|]` of `pat`
/// into an isolated `(tw x th)` bitmap with premultiplied RGB and coverage alpha.
fn render_pattern_tile(
    pat: &Pattern,
    tw: u32,
    th: u32,
    image_path: Option<&PathBuf>,
) -> Result<TileBitmap> {
    let inner = pat.inner();
    let [bx0, by0, bx1, by1] = inner.bbox;
    let abs_xs = inner.xstep.abs();
    let abs_ys = inner.ystep.abs();
    let sx = tw as f64 / abs_xs;
    let sy = th as f64 / abs_ys;
    let tile_ctm = Ctm([sx, 0.0, 0.0, sy, -bx0 * sx, -by0 * sy]);
    let mut gs = GState {
        ctm: tile_ctm,
        ..GState::default()
    };
    if inner.paint_type == 2 {
        gs.fill = Color {
            cs: 1,
            v: [1.0, 1.0, 1.0, 0.0],
        };
        gs.stroke = Color {
            cs: 1,
            v: [1.0, 1.0, 1.0, 0.0],
        };
        gs.fill_cs = 1;
        gs.stroke_cs = 1;
    }
    let fonts = Arc::new(
        inner
            .fonts
            .iter()
            .map(|(n, f)| (n.clone(), Arc::new(f.clone())))
            .collect(),
    );
    let n = (tw as usize) * (th as usize);
    let mut rgb = Rgb::black(tw, th);
    let mut alpha = vec![0u8; n];
    let clip_bbox = if (bx1 - bx0) < abs_xs * 0.999 || (by1 - by0) < abs_ys * 0.999 {
        Some((0.0, 0.0, (bx1 - bx0) * sx, (by1 - by0) * sy))
    } else {
        None
    };
    let mut sub = Interp {
        width: tw,
        height: th,
        gs,
        base_ctm: tile_ctm,
        stack: Vec::new(),
        clip_mask: None,
        clip_bbox,
        clip_stack: Vec::new(),
        pending_fill: None,
        clip_aa_pixels: Vec::new(),
        clip_aa_valid: false,
        path: Vec::new(),
        subs: Vec::new(),
        pending_clip: None,
        scratch: RasterScratch::default(),
        form_cache: std::collections::HashMap::new(),
        form_cache_bytes: 0,
        shadings: inner.shadings.clone(),
        xobjects: Arc::new(inner.xobjects.clone()),
        images: Arc::new(inner.images.clone()),
        image_path: image_path.cloned(),
        gstates: inner.gstates.clone(),
        fonts,
        patterns: Arc::new(inner.patterns.clone()),
        oc_props: Arc::new(Vec::new()),
        mc_stack: Vec::new(),
        oc_hidden_depth: 0,
        xobj_depth: 0,
        err: None,
    };
    sub.run_into(&inner.content, &mut rgb, Some(&mut alpha))?;
    Ok(TileBitmap {
        w: tw,
        h: th,
        rgb: rgb.data,
        alpha,
    })
}

/// Bilinearly resample and composite a cached isolated Form XObject onto `out`
/// (+ `ga`) inside `form_clip_bbox`.
#[allow(clippy::too_many_arguments)]
fn composite_cached_form(
    out: &mut Rgb,
    mut ga: Option<&mut [u8]>,
    cf: &CachedForm,
    inv: Ctm,
    form_clip_bbox: (f64, f64, f64, f64),
    w: usize,
    sw: usize,
    clip_mask: Option<&[u8]>,
    smask: Option<&[u8]>,
    ca: f64,
    blend: u8,
    separable: bool,
) {
    let [ia, ib, ic, id, ie, iff] = inv.0;
    let [bx0, by0, bx1, by1] = cf.bbox;
    let sx = cf.w as f64 / (bx1 - bx0);
    let sy = cf.h as f64 / (by1 - by0);
    let x0 = (form_clip_bbox.0.floor().max(0.0) as usize).min(w);
    let y0 = (form_clip_bbox.1.floor().max(0.0) as usize).min(out.height as usize);
    let x1 = (form_clip_bbox.2.ceil().max(0.0) as usize).min(w);
    let y1 = (form_clip_bbox.3.ceil().max(0.0) as usize).min(out.height as usize);
    let cw = cf.w as isize;
    let ch = cf.h as isize;
    let cwu = cf.w as usize;
    let sample = |ix: isize, iy: isize| -> (f64, f64, f64, f64) {
        if ix < 0 || iy < 0 || ix >= cw || iy >= ch {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let idx = (iy as usize) * cwu + (ix as usize);
        (
            cf.rgb[idx * 3] as f64,
            cf.rgb[idx * 3 + 1] as f64,
            cf.rgb[idx * 3 + 2] as f64,
            cf.alpha[idx] as f64,
        )
    };
    for y in y0..y1 {
        let cy = y as f64 + 0.5;
        let row_p = y * w;
        let row_b = y * sw;
        for x in x0..x1 {
            let cx = x as f64 + 0.5;
            let u = ia * cx + ic * cy + ie;
            let v = ib * cx + id * cy + iff;
            let fx = (u - bx0) * sx - 0.5;
            let fy = (v - by0) * sy - 0.5;
            if fx < -1.0 || fy < -1.0 || fx > cw as f64 || fy > ch as f64 {
                continue;
            }
            let ix0 = fx.floor() as isize;
            let iy0 = fy.floor() as isize;
            let tx = fx - ix0 as f64;
            let ty = fy - iy0 as f64;
            let p00 = sample(ix0, iy0);
            let p10 = sample(ix0 + 1, iy0);
            let p01 = sample(ix0, iy0 + 1);
            let p11 = sample(ix0 + 1, iy0 + 1);
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let a = w00 * p00.3 + w10 * p10.3 + w01 * p01.3 + w11 * p11.3;
            if a <= 0.5 {
                continue;
            }
            let pidx = row_p + x;
            let mut cov = a;
            if let Some(m) = clip_mask {
                cov *= m[pidx] as f64 / 255.0;
            }
            if let Some(sm) = smask {
                cov *= sm[pidx] as f64 / 255.0;
            }
            cov *= ca;
            let ci = cov.round().clamp(0.0, 255.0) as u32;
            if ci == 0 {
                continue;
            }
            let r = w00 * p00.0 + w10 * p10.0 + w01 * p01.0 + w11 * p11.0;
            let g = w00 * p00.1 + w10 * p10.1 + w01 * p01.1 + w11 * p11.1;
            let b = w00 * p00.2 + w10 * p10.2 + w01 * p01.2 + w11 * p11.2;
            let src = [
                (r / a * 255.0).round().clamp(0.0, 255.0) as u8,
                (g / a * 255.0).round().clamp(0.0, 255.0) as u8,
                (b / a * 255.0).round().clamp(0.0, 255.0) as u8,
            ];
            composite_px(
                &mut out.data,
                row_b + x * 3,
                ga.as_deref_mut(),
                pidx,
                src,
                ci,
                blend,
                separable,
            );
        }
    }
}

/// One band of the isolated-group composite (`op_do`): the group buffer
/// (color premultiplied on black) + its accumulated alpha. Source coverage =
/// group alpha × `ca` × /SMask; source color unpremultiplied; composited
/// over the parent with the caller's blend mode. `ga` Some = the PARENT is
/// itself a group (ISO partial-backdrop formula + parent alpha update).
#[allow(clippy::too_many_arguments)]
fn group_rows(
    row0: usize,
    band: &mut [u8],
    mut ga: Option<&mut [u8]>,
    gbuf: &[u8],
    galpha: &[u8],
    w: usize,
    sw: usize,
    ca: f64,
    blend: u8,
    separable: bool,
    smask: Option<&[u8]>,
) {
    let rows = band.len() / sw;
    for r in 0..rows {
        let b_src = (row0 + r) * w;
        let b_rgb = r * sw;
        for x in 0..w {
            let ag = galpha[b_src + x] as u32;
            if ag == 0 {
                continue;
            }
            // Effective source coverage: group alpha × /SMask × `ca`.
            let mut ci = ag;
            if let Some(sm) = smask {
                ci = (ci * sm[b_src + x] as u32) / 255;
            }
            if ca < 1.0 {
                ci = ((ci as f64) * ca).round().clamp(0.0, 255.0) as u32;
            }
            if ci == 0 {
                continue;
            }
            // Unpremultiply the group color (stored premultiplied on black).
            let src = [
                ((gbuf[(b_src + x) * 3] as u32) * 255 / ag).min(255) as u8,
                ((gbuf[(b_src + x) * 3 + 1] as u32) * 255 / ag).min(255) as u8,
                ((gbuf[(b_src + x) * 3 + 2] as u32) * 255 / ag).min(255) as u8,
            ];
            composite_px(
                band,
                b_rgb + x * 3,
                ga.as_deref_mut(),
                r * w + x,
                src,
                ci,
                blend,
                separable,
            );
        }
    }
}

/// One band of `op_sh` type 1: evaluate the type-4 function per pixel
/// (SIMD lockstep when safe) and `composite_px` each hit. `ga` Some =
/// isolated-group band (alpha updated alongside the color).
#[allow(clippy::too_many_arguments)]
fn sh1_band(
    row0: usize,
    band: &mut [u8],
    mut ga: Option<&mut [u8]>,
    w: usize,
    sw: usize,
    x0: usize,
    x1: usize,
    inv: Ctm,
    func: &Func4,
    domain: &[f64],
    extend: [bool; 2],
    comps: usize,
    mask: Option<&[u8]>,
    smask: Option<&[u8]>,
    alpha: f64,
    blend: u8,
    separable: bool,
    aborted: &std::sync::atomic::AtomicBool,
) {
    use std::sync::atomic::Ordering;
    let [ia, ib, ic, id, ie, iff] = inv.0;
    let rows = band.len() / sw;
    if func.has_feistel() {
        const FC: usize = 512;
        let mut xs = vec![0.0f64; FC];
        let mut ys = vec![0.0f64; FC];
        let mut px_xs = vec![0usize; FC];
        let mut out_vals = vec![[0.0f64; 4]; FC];
        for r in 0..rows {
            if aborted.load(Ordering::Relaxed) {
                return;
            }
            let y = (row0 + r) as f64;
            let cy = y + 0.5;
            let b_rgb = r * sw;
            let mut x = x0;
            while x < x1 {
                let mut n = 0usize;
                while n < FC && x < x1 {
                    let cx = x as f64 + 0.5;
                    let sx = ia * cx + ic * cy + ie;
                    let sy = ib * cx + id * cy + iff;
                    if let Some((a, b)) = domain_fit(sx, sy, domain, extend) {
                        xs[n] = a;
                        ys[n] = b;
                        px_xs[n] = x;
                        n += 1;
                    }
                    x += 1;
                }
                if n == 0 {
                    continue;
                }
                if func
                    .eval_feistel_batch(&xs[..n], &ys[..n], comps, &mut out_vals[..n])
                    .is_err()
                {
                    aborted.store(true, Ordering::Relaxed);
                    return;
                }
                for i in 0..n {
                    let xx = px_xs[i];
                    let c = match mask {
                        Some(m) => m[(row0 + r) * w + xx],
                        None => 255,
                    };
                    let ci = shade_cov(c as u32, smask, (row0 + r) * w + xx, alpha);
                    if ci == 0 {
                        continue;
                    }
                    let rgb = Color {
                        cs: match comps {
                            1 => 0,
                            3 => 1,
                            _ => 2,
                        },
                        v: out_vals[i],
                    }
                    .rgb();
                    composite_px(
                        band,
                        b_rgb + xx * 3,
                        ga.as_deref_mut(),
                        r * w + xx,
                        rgb,
                        ci,
                        blend,
                        separable,
                    );
                }
            }
        }
        return;
    }
    if func.simd_safe() {
        // SIMD lockstep: four pixels through the static plan at once
        // (lane-wise IEEE-identical to the scalar path).
        let level = cached_level();
        fearless_simd::dispatch!(level, simd => {
            let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
            for r in 0..rows {
                if aborted.load(Ordering::Relaxed) {
                    return;
                }
                let y = (row0 + r) as f64;
                let b_rgb = r * sw;
                let mut x = x0;
                while x + 4 <= x1 {
                    let mut xs = [0.0f64; 4];
                    let mut ys = [0.0f64; 4];
                    let mut ok = [false; 4];
                    for k in 0..4 {
                        let cx = (x + k) as f64 + 0.5;
                        let cy = y + 0.5;
                        let sx = ia * cx + ic * cy + ie;
                        let sy = ib * cx + id * cy + iff;
                        if let Some((a, b)) = domain_fit(sx, sy, domain, extend) {
                            xs[k] = a;
                            ys[k] = b;
                            ok[k] = true;
                        }
                    }
                    // Skip the function plan entirely when no lane is inside
                    // the domain (boundary pixels).
                    if ok[0] || ok[1] || ok[2] || ok[3] {
                        let vx = f64x4::from_slice(simd, &xs);
                        let vy = f64x4::from_slice(simd, &ys);
                        match func.eval_simd(&vx, &vy, &mut st, comps) {
                            Ok(outv) => {
                                let c0 = outv[0].to_array();
                                let c1 = outv[1].to_array();
                                let c2 = outv[2].to_array();
                                let c3 = outv[3].to_array();
                                for k in 0..4 {
                                    if !ok[k] {
                                        continue;
                                    }
                                    let xx = x + k;
                                    let c = match mask {
                                        Some(m) => m[(row0 + r) * w + xx],
                                        None => 255,
                                    };
                                    let ci = shade_cov(c as u32, smask, (row0 + r) * w + xx, alpha);
                                    if ci == 0 {
                                        continue;
                                    }
                                    let rgb = Color {
                                        cs: match comps {
                                            1 => 0,
                                            3 => 1,
                                            _ => 2,
                                        },
                                        v: [c0[k], c1[k], c2[k], c3[k]],
                                    }
                                    .rgb();
                                    composite_px(
                                        band,
                                        b_rgb + xx * 3,
                                        ga.as_deref_mut(),
                                        r * w + xx,
                                        rgb,
                                        ci,
                                        blend,
                                        separable,
                                    );
                                }
                            }
                            Err(_) => {
                                aborted.store(true, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    x += 4;
                }
                // Remainder: scalar.
                let mut st_s = Vec::with_capacity(64);
                let mut obuf = Vec::with_capacity(comps);
                for xx in x..x1 {
                    let cx = xx as f64 + 0.5;
                    let cy = y + 0.5;
                    let sx = ia * cx + ic * cy + ie;
                    let sy = ib * cx + id * cy + iff;
                    let Some((sx, sy)) = domain_fit(sx, sy, domain, extend) else {
                        continue;
                    };
                    if func.eval_buf(&[sx, sy], comps, &mut st_s, &mut obuf).is_err() {
                        aborted.store(true, Ordering::Relaxed);
                        return;
                    }
                    let rgb = Color {
                        cs: match comps {
                            1 => 0,
                            3 => 1,
                            _ => 2,
                        },
                        v: [
                            *obuf.first().unwrap_or(&0.0),
                            *obuf.get(1).unwrap_or(&0.0),
                            *obuf.get(2).unwrap_or(&0.0),
                            *obuf.get(3).unwrap_or(&0.0),
                        ],
                    }
                    .rgb();
                    let c = match mask {
                        Some(m) => m[(row0 + r) * w + xx],
                        None => 255,
                    };
                    let ci = shade_cov(c as u32, smask, (row0 + r) * w + xx, alpha);
                    if ci == 0 {
                        continue;
                    }
                    composite_px(
                        band,
                        b_rgb + xx * 3,
                        ga.as_deref_mut(),
                        r * w + xx,
                        rgb,
                        ci,
                        blend,
                        separable,
                    );
                }
            }
        });
        return;
    }
    // Per-thread scratch: one allocation per band, none per pixel.
    let mut st = Vec::with_capacity(64);
    let mut obuf = Vec::with_capacity(comps);
    for r in 0..rows {
        if aborted.load(Ordering::Relaxed) {
            return;
        }
        let y = (row0 + r) as f64;
        let b_rgb = r * sw;
        for x in x0..x1 {
            let cx = x as f64 + 0.5;
            let cy = y + 0.5;
            let sx = ia * cx + ic * cy + ie;
            let sy = ib * cx + id * cy + iff;
            let Some((sx, sy)) = domain_fit(sx, sy, domain, extend) else {
                continue; // outside domain, extend off
            };
            if func.eval_buf(&[sx, sy], comps, &mut st, &mut obuf).is_err() {
                aborted.store(true, Ordering::Relaxed);
                return;
            }
            let rgb = Color {
                cs: match comps {
                    1 => 0,
                    3 => 1,
                    _ => 2,
                },
                v: [
                    *obuf.first().unwrap_or(&0.0),
                    *obuf.get(1).unwrap_or(&0.0),
                    *obuf.get(2).unwrap_or(&0.0),
                    *obuf.get(3).unwrap_or(&0.0),
                ],
            }
            .rgb();
            let c = match mask {
                Some(m) => m[(row0 + r) * w + x],
                None => 255,
            };
            let ci = shade_cov(c as u32, smask, (row0 + r) * w + x, alpha);
            if ci == 0 {
                continue;
            }
            composite_px(
                band,
                b_rgb + x * 3,
                ga.as_deref_mut(),
                r * w + x,
                rgb,
                ci,
                blend,
                separable,
            );
        }
    }
}

/// On-intervals of a dash pattern overlapping a path segment, as fractions
/// [fa, fb] of the segment length, in path order. `d0` is the segment's start
/// distance along the path, `len` its length, `dash` the alternating on/off
/// lengths (device space), `phase` the offset into the pattern. A point at
/// path-distance d is on iff (d + phase) mod period lands in an on-interval.
fn dash_on_fracts(d0: f64, len: f64, dash: &[f64], phase: f64) -> Vec<(f64, f64)> {
    if len <= 0.0 {
        return Vec::new();
    }
    let period: f64 = dash.iter().sum();
    if !period.is_finite() || period <= 0.0 {
        return vec![(0.0, 1.0)];
    }
    // On-intervals within one period, in pattern-distance [0, period).
    let mut on = Vec::new();
    let mut pos = 0.0f64;
    let mut i = 0;
    while i < dash.len() {
        let o = dash[i];
        if o > 0.0 {
            on.push((pos, pos + o));
        }
        pos += o;
        if i + 1 < dash.len() {
            pos += dash[i + 1];
        }
        i += 2;
    }
    if on.is_empty() {
        return Vec::new();
    }
    let u0 = d0 + phase;
    let u1 = d0 + len + phase;
    let mut out = Vec::new();
    let n0 = (u0 / period).floor() as i64;
    let n1 = (u1 / period).ceil() as i64;
    // Safety bound: a pathological pattern (tiny period, huge span) must not
    // spin forever; normal coarse dashes are far below this.
    let limit = ((n1 - n0).max(0) as usize).saturating_mul(on.len()) + 8;
    let mut guard = 0usize;
    for n in n0..=n1 {
        if guard > limit {
            break;
        }
        let base = n as f64 * period;
        for &(s, e) in &on {
            guard += 1;
            let a = (base + s).max(u0);
            let b = (base + e).min(u1);
            if b > a {
                let fa = ((a - phase - d0) / len).clamp(0.0, 1.0);
                let fb = ((b - phase - d0) / len).clamp(0.0, 1.0);
                if fb > fa {
                    out.push((fa, fb));
                }
            }
        }
    }
    out
}

/// Inverse of a 2x3 CTM (None when singular).
fn invert_ctm(m: Ctm) -> Option<Ctm> {
    let [a, b, c, d, e, f] = m.0;
    let det = a * d - b * c;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    Some(Ctm([
        d / det,
        -b / det,
        -c / det,
        a / det,
        (c * f - d * e) / det,
        (b * e - a * f) / det,
    ]))
}

/// Effective coverage for a shading pixel: clip coverage × `/SMask`
/// luminosity × `ca`. Shadings composite like any other paint (ISO
/// 32000-1 §8.6.4/§8.7.1): `ca`, `BM` and `/SMask` all apply to `sh`.
#[inline]
fn shade_cov(c0: u32, smask: Option<&[u8]>, idx: usize, alpha: f64) -> u32 {
    let mut c = c0;
    if let Some(sm) = smask {
        c = (c * sm[idx] as u32) / 255;
    }
    if alpha < 1.0 {
        c = ((c as f64) * alpha).round().clamp(0.0, 255.0) as u32;
    }
    c
}

/// One composite step: `src` (0..255 per channel) at effective coverage
/// `ci` (0..255) over the pixel at color offset `base` in `band`. `ga` is
/// the group-alpha band when painting into an isolated group (page canvas:
/// `None`, backdrop opaque); `idx` is the BAND-RELATIVE pixel index (the
/// alpha band arrives banded from `row_bands2`).
/// ISO 32000-1 §11.3.6, in the three backdrop regimes:
/// - opaque (page canvas, or group alpha 255): the fast formula
///   `(dst·iv + b·ci + 127)/255` — byte-identical to the pre-group engine;
/// - transparent (group alpha 0): every blend mode yields the source;
/// - partial: the full straight-alpha formula over the premultiplied-on-
///   black stored color (`iso_composite_px`).
///
/// The alpha channel itself is always plain source-over on `ci` (it does
/// not depend on the color blend formula).
#[inline]
#[allow(clippy::too_many_arguments)]
fn composite_px(
    band: &mut [u8],
    base: usize,
    ga: Option<&mut [u8]>,
    idx: usize,
    src: [u8; 3],
    ci: u32,
    blend: u8,
    separable: bool,
) {
    let ad = ga.as_ref().map_or(255, |g| g[idx] as u32);
    if let Some(g) = ga {
        g[idx] = (ci + (ad * (255 - ci) + 127) / 255).min(255) as u8;
    }
    if ci == 0 {
        return;
    }
    if ad == 0 {
        // Transparent backdrop: blending with transparency yields the
        // source — stored PREMULTIPLIED (the group buffer convention: the
        // group composite unpremultiplies by the alpha channel).
        for ch in 0..3 {
            band[base + ch] = (((src[ch] as u32) * ci + 127) / 255) as u8;
        }
        return;
    }
    let dst = [
        band[base] as u32,
        band[base + 1] as u32,
        band[base + 2] as u32,
    ];
    if ad == 255 {
        // Opaque backdrop: the pre-group formula.
        let iv = 255 - ci;
        let nonsep = if separable {
            None
        } else {
            Some(blend_nonsep(
                blend,
                [
                    dst[0] as f64 / 255.0,
                    dst[1] as f64 / 255.0,
                    dst[2] as f64 / 255.0,
                ],
                [
                    src[0] as f64 / 255.0,
                    src[1] as f64 / 255.0,
                    src[2] as f64 / 255.0,
                ],
            ))
        };
        for ch in 0..3 {
            let b = match nonsep {
                Some(nr) => (nr[ch].clamp(0.0, 1.0) * 255.0).round() as u32,
                None => blend_channel(blend, dst[ch], src[ch] as u32),
            };
            band[base + ch] = ((dst[ch] * iv + b * ci + 127) / 255) as u8;
        }
    } else {
        let out = iso_composite_px(dst, src, ci, ad, blend, separable);
        band[base] = out[0];
        band[base + 1] = out[1];
        band[base + 2] = out[2];
    }
}

/// Full ISO 32000-1 §11.3.6 composite of `src` (coverage `ci`) over a group
/// pixel with backdrop alpha `ad` (0 < ad < 255) and stored color `dst`
/// (premultiplied on black). Unpremultiplies the backdrop, applies the
/// blend, and stores the result premultiplied. Only called for partial
/// backdrops; the exact formula the arena reference model uses.
#[inline]
fn iso_composite_px(
    dst: [u32; 3],
    src: [u8; 3],
    ci: u32,
    ad: u32,
    blend: u8,
    separable: bool,
) -> [u8; 3] {
    let adf = ad as f64 / 255.0;
    let cif = ci as f64 / 255.0;
    let ar = adf + cif - adf * cif; // resulting alpha (0..1)
    let t = cif / ar; // source weight in the ISO formula
                      // Backdrop unpremultiplied (stored = C·α): Cb = dst / ad, in 0..1.
    let cb = [
        dst[0] as f64 / ad as f64,
        dst[1] as f64 / ad as f64,
        dst[2] as f64 / ad as f64,
    ];
    let cs = [
        src[0] as f64 / 255.0,
        src[1] as f64 / 255.0,
        src[2] as f64 / 255.0,
    ];
    let b = if separable {
        [
            blend_channel(
                blend,
                (cb[0] * 255.0).round() as u32,
                (cs[0] * 255.0).round() as u32,
            ) as f64
                / 255.0,
            blend_channel(
                blend,
                (cb[1] * 255.0).round() as u32,
                (cs[1] * 255.0).round() as u32,
            ) as f64
                / 255.0,
            blend_channel(
                blend,
                (cb[2] * 255.0).round() as u32,
                (cs[2] * 255.0).round() as u32,
            ) as f64
                / 255.0,
        ]
    } else {
        blend_nonsep(blend, cb, cs)
    };
    // Co = (1-t)·Cb + t·((1-αd)·Cs + αd·B(Cb,Cs)); store premultiplied.
    let mut out = [0u8; 3];
    for ch in 0..3 {
        let co = (1.0 - t) * cb[ch] + t * ((1.0 - adf) * cs[ch] + adf * b[ch]);
        out[ch] = (co * ar * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Transform all 4 corners of a shading or form `/BBox` by `m` and clamp to page bounds.
fn mapped_bbox(m: Ctm, b: [f64; 4], width: u32, height: u32) -> (f64, f64, f64, f64) {
    let [x0, y0, x1, y1] = b;
    let corners = [
        m.apply(x0, y0),
        m.apply(x1, y0),
        m.apply(x0, y1),
        m.apply(x1, y1),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in corners {
        if !p.x.is_finite() || !p.y.is_finite() {
            return (0.0, 0.0, 0.0, 0.0);
        }
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    (
        min_x.floor().max(0.0),
        min_y.floor().max(0.0),
        max_x.ceil().min(width as f64),
        max_y.ceil().min(height as f64),
    )
}

/// Separable blend function B(Cb, Cs) for a blend-mode id, returned in 0..255.
/// `cb` is the backdrop, `cs` the source; Normal returns the source unchanged.
/// The non-separable modes (and SoftLight) never reach here — `op_gs` rejects
/// them — so this stays a simple per-channel table.
fn blend_channel(mode: u8, cb: u32, cs: u32) -> u32 {
    use crate::gstate::*;
    if mode == BM_NORMAL {
        return cs;
    }
    let cb = cb as f64 / 255.0;
    let cs = cs as f64 / 255.0;
    // HardLight helper: decides on `a`, blends `a` over `b`.
    let hl = |a: f64, b: f64| {
        if a <= 0.5 {
            2.0 * a * b
        } else {
            1.0 - 2.0 * (1.0 - a) * (1.0 - b)
        }
    };
    let r = match mode {
        BM_MULTIPLY => cb * cs,
        BM_SCREEN => cb + cs - cb * cs,
        BM_OVERLAY => hl(cb, cs), // Overlay(Cb,Cs) = HardLight(Cs,Cb) where hl(a,b) decides on a
        BM_DARKEN => cb.min(cs),
        BM_LIGHTEN => cb.max(cs),
        BM_COLOR_DODGE => {
            if cs >= 1.0 {
                if cb > 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BM_COLOR_BURN => {
            if cs <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs).min(1.0)
            }
        }
        BM_HARD_LIGHT => hl(cs, cb), // HardLight(Cb,Cs) = HL(Cs,Cb)
        BM_DIFFERENCE => (cb - cs).abs(),
        BM_EXCLUSION => cb + cs - 2.0 * cb * cs,
        _ => cs,
    };
    (r.clamp(0.0, 1.0) * 255.0).round() as u32
}

/// Luminance of an RGB color (components in 0..1), spec weights 0.30/0.59/0.11.
fn lum_rgb(c: [f64; 3]) -> f64 {
    0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

/// Rescale a color back into the [0,1] gamut at constant luminance (spec
/// ClipColor): below-black components are pushed up, above-white pushed down.
fn clip_color(c: [f64; 3]) -> [f64; 3] {
    let l = lum_rgb(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    let mut out = c;
    if n < 0.0 {
        for v in out.iter_mut() {
            *v = l + (*v - l) * l / (l - n);
        }
    }
    if x > 1.0 {
        for v in out.iter_mut() {
            *v = l + (*v - l) * (1.0 - l) / (x - l);
        }
    }
    out
}

/// SetLum(C, l): shift every channel by (l - Lum(C)) so luminance becomes l,
/// then clip into gamut.
fn set_lum(c: [f64; 3], l: f64) -> [f64; 3] {
    let d = l - lum_rgb(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

/// Sat(C): the channel spread max-min (a 0..1 saturation measure).
fn sat(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// SetSat(C, s): pin the min channel to 0 and scale the spread to s, keeping
/// the hue (relative differences). A gray input has no hue: returns black.
fn set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    let mn = c[0].min(c[1]).min(c[2]);
    let spread = c[0].max(c[1]).max(c[2]) - mn;
    if spread <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let k = s / spread;
    [(c[0] - mn) * k, (c[1] - mn) * k, (c[2] - mn) * k]
}

/// Non-separable blend B(Cb, Cs) for Hue / Saturation / Color / Luminosity,
/// computed on the whole color (components in 0..1), returned in 0..1.
fn blend_nonsep(mode: u8, cb: [f64; 3], cs: [f64; 3]) -> [f64; 3] {
    use crate::gstate::*;
    match mode {
        BM_HUE => set_lum(set_sat(cs, sat(cb)), lum_rgb(cb)),
        BM_SATURATION => set_lum(set_sat(cb, sat(cs)), lum_rgb(cb)),
        BM_COLOR => set_lum(cs, lum_rgb(cb)),
        BM_LUMINOSITY => set_lum(cb, lum_rgb(cs)),
        _ => cs,
    }
}

/// Domain check for shading inputs: outside the domain → skip (extend off)
/// or reflect back in (extend on).
fn domain_fit(sx: f64, sy: f64, domain: &[f64], extend: [bool; 2]) -> Option<(f64, f64)> {
    if domain.len() < 4 {
        return Some((sx, sy));
    }
    let fit = |v: f64, lo: f64, hi: f64, ext: bool| -> Option<f64> {
        if v >= lo && v <= hi {
            return Some(v);
        }
        if !ext {
            return None;
        }
        let span = hi - lo;
        if span <= 0.0 {
            return Some(lo);
        }
        let t = if v < lo { 2.0 * lo - v } else { 2.0 * hi - v };
        Some(t.clamp(lo, hi))
    };
    Some((
        fit(sx, domain[0], domain[1], extend[0])?,
        fit(sy, domain[2], domain[3], extend[1])?,
    ))
}

fn flat_enough(a: Point, b: Point, c: Point, d: Point, tol: f64) -> bool {
    // Both control points within `tol` of the chord a-d.
    let dx = d.x - a.x;
    let dy = d.y - a.y;
    let len2 = dx * dx + dy * dy;
    if len2 < f64::MIN_POSITIVE {
        return true;
    }
    for p in [b, c] {
        let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
        let px = a.x + t * dx;
        let py = a.y + t * dy;
        let ex = p.x - px;
        let ey = p.y - py;
        if ex * ex + ey * ey > tol * tol {
            return false;
        }
    }
    true
}

fn subdivide(a: Point, b: Point, c: Point, d: Point) -> (Point, Point, Point, Point, Point) {
    let ab = Point {
        x: (a.x + b.x) / 2.0,
        y: (a.y + b.y) / 2.0,
    };
    let bc = Point {
        x: (b.x + c.x) / 2.0,
        y: (b.y + c.y) / 2.0,
    };
    let cd = Point {
        x: (c.x + d.x) / 2.0,
        y: (c.y + d.y) / 2.0,
    };
    let abc = Point {
        x: (ab.x + bc.x) / 2.0,
        y: (ab.y + bc.y) / 2.0,
    };
    let bcd = Point {
        x: (bc.x + cd.x) / 2.0,
        y: (bc.y + cd.y) / 2.0,
    };
    let m = Point {
        x: (abc.x + bcd.x) / 2.0,
        y: (abc.y + bcd.y) / 2.0,
    };
    (ab, abc, bcd, cd, m)
}

fn subpath_bbox(subs: &[SubPath]) -> Option<(f64, f64, f64, f64)> {
    let mut bbox: Option<(f64, f64, f64, f64)> = None;
    for s in subs {
        for p in &s.pts {
            // Guard: NaN/Inf coordinates must not poison the bbox (a single
            // non-finite point is skipped; the rest still bound the path).
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            bbox = Some(match bbox {
                None => (p.x, p.y, p.x, p.y),
                Some((x0, y0, x1, y1)) => (x0.min(p.x), y0.min(p.y), x1.max(p.x), y1.max(p.y)),
            });
        }
    }
    bbox
}

/// Zero everything outside `region` in `acc` (row by row).
fn zero_outside(acc: &mut [u8], w: u32, h: u32, region: (f64, f64, f64, f64)) {
    let (rx0, ry0, rx1, ry1) = region;
    let x0 = rx0 as usize;
    let y0 = ry0 as usize;
    let x1 = (rx1 as usize).min(w as usize);
    let y1 = (ry1 as usize).min(h as usize);
    for y in 0..h as usize {
        let base = y * w as usize;
        let row = &mut acc[base..base + w as usize];
        if y < y0 || y >= y1 {
            row.fill(0);
        } else {
            row[..x0].fill(0);
            row[x1..].fill(0);
        }
    }
}

/// Zero the pixels of `acc` inside `old` but outside `new` (region shrink).
fn zero_between(
    acc: &mut [u8],
    w: u32,
    old: (f64, f64, f64, f64),
    new: (f64, f64, f64, f64),
    pending: &mut Option<ClipPendingFill<'_>>,
) {
    let (ox0, oy0, ox1, oy1) = old;
    let (nx0, ny0, nx1, ny1) = new;
    let h = acc.len() / w as usize;
    let ox0 = ox0 as usize;
    let oy0 = oy0 as usize;
    let ox1 = (ox1 as usize).min(w as usize);
    let oy1 = (oy1 as usize).min(h);
    for y in oy0..oy1 {
        let base = y * w as usize;
        let row = &mut acc[base..base + w as usize];
        if (y as f64) < ny0 || (y as f64) >= ny1 {
            zero_clip_slice(row, base, ox0, ox1, pending);
        } else {
            let a = (nx0 as usize).clamp(ox0, ox1);
            let b = (nx1 as usize).clamp(ox0, ox1);
            if a > ox0 {
                zero_clip_slice(row, base, ox0, a, pending);
            }
            if b < ox1 {
                zero_clip_slice(row, base, b, ox1, pending);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(content: &str, w: u32, h: u32) -> Rgb {
        Interp::new(w, h).run(content.as_bytes()).expect("run")
    }

    #[test]
    fn dash_on_fracts_splits_pattern() {
        // [3 on, 2 off] period 5, phase 0: on at [0,3) and [5,8) within a
        // 10-long segment -> fracts [0,0.3] and [0.5,0.8].
        let r = dash_on_fracts(0.0, 10.0, &[3.0, 2.0], 0.0);
        assert_eq!(r.len(), 2);
        assert!((r[0].0 - 0.0).abs() < 1e-9 && (r[0].1 - 0.3).abs() < 1e-9);
        assert!((r[1].0 - 0.5).abs() < 1e-9 && (r[1].1 - 0.8).abs() < 1e-9);
        // Phase 3 shifts the pattern: the segment now catches the [5,8) on of
        // the next cycle -> d [2,5) -> fracts [0.4,1.0].
        let r2 = dash_on_fracts(0.0, 5.0, &[3.0, 2.0], 3.0);
        assert_eq!(r2.len(), 1);
        assert!((r2[0].0 - 0.4).abs() < 1e-9 && (r2[0].1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn coarse_dash_reduces_coverage() {
        let solid = run("0 G 1 w 0 10 m 40 10 l S", 44, 20);
        let dashed = run("0 G 1 w [4 4] 0 d 0 10 m 40 10 l S", 44, 20);
        let count = |img: &Rgb| img.data.iter().filter(|&&b| b < 100).count();
        let (s, d) = (count(&solid), count(&dashed));
        assert!(s > 0 && d > 0 && d < s, "solid={s} dashed={d}");
    }

    #[test]
    fn fill_rect_rgb() {
        let img = run("1 0 0 rg 0 0 10 10 re f", 20, 20);
        assert_eq!(img.pixel(5, 5), [255, 0, 0]);
        assert_eq!(img.pixel(15, 15), [255, 255, 255]);
    }

    #[test]
    fn gray_fill() {
        let img = run("0.5 g 0 0 10 10 re f", 20, 20);
        assert_eq!(img.pixel(5, 5), [128, 128, 128]);
    }

    #[test]
    fn ctm_translate_shifts() {
        let img = run("1 0 0 1 10 10 cm 0 0 5 5 re f", 20, 20);
        assert_eq!(img.pixel(12, 12), [0, 0, 0]); // inside shifted rect
        assert_eq!(img.pixel(2, 2), [255, 255, 255]); // original spot empty
    }

    #[test]
    fn clip_restricts_painting() {
        let img = run("0 0 5 5 re W n 0 0 20 20 re f", 20, 20);
        assert_eq!(img.pixel(2, 2), [0, 0, 0]); // inside clip
        assert_eq!(img.pixel(7, 7), [255, 255, 255]); // outside clip
    }

    #[test]
    fn stacked_clips_intersect() {
        // cebolla shape: W without Q accumulates — the clip is the
        // intersection of all paths (x∈[0,10) ∩ x∈[5,15) = x∈[5,10)).
        let img = run("0 0 10 20 re W n 5 0 10 20 re W n 0 0 20 20 re f", 20, 20);
        assert_eq!(img.pixel(2, 2), [255, 255, 255]); // in first clip only
        assert_eq!(img.pixel(7, 2), [0, 0, 0]); // in the intersection
        assert_eq!(img.pixel(12, 2), [255, 255, 255]); // in second clip only
    }

    #[test]
    fn q_q_restores_clip() {
        // Q restores the clip state saved by q: the inner clip disappears.
        let img = run("0 0 20 20 re W n q 0 0 5 5 re W n Q 0 0 20 20 re f", 20, 20);
        assert_eq!(img.pixel(12, 12), [0, 0, 0]); // would be white under the inner clip
        assert_eq!(img.pixel(2, 2), [0, 0, 0]);
    }

    #[test]
    fn q_q_restores_state() {
        let img = run("q 1 0 0 1 10 0 cm Q 0 0 5 5 re f", 20, 20);
        assert_eq!(img.pixel(2, 2), [0, 0, 0]); // translation undone
        assert_eq!(img.pixel(12, 2), [255, 255, 255]);
    }

    #[test]
    fn malformed_content_is_tolerated() {
        // `@ # $ &` are not valid tokens; the parser must skip them and keep
        // painting. (`%` starts a PDF comment — correctly not used here.)
        let img = run("1 0 0 rg re f @ # $ & 0 0 5 5 re f", 20, 20);
        assert_eq!(img.pixel(2, 2), [255, 0, 0]);
    }

    #[test]
    fn subpixel_dash_renders_duty_tone() {
        // Pattern period 0.001 user units << 1 px: the stroke band comes out
        // at the duty tone (0.0006/0.001 = 0.6 red over white), not solid.
        // Line y=5.5, width 1 → band [5, 6) fills row 5 exactly.
        let img = run(
            "1 0 0 RG [0.0006 0.0004] 0 d 1 w 0 5.5 m 20 5.5 l S",
            20,
            10,
        );
        let [r, g, b] = img.pixel(10, 5);
        assert!(r > 240, "red channel stays high, got {r}");
        assert!((95..115).contains(&g), "green ≈ 255*0.4, got {g}");
        assert!((95..115).contains(&b), "blue ≈ 255*0.4, got {b}");
    }

    #[test]
    fn banded_clip_fill() {
        // A 1200-row page forces the parallel composite/clip path. The fill
        // covers y∈[0,20): row 600 sits inside the clip but outside the fill.
        let img = run("0 0 8 1200 re W n 0 0 20 20 re f", 20, 1200);
        assert_eq!(img.pixel(2, 10), [0, 0, 0]); // inside clip + fill
        assert_eq!(img.pixel(12, 10), [255, 255, 255]); // outside the clip
        assert_eq!(img.pixel(2, 600), [255, 255, 255]); // inside clip, no fill
    }

    #[test]
    fn banded_dash_duty_is_rowwise() {
        // Full-page duty over 1200 rows: the line keeps its tone, rows it
        // never touch stay white (0 × duty = 0).
        let img = run(
            "1 0 0 RG [0.0006 0.0004] 0 d 1 w 0 5.5 m 20 5.5 l S",
            20,
            1200,
        );
        let [r, g, b] = img.pixel(10, 5);
        assert!(r > 240, "red stays high, got {r}");
        assert!((95..115).contains(&g), "green ≈ 255*0.4, got {g}");
        assert!((95..115).contains(&b), "blue ≈ 255*0.4, got {b}");
        assert_eq!(img.pixel(10, 600), [255, 255, 255]);
    }

    #[test]
    fn identity_ctm_scale_is_one() {
        // Regression: the /4.0 variant estimated 0.707 for identity, drawing
        // strokes √2 thinner than their line width.
        assert!((Ctm::ID.scale() - 1.0).abs() < 1e-12);
        let s = Ctm([2.0, 0.0, 0.0, 3.0, 0.0, 0.0]).scale();
        assert!((s - 6.5f64.sqrt()).abs() < 1e-12); // sqrt((4+9)/2)
    }

    #[test]
    fn coarse_dash_renders_gaps() {
        // Period 4 px >= 1 px: the stroke is split into the pattern's
        // on-intervals. Dash [2 2]: on at path-distance [0,2), [4,6), ...;
        // off at [2,4), ... The line runs y=5.5, x 0..20, width 1, and pixel
        // centres land at half-integers.
        let img = run("1 0 0 RG [2 2] 0 d 1 w 0 5.5 m 20 5.5 l S", 20, 10);
        assert_eq!(img.pixel(1, 5), [255, 0, 0]); // x=1.5 inside on [0,2)
        assert_eq!(img.pixel(3, 5), [255, 255, 255]); // x=3.5 inside off [2,4)
    }

    fn sh_test_shading(prog: &str, domain: &[f64], extend: [bool; 2]) -> crate::shade::Shading {
        crate::shade::Shading {
            name: b"Sh".to_vec(),
            stype: 1,
            comps: 3,
            domain: domain.to_vec(),
            coords: Vec::new(),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: None,
            extend,
            mesh: None,
            func: Some(crate::shade::ShadeFunc::Ps(
                crate::raster::func::Func4::new(prog.as_bytes(), domain).expect("compile"),
            )),
        }
    }

    /// Type 2 (axial) test shading: a linear red->`c1` gradient along the
    /// given axis (`/Coords`), exponential function with N = 1.
    fn sh_test_axial(c1: [f64; 3], coords: [f64; 4], extend: [bool; 2]) -> crate::shade::Shading {
        crate::shade::Shading {
            name: b"Sh".to_vec(),
            stype: 2,
            comps: 3,
            domain: Vec::new(),
            coords: coords.to_vec(),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: None,
            extend,
            mesh: None,
            func: Some(crate::shade::ShadeFunc::Exponential(crate::shade::Func2 {
                domain: [0.0, 1.0],
                c0: vec![1.0, 0.0, 0.0],
                c1: c1.to_vec(),
                n: 1.0,
            })),
        }
    }

    #[test]
    fn sh_paints_type1_shading() {
        // Constant green over the domain; outside stays white (extend off).
        let sh = sh_test_shading("pop pop 0 1 0", &[0.0, 10.0, 0.0, 10.0], [false, false]);
        let img = Interp::with_shadings(20, 20, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(5, 5), [0, 255, 0]);
        assert_eq!(img.pixel(15, 5), [255, 255, 255]);
    }

    #[test]
    fn sh_mesh_uniform_lattice_paints() {
        // A 2x2 lattice covering (0,0)-(10,10), all red: the interior is fully
        // covered (red), the exterior stays white. Validates the type-5
        // dispatch + coverage-accumulation rasteriser end to end.
        let sh = crate::shade::Shading {
            name: b"Sh".to_vec(),
            stype: 5,
            comps: 3,
            domain: Vec::new(),
            coords: Vec::new(),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: None,
            extend: [false, false],
            func: None,
            mesh: Some(Arc::new(crate::shade::MeshData {
                verts_per_row: 2,
                coords: vec![(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)],
                colors: vec![[255, 0, 0]; 4],
            })),
        };
        let img = Interp::with_shadings(20, 20, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(5, 5), [255, 0, 0]);
        assert_eq!(img.pixel(15, 15), [255, 255, 255]);
    }

    #[test]
    fn gs_fill_alpha_blends_over_white() {
        // `ca 0.5` fill: black at half alpha over white lands near mid-gray.
        let g = crate::gstate::ExtGState {
            name: b"A".to_vec(),
            fill_alpha: 0.5,
            fill_alpha_set: true,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::new(20, 20)
            .with_gstates(vec![g])
            .run(b"/A gs 0 0 10 10 re f")
            .expect("run");
        let p = img.pixel(5, 5);
        assert!((p[0] as i32 - 127).abs() <= 1, "got {p:?}");
    }

    #[test]
    fn gs_multiply_blend_darkens_backdrop() {
        // Light-gray backdrop, then a mid-gray square with /BM /Multiply: the
        // per-channel product replaces the source (0.7 x 0.5 -> ~0.35).
        let g = crate::gstate::ExtGState {
            name: b"M".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_MULTIPLY,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::new(64, 64)
            .with_gstates(vec![g])
            .run(b"0.7 g 0 0 64 64 re f /M gs 0.5 g 20 20 24 24 re f")
            .expect("run");
        let p = img.pixel(32, 32);
        assert!((p[0] as i32 - 89).abs() <= 2, "multiply blend got {p:?}");
    }

    #[test]
    fn gs_luminosity_blend_takes_source_lightness() {
        // /BM /Luminosity keeps the backdrop's hue+saturation but takes the
        // source's luminance: a black source over gray drives it to black.
        let g = crate::gstate::ExtGState {
            name: b"L".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_LUMINOSITY,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::new(64, 64)
            .with_gstates(vec![g])
            .run(b"0.5 g 0 0 64 64 re f /L gs 0 g 20 20 24 24 re f")
            .expect("run");
        let p = img.pixel(32, 32);
        assert_eq!(p, [0, 0, 0], "luminosity blend got {p:?}");
    }

    #[test]
    fn gs_smask_limits_coverage_to_mask_luminance() {
        // Luminosity masks start with a black (transparent) backdrop per ISO
        // 32000-1 §11.6.5.2. Paint black over x∈[0,10) and white over x∈[10,20).
        let form = crate::xobject::XObject {
            obj_num: 0,
            name: Vec::new(),
            content: b"0 g 0 0 10 20 re f 1 g 10 0 10 20 re f".to_vec(),
            bbox: [0.0, 0.0, 20.0, 20.0],
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            isolated: false,
            xobjects: Vec::new(),
            gstates: Vec::new(),
            shadings: Vec::new(),
            images: Vec::new(),
            fonts: Vec::new(),
            patterns: Vec::new(),
        };
        let g = crate::gstate::ExtGState {
            name: b"M".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: Some(crate::gstate::SoftMask {
                g: 0,
                s: 0,
                form: Some(form),
            }),
            clear_smask: false,
        };
        let img = Interp::new(20, 20)
            .with_gstates(vec![g])
            .run(b"/M gs 0 0 20 20 re f")
            .expect("run");
        assert_eq!(
            img.pixel(5, 5),
            [255, 255, 255],
            "transparent mask: vanishes"
        );
        assert_eq!(img.pixel(15, 5), [0, 0, 0], "opaque mask: black survives");
    }

    #[test]
    fn sh_type1_respects_fill_alpha() {
        // `ca 0.5` under a type-1 shading: green at half alpha over white
        // lands at R/B ~127, G saturates (source is pure green).
        let sh = sh_test_shading("pop pop 0 1 0", &[0.0, 20.0, 0.0, 20.0], [false, false]);
        let g = crate::gstate::ExtGState {
            name: b"A".to_vec(),
            fill_alpha: 0.5,
            fill_alpha_set: true,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::with_shadings(20, 20, &[sh])
            .with_gstates(vec![g])
            .run(b"/A gs /Sh sh")
            .expect("run");
        let p = img.pixel(5, 5);
        assert!((p[0] as i32 - 127).abs() <= 1, "got {p:?}");
        assert_eq!(p[1], 255);
        assert!((p[2] as i32 - 127).abs() <= 1, "got {p:?}");
    }

    #[test]
    fn sh_type1_respects_blend_mode() {
        // /BM /Screen under a type-1 shading: mid-gray source over a
        // mid-gray backdrop lifts each channel to ~192 (Normal would
        // leave it at 128).
        let sh = sh_test_shading(
            "pop pop 0.5 0.5 0.5",
            &[0.0, 20.0, 0.0, 20.0],
            [false, false],
        );
        let g = crate::gstate::ExtGState {
            name: b"S".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_SCREEN,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::with_shadings(20, 20, &[sh])
            .with_gstates(vec![g])
            .run(b"0.5 g 0 0 20 20 re f /S gs /Sh sh")
            .expect("run");
        let p = img.pixel(5, 5);
        for (ch, v) in p.iter().enumerate() {
            assert!((*v as i32 - 192).abs() <= 2, "channel {ch} got {p:?}");
        }
    }

    #[test]
    fn sh_mesh_respects_fill_alpha() {
        // The same 2x2 red lattice as sh_mesh_uniform_lattice_paints under
        // `ca 0.5`: the interior composites at half coverage (G/B ~128).
        let sh = crate::shade::Shading {
            name: b"Sh".to_vec(),
            stype: 5,
            comps: 3,
            domain: Vec::new(),
            coords: Vec::new(),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: None,
            extend: [false, false],
            func: None,
            mesh: Some(Arc::new(crate::shade::MeshData {
                verts_per_row: 2,
                coords: vec![(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)],
                colors: vec![[255, 0, 0]; 4],
            })),
        };
        let g = crate::gstate::ExtGState {
            name: b"A".to_vec(),
            fill_alpha: 0.5,
            fill_alpha_set: true,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::with_shadings(20, 20, &[sh])
            .with_gstates(vec![g])
            .run(b"/A gs /Sh sh")
            .expect("run");
        let p = img.pixel(5, 5);
        assert_eq!(p[0], 255);
        assert!((p[1] as i32 - 128).abs() <= 2, "got {p:?}");
        assert!((p[2] as i32 - 128).abs() <= 2, "got {p:?}");
        assert_eq!(img.pixel(15, 15), [255, 255, 255]);
    }

    #[test]
    fn sh_mesh_respects_smask() {
        // A full-page red mesh under a luminosity mask (black backdrop, black
        // over x∈[0,10) and white over x∈[10,20)).
        let form = crate::xobject::XObject {
            obj_num: 0,
            name: Vec::new(),
            content: b"0 g 0 0 10 20 re f 1 g 10 0 10 20 re f".to_vec(),
            bbox: [0.0, 0.0, 20.0, 20.0],
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            isolated: false,
            xobjects: Vec::new(),
            gstates: Vec::new(),
            shadings: Vec::new(),
            images: Vec::new(),
            fonts: Vec::new(),
            patterns: Vec::new(),
        };
        let g = crate::gstate::ExtGState {
            name: b"M".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: Some(crate::gstate::SoftMask {
                g: 0,
                s: 0,
                form: Some(form),
            }),
            clear_smask: false,
        };
        let sh = crate::shade::Shading {
            name: b"Sh".to_vec(),
            stype: 5,
            comps: 3,
            domain: Vec::new(),
            coords: Vec::new(),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: None,
            extend: [false, false],
            func: None,
            mesh: Some(Arc::new(crate::shade::MeshData {
                verts_per_row: 2,
                coords: vec![(0.0, 0.0), (20.0, 0.0), (0.0, 20.0), (20.0, 20.0)],
                colors: vec![[255, 0, 0]; 4],
            })),
        };
        let img = Interp::with_shadings(20, 20, &[sh])
            .with_gstates(vec![g])
            .run(b"/M gs /Sh sh")
            .expect("run");
        assert_eq!(
            img.pixel(5, 5),
            [255, 255, 255],
            "transparent half: vanishes"
        );
        assert_eq!(img.pixel(15, 5), [255, 0, 0], "opaque half: red survives");
    }

    #[test]
    fn sh_type1_ignores_extend() {
        // Type-1 shadings have no /Extend (that key belongs to type 2/3):
        // out-of-domain pixels stay white even when the dict carries
        // /Extend [true true].
        let sh = sh_test_shading("pop pop 0 1 0", &[0.0, 10.0, 0.0, 10.0], [true, true]);
        let img = Interp::with_shadings(20, 20, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(15, 5), [255, 255, 255]); // outside [0,10] -> not painted
        assert_eq!(img.pixel(5, 5), [0, 255, 0]); // inside -> green
    }

    #[test]
    fn sh_unknown_name_errors() {
        // Unknown shadings are a hard error (MuPDF fallback), not a skip.
        assert!(Interp::new(20, 20).run(b"/Nope sh").is_err());
    }

    #[test]
    fn sh_axial_gradient_linear() {
        // Linear red->blue along x from (0,0) to (10,0); no extend, so t>1
        // stays white. t = sx/10: pixel x=2 -> t=0.25, x=7 -> t=0.75.
        let sh = sh_test_axial([0.0, 0.0, 1.0], [0.0, 0.0, 10.0, 0.0], [false, false]);
        let img = Interp::with_shadings(20, 20, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(2, 5), [191, 0, 64]); // t = 0.25
        assert_eq!(img.pixel(7, 5), [64, 0, 191]); // t = 0.75
        assert_eq!(img.pixel(15, 5), [255, 255, 255]); // t > 1, no extend
    }

    #[test]
    fn sh_axial_gradient_extend() {
        // With /Extend [true true], t>1 clamps to C1 (blue) instead of
        // staying white; in-range pixels are unchanged.
        let sh = sh_test_axial([0.0, 0.0, 1.0], [0.0, 0.0, 10.0, 0.0], [true, true]);
        let img = Interp::with_shadings(20, 20, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(15, 5), [0, 0, 255]); // t > 1 -> clamped to blue
        assert_eq!(img.pixel(2, 5), [191, 0, 64]); // t = 0.25 (unchanged)
    }

    #[test]
    fn sh_axial_domain_maps_t() {
        // /Domain [t0 t1] maps the projection x' to the function input:
        // x' = 0.25 with domain [0.25 0.75] -> t = 0.375.
        let mut sh = sh_test_axial([0.0, 0.0, 1.0], [0.0, 0.0, 10.0, 0.0], [false, false]);
        sh.domain = vec![0.25, 0.75];
        let img = Interp::with_shadings(20, 20, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(2, 5), [159, 0, 96]); // t = 0.375
        assert_eq!(img.pixel(15, 5), [255, 255, 255]); // x' > 1, no extend
    }

    /// Type 3 (radial) test shading: red -> `c1` between the two circles
    /// (`/Coords [x0 y0 r0 x1 y1 r1]`), exponential function with N = 1.
    fn sh_test_radial(
        c1: [f64; 3],
        coords: [f64; 6],
        extend: [bool; 2],
        domain: Vec<f64>,
    ) -> crate::shade::Shading {
        crate::shade::Shading {
            name: b"Sh".to_vec(),
            stype: 3,
            comps: 3,
            domain,
            coords: coords.to_vec(),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: None,
            extend,
            mesh: None,
            func: Some(crate::shade::ShadeFunc::Exponential(crate::shade::Func2 {
                domain: [0.0, 1.0],
                c0: vec![1.0, 0.0, 0.0],
                c1: c1.to_vec(),
                n: 1.0,
            })),
        }
    }

    /// Concentric point-to-circle radial: centres at pixel-center coords
    /// (x.5) so probes land on exact distances. r0 = 0, r1 = 80.
    const SH_RADIAL_CONC: [f64; 6] = [100.5, 100.5, 0.0, 100.5, 100.5, 80.0];

    #[test]
    fn sh_radial_concentric_point_to_circle() {
        // The ordinary radial-gradient shape: t = rho / 80 (radius
        // interpolates linearly, not by area). Pixel centers: (100.5,
        // 100.5) = center, then rho = 20 / 40 / 80 / 90 along x.
        let sh = sh_test_radial([0.0, 0.0, 1.0], SH_RADIAL_CONC, [false, false], Vec::new());
        let img = Interp::with_shadings(200, 200, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(100, 100), [255, 0, 0]); // center -> t = 0
        assert_eq!(img.pixel(120, 100), [191, 0, 64]); // t = 0.25
        assert_eq!(img.pixel(140, 100), [128, 0, 128]); // t = 0.5
        assert_eq!(img.pixel(180, 100), [0, 0, 255]); // t = 1
        assert_eq!(img.pixel(190, 100), [255, 255, 255]); // s > 1, no extend
    }

    #[test]
    fn sh_radial_extend_flattens_colour() {
        // Extend[1]: s past 1 is admitted (geometry keeps moving) but the
        // colour is flat at t1 (SH39) — clamp AFTER admission.
        let sh = sh_test_radial([0.0, 0.0, 1.0], SH_RADIAL_CONC, [false, true], Vec::new());
        let img = Interp::with_shadings(200, 200, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(190, 100), [0, 0, 255]); // s = 1.125 -> flat t1
        assert_eq!(img.pixel(100, 100), [255, 0, 0]); // center unchanged
    }

    #[test]
    fn sh_radial_greatest_s_wins() {
        // Selection-rule test (the most-misimplemented clause): start
        // circle (60.5, 100.5) r0 = 10, end (140.5, 100.5) r1 = 50; the
        // probe (70.5, 100.5) lies ON both the s=0 circle (distance 10 =
        // r0) and the s=0.5 circle (center (100.5, 100.5), radius 30).
        // Opaque increasing-s painting -> the GREATEST s wins: t = 0.5,
        // not 0.0 (the smallest root).
        let two_roots = [60.5, 100.5, 10.0, 140.5, 100.5, 50.0];
        let sh = sh_test_radial([0.0, 0.0, 1.0], two_roots, [false, false], Vec::new());
        let img = Interp::with_shadings(200, 200, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(70, 100), [128, 0, 128]);
    }

    #[test]
    fn sh_radial_cone_greatest_s_or_extend() {
        // Cone (neither circle inside the other): start (60.5, 100.5)
        // r0 = 25, end (140.5, 100.5) r1 = 45; probe (100.5, 100.5) has
        // roots s = 1.0833 and s = 0.15. With Extend[1] the greater root
        // wins (flat t1); without it, the greater is inadmissible and the
        // smaller (0.15) is the greatest ADMISSIBLE s.
        let cone = [60.5, 100.5, 25.0, 140.5, 100.5, 45.0];
        let ext = sh_test_radial([0.0, 0.0, 1.0], cone, [true, true], Vec::new());
        let img = Interp::with_shadings(200, 200, &[ext])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(100, 100), [0, 0, 255]); // s = 1.0833 -> flat t1
        let no_ext = sh_test_radial([0.0, 0.0, 1.0], cone, [false, false], Vec::new());
        let img = Interp::with_shadings(200, 200, &[no_ext])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(100, 100), [217, 0, 38]); // t = 0.15
    }

    #[test]
    fn sh_radial_both_radii_zero_paints_nothing() {
        // SH34 verbatim: "If both are 0, nothing shall be painted" — even
        // with /Extend [true true].
        let nothing = [100.5, 100.5, 0.0, 140.5, 100.5, 0.0];
        let sh = sh_test_radial([0.0, 0.0, 1.0], nothing, [true, true], Vec::new());
        let img = Interp::with_shadings(200, 200, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(100, 100), [255, 255, 255]);
        assert_eq!(img.pixel(120, 100), [255, 255, 255]);
    }

    #[test]
    fn sh_radial_domain_maps_t() {
        // /Domain [0.25 0.75]: s = 0 -> t = 0.25, s = 1 -> t = 0.75.
        let sh = sh_test_radial(
            [0.0, 0.0, 1.0],
            SH_RADIAL_CONC,
            [false, false],
            vec![0.25, 0.75],
        );
        let img = Interp::with_shadings(200, 200, &[sh])
            .run(b"/Sh sh")
            .expect("run");
        assert_eq!(img.pixel(100, 100), [191, 0, 64]); // s = 0 -> t = 0.25
        assert_eq!(img.pixel(180, 100), [64, 0, 191]); // s = 1 -> t = 0.75
    }

    #[test]
    fn v_operator_matches_explicit_cubic() {
        // ISO 32000-1: `v x2 y2 x3 y3` uses the current point as the first
        // control point. With cur=(0,0), `v 5 5 10 5` == `c 0 0 5 5 10 5`.
        let a = run("0 0 m 0 0 5 5 10 5 c h f", 20, 20);
        let b = run("0 0 m 5 5 10 5 v h f", 20, 20);
        for y in 0..20 {
            for x in 0..20 {
                assert_eq!(a.pixel(x, y), b.pixel(x, y), "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn y_operator_matches_explicit_cubic() {
        // ISO 32000-1: `y x1 y1 x3 y3` uses (x1,y1) as c1 and the endpoint
        // as c2, so `y 5 5 10 0` == `c 5 5 10 0 10 0`.
        let a = run("0 0 m 5 5 10 0 10 0 c h f", 20, 20);
        let b = run("0 0 m 5 5 10 0 y h f", 20, 20);
        for y in 0..20 {
            for x in 0..20 {
                assert_eq!(a.pixel(x, y), b.pixel(x, y), "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn q_preserves_active_clip() {
        // `q` must not drop the active clip: a fill between `q` and `Q` is
        // still clipped (the old `clip_mask.take()` bug lost it).
        let img = run("0 0 5 5 re W n q 0 0 20 20 re f Q", 20, 20);
        assert_eq!(img.pixel(2, 2), [0, 0, 0]); // inside the clip -> painted
        assert_eq!(img.pixel(7, 7), [255, 255, 255]); // outside -> not painted
    }

    #[test]
    fn unsupported_operator_errors() {
        // Operators the engine cannot paint are a hard error (MuPDF fallback),
        // never a silent blank page.
        assert!(Interp::new(20, 20).run(b"/X Do").is_err());
        assert!(Interp::new(20, 20).run(b"gs").is_err());
        // Inline images are still unsupported.
        assert!(Interp::new(20, 20).run(b"BI ID EI").is_err());
        // Text is supported, but `Tj` with no resolved font errors on `Tf`.
        assert!(Interp::new(20, 20).run(b"BT (x) Tj ET").is_err());
        // Garbage tokens are still tolerated (skip, keep painting).
        assert!(Interp::new(20, 20).run(b"1 0 0 rg 0 0 5 5 re f @@").is_ok());
    }

    fn test_xobject(name: &[u8], content: &[u8], matrix: [f64; 6]) -> crate::xobject::XObject {
        crate::xobject::XObject {
            obj_num: 0,
            name: name.to_vec(),
            content: content.to_vec(),
            bbox: [0.0, 0.0, 10.0, 10.0],
            matrix,
            isolated: false,
            xobjects: Vec::new(),
            gstates: Vec::new(),
            shadings: Vec::new(),
            images: Vec::new(),
            fonts: Vec::new(),
            patterns: Vec::new(),
        }
    }

    #[test]
    fn do_paints_form_xobject() {
        // A Form XObject drawing a red rect; the page invokes it with `Do`.
        let xo = test_xobject(
            b"Fx",
            b"1 0 0 rg 0 0 10 10 re f",
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        );
        let img = Interp::new(20, 20)
            .with_xobjects(vec![xo])
            .run(b"/Fx Do")
            .expect("run");
        assert_eq!(img.pixel(5, 5), [255, 0, 0]); // inside the XObject rect
        assert_eq!(img.pixel(15, 15), [255, 255, 255]); // outside
    }

    #[test]
    fn do_xobject_matrix_translates() {
        // The XObject /Matrix maps its space to user space: a translate(5,5)
        // moves the rect to device (5,5)-(15,15).
        let xo = test_xobject(b"Fx", b"0 0 10 10 re f", [1.0, 0.0, 0.0, 1.0, 5.0, 5.0]);
        let img = Interp::new(20, 20)
            .with_xobjects(vec![xo])
            .run(b"/Fx Do")
            .expect("run");
        assert_eq!(img.pixel(7, 7), [0, 0, 0]); // inside the translated rect
        assert_eq!(img.pixel(2, 2), [255, 255, 255]); // outside
    }

    #[test]
    fn do_nested_xobject_recurses() {
        // The outer XObject invokes an inner one through its OWN resources
        // (ISO 32000-1 §8.8): the nested `Do` finds `Inner` in the outer
        // Form's `/Resources/XObject`, not in the page's list.
        let inner = test_xobject(
            b"Inner",
            b"1 0 0 rg 0 0 5 5 re f",
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        );
        let mut outer = test_xobject(b"Outer", b"/Inner Do", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        outer.xobjects.push(inner);
        let img = Interp::new(20, 20)
            .with_xobjects(vec![outer])
            .run(b"/Outer Do")
            .expect("run");
        assert_eq!(img.pixel(2, 2), [255, 0, 0]); // inner red rect via nested Do
    }

    #[test]
    fn do_recursion_depth_capped() {
        // A self-referencing XObject (it carries a copy of itself in its own
        // resources) must not loop forever: past the depth cap `Do` errors
        // (MuPDF fallback) instead of hanging / overflowing.
        let mut xo = test_xobject(b"Loop", b"/Loop Do", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        xo.xobjects.push(xo.clone());
        assert!(Interp::new(20, 20)
            .with_xobjects(vec![xo])
            .run(b"/Loop Do")
            .is_err());
    }

    #[test]
    fn do_form_uses_own_resources() {
        // A Form's content resolves `sh` and `gs` against its OWN resources:
        // the page carries a GREEN shading named /Sh, the Form a GRAY one —
        // the Form paints gray (its own), and its own /A gs (ca 0.5) applies.
        let page_sh = sh_test_shading("pop pop 0 1 0", &[0.0, 20.0, 0.0, 20.0], [false, false]);
        let form_sh = sh_test_shading(
            "pop pop 0.5 0.5 0.5",
            &[0.0, 20.0, 0.0, 20.0],
            [false, false],
        );
        let g = crate::gstate::ExtGState {
            name: b"A".to_vec(),
            fill_alpha: 0.5,
            fill_alpha_set: true,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: None,
            clear_smask: false,
        };
        let mut form = test_xobject(b"F", b"/A gs /Sh sh", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        form.shadings.push(form_sh);
        form.gstates.push(g);
        let img = Interp::with_shadings(20, 20, &[page_sh])
            .with_xobjects(vec![form])
            .run(b"/F Do")
            .expect("run");
        let p = img.pixel(5, 5);
        // Gray 128 at ca 0.5 over white: R/G/B ~191 (page's green would give
        // a different tone; the point is the Form's OWN gray + alpha).
        for (ch, v) in p.iter().enumerate() {
            assert!((*v as i32 - 191).abs() <= 2, "channel {ch} got {p:?}");
        }
    }

    #[test]
    fn smask_form_uses_own_shading() {
        // The /SMask /G source Form paints a shading from its OWN resources
        // (the fractal's G2 case: /M lives only in the mask Form's dict).
        // Gray-0.5 shading -> luminance mask 128 -> the black fill below it
        // composites at ci = 128 over white (~127), NOT at the page shading's
        // luminance (green would give ~105).
        let form_sh = sh_test_shading(
            "pop pop 0.5 0.5 0.5",
            &[0.0, 20.0, 0.0, 20.0],
            [false, false],
        );
        let mut form = test_xobject(b"M", b"/Sh sh", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        form.shadings.push(form_sh);
        let g = crate::gstate::ExtGState {
            name: b"M".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: Some(crate::gstate::SoftMask {
                g: 0,
                s: 0,
                form: Some(form),
            }),
            clear_smask: false,
        };
        let img = Interp::new(20, 20)
            .with_gstates(vec![g])
            .run(b"/M gs 0 0 20 20 re f")
            .expect("run");
        let p = img.pixel(5, 5);
        assert!((p[0] as i32 - 127).abs() <= 2, "got {p:?}");
        assert_eq!(p, [p[0], p[0], p[0]], "gray, got {p:?}");
    }

    #[test]
    fn do_isolated_group_accumulates_alpha() {
        // An isolated /Group /I true form: its two overlapping half-alpha
        // rectangles composite INSIDE the group (ISO §11.3.6 on the group
        // alpha), and the accumulated group composites over the page once.
        // Pass-through (non-isolated) painting would give a different tone
        // at the overlap ([96, 64, 160] instead of [127, 63, 191]).
        let mut form = test_xobject(
            b"G",
            b"/A gs 1 0 0 rg 0 0 10 10 re f /A gs 0 0 1 rg 5 5 10 10 re f",
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        );
        form.isolated = true;
        form.gstates.push(crate::gstate::ExtGState {
            name: b"A".to_vec(),
            fill_alpha: 0.5,
            fill_alpha_set: true,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_NORMAL,
            smask: None,
            clear_smask: false,
        });
        let img = Interp::new(20, 20)
            .with_xobjects(vec![form])
            .run(b"/G Do")
            .expect("run");
        let p = img.pixel(7, 7); // overlap region
                                 // Group: red at alpha ~128 stored premultiplied, then blue at alpha
                                 // ~128 over it -> ar ~0.75; Normal blend collapses the ISO term to
                                 // Cs, so Co = (1-t)·red + t·blue with t ~ 2/3 = [85, 0, 170];
                                 // over white at ar ~ 192: [127, 63, 191].
        assert!((p[0] as i32 - 127).abs() <= 3, "R got {p:?}");
        assert!((p[1] as i32 - 63).abs() <= 3, "G got {p:?}");
        assert!((p[2] as i32 - 191).abs() <= 3, "B got {p:?}");
    }

    /// Write a one-page PDF with a single Flate-compressed image XObject
    /// (`/Im`), for the streaming-painter tests. `extra` appends image-dict
    /// keys (e.g. `/Interpolate true`, `/Decode [...]`).
    #[allow(clippy::too_many_arguments)]
    fn write_image_pdf(
        path: &std::path::Path,
        w: u32,
        h: u32,
        cs: &[u8],
        extra: &[u8],
        samples: &[u8],
        content: &[u8],
        mb: &[u8],
    ) {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(samples).unwrap();
        let comp = enc.finish().unwrap();
        let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
        let mut offsets: Vec<usize> = Vec::new();
        let objs: Vec<String> = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [{}] /Resources << /XObject << /Im 4 0 R >> >> /Contents 5 0 R >>",
                String::from_utf8_lossy(mb)
            ),
            format!(
                "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /{} /BitsPerComponent 8 /Filter /FlateDecode /Length {} {} >>",
                String::from_utf8_lossy(cs),
                comp.len(),
                String::from_utf8_lossy(extra)
            ),
            format!("<< /Length {} >>", content.len()),
        ];
        for (i, o) in objs.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(o.as_bytes());
            if i == 3 || i == 4 {
                pdf.extend_from_slice(b"\nstream\n");
                pdf.extend_from_slice(if i == 3 { &comp } else { content });
                pdf.extend_from_slice(b"\nendstream");
            }
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        for off in offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF",
                objs.len() + 1,
                xref
            )
            .as_bytes(),
        );
        std::fs::write(path, pdf).unwrap();
    }

    #[test]
    fn image_xobject_box_downsample_and_orientation() {
        // 4x4 RGB: column x carries R = x*85, row y carries B = y*85 (G=0).
        let mut samples = vec![0u8; 4 * 4 * 3];
        for y in 0..4 {
            for x in 0..4 {
                let i = (y * 4 + x) * 3;
                samples[i] = (x * 85) as u8;
                samples[i + 2] = (y * 85) as u8;
            }
        }
        let dir = std::env::temp_dir();
        let path = dir.join("tinta_test_img_box.pdf");
        write_image_pdf(
            &path,
            4,
            4,
            b"DeviceRGB",
            b"/Interpolate true",
            &samples,
            b"q 2 0 0 2 0 0 cm /Im Do Q",
            b"0 0 4 4",
        );
        let doc = crate::Doc::open(&path).unwrap();
        let images = doc.page_images(0).unwrap();
        assert_eq!(images.len(), 1);
        // 4x4 pt page -> 4x4 px with the y flip; cm 2 puts the image on
        // device rows 2..4, box-filtered 2:1. Stream row 0 (top) must land
        // on device row 2 (y-down), never flipped.
        let img = Interp::with_initial_ctm(4, 4, &[], [1.0, 0.0, 0.0, -1.0, 0.0, 4.0])
            .with_images(images)
            .with_image_path(path.clone())
            .run(b"q 2 0 0 2 0 0 cm /Im Do Q")
            .unwrap();
        assert_eq!(img.pixel(0, 2), [43, 0, 43]); // (0+85)/2 = 42.5 -> 43
        assert_eq!(img.pixel(1, 2), [213, 0, 43]); // (170+255)/2 = 212.5 -> 213
        assert_eq!(img.pixel(0, 3), [43, 0, 213]);
        assert_eq!(img.pixel(1, 3), [213, 0, 213]);
        assert_eq!(img.pixel(0, 0), [255, 255, 255]); // outside: white
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn image_gray_decode_maps_samples() {
        // 2x2 DeviceGray all 255 with /Decode [0 0.5]: 1.0 -> 0.5 -> 127.5
        // -> 128. 1:1 placement (nearest = identity here).
        let samples = vec![255u8; 2 * 2];
        let dir = std::env::temp_dir();
        let path = dir.join("tinta_test_img_gray.pdf");
        write_image_pdf(
            &path,
            2,
            2,
            b"DeviceGray",
            b"/Decode [0 0.5]",
            &samples,
            b"q 2 0 0 2 0 0 cm /Im Do Q",
            b"0 0 2 2",
        );
        let doc = crate::Doc::open(&path).unwrap();
        let images = doc.page_images(0).unwrap();
        assert_eq!(images.len(), 1);
        let img = Interp::with_initial_ctm(2, 2, &[], [1.0, 0.0, 0.0, -1.0, 0.0, 2.0])
            .with_images(images)
            .with_image_path(path.clone())
            .run(b"q 2 0 0 2 0 0 cm /Im Do Q")
            .unwrap();
        assert_eq!(img.pixel(0, 0), [128, 128, 128]);
        assert_eq!(img.pixel(1, 1), [128, 128, 128]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn image_nearest_upscale_replicates() {
        // 2x2 RGB: top row [black, white], bottom row [gray100, gray200].
        // 4x4 device target -> 2x nearest: device cols 0,1 <- src col 0;
        // cols 2,3 <- src col 1; device rows 0,1 <- stream row 0 (top).
        let mut samples = vec![0u8; 2 * 2 * 3];
        samples[0..3].copy_from_slice(&[0, 0, 0]);
        samples[3..6].copy_from_slice(&[255, 255, 255]);
        samples[6..9].copy_from_slice(&[100, 100, 100]);
        samples[9..12].copy_from_slice(&[200, 200, 200]);
        let dir = std::env::temp_dir();
        let path = dir.join("tinta_test_img_up.pdf");
        write_image_pdf(
            &path,
            2,
            2,
            b"DeviceRGB",
            b"",
            &samples,
            b"q 4 0 0 4 0 0 cm /Im Do Q",
            b"0 0 4 4",
        );
        let doc = crate::Doc::open(&path).unwrap();
        let images = doc.page_images(0).unwrap();
        let img = Interp::with_initial_ctm(4, 4, &[], [1.0, 0.0, 0.0, -1.0, 0.0, 4.0])
            .with_images(images)
            .with_image_path(path.clone())
            .run(b"q 4 0 0 4 0 0 cm /Im Do Q")
            .unwrap();
        assert_eq!(img.pixel(0, 0), [0, 0, 0]);
        assert_eq!(img.pixel(1, 1), [0, 0, 0]);
        assert_eq!(img.pixel(2, 0), [255, 255, 255]);
        assert_eq!(img.pixel(0, 3), [100, 100, 100]);
        assert_eq!(img.pixel(3, 3), [200, 200, 200]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn w_clip_deferred_until_fill_and_n() {
        // ISO 32000-1 §8.5.4: `W` defers clipping until the painting op completes.
        // Painting black over the whole W-rect should NOT be clipped by itself,
        // and the next red rect SHOULD be clipped to the W-rect.
        let img = Interp::new(20, 20)
            .run(b"0 0 10 10 re W f 1 0 0 rg 0 0 20 20 re f")
            .unwrap();
        assert_eq!(img.pixel(5, 5), [255, 0, 0]);
        assert_eq!(img.pixel(15, 5), [255, 255, 255]);
    }

    #[test]
    fn bm_overlay_uses_backdrop_lum_not_source() {
        // Overlay(Cb, Cs) = HardLight(Cs, Cb): dark backdrop (0.2) multiplies,
        // bright backdrop (0.8) screens. With Cs = 0.5, Cb=0.2 -> 2*0.2*0.5 = 0.2 (51),
        // NOT HardLight(0.2, 0.5) which decides on Cs=0.5 <= 0.5 (also 0.2) or Cs=0.8.
        // Use Cs=0.8 over Cb=0.2: Overlay(0.2, 0.8) = 2*0.2*0.8 = 0.32 (~82),
        // whereas buggy HardLight(0.2, 0.8) would decide on Cs=0.8 > 0.5 -> 0.68 (~173)!
        let g = crate::gstate::ExtGState {
            name: b"O".to_vec(),
            fill_alpha: 1.0,
            fill_alpha_set: false,
            stroke_alpha: 1.0,
            stroke_alpha_set: false,
            bm: crate::gstate::BM_OVERLAY,
            smask: None,
            clear_smask: false,
        };
        let img = Interp::new(16, 16)
            .with_gstates(vec![g])
            .run(b"0.2 g 0 0 16 16 re f /O gs 0.8 g 2 2 12 12 re f")
            .unwrap();
        let p = img.pixel(8, 8)[0] as i32;
        assert!((p - 82).abs() <= 2, "overlay got {p}, expected ~82");
    }

    #[test]
    fn stroke_zero_len_round_cap_paints_disc_and_huge_dash_clips() {
        // Zero-length subpath with 1 J paints a circle of diameter line_width.
        let img = Interp::new(30, 30)
            .run(b"1 J 10 w 0 g 15 15 m 15 15 l S")
            .unwrap();
        assert_eq!(img.pixel(15, 15), [0, 0, 0]);
        assert_eq!(img.pixel(15, 0), [255, 255, 255]);

        // Odd-length dash `[4] 0 d` and huge-coordinate line must clip cleanly
        // without OOM/hang and paint only the dashed line across viewport.
        let img2 = Interp::new(40, 20)
            .run(b"[4] 0 d 2 w 0 g -100000000 10 m 100000000 10 l S")
            .unwrap();
        let has_black = (0..40).any(|x| img2.pixel(x, 10) == [0, 0, 0]);
        assert!(has_black);
    }

    #[test]
    fn stroke_caps_joins_miter_and_anisotropic_ctm() {
        // Projecting square cap extends by half line width beyond endpoint.
        let sq = Interp::new(20, 20)
            .run(b"2 J 4 w 0 g 6 10 m 10 10 l S")
            .unwrap();
        assert_eq!(sq.pixel(4, 10), [0, 0, 0]);
        assert_eq!(sq.pixel(12, 10), [255, 255, 255]);

        // Anisotropic CTM: `4 0 0 1 0 0 cm` stretches horizontal line width to 4*2 = 8px X cap,
        // while keeping vertical stroke half-width 1px along Y.
        let aniso = Interp::new(40, 20)
            .run(b"4 0 0 1 0 0 cm 2 J 2 w 0 g 5 10 m 5 12 l S")
            .unwrap();
        // Horizontal thickness around x = 5*4 = 20 stretches ±4px -> [16..24] covered.
        assert_eq!(aniso.pixel(17, 11), [0, 0, 0]);
        assert_eq!(aniso.pixel(23, 11), [0, 0, 0]);
    }

    #[test]
    fn pattern_tiling_and_nested_42_levels_fast() {
        // Build a nested PatternType 1 DAG (42 levels, 2^42 paths) like babel,
        // checking DAG resolution, sub-pixel cutoff (< 0.75 px) avg_rgba memoization,
        // and PaintType 1 colored fills.
        let mut objs: Vec<(u32, Vec<u8>)> = Vec::new();
        // obj 1: Catalog, 2: Pages, 3: Page, 4: Page content
        objs.push((1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()));
        objs.push((2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()));
        objs.push((
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Pattern << /P 10 0 R >> >> /Contents 4 0 R >>".to_vec(),
        ));
        let content = b"/Pattern cs /P scn 0 0 100 100 re f";
        objs.push((
            4,
            format!(
                "<< /Length {} >>\nstream\n{}\nendstream",
                content.len(),
                std::str::from_utf8(content).unwrap()
            )
            .into_bytes(),
        ));
        // Pattern objects 10..52 (42 levels): level k references k+1
        let levels = 42u32;
        for k in 0..levels {
            let num = 10 + k;
            let (mat, res, stream_str) = if k + 1 < levels {
                let next = 10 + k + 1;
                let mat = if k == 0 {
                    "0.5 0 0 0.5 0 0"
                } else {
                    "0.1 0 0 0.1 0 0"
                };
                (
                    mat.to_string(),
                    format!("<< /Pattern << /A {next} 0 R /B {next} 0 R >> >>"),
                    "/Pattern cs /A scn 0 0 50 100 re f /B scn 50 0 50 100 re f 1 0 0 rg 40 40 20 20 re f".to_string(),
                )
            } else {
                (
                    "0.1 0 0 0.1 0 0".to_string(),
                    "<< >>".to_string(),
                    "0 0 1 rg 0 0 100 100 re f".to_string(),
                )
            };
            let body = format!(
                "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 /BBox [0 0 100 100] /XStep 100 /YStep 100 /Matrix [{mat}] /Resources {res} /Length {} >>\nstream\n{stream_str}\nendstream",
                stream_str.len()
            );
            objs.push((num, body.into_bytes()));
        }
        // Write classic PDF
        let mut pdf = b"%PDF-1.5\n".to_vec();
        let mut offs = vec![0usize; 55];
        for (n, body) in &objs {
            offs[*n as usize] = pdf.len();
            pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xoff = pdf.len();
        pdf.extend_from_slice(b"xref\n0 52\n0000000000 65535 f \n");
        for &off in offs.iter().take(52).skip(1) {
            if off > 0 {
                pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
            } else {
                pdf.extend_from_slice(b"0000000000 65535 f \n");
            }
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 52 /Root 1 0 R >>\nstartxref\n{xoff}\n%%EOF\n").as_bytes(),
        );
        let path = std::env::temp_dir().join("tinta_test_babel_42.pdf");
        std::fs::write(&path, &pdf).unwrap();
        let t0 = std::time::Instant::now();
        let doc = crate::Doc::open(&path).unwrap();
        let bundle = doc.page_bundle(0).unwrap();
        let img = Interp::with_initial_ctm(
            100,
            100,
            &bundle.shadings,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        )
        .with_patterns(bundle.patterns)
        .run(&bundle.content)
        .unwrap();
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "42-level DAG pattern too slow: {elapsed:?}"
        );
        // Must have both red from top-level square and blue/averaged background from sublevels
        let p_mid = img.pixel(25, 75);
        assert!(
            p_mid[0] > 150,
            "expected red square inside tile, got {p_mid:?}"
        );
        let p_bg = img.pixel(5, 95);
        assert!(
            p_bg[2] > 100 || p_bg[0] > 5,
            "expected pattern background, got {p_bg:?}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn pattern_extreme_zoom_1e20_precision() {
        // Test Matrix with 6e19 scale zooming 10^20x across 20 nested 0.1x levels
        // onto origin (BABEL_ORIGEN-style fixed point) plus PaintType 2 uncolored patterns.
        let mut objs: Vec<(u32, Vec<u8>)> = Vec::new();
        objs.push((1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()));
        objs.push((2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()));
        objs.push((
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [-50 -50 50 50] /Resources << /Pattern << /Z 10 0 R /U 50 0 R >> >> /Contents 4 0 R >>".to_vec(),
        ));
        let content = b"/Pattern cs /Z scn -50 -50 100 100 re f [/Pattern /DeviceRGB] cs 1 0 0 /U scn -50 -50 15 15 re f";
        objs.push((
            4,
            format!(
                "<< /Length {} >>\nstream\n{}\nendstream",
                content.len(),
                std::str::from_utf8(content).unwrap()
            )
            .into_bytes(),
        ));
        // 21 levels: level 0 has scale 6e19, levels 1..=20 multiply by 0.1*rotate
        let levels = 21u32;
        for k in 0..levels {
            let num = 10 + k;
            let (mat, res, stream_str) = if k + 1 < levels {
                let next = 10 + k + 1;
                let mat = if k == 0 {
                    "60000000000000000000.0 0 0 60000000000000000000.0 0 0".to_string()
                } else {
                    let ang = 0.3f64;
                    let c = ang.cos() / 10.0;
                    let s = ang.sin() / 10.0;
                    format!("{c:.17} {s:.17} {:.17} {c:.17} 0 0", -s)
                };
                (
                    mat,
                    format!("<< /Pattern << /A {next} 0 R >> >>"),
                    "/Pattern cs /A scn -12 -70 50 100 re f".to_string(),
                )
            } else {
                (
                    "0.1 0 0 0.1 0 0".to_string(),
                    "<< >>".to_string(),
                    "0 0.8 0 rg -12 -70 100 100 re f".to_string(),
                )
            };
            let body = format!(
                "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 /BBox [-12 -70 88 30] /XStep 100 /YStep 100 /Matrix [{mat}] /Resources {res} /Length {} >>\nstream\n{stream_str}\nendstream",
                stream_str.len()
            );
            objs.push((num, body.into_bytes()));
        }
        // Uncolored PaintType 2 pattern at obj 50
        let u_stm = b"0 0 10 10 re f";
        objs.push((
            50,
            format!("<< /Type /Pattern /PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Length {} >>\nstream\n{}\nendstream", u_stm.len(), std::str::from_utf8(u_stm).unwrap()).into_bytes(),
        ));
        let mut pdf = b"%PDF-1.5\n".to_vec();
        let mut offs = vec![0usize; 55];
        for (n, body) in &objs {
            offs[*n as usize] = pdf.len();
            pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xoff = pdf.len();
        pdf.extend_from_slice(b"xref\n0 52\n0000000000 65535 f \n");
        for &off in offs.iter().take(52).skip(1) {
            if off > 0 {
                pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
            } else {
                pdf.extend_from_slice(b"0000000000 65535 f \n");
            }
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 52 /Root 1 0 R >>\nstartxref\n{xoff}\n%%EOF\n").as_bytes(),
        );
        let path = std::env::temp_dir().join("tinta_test_babel_1e20.pdf");
        std::fs::write(&path, &pdf).unwrap();
        let doc = crate::Doc::open(&path).unwrap();
        let bundle = doc.page_bundle(0).unwrap();
        let img = Interp::with_initial_ctm(
            100,
            100,
            &bundle.shadings,
            [1.0, 0.0, 0.0, -1.0, 50.0, 50.0],
        )
        .with_patterns(bundle.patterns)
        .run(&bundle.content)
        .unwrap();
        // Origin (50, 50) lies inside the green leaf at the bottom of the 1e20 zoom chain!
        assert_eq!(img.pixel(50, 50), [0, 204, 0]);
        // Uncolored PaintType 2 corner (5, 95) gets red [255, 0, 0]
        assert_eq!(img.pixel(5, 95), [255, 0, 0]);
        let _ = std::fs::remove_file(&path);
    }
}
