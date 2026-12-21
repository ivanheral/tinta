//! PDF engine wrapper around MuPDF (via the `mupdf` crate).
//!
//! MuPDF is AGPL-3.0 licensed; tinta carries `AGPL-3.0-or-later` to match.
//! The engine works in device space (origin top-left, y down); this module
//! normalizes every geometry it hands to the app to PDF points with origin
//! bottom-left and y up, so the UI layer never sees engine coordinates.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _, Result};
use mupdf::{
    Colorspace, Document, Matrix, Outline, Page, Quad, TextBlockContent, TextExtractOptions,
    TextPageFlags,
};

use crate::outline::{flatten, OutlineItem, OutlineNode};

/// Cap on search hits collected per page.
const MAX_HITS: usize = 5000;
/// Device-pixel budget for engine renders (~8000×8000). The arena protocol
/// caps sides at 16384; oversized fits fall back to MuPDF.
const MAX_ENGINE_RENDER_PX: u64 = 64_000_000;
/// Documents with more pages than this go engine-first in the arena path:
/// MuPDF's recursive page-tree walk stack-overflows on degenerate trees
/// (the `infinito` monster), and a crash cannot be caught for fallback.
const ARENA_ENGINE_FIRST_PAGES: u64 = 10_000;

/// Content operators the v1 interpreter does not paint (inline images,
/// text, transparency groups, XObjects). Shadings are painted by the engine
/// when they are type 1 with a type-4 function; anything else errors and
/// falls back. A page using a remaining gap renders better through MuPDF.
/// Naive substring scan: false positives only push toward MuPDF-first.
fn content_uses_engine_gaps(content: &[u8]) -> bool {
    [b"BT".as_slice(), b"BI", b"BDC", b"gs", b"Do"]
        .iter()
        .any(|pat| content.windows(pat.len()).any(|w| w == *pat))
}

/// Axis-aligned rectangle in PDF points (page coordinate space: origin
/// bottom-left, y up). Plain data at the engine/UI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PdfQuad {
    pub left: f32,
    pub bottom: f32,
    pub right: f32,
    pub top: f32,
}

impl PdfQuad {
    /// Normalize so left<=right and bottom<=top.
    pub fn normalized(mut self) -> Self {
        if self.left > self.right {
            std::mem::swap(&mut self.left, &mut self.right);
        }
        if self.bottom > self.top {
            std::mem::swap(&mut self.bottom, &mut self.top);
        }
        self
    }
}

/// Bounding box of a MuPDF quad in device space (x0, y0, x1, y1).
fn fz_bounds(q: &Quad) -> (f32, f32, f32, f32) {
    let xs = [q.ul.x, q.ur.x, q.ll.x, q.lr.x];
    let ys = [q.ul.y, q.ur.y, q.ll.y, q.lr.y];
    (
        xs.iter().copied().fold(f32::MAX, f32::min),
        ys.iter().copied().fold(f32::MAX, f32::min),
        xs.iter().copied().fold(f32::MIN, f32::max),
        ys.iter().copied().fold(f32::MIN, f32::max),
    )
}

/// Sanity bounds for rendered device dimensions. The arena protocol caps the
/// requested side at 16384 px and the UI caps texture width far below that;
/// a transform implying anything larger is absurd (babel's x10^20 zoom made
/// MuPDF try to malloc ~4.5 PB) and must be refused before the renderer
/// touches it.
const MAX_RENDER_SIDE: f64 = (1 << 20) as f64;
const MAX_RENDER_PIXELS: f64 = (1 << 28) as f64;

/// Validate page bounds + scale in f64 before handing a render to MuPDF.
/// Returns the expected device size in pixels, or an error when the numbers
/// are not finite/positive or the implied buffer is absurd.
fn expected_device_size(w_pt: f64, h_pt: f64, scale: f64) -> Result<(f64, f64), anyhow::Error> {
    if !w_pt.is_finite() || !h_pt.is_finite() || w_pt <= 0.0 || h_pt <= 0.0 {
        bail!("page bounds are not positive finite numbers");
    }
    if !scale.is_finite() || scale <= 0.0 {
        bail!("scale must be a positive finite number");
    }
    let (w, h) = (w_pt * scale, h_pt * scale);
    if !w.is_finite() || !h.is_finite() || w > MAX_RENDER_SIDE || h > MAX_RENDER_SIDE {
        bail!("rendered size {w:.3}x{h:.3} px exceeds the {MAX_RENDER_SIDE:.0} px per-side cap");
    }
    if w * h > MAX_RENDER_PIXELS {
        bail!("rendered size {w:.3}x{h:.3} px exceeds the {MAX_RENDER_PIXELS:.0} px total cap");
    }
    Ok((w, h))
}

/// Case-fold one char to a single lowercase char (1:1 index alignment).
fn fold(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

/// First index >= `from` where `pat` occurs in `chars`.
fn find_sub(chars: &[char], pat: &[char], from: usize) -> Option<usize> {
    if pat.is_empty() || chars.len() < from + pat.len() {
        return None;
    }
    (from..=chars.len() - pat.len()).find(|&i| chars[i..i + pat.len()] == *pat)
}

/// `Document::open` is generic over `AsRef<FilePath>`, and the mupdf crate only
/// implements `AsRef<FilePath> for Path` on unix/wasi. On Windows `FilePath` is
/// a UTF-8 `str` (implemented for `str`/`String`), so convert the path there.
#[cfg(windows)]
fn open_document(path: &Path) -> Result<Document> {
    let s = path
        .to_str()
        .context("PDF path is not valid UTF-8 (required by MuPDF on Windows)")?;
    Ok(Document::open(s)?)
}

#[cfg(not(windows))]
fn open_document(path: &Path) -> Result<Document> {
    Ok(Document::open(path)?)
}

/// A loaded PDF document.
pub struct PdfDoc {
    doc: Document,
    /// Own lazy parser (mmap + xref + iterative page index). `None` when the
    /// engine could not parse the file (then MuPDF handles everything, as
    /// before). The engine answers `page_count`/`page_size_pt` without MuPDF's
    /// recursive page-tree walk, which stack-overflows on degenerate trees.
    engine: Option<tinta_engine::Doc>,
    source: PathBuf,
}

impl PdfDoc {
    /// Open a PDF file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let doc = open_document(&path)
            .with_context(|| format!("failed to load PDF: {}", path.display()))?;
        let engine = tinta_engine::Doc::open(&path).ok();
        Ok(Self {
            doc,
            engine,
            source: path,
        })
    }

    pub fn source(&self) -> &Path {
        &self.source
    }

    pub fn page_count(&self) -> usize {
        if let Some(e) = &self.engine {
            if let Ok(n) = e.page_count() {
                return usize::try_from(n).unwrap_or(usize::MAX);
            }
        }
        self.doc
            .page_count()
            .map(|n| n.max(0) as usize)
            .unwrap_or(0)
    }

    /// Load a page by index (0-based). Errors when out of range.
    pub fn page(&self, index: usize) -> Result<Page> {
        let n = self.page_count();
        if index >= n {
            bail!("page {} out of range", index + 1);
        }
        self.doc
            .load_page(index as i32)
            .with_context(|| format!("failed to load page {}", index + 1))
    }

    /// Page dimensions in PDF points (1/72 inch), rotate/user-unit aware.
    pub fn page_size_pt(&self, index: usize) -> Result<(f64, f64)> {
        if let Some(e) = &self.engine {
            if let Ok(m) = e.page_metrics(index as u64) {
                return Ok((m.w_pt, m.h_pt));
            }
        }
        let b = self.page(index)?.bounds()?;
        Ok(((b.x1 - b.x0) as f64, (b.y1 - b.y0) as f64))
    }

    /// Render a page to RGBA8 pixels, scaled so the page is `target_width_px`
    /// pixels wide. Returns (pixels, width, height).
    pub fn render_rgba(&self, index: usize, target_width_px: u32) -> Result<(Vec<u8>, u32, u32)> {
        if target_width_px == 0 {
            bail!("target width must be positive");
        }
        let page = self.page(index)?;
        let b = page.bounds()?;
        let w_pt = (b.x1 - b.x0).max(1.0);
        let scale = target_width_px as f32 / w_pt;
        self.render_pixmap(&page, scale, index, true)
    }

    /// Render a page to RGBA8 pixels at an arbitrary scale (1.0 = page points
    /// in pixels). Used by the arena adapter, which fits the longest side.
    pub fn render_rgba_scale(&self, index: usize, scale: f32) -> Result<(Vec<u8>, u32, u32)> {
        if !scale.is_finite() || scale <= 0.0 {
            bail!("scale must be positive");
        }
        let page = self.page(index)?;
        self.render_pixmap(&page, scale, index, true)
    }

    /// Render a page as opaque RGB8 (no alpha channel) at an arbitrary scale.
    /// Returns (samples, width, height, stride, components). The arena uses
    /// this: its PPM output drops alpha anyway, and skipping the alpha
    /// channel saves MuPDF's per-pixel blending.
    pub fn render_rgb_scale(
        &self,
        index: usize,
        scale: f32,
    ) -> Result<(Vec<u8>, u32, u32, usize, u8)> {
        if !scale.is_finite() || scale <= 0.0 {
            bail!("scale must be positive");
        }
        let page = self.page(index)?;
        let b = page.bounds()?;
        expected_device_size((b.x1 - b.x0) as f64, (b.y1 - b.y0) as f64, scale as f64)?;
        let pm = page
            .to_pixmap(
                &Matrix::new_scale(scale, scale),
                &Colorspace::device_rgb(),
                false,
                false,
            )
            .with_context(|| format!("failed to render page {}", index + 1))?;
        let (w, h) = (pm.width(), pm.height());
        if w == 0 || h == 0 {
            bail!("renderer produced an empty bitmap for page {}", index + 1);
        }
        Ok((pm.samples().to_vec(), w, h, pm.stride() as usize, pm.n()))
    }

    /// Render with the engine's own rasterizer (Phase 3): page content →
    /// `Interp` in device space → RGB over white. Exotic filters and
    /// device-size overflow error out — callers fall back to MuPDF.
    pub fn render_engine_rgb(&self, index: usize, scale: f64) -> Result<(Vec<u8>, u32, u32)> {
        let engine = self.engine.as_ref().context("engine unavailable")?;
        let m = engine.page_metrics(index as u64)?;
        if !(scale.is_finite() && scale > 0.0) {
            bail!("scale must be positive");
        }
        let [x0, y0, x1, y1] = m.box_user;
        let s = scale * m.user_unit;
        if !(s.is_finite() && s > 0.0) {
            bail!("non-finite user→device scale");
        }
        // User→device matrix per /Rotate (clockwise), y flip included:
        // device_x = a*x + c*y + e, device_y = b*x + d*y + f.
        let (mat, w_pt, h_pt) = match m.rotate {
            0 => (
                [s, 0.0, 0.0, -s, -x0 * s, y1 * s],
                (x1 - x0) * s,
                (y1 - y0) * s,
            ),
            90 => (
                [0.0, s, -s, 0.0, y1 * s, -x0 * s],
                (y1 - y0) * s,
                (x1 - x0) * s,
            ),
            180 => (
                [-s, 0.0, 0.0, s, x1 * s, -y0 * s],
                (x1 - x0) * s,
                (y1 - y0) * s,
            ),
            270 => (
                [0.0, -s, s, 0.0, -y0 * s, x1 * s],
                (y1 - y0) * s,
                (x1 - x0) * s,
            ),
            r => bail!("unsupported /Rotate {r}"),
        };
        let w_px = (w_pt.round() as i64).clamp(1, i64::from(u32::MAX)) as u32;
        let h_px = (h_pt.round() as i64).clamp(1, i64::from(u32::MAX)) as u32;
        if (w_px as u64) * (h_px as u64) > MAX_ENGINE_RENDER_PX {
            bail!("engine render exceeds the device-pixel budget");
        }
        let content = engine.page_contents(index as u64)?;
        // Display prints the exact round-trip decimal — no precision loss.
        let head = format!(
            "{} {} {} {} {} {} cm\n",
            mat[0], mat[1], mat[2], mat[3], mat[4], mat[5]
        );
        let mut stream = head.into_bytes();
        stream.extend_from_slice(&content);
        let shadings = engine.page_shadings(index as u64)?;
        let img = tinta_engine::raster::interp::Interp::with_shadings(w_px, h_px, &shadings)
            .run(&stream)?;
        Ok((img.data, img.width, img.height))
    }

    /// Arena render selection (Phase 3): engine-first when MuPDF is hostile
    /// (huge/degenerate page trees) or the content sticks to operators the v1
    /// interpreter paints (no shadings/inline images/text/transparency/
    /// XObjects); otherwise MuPDF-first (its AA, text and shadings are
    /// better) with the engine as fallback. Each direction falls back to the
    /// other on error.
    pub fn render_arena_rgb(
        &self,
        index: usize,
        scale: f32,
    ) -> Result<(Vec<u8>, u32, u32, usize, u8)> {
        let engine_first = match &self.engine {
            Some(e) => {
                if e.page_count().unwrap_or(0) > ARENA_ENGINE_FIRST_PAGES {
                    true
                } else {
                    match e.page_contents(index as u64) {
                        Ok(content) => !content_uses_engine_gaps(&content),
                        Err(_) => false, // engine can't read it → MuPDF
                    }
                }
            }
            None => false,
        };
        let mupdf = || self.render_rgb_scale(index, scale);
        let engine = || {
            self.render_engine_rgb(index, scale as f64)
                .map(|(d, w, h)| (d, w, h, (w as usize) * 3, 3))
        };
        if engine_first {
            match engine() {
                Ok(r) => Ok(r),
                Err(_) => mupdf(),
            }
        } else {
            match mupdf() {
                Ok(r) => Ok(r),
                Err(_) => engine(),
            }
        }
    }

    fn render_pixmap(
        &self,
        page: &Page,
        scale: f32,
        index: usize,
        alpha: bool,
    ) -> Result<(Vec<u8>, u32, u32)> {
        if !scale.is_finite() || scale <= 0.0 {
            bail!("scale must be positive");
        }
        let b = page.bounds()?;
        expected_device_size((b.x1 - b.x0) as f64, (b.y1 - b.y0) as f64, scale as f64)?;
        let pm = page
            .to_pixmap(
                &Matrix::new_scale(scale, scale),
                &Colorspace::device_rgb(),
                alpha,
                false,
            )
            .with_context(|| format!("failed to render page {}", index + 1))?;
        let (w, h) = (pm.width(), pm.height());
        if w == 0 || h == 0 {
            bail!("renderer produced an empty bitmap for page {}", index + 1);
        }
        Ok((pm.samples().to_vec(), w, h))
    }

    /// Document outline (bookmarks), flattened depth-first.
    pub fn outline(&self) -> Vec<OutlineItem> {
        // Depth and breadth guards: malformed PDFs must not hang the UI.
        fn walk(items: &[Outline], depth: usize, budget: &mut usize, out: &mut Vec<OutlineNode>) {
            if depth > 32 {
                return;
            }
            for it in items {
                if *budget == 0 {
                    return;
                }
                *budget -= 1;
                let page = it
                    .dest
                    .as_ref()
                    .map(|d| d.loc.page_number as usize)
                    .unwrap_or(0);
                let mut node = OutlineNode {
                    title: it.title.clone(),
                    page,
                    children: Vec::new(),
                };
                walk(&it.down, depth + 1, budget, &mut node.children);
                out.push(node);
            }
        }

        let mut budget = 5000usize;
        let mut nodes = Vec::new();
        if let Ok(items) = self.doc.outlines() {
            walk(&items, 0, &mut budget, &mut nodes);
        }
        flatten(&nodes)
    }

    /// Full text of a page ("" when the page has no text layer).
    pub fn page_text(&self, index: usize) -> Result<String> {
        Ok(self.page(index)?.text(TextExtractOptions::default())?)
    }

    /// Case-insensitive search on one page; `whole_word` restricts matches to
    /// whole words. Returns the bounding box (PDF points) of every matched
    /// span, capped at `MAX_HITS` per page.
    pub fn search_page(&self, index: usize, query: &str, whole_word: bool) -> Result<Vec<PdfQuad>> {
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let page = self.page(index)?;
        let b = page.bounds()?;
        let h = b.y1 - b.y0;
        let pat: Vec<char> = query.chars().map(fold).collect();
        let tp = page.to_text_page(TextPageFlags::empty())?;
        let st = tp.structured();
        let mut out: Vec<PdfQuad> = Vec::new();
        'blocks: for block in &st.blocks {
            let TextBlockContent::Text { lines } = &block.content else {
                continue;
            };
            for line in lines {
                let chars: Vec<char> = line.chars.iter().map(|c| fold(c.ch)).collect();
                let mut start = 0;
                while let Some(i) = find_sub(&chars, &pat, start) {
                    let end = i + pat.len();
                    if whole_word {
                        let ok = (i == 0 || !chars[i - 1].is_alphanumeric())
                            && (end == chars.len() || !chars[end].is_alphanumeric());
                        start = end;
                        if !ok {
                            continue;
                        }
                    }
                    // Union of the matched chars' device-space boxes.
                    let mut acc: Option<(f32, f32, f32, f32)> = None;
                    for c in &line.chars[i..end] {
                        let (x0, y0, x1, y1) = fz_bounds(&c.quad);
                        acc = Some(match acc {
                            None => (x0, y0, x1, y1),
                            Some((ax0, ay0, ax1, ay1)) => {
                                (ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1))
                            }
                        });
                    }
                    if let Some((x0, y0, x1, y1)) = acc {
                        // Device space (y down) -> PDF space (y up).
                        out.push(PdfQuad {
                            left: x0,
                            right: x1,
                            bottom: h - y1,
                            top: h - y0,
                        });
                    }
                    start = end;
                    if out.len() >= MAX_HITS {
                        break 'blocks;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Text of all characters whose bounds intersect `rect` (selection).
    pub fn text_in_rect(&self, index: usize, rect: PdfQuad) -> Result<String> {
        let page = self.page(index)?;
        let b = page.bounds()?;
        let h = b.y1 - b.y0;
        let tp = page.to_text_page(TextPageFlags::empty())?;
        let st = tp.structured();
        let mut out = String::new();
        for block in &st.blocks {
            let TextBlockContent::Text { lines } = &block.content else {
                continue;
            };
            for line in lines {
                for c in &line.chars {
                    let (x0, y0, x1, y1) = fz_bounds(&c.quad);
                    let top = h - y0;
                    let bottom = h - y1;
                    if x0 < rect.right && x1 > rect.left && bottom < rect.top && top > rect.bottom {
                        out.push(c.ch);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::expected_device_size;

    #[test]
    fn accepts_normal_sizes() {
        // US Letter at scale 1.0 -> 612x792, well within caps.
        let (w, h) = expected_device_size(612.0, 792.0, 1.0).expect("sane");
        assert!((w - 612.0).abs() < 1e-6);
        assert!((h - 792.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_zero_and_negative() {
        assert!(expected_device_size(0.0, 792.0, 1.0).is_err());
        assert!(expected_device_size(612.0, -1.0, 1.0).is_err());
        assert!(expected_device_size(612.0, 792.0, 0.0).is_err());
        assert!(expected_device_size(612.0, 792.0, -2.0).is_err());
    }

    #[test]
    fn rejects_non_finite() {
        assert!(expected_device_size(f64::NAN, 792.0, 1.0).is_err());
        assert!(expected_device_size(612.0, f64::INFINITY, 1.0).is_err());
        assert!(expected_device_size(612.0, 792.0, f64::NAN).is_err());
        assert!(expected_device_size(612.0, 792.0, f64::INFINITY).is_err());
    }

    #[test]
    fn rejects_absurd_babel_zoom() {
        // babel zoom x10^20: 612pt * 1e20 overflows the per-side cap.
        assert!(expected_device_size(612.0, 792.0, 1e20).is_err());
        // abismo UserUnit page: 1.08e9 pt at scale 1 already exceeds a side.
        assert!(expected_device_size(1.08e9, 1.08e9, 1.0).is_err());
    }

    #[test]
    fn rejects_total_pixel_overflow() {
        // Both sides under the per-side cap (512000 <= 2^20) but the product
        // (2.6e11) exceeds MAX_RENDER_PIXELS (2^28).
        assert!(expected_device_size(1000.0, 1000.0, 512.0).is_err());
    }
}
