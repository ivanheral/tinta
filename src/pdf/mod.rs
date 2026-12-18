//! PDF engine wrapper around PDFium (via `pdfium-render`).
//!
//! PDFium is BSD-3-Clause licensed (same engine as Chromium), compatible with
//! the MIT license of this repository. The native library is bound at runtime:
//! we look for a bundled/prebuilt library first and fall back to a system one.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{bail, Context as _, Result};
use pdfium_render::prelude::*;

use crate::outline::{flatten, OutlineItem, OutlineNode};

/// Process-wide PDFium anchor.
///
/// `Pdfium` contains raw pointers (`!Sync`), but the crate's `thread_safe`
/// feature marshals every library call through a lock, and we only ever share
/// `&Pdfium` — so a `Sync` wrapper is sound here. Keeping one handle alive
/// for the whole process also guarantees the library outlives every
/// `PdfDocument` (its `Drop` detaches only when the last handle goes away).
struct SyncPdfium(Pdfium);
unsafe impl Sync for SyncPdfium {}

static PDFIUM: OnceLock<SyncPdfium> = OnceLock::new();

/// Get the process-wide PDFium handle, binding on first use.
///
/// Concurrent first-use is safe: losers of the race see
/// `AlreadyInitialized` and wait for the winner's anchor.
fn pdfium() -> Result<&'static Pdfium> {
    loop {
        if let Some(s) = PDFIUM.get() {
            return Ok(&s.0);
        }
        match bind_pdfium() {
            Ok(p) => {
                let _ = PDFIUM.set(SyncPdfium(p));
                if let Some(s) = PDFIUM.get() {
                    return Ok(&s.0);
                }
            }
            Err(err) => {
                let rival_won = err.chain().any(|e| {
                    matches!(
                        e.downcast_ref::<PdfiumError>(),
                        Some(PdfiumError::PdfiumLibraryBindingsAlreadyInitialized)
                    )
                });
                if rival_won {
                    std::thread::sleep(Duration::from_millis(25));
                    continue;
                }
                return Err(err);
            }
        }
    }
}

/// Cap on search hits collected per page.
const MAX_HITS: usize = 5000;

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
    fn from_quad_points(q: PdfQuadPoints) -> Self {
        Self {
            left: q.left().value,
            bottom: q.bottom().value,
            right: q.right().value,
            top: q.top().value,
        }
    }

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

/// A loaded PDF document.
///
/// The PDFium library lifetime is anchored process-wide (`pdfium()`), so the
/// document never outlives the library that created it.
pub struct PdfDoc {
    doc: PdfDocument<'static>,
    source: PathBuf,
}

/// `PdfDocument<'a>` ties its lifetime to the `&Pdfium` borrow used for
/// loading, but owns *all* of its data (document handle, type-erased reader,
/// buffers); the `'a` is only a `PhantomData` marker, and the PDFium
/// bindings live in a process-wide `OnceCell`. Erasing the lifetime is
/// therefore sound.
fn erase_lifetime<'a>(doc: PdfDocument<'a>) -> PdfDocument<'static> {
    // SAFETY: see comment above — no borrowed data exists inside PdfDocument.
    unsafe { std::mem::transmute(doc) }
}

impl PdfDoc {
    /// Open a PDF file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let pdfium = pdfium()?;
        // The lifetime of the document is tied to the `&pdfium` borrow; erase
        // it (see `erase_lifetime`) so the borrow ends before we move `pdfium`.
        let doc = erase_lifetime(
            pdfium
                .load_pdf_from_file(&path, None)
                .with_context(|| format!("failed to load PDF: {}", path.display()))?,
        );
        Ok(Self { doc, source: path })
    }

    pub fn source(&self) -> &Path {
        &self.source
    }

    pub fn page_count(&self) -> usize {
        self.doc.pages().len().max(0) as usize
    }

    /// Page dimensions in PDF points (1/72 inch).
    pub fn page_size_pt(&self, index: usize) -> Result<(f64, f64)> {
        let page = self.page(index)?;
        Ok((page.width().value as f64, page.height().value as f64))
    }

    pub fn page(&self, index: usize) -> Result<PdfPage<'_>> {
        self.doc
            .pages()
            .get(index as i32)
            .with_context(|| format!("page {} out of range", index + 1))
    }

    /// Render a page to RGBA8 pixels, scaled so the page is `target_width_px`
    /// pixels wide. Returns (pixels, width, height).
    pub fn render_rgba(&self, index: usize, target_width_px: u32) -> Result<(Vec<u8>, u32, u32)> {
        let page = self.page(index)?;
        if target_width_px == 0 {
            bail!("target width must be positive");
        }
        let config = PdfRenderConfig::new().set_target_width(target_width_px as i32);
        let bitmap = page
            .render_with_config(&config)
            .with_context(|| format!("failed to render page {}", index + 1))?;
        let pixels = bitmap.as_rgba_bytes();
        let (w, h) = (bitmap.width(), bitmap.height());
        if w <= 0 || h <= 0 {
            bail!("renderer produced an empty bitmap for page {}", index + 1);
        }
        Ok((pixels, w as u32, h as u32))
    }

    /// Document outline (bookmarks), flattened depth-first.
    pub fn outline(&self) -> Vec<OutlineItem> {
        // Depth and breadth guards: malformed PDFs must not hang the UI.
        fn walk(
            bm: &PdfBookmark<'_>,
            depth: usize,
            budget: &mut usize,
            out: &mut Vec<OutlineNode>,
        ) {
            if depth > 32 || *budget == 0 {
                return;
            }
            *budget -= 1;
            let title = bm.title().unwrap_or_default();
            let page = bm
                .destination()
                .and_then(|d| d.page_index().ok())
                .map(|i| i.max(0) as usize)
                .unwrap_or(0);
            let mut node = OutlineNode {
                title,
                page,
                children: Vec::new(),
            };
            let mut child = bm.first_child();
            while let Some(c) = child {
                walk(&c, depth + 1, budget, &mut node.children);
                child = c.next_sibling();
            }
            out.push(node);
        }

        let mut budget = 5000usize;
        let mut nodes = Vec::new();
        // pdfium-render's `root()` is the first top-level bookmark (not the
        // /Outlines dict), so walk the sibling chain starting from it.
        let mut bm = self.doc.bookmarks().root();
        while let Some(b) = bm {
            walk(&b, 0, &mut budget, &mut nodes);
            bm = b.next_sibling();
        }
        flatten(&nodes)
    }

    /// Full text of a page ("" when the page has no text layer).
    pub fn page_text(&self, index: usize) -> Result<String> {
        Ok(self.page(index)?.text()?.all())
    }

    /// Case-insensitive search on one page. Returns the bounding box of
    /// every matched span, in PDF points. Capped at `MAX_HITS` per page.
    pub fn search_page(&self, index: usize, query: &str, whole_word: bool) -> Result<Vec<PdfQuad>> {
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let page = self.page(index)?;
        let text = page.text()?;
        let options = PdfSearchOptions::new()
            .match_case(false)
            .match_whole_word(whole_word);
        let search = text.search(query, &options)?;
        let mut out = Vec::new();
        while let Some(segment) = search.find_next() {
            for seg in segment.iter() {
                let bounds = seg.bounds();
                out.push(PdfQuad::from_quad_points(bounds.to_quad_points()));
            }
            if out.len() >= MAX_HITS {
                break;
            }
        }
        Ok(out)
    }

    /// Text of all characters whose bounds intersect `rect` (selection).
    ///
    /// Filters per-character bounds directly: `chars_inside_rect` uses a
    /// coarse center-point heuristic that drops characters at the edges.
    pub fn text_in_rect(&self, index: usize, rect: PdfQuad) -> Result<String> {
        let page = self.page(index)?;
        let text = page.text()?;
        let mut out = String::new();
        for ch in text.chars().iter() {
            if let Ok(b) = ch.tight_bounds() {
                let q = b.to_quad_points();
                let intersects = q.left().value < rect.right
                    && q.right().value > rect.left
                    && q.bottom().value < rect.top
                    && q.top().value > rect.bottom;
                if intersects {
                    if let Some(c) = ch.unicode_char() {
                        out.push(c);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Platform-specific shared library file name of PDFium.
fn pdfium_lib_name() -> &'static str {
    if cfg!(windows) {
        "pdfium.dll"
    } else if cfg!(target_os = "macos") {
        "libpdfium.dylib"
    } else {
        "libpdfium.so"
    }
}

/// Candidate locations for a bindable PDFium library, in priority order:
/// 1. `$FOLIO_PDFIUM` (explicit override)
/// 2. next to the executable
/// 3. `<exe>/../../third_party/pdfium` (dev layout: target/<profile>/..)
/// 4. current working directory and its `third_party/pdfium`
fn candidate_paths() -> Vec<PathBuf> {
    let lib = pdfium_lib_name();
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("FOLIO_PDFIUM") {
        out.push(PathBuf::from(p));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join(lib));
            out.push(dir.join("../../third_party/pdfium").join(lib));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        out.push(cwd.join(lib));
        out.push(cwd.join("third_party/pdfium").join(lib));
    }
    out
}

/// Bind to PDFium: try bundled locations first, then the system library.
fn bind_pdfium() -> Result<Pdfium> {
    for path in candidate_paths() {
        if path.is_file() {
            if let Ok(bindings) = Pdfium::bind_to_library(&path) {
                return Ok(Pdfium::new(bindings));
            }
        }
    }
    Pdfium::bind_to_system_library()
        .context(
            "PDFium library not found. Run `scripts/fetch-pdfium.sh` (or set FOLIO_PDFIUM) \
             to place it in third_party/pdfium/",
        )
        .map(Pdfium::new)
}
