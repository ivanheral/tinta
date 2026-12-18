//! PDF engine wrapper around PDFium (via `pdfium-render`).
//!
//! PDFium is BSD-3-Clause licensed (same engine as Chromium), compatible with
//! the MIT license of this repository. The native library is bound at runtime:
//! we look for a bundled/prebuilt library first and fall back to a system one.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _, Result};
use pdfium_render::prelude::*;

/// A loaded PDF document.
pub struct PdfDoc {
    // NOTE: field order matters — `doc` must be dropped (closing the document
    // handle) BEFORE `pdfium`, whose `Drop` detaches/destroys the whole
    // library (thread_safe feature refcount). Reversing this crashes on exit.
    doc: PdfDocument<'static>,
    /// Keeps the PDFium runtime attached while the document is alive.
    /// Never read directly.
    #[allow(dead_code)]
    pdfium: Pdfium,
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
        let pdfium = bind_pdfium()?;
        // The lifetime of the document is tied to the `&pdfium` borrow; erase
        // it (see `erase_lifetime`) so the borrow ends before we move `pdfium`.
        let doc = erase_lifetime(
            pdfium
                .load_pdf_from_file(&path, None)
                .with_context(|| format!("failed to load PDF: {}", path.display()))?,
        );
        Ok(Self {
            pdfium,
            doc,
            source: path,
        })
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