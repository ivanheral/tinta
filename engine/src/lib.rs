//! `tinta-engine`: lazy, iterative PDF parsing for `tinta`.
//!
//! Design goals (see docs/ARCHITECTURE.md):
//! - O(1) open: locate `startxref`, parse the xref chain, read `/Count`.
//!   No object streams, page trees or outlines are touched at open.
//! - Iterative everywhere: `/Pages` trees, `/Prev` chains, `/Parent`
//!   inheritance walks use explicit loops and visited sets — a million-level
//!   degenerate tree must not grow the stack.
//! - Zero-copy where possible: the file is mmap'd; objects borrow from it.
//! - Bounded memory: object-stream decompression is LRU-cached by bytes.
//!
//! This crate is pure Rust (MIT OR Apache-2.0) and knows nothing about
//! MuPDF; `tinta` falls back to MuPDF for features the engine does not
//! implement yet (rendering, fonts, images...).

pub mod content;
pub mod decompress;
pub mod error;
pub mod file;
pub mod font;
pub mod gstate;
pub mod lex;
pub mod ocg;
pub mod pages;
pub mod pattern;
pub mod raster;
pub mod shade;
pub mod store;
pub mod xobject;
pub mod xref;

use std::cell::RefCell;
use std::path::Path;

use error::Result;
use file::FileData;
use pages::PageMetrics;
use store::{StmCache, Store};
use xref::Xref;

/// An opened PDF document: mmap'd bytes + merged xref + object-stream cache.
pub struct Doc {
    data: FileData,
    xref: Xref,
    cache: RefCell<StmCache>,
}

impl Doc {
    /// Open a PDF: `startxref` + xref chain + `/Count`. Nothing else.
    pub fn open(path: &Path) -> Result<Self> {
        let data = FileData::open(path)?;
        let bytes = data.as_slice();
        let sx = file::find_startxref(bytes)?;
        let xref = Xref::load(bytes, sx)?;
        Ok(Self {
            data,
            xref,
            // Object-stream cache. The budget is a cap, not a pre-allocation:
            // normal PDFs touch a handful of streams and stay tiny. Pathological
            // page trees (infinito: ~2228 streams, ~1 GB decompressed) fit
            // comfortably in 1 GiB without thrashing.
            cache: RefCell::new(StmCache::new(1024 * 1024 * 1024)),
        })
    }

    /// Borrowable object-store view.
    pub fn store(&self) -> Store<'_> {
        Store::new(self.data.as_slice(), &self.xref, &self.cache)
    }

    /// Total page count (O(1): root `/Pages` `/Count`).
    pub fn page_count(&self) -> Result<u64> {
        let store = self.store();
        pages::page_count(&store)
    }

    /// Object number of page `idx` (iterative descent).
    pub fn page_obj(&self, idx: u64) -> Result<u32> {
        let store = self.store();
        pages::page_obj(&store, idx)
    }

    /// Page geometry in points with `/Rotate` applied (iterative).
    pub fn page_metrics(&self, idx: u64) -> Result<PageMetrics> {
        let store = self.store();
        pages::page_metrics(&store, idx)
    }

    /// All page data needed for rendering resolved in ONE tree descent.
    pub fn page_bundle(&self, idx: u64) -> Result<PageBundle> {
        let store = self.store();
        let visit = pages::visit_page(&store, idx)?;
        let content = content::page_contents(&store, visit.page_obj)?;
        let oc_cfg = ocg::OcConfig::from_catalog(&store)?;
        let (shadings, xobjects, gstates, fonts, images, patterns, oc_props) =
            match visit.resources.as_ref() {
                Some(res) => (
                    shade::shadings_from_res(&store, res)?,
                    xobject::xobjects_from_res(&store, res)?,
                    gstate::gstates_from_res(&store, res, 0)?,
                    font::fonts_from_res(&store, res)?,
                    xobject::images_from_res(&store, res)?,
                    pattern::patterns_from_res(&store, res)?,
                    ocg::properties_from_res(&store, res, &oc_cfg)?,
                ),
                None => (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
            };
        Ok(PageBundle {
            metrics: visit.metrics,
            tree_depth: visit.depth,
            has_annotations: visit.has_annotations,
            content,
            shadings,
            xobjects,
            gstates,
            fonts,
            images,
            patterns,
            oc_props,
        })
    }

    /// Object at `num`, for callers that need raw objects.
    pub fn get_object(&self, num: u32) -> Result<Option<lex::Val<'_>>> {
        let store = self.store();
        store.get(num)
    }

    /// Raw content-stream bytes of page `idx` (decoded), for the rasterizer.
    pub fn page_contents(&self, idx: u64) -> Result<Vec<u8>> {
        let store = self.store();
        let pn = pages::page_obj(&store, idx)?;
        content::page_contents(&store, pn)
    }

    /// The page's `/Resources/Shading` entries, resolved and compiled
    /// (type-1/type-4 only; empty when the page declares none).
    pub fn page_shadings(&self, idx: u64) -> Result<Vec<shade::Shading>> {
        let store = self.store();
        let obj = pages::page_obj(&store, idx)?;
        shade::page_shadings(&store, obj)
    }

    /// The page's `/Resources/XObject` entries of subtype `/Form` (no
    /// `/Group`), resolved for recursive `Do` rendering. Image XObjects and
    /// transparency groups are omitted — `Do` on them falls back to MuPDF.
    pub fn page_xobjects(&self, idx: u64) -> Result<Vec<xobject::XObject>> {
        let store = self.store();
        let obj = pages::page_obj(&store, idx)?;
        xobject::page_xobjects(&store, obj)
    }

    /// The page's `/Resources/ExtGState` entries, resolved for the `gs`
    /// operator (alpha, blend mode, soft mask).
    pub fn page_gstates(&self, idx: u64) -> Result<Vec<gstate::ExtGState>> {
        let store = self.store();
        let obj = pages::page_obj(&store, idx)?;
        gstate::page_gstates(&store, obj)
    }

    /// The page's `/Resources/Font` entries the engine can rasterise
    /// (embedded TrueType subsets), as `(name, font)` pairs for `Tf`.
    /// Base-14 / non-embedded fonts are omitted: `Tf` on them errors and the
    /// caller falls back to MuPDF.
    pub fn page_fonts(&self, idx: u64) -> Result<Vec<(Vec<u8>, font::Font)>> {
        let store = self.store();
        let obj = pages::page_obj(&store, idx)?;
        font::page_fonts(&store, obj)
    }

    /// The page's `/Resources/XObject` entries of subtype `/Image` that the
    /// engine can stream-paint (DeviceRGB/DeviceGray, 8 bpc, raw or single
    /// stage Flate, no masks). Image data stays on disk: the painter streams
    /// it row-band by row-band at `Do` time.
    pub fn page_images(&self, idx: u64) -> Result<Vec<xobject::ImageX>> {
        let store = self.store();
        let obj = pages::page_obj(&store, idx)?;
        xobject::page_images(&store, obj)
    }

    /// The page's `/Resources/Pattern` tiling pattern entries.
    pub fn page_patterns(&self, idx: u64) -> Result<Vec<(Vec<u8>, pattern::Pattern)>> {
        let store = self.store();
        let obj = pages::page_obj(&store, idx)?;
        pattern::page_patterns(&store, obj)
    }

    /// Resolve a single object as a Form XObject (decoded content plus
    /// `/Matrix`/`/BBox`), for soft-mask `/G` sources referenced by object
    /// number. `None` when the object is absent or not a `/Form` stream.
    pub fn resolve_form(&self, obj: u32) -> Result<Option<xobject::XObject>> {
        let store = self.store();
        xobject::resolve_form(&store, obj)
    }
}

/// Single-descent bundle of everything needed to render page `idx`.
pub struct PageBundle {
    pub metrics: PageMetrics,
    pub tree_depth: u64,
    pub has_annotations: bool,
    pub content: Vec<u8>,
    pub shadings: Vec<shade::Shading>,
    pub xobjects: Vec<xobject::XObject>,
    pub gstates: Vec<gstate::ExtGState>,
    pub fonts: Vec<(Vec<u8>, font::Font)>,
    pub images: Vec<xobject::ImageX>,
    pub patterns: Vec<(Vec<u8>, pattern::Pattern)>,
    pub oc_props: Vec<(Vec<u8>, Option<bool>)>,
}

/// Convenience: open + page count in one call, mapping errors to a string.
pub fn open_page_count(path: &Path) -> std::result::Result<u64, String> {
    Doc::open(path)
        .and_then(|d| d.page_count())
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    // Integration-style tests live in tests/engine.rs.
    use crate::error::Error;

    #[test]
    fn error_display() {
        let e = Error("boom".into());
        assert_eq!(e.to_string(), "tinta-engine: boom");
    }
}
