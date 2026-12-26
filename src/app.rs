//! Application state and egui integration (Phase 1: MVP).
//!
//! Continuous scroll + book mode with page virtualization (only visible
//! pages are rendered, LRU texture cache), outline panel, incremental
//! search with highlighting, drag selection, vim-style keys and themes.
//!
//! egui 0.38 note: `eframe::App` splits work in `logic()` (input/state, gets
//! the `Context`) and `ui()` (painting, gets a root `&mut Ui`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc;

use eframe::egui;

use crate::config::{self, AppState};
use crate::input;
use crate::layout::{self, Layout, PageBox, ViewMode, Zoom};
use crate::outline::OutlineItem;
use crate::pdf::{PdfDoc, PdfQuad};
use crate::search::{Hit, SearchState};
use crate::theme::Theme;
use crate::ui;

/// Logical px between stacked pages.
const PAGE_GAP: f32 = 16.0;
/// Total RGBA bytes kept in the texture cache.
const TEX_BUDGET: usize = 256 * 1024 * 1024;
/// Hard cap on cached page textures.
const MAX_CACHED: usize = 24;
/// Cap rendered full-page texture width; beyond this viewport tiling takes over.
const MAX_TEX_W: u32 = 4096;
/// Cap on the sparse page-size cache for huge documents.
const SIZE_CACHE_CAP: usize = 2048;
/// Tile size alignment for high-zoom cropped renders (reduces re-renders while panning).
const HIGH_ZOOM_QUANT: i32 = 128;
/// Pages text-scanned per frame while searching (keeps UI responsive).
const SCAN_PER_FRAME: usize = 6;
/// Scroll distance of j/k in continuous mode.
const LINE_SCROLL: f32 = 32.0;
/// Zoom limits (percent).
const ZOOM_MIN: f64 = 25.0;
const ZOOM_MAX: f64 = 800.0;
/// Viewport fraction kept above a jumped-to page/hit.
const GOTO_CENTER_FRACTION: f32 = 0.35;
/// Documents up to this page count are laid out whole (dense size scan at
/// open). Larger ones switch to lazy windowed layout (Phase 1b): a full
/// size scan is quadratic on degenerate page trees (1M-page monsters).
const LAZY_THRESHOLD: usize = 4096;
/// Pages size-scanned at open for lazy documents (seed for the default).
const LAZY_SEED: usize = 64;
/// Pages laid out on each side of the current page in lazy mode.
const LAZY_MARGIN: usize = 24;
/// Minimum frames between two scroll-driven state writes (~2 s at 60 fps).
const PERSIST_DEBOUNCE: u64 = 120;

struct CachedPage {
    texture: egui::TextureHandle,
    bytes: usize,
    used: u64,
}

type RenderKey = (usize, u32, bool, Option<(i32, i32, u32, u32)>);

struct RenderReq {
    doc_gen: u64,
    page: usize,
    target_w: u32,
    night: bool,
    crop: Option<(i32, i32, u32, u32)>,
}

struct RenderRes {
    doc_gen: u64,
    key: RenderKey,
    pixels: Vec<u8>,
    w: u32,
    h: u32,
    error: Option<String>,
}

enum WorkerCmd {
    Open(u64, PathBuf),
    Render(RenderReq),
}

struct RenderWorker {
    tx: mpsc::Sender<WorkerCmd>,
    rx: mpsc::Receiver<RenderRes>,
}

impl RenderWorker {
    fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (res_tx, res_rx) = mpsc::channel::<RenderRes>();
        std::thread::spawn(move || {
            let mut cur_gen = 0u64;
            let mut cur_doc: Option<PdfDoc> = None;
            while let Ok(first_cmd) = cmd_rx.recv() {
                let mut batch = vec![first_cmd];
                while let Ok(next) = cmd_rx.try_recv() {
                    batch.push(next);
                }
                let mut pending: Vec<RenderReq> = Vec::new();
                for cmd in batch {
                    match cmd {
                        WorkerCmd::Open(gen, path) => {
                            cur_gen = gen;
                            cur_doc = PdfDoc::open(&path).ok();
                            pending.clear();
                        }
                        WorkerCmd::Render(req) => {
                            if req.doc_gen == cur_gen {
                                pending.push(req);
                            }
                        }
                    }
                }
                for req in pending {
                    if req.doc_gen != cur_gen {
                        continue;
                    }
                    let key = (req.page, req.target_w, req.night, req.crop);
                    let res = match cur_doc.as_ref() {
                        Some(doc) => match req.crop {
                            Some(c) => doc.render_region_rgba(req.page, req.target_w, c),
                            None => doc.render_rgba(req.page, req.target_w),
                        },
                        None => Err(anyhow::anyhow!("no document loaded on render worker")),
                    };
                    let msg = match res {
                        Ok((mut pixels, w, h)) => {
                            if req.night {
                                apply_night_filter(&mut pixels);
                            }
                            RenderRes {
                                doc_gen: req.doc_gen,
                                key,
                                pixels,
                                w,
                                h,
                                error: None,
                            }
                        }
                        Err(e) => RenderRes {
                            doc_gen: req.doc_gen,
                            key,
                            pixels: Vec::new(),
                            w: 0,
                            h: 0,
                            error: Some(e.to_string()),
                        },
                    };
                    if res_tx.send(msg).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                }
            }
        });
        Self {
            tx: cmd_tx,
            rx: res_rx,
        }
    }
}

/// Hue-preserving luminance inversion for Night reading mode.
fn apply_night_filter(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let shift = 255 - (mx + mn);
        let ir = (r + shift).clamp(0, 255);
        let ig = (g + shift).clamp(0, 255);
        let ib = (b + shift).clamp(0, 255);
        px[0] = (24 + (ir * 204) / 255) as u8;
        px[1] = (24 + (ig * 204) / 255) as u8;
        px[2] = (24 + (ib * 204) / 255) as u8;
    }
}

/// Active text selection: PDF-point rectangle on one page + extracted text.
struct Selection {
    page: usize,
    quad: PdfQuad,
    text: String,
}

/// In-progress drag selection.
#[derive(Clone, Copy)]
struct Drag {
    page: usize,
    start: (f32, f32), // PDF points
}

pub struct TintaApp {
    doc: Option<PdfDoc>,
    /// Page count (engine/MuPDF; O(1) for the engine).
    page_count: usize,
    /// Whole-document page sizes in PDF points — filled at open only for
    /// documents up to LAZY_THRESHOLD pages (dense, exact).
    page_sizes: Vec<(f64, f64)>,
    /// Lazy document sizes: seeded at open (first LAZY_SEED pages), then
    /// filled on demand as pages become visible. Sparse for huge docs.
    size_cache: HashMap<usize, (f64, f64)>,
    /// Fallback page size (average of the seed scan, else US Letter).
    default_size: (f64, f64),
    /// Sizes aligned with the current layout boxes (window-local).
    view_sizes: Vec<(f64, f64)>,
    error: Option<String>,

    mode: ViewMode,
    zoom: Zoom,
    theme: Theme,
    applied_theme: Option<Theme>,

    /// Topmost visible page (continuous) / left page of the spread (book).
    page_index: usize,
    scroll_y: f32,
    viewport_h: f32,
    viewport_w: f32,
    /// One-shot scroll requests: (page, optional quad to center on).
    pending_goto: Option<(usize, Option<PdfQuad>)>,
    /// Offset forced into the ScrollArea for exactly one frame.
    force_scroll: Option<f32>,
    /// Last computed layout (used by pointer mapping in `logic`).
    layout: Option<Layout>,
    /// Screen position of the content origin, and of the scroll viewport.
    content_origin: Option<egui::Pos2>,
    content_rect: Option<egui::Rect>,

    cache: HashMap<RenderKey, CachedPage>,
    inflight: HashSet<RenderKey>,
    worker: Option<RenderWorker>,
    doc_gen: u64,
    clock: u64,
    /// Frame of the last state write (debounces the scroll hot path).
    last_persist: u64,

    outline: Vec<OutlineItem>,
    /// Lazy outline: MuPDF's `outlines()` is only walked when the panel is
    /// first opened. Eager loading made `open()` cost seconds on the 1M-marker
    /// `infinito` monster; the panel is closed by default, so defer it.
    outline_loaded: bool,
    show_outline: bool,
    search: SearchState,
    selection: Option<Selection>,
    drag: Option<Drag>,
    was_pressed: bool,
    last_interact: Option<egui::Pos2>,
    /// Frame of the last lowercase `g` press (for `gg`).
    g_clock: u64,

    hint: Option<String>,
    hint_until: u64,

    /// Status-bar "go to page" input.
    jump: String,
    fullscreen: bool,
    last_title: Option<String>,

    state: AppState,
    state_path: Option<PathBuf>,
}

/// Parsed command-line options.
#[derive(Default)]
pub struct CliOpts {
    pub path: Option<PathBuf>,
    pub page: Option<usize>,
    pub zoom: Option<f64>,
    pub theme: Option<Theme>,
}

impl TintaApp {
    /// Build the app, optionally opening a PDF passed on the CLI.
    /// Falls back to the persistent "last file" when no argument is given.
    pub fn bootstrap(opts: CliOpts) -> anyhow::Result<Self> {
        let state_path = config::default_state_path();
        let state = match &state_path {
            Some(p) => config::load_from(p)?,
            None => AppState::default(),
        };

        let mut app = Self {
            doc: None,
            page_count: 0,
            page_sizes: Vec::new(),
            size_cache: HashMap::new(),
            default_size: (612.0, 792.0),
            view_sizes: Vec::new(),
            error: None,
            mode: state.view_mode,
            zoom: Zoom::FitWidth,
            theme: state.theme,
            applied_theme: None,
            page_index: 0,
            scroll_y: 0.0,
            viewport_h: 0.0,
            viewport_w: 0.0,
            pending_goto: None,
            force_scroll: None,
            layout: None,
            content_origin: None,
            content_rect: None,
            cache: HashMap::new(),
            inflight: HashSet::new(),
            worker: None,
            doc_gen: 0,
            clock: 0,
            last_persist: 0,
            outline: Vec::new(),
            outline_loaded: false,
            show_outline: false,
            search: SearchState::default(),
            selection: None,
            drag: None,
            was_pressed: false,
            last_interact: None,
            g_clock: u64::MAX,
            hint: None,
            hint_until: 0,
            jump: String::new(),
            fullscreen: false,
            last_title: None,
            state,
            state_path,
        };

        let target = opts
            .path
            .clone()
            .or_else(|| app.state.last_file.as_deref().map(PathBuf::from));

        if let Some(path) = target {
            app.open(&path);
        } else {
            app.error =
                Some("No PDF opened. Usage: tinta [file.pdf] [--page N] [--zoom N] [--theme light|dark|sepia]".into());
        }
        if let Some(z) = opts.zoom {
            app.zoom = Zoom::Percent(z);
        }
        if let Some(t) = opts.theme {
            app.theme = t;
        }
        if let Some(p) = opts.page {
            app.goto_page(p.saturating_sub(1));
        }
        Ok(app)
    }

    /// Page size in points: dense table first, then lazy cache, then default.
    /// Never queries the document — callers fill caches via `refresh_lazy_sizes`.
    fn size_at(&self, i: usize) -> (f64, f64) {
        if let Some(&s) = self.page_sizes.get(i) {
            return s;
        }
        self.size_cache
            .get(&i)
            .copied()
            .unwrap_or(self.default_size)
    }

    /// Estimated content-space y of page `first` for lazy layouts: unknown
    /// pages are charged the default display height.
    fn estimate_prefix(&self, first: usize, avail_w: f32, ppp: f32) -> f32 {
        let default_h = layout::page_size(
            self.default_size.0,
            self.default_size.1,
            avail_w,
            &self.zoom,
            ppp,
        )
        .1;
        let mut y = (default_h + PAGE_GAP) * first as f32;
        for (&i, &(w_pt, h_pt)) in &self.size_cache {
            if i < first {
                let h = layout::page_size(w_pt, h_pt, avail_w, &self.zoom, ppp).1;
                y += h - default_h;
            }
        }
        y.max(0.0)
    }

    fn estimate_suffix(&self, last: usize, avail_w: f32, ppp: f32) -> f32 {
        if last >= self.page_count {
            return 0.0;
        }
        let eff_w = if self.mode == ViewMode::Book {
            ((avail_w - PAGE_GAP) / 2.0).max(1.0)
        } else {
            avail_w
        };
        let default_h = layout::page_size(
            self.default_size.0,
            self.default_size.1,
            eff_w,
            &self.zoom,
            ppp,
        )
        .1;
        let rem = self.page_count - last;
        let rows = if self.mode == ViewMode::Book {
            rem.div_ceil(2)
        } else {
            rem
        };
        (default_h + PAGE_GAP) * rows as f32
    }

    /// Fill the lazy size cache for `[first, last)` by querying the
    /// document (the engine answers without MuPDF's recursive tree walk).
    fn refresh_lazy_sizes(&mut self, first: usize, last: usize) {
        let Some(doc) = self.doc.as_ref() else {
            return;
        };
        if self.size_cache.len() > SIZE_CACHE_CAP {
            self.size_cache.clear();
        }
        for i in first..last {
            if self.size_cache.contains_key(&i) {
                continue;
            }
            let s = doc.page_size_pt(i).unwrap_or(self.default_size);
            self.size_cache.insert(i, s);
        }
    }

    fn open(&mut self, path: &PathBuf) {
        match PdfDoc::open(path) {
            Ok(doc) => {
                let count = doc.page_count();
                self.page_count = count;
                self.size_cache.clear();
                let mut fell_back = false;
                // Dense scan for normal documents; huge ones only seed the
                // lazy cache — a full scan is quadratic on degenerate trees.
                let dense = count <= LAZY_THRESHOLD;
                let scan = if dense { count } else { count.min(LAZY_SEED) };
                let mut sizes = Vec::with_capacity(if dense { count } else { 0 });
                let mut sum = (0.0f64, 0.0f64);
                for i in 0..scan {
                    match doc.page_size_pt(i) {
                        Ok(s) => {
                            sum.0 += s.0;
                            sum.1 += s.1;
                            if dense {
                                sizes.push(s);
                            } else {
                                self.size_cache.insert(i, s);
                            }
                        }
                        Err(_) => {
                            fell_back = true;
                            let d = (612.0, 792.0);
                            if dense {
                                sizes.push(d);
                            } else {
                                self.size_cache.insert(i, d);
                            }
                        }
                    }
                }
                self.default_size = if sum.0 > 0.0 && sum.1 > 0.0 {
                    (sum.0 / scan as f64, sum.1 / scan as f64)
                } else {
                    (612.0, 792.0)
                };
                let source = doc.source().to_path_buf();
                let key = source.display().to_string();
                let mem = self.state.per_file.get(&key).cloned();
                self.doc = Some(doc);
                self.page_sizes = sizes;
                self.view_sizes.clear();
                // Outline is lazy: MuPDF's `outlines()` walks the whole tree
                // (1M markers on `infinito`), so load it on first panel open.
                self.outline.clear();
                self.outline_loaded = false;

                let base_page = mem.as_ref().map(|m| m.page).unwrap_or(self.state.last_page);
                let restored = base_page.min(self.page_count.saturating_sub(1));
                self.page_index = layout::spread_start(self.mode, restored);
                self.pending_goto = Some((self.page_index, None));
                self.scroll_y = 0.0;
                let z = mem.and_then(|m| m.zoom_percent).or(self.state.zoom_percent);
                // Always set: no saved zoom means FitWidth (don't leak the
                // previous document's Percent zoom into this one).
                self.zoom = match z {
                    Some(z) => Zoom::Percent(z),
                    None => Zoom::FitWidth,
                };
                self.cache.clear();
                self.inflight.clear();
                self.doc_gen += 1;
                if let Some(w) = &self.worker {
                    let _ = w.tx.send(WorkerCmd::Open(self.doc_gen, source));
                }
                self.selection = None;
                self.search.close();
                self.state.push_recent(&path.display().to_string());
                self.error = None;
                if fell_back {
                    self.set_hint("Some page sizes unavailable — using US Letter".into());
                }
                self.persist();
            }
            Err(err) => {
                self.doc = None;
                self.page_count = 0;
                self.page_sizes.clear();
                self.size_cache.clear();
                self.view_sizes.clear();
                self.outline.clear();
                self.outline_loaded = false;
                self.error = Some(err.to_string());
            }
        }
    }

    /// Load the document outline on demand (first panel open). Idempotent via
    /// `outline_loaded`; a new document resets the flag in `open`.
    fn ensure_outline(&mut self) {
        if self.outline_loaded {
            return;
        }
        self.outline_loaded = true;
        if let Some(doc) = &self.doc {
            self.outline = doc.outline();
        }
    }

    fn pick_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PDF", &["pdf"])
            .pick_file()
        {
            self.open(&path);
        }
    }

    fn persist(&mut self) {
        self.last_persist = self.clock;
        if let (Some(path), Some(doc)) = (&self.state_path, &self.doc) {
            let key = doc.source().display().to_string();
            self.state.last_file = Some(key.clone());
            self.state.last_page = self.page_index;
            self.state.zoom_percent = match self.zoom {
                Zoom::Percent(p) => Some(p),
                Zoom::FitWidth => None,
            };
            self.state.per_file.insert(
                key,
                config::FileMem {
                    page: self.page_index,
                    zoom_percent: self.state.zoom_percent,
                },
            );
            self.state.theme = self.theme;
            self.state.view_mode = self.mode;
            let _ = config::save_to(path, &self.state);
        }
    }

    fn set_hint(&mut self, msg: String) {
        self.hint = Some(msg);
        self.hint_until = self.clock + 240; // ~4 s at 60 fps
    }

    fn active_hint(&self) -> Option<&str> {
        if self.clock < self.hint_until {
            self.hint.as_deref()
        } else {
            None
        }
    }

    fn change_page(&mut self, delta: isize) {
        let count = self.page_count as isize;
        if count == 0 {
            return;
        }
        let next = (self.page_index as isize + delta).clamp(0, count - 1) as usize;
        self.goto_page(next);
    }

    /// Scroll by `dy` logical px (continuous mode only), clamped to content.
    fn scroll_by(&mut self, dy: f32) {
        if self.mode != ViewMode::Continuous {
            return;
        }
        let max = self
            .layout
            .as_ref()
            .map(|l| (l.total_h - self.viewport_h).max(0.0))
            .unwrap_or(0.0);
        self.scroll_y = (self.scroll_y + dy).clamp(0.0, max);
        self.force_scroll = Some(self.scroll_y);
    }

    fn goto_page(&mut self, index: usize) {
        let max = self.page_count.saturating_sub(1);
        let p = index.min(max);
        let norm = layout::spread_start(self.mode, p);
        let changed = norm != self.page_index;
        self.page_index = norm;
        self.pending_goto = Some((norm, None));
        if changed {
            self.persist();
        }
    }

    fn goto_hit(&mut self, hit: &Hit) {
        // Normalize to the spread start in Book mode; the scroll target keeps
        // the hit's own page so the quad highlights the right box.
        self.page_index = layout::spread_start(self.mode, hit.page);
        self.pending_goto = Some((hit.page, Some(hit.quad)));
    }

    fn set_zoom(&mut self, zoom: Zoom) {
        self.zoom = zoom;
        self.persist();
    }

    fn desired_pixel_width(&self, index: usize, avail_x: f32, ppp: f32) -> u32 {
        let (w_pt, _) = self.size_at(index);
        if w_pt <= 0.0 {
            return 1;
        }
        let eff_w = if self.mode == ViewMode::Book {
            ((avail_x - PAGE_GAP) / 2.0).max(1.0)
        } else {
            avail_x
        };
        let factor = match self.zoom {
            Zoom::FitWidth => (eff_w as f64 * ppp as f64) / w_pt,
            Zoom::Percent(p) => p / 100.0,
        };
        (w_pt * factor).round().max(1.0) as u32
    }

    /// Current effective zoom in percent. For `FitWidth`, the width the fit
    /// actually produces on the current page, so wheel/keys zoom the live
    /// view instead of rebasing on an arbitrary 100%.
    fn zoom_percent_base(&self, ppp: f32) -> f64 {
        match self.zoom {
            Zoom::Percent(p) => p,
            Zoom::FitWidth => {
                let (w_pt, _) = self.size_at(self.page_index);
                if w_pt > 0.0 && self.viewport_w > 0.0 {
                    (self.viewport_w as f64 * ppp as f64) / w_pt * 100.0
                } else {
                    100.0
                }
            }
        }
    }

    /// Poll completed background renders and request missing visible pages / tiles.
    fn ensure_textures(
        &mut self,
        ctx: &egui::Context,
        lay: &Layout,
        top: f32,
        bottom: f32,
        avail_x: f32,
        ppp: f32,
    ) {
        let Some(doc) = self.doc.as_ref() else { return };
        if self.worker.is_none() {
            let w = RenderWorker::spawn(ctx.clone());
            let _ =
                w.tx.send(WorkerCmd::Open(self.doc_gen, doc.source().to_path_buf()));
            self.worker = Some(w);
        }
        if let Some(worker) = self.worker.as_ref() {
            while let Ok(res) = worker.rx.try_recv() {
                if res.doc_gen != self.doc_gen {
                    continue;
                }
                self.inflight.remove(&res.key);
                if let Some(err) = res.error {
                    self.error = Some(err);
                } else if res.w > 0 && res.h > 0 {
                    let image = egui::ColorImage::from_rgba_unmultiplied(
                        [res.w as usize, res.h as usize],
                        &res.pixels,
                    );
                    let texture = ctx.load_texture(
                        format!("page-{}-{:?}", res.key.0, res.key.3),
                        image,
                        egui::TextureOptions::LINEAR,
                    );
                    let bytes = (res.w as usize) * (res.h as usize) * 4;
                    self.cache.insert(
                        res.key,
                        CachedPage {
                            texture,
                            bytes,
                            used: self.clock,
                        },
                    );
                }
            }
        }
        let night = self.state.night;
        let vis_top = self.scroll_y;
        let vis_bot = self.scroll_y + self.viewport_h;
        for (k, b) in lay.boxes.iter().enumerate() {
            let i = lay.first + k;
            if !(b.bottom() > top && b.y < bottom) {
                continue;
            }
            let ideal_w = self.desired_pixel_width(i, avail_x, ppp);
            let base_w = ideal_w.min(MAX_TEX_W);
            let base_key = (i, base_w, night, None);
            if let Some(c) = self.cache.get_mut(&base_key) {
                c.used = self.clock;
            } else if self.inflight.insert(base_key) {
                if let Some(worker) = self.worker.as_ref() {
                    let _ = worker.tx.send(WorkerCmd::Render(RenderReq {
                        doc_gen: self.doc_gen,
                        page: i,
                        target_w: base_w,
                        night,
                        crop: None,
                    }));
                }
            }
            // High zoom (> MAX_TEX_W): also request a sharp viewport-clipped tile.
            if ideal_w > MAX_TEX_W && b.bottom() > vis_top && b.y < vis_bot {
                if let Some(crop) = self.high_zoom_crop(b, ideal_w, ppp) {
                    let tile_key = (i, ideal_w, night, Some(crop));
                    if let Some(c) = self.cache.get_mut(&tile_key) {
                        c.used = self.clock;
                    } else if self.inflight.insert(tile_key) {
                        if let Some(worker) = self.worker.as_ref() {
                            let _ = worker.tx.send(WorkerCmd::Render(RenderReq {
                                doc_gen: self.doc_gen,
                                page: i,
                                target_w: ideal_w,
                                night,
                                crop: Some(crop),
                            }));
                        }
                    }
                }
            }
        }
        let mut total: usize = self.cache.values().map(|c| c.bytes).sum();
        while self.cache.len() > MAX_CACHED || total > TEX_BUDGET {
            let Some(v) = self
                .cache
                .iter()
                .min_by_key(|(_, c)| c.used)
                .map(|(k, c)| (*k, c.bytes))
            else {
                break;
            };
            total = total.saturating_sub(v.1);
            self.cache.remove(&v.0);
        }
    }

    /// Compute quantized physical-pixel viewport crop over page `b` when scaled
    /// to `ideal_w > MAX_TEX_W`.
    fn high_zoom_crop(&self, b: &PageBox, ideal_w: u32, ppp: f32) -> Option<(i32, i32, u32, u32)> {
        if b.w <= 0.0 || b.h <= 0.0 || self.viewport_w <= 0.0 || self.viewport_h <= 0.0 {
            return None;
        }
        let total_h_px = (ideal_w as f64 * (b.h / b.w) as f64).round().max(1.0) as i32;
        let full_w = ideal_w as i32;
        let vx0 = ((-b.x) / b.w).clamp(0.0, 1.0);
        let vx1 = ((self.viewport_w - b.x) / b.w).clamp(0.0, 1.0);
        let vy0 = ((self.scroll_y - b.y) / b.h).clamp(0.0, 1.0);
        let vy1 = ((self.scroll_y + self.viewport_h - b.y) / b.h).clamp(0.0, 1.0);
        if vx1 <= vx0 || vy1 <= vy0 {
            return None;
        }
        let px0 = ((vx0 * full_w as f32).floor() as i32 / HIGH_ZOOM_QUANT * HIGH_ZOOM_QUANT).max(0);
        let py0 =
            ((vy0 * total_h_px as f32).floor() as i32 / HIGH_ZOOM_QUANT * HIGH_ZOOM_QUANT).max(0);
        let px1 = (((vx1 * full_w as f32).ceil() as i32 + HIGH_ZOOM_QUANT - 1) / HIGH_ZOOM_QUANT
            * HIGH_ZOOM_QUANT)
            .min(full_w);
        let py1 = (((vy1 * total_h_px as f32).ceil() as i32 + HIGH_ZOOM_QUANT - 1)
            / HIGH_ZOOM_QUANT
            * HIGH_ZOOM_QUANT)
            .min(total_h_px);
        let cw = (px1 - px0).max(0) as u32;
        let ch = (py1 - py0).max(0) as u32;
        let max_tile_side = (self.viewport_w.max(self.viewport_h) * ppp * 2.0) as u32;
        if cw == 0 || ch == 0 || cw > max_tile_side.max(2048) || ch > max_tile_side.max(2048) {
            return None;
        }
        Some((px0, py0, cw, ch))
    }

    /// Screen position -> (page, PDF point), when over a page box.
    fn map_pointer_to_page(&self, pos: egui::Pos2) -> Option<(usize, (f32, f32))> {
        let origin = self.content_origin?;
        let lay = self.layout.as_ref()?;
        let cp = (pos.x - origin.x, pos.y - origin.y);
        for (i, b) in lay.boxes.iter().enumerate() {
            if b.contains(cp.0, cp.1) {
                let (w_pt, h_pt) = self.size_at(lay.first + i);
                let scale = b.w / w_pt as f32;
                if scale <= 0.0 {
                    return None;
                }
                let px = (cp.0 - b.x) / scale;
                let py = h_pt as f32 - (cp.1 - b.y) / scale;
                // Document page number, not the window-local box index.
                return Some((lay.first + i, (px, py)));
            }
        }
        None
    }

    /// Screen position -> PDF point on a *given* page (clamped to the box).
    fn map_pointer_to_page_clamped(&self, pos: egui::Pos2, page: usize) -> Option<(f32, f32)> {
        let origin = self.content_origin?;
        let lay = self.layout.as_ref()?;
        let b = *lay.boxes.get(page.checked_sub(lay.first)?)?;
        let (w_pt, h_pt) = self.size_at(page);
        let scale = b.w / w_pt as f32;
        if scale <= 0.0 {
            return None;
        }
        let lx = (pos.x - origin.x - b.x).clamp(0.0, b.w);
        let ly = (pos.y - origin.y - b.y).clamp(0.0, b.h);
        Some((lx / scale, h_pt as f32 - ly / scale))
    }

    /// Press/drag/release state machine for text selection.
    fn update_pointer(&mut self, ctx: &egui::Context) {
        let (press_origin, interact) =
            ctx.input(|i| (i.pointer.press_origin(), i.pointer.interact_pos()));
        if let Some(p) = interact {
            self.last_interact = Some(p);
        }
        let pos = interact.or(self.last_interact);
        let pressed = press_origin.is_some();

        // Middle-button drag pans the view.
        if ctx.input(|i| i.pointer.button_down(egui::PointerButton::Middle)) {
            let dy = ctx.input(|i| i.pointer.delta().y);
            if dy != 0.0 {
                self.scroll_by(-dy);
            }
        }

        if pressed && !self.was_pressed {
            // Press edge: start a selection drag inside the content area.
            if let (Some(p), Some(rect)) = (pos, self.content_rect) {
                if rect.contains(p) {
                    if let Some((page, pt)) = self.map_pointer_to_page(p) {
                        self.drag = Some(Drag { page, start: pt });
                        self.selection = None;
                    }
                }
            }
        } else if pressed && self.drag.is_some() {
            // Dragging: live-update the selection rectangle.
            if let (Some(p), Some(drag)) = (pos, self.drag.as_ref()) {
                if let Some(pt) = self.map_pointer_to_page_clamped(p, drag.page) {
                    self.selection = Some(Selection {
                        page: drag.page,
                        quad: drag_quad(drag.start, pt),
                        text: String::new(),
                    });
                }
            }
        } else if !pressed && self.was_pressed {
            // Release edge: finalize the selection and extract its text.
            if let (Some(drag), Some(p)) = (self.drag.take(), pos) {
                if let Some(pt) = self.map_pointer_to_page_clamped(p, drag.page) {
                    let quad = drag_quad(drag.start, pt);
                    if quad.right - quad.left > 1.0 || quad.top - quad.bottom > 1.0 {
                        let text = self
                            .doc
                            .as_ref()
                            .and_then(|d| d.text_in_rect(drag.page, quad).ok())
                            .unwrap_or_default();
                        if text.trim().is_empty() {
                            self.set_hint("No text in selection".into());
                        } else {
                            let n = text.chars().count();
                            self.selection = Some(Selection {
                                page: drag.page,
                                quad,
                                text,
                            });
                            self.set_hint(format!("Selected {n} characters — Ctrl+C to copy"));
                        }
                    }
                }
            }
        }
        self.was_pressed = pressed;
    }

    /// Drive the incremental search scan (a few pages per frame).
    fn drive_search_scan(&mut self, ctx: &egui::Context) {
        if !self.search.scanning {
            return;
        }
        let Some(doc) = self.doc.as_ref() else {
            self.search.scanning = false;
            return;
        };
        let n = doc.page_count();
        let query = self.search.query.clone();
        let mut scanned = 0;
        while self.search.scan_page < n && scanned < SCAN_PER_FRAME {
            let page = self.search.scan_page;
            if let Ok(quads) = doc.search_page(page, &query, self.search.whole_word) {
                for q in quads {
                    self.search.hits.push(Hit { page, quad: q });
                }
            }
            self.search.scan_page += 1;
            scanned += 1;
        }
        if self.search.scan_page >= n {
            self.search.scanning = false;
            self.search.finished = true;
            if let Some(hit) = self.search.hits.first().copied() {
                self.search.current = 0;
                self.goto_hit(&hit);
                self.set_hint(format!("{} results", self.search.hits.len()));
            } else {
                self.set_hint("No results".into());
            }
        } else {
            ctx.request_repaint();
        }
    }

    /// Keep `page_index` in sync with the topmost visible page.
    fn update_page_index(&mut self) {
        let Some(lay) = self.layout.as_ref() else {
            return;
        };
        if lay.boxes.is_empty() {
            return;
        }
        let idx = lay
            .boxes
            .iter()
            .position(|b| b.bottom() > self.scroll_y + 2.0)
            .unwrap_or(lay.boxes.len() - 1);
        // Box index -> document page (windowed layouts start at `first`).
        let norm = layout::spread_start(self.mode, lay.first + idx);
        if norm != self.page_index {
            self.page_index = norm;
            // Scroll hot path: debounce the disk write so scrolling does not
            // touch the filesystem on every page boundary.
            if self.clock.saturating_sub(self.last_persist) >= PERSIST_DEBOUNCE {
                self.persist();
            }
        }
    }

    /// Consume one frame of input and mutate state accordingly.
    fn handle_input(&mut self, ctx: &egui::Context) {
        #[derive(Default)]
        struct Actions {
            scroll: f32,
            page_delta: isize,
            goto_first: bool,
            goto_last: bool,
            zoom_delta: f64,
            zoom_reset: bool,
            toggle_mode: bool,
            cycle_theme: bool,
            toggle_outline: bool,
            open_search: bool,
            search_delta: isize,
            open_file: bool,
            copy: bool,
            escape: bool,
        }

        let focused = ctx.memory(|m| m.focused().is_some());
        let mut actions = Actions::default();

        ctx.input(|i| {
            let shift = i.modifiers.shift;
            let primary = input::primary_modifier(&i.modifiers);

            if primary && i.key_pressed(egui::Key::O) {
                actions.open_file = true;
            }
            if primary && i.key_pressed(egui::Key::C) && !focused {
                actions.copy = true;
            }
            if primary {
                if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
                    actions.zoom_delta += 0.15;
                }
                if i.key_pressed(egui::Key::Minus) {
                    actions.zoom_delta -= 0.15;
                }
                if i.key_pressed(egui::Key::Num0) {
                    actions.zoom_reset = true;
                }
                if i.key_pressed(egui::Key::F) {
                    actions.open_search = true;
                }
            }
            // Wheel/pinch zoom: multiplicative factor for this frame (1 = none).
            let z = i.zoom_delta();
            if (z - 1.0).abs() > f32::EPSILON {
                actions.zoom_delta += (z - 1.0) as f64;
            }

            if i.key_pressed(egui::Key::Escape) {
                actions.escape = true;
            }
            if focused {
                // While a widget owns the keyboard, only Escape reaches us.
                return;
            }

            if i.key_pressed(egui::Key::Q) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            if i.key_pressed(egui::Key::F11) {
                self.fullscreen = !self.fullscreen;
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
            }
            if i.key_pressed(egui::Key::J) || i.key_pressed(egui::Key::ArrowDown) {
                actions.scroll += LINE_SCROLL;
                actions.page_delta += 1;
            }
            if i.key_pressed(egui::Key::K) || i.key_pressed(egui::Key::ArrowUp) {
                actions.scroll -= LINE_SCROLL;
                actions.page_delta -= 1;
            }
            let viewport_step = (self.viewport_h - 40.0).max(60.0);
            if i.key_pressed(egui::Key::PageDown) || i.key_pressed(egui::Key::Space) {
                actions.scroll += viewport_step;
                actions.page_delta += 2;
            }
            if i.key_pressed(egui::Key::PageUp) {
                actions.scroll -= viewport_step;
                actions.page_delta -= 2;
            }
            if i.key_pressed(egui::Key::Home) {
                actions.goto_first = true;
            }
            if i.key_pressed(egui::Key::End) {
                actions.goto_last = true;
            }
            if i.key_pressed(egui::Key::G) {
                if shift {
                    actions.goto_last = true;
                } else if self.clock.wrapping_sub(self.g_clock) <= 15 {
                    actions.goto_first = true;
                    self.g_clock = u64::MAX;
                } else {
                    self.g_clock = self.clock;
                }
            }
            if i.key_pressed(egui::Key::N) {
                actions.search_delta = if shift { -1 } else { 1 };
            }
            if !shift {
                // In Book mode H/L step one whole spread (±2 pages): page_index
                // is the spread's left page, so ±1 would normalize back to it.
                let page_step = if self.mode == ViewMode::Book { 2 } else { 1 };
                if i.key_pressed(egui::Key::H) {
                    actions.page_delta -= page_step;
                }
                if i.key_pressed(egui::Key::L) {
                    actions.page_delta += page_step;
                }
                if i.key_pressed(egui::Key::Slash) {
                    actions.open_search = true;
                }
                if i.key_pressed(egui::Key::T) {
                    actions.cycle_theme = true;
                }
                if i.key_pressed(egui::Key::B) {
                    actions.toggle_outline = true;
                }
                if i.key_pressed(egui::Key::M) {
                    actions.toggle_mode = true;
                }
                if i.key_pressed(egui::Key::D) {
                    actions.scroll += (self.viewport_h * 0.5).max(40.0);
                }
                if i.key_pressed(egui::Key::U) {
                    actions.scroll -= (self.viewport_h * 0.5).max(40.0);
                }
            }
        });

        self.scroll_by(actions.scroll);
        if actions.page_delta != 0 && self.mode == ViewMode::Book {
            self.change_page(actions.page_delta);
        }
        if actions.goto_first {
            self.goto_page(0);
        }
        if actions.goto_last {
            self.goto_page(self.page_count.saturating_sub(1));
        }
        if actions.zoom_reset {
            self.set_zoom(Zoom::FitWidth);
        } else if actions.zoom_delta != 0.0 {
            let base = self.zoom_percent_base(ctx.pixels_per_point());
            self.set_zoom(apply_zoom(base, actions.zoom_delta));
        }
        if actions.toggle_mode {
            self.mode = match self.mode {
                ViewMode::Continuous => ViewMode::Book,
                ViewMode::Book => ViewMode::Continuous,
            };
            self.goto_page(self.page_index);
            self.persist();
        }
        if actions.cycle_theme {
            self.theme = self.theme.next();
            self.persist();
        }
        if actions.toggle_outline {
            self.show_outline = !self.show_outline;
        }
        if actions.open_search {
            self.search.active = true;
            self.search.want_focus = true;
        }
        if actions.search_delta != 0 {
            if let Some(hit) = self.search.move_current(actions.search_delta) {
                self.goto_hit(&hit);
            }
        }
        if actions.open_file {
            self.pick_file();
        }
        if actions.copy {
            if let Some(sel) = &self.selection {
                let n = sel.text.chars().count();
                ctx.copy_text(sel.text.clone());
                self.set_hint(format!("Copied {n} characters"));
            }
        }
        if actions.escape {
            if self.search.active {
                self.search.close();
            } else {
                self.selection = None;
            }
        }
    }
}

/// Rectangle spanned by two PDF points, normalized.
fn drag_quad(a: (f32, f32), b: (f32, f32)) -> PdfQuad {
    PdfQuad {
        left: a.0.min(b.0),
        right: a.0.max(b.0),
        bottom: a.1.min(b.1),
        top: a.1.max(b.1),
    }
    .normalized()
}

/// Map a PDF-point quad to a screen rectangle over a page box.
fn quad_to_screen(origin: egui::Pos2, b: PageBox, q: PdfQuad, scale: f32, h_pt: f32) -> egui::Rect {
    let x = origin.x + b.x + q.left * scale;
    let y = origin.y + b.y + (h_pt - q.top) * scale;
    egui::Rect::from_min_size(
        egui::pos2(x, y),
        egui::vec2(
            ((q.right - q.left) * scale).max(1.0),
            ((q.top - q.bottom) * scale).max(1.0),
        ),
    )
}

/// Paint a PDF-point quad overlay (search hit / selection) over its page.
fn paint_overlay(
    painter: &egui::Painter,
    origin: egui::Pos2,
    lay: &Layout,
    sizes: &[(f64, f64)],
    item: Option<(usize, PdfQuad)>,
    color: egui::Color32,
    round: f32,
) {
    let Some((i, q)) = item else { return };
    let Some(k) = i.checked_sub(lay.first) else {
        return;
    };
    let Some(&(w_pt, h_pt)) = sizes.get(k) else {
        return;
    };
    let Some(b) = lay.boxes.get(k) else { return };
    let r = quad_to_screen(origin, *b, q, b.w / w_pt as f32, h_pt as f32);
    painter.rect_filled(r, round, color);
}

/// Apply a multiplicative zoom delta to the current effective zoom percent,
/// clamped to [ZOOM_MIN, ZOOM_MAX]. `base` is the current zoom in percent —
/// for `FitWidth` the caller passes the effective fit-width percent so that
/// zooming scales the live view instead of jumping to an arbitrary 100%.
fn apply_zoom(base: f64, delta: f64) -> Zoom {
    let next = (base * (1.0 + delta)).clamp(ZOOM_MIN, ZOOM_MAX);
    Zoom::Percent((next * 10.0).round() / 10.0)
}

impl eframe::App for TintaApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.clock += 1;
        if self.applied_theme != Some(self.theme) {
            ctx.set_visuals(self.theme.visuals());
            self.applied_theme = Some(self.theme);
        }
        // Window title tracks the open document.
        if let Some(doc) = &self.doc {
            let name = doc
                .source()
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| doc.source().display().to_string());
            let title = format!(
                "tinta — {name} ({}/{})",
                self.page_index + 1,
                self.page_count
            );
            if self.last_title.as_deref() != Some(title.as_str()) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
                self.last_title = Some(title);
            }
        }
        self.handle_input(ctx);
        // Drag & drop: open the first PDF dropped on the window.
        for f in ctx.input(|i| i.raw.dropped_files.clone()) {
            let p = f.path().to_path_buf();
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf")) {
                self.open(&p);
            }
        }
        self.update_pointer(ctx);
        self.drive_search_scan(ctx);
        self.update_page_index();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // ── Toolbar: wordmark + document name left, tools right ──
        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.colored_label(
                    self.theme.accent(),
                    egui::RichText::new("tinta").strong().size(17.0),
                );
                ui.add_space(8.0);
                if let Some(d) = &self.doc {
                    let name = d
                        .source()
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| d.source().display().to_string());
                    ui.label(ui::status_text(&name));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.doc.is_some() {
                        if ui.checkbox(&mut self.state.night, "Night").changed() {
                            self.persist();
                        }
                        if ui
                            .button("Theme")
                            .on_hover_text("Cycle theme (T)")
                            .clicked()
                        {
                            self.theme = self.theme.next();
                            self.persist();
                        }
                        if ui.button("+").on_hover_text("Zoom in").clicked() {
                            let base = self.zoom_percent_base(ui.ctx().pixels_per_point());
                            self.set_zoom(apply_zoom(base, 0.15));
                        }
                        if ui.button("−").on_hover_text("Zoom out").clicked() {
                            let base = self.zoom_percent_base(ui.ctx().pixels_per_point());
                            self.set_zoom(apply_zoom(base, -0.15));
                        }
                        if ui.button("Fit").on_hover_text("Fit width (0)").clicked() {
                            self.set_zoom(Zoom::FitWidth);
                        }
                        if ui.button("Search").on_hover_text("Find (/)").clicked() {
                            self.search.active = true;
                            self.search.want_focus = true;
                        }
                        if ui
                            .button("Outline")
                            .on_hover_text("Toggle outline (B)")
                            .clicked()
                        {
                            self.show_outline = !self.show_outline;
                        }
                        if ui
                            .button(if self.mode == ViewMode::Book {
                                "Scroll"
                            } else {
                                "Book"
                            })
                            .on_hover_text("Toggle view mode (M)")
                            .clicked()
                        {
                            self.mode = match self.mode {
                                ViewMode::Continuous => ViewMode::Book,
                                ViewMode::Book => ViewMode::Continuous,
                            };
                            self.goto_page(self.page_index);
                            self.persist();
                        }
                    }
                });
            });
        });

        // ── Status bar: page + goto left, hint, zoom/mode right ──
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.doc.is_some() {
                    let pages = format!("{}/{}", self.page_index + 1, self.page_count);
                    ui.label(ui::status_text(&pages));
                    let jump = ui.add(
                        egui::TextEdit::singleline(&mut self.jump)
                            .hint_text("goto")
                            .desired_width(40.0),
                    );
                    if jump.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        if let Ok(n) = self.jump.trim().parse::<usize>() {
                            self.goto_page(n.saturating_sub(1));
                            self.jump.clear();
                        }
                    }
                }
                if let Some(hint) = self.active_hint() {
                    ui.add_space(10.0);
                    ui.label(ui::status_text(&format!("— {hint}")));
                }
                // Surface errors while a document is open (the welcome card
                // already covers the doc-is-none case).
                if self.doc.is_some() {
                    if let Some(err) = self.error.as_deref() {
                        ui.add_space(10.0);
                        ui.colored_label(
                            ui::error_color(),
                            ui::status_text(&format!("error: {err}")),
                        );
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.doc.is_some() {
                        ui.label(ui::status_text(self.mode.label()));
                        ui.label(ui::status_text(self.zoom.label().as_str()));
                    }
                });
            });
        });

        // Search bar (animated, hidden until `/` or Ctrl+F)
        let mut search_open = self.search.active;
        egui::Panel::top("search").show_collapsible(ui, &mut search_open, |ui| {
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.search.query)
                        .hint_text("Search — Enter to find")
                        .desired_width(280.0),
                );
                if self.search.want_focus {
                    resp.request_focus();
                    self.search.want_focus = false;
                }
                let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                if esc {
                    self.search.close();
                } else if enter && !self.search.query.trim().is_empty() {
                    let q = self.search.query.trim().to_string();
                    self.search.query = q.clone();
                    self.search.start(q);
                }
                ui.separator();
                ui.checkbox(&mut self.search.whole_word, "Whole word");
                ui.add_space(6.0);
                if self.search.scanning {
                    ui.label(ui::status_text("scanning…"));
                } else if !self.search.hits.is_empty() {
                    let n = self.search.hits.len();
                    ui.colored_label(self.theme.accent(), format!("{n} results"));
                    if ui.button("‹").on_hover_text("Previous hit (N)").clicked() {
                        if let Some(hit) = self.search.move_current(-1) {
                            self.goto_hit(&hit);
                        }
                    }
                    if ui.button("›").on_hover_text("Next hit (N)").clicked() {
                        if let Some(hit) = self.search.move_current(1) {
                            self.goto_hit(&hit);
                        }
                    }
                }
            });
        });
        self.search.active = search_open;

        // Outline panel (animated, toggled with `b`). Lazy load: MuPDF walks
        // the whole outline tree on first open, so do it here (not in `open`)
        // to keep opening fast on 1M-marker documents.
        if self.show_outline && !self.outline_loaded {
            self.ensure_outline();
        }
        let mut outline_open = self.show_outline;
        egui::Panel::left("outline")
            .resizable(true)
            .default_size(250.0)
            .show_collapsible(ui, &mut outline_open, |ui| {
                ui.add_space(6.0);
                ui.colored_label(
                    self.theme.accent(),
                    egui::RichText::new("Outline").strong().size(15.0),
                );
                ui.add_space(6.0);
                let row_h = ui.spacing().interact_size.y;
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show_rows(ui, row_h, self.outline.len(), |ui, rows| {
                        let mut target = None;
                        for idx in rows {
                            let item = &self.outline[idx];
                            ui.push_id(idx, |ui| {
                                ui.indent(item.depth, |ui| {
                                    if ui.selectable_label(false, &item.title).clicked() {
                                        target = Some(item.page);
                                    }
                                });
                            });
                        }
                        if let Some(page) = target {
                            self.goto_page(page);
                        }
                    });
            });
        self.show_outline = outline_open;

        egui::CentralPanel::default().show(ui, |ui| {
            // Welcome card: wordmark, tagline, open button, recents.
            if self.doc.is_none() {
                ui.vertical_centered(|ui| {
                    ui.add_space((ui.available_height() * 0.26).max(60.0));
                    ui::card(ui).show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.colored_label(
                                self.theme.accent(),
                                egui::RichText::new("tinta").strong().size(34.0),
                            );
                            ui.add_space(2.0);
                            ui.label(ui::status_text("open the file, read, close"));
                            if let Some(err) = self.error.clone() {
                                ui.add_space(10.0);
                                ui.colored_label(ui::error_color(), err);
                            }
                            ui.add_space(18.0);
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("Open PDF").strong().size(15.0),
                                    )
                                    .min_size(egui::vec2(140.0, 34.0)),
                                )
                                .clicked()
                            {
                                self.pick_file();
                            }
                            ui.add_space(8.0);
                            ui.label(ui::status_text("or drop a PDF onto the window"));
                            let recent: Vec<String> =
                                self.state.recent.iter().take(5).cloned().collect();
                            if !recent.is_empty() {
                                ui.add_space(14.0);
                                ui.label(ui::status_text("Recent"));
                                ui.add_space(4.0);
                                for p in &recent {
                                    let name = PathBuf::from(p)
                                        .file_name()
                                        .map(|n| n.to_string_lossy().to_string())
                                        .unwrap_or_else(|| p.clone());
                                    if ui.button(&name).clicked() {
                                        self.open(&PathBuf::from(p));
                                    }
                                }
                            }
                        });
                    });
                    ui.add_space(14.0);
                    ui.label(ui::status_text(
                        "J/K scroll · / search · B outline · T theme",
                    ));
                });
                return;
            }

            let avail = ui.available_size();
            let ppp = ui.ctx().pixels_per_point();
            self.viewport_h = avail.y;
            self.viewport_w = avail.x;

            // Phase 1b: whole-document layout for normal docs; a window
            // around the current page for huge ones — the size scan is the
            // expensive part (quadratic on degenerate page trees).
            let lazy_doc = self.page_count > LAZY_THRESHOLD;
            let first = if lazy_doc {
                layout::spread_start(self.mode, self.page_index.saturating_sub(LAZY_MARGIN))
            } else {
                0
            };
            let last = if lazy_doc {
                (first + 2 * LAZY_MARGIN + 4).min(self.page_count)
            } else {
                self.page_count
            };
            if lazy_doc && first < last {
                self.refresh_lazy_sizes(first, last);
            }
            let prefix_y = if lazy_doc {
                self.estimate_prefix(first, avail.x, ppp)
            } else {
                0.0
            };
            self.view_sizes = (first..last).map(|i| self.size_at(i)).collect();
            let mut lay = layout::compute_window(
                &self.view_sizes,
                first,
                prefix_y,
                avail.x,
                &self.zoom,
                self.mode,
                ppp,
                PAGE_GAP,
            );
            if lazy_doc {
                lay.total_h += self.estimate_suffix(last, avail.x, ppp);
            }
            self.layout = Some(lay.clone());

            // Apply pending scroll requests (goto page / hit).
            if let Some((page, quad)) = self.pending_goto.take() {
                let k = page
                    .saturating_sub(lay.first)
                    .min(lay.boxes.len().saturating_sub(1));
                let mut y = lay.boxes.get(k).map(|b| b.y).unwrap_or(0.0);
                if let (Some(q), Some(b)) = (quad, lay.boxes.get(k)) {
                    let (w_pt, h_pt) = self.size_at(page);
                    let scale = b.w / w_pt as f32;
                    y += (h_pt as f32 - q.top) * scale - avail.y * GOTO_CENTER_FRACTION;
                }
                self.scroll_y = y.max(0.0);
                self.force_scroll = Some(self.scroll_y);
            }
            let max_scroll = (lay.total_h - avail.y).max(0.0);
            self.scroll_y = self.scroll_y.clamp(0.0, max_scroll);

            // Visible window, with lookahead so scrolling never shows blanks.
            let top = self.scroll_y - avail.y;
            let bottom = self.scroll_y + 2.0 * avail.y;
            self.ensure_textures(ui.ctx(), &lay, top, bottom, avail.x, ppp);

            // Precompute paint data (avoids borrowing self inside the closure).
            struct DrawPage {
                page: PageBox,
                tex: Option<egui::TextureHandle>,
                tile: Option<(egui::TextureHandle, egui::Rect)>,
            }
            let night = self.state.night;
            let draw: Vec<DrawPage> = lay
                .boxes
                .iter()
                .enumerate()
                .map(|(k, b)| {
                    let i = lay.first + k;
                    let vis = b.bottom() > top && b.y < bottom;
                    if !vis {
                        return DrawPage {
                            page: *b,
                            tex: None,
                            tile: None,
                        };
                    }
                    let ideal_w = self.desired_pixel_width(i, avail.x, ppp);
                    let base_w = ideal_w.min(MAX_TEX_W);
                    // Prefer exact match, else fallback to any cached texture of same page/night.
                    let base_tex = self
                        .cache
                        .get(&(i, base_w, night, None))
                        .map(|c| c.texture.clone())
                        .or_else(|| {
                            self.cache
                                .iter()
                                .find(|((pi, _, ni, cr), _)| {
                                    *pi == i && *ni == night && cr.is_none()
                                })
                                .map(|(_, c)| c.texture.clone())
                        });
                    let tile_tex = if ideal_w > MAX_TEX_W {
                        self.high_zoom_crop(b, ideal_w, ppp).and_then(|crop| {
                            self.cache.get(&(i, ideal_w, night, Some(crop))).map(|c| {
                                let total_h_px = (ideal_w as f32 * (b.h / b.w)).round().max(1.0);
                                let rel = egui::Rect::from_min_size(
                                    egui::pos2(
                                        (crop.0 as f32 / ideal_w as f32) * b.w,
                                        (crop.1 as f32 / total_h_px) * b.h,
                                    ),
                                    egui::vec2(
                                        (crop.2 as f32 / ideal_w as f32) * b.w,
                                        (crop.3 as f32 / total_h_px) * b.h,
                                    ),
                                );
                                (c.texture.clone(), rel)
                            })
                        })
                    } else {
                        None
                    };
                    DrawPage {
                        page: *b,
                        tex: base_tex,
                        tile: tile_tex,
                    }
                })
                .collect();
            let hl = self.search.current_hit().map(|h| (h.page, h.quad));
            let sel = self.selection.as_ref().map(|s| (s.page, s.quad));
            // Soft drop shadow: pages float on the canvas (Apple-ish depth).
            let shadow = egui::Color32::from_black_alpha(if matches!(self.theme, Theme::Dark) {
                90
            } else {
                26
            });

            let area_rect = ui.available_rect_before_wrap();
            self.content_rect = Some(area_rect);

            let mut area = egui::ScrollArea::vertical();
            if let Some(f) = self.force_scroll.take() {
                area = area.vertical_scroll_offset(f);
            }
            area.show(ui, |ui| {
                let origin = ui.cursor().min;
                self.content_origin = Some(origin);
                self.scroll_y = (area_rect.min.y - origin.y).max(0.0);
                ui.allocate_exact_size(
                    egui::vec2(area_rect.width(), lay.total_h),
                    egui::Sense::hover(),
                );
                let painter = ui.painter();
                let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                for item in &draw {
                    let b = &item.page;
                    let r = egui::Rect::from_min_size(
                        origin + egui::vec2(b.x, b.y),
                        egui::vec2(b.w, b.h),
                    );
                    painter.rect_filled(r.translate(egui::vec2(0.0, 3.0)).expand(2.0), 6.0, shadow);
                    match &item.tex {
                        Some(t) => {
                            painter.image(t.id(), r, uv, egui::Color32::WHITE);
                        }
                        None => {
                            painter.rect_filled(r, 0.0, self.theme.paper());
                        }
                    }
                    if let Some((tt, rel)) = &item.tile {
                        let tr = egui::Rect::from_min_size(
                            origin + egui::vec2(b.x + rel.min.x, b.y + rel.min.y),
                            rel.size(),
                        );
                        painter.image(tt.id(), tr, uv, egui::Color32::WHITE);
                    }
                }
                paint_overlay(
                    painter,
                    origin,
                    &lay,
                    &self.view_sizes,
                    hl,
                    self.theme.highlight(),
                    0.0,
                );
                paint_overlay(
                    painter,
                    origin,
                    &lay,
                    &self.view_sizes,
                    sel,
                    self.theme.selection(),
                    1.0,
                );
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_delta_from_percent() {
        assert_eq!(apply_zoom(100.0, 0.15), Zoom::Percent(115.0));
    }

    #[test]
    fn zoom_delta_negative() {
        assert_eq!(apply_zoom(100.0, -0.25), Zoom::Percent(75.0));
    }

    #[test]
    fn zoom_clamped() {
        assert_eq!(apply_zoom(800.0, 1.0), Zoom::Percent(800.0));
        assert_eq!(apply_zoom(25.0, -1.0), Zoom::Percent(25.0));
    }
}
