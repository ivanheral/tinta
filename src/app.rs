//! Application state and egui integration.
//!
//! Phase 0 scope: open a PDF from the CLI, render the current page crisply
//! (HiDPI-aware), navigate pages and zoom. Virtualization, search and
//! continuous scroll arrive in later phases.
//!
//! egui 0.38 note: `eframe::App` splits work in `logic()` (input/state, gets
//! the `Context`) and `ui()` (painting, gets a root `&mut Ui`). Panels are
//! shown inside that `Ui`.

use std::path::PathBuf;

use eframe::egui;

use crate::config::{self, AppState};
use crate::input;
use crate::pdf::PdfDoc;
use crate::ui;

/// Zoom modes. `FitWidth` fills the viewport width; `Percent` is manual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Zoom {
    FitWidth,
    Percent(f64),
}

impl Zoom {
    pub fn label(&self) -> String {
        match self {
            Zoom::FitWidth => "fit width".into(),
            Zoom::Percent(p) => format!("{:.0}%", p),
        }
    }
}

pub struct FolioApp {
    doc: Option<PdfDoc>,
    error: Option<String>,
    page_index: usize,
    zoom: Zoom,
    state: AppState,
    state_path: Option<PathBuf>,
    /// Cached render: key is (page, target pixel width).
    cached: Option<CachedPage>,
    dirty: bool,
}

struct CachedPage {
    key: (usize, u32),
    texture: egui::TextureHandle,
    /// Logical display size (pixels / pixels_per_point).
    logical: egui::Vec2,
}

impl FolioApp {
    /// Build the app, optionally opening a PDF passed on the CLI.
    /// Falls back to the persistent "last file" when no argument is given.
    pub fn bootstrap(cli_path: Option<&std::ffi::OsStr>) -> anyhow::Result<Self> {
        let state_path = config::default_state_path();
        let state = match &state_path {
            Some(p) => config::load_from(p)?,
            None => AppState::default(),
        };

        let target = cli_path
            .map(PathBuf::from)
            .or_else(|| state.last_file.as_deref().map(PathBuf::from));

        let mut app = Self {
            doc: None,
            error: None,
            page_index: 0,
            zoom: Zoom::FitWidth,
            state,
            state_path,
            cached: None,
            dirty: true,
        };

        if let Some(path) = target {
            app.open(&path);
        } else {
            app.error = Some("No PDF opened. Usage: folio <file.pdf>".into());
        }
        Ok(app)
    }

    fn open(&mut self, path: &PathBuf) {
        match PdfDoc::open(path) {
            Ok(doc) => {
                let restored = self.state.last_page.min(doc.page_count().saturating_sub(1));
                self.page_index = restored;
                if let Some(z) = self.state.zoom_percent {
                    self.zoom = Zoom::Percent(z);
                }
                self.state.push_recent(&path.display().to_string());
                self.doc = Some(doc);
                self.error = None;
                self.dirty = true;
                self.persist();
            }
            Err(err) => {
                self.doc = None;
                self.error = Some(err.to_string());
            }
        }
    }

    fn persist(&mut self) {
        if let (Some(path), Some(doc)) = (&self.state_path, &self.doc) {
            self.state.last_file = Some(doc.source().display().to_string());
            self.state.last_page = self.page_index;
            if let Zoom::Percent(p) = self.zoom {
                self.state.zoom_percent = Some(p);
            }
            let _ = config::save_to(path, &self.state);
        }
    }

    fn change_page(&mut self, delta: isize) {
        let Some(doc) = &self.doc else { return };
        let count = doc.page_count() as isize;
        if count == 0 {
            return;
        }
        let next = (self.page_index as isize + delta).clamp(0, count - 1) as usize;
        if next != self.page_index {
            self.page_index = next;
            self.dirty = true;
            self.persist();
        }
    }

    fn goto_page(&mut self, index: usize) {
        let Some(doc) = &self.doc else { return };
        let next = index.min(doc.page_count().saturating_sub(1));
        if next != self.page_index {
            self.page_index = next;
            self.dirty = true;
            self.persist();
        }
    }

    fn set_zoom(&mut self, zoom: Zoom) {
        self.zoom = zoom;
        self.dirty = true;
        self.persist();
    }

    /// Consume one frame of input and mutate state accordingly.
    fn handle_input(&mut self, ctx: &egui::Context) {
        #[derive(Default)]
        struct Actions {
            delta_page: isize,
            zoom_delta: f64,
            goto_first: bool,
            goto_last: bool,
            zoom_reset: bool,
        }

        let actions = ctx.input(|i| {
            let mut a = Actions::default();
            if i.key_pressed(egui::Key::J) || i.key_pressed(egui::Key::ArrowDown) {
                a.delta_page += 1;
            }
            if i.key_pressed(egui::Key::K) || i.key_pressed(egui::Key::ArrowUp) {
                a.delta_page -= 1;
            }
            if i.key_pressed(egui::Key::PageDown) {
                a.delta_page += 5;
            }
            if i.key_pressed(egui::Key::PageUp) {
                a.delta_page -= 5;
            }
            a.goto_first = i.key_pressed(egui::Key::Home);
            a.goto_last = i.key_pressed(egui::Key::End);

            if input::primary_modifier(&i.modifiers) {
                if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
                    a.zoom_delta += 0.15;
                }
                if i.key_pressed(egui::Key::Minus) {
                    a.zoom_delta -= 0.15;
                }
                a.zoom_reset = i.key_pressed(egui::Key::Num0);
            }
            // Wheel/pinch zoom: multiplicative factor for this frame (1 = none).
            let z = i.zoom_delta();
            if (z - 1.0).abs() > f32::EPSILON {
                a.zoom_delta += (z - 1.0) as f64;
            }
            a
        });

        if actions.delta_page != 0 {
            self.change_page(actions.delta_page);
        }
        if actions.goto_first {
            self.goto_page(0);
        }
        if actions.goto_last {
            if let Some(doc) = &self.doc {
                self.goto_page(doc.page_count().saturating_sub(1));
            }
        }
        if actions.zoom_reset {
            self.set_zoom(Zoom::FitWidth);
        } else if actions.zoom_delta != 0.0 {
            let current = match self.zoom {
                Zoom::FitWidth => 100.0,
                Zoom::Percent(p) => p,
            };
            let next = (current * (1.0 + actions.zoom_delta)).clamp(25.0, 800.0);
            self.set_zoom(Zoom::Percent(next));
        }
    }

    /// Target render width in physical pixels for the current page.
    fn target_pixel_width(&self, ctx: &egui::Context, avail_width: f32) -> Option<u32> {
        let doc = self.doc.as_ref()?;
        let (w_pt, _) = doc.page_size_pt(self.page_index).ok()?;
        if w_pt <= 0.0 {
            return None;
        }
        let ppp = ctx.pixels_per_point() as f64;
        let factor = match self.zoom {
            Zoom::FitWidth => (avail_width as f64 * ppp) / w_pt,
            Zoom::Percent(p) => p / 100.0,
        };
        Some(((w_pt * factor).round().max(1.0)) as u32)
    }

    /// (Re)render the current page into a texture when needed.
    fn ensure_render(&mut self, ctx: &egui::Context, avail: egui::Vec2) {
        let Some(doc) = &self.doc else { return };
        let Some(target_w) = self.target_pixel_width(ctx, avail.x) else {
            return;
        };
        let key = (self.page_index, target_w);
        if !self.dirty && self.cached.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        match doc.render_rgba(self.page_index, target_w) {
            Ok((pixels, w, h)) => {
                let color_image =
                    egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &pixels);
                let texture = ctx.load_texture(
                    format!("page-{}", self.page_index),
                    color_image,
                    egui::TextureOptions::LINEAR,
                );
                let ppp = ctx.pixels_per_point();
                let logical = egui::vec2(w as f32 / ppp, h as f32 / ppp);
                self.cached = Some(CachedPage { key, texture, logical });
                self.dirty = false;
            }
            Err(err) => {
                self.error = Some(err.to_string());
                self.dirty = false;
            }
        }
    }
}

impl eframe::App for FolioApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_input(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Status bar
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                let name = self
                    .doc
                    .as_ref()
                    .map(|d| {
                        d.source()
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| d.source().display().to_string())
                    })
                    .unwrap_or_else(|| "no file".into());
                ui.label(ui::status_text(&name));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(doc) = &self.doc {
                        ui.label(ui::status_text(&format!(
                            "{}/{}",
                            self.page_index + 1,
                            doc.page_count()
                        )));
                        ui.label(ui::status_text(&self.zoom.label()));
                    }
                });
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(err) = self.error.clone() {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.4);
                    ui.colored_label(ui::error_color(), err);
                });
                return;
            }

            let avail = ui.available_size();
            self.ensure_render(ui.ctx(), avail);

            if let Some(cached) = &self.cached {
                ui.vertical_centered(|ui| {
                    ui.add(
                        egui::Image::from_texture(&cached.texture)
                            .fit_to_exact_size(cached.logical),
                    );
                });
            }
        });
    }
}