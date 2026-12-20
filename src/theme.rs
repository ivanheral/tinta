//! Visual themes: Light, Dark and Sepia.
//!
//! The theme drives the egui visuals (chrome) and the colors of the
//! viewer overlays (page placeholders, search highlight, selection).

use eframe::egui;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    #[default]
    Light,
    Dark,
    Sepia,
}

impl Theme {
    pub fn label(&self) -> &'static str {
        match self {
            Theme::Light => "light",
            Theme::Dark => "dark",
            Theme::Sepia => "sepia",
        }
    }

    /// Cycle to the next theme (t key).
    pub fn next(&self) -> Theme {
        match self {
            Theme::Light => Theme::Dark,
            Theme::Dark => Theme::Sepia,
            Theme::Sepia => Theme::Light,
        }
    }

    /// Background painted behind pages that are not (yet) rendered.
    pub fn paper(&self) -> egui::Color32 {
        match self {
            Theme::Light => egui::Color32::WHITE,
            Theme::Dark => egui::Color32::from_rgb(0x33, 0x33, 0x33),
            Theme::Sepia => egui::Color32::from_rgb(0xEC, 0xE0, 0xC8),
        }
    }

    /// Translucent highlight for the current search hit.
    pub fn highlight(&self) -> egui::Color32 {
        egui::Color32::from_rgba_unmultiplied(0xFF, 0xD6, 0x0A, 0x6E)
    }

    /// Translucent overlay for the active text selection.
    pub fn selection(&self) -> egui::Color32 {
        egui::Color32::from_rgba_premultiplied(0x3B, 0x82, 0xF6, 0x59)
    }

    /// System accent (Apple-ish system blue, adapted per theme).
    pub fn accent(&self) -> egui::Color32 {
        match self {
            Theme::Light => egui::Color32::from_rgb(0x00, 0x7A, 0xFF),
            Theme::Dark => egui::Color32::from_rgb(0x0A, 0x84, 0xFF),
            Theme::Sepia => egui::Color32::from_rgb(0x8A, 0x5A, 0x2B),
        }
    }

    /// Hairline separator stroke for panels and cards.
    pub fn hairline(&self) -> egui::Stroke {
        match self {
            Theme::Light => {
                egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 20))
            }
            Theme::Dark => egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 24),
            ),
            Theme::Sepia => egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(0x3B, 0x2F, 0x1E, 30),
            ),
        }
    }

    /// Apple-ish corner radius shared by widgets and cards.
    pub fn rounding(&self) -> egui::CornerRadius {
        egui::CornerRadius::same(10)
    }

    /// egui visuals for this theme.
    pub fn visuals(&self) -> egui::Visuals {
        let accent = self.accent();
        let hairline = self.hairline();
        let rounding = self.rounding();
        match self {
            Theme::Light => {
                let mut v = egui::Visuals::light();
                // Apple-ish light chrome: soft gray canvas, hairline strokes.
                v.panel_fill = egui::Color32::from_rgb(0xF5, 0xF5, 0xF7);
                v.window_fill = egui::Color32::from_rgb(0xF5, 0xF5, 0xF7);
                v.faint_bg_color = egui::Color32::from_rgb(0xEA, 0xEA, 0xEF);
                v.extreme_bg_color = v.faint_bg_color;
                v.hyperlink_color = accent;
                v.window_stroke = hairline;
                v.widgets.inactive.corner_radius = rounding;
                v.widgets.hovered.corner_radius = rounding;
                v.widgets.active.corner_radius = rounding;
                v.widgets.noninteractive.corner_radius = rounding;
                v.selection.bg_fill = egui::Color32::from_rgba_unmultiplied(0x00, 0x7A, 0xFF, 60);
                v
            }
            Theme::Dark => {
                let mut v = egui::Visuals::dark();
                // Apple-ish dark chrome: near-black grays, no pure black.
                v.panel_fill = egui::Color32::from_rgb(0x1C, 0x1C, 0x1E);
                v.window_fill = egui::Color32::from_rgb(0x1C, 0x1C, 0x1E);
                v.faint_bg_color = egui::Color32::from_rgb(0x2C, 0x2C, 0x2E);
                v.extreme_bg_color = v.faint_bg_color;
                v.hyperlink_color = accent;
                v.window_stroke = hairline;
                v.widgets.inactive.corner_radius = rounding;
                v.widgets.hovered.corner_radius = rounding;
                v.widgets.active.corner_radius = rounding;
                v.widgets.noninteractive.corner_radius = rounding;
                v.selection.bg_fill = egui::Color32::from_rgba_unmultiplied(0x0A, 0x84, 0xFF, 70);
                v
            }
            Theme::Sepia => {
                let mut v = egui::Visuals::light();
                let bg = egui::Color32::from_rgb(0xF4, 0xEC, 0xD8);
                let text = egui::Color32::from_rgb(0x3B, 0x2F, 0x1E);
                let soft = egui::Color32::from_rgb(0xE8, 0xDD, 0xC2);
                v.panel_fill = bg;
                v.window_fill = bg;
                v.faint_bg_color = soft;
                v.extreme_bg_color = soft;
                v.override_text_color = Some(text);
                v.hyperlink_color = accent;
                v.window_stroke = hairline;
                v.widgets.noninteractive.bg_fill = bg;
                v.widgets.noninteractive.weak_bg_fill = bg;
                v.widgets.inactive.weak_bg_fill = soft;
                v.widgets.active.weak_bg_fill = soft;
                v.widgets.inactive.corner_radius = rounding;
                v.widgets.hovered.corner_radius = rounding;
                v.widgets.active.corner_radius = rounding;
                v.widgets.noninteractive.corner_radius = rounding;
                v
            }
        }
    }
}
