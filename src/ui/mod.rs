//! UI helpers: colors and small widgets shared across panels.

use eframe::egui;

/// System accent (Apple-ish system blue).
pub fn accent() -> egui::Color32 {
    egui::Color32::from_rgb(0x00, 0x7A, 0xFF)
}

/// Muted text color for secondary labels.
pub fn muted() -> egui::Color32 {
    egui::Color32::GRAY
}

/// Error/danger color.
pub fn error_color() -> egui::Color32 {
    egui::Color32::from_rgb(0xEF, 0x44, 0x44)
}

/// Render a piece of secondary/status text with the muted style.
pub fn status_text(text: &str) -> egui::RichText {
    egui::RichText::new(text).color(muted())
}

/// Soft card frame (Apple-ish): panel fill + hairline stroke + rounding.
pub fn card(ui: &egui::Ui) -> egui::Frame {
    egui::Frame::group(ui.style())
        .fill(ui.visuals().panel_fill)
        .stroke(ui.visuals().window_stroke)
        .corner_radius(14.0)
        .inner_margin(egui::Margin::same(16))
}
