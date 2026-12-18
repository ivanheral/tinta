//! UI helpers: colors and small widgets shared across panels.

use eframe::egui;

/// Accent color for links/selection highlights.
pub fn accent() -> egui::Color32 {
    egui::Color32::from_rgb(0x3b, 0x82, 0xf6)
}

/// Muted text color for the status bar.
pub fn muted() -> egui::Color32 {
    egui::Color32::GRAY
}

/// Error/danger color.
pub fn error_color() -> egui::Color32 {
    egui::Color32::from_rgb(0xef, 0x44, 0x44)
}

/// Render a piece of status-bar text with the muted style.
pub fn status_text(text: &str) -> egui::RichText {
    egui::RichText::new(text).color(muted())
}
