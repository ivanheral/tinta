//! Keyboard input helpers: platform-aware modifier handling.
//!
//! Convention: `Ctrl` on Windows/Linux, `Cmd` on macOS.

/// True if the "primary" accelerator modifier is held
/// (Cmd on macOS, Ctrl elsewhere).
pub fn primary_modifier(mods: &egui::Modifiers) -> bool {
    if cfg!(target_os = "macos") {
        mods.command
    } else {
        mods.ctrl
    }
}
