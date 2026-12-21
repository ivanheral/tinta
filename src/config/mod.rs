//! Lightweight persistence: last file, page, zoom and recent list.
//! Stored as plain JSON in the OS-standard config directory
//! (AppData on Windows, XDG on Linux, Application Support on macOS).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::layout::ViewMode;
use crate::theme::Theme;

const MAX_RECENT: usize = 20;

/// Per-document viewing memory (page + zoom), keyed by file path.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct FileMem {
    pub page: usize,
    pub zoom_percent: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct AppState {
    pub last_file: Option<String>,
    pub last_page: usize,
    pub zoom_percent: Option<f64>,
    pub recent: Vec<String>,
    #[serde(default)]
    pub theme: Theme,
    #[serde(default)]
    pub view_mode: ViewMode,
    /// Night filter overlay on rendered pages.
    #[serde(default)]
    pub night: bool,
    /// Per-file page/zoom memory.
    #[serde(default)]
    pub per_file: HashMap<String, FileMem>,
}

impl AppState {
    /// Insert a file at the top of the recent list (deduped, capped).
    pub fn push_recent(&mut self, path: &str) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_string());
        self.recent.truncate(MAX_RECENT);
    }
}

/// Default state file path following OS conventions.
pub fn default_state_path() -> Option<PathBuf> {
    ProjectDirs::from("", "", "tinta").map(|dirs| dirs.config_dir().join("state.json"))
}

pub fn load_from(path: &Path) -> Result<AppState> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(serde_json::from_str(&text)?),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(AppState::default()),
        Err(err) => Err(err.into()),
    }
}

pub fn save_to(path: &Path, state: &AppState) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(state)?;
    // Atomic write: temp file + rename in the same directory, so a crash
    // mid-write never corrupts the state file (readers see old or new).
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_list_dedupes_and_caps() {
        let mut state = AppState::default();
        for i in 0..30 {
            state.push_recent(&format!("/doc{}.pdf", i));
        }
        assert_eq!(state.recent.len(), MAX_RECENT);
        assert_eq!(state.recent[0], "/doc29.pdf");
        state.push_recent("/doc29.pdf");
        assert_eq!(state.recent[0], "/doc29.pdf");
        assert_eq!(
            state.recent.iter().filter(|p| *p == "/doc29.pdf").count(),
            1
        );
    }

    #[test]
    fn roundtrip_json() {
        let dir = std::env::temp_dir().join("tinta-config-test");
        let path = dir.join("state.json");
        let mut state = AppState {
            last_file: Some("/tmp/a.pdf".into()),
            last_page: 41,
            zoom_percent: Some(125.0),
            ..Default::default()
        };
        state.push_recent("/tmp/a.pdf");
        save_to(&path, &state).unwrap();
        let loaded = load_from(&path).unwrap();
        assert_eq!(loaded, state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_is_default_state() {
        let state = load_from(Path::new("/nonexistent/tinta/state.json")).unwrap();
        assert_eq!(state, AppState::default());
    }
}
