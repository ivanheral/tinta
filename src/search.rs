//! Search state machine: incremental scan + hit navigation.
//!
//! Scanning is driven one batch of pages per frame from the app so the UI
//! stays responsive on 500-page documents.

use crate::pdf::PdfQuad;

/// Sentinel for "no current hit".
pub const NO_HIT: usize = usize::MAX;

/// One search result: a matched text span on a page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub page: usize,
    pub quad: PdfQuad,
}

#[derive(Debug)]
pub struct SearchState {
    pub query: String,
    /// Search bar visible.
    pub active: bool,
    /// Request focus for the search field on the next frame.
    pub want_focus: bool,
    /// Incremental scan in progress.
    pub scanning: bool,
    /// Next page to scan.
    pub scan_page: usize,
    /// All hits found so far, in page order.
    pub hits: Vec<Hit>,
    /// Index into `hits` (NO_HIT = none).
    pub current: usize,
    /// Scan finished (all pages visited).
    pub finished: bool,
    /// Whole-word matching toggle.
    pub whole_word: bool,
}

impl Default for SearchState {
    fn default() -> Self {
        Self {
            query: String::new(),
            active: false,
            want_focus: false,
            scanning: false,
            scan_page: 0,
            hits: Vec::new(),
            current: NO_HIT,
            finished: false,
            whole_word: false,
        }
    }
}

impl SearchState {
    pub fn start(&mut self, query: String) {
        self.query = query;
        self.hits.clear();
        self.current = NO_HIT;
        self.scanning = true;
        self.scan_page = 0;
        self.finished = false;
        self.active = true;
    }

    pub fn close(&mut self) {
        self.active = false;
        self.scanning = false;
        self.query.clear();
        self.hits.clear();
        self.current = NO_HIT;
        self.finished = false;
    }

    pub fn has_current(&self) -> bool {
        self.current != NO_HIT
    }

    /// Move the current hit by `delta` (wrapping). Returns the new hit.
    pub fn move_current(&mut self, delta: isize) -> Option<Hit> {
        if self.hits.is_empty() {
            return None;
        }
        let n = self.hits.len() as isize;
        let idx = if self.current == NO_HIT {
            0
        } else {
            (self.current as isize + delta).rem_euclid(n) as usize
        };
        self.current = idx;
        Some(self.hits[idx])
    }

    /// Hit currently selected, if any.
    pub fn current_hit(&self) -> Option<Hit> {
        if self.has_current() {
            self.hits.get(self.current).copied()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(page: usize) -> Hit {
        Hit {
            page,
            quad: PdfQuad {
                left: 0.0,
                bottom: 0.0,
                right: 1.0,
                top: 1.0,
            },
        }
    }

    #[test]
    fn start_resets_state() {
        let mut s = SearchState::default();
        s.hits.push(hit(0));
        s.current = 0;
        s.start("pdf".into());
        assert!(s.hits.is_empty());
        assert!(s.scanning);
        assert_eq!(s.scan_page, 0);
        assert_eq!(s.current, NO_HIT);
    }

    #[test]
    fn navigation_wraps() {
        let mut s = SearchState {
            hits: vec![hit(0), hit(1), hit(2)],
            ..Default::default()
        };
        assert_eq!(s.move_current(1).unwrap().page, 0);
        assert_eq!(s.move_current(1).unwrap().page, 1);
        assert_eq!(s.move_current(-1).unwrap().page, 0);
        assert_eq!(s.move_current(-1).unwrap().page, 2); // wraps backwards
        assert_eq!(s.move_current(1).unwrap().page, 0); // wraps forwards
    }

    #[test]
    fn empty_search_has_no_hits() {
        let mut s = SearchState::default();
        assert_eq!(s.move_current(1), None);
        assert!(!s.has_current());
    }
}
