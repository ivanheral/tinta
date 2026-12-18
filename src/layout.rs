//! Pure layout math: where each page sits in the scrollable content area.
//!
//! Deliberately free of egui and PDFium types so it can be unit-tested
//! without a PDF library. All values are in *logical* pixels
//! (physical pixels / pixels_per_point).

/// How pages are arranged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ViewMode {
    /// One page per row, continuous vertical scroll.
    #[default]
    Continuous,
    /// Two pages per row (spread), like a physical book.
    Book,
}

impl ViewMode {
    pub fn label(&self) -> &'static str {
        match self {
            ViewMode::Continuous => "scroll",
            ViewMode::Book => "book",
        }
    }
}

/// Zoom modes. `FitWidth` fills the available width; `Percent` is manual.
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

/// One page's placement box, relative to the content origin (top-left).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl PageBox {
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    /// Does a point (content coordinates) fall inside this box?
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.bottom()
    }
}

/// Full layout: one box per page plus total content height.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Layout {
    pub boxes: Vec<PageBox>,
    pub total_h: f32,
}

/// Logical display size (width, height) of a single page.
///
/// `avail_w` is the width budget for the page (in `Book` mode this is half
/// the viewport minus the gap). `ppp` is pixels_per_point.
pub fn page_size(w_pt: f64, h_pt: f64, avail_w: f32, zoom: &Zoom, ppp: f32) -> (f32, f32) {
    if w_pt <= 0.0 || h_pt <= 0.0 {
        return (avail_w.max(1.0), avail_w.max(1.0));
    }
    let w = match zoom {
        Zoom::FitWidth => avail_w.max(1.0),
        Zoom::Percent(p) => (w_pt * (p / 100.0) / ppp as f64) as f32,
    };
    let h = w * (h_pt / w_pt) as f32;
    (w, h)
}

/// Compute the layout for all pages.
pub fn compute(
    sizes: &[(f64, f64)],
    avail_w: f32,
    zoom: &Zoom,
    mode: ViewMode,
    ppp: f32,
    gap: f32,
) -> Layout {
    let mut boxes = Vec::with_capacity(sizes.len());
    if sizes.is_empty() {
        return Layout::default();
    }

    match mode {
        ViewMode::Continuous => {
            let mut y = 0.0;
            for &(w_pt, h_pt) in sizes {
                let (w, h) = page_size(w_pt, h_pt, avail_w, zoom, ppp);
                boxes.push(PageBox { x: 0.0, y, w, h });
                y += h + gap;
            }
            Layout {
                boxes,
                total_h: y.max(0.0),
            }
        }
        ViewMode::Book => {
            // Rows: page 0 alone, then pairs (1,2), (3,4), ...
            let half_w = ((avail_w - gap) / 2.0).max(1.0);
            let mut y = 0.0;

            let (w0, h0) = page_size(sizes[0].0, sizes[0].1, half_w, zoom, ppp);
            boxes.push(PageBox {
                x: (avail_w - w0) / 2.0,
                y,
                w: w0,
                h: h0,
            });
            y += h0 + gap;

            let mut i = 1;
            while i < sizes.len() {
                let (wa, ha) = page_size(sizes[i].0, sizes[i].1, half_w, zoom, ppp);
                let paired = i + 1 < sizes.len();
                let (wb, hb) = if paired {
                    page_size(sizes[i + 1].0, sizes[i + 1].1, half_w, zoom, ppp)
                } else {
                    (0.0, 0.0)
                };
                let x0 = (avail_w - if paired { wa + gap + wb } else { wa }) / 2.0;
                boxes.push(PageBox {
                    x: x0,
                    y,
                    w: wa,
                    h: ha,
                });
                if paired {
                    boxes.push(PageBox {
                        x: x0 + wa + gap,
                        y,
                        w: wb,
                        h: hb,
                    });
                }
                y += ha.max(hb) + gap;
                i += 2;
            }
            Layout {
                boxes,
                total_h: y.max(0.0),
            }
        }
    }
}

/// First page of the book spread containing page `p` (identity in
/// continuous mode). Rows are [0], [1,2], [3,4], ...
pub fn spread_start(mode: ViewMode, p: usize) -> usize {
    match mode {
        ViewMode::Continuous => p,
        ViewMode::Book => {
            if p == 0 {
                0
            } else if p % 2 == 1 {
                p
            } else {
                p - 1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LETTER: (f64, f64) = (612.0, 792.0);
    const GAP: f32 = 16.0;

    #[test]
    fn continuous_stacks_pages_with_gaps() {
        let lay = compute(
            &[LETTER, LETTER],
            612.0,
            &Zoom::FitWidth,
            ViewMode::Continuous,
            1.0,
            GAP,
        );
        assert_eq!(lay.boxes.len(), 2);
        let h = 612.0f32 * 792.0 / 612.0; // = 792 at 1:1
        assert!((lay.boxes[0].h - h).abs() < 0.5);
        assert_eq!(lay.boxes[0].y, 0.0);
        assert!((lay.boxes[1].y - (h + GAP)).abs() < 0.5);
        // total includes the trailing gap
        assert!((lay.total_h - (2.0 * h + 2.0 * GAP)).abs() < 0.5);
    }

    #[test]
    fn fit_width_uses_available_width() {
        let lay = compute(
            &[LETTER],
            800.0,
            &Zoom::FitWidth,
            ViewMode::Continuous,
            1.0,
            GAP,
        );
        assert!((lay.boxes[0].w - 800.0).abs() < 0.01);
        assert!((lay.boxes[0].h - 800.0 * 792.0 / 612.0).abs() < 0.5);
    }

    #[test]
    fn percent_zoom_scales_independently_of_viewport() {
        let a = compute(
            &[LETTER],
            800.0,
            &Zoom::Percent(100.0),
            ViewMode::Continuous,
            1.0,
            GAP,
        );
        let b = compute(
            &[LETTER],
            400.0,
            &Zoom::Percent(100.0),
            ViewMode::Continuous,
            1.0,
            GAP,
        );
        assert_eq!(a.boxes[0].w, b.boxes[0].w);
        assert!((a.boxes[0].w - 612.0).abs() < 0.5);
    }

    #[test]
    fn book_mode_pairs_pages_after_first() {
        let lay = compute(
            &[LETTER, LETTER, LETTER, LETTER],
            800.0,
            &Zoom::FitWidth,
            ViewMode::Book,
            1.0,
            GAP,
        );
        assert_eq!(lay.boxes.len(), 4);
        // Row 0: page 0 alone, centered.
        assert_eq!(lay.boxes[0].y, 0.0);
        assert!(lay.boxes[0].x > 0.0);
        // Row 1: pages 1 and 2 side by side, same y.
        assert_eq!(lay.boxes[1].y, lay.boxes[2].y);
        assert!(lay.boxes[1].y > 0.0);
        assert!(lay.boxes[1].x + lay.boxes[1].w + GAP <= lay.boxes[2].x + 0.01);
        assert!((lay.boxes[2].x - (lay.boxes[1].x + lay.boxes[1].w + GAP)).abs() < 0.01);
    }

    #[test]
    fn spread_start_normalizes_book_pages() {
        assert_eq!(spread_start(ViewMode::Continuous, 5), 5);
        assert_eq!(spread_start(ViewMode::Book, 0), 0);
        assert_eq!(spread_start(ViewMode::Book, 1), 1);
        assert_eq!(spread_start(ViewMode::Book, 2), 1);
        assert_eq!(spread_start(ViewMode::Book, 3), 3);
        assert_eq!(spread_start(ViewMode::Book, 4), 3);
    }
}
