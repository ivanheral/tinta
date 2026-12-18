//! Integration tests for the PDF engine (requires a PDFium library, see
//! scripts/fetch-pdfium.sh — the dev layout `third_party/pdfium/` is found
//! automatically from the crate root).

use folio::pdf::{PdfDoc, PdfQuad};

fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample.pdf")
}

#[test]
fn opens_sample_and_renders_page_one() {
    let doc = PdfDoc::open(fixture()).expect("open fixture");
    assert_eq!(doc.page_count(), 1);
    let (w_pt, h_pt) = doc.page_size_pt(0).expect("page size");
    assert!(
        (w_pt - 612.0).abs() < 1.0,
        "expected US Letter width, got {w_pt}"
    );
    assert!(
        (h_pt - 792.0).abs() < 1.0,
        "expected US Letter height, got {h_pt}"
    );

    let (pixels, w, h) = doc.render_rgba(0, 300).expect("render");
    assert_eq!(w as usize * h as usize * 4, pixels.len());
    assert_eq!(w, 300);
    assert!(h > 0);
    // A rendered page must contain non-transparent pixels.
    assert!(pixels.iter().any(|&b| b != 0));
}

#[test]
fn out_of_range_page_errors() {
    let doc = PdfDoc::open(fixture()).unwrap();
    assert!(doc.page(1).is_err());
    assert!(doc.render_rgba(5, 100).is_err());
}

#[test]
fn extracts_text_from_sample() {
    let doc = PdfDoc::open(fixture()).unwrap();
    let text = doc.page_text(0).unwrap();
    assert!(text.contains("Folio test PDF"), "got: {text:?}");
    assert!(text.contains("Hello minimal reader."), "got: {text:?}");
}

#[test]
fn search_finds_case_insensitive() {
    let doc = PdfDoc::open(fixture()).unwrap();
    let hits = doc.search_page(0, "HELLO", false).unwrap();
    assert_eq!(hits.len(), 1);
    let q = hits[0];
    assert!(q.right > q.left && q.top > q.bottom, "bad hit rect: {q:?}");
}

#[test]
fn search_miss_returns_empty() {
    let doc = PdfDoc::open(fixture()).unwrap();
    assert!(doc.search_page(0, "zzz-nope", false).unwrap().is_empty());
}

#[test]
fn search_whole_word_respects_boundaries() {
    let doc = PdfDoc::open(fixture()).unwrap();
    // "Hello" is a whole word in "Hello minimal reader."
    assert_eq!(doc.search_page(0, "Hello", true).unwrap().len(), 1);
    // "Hell" is only a substring — whole-word mode must exclude it.
    assert!(doc.search_page(0, "Hell", true).unwrap().is_empty());
    assert_eq!(doc.search_page(0, "Hell", false).unwrap().len(), 1);
}

#[test]
fn selection_text_extraction() {
    let doc = PdfDoc::open(fixture()).unwrap();
    // "Folio test PDF" sits near the top of the page (y ~720 in PDF points).
    let quad = PdfQuad {
        left: 0.0,
        bottom: 690.0,
        right: 612.0,
        top: 780.0,
    };
    let text = doc.text_in_rect(0, quad).unwrap();
    assert!(text.to_lowercase().contains("folio"), "got: {text:?}");
}

#[test]
fn outline_empty_for_sample() {
    let doc = PdfDoc::open(fixture()).unwrap();
    assert!(doc.outline().is_empty());
}

#[test]
fn outline_parses_titles_and_pages() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/outlined.pdf");
    let doc = PdfDoc::open(path).unwrap();
    let items = doc.outline();
    let titles: Vec<(&str, usize)> = items.iter().map(|i| (i.title.as_str(), i.page)).collect();
    assert_eq!(
        titles,
        vec![("Chapter One", 0), ("Section 1.1", 0), ("Chapter Two", 1)]
    );
}
