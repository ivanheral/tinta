//! Integration tests for the PDF engine (requires a PDFium library, see
//! scripts/fetch-pdfium.sh — the dev layout `third_party/pdfium/` is found
//! automatically from the crate root).

use folio::pdf::PdfDoc;

fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sample.pdf")
}

#[test]
fn opens_sample_and_renders_page_one() {
    let doc = PdfDoc::open(fixture()).expect("open fixture");
    assert_eq!(doc.page_count(), 1);
    let (w_pt, h_pt) = doc.page_size_pt(0).expect("page size");
    assert!((w_pt - 612.0).abs() < 1.0, "expected US Letter width, got {w_pt}");
    assert!((h_pt - 792.0).abs() < 1.0, "expected US Letter height, got {h_pt}");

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