//! Temporary profiling harness for the `infinito` page-tree navigation cost.
//! Times `page_obj` at increasing depths to expose the per-node cost, and
//! `page_metrics` to separate the `/Parent` inheritance walk from the descent.
//! Run: `cargo test --release -p tinta-engine --test profile_infinito -- --nocapture --ignored`.

use std::path::Path;
use std::time::Instant;
use tinta_engine::Doc;

fn path() -> &'static Path {
    Path::new("D:/projects/PUBLIC/pdf-arena/out/singularidad_infinito.pdf")
}

#[test]
#[ignore]
fn profile_navigation() {
    let p = path();
    if !p.exists() {
        eprintln!("skip: file not present");
        return;
    }
    let t = Instant::now();
    let doc = Doc::open(p).unwrap();
    eprintln!("open: {:?}", t.elapsed());
    let count = doc.page_count().unwrap();
    eprintln!("page_count: {count}");

    // Descent cost at increasing depth: per-node cost = slope.
    let (h0, d0) = tinta_engine::store::cache_stats();
    for &idx in &[100_000u64] {
        let t = Instant::now();
        let pn = doc.page_obj(idx).unwrap();
        let el = t.elapsed();
        eprintln!("page_obj({idx}) -> {pn}: {el:?}  ({:.1} us/node)", el.as_secs_f64() * 1e6 / (idx as f64 + 1.0));
    }
    let (h1, d1) = tinta_engine::store::cache_stats();
    eprintln!("cache: hits={} decompressions={} (delta hits={}, decomp={})", h1, d1, h1 - h0, d1 - d0);

    // page_metrics adds the /Parent inheritance walks on top of the descent.
    for &idx in &[1_000u64, 10_000] {
        let t = Instant::now();
        let m = doc.page_metrics(idx).unwrap();
        eprintln!("page_metrics({idx}): {:?} (w={} h={} rot={})", t.elapsed(), m.w_pt, m.h_pt, m.rotate);
    }
}