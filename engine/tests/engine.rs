//! Integration tests for `tinta-engine`: synthetic PDFs covering classic
//! xref tables, xref streams + object streams, degenerate deep page trees
//! (the `infinito` shape), distant attribute inheritance, `/Prev` cycles
//! and indirect `/Length`.

use std::io::Write;
use std::time::Instant;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use tinta_engine::Doc;

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

fn tmp_path(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "tinta_engine_test_{}_{}.pdf",
        name,
        std::process::id()
    ));
    p
}

/// Classic-xref PDF builder.
fn build_table_pdf(objects: &[(u32, Vec<u8>)], root: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.5\n");
    let mut offsets: Vec<(u32, usize)> = Vec::new();
    for (num, body) in objects {
        offsets.push((*num, out.len()));
        out.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_off = out.len();
    let max_num = objects.iter().map(|(n, _)| *n).max().unwrap() + 1;
    let mut table: Vec<Option<usize>> = vec![None; max_num as usize];
    for &(n, off) in &offsets {
        table[n as usize] = Some(off);
    }
    out.extend_from_slice(format!("xref\n0 {max_num}\n").as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for &entry in table.iter().take(max_num as usize).skip(1) {
        match entry {
            Some(off) => out.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes()),
            None => out.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {max_num} /Root {root} 0 R >>\nstartxref\n{xref_off}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

#[test]
fn basic_table_doc() {
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_vec(),
        ),
    ];
    let path = tmp_path("basic");
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    assert_eq!(doc.page_obj(0).unwrap(), 3);
    let m = doc.page_metrics(0).unwrap();
    assert!((m.w_pt - 612.0).abs() < 1e-9);
    assert!((m.h_pt - 792.0).abs() < 1e-9);
    assert_eq!(m.rotate, 0);
    assert!(doc.page_obj(1).is_err());
}

/// xref stream + object stream (PDF 1.5+ layout, like the arena monsters).
#[test]
fn xref_stream_and_objstm() {
    let page_dict = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << >> >>";
    // ObjStm header is (objnum, offset) pairs only: obj 4 sits at offset 4,
    // right after the 4-byte header "4 4 ".
    let mut stm_payload = b"4 4 ".to_vec();
    stm_payload.extend_from_slice(page_dict);
    let stm_compressed = zlib(&stm_payload);

    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.5\n");
    let mut offs = [0usize; 7];
    // obj 1: catalog
    offs[1] = out.len();
    out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    // obj 2: pages node
    offs[2] = out.len();
    out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [4 0 R] /Count 1 >>\nendobj\n");
    // obj 3: ObjStm holding obj 4
    offs[3] = out.len();
    out.extend_from_slice(
        format!(
            "3 0 obj\n<< /Type /ObjStm /N 1 /First 0 /Filter /FlateDecode /Length {} >>\nstream\n",
            stm_compressed.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(&stm_compressed);
    out.extend_from_slice(b"\nendstream\nendobj\n");
    // obj 5: content stream
    offs[5] = out.len();
    out.extend_from_slice(
        b"5 0 obj\n<< /Length 12 >>\nstream\nBT /F1 12 Tf ET\nendstream\nendobj\n",
    );
    // obj 6: xref stream (written last; offsets fixed below)
    let xref_obj_off = out.len();
    offs[6] = xref_obj_off;

    // Build xref rows for objects 0..7.
    let mut rows = Vec::new();
    rows.push(vec![0u8, 0, 0, 0, 0, 0, 0]); // free
    for &off in offs.iter().skip(1) {
        rows.push(vec![
            1,
            (off >> 24) as u8,
            (off >> 16) as u8,
            (off >> 8) as u8,
            off as u8,
            0,
            0,
        ]);
    }
    // obj 4 lives in stm 3 at stream position 0 (its header pair index).
    rows[4] = vec![2, 0, 0, 0, 3, 0, 0];
    let entries: Vec<u8> = rows.concat();
    let entries_compressed = zlib(&entries);
    let dict = format!(
        "<< /Type /XRef /Size 7 /W [1 4 2] /Index [0 7] /Filter /FlateDecode /Length {} /Root 1 0 R >>",
        entries_compressed.len()
    );
    out.extend_from_slice(format!("6 0 obj\n{dict}\nstream\n").as_bytes());
    out.extend_from_slice(&entries_compressed);
    out.extend_from_slice(b"\nendstream\nendobj\n");
    out.extend_from_slice(format!("startxref\n{xref_obj_off}\n%%EOF\n").as_bytes());

    let path = tmp_path("xrefstream");
    std::fs::write(&path, out).unwrap();
    let doc = Doc::open(&path).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    assert_eq!(doc.page_obj(0).unwrap(), 4); // resolved through the ObjStm
    let m = doc.page_metrics(0).unwrap();
    assert!((m.w_pt - 595.0).abs() < 1e-9);
    // The page dict came from the object stream: fetch it raw.
    let v = doc.get_object(4).unwrap().unwrap();
    assert!(v.as_dict().is_some());
}

/// Degenerate chain page tree (the `infinito` shape): node i holds
/// [page i, node i+1]. Must navigate iteratively without stack overflow.
#[test]
fn deep_chain_page_tree() {
    const N: u64 = 100_000;
    let mut objects: Vec<(u32, Vec<u8>)> = Vec::with_capacity(2 * N as usize + 2);
    objects.push((1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()));
    // nodes: obj 2..2+N ; pages: obj 2+N..2+2N
    for i in 0..N {
        let node_obj = 2 + i;
        let next = if i + 1 < N {
            format!("{} 0 R", 2 + i + 1)
        } else {
            String::new()
        };
        let kids = if i + 1 < N {
            format!(
                "<< /Type /Pages /Kids [{} 0 R {}] /Count {} >>",
                2 + N + i,
                next.trim_end(),
                N - i
            )
        } else {
            format!("<< /Type /Pages /Kids [{} 0 R] /Count 1 >>", 2 + N + i)
        };
        objects.push((node_obj as u32, kids.into_bytes()));
        objects.push((
            (2 + N + i) as u32,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_vec(),
        ));
    }
    let pdf = build_table_pdf(&objects, 1);
    let path = tmp_path("deep");
    std::fs::write(&path, &pdf).unwrap();

    let t = Instant::now();
    let doc = Doc::open(&path).unwrap();
    assert_eq!(doc.page_count().unwrap(), N); // O(1)
    assert_eq!(doc.page_obj(0).unwrap(), (2 + N) as u32);
    assert_eq!(doc.page_obj(N - 1).unwrap(), (2 + 2 * N - 1) as u32);
    assert_eq!(doc.page_obj(N / 2).unwrap(), (2 + N + N / 2) as u32);
    assert!(doc.page_obj(N).is_err());
    let m = doc.page_metrics(N - 1).unwrap();
    assert!((m.w_pt - 612.0).abs() < 1e-9);
    let elapsed = t.elapsed();
    println!("deep chain (N={N}) total: {elapsed:?}");
    assert!(
        elapsed.as_secs() < 30,
        "deep navigation too slow: {elapsed:?}"
    );
}

/// Inheritable attributes defined on a distant ancestor: MediaBox + Rotate
/// + UserUnit on the root node, walked through /Parent links.
#[test]
fn distant_inheritance() {
    const N: u64 = 1000;
    let mut objects: Vec<(u32, Vec<u8>)> = Vec::new();
    objects.push((1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()));
    for i in 0..N {
        let node_obj = 2 + i;
        let parent = if i == 0 {
            String::new()
        } else {
            format!("/Parent {} 0 R", 2 + i - 1)
        };
        let attrs = if i == 0 {
            " /MediaBox [0 0 200 300] /Rotate 90 /UserUnit 2".to_string()
        } else {
            String::new()
        };
        let next = if i + 1 < N {
            format!("{} 0 R", 2 + i + 1)
        } else {
            String::new()
        };
        let kids = if i + 1 < N {
            format!(
                "<< /Type /Pages /Kids [{} 0 R {}] /Count {} {parent}{attrs} >>",
                2 + N + i,
                next.trim_end(),
                N - i
            )
        } else {
            format!(
                "<< /Type /Pages /Kids [{} 0 R] /Count 1 {parent}{attrs} >>",
                2 + N + i
            )
        };
        objects.push((node_obj as u32, kids.into_bytes()));
        objects.push((
            (2 + N + i) as u32,
            format!("<< /Type /Page /Parent {} 0 R >>", node_obj).into_bytes(),
        ));
    }
    let path = tmp_path("inherit");
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    let m = doc.page_metrics(N - 1).unwrap();
    // 200x300 pt * UserUnit 2 = 400x600; Rotate 90 swaps -> 600x400.
    assert!((m.w_pt - 600.0).abs() < 1e-9, "w={}", m.w_pt);
    assert!((m.h_pt - 400.0).abs() < 1e-9, "h={}", m.h_pt);
    assert_eq!(m.rotate, 90);
}

/// Two xref tables whose trailers point /Prev at each other: the loader
/// must terminate (cycle guard) and still resolve pages.
#[test]
fn prev_cycle_terminates() {
    let bodies = [
        (1usize, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [10 20 110 220] >>".to_vec(),
        ),
    ];
    // Object area.
    let mut pre = b"%PDF-1.5\n".to_vec();
    let mut offs = [0usize; 4];
    for (num, body) in &bodies {
        offs[*num] = pre.len();
        pre.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pre.extend_from_slice(body);
        pre.extend_from_slice(b"\nendobj\n");
    }
    let p = pre.len();
    // Fixed-width layout so offsets are computable in one pass.
    let b_entries = {
        let mut s = b"xref\n0 4\n0000000000 65535 f \n".to_vec();
        for &off in offs.iter().skip(1) {
            s.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
        }
        s
    };
    let b_trailer = format!("trailer\n<< /Size 4 /Root 1 0 R /Prev {:>10} >>\n", 0usize);
    let table_b = p;
    let table_a = p + b_entries.len() + b_trailer.len();
    let b_trailer = format!("trailer\n<< /Size 4 /Root 1 0 R /Prev {:>10} >>\n", table_a);
    let a_entries = {
        let mut s = b"xref\n0 4\n0000000000 65535 f \n".to_vec();
        for &off in offs.iter().skip(1) {
            s.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
        }
        s
    };
    let a_trailer = format!(
        "trailer\n<< /Size 4 /Root 1 0 R /Prev {:>10} >>\nstartxref\n{:>10}\n%%EOF\n",
        table_b, table_a
    );
    let mut out = pre;
    out.extend_from_slice(&b_entries);
    out.extend_from_slice(b_trailer.as_bytes());
    out.extend_from_slice(&a_entries);
    out.extend_from_slice(a_trailer.as_bytes());
    assert_eq!(out.len(), table_a + a_entries.len() + a_trailer.len());

    let path = tmp_path("prevcycle");
    std::fs::write(&path, &out).unwrap();
    let doc = Doc::open(&path).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    let m = doc.page_metrics(0).unwrap();
    assert!((m.w_pt - 100.0).abs() < 1e-9);
    assert!((m.h_pt - 200.0).abs() < 1e-9);
}

/// `/Length` as an indirect reference must resolve.
#[test]
fn indirect_length() {
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        ),
        (4, b"5".to_vec()),
    ];
    // Add a stream object 5 whose /Length refs object 4.
    let mut pdf = build_table_pdf(&objects, 1);
    // Append object 5 before the xref: rebuild instead (builder appends xref
    // at the end), so construct manually.
    let _ = &mut pdf;
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.5\n");
    let mut offs = [0usize; 6];
    let bodies = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 5 0 R >>".to_vec(),
        ),
        (4, b"5".to_vec()),
        (5, b"<< /Length 4 0 R >>\nstream\nhello\nendstream".to_vec()),
    ];
    for (num, body) in &bodies {
        offs[*num] = out.len();
        out.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_off = out.len();
    out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for &off in offs.iter().skip(1) {
        out.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n").as_bytes(),
    );
    let path = tmp_path("indirectlen");
    std::fs::write(&path, out).unwrap();
    let doc = Doc::open(&path).unwrap();
    let v = doc.get_object(5).unwrap().unwrap();
    let (_, _, len, data) = v.as_stream().expect("stream");
    assert_eq!(len, Some(5));
    assert_eq!(data, b"hello");
}

/// The real arena monster `infinito` (1M-level degenerate page tree, xref
/// stream + object streams): open must be O(1), navigation iterative and
/// fast, metrics finite. Skipped when the file is not generated locally.
#[test]
fn arena_infinito() {
    let path = std::path::Path::new("D:/projects/PUBLIC/pdf-arena/out/singularidad_infinito.pdf");
    if !path.exists() {
        eprintln!("singularidad_infinito.pdf not present — skipping");
        return;
    }
    let t = Instant::now();
    let doc = Doc::open(path).unwrap();
    let open = t.elapsed();
    assert_eq!(doc.page_count().unwrap(), 1_000_000);
    // Correctness + iterative termination. Deep navigation time is NOT the
    // point here: the monster shares ~20 MiB object streams (tree nodes +
    // ~10 KiB fractal content per page), so deep descends pay one
    // decompression per stream touched — a page-tree index / incremental
    // inflate is Phase 2 work. The generous cap only catches hangs.
    for idx in [0u64, 1, 999_999] {
        let t = Instant::now();
        let pn = doc.page_obj(idx).unwrap();
        let m = doc.page_metrics(idx).unwrap();
        let el = t.elapsed();
        assert!(el.as_secs_f64() < 900.0, "page {idx} took {el:?}");
        assert!(m.w_pt.is_finite() && m.h_pt.is_finite() && m.w_pt > 0.0 && m.h_pt > 0.0);
        let _ = pn;
    }
    println!("infinito: open {open:?}, 3 navigations ok");
    assert!(open.as_secs_f64() < 30.0, "open too slow: {open:?}");
}

/// Phase 3: `/Contents` extraction — single Flate stream and array form.
#[test]
fn page_contents_extracts_streams() {
    fn stream_obj(data: &[u8], filter: bool) -> Vec<u8> {
        let (payload, filt) = if filter {
            (zlib(data), " /Filter /FlateDecode")
        } else {
            (data.to_vec(), "")
        };
        let mut b = format!("<< /Length {}{filt} >>\nstream\n", payload.len()).into_bytes();
        b.extend_from_slice(&payload);
        b.extend_from_slice(b"\nendstream");
        b
    }
    let raw_a = b"1 0 0 rg 0 0 10 10 re f";
    let raw_b = b"0 0 5 5 re f";

    let path = tmp_path("contents_single");
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        ),
        (4, stream_obj(raw_a, true)),
    ];
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    assert_eq!(doc.page_contents(0).unwrap(), raw_a.to_vec());
    std::fs::remove_file(&path).ok();

    let path = tmp_path("contents_array");
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents [4 0 R 5 0 R] >>"
                .to_vec(),
        ),
        (4, stream_obj(raw_a, true)),
        (5, stream_obj(raw_b, false)),
    ];
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    let mut want = raw_a.to_vec();
    want.push(b'\n');
    want.extend_from_slice(raw_b);
    assert_eq!(doc.page_contents(0).unwrap(), want);
    std::fs::remove_file(&path).ok();

    // Pluma-style: /Filter written as a single-entry array.
    let path = tmp_path("contents_array_filter");
    let z = zlib(raw_a);
    let mut body =
        format!("<< /Length {} /Filter [/FlateDecode] >>\nstream\n", z.len()).into_bytes();
    body.extend_from_slice(&z);
    body.extend_from_slice(b"\nendstream");
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        ),
        (4, body),
    ];
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    assert_eq!(doc.page_contents(0).unwrap(), raw_a);
    std::fs::remove_file(&path).ok();
}

/// A page whose `/Resources` declares a Form XObject invoked by `Do`:
/// `page_xobjects` resolves it (name, `/BBox`, default `/Matrix`, decoded
/// content). Image XObjects would be skipped — only `/Form` is returned.
#[test]
fn form_xobject_resolves() {
    let xobj_body = b"1 0 0 rg 0 0 10 10 re f";
    let mut fx = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n",
        xobj_body.len()
    )
    .into_bytes();
    fx.extend_from_slice(xobj_body);
    fx.extend_from_slice(b"\nendstream");
    let content_body = b"/Fx Do";
    let mut contents = format!("<< /Length {} >>\nstream\n", content_body.len()).into_bytes();
    contents.extend_from_slice(content_body);
    contents.extend_from_slice(b"\nendstream");
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Resources << /XObject << /Fx 4 0 R >> >> /Contents 5 0 R >>"
                .to_vec(),
        ),
        (4, fx),
        (5, contents),
    ];
    let path = tmp_path("xobj");
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    let xobjects = doc.page_xobjects(0).unwrap();
    assert_eq!(xobjects.len(), 1);
    assert_eq!(xobjects[0].name, b"Fx");
    assert_eq!(xobjects[0].bbox, [0.0, 0.0, 10.0, 10.0]);
    // /Matrix absent -> identity.
    assert_eq!(xobjects[0].matrix, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    assert_eq!(xobjects[0].content, xobj_body);
    std::fs::remove_file(&path).ok();
}

/// End-to-end: resolve the page's XObjects and render through the engine's
/// interpreter with the page's user->device matrix (y flip, exactly as
/// `render_engine_rgb` builds it); the `Do`-invoked red rect lands right.
#[test]
fn form_xobject_renders_e2e() {
    let xobj_body = b"1 0 0 rg 0 0 10 10 re f";
    let mut fx = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n",
        xobj_body.len()
    )
    .into_bytes();
    fx.extend_from_slice(xobj_body);
    fx.extend_from_slice(b"\nendstream");
    let content_body = b"/Fx Do";
    let mut contents = format!("<< /Length {} >>\nstream\n", content_body.len()).into_bytes();
    contents.extend_from_slice(content_body);
    contents.extend_from_slice(b"\nendstream");
    let objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Resources << /XObject << /Fx 4 0 R >> >> /Contents 5 0 R >>"
                .to_vec(),
        ),
        (4, fx),
        (5, contents),
    ];
    let path = tmp_path("xobj_e2e");
    std::fs::write(&path, build_table_pdf(&objects, 1)).unwrap();
    let doc = Doc::open(&path).unwrap();
    let content = doc.page_contents(0).unwrap();
    let shadings = doc.page_shadings(0).unwrap();
    let xobjects = doc.page_xobjects(0).unwrap();
    // MediaBox [0 0 20 20], rotate 0, scale 1 -> user->device with y flip.
    let mat = [1.0, 0.0, 0.0, -1.0, 0.0, 20.0];
    let img = tinta_engine::raster::interp::Interp::with_initial_ctm(20, 20, &shadings, mat)
        .with_xobjects(xobjects)
        .run(&content)
        .expect("run");
    // User rect (0,0)-(10,10) maps to device y in [10,20]: (5,15) red,
    // (5,5) stays white.
    assert_eq!(img.pixel(5, 15), [255, 0, 0]);
    assert_eq!(img.pixel(5, 5), [255, 255, 255]);
    std::fs::remove_file(&path).ok();
}
