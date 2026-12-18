//! pdf-arena bench mode: `tinta --arena FICHERO LADO_PX PREFIJO PAGINA [PAGINA...]`.
//!
//! Protocol (pdf-arena `comun.h`): open the PDF once, draw each requested
//! page with the longest side at LADO_PX into `PREFIJO_pN.ppm`; one JSON line
//! per step on stdout (motor/abrir/pagina), flushed as it happens. `s` is the
//! wall-clock time of each step; writing the PPM is outside the measurement.

use std::io::Write;
use std::time::Instant;

use crate::pdf::PdfDoc;

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn emitir(linea: String) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{linea}");
    let _ = out.flush();
}

fn error(paso: &str, n: usize, msg: &str) {
    let num = if n > 0 {
        format!(",\"n\":{n}")
    } else {
        String::new()
    };
    emitir(format!(
        "{{\"paso\":\"{paso}\"{num},\"error\":{}}}",
        json_str(msg)
    ));
}

/// Write an RGBA8 buffer as a binary PPM (P6), dropping the alpha channel.
fn guardar(prefijo: &str, n: usize, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{prefijo}_p{n}.ppm"))?);
    write!(f, "P6\n{w} {h}\n255\n")?;
    let mut fila = Vec::with_capacity(w as usize * 3);
    for y in 0..h as usize {
        fila.clear();
        for px in rgba[y * w as usize * 4..(y + 1) * w as usize * 4].chunks_exact(4) {
            fila.extend_from_slice(&px[..3]);
        }
        f.write_all(&fila)?;
    }
    f.flush()
}

/// Run arena mode; returns the process exit code.
pub fn run(args: &[String]) -> i32 {
    if args.len() < 4 {
        eprintln!("uso: tinta --arena FICHERO LADO_PX PREFIJO PAGINA [PAGINA...]");
        return 2;
    }
    let (ruta, prefijo) = (&args[0], &args[2]);
    let lado: u32 = match args[1].parse() {
        Ok(l) if (1..=16384).contains(&l) => l,
        _ => {
            eprintln!("tinta: el lado debe estar entre 1 y 16384");
            return 2;
        }
    };
    emitir(format!(
        "{{\"paso\":\"motor\",\"nombre\":\"tinta\",\"version\":{}}}",
        json_str(env!("CARGO_PKG_VERSION"))
    ));

    let t = Instant::now();
    let doc = match PdfDoc::open(ruta) {
        Ok(d) => d,
        Err(e) => {
            error("abrir", 0, &format!("{e:#}"));
            return 1;
        }
    };
    let paginas = doc.page_count();
    emitir(format!(
        "{{\"paso\":\"abrir\",\"s\":{:.6},\"paginas\":{paginas}}}",
        t.elapsed().as_secs_f64()
    ));

    let mut errores = 0;
    for a in &args[3..] {
        let n: usize = a.parse().unwrap_or(0);
        if n < 1 || n > paginas {
            error("pagina", n, "la página no existe");
            errores += 1;
            continue;
        }
        let t = Instant::now();
        let (w_pt, h_pt) = match doc.page_size_pt(n - 1) {
            Ok(s) => s,
            Err(e) => {
                error("pagina", n, &format!("{e:#}"));
                errores += 1;
                continue;
            }
        };
        // Longest side = lado; 1e-3 less so the engine's pixel rounding
        // cannot overshoot by 1 px (same trick as the other arena adapters).
        let escala = ((lado as f64 - 1e-3) / w_pt.max(h_pt).max(f64::MIN_POSITIVE)) as f32;
        let (rgba, w, h) = match doc.render_rgba_scale(n - 1, escala) {
            Ok(r) => r,
            Err(e) => {
                error("pagina", n, &format!("{e:#}"));
                errores += 1;
                continue;
            }
        };
        let s = t.elapsed().as_secs_f64();
        if let Err(e) = guardar(prefijo, n, w, h, &rgba) {
            error("pagina", n, &format!("no se pudo escribir el PPM: {e}"));
            errores += 1;
            continue;
        }
        emitir(format!(
            "{{\"paso\":\"pagina\",\"n\":{n},\"s\":{s:.6},\"pt\":[{w_pt:.3},{h_pt:.3}],\"px\":[{w},{h}]}}"
        ));
    }
    if errores != 0 {
        1
    } else {
        0
    }
}
