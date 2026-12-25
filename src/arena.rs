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

/// The protocol caps `lado` at 16384 px; a page fitted that way cannot need
/// more than twice that per side (slack for engine rounding). A larger
/// implied size means the page/transform is absurd (babel's x10^20 zoom made
/// MuPDF try to malloc ~4.5 PB): fail cleanly with an arena error event.
const SIDE_SLACK: f64 = 2.0;

/// Scale that fits the longest page side to `lado` px, validated in f64.
/// `None` when the inputs are not finite/positive or the implied device size
/// is absurd.
fn escala_valida(w_pt: f64, h_pt: f64, lado: u32) -> Option<f64> {
    let mayor = w_pt.max(h_pt);
    if !(mayor.is_finite() && mayor > 0.0) {
        return None;
    }
    let e = (lado as f64 - 1e-3) / mayor;
    if !(e.is_finite() && e > 0.0) {
        return None;
    }
    let (w, h) = (w_pt * e, h_pt * e);
    let tope = lado as f64 * SIDE_SLACK;
    if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 && w <= tope && h <= tope {
        Some(e)
    } else {
        None
    }
}

/// Write an RGB8 buffer (stride-aware) as a binary PPM (P6). Packed rows are
/// written straight from the sample buffer (no intermediate copy).
fn guardar(
    prefijo: &str,
    n: usize,
    w: u32,
    h: u32,
    samples: &[u8],
    stride: usize,
    comps: u8,
) -> std::io::Result<()> {
    let (w, h) = (w as usize, h as usize);
    let row = w * comps as usize;
    // The buffer must hold h rows of `stride` bytes (checked in 64-bit).
    let need = (h as u64)
        .checked_mul(stride as u64)
        .filter(|_| stride as u64 >= row as u64)
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "dimensiones desbordadas")
        })?;
    if need > samples.len() as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "el búfer de píxeles es más pequeño que las dimensiones declaradas",
        ));
    }
    let mut f = std::io::BufWriter::with_capacity(
        256 * 1024,
        std::fs::File::create(format!("{prefijo}_p{n}.ppm"))?,
    );
    write!(f, "P6\n{w} {h}\n255\n")?;
    let packed = stride == row && comps == 3;
    if packed {
        f.write_all(&samples[..h * row])?;
    } else {
        let mut fila = Vec::with_capacity(row);
        for y in 0..h {
            let base = y * stride;
            fila.clear();
            for x in 0..w {
                let px = base + x * comps as usize;
                fila.extend_from_slice(&samples[px..px + 3]);
            }
            f.write_all(&fila)?;
        }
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
        // Validated in f64: absurd page/transform numbers fail here with a
        // clean arena error instead of reaching MuPDF's allocator.
        let escala = match escala_valida(w_pt, h_pt, lado) {
            Some(e) => e,
            None => {
                error("pagina", n, "dimensiones de página/escala no válidas");
                errores += 1;
                continue;
            }
        };
        let (samples, w, h, stride, comps) = match doc.render_arena_pixmap(n - 1, escala) {
            Ok(r) => r,
            Err(e) => {
                error("pagina", n, &format!("{e:#}"));
                errores += 1;
                continue;
            }
        };
        let s = t.elapsed().as_secs_f64();
        if let Err(e) = guardar(prefijo, n, w, h, samples.as_slice(), stride, comps) {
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

#[cfg(test)]
mod tests {
    use super::{escala_valida, guardar};

    #[test]
    fn escala_normal_fits_longest_side() {
        // US Letter, lado 1000 -> the 792 pt side maps to ~1000 px.
        let e = escala_valida(612.0, 792.0, 1000).expect("sane");
        assert!((792.0 * e - 1000.0).abs() < 0.01);
        assert!(612.0 * e < 1000.0);
    }

    #[test]
    fn escala_rejects_bad_inputs() {
        assert!(escala_valida(0.0, 0.0, 1000).is_none());
        assert!(escala_valida(-1.0, 792.0, 1000).is_none());
        assert!(escala_valida(f64::NAN, 792.0, 1000).is_none());
        assert!(escala_valida(612.0, f64::INFINITY, 1000).is_none());
    }

    #[test]
    fn escala_absurd_pages_stay_bounded() {
        // abismo: 1.08e9 pt sides at lado 1000 fit with a tiny scale.
        assert!(escala_valida(1.08e9, 1.08e9, 1000).is_some());
        // Extreme-but-finite page: the fitted side stays <= lado, so it fits.
        assert!(escala_valida(1e300, 1.0, 1).is_some());
    }

    #[test]
    fn guardar_packed_writes_rows_verbatim() {
        let dir = std::env::temp_dir();
        let prefijo = dir.join("tinta_arena_test_packed").display().to_string();
        // 2x1 RGB, stride == row (packed).
        let samples = [255u8, 0, 0, 0, 255, 0];
        guardar(&prefijo, 1, 2, 1, &samples, 6, 3).expect("write");
        let path = format!("{prefijo}_p1.ppm");
        let data = std::fs::read(&path).expect("read");
        std::fs::remove_file(&path).ok();
        assert!(data.starts_with(b"P6\n2 1\n255\n"));
        assert_eq!(&data[data.len() - 6..], &samples[..]);
    }

    #[test]
    fn guardar_rejects_short_buffer() {
        let dir = std::env::temp_dir();
        let prefijo = dir.join("tinta_arena_test_short").display().to_string();
        let samples = [0u8; 4]; // claims 2x1x3 = 6 bytes needed
        assert!(guardar(&prefijo, 1, 2, 1, &samples, 6, 3).is_err());
    }

    #[test]
    fn guardar_padded_stride_extracts_rgb() {
        let dir = std::env::temp_dir();
        let prefijo = dir.join("tinta_arena_test_pad").display().to_string();
        // 1x2 RGB with stride 4 (one pad byte per row).
        let samples = [10u8, 20, 30, 99, 40, 50, 60, 99];
        guardar(&prefijo, 1, 1, 2, &samples, 4, 3).expect("write");
        let path = format!("{prefijo}_p1.ppm");
        let data = std::fs::read(&path).expect("read");
        std::fs::remove_file(&path).ok();
        assert_eq!(&data[data.len() - 6..], &[10, 20, 30, 40, 50, 60]);
    }
}
