//! Page shading resolution: `/Resources/Shading` entries resolved against
//! the store and compiled. Types 1 (function-based, type-4 function), 2
//! (axial) and 3 (radial) are supported; anything else is an error, and the
//! caller falls back to MuPDF.
//!
//! Everything returned is owned — no borrow of the store escapes — so the
//! interpreter can hold the specs for the whole page render.

use crate::decompress::flate_limited;
use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use crate::pages::inherit_res;
use crate::raster::func::Func4;
use crate::store::Store;
use std::sync::Arc;

/// Decompression budget for function streams (the arena's unrolled
/// programs reach a few MB; 64 MB keeps zip-bomb style payloads out).
const FUNC_BUDGET: usize = 64 * 1024 * 1024;

/// Type 2 exponential interpolation function: `f_i(x) = C0_i + (C1_i - C0_i)
/// * x^N`. The dominant gradient function (linear when `N == 1`). The input
/// `x` is the shading parameter already normalized to `[0, 1]` (axial
/// projection / radial t); the output is clamped to `[0, 1]`.
#[derive(Clone, Debug)]
pub struct Func2 {
    pub c0: Vec<f64>,
    pub c1: Vec<f64>,
    pub n: f64,
}

impl Func2 {
    /// Evaluate at parameter `t` in `[0, 1]`; the first `comps` entries of
    /// the returned `[f64; 4]` are the color components in `[0, 1]`.
    pub fn eval(&self, t: f64, comps: usize) -> [f64; 4] {
        let mut out = [0.0; 4];
        let x = t.clamp(0.0, 1.0);
        let xp = if self.n == 1.0 { x } else { x.powf(self.n) };
        for (i, slot) in out.iter_mut().enumerate().take(comps.min(4)) {
            let c0 = *self.c0.get(i).unwrap_or(&0.0);
            let c1 = *self.c1.get(i).unwrap_or(&0.0);
            *slot = (c0 + (c1 - c0) * xp).clamp(0.0, 1.0);
        }
        out
    }
}

/// A shading's color function: type 2 exponential (gradients) or type 4
/// PostScript (function-based shadings). Type 3 (sampled) falls back.
#[derive(Clone, Debug)]
pub enum ShadeFunc {
    Exponential(Func2),
    Ps(Func4),
}

/// One resolved `/Shading` entry.
#[derive(Clone, Debug)]
pub struct Shading {
    pub name: Vec<u8>,
    /// `/ShadingType`: 1 (function-based), 2 (axial), 3 (radial). Anything
    /// else is rejected at render time (MuPDF fallback).
    pub stype: i64,
    /// Color components implied by `/ColorSpace` (DeviceGray 1, DeviceRGB
    /// 3, DeviceCMYK 4).
    pub comps: usize,
    /// `/Domain`: type 1 — four numbers (input pairs, default `[0 1 0 1]`);
    /// types 2/3 — two numbers `[t0 t1]` (default `[0 1]`) mapping the
    /// geometric parameter to the function input.
    pub domain: Vec<f64>,
    /// `/Coords` (type 2: 4 numbers — axis endpoints; type 3: 6 numbers —
    /// inner/outer circle centers+radii). Empty for type 1.
    pub coords: Vec<f64>,
    /// `/Matrix` (default identity).
    pub matrix: [f64; 6],
    /// `/BBox` in shading space, if present.
    pub bbox: Option<[f64; 4]>,
    /// `/Extend [bool bool]` (default `[false, false]`).
    pub extend: [bool; 2],
    /// The color function (type 2 exponential or type 4 PostScript).
    pub func: Option<ShadeFunc>,
    /// Type-5 lattice mesh (None for types 1-3). Held behind an `Arc` so the
    /// per-paint clone in `op_sh` only bumps a refcount.
    pub mesh: Option<Arc<MeshData>>,
}

/// A type-5 lattice-form Gouraud triangle mesh: lattice width plus row-major
/// vertex coordinates and colors in shading space.
#[derive(Clone, Debug)]
pub struct MeshData {
    pub verts_per_row: usize,
    /// Shading-space vertex coordinates (f32 keeps a 9M-vertex lattice near
    /// the RSS budget; precision is ample for device-space rasterisation).
    pub coords: Vec<(f32, f32)>,
    /// Per-vertex colour as 8-bit samples; the render normalises by /255.
    pub colors: Vec<[u8; 3]>,
}

fn dict_num_array(d: &Dict, key: &[u8], n: usize) -> Result<Vec<f64>> {
    let Some(val) = d.get(key) else {
        return Ok(Vec::new());
    };
    let Some(items) = val.as_array() else {
        return Err(Error(format!("{key:?} is not an array")));
    };
    if items.len() != n {
        return Err(Error(format!("{key:?} must have {n} entries")));
    }
    let mut out = Vec::with_capacity(n);
    for it in items {
        out.push(
            it.as_f64()
                .ok_or_else(|| Error(format!("{key:?} entry not a number")))?,
        );
    }
    Ok(out)
}

/// Numeric array of any length (for `/C0`, `/C1`, whose size is the function
/// output count, not fixed).
fn num_array_any(d: &Dict, key: &[u8]) -> Result<Vec<f64>> {
    let Some(val) = d.get(key) else {
        return Ok(Vec::new());
    };
    let Some(items) = val.as_array() else {
        return Err(Error(format!("{key:?} is not an array")));
    };
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        out.push(
            it.as_f64()
                .ok_or_else(|| Error(format!("{key:?} entry not a number")))?,
        );
    }
    Ok(out)
}

fn resolve_function(store: &Store, v: &Val) -> Result<Option<ShadeFunc>> {
    // The function is a reference to a dict (types 1-3, no body) or a stream
    // (type 4, program in the body).
    let obj = match v.as_ref() {
        Some((num, _)) => store
            .get(num)?
            .ok_or_else(|| Error("function object not in xref".to_string()))?,
        None => v.clone(),
    };
    let (dict, body): (&Dict, Option<&[u8]>);
    match &obj {
        Val::Dict(d) => {
            dict = d;
            body = None;
        }
        Val::Stream { dict: d, data, .. } => {
            dict = d;
            body = Some(data);
        }
        _ => return Err(Error("function is not a dict or stream".into())),
    }
    let ftype = dict.get_int(b"FunctionType").unwrap_or(4);
    if ftype == 2 {
        // Exponential interpolation: C0 / C1 / N live in the dict (no stream
        // body). Per ISO 32000-1 §7.10.3.2, /C0 defaults to [0.0] and /C1 to [1.0].
        let c0_raw = num_array_any(dict, b"C0")?;
        let c1_raw = num_array_any(dict, b"C1")?;
        let c0 = if c0_raw.is_empty() { vec![0.0] } else { c0_raw };
        let c1 = if c1_raw.is_empty() { vec![1.0] } else { c1_raw };
        let n = dict
            .get(b"N")
            .and_then(Val::as_f64)
            .ok_or_else(|| Error("function /N missing".to_string()))?;
        if c0.len() != c1.len() {
            return Err(Error("function /C0 /C1 length mismatch".into()));
        }
        return Ok(Some(ShadeFunc::Exponential(Func2 { c0, c1, n })));
    }
    if ftype != 4 {
        return Err(Error(format!("function type {ftype} unsupported")));
    }
    // Type 4 PostScript: decompress the body and compile.
    let domain = dict_num_array(dict, b"Domain", 4)?;
    let body = body.ok_or_else(|| Error("type 4 function has no stream body".into()))?;
    if body.is_empty() {
        return Err(Error("function stream empty".into()));
    }
    // Filters: FlateDecode (and the `Fl` alias) only.
    let mut data = body.to_vec();
    if let Some(f) = dict.get(b"Filter") {
        let filters: Vec<Vec<u8>> = match f {
            Val::Name(n) => vec![n.as_ref().to_vec()],
            Val::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::Name(n) => out.push(n.as_ref().to_vec()),
                        _ => return Err(Error("/Filter entry not a name".into())),
                    }
                }
                out
            }
            _ => return Err(Error("/Filter malformed".into())),
        };
        for name in &filters {
            if name == b"FlateDecode" || name == b"Fl" {
                data = flate_limited(&data, FUNC_BUDGET)?;
            } else {
                return Err(Error(format!(
                    "function filter {:?} unsupported",
                    String::from_utf8_lossy(name)
                )));
            }
        }
    }
    Ok(Some(ShadeFunc::Ps(Func4::new(&data, &domain)?)))
}

fn shading_from_dict(store: &Store, name: Vec<u8>, v: &Val) -> Result<Shading> {
    // A shading is a dict (types 1-3) or a stream (type 4/5/6 meshes carry
    // their vertex data inline). Extract the dict plus any inline data.
    let (d, inline): (&Dict, Option<&[u8]>);
    match v {
        Val::Dict(dict) => {
            d = dict;
            inline = None;
        }
        Val::Stream { dict, data, .. } => {
            d = dict;
            inline = Some(data);
        }
        _ => return Err(Error("shading entry is not a dict".into())),
    };
    let stype = d.get_int(b"ShadingType").unwrap_or(1);
    let comps = match d.get(b"ColorSpace") {
        Some(Val::Name(n)) => match n.as_ref() {
            b"DeviceGray" => 1,
            b"DeviceRGB" => 3,
            b"DeviceCMYK" => 4,
            _ => {
                return Err(Error(
                    "shading colorspace unsupported (need DeviceGray/RGB/CMYK)".into(),
                ))
            }
        },
        _ => {
            return Err(Error(
                "shading colorspace unsupported (need DeviceGray/RGB/CMYK)".into(),
            ))
        }
    };
    let domain = match stype {
        // Type 1: four numbers (two input pairs). Types 2/3: two numbers
        // [t0 t1] mapping the geometric parameter to the function input
        // (default [0 1]); anything else carries no /Domain.
        1 => dict_num_array(d, b"Domain", 4)?,
        2 | 3 => {
            let arr = dict_num_array(d, b"Domain", 2)?;
            if arr.is_empty() {
                vec![0.0, 1.0]
            } else {
                arr
            }
        }
        _ => Vec::new(),
    };
    // /Coords: type 2 (axial) takes 4 numbers, type 3 (radial) 6; required.
    let coords = match stype {
        2 => dict_num_array(d, b"Coords", 4)?,
        3 => dict_num_array(d, b"Coords", 6)?,
        _ => Vec::new(),
    };
    if (stype == 2 && coords.len() != 4) || (stype == 3 && coords.len() != 6) {
        return Err(Error(format!("shading type {stype} requires /Coords")));
    }
    // SH34: radial radii shall be >= 0 (negative radii are malformed).
    if stype == 3 && (coords[2] < 0.0 || coords[5] < 0.0) {
        return Err(Error("radial shading radius must be >= 0".into()));
    }
    let matrix = {
        let m = dict_num_array(d, b"Matrix", 6)?;
        if m.len() == 6 {
            [m[0], m[1], m[2], m[3], m[4], m[5]]
        } else {
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        }
    };
    let bbox = {
        let b = dict_num_array(d, b"BBox", 4)?;
        if b.len() == 4 {
            Some([b[0], b[1], b[2], b[3]])
        } else {
            None
        }
    };
    let extend = {
        let mut e = [false, false];
        if let Some(arr) = d.get(b"Extend").and_then(|v| v.as_array()) {
            if arr.len() == 2 {
                e[0] = arr[0].as_bool().unwrap_or(false);
                e[1] = arr[1].as_bool().unwrap_or(false);
            }
        }
        e
    };
    let func = match d.get(b"Function") {
        Some(f) => resolve_function(store, f)?,
        None => None,
    };
    let mesh = if stype == 5 {
        Some(Arc::new(parse_mesh(d, inline, comps)?))
    } else {
        None
    };
    Ok(Shading {
        name,
        stype,
        comps,
        domain,
        coords,
        matrix,
        bbox,
        extend,
        func,
        mesh,
    })
}

/// Big-endian bit reader over a decompressed mesh stream.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read(&mut self, n: usize) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        let total = self.data.len() * 8;
        if self.pos + n > total {
            return Err(Error("mesh data truncated".into()));
        }
        let mut acc = 0u64;
        for _ in 0..n {
            let byte = self.data[self.pos >> 3];
            let bit = (byte >> (7 - (self.pos & 7))) & 1;
            acc = (acc << 1) | bit as u64;
            self.pos += 1;
        }
        Ok(acc)
    }
    fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }
}

/// Map an integer sample of `bits` width through its /Decode pair
/// (default [0, 1]).
fn map_sample(s: u64, bits: usize, lo: f64, hi: f64) -> f64 {
    if bits == 0 {
        return lo;
    }
    let denom = ((1u64 << bits) - 1) as f64;
    if denom <= 0.0 {
        return lo;
    }
    lo + (s as f64) * (hi - lo) / denom
}

fn decode_at(decode: &[f64], i: usize) -> (f64, f64) {
    match (decode.get(i), decode.get(i + 1)) {
        (Some(lo), Some(hi)) => (*lo, *hi),
        _ => (0.0, 1.0),
    }
}

/// Decode a type-5 lattice mesh: per-vertex coordinates (BitsPerCoordinate
/// bits, /Decode-mapped) and colour components (BitsPerComponent bits). Type
/// 5 carries no edge flags; the lattice is triangulated at raster time.
fn parse_mesh(d: &Dict, inline: Option<&[u8]>, comps: usize) -> Result<MeshData> {
    let data = inline.ok_or_else(|| Error("mesh shading is not a stream".into()))?;
    let vpr = d
        .get_int(b"VerticesPerRow")
        .and_then(|n| if n >= 2 { Some(n as usize) } else { None })
        .ok_or_else(|| Error("mesh /VerticesPerRow missing or < 2".into()))?;
    let bpc = d.get_int(b"BitsPerCoordinate").unwrap_or(0).max(0) as usize;
    let bcomp = d.get_int(b"BitsPerComponent").unwrap_or(8).max(1) as usize;
    let decode = num_array_any(d, b"Decode")?;
    // Decompress (FlateDecode / Fl only, as for functions).
    let mut raw = data.to_vec();
    if let Some(f) = d.get(b"Filter") {
        let filters: Vec<Vec<u8>> = match f {
            Val::Name(n) => vec![n.as_ref().to_vec()],
            Val::Array(items) => items
                .iter()
                .map(|it| match it {
                    Val::Name(n) => Ok(n.as_ref().to_vec()),
                    _ => Err(Error("/Filter entry not a name".into())),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => return Err(Error("/Filter malformed".into())),
        };
        for name in &filters {
            if name == b"FlateDecode" || name == b"Fl" {
                raw = flate_limited(&raw, FUNC_BUDGET)?;
            } else {
                return Err(Error(format!(
                    "mesh filter {:?} unsupported",
                    String::from_utf8_lossy(name)
                )));
            }
        }
    }
    let mut r = BitReader::new(&raw);
    let vertex_bits = 2 * bpc + comps * bcomp;
    let mut coords: Vec<(f32, f32)> = Vec::new();
    let mut colors: Vec<[u8; 3]> = Vec::new();
    while vertex_bits > 0 && r.bits_left() >= vertex_bits {
        let x = map_sample(
            r.read(bpc)?,
            bpc,
            decode_at(&decode, 0).0,
            decode_at(&decode, 0).1,
        );
        let y = map_sample(
            r.read(bpc)?,
            bpc,
            decode_at(&decode, 2).0,
            decode_at(&decode, 2).1,
        );
        coords.push((x as f32, y as f32));
        let c = match comps {
            1 => {
                let (lo, hi) = decode_at(&decode, 4);
                let g = (map_sample(r.read(bcomp)?, bcomp, lo, hi).clamp(0.0, 1.0) * 255.0).round()
                    as u8;
                [g, g, g]
            }
            3 => {
                let mut rgb = [0u8; 3];
                for (k, slot) in rgb.iter_mut().enumerate() {
                    let (lo, hi) = decode_at(&decode, 4 + k * 2);
                    let v = map_sample(r.read(bcomp)?, bcomp, lo, hi);
                    *slot = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                rgb
            }
            4 => {
                let mut cmyk = [0.0f64; 4];
                for (k, slot) in cmyk.iter_mut().enumerate() {
                    let (lo, hi) = decode_at(&decode, 4 + k * 2);
                    *slot = map_sample(r.read(bcomp)?, bcomp, lo, hi).clamp(0.0, 1.0);
                }
                let k1 = 1.0 - cmyk[3];
                [
                    (((1.0 - cmyk[0]) * k1).clamp(0.0, 1.0) * 255.0).round() as u8,
                    (((1.0 - cmyk[1]) * k1).clamp(0.0, 1.0) * 255.0).round() as u8,
                    (((1.0 - cmyk[2]) * k1).clamp(0.0, 1.0) * 255.0).round() as u8,
                ]
            }
            _ => return Err(Error("unsupported mesh component count".into())),
        };
        colors.push(c);
    }
    Ok(MeshData {
        verts_per_row: vpr,
        coords,
        colors,
    })
}

/// Resolve a `/Resources/Shading` dictionary into compiled specs.
pub fn shadings_from_res(store: &Store, res: &Val) -> Result<Vec<Shading>> {
    let Some(sub) = crate::pages::res_subdict(store, res, b"Shading")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = sub.as_dict() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        let obj = match val.as_ref() {
            Some((num, _)) => store.get(num)?,
            None => Some(val.clone()),
        };
        let Some(obj) = obj else {
            return Err(Error("shading object not in xref".into()));
        };
        out.push(shading_from_dict(store, name.as_ref().to_vec(), &obj)?);
    }
    Ok(out)
}

/// Resolve a page's `/Resources/Shading` dictionary (with `/Parent`
/// inheritance) into compiled specs. `page_obj` is the page's object number.
pub fn page_shadings(store: &Store, page_obj: u32) -> Result<Vec<Shading>> {
    let Some(res) = inherit_res(store, page_obj)? else {
        return Ok(Vec::new());
    };
    shadings_from_res(store, &res)
}
