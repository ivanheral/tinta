//! ExtGState resolution: `/Resources/ExtGState` entries resolved against the
//! store and compiled into the graphics-state parameters the interpreter's
//! `gs` operator consumes — fill/stroke alpha (`ca`/`CA`), the blend mode
//! (`bm`) and the soft mask (`/SMask`).
//!
//! Everything returned is owned — no borrow of the store escapes — so the
//! interpreter can hold the specs for the whole page render.

use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use crate::pages::inherit;
use crate::store::Store;
use crate::xobject::XObject;

/// Blend-mode ids. `0` is Normal (source-over), the only mode the v1
/// compositor paints exactly; the rest are stored so a caller can detect an
/// unsupported mode and fall back to MuPDF rather than blend wrong.
pub const BM_NORMAL: u8 = 0;
pub const BM_MULTIPLY: u8 = 1;
pub const BM_SCREEN: u8 = 2;
pub const BM_OVERLAY: u8 = 3;
pub const BM_DARKEN: u8 = 4;
pub const BM_LIGHTEN: u8 = 5;
pub const BM_COLOR_DODGE: u8 = 6;
pub const BM_COLOR_BURN: u8 = 7;
pub const BM_HARD_LIGHT: u8 = 8;
pub const BM_SOFT_LIGHT: u8 = 9;
pub const BM_DIFFERENCE: u8 = 10;
pub const BM_EXCLUSION: u8 = 11;
pub const BM_HUE: u8 = 12;
pub const BM_SATURATION: u8 = 13;
pub const BM_COLOR: u8 = 14;
pub const BM_LUMINOSITY: u8 = 15;

/// Map a `/BM` name to its id. Unknown names become `BM_NORMAL` (treated as
/// source-over); the caller compares against `BM_NORMAL` to decide whether to
/// fall back.
pub fn blend_id(name: &[u8]) -> u8 {
    match name {
        b"Normal" | b"Compatible" => BM_NORMAL,
        b"Multiply" => BM_MULTIPLY,
        b"Screen" => BM_SCREEN,
        b"Overlay" => BM_OVERLAY,
        b"Darken" => BM_DARKEN,
        b"Lighten" => BM_LIGHTEN,
        b"ColorDodge" => BM_COLOR_DODGE,
        b"ColorBurn" => BM_COLOR_BURN,
        b"HardLight" => BM_HARD_LIGHT,
        b"SoftLight" => BM_SOFT_LIGHT,
        b"Difference" => BM_DIFFERENCE,
        b"Exclusion" => BM_EXCLUSION,
        b"Hue" => BM_HUE,
        b"Saturation" => BM_SATURATION,
        b"Color" => BM_COLOR,
        b"Luminosity" => BM_LUMINOSITY,
        _ => BM_NORMAL,
    }
}

/// Whether a blend mode uses a separable (per-channel) formula the engine can
/// composite. The non-separable modes (Hue, Saturation, Color, Luminosity) and
/// SoftLight need compositing the engine lacks: `gs` on them falls back.
pub fn blend_separable(bm: u8) -> bool {
    !matches!(
        bm,
        BM_HUE | BM_SATURATION | BM_COLOR | BM_LUMINOSITY | BM_SOFT_LIGHT
    )
}

/// Whether the engine can composite a blend mode at all. The four
/// non-separable modes are handled by `blend_nonsep`; only SoftLight lacks an
/// implementation and falls back to MuPDF.
pub fn blend_supported(bm: u8) -> bool {
    bm != BM_SOFT_LIGHT
}

/// A soft mask (`/SMask`): the `/G` source object number plus the `/S` type
/// (0 = Luminosity, 1 = Alpha). `form` is the resolved `/G` source when it is
/// a renderable Form XObject; the interpreter rasterises it into the mask.
#[derive(Clone, Debug)]
pub struct SoftMask {
    pub g: u32,
    pub s: u8,
    pub form: Option<XObject>,
}

/// One resolved `/ExtGState` entry.
#[derive(Clone, Debug)]
pub struct ExtGState {
    pub name: Vec<u8>,
    /// `/ca` fill alpha, with its presence flag (absence keeps the default 1).
    pub fill_alpha: f64,
    pub fill_alpha_set: bool,
    /// `/CA` stroke alpha, with its presence flag.
    pub stroke_alpha: f64,
    pub stroke_alpha_set: bool,
    /// `/BM` blend-mode id (see the `BM_*` constants).
    pub bm: u8,
    /// `/SMask`, if present.
    pub smask: Option<SoftMask>,
}

fn gstate_from_dict(name: Vec<u8>, d: &Dict) -> ExtGState {
    let mut fill_alpha = 1.0;
    let mut fill_alpha_set = false;
    if let Some(v) = d.get(b"ca").and_then(Val::as_f64) {
        fill_alpha = v;
        fill_alpha_set = true;
    }
    let mut stroke_alpha = 1.0;
    let mut stroke_alpha_set = false;
    if let Some(v) = d.get(b"CA").and_then(Val::as_f64) {
        stroke_alpha = v;
        stroke_alpha_set = true;
    }
    let bm = match d.get(b"BM") {
        Some(Val::Name(n)) => blend_id(n.as_ref()),
        _ => BM_NORMAL,
    };
    let smask = d.get(b"SMask").and_then(|v| {
        let sd = v.as_dict()?;
        let g = sd.get_ref(b"G")?.0;
        let s = match sd.get(b"S") {
            Some(Val::Name(n)) if n.as_ref() == b"Alpha" => 1,
            _ => 0, // Luminosity (default)
        };
        Some(SoftMask { g, s, form: None })
    });
    ExtGState {
        name,
        fill_alpha,
        fill_alpha_set,
        stroke_alpha,
        stroke_alpha_set,
        bm,
        smask,
    }
}

/// Resolve a `/Resources/ExtGState` dictionary into compiled specs. `depth`
/// caps the `/SMask /G` source recursion (see `xobject::resolve_form`).
pub fn gstates_from_res(store: &Store, res: &Val, depth: usize) -> Result<Vec<ExtGState>> {
    let Some(dict) = res
        .as_dict()
        .and_then(|d| d.get(b"ExtGState"))
        .and_then(|s| s.as_dict())
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        let obj = match val.as_ref() {
            Some((num, _)) => store.get(num)?,
            None => Some(val.clone()),
        };
        let Some(obj) = obj else {
            return Err(Error("ExtGState object not in xref".into()));
        };
        let Some(d) = obj.as_dict() else {
            return Err(Error("ExtGState entry is not a dict".into()));
        };
        let mut es = gstate_from_dict(name.as_ref().to_vec(), d);
        // Resolve the /SMask /G source now (it is an object reference, not a name).
        if let Some(sm) = es.smask.as_mut() {
            sm.form = crate::xobject::resolve_form_at(store, sm.g, depth + 1)
                .ok()
                .flatten();
        }
        out.push(es);
    }
    Ok(out)
}

/// Resolve a page's `/Resources/ExtGState` dictionary (with `/Parent`
/// inheritance) into compiled specs. `page_obj` is the page's object number.
pub fn page_gstates(store: &Store, page_obj: u32) -> Result<Vec<ExtGState>> {
    let Some(res) = inherit(store, page_obj, b"Resources")? else {
        return Ok(Vec::new());
    };
    gstates_from_res(store, &res, 0)
}
