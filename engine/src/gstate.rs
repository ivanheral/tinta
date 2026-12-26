//! ExtGState resolution: `/Resources/ExtGState` entries resolved against the
//! store and compiled into the graphics-state parameters the interpreter's
//! `gs` operator consumes — fill/stroke alpha (`ca`/`CA`), the blend mode
//! (`bm`) and the soft mask (`/SMask`).
//!
//! Everything returned is owned — no borrow of the store escapes — so the
//! interpreter can hold the specs for the whole page render.

use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use crate::pages::inherit_res;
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

/// Map a `/BM` name to its id (`None` if unknown).
pub fn blend_id_opt(name: &[u8]) -> Option<u8> {
    match name {
        b"Normal" | b"Compatible" => Some(BM_NORMAL),
        b"Multiply" => Some(BM_MULTIPLY),
        b"Screen" => Some(BM_SCREEN),
        b"Overlay" => Some(BM_OVERLAY),
        b"Darken" => Some(BM_DARKEN),
        b"Lighten" => Some(BM_LIGHTEN),
        b"ColorDodge" => Some(BM_COLOR_DODGE),
        b"ColorBurn" => Some(BM_COLOR_BURN),
        b"HardLight" => Some(BM_HARD_LIGHT),
        b"SoftLight" => Some(BM_SOFT_LIGHT),
        b"Difference" => Some(BM_DIFFERENCE),
        b"Exclusion" => Some(BM_EXCLUSION),
        b"Hue" => Some(BM_HUE),
        b"Saturation" => Some(BM_SATURATION),
        b"Color" => Some(BM_COLOR),
        b"Luminosity" => Some(BM_LUMINOSITY),
        _ => None,
    }
}

/// Map a `/BM` name to its id. Unknown names become `BM_NORMAL`.
pub fn blend_id(name: &[u8]) -> u8 {
    blend_id_opt(name).unwrap_or(BM_NORMAL)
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
    /// True when `/SMask /None` explicitly clears the active soft mask.
    pub clear_smask: bool,
}

fn gstate_from_dict(name: Vec<u8>, d: &Dict) -> Option<ExtGState> {
    // Strict fallback contract: if the ExtGState sets properties the engine
    // does not implement yet (stroke width/cap/join/dash/font/overprint/AIS),
    // omit it so `gs` errors and falls back to MuPDF instead of silently ignoring.
    for key in [
        &b"Font"[..],
        b"LW",
        b"LC",
        b"LJ",
        b"ML",
        b"D",
        b"RI",
        b"FL",
        b"SM",
        b"SA",
        b"BG",
        b"BG2",
        b"UCR",
        b"UCR2",
        b"TR",
        b"TR2",
        b"HT",
    ] {
        if d.contains_key(key) {
            return None;
        }
    }
    if d.get(b"AIS").and_then(Val::as_bool) == Some(true)
        || d.get(b"TK").and_then(Val::as_bool) == Some(false)
        || d.get(b"OP").and_then(Val::as_bool) == Some(true)
        || d.get(b"op").and_then(Val::as_bool) == Some(true)
        || d.get_int(b"OPM").unwrap_or(0) != 0
    {
        return None;
    }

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
        None => BM_NORMAL,
        Some(Val::Name(n)) => blend_id_opt(n.as_ref())?,
        Some(Val::Array(arr)) => {
            // ISO 32000-1 §11.3.5: pick the first recognized blend mode in the array.
            let mut found = None;
            for item in arr {
                if let Val::Name(n) = item {
                    if let Some(id) = blend_id_opt(n.as_ref()) {
                        found = Some(id);
                        break;
                    }
                }
            }
            found?
        }
        Some(_) => return None,
    };
    let (smask, clear_smask) = match d.get(b"SMask") {
        None => (None, false),
        Some(Val::Name(n)) if n.as_ref() == b"None" => (None, true),
        Some(Val::Name(_)) => return None,
        Some(v) => {
            let sd = v.as_dict()?;
            // /TR (transfer function) or /BC (backdrop color) on /SMask are not
            // yet implemented natively: omit so `gs` triggers MuPDF fallback.
            if let Some(tr) = sd.get(b"TR") {
                if !matches!(tr, Val::Name(n) if n.as_ref() == b"Identity") {
                    return None;
                }
            }
            if sd.contains_key(b"BC") {
                return None;
            }
            let g = sd.get_ref(b"G")?.0;
            let s = match sd.get(b"S") {
                Some(Val::Name(n)) if n.as_ref() == b"Alpha" => 1,
                _ => 0, // Luminosity (default)
            };
            (Some(SoftMask { g, s, form: None }), false)
        }
    };
    Some(ExtGState {
        name,
        fill_alpha,
        fill_alpha_set,
        stroke_alpha,
        stroke_alpha_set,
        bm,
        smask,
        clear_smask,
    })
}

/// Resolve a `/Resources/ExtGState` dictionary into compiled specs. `depth`
/// caps the `/SMask /G` source recursion (see `xobject::resolve_form`).
pub fn gstates_from_res(store: &Store, res: &Val, depth: usize) -> Result<Vec<ExtGState>> {
    let Some(sub) = crate::pages::res_subdict(store, res, b"ExtGState")? else {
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
            return Err(Error("ExtGState object not in xref".into()));
        };
        let Some(d) = obj.as_dict() else {
            return Err(Error("ExtGState entry is not a dict".into()));
        };
        let Some(mut es) = gstate_from_dict(name.as_ref().to_vec(), d) else {
            continue;
        };
        // Resolve the /SMask /G source now; propagate real errors instead of swallowing.
        if let Some(sm) = es.smask.as_mut() {
            sm.form = crate::xobject::resolve_form_at(store, sm.g, depth + 1)?;
        }
        out.push(es);
    }
    Ok(out)
}

/// Resolve a page's `/Resources/ExtGState` dictionary (with `/Parent`
/// inheritance) into compiled specs. `page_obj` is the page's object number.
pub fn page_gstates(store: &Store, page_obj: u32) -> Result<Vec<ExtGState>> {
    let Some(res) = inherit_res(store, page_obj)? else {
        return Ok(Vec::new());
    };
    gstates_from_res(store, &res, 0)
}
