//! Page shading resolution: `/Resources/Shading` entries resolved against
//! the store and compiled. Only shading type 1 (function-based) with a
//! type-4 function is supported for now; anything else is an error, and the
//! caller falls back to MuPDF.
//!
//! Everything returned is owned — no borrow of the store escapes — so the
//! interpreter can hold the specs for the whole page render.

use crate::decompress::flate_limited;
use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use crate::pages::inherit;
use crate::raster::func::Func4;
use crate::store::Store;

/// Decompression budget for function streams (the arena's unrolled
/// programs reach a few MB; 64 MB keeps zip-bomb style payloads out).
const FUNC_BUDGET: usize = 64 * 1024 * 1024;

/// One resolved `/Shading` entry.
#[derive(Clone, Debug)]
pub struct Shading {
    pub name: Vec<u8>,
    /// `/ShadingType`; anything but 1 is rejected at render time.
    pub stype: i64,
    /// Color components implied by `/ColorSpace` (DeviceGray 1, DeviceRGB
    /// 3, DeviceCMYK 4).
    pub comps: usize,
    /// `/Domain` (pairs), for input clamping.
    pub domain: Vec<f64>,
    /// `/Matrix` (default identity).
    pub matrix: [f64; 6],
    /// `/BBox` in shading space, if present.
    pub bbox: Option<[f64; 4]>,
    /// `/Extend [bool bool]` (default `[false, false]`).
    pub extend: [bool; 2],
    /// Compiled type-4 function body.
    pub func: Option<Func4>,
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

fn resolve_function(store: &Store, v: &Val) -> Result<Option<Func4>> {
    // The function is a reference to a stream object (type 4).
    let obj = match v.as_ref() {
        Some((num, _)) => store
            .get(num)?
            .ok_or_else(|| Error("function object not in xref".to_string()))?,
        None => v.clone(),
    };
    let (ftype, domain, data) = match &obj {
        Val::Stream { dict, data, .. } => {
            let ftype = dict.get_int(b"FunctionType").unwrap_or(4);
            let domain = dict_num_array(dict, b"Domain", 4)?;
            (ftype, domain, data.to_vec())
        }
        _ => return Err(Error("function is not a stream".into())),
    };
    if ftype != 4 {
        return Err(Error(format!("function type {ftype} unsupported")));
    }
    if data.is_empty() {
        return Err(Error("function stream empty".into()));
    }
    // Filters: FlateDecode (and the `Fl` alias) only.
    let mut data = data;
    if let Some(f) = obj.as_stream().and_then(|(d, _, _, _)| d.get(b"Filter")) {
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
    Ok(Some(Func4::new(&data, &domain)?))
}

fn shading_from_dict(store: &Store, name: Vec<u8>, v: &Val) -> Result<Shading> {
    let Some(d) = v.as_dict() else {
        return Err(Error("shading entry is not a dict".into()));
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
    let domain = dict_num_array(d, b"Domain", 4)?;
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
    Ok(Shading {
        name,
        stype,
        comps,
        domain,
        matrix,
        bbox,
        extend,
        func,
    })
}

/// Resolve a page's `/Resources/Shading` dictionary (with `/Parent`
/// inheritance) into compiled specs. `page_obj` is the page's object number.
pub fn page_shadings(store: &Store, page_obj: u32) -> Result<Vec<Shading>> {
    let Some(res) = inherit(store, page_obj, b"Resources")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = res
        .as_dict()
        .and_then(|d| d.get(b"Shading"))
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
            return Err(Error("shading object not in xref".into()));
        };
        out.push(shading_from_dict(store, name.as_ref().to_vec(), &obj)?);
    }
    Ok(out)
}
