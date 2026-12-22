//! Page Form-XObject resolution: `/Resources/XObject` entries whose
//! `/Subtype` is `/Form` (and that carry no `/Group`) are resolved — decoded
//! content plus `/BBox` and `/Matrix` — so the interpreter can recurse into
//! them with the `Do` operator. Image XObjects and transparency groups are
//! intentionally skipped: the engine cannot render those, so `Do` on their
//! names finds nothing and the caller falls back to MuPDF honestly.

use crate::decompress::{self, STREAM_BUDGET};
use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use crate::pages::inherit;
use crate::store::Store;

/// One resolved `/XObject` entry (subtype `/Form`, no `/Group`).
#[derive(Clone, Debug)]
pub struct XObject {
    pub name: Vec<u8>,
    /// Decoded content-stream bytes (operators in XObject space).
    pub content: Vec<u8>,
    /// `/BBox [x0 y0 x1 y1]` in XObject space.
    pub bbox: [f64; 4],
    /// `/Matrix` (identity when absent).
    pub matrix: [f64; 6],
}

/// Numeric array of exactly `n` entries, or `None` when the key is absent.
fn num_array(d: &Dict, key: &[u8], n: usize) -> Result<Option<Vec<f64>>> {
    let Some(v) = d.get(key) else {
        return Ok(None);
    };
    let items = v
        .as_array()
        .ok_or_else(|| Error(format!("{key:?} is not an array")))?;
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
    Ok(Some(out))
}

/// Resolve a page's `/Resources/XObject` dictionary (with `/Parent`
/// inheritance) into renderable Form XObjects. `page_obj` is the page's
/// object number.
pub fn page_xobjects(store: &Store, page_obj: u32) -> Result<Vec<XObject>> {
    let Some(res) = inherit(store, page_obj, b"Resources")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = res
        .as_dict()
        .and_then(|d| d.get(b"XObject"))
        .and_then(|s| s.as_dict())
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        // Resolve an indirect reference to the stream object.
        let obj = match val.as_ref() {
            Some((num, _)) => store.get(num)?,
            None => Some(val.clone()),
        };
        let Some(obj) = obj else {
            return Err(Error("XObject object not in xref".into()));
        };
        // XObject entries are streams; `as_stream` yields the stream dict.
        let (sdict, _, _, data) = obj
            .as_stream()
            .ok_or_else(|| Error("XObject entry is not a stream".to_string()))?;
        // Only /Form XObjects are renderable; /Image and friends are skipped
        // so `Do` on them falls back to MuPDF.
        match sdict.get(b"Subtype") {
            Some(Val::Name(n)) if n.as_ref() == b"Form" => {}
            _ => continue,
        }
        // Transparency groups need compositing the engine lacks: skip them.
        if sdict.get(b"Group").is_some() {
            continue;
        }
        let bbox = {
            let b = num_array(sdict, b"BBox", 4)?
                .ok_or_else(|| Error("/BBox missing on Form XObject".to_string()))?;
            [b[0], b[1], b[2], b[3]]
        };
        let matrix = match num_array(sdict, b"Matrix", 6)? {
            Some(m) => [m[0], m[1], m[2], m[3], m[4], m[5]],
            None => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        };
        let (filters, parms) = decompress::filter_chain(sdict);
        let content = decompress::apply_chain(data, &filters, &parms, STREAM_BUDGET)?;
        out.push(XObject {
            name: name.as_ref().to_vec(),
            content,
            bbox,
            matrix,
        });
    }
    Ok(out)
}

/// Resolve a single object as a Form XObject (decoded content plus `/Matrix`
/// and `/BBox`), regardless of `/Group`. Used for soft-mask `/G` sources,
/// which are referenced by object number rather than by a `/Resources/XObject`
/// name. Returns `None` when the object is absent or not a `/Form` stream.
pub fn resolve_form(store: &Store, obj: u32) -> Result<Option<XObject>> {
    let Some(o) = store.get(obj)? else {
        return Ok(None);
    };
    let (sdict, _, _, data) = match o.as_stream() {
        Some(s) => s,
        None => return Ok(None),
    };
    match sdict.get(b"Subtype") {
        Some(Val::Name(n)) if n.as_ref() == b"Form" => {}
        _ => return Ok(None),
    }
    let bbox = {
        let b = num_array(sdict, b"BBox", 4)?
            .ok_or_else(|| Error("/BBox missing on Form XObject".to_string()))?;
        [b[0], b[1], b[2], b[3]]
    };
    let matrix = match num_array(sdict, b"Matrix", 6)? {
        Some(m) => [m[0], m[1], m[2], m[3], m[4], m[5]],
        None => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let (filters, parms) = decompress::filter_chain(sdict);
    let content = decompress::apply_chain(data, &filters, &parms, STREAM_BUDGET)?;
    Ok(Some(XObject {
        name: Vec::new(),
        content,
        bbox,
        matrix,
    }))
}
