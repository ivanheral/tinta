//! Page Form-XObject resolution: `/Resources/XObject` entries whose
//! `/Subtype` is `/Form` are resolved — decoded content plus `/BBox`,
//! `/Matrix` and `/Group /I` — so the interpreter can recurse into them with
//! the `Do` operator. A form with `/Group /I true` is an isolated
//! transparency group (the interpreter renders it offscreen and composites);
//! a form with a plain `/Group` passes through. Image XObjects the engine
//! cannot stream-paint are skipped: `Do` on their names finds nothing and the
//! caller falls back to MuPDF honestly.

use crate::decompress::{self, STREAM_BUDGET};
use crate::error::{Error, Result};
use crate::gstate::ExtGState;
use crate::lex::{Dict, Val};
use crate::pages::inherit;
use crate::shade::Shading;
use crate::store::Store;
use crate::xref::Entry;
use std::collections::HashSet;

/// Cap on recursive `/Resources` resolution of nested Form XObjects: a
/// pathological chain (or a cycle the visited-set misses) stops here with
/// empty resources, so `Do` on the missing name errors and the caller falls
/// back to MuPDF instead of overflowing the stack.
const RES_DEPTH_CAP: usize = 32;

/// One resolved `/XObject` entry (subtype `/Form`).
#[derive(Clone, Debug)]
pub struct XObject {
    pub name: Vec<u8>,
    /// Decoded content-stream bytes (operators in XObject space).
    pub content: Vec<u8>,
    /// `/BBox [x0 y0 x1 y1]` in XObject space.
    pub bbox: [f64; 4],
    /// `/Matrix` (identity when absent).
    pub matrix: [f64; 6],
    /// `/Group /I true`: isolated transparency group — the interpreter
    /// renders the form offscreen and composites the group over the parent
    /// (ISO 32000-1 §11.3.6). `/Group` without `/I` (MuPDF's rule: absent
    /// means NOT isolated) passes through like a plain form.
    pub isolated: bool,
    /// The Form's OWN `/Resources/XObject` entries (recursive, cycle-guarded):
    /// a Form's content resolves names against its own resources, never the
    /// caller's (ISO 32000-1 §8.8 — inheritance is a Pages-only mechanism).
    pub xobjects: Vec<XObject>,
    /// The Form's own `/Resources/ExtGState` entries.
    pub gstates: Vec<ExtGState>,
    /// The Form's own `/Resources/Shading` entries.
    pub shadings: Vec<Shading>,
    /// The Form's own `/Resources/XObject` image entries.
    pub images: Vec<ImageX>,
}

/// One resolved `/XObject` entry of subtype `/Image` that the engine can
/// stream-paint: geometry + sample mapping + the compressed stream's location
/// in the file. Image data is read from disk row-band by row-band at paint
/// time (never materialised), so a gigapixel image costs one row buffer, not
/// gigabytes of RSS.
#[derive(Clone, Debug)]
pub struct ImageX {
    pub name: Vec<u8>,
    pub w: u32,
    pub h: u32,
    /// Samples per pixel: 1 = DeviceGray, 3 = DeviceRGB.
    pub comps: u8,
    /// `/Interpolate`: smooth (box-filter) resampling when true.
    pub smooth: bool,
    /// `/Decode` pairs (2*comps entries); empty when identity.
    pub decode: Vec<f64>,
    /// True when the stream is Flate-compressed (false = raw samples).
    pub flate: bool,
    /// Byte offset + length of the (compressed) stream in the source file.
    pub offset: u64,
    pub len: u64,
}

/// Resolve a `/Resources/XObject` dictionary's `/Image` entries that the
/// engine can stream-paint: DeviceRGB/DeviceGray, 8 bpc, raw or single-stage
/// Flate, no `/SMask`/`/Mask`/`/Group`, identity `/Matrix`, normal (file
/// resident) objects. Everything else is skipped so `Do` falls back to MuPDF.
pub fn images_from_res(store: &Store, res: &Val) -> Result<Vec<ImageX>> {
    let Some(dict) = res
        .as_dict()
        .and_then(|d| d.get(b"XObject"))
        .and_then(|s| s.as_dict())
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        // Indirect reference to the stream object (inline images: skip).
        let Some((num, _)) = val.as_ref() else {
            continue;
        };
        let Some(obj) = store.get(num)? else {
            continue;
        };
        let Some((sdict, start, len, _)) = obj.as_stream() else {
            continue;
        };
        match sdict.get(b"Subtype") {
            Some(Val::Name(n)) if n.as_ref() == b"Image" => {}
            _ => continue,
        }
        // Masks/groups/rotations are not this path.
        if sdict.get(b"SMask").is_some()
            || sdict.get(b"Mask").is_some()
            || sdict.get(b"Group").is_some()
        {
            continue;
        }
        if let Some(m) = num_array(sdict, b"Matrix", 6)? {
            if m != [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] {
                continue;
            }
        }
        let (Some(w), Some(h)) = (sdict.get_int(b"Width"), sdict.get_int(b"Height")) else {
            continue;
        };
        if w <= 0 || h <= 0 {
            continue;
        }
        let comps = match sdict.get(b"ColorSpace") {
            Some(Val::Name(n)) if n.as_ref() == b"DeviceRGB" => 3,
            Some(Val::Name(n)) if n.as_ref() == b"DeviceGray" => 1,
            _ => continue,
        };
        if sdict.get_int(b"BitsPerComponent") != Some(8) {
            continue;
        }
        // Filter: absent (raw samples) or a single FlateDecode; predictors
        // and multi-stage chains stay with MuPDF.
        let (filters, parms) = decompress::filter_chain(sdict);
        let flate = match filters.len() {
            0 => false,
            1 => {
                if filters[0] != *b"FlateDecode" || parms[0].predictor > 1 {
                    continue;
                }
                true
            }
            _ => continue,
        };
        let Some(len) = len else {
            continue;
        };
        // The stream must be a normal (file-resident) object: `start` is then
        // a file offset, which is what the painter seeks to.
        match store.xref.get(num) {
            Some(Entry::Norm { .. }) => {}
            _ => continue,
        }
        // /Decode: keep only when non-identity (painter fast-paths empty).
        let decode = num_array(sdict, b"Decode", 2 * comps as usize)?
            .filter(|d| {
                d.iter()
                    .enumerate()
                    .any(|(i, v)| if i % 2 == 0 { *v != 0.0 } else { *v != 1.0 })
            })
            .unwrap_or_default();
        out.push(ImageX {
            name: name.as_ref().to_vec(),
            w: w as u32,
            h: h as u32,
            comps,
            smooth: sdict
                .get(b"Interpolate")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            decode,
            flate,
            offset: start as u64,
            len,
        });
    }
    Ok(out)
}

/// Resolve a page's `/Resources/XObject` image entries (with `/Parent`
/// inheritance). `page_obj` is the page's object number.
pub fn page_images(store: &Store, page_obj: u32) -> Result<Vec<ImageX>> {
    let Some(res) = inherit(store, page_obj, b"Resources")? else {
        return Ok(Vec::new());
    };
    images_from_res(store, &res)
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

/// A Form's own `/Resources`, resolved (see ISO 32000-1 §8.8: a Form's
/// content resolves names against ITS resources, never the caller's).
#[derive(Default)]
struct FormResources {
    xobjects: Vec<XObject>,
    gstates: Vec<ExtGState>,
    shadings: Vec<Shading>,
    images: Vec<ImageX>,
}

/// Resolve a `/Resources` dictionary into the four resource kinds a Form's
/// content can consume. `visited` carries the object numbers along the
/// resolution path (cycle guard for the XObject chain); `depth` caps the
/// recursion.
fn form_resources(
    store: &Store,
    res: &Val,
    visited: &mut HashSet<u32>,
    depth: usize,
) -> Result<FormResources> {
    Ok(FormResources {
        xobjects: xobjects_from_res(store, res, visited, depth)?,
        gstates: crate::gstate::gstates_from_res(store, res, depth)?,
        shadings: crate::shade::shadings_from_res(store, res)?,
        images: images_from_res(store, res)?,
    })
}

/// The `/Resources` key of a stream dict, dereferenced when indirect.
fn res_of<'a>(sdict: &Dict<'a>, store: &Store<'a>) -> Result<Option<Val<'a>>> {
    match sdict.get(b"Resources") {
        None => Ok(None),
        Some(v) => match v.as_ref() {
            Some((num, _)) => store.get(num),
            None => Ok(Some(v.clone())),
        },
    }
}

/// `/Group /I true` — isolated transparency group. MuPDF's rule: `/I`
/// absent (or a plain `/Group`) means NOT isolated; only an explicit
/// `/I true` isolates. Indirect `/Group` dicts are resolved.
fn group_isolated(store: &Store, sdict: &Dict) -> Result<bool> {
    let Some(g) = sdict.get(b"Group") else {
        return Ok(false);
    };
    let g = match g.as_ref() {
        Some((num, _)) => store.get(num)?,
        None => Some(g.clone()),
    };
    Ok(g.and_then(|v| {
        v.as_dict()
            .and_then(|d| d.get(b"I"))
            .and_then(|v| v.as_bool())
    }) == Some(true))
}

/// Resolve a `/Resources/XObject` dictionary into renderable Form XObjects,
/// each carrying its OWN recursively resolved resources. `visited` guards
/// cycles (a Form referencing an ancestor leaves that entry unresolved, so
/// `Do` on it errors and the caller falls back); `depth` caps the recursion.
fn xobjects_from_res(
    store: &Store,
    res: &Val,
    visited: &mut HashSet<u32>,
    depth: usize,
) -> Result<Vec<XObject>> {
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
        let isolated = group_isolated(store, sdict)?;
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
        // The Form's own resources: recursive, cycle-guarded, depth-capped.
        let fr = match (
            res_of(sdict, store)?,
            val.as_ref(),
            depth + 1 < RES_DEPTH_CAP,
        ) {
            (Some(rv), path, true) => {
                if let Some((num, _)) = path {
                    visited.insert(num);
                }
                let r = form_resources(store, &rv, visited, depth + 1);
                if let Some((num, _)) = path {
                    visited.remove(&num);
                }
                r?
            }
            _ => FormResources::default(),
        };
        out.push(XObject {
            name: name.as_ref().to_vec(),
            content,
            bbox,
            matrix,
            isolated,
            xobjects: fr.xobjects,
            gstates: fr.gstates,
            shadings: fr.shadings,
            images: fr.images,
        });
    }
    Ok(out)
}

/// Resolve a page's `/Resources/XObject` dictionary (with `/Parent`
/// inheritance) into renderable Form XObjects. `page_obj` is the page's
/// object number.
pub fn page_xobjects(store: &Store, page_obj: u32) -> Result<Vec<XObject>> {
    let Some(res) = inherit(store, page_obj, b"Resources")? else {
        return Ok(Vec::new());
    };
    xobjects_from_res(store, &res, &mut HashSet::new(), 0)
}

/// Resolve a single object as a Form XObject (decoded content plus `/Matrix`,
/// `/BBox` and its own resources), regardless of `/Group`. Used for soft-mask
/// `/G` sources, which are referenced by object number rather than by a
/// `/Resources/XObject` name. Returns `None` when the object is absent or not
/// a `/Form` stream.
pub fn resolve_form(store: &Store, obj: u32) -> Result<Option<XObject>> {
    resolve_form_at(store, obj, 0)
}

/// `resolve_form` with the SMask-source recursion depth (`depth >= cap`
/// returns `None`: an honest MuPDF fallback, never a stack overflow).
pub(crate) fn resolve_form_at(store: &Store, obj: u32, depth: usize) -> Result<Option<XObject>> {
    if depth >= RES_DEPTH_CAP {
        return Ok(None);
    }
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
    let fr = match res_of(sdict, store)? {
        Some(rv) => {
            let mut visited = HashSet::new();
            visited.insert(obj);
            form_resources(store, &rv, &mut visited, depth + 1)?
        }
        None => FormResources::default(),
    };
    Ok(Some(XObject {
        name: Vec::new(),
        content,
        bbox,
        matrix,
        isolated: group_isolated(store, sdict)?,
        xobjects: fr.xobjects,
        gstates: fr.gstates,
        shadings: fr.shadings,
        images: fr.images,
    }))
}
