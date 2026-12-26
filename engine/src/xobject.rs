//! Page Form-XObject resolution: `/Resources/XObject` entries whose
//! `/Subtype` is `/Form` are resolved — decoded content plus `/BBox`,
//! `/Matrix` and `/Group /I` — so the interpreter can recurse into them with
//! the `Do` operator. A form with `/Group /I true` is an isolated
//! transparency group (the interpreter renders it offscreen and composites);
//! a form with a plain `/Group` passes through. Image XObjects the engine
//! cannot stream-paint are skipped: `Do` on their names finds nothing and the
//! caller falls back to MuPDF honestly.

use crate::decompress::{self, FilterParms, STREAM_BUDGET};
use crate::error::{Error, Result};
use crate::font::Font;
use crate::gstate::ExtGState;
use crate::lex::{Dict, Val};
use crate::pages::inherit_res;
use crate::pattern::Pattern;
use crate::shade::Shading;
use crate::store::Store;
use crate::xref::Entry;
use std::collections::HashSet;
use std::sync::Arc;

/// Cap on recursive `/Resources` resolution of nested Form XObjects: a
/// pathological chain (or a cycle the visited-set misses) stops here with
/// empty resources, so `Do` on the missing name errors and the caller falls
/// back to MuPDF instead of overflowing the stack.
const RES_DEPTH_CAP: usize = 32;

/// One resolved `/XObject` entry (subtype `/Form`).
#[derive(Clone, Debug)]
pub struct XObject {
    /// Indirect PDF object number (0 for inline/synthetic forms). Used to key
    /// isolated transparency-group caches without hashing/aliasing content.
    pub obj_num: u32,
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
    /// The Form's own `/Resources/Font` entries (ISO 32000-1 §8.8).
    pub fonts: Vec<(Vec<u8>, Font)>,
    /// The Form's own `/Resources/Pattern` entries (ISO 32000-1 §8.7.3).
    pub patterns: Vec<(Vec<u8>, Pattern)>,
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
    /// Optional TIFF/PNG predictor parameters from `/DecodeParms`.
    pub predictor: FilterParms,
    /// Byte offset + length of the (compressed) stream in the source file.
    pub offset: u64,
    pub len: u64,
    /// Optional pre-decoded RGB8 buffer (`w * h * 3`) for images using
    /// `/Indexed` colorspaces, multi-stage filter chains, or `/SMask`
    /// (bounded to <= 4 MP so giant images stay streamed from disk).
    pub decoded_rgb: Option<Arc<Vec<u8>>>,
    /// Optional per-image `/SMask` alpha buffer (`smask_size.0 * smask_size.1`).
    pub smask_alpha: Option<Arc<Vec<u8>>>,
    pub smask_size: (u32, u32),
}

const MAX_PREDECODED_IMAGE_PX: u64 = 4_000_000;

fn resolve_indexed_palette(store: &Store, cs_arr: &[Val]) -> Result<Option<(usize, Vec<u8>)>> {
    // [/Indexed base hival lookup] (ISO 32000-1 §8.6.6.3)
    if cs_arr.len() != 4 {
        return Ok(None);
    }
    let base_comps = match crate::pages::resolve_val(store, cs_arr.get(1))? {
        Some(Val::Name(n)) if n.as_ref() == b"DeviceRGB" => 3usize,
        Some(Val::Name(n)) if n.as_ref() == b"DeviceGray" => 1usize,
        _ => return Ok(None),
    };
    let Some(hival) = crate::pages::resolve_val(store, cs_arr.get(2))?
        .and_then(|v| v.as_i64())
        .filter(|&h| (0..=255).contains(&h))
    else {
        return Ok(None);
    };
    let n_entries = (hival as usize) + 1;
    let need = n_entries * base_comps;
    let lookup_raw = match crate::pages::resolve_val(store, cs_arr.get(3))? {
        Some(Val::Str(s)) => s.as_ref().to_vec(),
        Some(Val::Stream { dict, data, .. }) => {
            let (filters, parms) = decompress::filter_chain(&dict);
            decompress::apply_chain(data, &filters, &parms, 65536)?
        }
        _ => return Ok(None),
    };
    if lookup_raw.len() < need {
        return Ok(None);
    }
    let mut rgb_lut = vec![0u8; n_entries * 3];
    for i in 0..n_entries {
        if base_comps == 3 {
            rgb_lut[i * 3] = lookup_raw[i * 3];
            rgb_lut[i * 3 + 1] = lookup_raw[i * 3 + 1];
            rgb_lut[i * 3 + 2] = lookup_raw[i * 3 + 2];
        } else {
            let g = lookup_raw[i];
            rgb_lut[i * 3] = g;
            rgb_lut[i * 3 + 1] = g;
            rgb_lut[i * 3 + 2] = g;
        }
    }
    Ok(Some((hival as usize, rgb_lut)))
}

type DecodedMask = ((u32, u32), Arc<Vec<u8>>);

fn decode_image_smask(store: &Store, sm_val: &Val) -> Result<Option<DecodedMask>> {
    let Some(obj) = crate::pages::resolve_val(store, Some(sm_val))? else {
        return Ok(None);
    };
    let Some((sdict, _, _, data)) = obj.as_stream() else {
        return Ok(None);
    };
    if !matches!(sdict.get(b"Subtype"), Some(Val::Name(n)) if n.as_ref() == b"Image") {
        return Ok(None);
    }
    if sdict.get_int(b"BitsPerComponent") != Some(8) {
        return Ok(None);
    }
    if !matches!(sdict.get(b"ColorSpace"), Some(Val::Name(n)) if n.as_ref() == b"DeviceGray") {
        return Ok(None);
    }
    let (Some(w), Some(h)) = (sdict.get_int(b"Width"), sdict.get_int(b"Height")) else {
        return Ok(None);
    };
    if w <= 0 || h <= 0 || (w as u64).saturating_mul(h as u64) > MAX_PREDECODED_IMAGE_PX {
        return Ok(None);
    }
    let (filters, parms) = decompress::filter_chain(sdict);
    let mut raw = match decompress::apply_chain(data, &filters, &parms, STREAM_BUDGET) {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    let need = (w as usize) * (h as usize);
    if raw.len() < need {
        return Ok(None);
    }
    raw.truncate(need);
    if let Some(dec) = num_array(sdict, b"Decode", 2)? {
        let (dl, dh) = (dec[0], dec[1]);
        if dl != 0.0 || dh != 1.0 {
            for px in &mut raw {
                let v = dl + (*px as f64 / 255.0) * (dh - dl);
                *px = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Ok(Some(((w as u32, h as u32), Arc::new(raw))))
}

/// Resolve a `/Resources/XObject` dictionary's `/Image` entries. Standard
/// DeviceRGB/DeviceGray 8-bpc raw/single-Flate images stream straight from
/// disk; `/Indexed`, multi-stage filter chains, and `/SMask` images up to
/// 4 MP pre-decode into memory. Unsupported codecs/masks stay with MuPDF.
pub fn images_from_res(store: &Store, res: &Val) -> Result<Vec<ImageX>> {
    let Some(sub) = crate::pages::res_subdict(store, res, b"XObject")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = sub.as_dict() else {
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
        let Some((sdict, start, len, data)) = obj.as_stream() else {
            continue;
        };
        match sdict.get(b"Subtype") {
            Some(Val::Name(n)) if n.as_ref() == b"Image" => {}
            _ => continue,
        }
        // Color-key masks/groups/optional-content are not this path.
        if sdict.get(b"Mask").is_some()
            || sdict.get(b"Group").is_some()
            || sdict.get(b"OC").is_some()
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
        if sdict.get_int(b"BitsPerComponent") != Some(8) {
            continue;
        }
        let px_count = (w as u64).saturating_mul(h as u64);
        let cs_val = crate::pages::resolve_val(store, sdict.get(b"ColorSpace"))?;
        let mut indexed: Option<(usize, Vec<u8>)> = None;
        let comps: u8 = match cs_val.as_ref() {
            Some(Val::Name(n)) if n.as_ref() == b"DeviceRGB" => 3,
            Some(Val::Name(n)) if n.as_ref() == b"DeviceGray" => 1,
            Some(Val::Array(arr)) if matches!(arr.first(), Some(Val::Name(n)) if n.as_ref() == b"Indexed") =>
            {
                if px_count > MAX_PREDECODED_IMAGE_PX {
                    continue;
                }
                let Some(pal) = resolve_indexed_palette(store, arr)? else {
                    continue;
                };
                indexed = Some(pal);
                1
            }
            _ => continue,
        };
        let (filters, parms) = decompress::filter_chain(sdict);
        let has_smask = sdict.get(b"SMask").is_some();
        let simple_stream = indexed.is_none()
            && !has_smask
            && match filters.len() {
                0 => true,
                1 => {
                    (filters[0] == *b"FlateDecode" || filters[0] == *b"Fl")
                        && (parms[0].predictor <= 1
                            || parms[0].predictor == 2
                            || (10..=15).contains(&parms[0].predictor))
                }
                _ => false,
            };
        let smooth = sdict
            .get(b"Interpolate")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        // Keep huge plain images (> 512x512) streamed from disk (RSS-safe for
        // gigapixel); pre-decode small ones so rotated/alpha/blend/smask images
        // (e.g. rotated icons/stamps) render natively instead of falling back.
        if simple_stream && (px_count > 262_144 || smooth) {
            let (Some(len), Some(Entry::Norm { .. })) = (len, store.xref.get(num)) else {
                continue;
            };
            let flate = !filters.is_empty();
            let predictor = if flate {
                parms[0]
            } else {
                FilterParms::default()
            };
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
                smooth,
                decode,
                flate,
                predictor,
                offset: start as u64,
                len,
                decoded_rgb: None,
                smask_alpha: None,
                smask_size: (0, 0),
            });
            continue;
        }
        // Pre-decoded path (<= 4 MP): /Indexed, multi-stage filters, or /SMask.
        if px_count > MAX_PREDECODED_IMAGE_PX {
            continue;
        }
        let raw = match decompress::apply_chain(data, &filters, &parms, STREAM_BUDGET) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let need = (w as usize) * (h as usize) * (comps as usize);
        if raw.len() < need {
            continue;
        }
        let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
        if let Some((hival, lut)) = indexed {
            // /Decode on /Indexed defaults to [0, 2^bpc - 1]; skip custom /Decode.
            if sdict.get(b"Decode").is_some() {
                continue;
            }
            for i in 0..(w as usize) * (h as usize) {
                let idx = (raw[i] as usize).min(hival);
                rgb[i * 3] = lut[idx * 3];
                rgb[i * 3 + 1] = lut[idx * 3 + 1];
                rgb[i * 3 + 2] = lut[idx * 3 + 2];
            }
        } else {
            let decode = num_array(sdict, b"Decode", 2 * comps as usize)?.unwrap_or_default();
            for i in 0..(w as usize) * (h as usize) {
                if comps == 1 {
                    let mut v = raw[i] as f64 / 255.0;
                    if decode.len() == 2 {
                        v = (decode[0] + v * (decode[1] - decode[0])).clamp(0.0, 1.0);
                    }
                    let b = (v * 255.0).round() as u8;
                    rgb[i * 3] = b;
                    rgb[i * 3 + 1] = b;
                    rgb[i * 3 + 2] = b;
                } else {
                    for ch in 0..3 {
                        let mut v = raw[i * 3 + ch] as f64 / 255.0;
                        if decode.len() == 6 {
                            v = (decode[ch * 2] + v * (decode[ch * 2 + 1] - decode[ch * 2]))
                                .clamp(0.0, 1.0);
                        }
                        rgb[i * 3 + ch] = (v * 255.0).round() as u8;
                    }
                }
            }
        }
        let (smask_size, smask_alpha) = if let Some(sm_val) = sdict.get(b"SMask") {
            match decode_image_smask(store, sm_val)? {
                Some((sz, buf)) => (sz, Some(buf)),
                None => continue,
            }
        } else {
            ((0, 0), None)
        };
        out.push(ImageX {
            name: name.as_ref().to_vec(),
            w: w as u32,
            h: h as u32,
            comps: 3,
            smooth,
            decode: Vec::new(),
            flate: false,
            predictor: FilterParms::default(),
            offset: 0,
            len: 0,
            decoded_rgb: Some(Arc::new(rgb)),
            smask_alpha,
            smask_size,
        });
    }
    Ok(out)
}

/// Resolve a page's `/Resources/XObject` image entries (with `/Parent`
/// inheritance). `page_obj` is the page's object number.
pub fn page_images(store: &Store, page_obj: u32) -> Result<Vec<ImageX>> {
    let Some(res) = inherit_res(store, page_obj)? else {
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
    fonts: Vec<(Vec<u8>, Font)>,
    patterns: Vec<(Vec<u8>, Pattern)>,
}

/// Resolve a `/Resources` dictionary into the resource kinds a Form's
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
        xobjects: xobjects_from_res_inner(store, res, visited, depth)?,
        gstates: crate::gstate::gstates_from_res(store, res, depth)?,
        shadings: crate::shade::shadings_from_res(store, res)?,
        images: images_from_res(store, res)?,
        fonts: crate::font::fonts_from_res(store, res)?,
        patterns: crate::pattern::patterns_from_res(store, res)?,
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

/// `/Group /I true` — isolated transparency group. Also detects `/K true`
/// (knockout) or unsupported non-isolated transparency groups so callers can
/// fall back to MuPDF when needed.
fn group_isolated(store: &Store, sdict: &Dict) -> Result<(bool, bool)> {
    let Some(g) = sdict.get(b"Group") else {
        return Ok((false, false));
    };
    let g = match g.as_ref() {
        Some((num, _)) => store.get(num)?,
        None => Some(g.clone()),
    };
    let Some(gd) = g.as_ref().and_then(|v| v.as_dict()) else {
        return Ok((false, false));
    };
    let isolated = gd.get(b"I").and_then(|v| v.as_bool()) == Some(true);
    let knockout = gd.get(b"K").and_then(|v| v.as_bool()) == Some(true);
    let unsupported_cs = gd.contains_key(b"CS")
        && !matches!(
            gd.get(b"CS"),
            Some(Val::Name(n)) if n.as_ref() == b"DeviceRGB" || n.as_ref() == b"DeviceGray"
        );
    Ok((isolated, knockout || unsupported_cs))
}

/// Public entry for `Doc::page_bundle`.
pub fn xobjects_from_res(store: &Store, res: &Val) -> Result<Vec<XObject>> {
    xobjects_from_res_inner(store, res, &mut HashSet::new(), 0)
}

/// Resolve a `/Resources/XObject` dictionary into renderable Form XObjects,
/// each carrying its OWN recursively resolved resources. `visited` guards
/// cycles (a Form referencing an ancestor leaves that entry unresolved, so
/// `Do` on it errors and the caller falls back); `depth` caps the recursion.
fn xobjects_from_res_inner(
    store: &Store,
    res: &Val,
    visited: &mut HashSet<u32>,
    depth: usize,
) -> Result<Vec<XObject>> {
    let Some(sub) = crate::pages::res_subdict(store, res, b"XObject")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = sub.as_dict() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        // Cycle guard: skip ancestor references so `Do` falls back to MuPDF.
        if let Some((num, _)) = val.as_ref() {
            if visited.contains(&num) {
                continue;
            }
        }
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
        // Optional content (/OC): skip so `Do` falls back to MuPDF (`capa_xobject`).
        if sdict.get(b"OC").is_some() {
            continue;
        }
        let (isolated, group_unsupported) = group_isolated(store, sdict)?;
        if group_unsupported {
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
            obj_num: val.as_ref().map(|(n, _)| n).unwrap_or(0),
            name: name.as_ref().to_vec(),
            content,
            bbox,
            matrix,
            isolated,
            xobjects: fr.xobjects,
            gstates: fr.gstates,
            shadings: fr.shadings,
            images: fr.images,
            fonts: fr.fonts,
            patterns: fr.patterns,
        });
    }
    Ok(out)
}

/// Resolve a page's `/Resources/XObject` dictionary (with `/Parent`
/// inheritance) into renderable Form XObjects. `page_obj` is the page's
/// object number.
pub fn page_xobjects(store: &Store, page_obj: u32) -> Result<Vec<XObject>> {
    let Some(res) = inherit_res(store, page_obj)? else {
        return Ok(Vec::new());
    };
    xobjects_from_res_inner(store, &res, &mut HashSet::new(), 0)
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
    let (isolated, group_unsupported) = group_isolated(store, sdict)?;
    if group_unsupported {
        return Ok(None);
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
        obj_num: obj,
        name: Vec::new(),
        content,
        bbox,
        matrix,
        isolated,
        xobjects: fr.xobjects,
        gstates: fr.gstates,
        shadings: fr.shadings,
        images: fr.images,
        fonts: fr.fonts,
        patterns: fr.patterns,
    }))
}
