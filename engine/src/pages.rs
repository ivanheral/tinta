//! Page tree navigation and page metrics.
//!
//! Everything is iterative (explicit loops, no recursion): `/Pages` trees can
//! be a million levels deep (the `infinito` monster), and MuPDF's recursive
//! page-map build stack-overflows on them. Page count is O(1) via `/Count`;
//! navigation walks `/Kids` accumulating counts; inheritable attributes walk
//! `/Parent` with a visited set.

use std::collections::HashSet;

use crate::error::{Error, Result};
use crate::lex::Val;
use crate::store::Store;

/// Dereference `val` if it is an indirect reference `N 0 R`.
pub(crate) fn resolve_val<'a>(store: &Store<'a>, val: Option<&Val<'a>>) -> Result<Option<Val<'a>>> {
    let Some(v) = val else {
        return Ok(None);
    };
    match v.as_ref() {
        Some((num, _)) => store.get(num),
        None => Ok(Some(v.clone())),
    }
}

/// Resolve a sub-dictionary inside `/Resources` (e.g. `/Font`, `/XObject`,
/// `/ExtGState`, `/Shading`), dereferencing when stored as an indirect ref.
pub(crate) fn res_subdict<'a>(
    store: &Store<'a>,
    res: &Val<'a>,
    key: &[u8],
) -> Result<Option<Val<'a>>> {
    let Some(d) = res.as_dict() else {
        return Ok(None);
    };
    resolve_val(store, d.get(key))
}

/// Page geometry in points, with `/Rotate` applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageMetrics {
    pub w_pt: f64,
    pub h_pt: f64,
    pub rotate: i64,
    /// Visible box (CropBox ∩ MediaBox) in *user units* (pre-/UserUnit):
    /// `[x0, y0, x1, y1]`. Renderers map user space to device space from
    /// this box plus `user_unit`.
    pub box_user: [f64; 4],
    /// `/UserUnit` (1.0 when absent).
    pub user_unit: f64,
}

/// Resolve `/Root` -> catalog -> `/Pages` reference.
pub fn root_pages(store: &Store) -> Result<u32> {
    let cat = store
        .xref
        .root
        .ok_or_else(|| Error("no /Root in trailer/xref".into()))?;
    let v = store
        .get(cat)?
        .ok_or_else(|| Error("catalog object missing".into()))?;
    let dict = v
        .as_dict()
        .ok_or_else(|| Error("catalog is not a dict".into()))?;
    dict.get_ref(b"Pages")
        .map(|(n, _)| n)
        .ok_or_else(|| Error("catalog missing /Pages".into()))
}

/// Total page count: O(1) from the root `/Pages` node's `/Count`.
pub fn page_count(store: &Store) -> Result<u64> {
    let root = root_pages(store)?;
    let v = store
        .get(root)?
        .ok_or_else(|| Error("root pages node missing".into()))?;
    let dict = v
        .as_dict()
        .ok_or_else(|| Error("root pages node is not a dict".into()))?;
    let c = dict
        .get_int(b"Count")
        .ok_or_else(|| Error("root pages node missing /Count".into()))?;
    if c < 0 {
        return Err(Error("negative /Count".into()));
    }
    Ok(c as u64)
}

/// Locate the object number of page `idx` (0-based) and return `(page_obj, tree_depth)`.
pub fn page_obj_and_depth(store: &Store, idx: u64) -> Result<(u32, u64)> {
    let root = root_pages(store)?;
    let count = page_count(store)?;
    if idx >= count {
        return Err(Error(format!("page {idx} out of range (count {count})")));
    }
    let mut node = root;
    let mut skip = idx;
    // Step cap: a malformed/cyclic tree must not loop forever.
    let max_steps = (count.saturating_mul(2) + 4096).min(64_000_000);
    for depth in 0..max_steps {
        let v = store
            .get(node)?
            .ok_or_else(|| Error("pages node missing".into()))?;
        let dict = v
            .as_dict()
            .ok_or_else(|| Error("pages node is not a dict".into()))?;
        let kids = dict
            .get(b"Kids")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error("pages node missing /Kids".into()))?;
        let mut descended = false;
        for kid in kids {
            let (kn, _) = kid
                .as_ref()
                .ok_or_else(|| Error("kids entry is not a ref".into()))?;
            let kv = store
                .get(kn)?
                .ok_or_else(|| Error("kid object missing".into()))?;
            let kd = kv
                .as_dict()
                .ok_or_else(|| Error("kid is not a dict".into()))?;
            let is_pages = kd.contains_key(b"Kids")
                || matches!(kd.get(b"Type"), Some(Val::Name(n)) if &**n == b"Pages");
            if is_pages {
                let c = kd
                    .get_int(b"Count")
                    .filter(|c| *c >= 0)
                    .map(|c| c as u64)
                    .unwrap_or(0);
                if skip < c {
                    node = kn;
                    descended = true;
                    break;
                }
                skip -= c;
            } else {
                if skip == 0 {
                    return Ok((kn, depth + 1));
                }
                skip -= 1;
            }
        }
        if !descended {
            return Err(Error("page tree malformed (kids exhausted)".into()));
        }
    }
    Err(Error("page tree too deep / cyclic".into()))
}

/// Locate the object number of page `idx` (0-based). Iterative descent.
pub fn page_obj(store: &Store, idx: u64) -> Result<u32> {
    page_obj_and_depth(store, idx).map(|(pn, _)| pn)
}

/// Single-descent resolution of page `idx`: gathers `PageMetrics`, `/Resources`,
/// `tree_depth`, and `has_annotations` in ONE `/Pages` walk (collecting inherited
/// attributes on the way down so even 1M-deep trees avoid redundant walks).
pub(crate) struct PageVisit<'a> {
    pub page_obj: u32,
    pub depth: u64,
    pub metrics: PageMetrics,
    pub resources: Option<Val<'a>>,
    pub has_annotations: bool,
}

pub(crate) fn visit_page<'a>(store: &Store<'a>, idx: u64) -> Result<PageVisit<'a>> {
    let root = root_pages(store)?;
    let count = page_count(store)?;
    if idx >= count {
        return Err(Error(format!("page {idx} out of range (count {count})")));
    }
    let mut node = root;
    let mut skip = idx;
    let mut inh = Inherited::default();
    let mut res_val: Option<Val<'a>> = None;

    let mut update_inh = |d: &crate::lex::Dict<'a>| -> Result<()> {
        if let Some(x) = d.get(b"MediaBox") {
            inh.media_box = Some(parse_box(x)?);
        }
        if let Some(x) = d.get(b"CropBox") {
            inh.crop_box = Some(parse_box(x)?);
        }
        if let Some(x) = d.get(b"UserUnit") {
            inh.uu_found = true;
            inh.user_unit = x.as_f64();
        }
        if let Some(x) = d.get(b"Rotate") {
            inh.rotate_found = true;
            inh.rotate = x.as_i64();
        }
        if let Some(r) = d.get(b"Resources") {
            res_val = Some(r.clone());
        }
        Ok(())
    };

    let max_steps = (count.saturating_mul(2) + 4096).min(64_000_000);
    for depth in 0..max_steps {
        let v = store
            .get(node)?
            .ok_or_else(|| Error("pages node missing".into()))?;
        let dict = v
            .as_dict()
            .ok_or_else(|| Error("pages node is not a dict".into()))?;
        update_inh(dict)?;
        let kids = dict
            .get(b"Kids")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error("pages node missing /Kids".into()))?;
        let mut descended = false;
        for kid in kids {
            let (kn, _) = kid
                .as_ref()
                .ok_or_else(|| Error("kids entry is not a ref".into()))?;
            let kv = store
                .get(kn)?
                .ok_or_else(|| Error("kid object missing".into()))?;
            let kd = kv
                .as_dict()
                .ok_or_else(|| Error("kid is not a dict".into()))?;
            let is_pages = kd.contains_key(b"Kids")
                || matches!(kd.get(b"Type"), Some(Val::Name(n)) if &**n == b"Pages");
            if is_pages {
                let c = kd
                    .get_int(b"Count")
                    .filter(|c| *c >= 0)
                    .map(|c| c as u64)
                    .unwrap_or(0);
                if skip < c {
                    node = kn;
                    descended = true;
                    break;
                }
                skip -= c;
            } else {
                if skip == 0 {
                    update_inh(kd)?;
                    let has_annotations = match resolve_val(store, kd.get(b"Annots"))? {
                        Some(Val::Array(a)) => !a.is_empty(),
                        Some(Val::Null) | None => false,
                        Some(_) => true,
                    };
                    let resources = resolve_val(store, res_val.as_ref())?;
                    let metrics = metrics_from_inherited(&inh)?;
                    return Ok(PageVisit {
                        page_obj: kn,
                        depth: depth + 1,
                        metrics,
                        resources,
                        has_annotations,
                    });
                }
                skip -= 1;
            }
        }
        if !descended {
            return Err(Error("page tree malformed (kids exhausted)".into()));
        }
    }
    Err(Error("page tree too deep / cyclic".into()))
}

/// Walk `/Parent` chain (iteratively, cycle-guarded) looking for `key`.
pub(crate) fn inherit<'a>(store: &Store<'a>, page: u32, key: &[u8]) -> Result<Option<Val<'a>>> {
    let mut cur = page;
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(page); // the starting node is already inspected; guard cycles
    loop {
        let Some(v) = store.get(cur)? else {
            return Ok(None);
        };
        let Some(d) = v.as_dict() else {
            return Ok(None);
        };
        if let Some(x) = d.get(key) {
            return Ok(Some(x.clone()));
        }
        match d.get(b"Parent").and_then(|v| v.as_ref().map(|(p, _)| p)) {
            Some(p) if seen.insert(p) => cur = p,
            _ => return Ok(None),
        }
    }
}

/// A page's `/Resources` dictionary (with `/Parent` inheritance), resolved
/// through an indirect reference when the node stores it as `N 0 R` (the
/// `infinito` monster keeps `/Resources` only at the root, as a reference).
/// `inherit` alone would hand back the raw `Ref`, and `as_dict()` on a ref is
/// `None` — silently empty resources.
pub(crate) fn inherit_res<'a>(store: &Store<'a>, page: u32) -> Result<Option<Val<'a>>> {
    let res = match inherit(store, page, b"Resources")? {
        None => return Ok(None),
        Some(r) => r,
    };
    match res.as_ref() {
        Some((num, _)) => store.get(num),
        None => Ok(Some(res)),
    }
}

/// Inherited page attributes gathered in a single `/Parent` walk (ISO
/// inheritance: the nearest ancestor that defines each attribute wins).
/// One walk replaces the four per-attribute walks, and the per-walk
/// `HashSet` cycle guards collapse into one. `uu_found`/`rotate_found`
/// record key presence so a malformed value still stops the climb at the
/// nearest definition, exactly like the old per-key `inherit`.
#[derive(Default)]
struct Inherited {
    media_box: Option<[f64; 4]>,
    crop_box: Option<[f64; 4]>,
    user_unit: Option<f64>,
    uu_found: bool,
    rotate: Option<i64>,
    rotate_found: bool,
}

fn parse_box(v: &Val) -> Result<[f64; 4]> {
    let a = v
        .as_array()
        .ok_or_else(|| Error("/MediaBox or /CropBox not an array".into()))?;
    if a.len() != 4 {
        return Err(Error("box array must have 4 numbers".into()));
    }
    let mut out = [0.0; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = a[i]
            .as_f64()
            .ok_or_else(|| Error("box entry not a number".into()))?;
    }
    Ok(out)
}

fn collect_inherited(store: &Store, page: u32) -> Result<Inherited> {
    let mut out = Inherited::default();
    let mut cur = page;
    let mut seen = HashSet::new();
    seen.insert(page);
    while let Some(v) = store.get(cur)? {
        let Some(d) = v.as_dict() else { break };
        if out.media_box.is_none() {
            if let Some(x) = d.get(b"MediaBox") {
                out.media_box = Some(parse_box(x)?);
            }
        }
        if out.crop_box.is_none() {
            if let Some(x) = d.get(b"CropBox") {
                out.crop_box = Some(parse_box(x)?);
            }
        }
        if !out.uu_found {
            if let Some(x) = d.get(b"UserUnit") {
                out.uu_found = true;
                out.user_unit = x.as_f64();
            }
        }
        if !out.rotate_found {
            if let Some(x) = d.get(b"Rotate") {
                out.rotate_found = true;
                out.rotate = x.as_i64();
            }
        }
        if out.media_box.is_some() && out.crop_box.is_some() && out.uu_found && out.rotate_found {
            break; // everything found; no need to keep climbing
        }
        match d.get(b"Parent").and_then(|v| v.as_ref().map(|(p, _)| p)) {
            Some(p) if seen.insert(p) => cur = p,
            _ => break,
        }
    }
    Ok(out)
}

fn metrics_from_inherited(inh: &Inherited) -> Result<PageMetrics> {
    let mb = inh
        .media_box
        .ok_or_else(|| Error("no MediaBox reachable".into()))?;
    let mut x0 = mb[0].min(mb[2]);
    let mut y0 = mb[1].min(mb[3]);
    let mut x1 = mb[0].max(mb[2]);
    let mut y1 = mb[1].max(mb[3]);
    if let Some(cb) = inh.crop_box {
        x0 = x0.max(cb[0].min(cb[2]));
        y0 = y0.max(cb[1].min(cb[3]));
        x1 = x1.min(cb[0].max(cb[2]));
        y1 = y1.min(cb[1].max(cb[3]));
        if x1 < x0 || y1 < y0 {
            return Err(Error("empty visible box".into()));
        }
    }
    let uu = inh
        .user_unit
        .filter(|u| u.is_finite() && *u > 0.0)
        .unwrap_or(1.0);
    let rotate = ((inh.rotate.unwrap_or(0) % 360) + 360) % 360;
    let mut w = (x1 - x0).abs() * uu;
    let mut h = (y1 - y0).abs() * uu;
    if rotate == 90 || rotate == 270 {
        std::mem::swap(&mut w, &mut h);
    }
    if !w.is_finite() || !h.is_finite() {
        return Err(Error("non-finite page size".into()));
    }
    Ok(PageMetrics {
        w_pt: w,
        h_pt: h,
        rotate,
        box_user: [x0, y0, x1, y1],
        user_unit: uu,
    })
}

/// Page metrics: visible box (CropBox intersect MediaBox) scaled by
/// `/UserUnit`, with `/Rotate` applied. All arithmetic in `f64`. Inherited
/// attributes come from one `/Parent` walk (see `collect_inherited`).
pub fn page_metrics(store: &Store, idx: u64) -> Result<PageMetrics> {
    let pn = page_obj(store, idx)?;
    let inh = collect_inherited(store, pn)?;
    metrics_from_inherited(&inh)
}
