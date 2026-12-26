//! PDF Tiling Pattern (`PatternType 1`, ISO 32000-1 §8.7.3) resolution and
//! bottom-up average/tile memoization.
//!
//! Nested tiling patterns form a DAG (for example 42 levels in `babel`,
//! referencing shared child patterns `/A` and `/B`). Memoizing parsed streams
//! by object number avoids exponential parsing, and `OnceLock` caches per
//! pattern let repeated tiling and sub-pixel cutoffs (`step < 0.75 px`) run in
//! linear time without special-casing any benchmark.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use crate::decompress::{self, STREAM_BUDGET};
use crate::error::{Error, Result};
use crate::font::Font;
use crate::gstate::ExtGState;
use crate::lex::{Dict, Val};
use crate::pages::resolve_val;
use crate::shade::Shading;
use crate::store::Store;
use crate::xobject::{images_from_res, xobjects_from_res, ImageX, XObject};

/// Maximum nesting depth when resolving pattern `/Resources/Pattern` chains.
/// `babel` has 42 levels, so keep plenty of headroom while blocking cycles.
const PAT_DEPTH_CAP: usize = 128;

/// Pre-rendered single-period tile buffer (premultiplied RGB + coverage alpha).
#[derive(Clone, Debug)]
pub struct TileBitmap {
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
    pub alpha: Vec<u8>,
}

type TileEntry = ((u32, u32), Arc<TileBitmap>);

/// Shareable, immutable representation of one `PatternType 1` stream.
pub struct PatternInner {
    pub obj_num: u32,
    pub paint_type: i64,
    pub tiling_type: i64,
    pub bbox: [f64; 4],
    pub xstep: f64,
    pub ystep: f64,
    pub matrix: [f64; 6],
    pub content: Vec<u8>,
    pub patterns: Vec<(Vec<u8>, Pattern)>,
    pub xobjects: Vec<XObject>,
    pub gstates: Vec<ExtGState>,
    pub shadings: Vec<Shading>,
    pub images: Vec<ImageX>,
    pub fonts: Vec<(Vec<u8>, Font)>,
    /// Area-averaged premultiplied RGBA `[r, g, b, a]` in `0.0..=1.0` over one
    /// tiling period (`|XStep| x |YStep|`), computed lazily once.
    avg_cache: OnceLock<Option<[f64; 4]>>,
    /// Single-slot resolution-keyed tile cache `(tw, th, bitmap)` for fast
    /// affine resampling when many tiles cover the viewport.
    tile_cache: Mutex<Option<TileEntry>>,
}

/// Shareable, immutable representation of one `PatternType 2` shading pattern.
pub struct ShadingPattern {
    pub matrix: [f64; 6],
    pub shading: Shading,
    /// Optional `/Background` color in shading's color space (ISO 32000-1 §8.7.4.3),
    /// converted to RGB8 for areas outside the shading bounds.
    pub background: Option<[u8; 3]>,
}

#[derive(Clone)]
enum PatternKind {
    Tiling(Arc<PatternInner>),
    Shading(Arc<ShadingPattern>),
}

/// Handle to a parsed tiling or shading pattern, cheaply cloneable across
/// graphics states and nested pattern/XObject calls.
#[derive(Clone)]
pub struct Pattern(PatternKind);

impl fmt::Debug for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            PatternKind::Tiling(p) => f
                .debug_struct("Pattern::Tiling")
                .field("obj_num", &p.obj_num)
                .field("paint_type", &p.paint_type)
                .field("xstep", &p.xstep)
                .field("ystep", &p.ystep)
                .finish(),
            PatternKind::Shading(s) => f
                .debug_struct("Pattern::Shading")
                .field("stype", &s.shading.stype)
                .finish(),
        }
    }
}

impl Pattern {
    pub fn inner(&self) -> &PatternInner {
        match &self.0 {
            PatternKind::Tiling(p) => p,
            PatternKind::Shading(_) => panic!("called inner() on shading pattern"),
        }
    }

    pub fn as_shading(&self) -> Option<&ShadingPattern> {
        match &self.0 {
            PatternKind::Shading(s) => Some(s),
            PatternKind::Tiling(_) => None,
        }
    }

    pub fn avg_rgba(
        &self,
        render_fn: &dyn Fn(&Pattern, u32, u32) -> Result<TileBitmap>,
    ) -> Result<[f64; 4]> {
        let inner = self.inner();
        if let Some(Some(avg)) = inner.avg_cache.get() {
            return Ok(*avg);
        }
        let tile = render_fn(self, 64, 64)?;
        let n = (tile.w as usize) * (tile.h as usize);
        let mut sr = 0u64;
        let mut sg = 0u64;
        let mut sb = 0u64;
        let mut sa = 0u64;
        for i in 0..n {
            sr += tile.rgb[i * 3] as u64;
            sg += tile.rgb[i * 3 + 1] as u64;
            sb += tile.rgb[i * 3 + 2] as u64;
            sa += tile.alpha[i] as u64;
        }
        let denom = (n.max(1) as f64) * 255.0;
        let avg = [
            sr as f64 / denom,
            sg as f64 / denom,
            sb as f64 / denom,
            sa as f64 / denom,
        ];
        let _ = inner.avg_cache.set(Some(avg));
        Ok(avg)
    }

    pub fn cached_tile(
        &self,
        tw: u32,
        th: u32,
        render_fn: &dyn Fn(&Pattern, u32, u32) -> Result<TileBitmap>,
    ) -> Result<Arc<TileBitmap>> {
        let inner = self.inner();
        if let Ok(guard) = inner.tile_cache.lock() {
            if let Some(((cw, ch), ref bmp)) = *guard {
                if cw == tw && ch == th {
                    return Ok(Arc::clone(bmp));
                }
            }
        }
        let bmp = Arc::new(render_fn(self, tw, th)?);
        if let Ok(mut guard) = inner.tile_cache.lock() {
            *guard = Some(((tw, th), Arc::clone(&bmp)));
        }
        Ok(bmp)
    }
}

fn num_array(d: &Dict, key: &[u8], n: usize) -> Result<Option<Vec<f64>>> {
    let Some(v) = d.get(key) else {
        return Ok(None);
    };
    let Some(items) = v.as_array() else {
        return Err(Error(format!("{key:?} is not an array")));
    };
    if items.len() != n {
        return Err(Error(format!("{key:?} must have {n} entries")));
    }
    let mut out = Vec::with_capacity(n);
    for it in items {
        let x = it
            .as_f64()
            .ok_or_else(|| Error(format!("{key:?} entry not a number")))?;
        out.push(x);
    }
    Ok(Some(out))
}

/// Resolve a page's `/Resources/Pattern` entries (with `/Parent` inheritance).
pub fn page_patterns(store: &Store, page_obj: u32) -> Result<Vec<(Vec<u8>, Pattern)>> {
    let Some(res) = crate::pages::inherit_res(store, page_obj)? else {
        return Ok(Vec::new());
    };
    patterns_from_res(store, &res)
}

/// Resolve `/Resources/Pattern` entries from an already-resolved `/Resources`
/// dict (shared memo across calls within a page/resource graph).
pub fn patterns_from_res(store: &Store, res: &Val) -> Result<Vec<(Vec<u8>, Pattern)>> {
    let mut memo = HashMap::new();
    let mut visited = HashSet::new();
    patterns_from_res_inner(store, res, &mut memo, &mut visited, 0)
}

pub(crate) fn patterns_from_res_inner(
    store: &Store,
    res: &Val,
    memo: &mut HashMap<u32, Option<Pattern>>,
    visited: &mut HashSet<u32>,
    depth: usize,
) -> Result<Vec<(Vec<u8>, Pattern)>> {
    if depth >= PAT_DEPTH_CAP {
        return Ok(Vec::new());
    }
    let Some(sub) = crate::pages::res_subdict(store, res, b"Pattern")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = sub.as_dict() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        let obj_num = val.as_ref().map(|(n, _)| n);
        if let Some(num) = obj_num {
            if let Some(cached) = memo.get(&num) {
                if let Some(p) = cached {
                    out.push((name.as_ref().to_vec(), p.clone()));
                }
                continue;
            }
            if visited.contains(&num) {
                continue;
            }
        }
        let obj = match obj_num {
            Some(num) => match store.get(num)? {
                Some(o) => o,
                None => {
                    memo.insert(num, None);
                    continue;
                }
            },
            None => val.clone(),
        };
        let Some((sdict, _, _, data)) = obj.as_stream() else {
            // Shading patterns (PatternType 2) are dicts (inline or indirect).
            if let Some(pdict) = obj.as_dict() {
                if pdict.get_int(b"PatternType") == Some(2) {
                    let matrix = match num_array(pdict, b"Matrix", 6)? {
                        Some(m) => [m[0], m[1], m[2], m[3], m[4], m[5]],
                        None => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    };
                    if let Some(sh_val) = resolve_val(store, pdict.get(b"Shading"))? {
                        if let Some(shading) =
                            crate::shade::shading_from_dict(store, name.as_ref().to_vec(), &sh_val)?
                        {
                            let background = match sh_val
                                .as_dict()
                                .and_then(|sd| sd.get(b"Background"))
                                .and_then(Val::as_array)
                            {
                                None => None,
                                Some(arr) => {
                                    let vals: Option<Vec<f64>> =
                                        arr.iter().map(Val::as_f64).collect();
                                    let Some(vals) = vals else {
                                        continue;
                                    };
                                    match (shading.comps, vals.len()) {
                                        (1, 1) => {
                                            let g = (vals[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                                            Some([g, g, g])
                                        }
                                        (3, 3) => Some([
                                            (vals[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                            (vals[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                            (vals[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                                        ]),
                                        (4, 4) => {
                                            let k1 = 1.0 - vals[3].clamp(0.0, 1.0);
                                            Some([
                                                (((1.0 - vals[0].clamp(0.0, 1.0)) * k1)
                                                    .clamp(0.0, 1.0)
                                                    * 255.0)
                                                    .round()
                                                    as u8,
                                                (((1.0 - vals[1].clamp(0.0, 1.0)) * k1)
                                                    .clamp(0.0, 1.0)
                                                    * 255.0)
                                                    .round()
                                                    as u8,
                                                (((1.0 - vals[2].clamp(0.0, 1.0)) * k1)
                                                    .clamp(0.0, 1.0)
                                                    * 255.0)
                                                    .round()
                                                    as u8,
                                            ])
                                        }
                                        _ => continue,
                                    }
                                }
                            };
                            let pat = Pattern(PatternKind::Shading(Arc::new(ShadingPattern {
                                matrix,
                                shading,
                                background,
                            })));
                            if let Some(num) = obj_num {
                                memo.insert(num, Some(pat.clone()));
                            }
                            out.push((name.as_ref().to_vec(), pat));
                            continue;
                        }
                    }
                }
            }
            if let Some(num) = obj_num {
                memo.insert(num, None);
            }
            continue;
        };
        let Some(num) = obj_num else {
            continue;
        };
        if sdict.get_int(b"PatternType") != Some(1) {
            memo.insert(num, None);
            continue;
        }
        let Some(paint_type) = sdict.get_int(b"PaintType").filter(|t| *t == 1 || *t == 2) else {
            memo.insert(num, None);
            continue;
        };
        let tiling_type = sdict.get_int(b"TilingType").unwrap_or(1);
        let Some(raw_bbox) = num_array(sdict, b"BBox", 4)? else {
            memo.insert(num, None);
            continue;
        };
        let bbox = [
            raw_bbox[0].min(raw_bbox[2]),
            raw_bbox[1].min(raw_bbox[3]),
            raw_bbox[0].max(raw_bbox[2]),
            raw_bbox[1].max(raw_bbox[3]),
        ];
        let Some(xstep) = sdict
            .get_num(b"XStep")
            .filter(|x| x.is_finite() && *x != 0.0)
        else {
            memo.insert(num, None);
            continue;
        };
        let Some(ystep) = sdict
            .get_num(b"YStep")
            .filter(|y| y.is_finite() && *y != 0.0)
        else {
            memo.insert(num, None);
            continue;
        };
        let matrix = match num_array(sdict, b"Matrix", 6)? {
            Some(m) => [m[0], m[1], m[2], m[3], m[4], m[5]],
            None => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        };
        let (filters, parms) = decompress::filter_chain(sdict);
        let content = decompress::apply_chain(data, &filters, &parms, STREAM_BUDGET)?;

        visited.insert(num);
        let res_val = resolve_val(store, sdict.get(b"Resources"))?;
        let (patterns, xobjects, gstates, shadings, images, fonts) = match res_val.as_ref() {
            Some(rv) => (
                patterns_from_res_inner(store, rv, memo, visited, depth + 1)?,
                xobjects_from_res(store, rv)?,
                crate::gstate::gstates_from_res(store, rv, 0)?,
                crate::shade::shadings_from_res(store, rv)?,
                images_from_res(store, rv)?,
                crate::font::fonts_from_res(store, rv)?,
            ),
            None => (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        };
        visited.remove(&num);

        let pat = Pattern(PatternKind::Tiling(Arc::new(PatternInner {
            obj_num: num,
            paint_type,
            tiling_type,
            bbox,
            xstep,
            ystep,
            matrix,
            content,
            patterns,
            xobjects,
            gstates,
            shadings,
            images,
            fonts,
            avg_cache: OnceLock::new(),
            tile_cache: Mutex::new(None),
        })));
        memo.insert(num, Some(pat.clone()));
        out.push((name.as_ref().to_vec(), pat));
    }
    Ok(out)
}
