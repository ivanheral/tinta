//! Optional Content Groups & Membership Dictionaries (ISO 32000-1 §8.11).
//!
//! Parses `/Catalog/OCProperties/D` default visibility state (`BaseState`,
//! `ON`, `OFF`) and resolves page `/Resources/Properties` entries of type
//! `/OCG` or `/OCMD` (`/P`: `/AllOn`, `/AnyOn`, `/AnyOff`, `/AllOff`).
//! Unsupported entries (e.g. `/VE` visibility expressions) map to `None` so
//! the interpreter triggers an honest MuPDF fallback on `/OC BDC`.

use std::collections::HashSet;

use crate::error::Result;
use crate::lex::Val;
use crate::pages::resolve_val;
use crate::store::Store;

/// Document-level default optional-content visibility state.
#[derive(Clone, Debug, Default)]
pub struct OcConfig {
    /// True when the catalog declares `/OCProperties`.
    pub present: bool,
    /// Default state for OCGs not explicitly listed in `/ON` or `/OFF`.
    base_on: bool,
    on: HashSet<u32>,
    off: HashSet<u32>,
}

impl OcConfig {
    /// Load `/OCProperties` from the document catalog (returns default empty
    /// config when absent).
    pub fn from_catalog(store: &Store) -> Result<Self> {
        let Some(cat_num) = store.xref.root else {
            return Ok(Self::default());
        };
        let Some(cat) = store.get(cat_num)? else {
            return Ok(Self::default());
        };
        let Some(cat_d) = cat.as_dict() else {
            return Ok(Self::default());
        };
        let Some(ocp) = resolve_val(store, cat_d.get(b"OCProperties"))? else {
            return Ok(Self::default());
        };
        let Some(ocp_d) = ocp.as_dict() else {
            return Ok(Self::default());
        };
        let mut cfg = Self {
            present: true,
            base_on: true,
            on: HashSet::new(),
            off: HashSet::new(),
        };
        if let Some(d_val) = resolve_val(store, ocp_d.get(b"D"))? {
            if let Some(d) = d_val.as_dict() {
                if let Some(Val::Name(bs)) = d.get(b"BaseState") {
                    if bs.as_ref() == b"OFF" {
                        cfg.base_on = false;
                    }
                }
                if let Some(Val::Array(arr)) = resolve_val(store, d.get(b"ON"))? {
                    for it in arr {
                        if let Some((n, _)) = it.as_ref() {
                            cfg.on.insert(n);
                        }
                    }
                }
                if let Some(Val::Array(arr)) = resolve_val(store, d.get(b"OFF"))? {
                    for it in arr {
                        if let Some((n, _)) = it.as_ref() {
                            cfg.off.insert(n);
                        }
                    }
                }
            }
        }
        Ok(cfg)
    }

    pub fn is_on(&self, obj_num: u32) -> bool {
        if self.off.contains(&obj_num) {
            false
        } else if self.on.contains(&obj_num) {
            true
        } else {
            self.base_on
        }
    }

    /// Evaluate visibility of a `/Type /OCG` or `/Type /OCMD` dictionary.
    /// Returns `None` for unsupported constructs (e.g. `/VE`).
    fn eval_entry(&self, store: &Store, obj_num: u32, v: &Val) -> Result<Option<bool>> {
        let Some(d) = v.as_dict() else {
            return Ok(None);
        };
        match d.get(b"Type") {
            Some(Val::Name(n)) if n.as_ref() == b"OCG" => Ok(Some(self.is_on(obj_num))),
            Some(Val::Name(n)) if n.as_ref() == b"OCMD" => {
                if d.contains_key(b"VE") {
                    return Ok(None);
                }
                let mut states = Vec::new();
                match resolve_val(store, d.get(b"OCGs"))? {
                    None => return Ok(Some(true)),
                    Some(Val::Array(arr)) => {
                        for it in arr {
                            if let Some((n, _)) = it.as_ref() {
                                states.push(self.is_on(n));
                            } else if !matches!(it, Val::Null) {
                                return Ok(None);
                            }
                        }
                    }
                    Some(single) => {
                        if let Some((n, _)) = single.as_ref() {
                            states.push(self.is_on(n));
                        } else if let Some((n, _)) = d.get_ref(b"OCGs") {
                            states.push(self.is_on(n));
                        } else if !matches!(single, Val::Null) {
                            return Ok(None);
                        }
                    }
                }
                if states.is_empty() {
                    return Ok(Some(true));
                }
                let policy = match d.get(b"P") {
                    None => &b"AnyOn"[..],
                    Some(Val::Name(n)) => n.as_ref(),
                    _ => return Ok(None),
                };
                let vis = match policy {
                    b"AnyOn" => states.iter().any(|&s| s),
                    b"AllOn" => states.iter().all(|&s| s),
                    b"AnyOff" => states.iter().any(|&s| !s),
                    b"AllOff" => states.iter().all(|&s| !s),
                    _ => return Ok(None),
                };
                Ok(Some(vis))
            }
            _ => Ok(None),
        }
    }
}

/// Resolve a page's `/Resources/Properties` dictionary into `(name, visibility)`
/// pairs for `/OC /<name> BDC ... EMC` sequences.
pub fn properties_from_res(
    store: &Store,
    res: &Val,
    cfg: &OcConfig,
) -> Result<Vec<(Vec<u8>, Option<bool>)>> {
    if !cfg.present {
        return Ok(Vec::new());
    }
    let Some(sub) = crate::pages::res_subdict(store, res, b"Properties")? else {
        return Ok(Vec::new());
    };
    let Some(dict) = sub.as_dict() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (name, val) in dict.iter() {
        let obj_num = val.as_ref().map(|(n, _)| n).unwrap_or(0);
        let Some(resolved) = resolve_val(store, Some(val))? else {
            out.push((name.as_ref().to_vec(), None));
            continue;
        };
        let vis = cfg.eval_entry(store, obj_num, &resolved)?;
        out.push((name.as_ref().to_vec(), vis));
    }
    Ok(out)
}
