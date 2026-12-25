//! Embedded TrueType font resolution for the content interpreter.
//!
//! The arena monsters embed Noto Sans subsets as `/FontFile2` TrueType streams
//! (simple `/TrueType` with WinAnsi, and `/Type0` Identity-H for the composite
//! case). This module resolves those into owned faces (`owned_ttf_parser`) so
//! the interpreter can rasterise glyphs with `ab_glyph_rasterizer`. Base-14 /
//! non-embedded fonts are NOT resolved: `Tf` on them finds no font and the
//! page falls back to MuPDF honestly.

use crate::decompress::{self, STREAM_BUDGET};
use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use crate::pages::inherit_res;
use crate::store::Store;
use owned_ttf_parser::{AsFaceRef, Face, OwnedFace};

/// WinAnsiEncoding bytes 0x80..0x9F (the rest of 0xA0..0xFF is Latin-1, and
/// 0x00..0x7F is ASCII). `None` = unmapped control slot.
const WINANSI_HIGH: [Option<char>; 32] = [
    Some('€'),
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    Some('‘'),
    Some('’'),
    Some('“'),
    Some('”'),
    Some('•'),
    Some('–'),
    Some('—'),
    Some('˜'),
    Some('™'),
    Some('š'),
    Some('›'),
    Some('œ'),
    None,
    Some('ž'),
    Some('Ÿ'),
];

/// Map a simple-font byte code through WinAnsiEncoding to a Unicode scalar.
fn winansi(code: u32) -> Option<char> {
    match code {
        0x00..=0x7F => Some(char::from(code as u8)),
        0x80..=0x9F => WINANSI_HIGH[(code - 0x80) as usize],
        0xA0..=0xFF => Some(char::from(code as u8)), // Latin-1 supplement
        _ => None,
    }
}

use std::fmt;
use std::sync::Arc;

/// One resolved embedded font (cheaply cloneable via `Arc`).
#[derive(Clone)]
pub struct Font {
    inner: Arc<FontInner>,
}

struct FontInner {
    face: OwnedFace,
    /// `/Type0` with `/Identity-H`: 2-byte codes are CIDs used directly as
    /// glyph IDs (`/CIDToGIDMap /Identity`).
    identity_h: bool,
    /// Simple font `/FirstChar` and `/Widths` (in 1000-unit text space), if present.
    first_char: u32,
    widths: Vec<f64>,
    /// Type0 `/DW` default width and `/W` per-CID overrides (in 1000-unit text space).
    dw: f64,
    w_map: std::collections::HashMap<u32, f64>,
}

impl fmt::Debug for Font {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Font")
            .field("identity_h", &self.inner.identity_h)
            .finish()
    }
}

impl Font {
    pub fn is_identity_h(&self) -> bool {
        self.inner.identity_h
    }

    fn face(&self) -> &Face<'_> {
        self.inner.face.as_face_ref()
    }

    /// Glyph id for a character code: a 1-byte WinAnsi code (simple fonts) or
    /// a 2-byte CID (Type0 Identity-H). `None` when unmapped / out of range.
    pub fn glyph(&self, code: u32) -> Option<owned_ttf_parser::GlyphId> {
        let f = self.face();
        if self.inner.identity_h {
            let n = f.tables().maxp.number_of_glyphs.get() as u32;
            (code < n).then_some(owned_ttf_parser::GlyphId(code as u16))
        } else {
            winansi(code).and_then(|ch| f.glyph_index(ch))
        }
    }

    /// Horizontal advance in font units.
    pub fn advance(&self, gid: owned_ttf_parser::GlyphId) -> f64 {
        self.face().glyph_hor_advance(gid).unwrap_or(0) as f64
    }

    /// Horizontal advance in thousandths of text-space em (ISO 32000-1 §9.4.4),
    /// preferring `/Widths` or `/W` / `/DW` from the PDF font dictionary when present.
    pub fn advance_thousandths(&self, code: u32, gid: owned_ttf_parser::GlyphId) -> f64 {
        if self.inner.identity_h {
            if let Some(&w) = self.inner.w_map.get(&code) {
                return w;
            }
            if !self.inner.w_map.is_empty() || self.inner.dw > 0.0 {
                return self.inner.dw;
            }
        } else if !self.inner.widths.is_empty() && code >= self.inner.first_char {
            if let Some(&w) = self
                .inner
                .widths
                .get((code - self.inner.first_char) as usize)
            {
                return w;
            }
        }
        let upem = self.upem();
        if upem > 0.0 {
            self.advance(gid) / upem * 1000.0
        } else {
            0.0
        }
    }

    /// Units per em of the font.
    pub fn upem(&self) -> f64 {
        self.face().units_per_em() as f64
    }

    /// Feed the glyph's outline (font-space coordinates) into `builder`.
    pub fn outline(
        &self,
        gid: owned_ttf_parser::GlyphId,
        builder: &mut dyn owned_ttf_parser::OutlineBuilder,
    ) {
        self.face().outline_glyph(gid, builder);
    }
}

/// Resolve a `/Resources/Font` dictionary into the embedded fonts the engine
/// can rasterise. Unresolvable subtypes (base-14 Type1, CFF) are skipped so
/// `Tf` on them errors and the caller falls back to MuPDF.
pub fn fonts_from_res(store: &Store, res: &Val) -> Result<Vec<(Vec<u8>, Font)>> {
    let Some(sub) = crate::pages::res_subdict(store, res, b"Font")? else {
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
        let Some(obj) = obj else { continue };
        let Some(fdict) = obj.as_dict() else { continue };
        if let Some(font) = parse_font(store, fdict)? {
            out.push((name.as_ref().to_vec(), font));
        }
    }
    Ok(out)
}

/// Resolve a page's `/Resources/Font` dictionary (with `/Parent` inheritance).
pub fn page_fonts(store: &Store, page_obj: u32) -> Result<Vec<(Vec<u8>, Font)>> {
    let Some(res) = inherit_res(store, page_obj)? else {
        return Ok(Vec::new());
    };
    fonts_from_res(store, &res)
}

/// Parse a `/Font` dictionary's `/FontDescriptor` and decode `/FontFile2`.
fn font_descriptor_and_file2(store: &Store, d: &Dict) -> Result<Option<(i64, Vec<u8>)>> {
    let fd_val = match d.get(b"FontDescriptor") {
        None => return Ok(None),
        Some(v) => match v.as_ref() {
            Some((num, _)) => store.get(num)?,
            None => Some(v.clone()),
        },
    };
    let Some(fd_val) = fd_val else {
        return Ok(None);
    };
    let Some(fd) = fd_val.as_dict() else {
        return Ok(None);
    };
    let flags = fd.get_int(b"Flags").unwrap_or(0);
    let ff_val = match fd.get(b"FontFile2") {
        None => return Ok(None),
        Some(v) => match v.as_ref() {
            Some((num, _)) => store.get(num)?,
            None => Some(v.clone()),
        },
    };
    let Some(ff_val) = ff_val else {
        return Ok(None);
    };
    let Some((sdict, _start, _len, data)) = ff_val.as_stream() else {
        return Ok(None);
    };
    let (filters, parms) = decompress::filter_chain(sdict);
    let bytes = decompress::apply_chain(data, &filters, &parms, STREAM_BUDGET)?;
    Ok(Some((flags, bytes)))
}

fn parse_simple_widths(store: &Store, d: &Dict) -> Result<(u32, Vec<f64>)> {
    let first_char = d.get_int(b"FirstChar").unwrap_or(0).max(0) as u32;
    let Some(wval) = crate::pages::resolve_val(store, d.get(b"Widths"))? else {
        return Ok((first_char, Vec::new()));
    };
    let Some(arr) = wval.as_array() else {
        return Ok((first_char, Vec::new()));
    };
    let widths = arr.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
    Ok((first_char, widths))
}

fn parse_cid_widths(
    store: &Store,
    cid: &Dict,
) -> Result<(f64, std::collections::HashMap<u32, f64>)> {
    let dw = cid.get(b"DW").and_then(Val::as_f64).unwrap_or(1000.0);
    let mut map = std::collections::HashMap::new();
    let Some(wval) = crate::pages::resolve_val(store, cid.get(b"W"))? else {
        return Ok((dw, map));
    };
    let Some(arr) = wval.as_array() else {
        return Ok((dw, map));
    };
    let mut i = 0;
    while i < arr.len() {
        let Some(c_start) = arr[i].as_i64() else {
            break;
        };
        i += 1;
        if i >= arr.len() || c_start < 0 {
            break;
        }
        if let Some(sub) = arr[i].as_array() {
            for (k, v) in sub.iter().enumerate() {
                if let Some(w) = v.as_f64() {
                    map.insert(c_start as u32 + k as u32, w);
                }
            }
            i += 1;
        } else if i + 2 < arr.len() {
            let c_end = arr[i].as_i64().unwrap_or(-1);
            let w = arr[i + 1].as_f64().unwrap_or(dw);
            i += 2;
            if c_end >= c_start && (c_end - c_start) <= 65536 {
                for c in c_start..=c_end {
                    map.insert(c as u32, w);
                }
            }
        } else {
            break;
        }
    }
    Ok((dw, map))
}

/// Parse a font dictionary into a rasterisable face, or `None` when the
/// subtype/encoding is not engine-supported (triggers honest MuPDF fallback).
fn parse_font(store: &Store, d: &Dict) -> Result<Option<Font>> {
    let subtype: Vec<u8> = match d.get(b"Subtype") {
        Some(Val::Name(n)) => n.as_ref().to_vec(),
        _ => return Ok(None),
    };
    match subtype.as_slice() {
        b"TrueType" => {
            // Only WinAnsi simple TrueType fonts without custom /Differences or
            // /ToUnicode / symbolic flags are rasterised natively; anything else
            // falls back to MuPDF instead of rendering wrong glyphs.
            if d.contains_key(b"ToUnicode") {
                return Ok(None);
            }
            match crate::pages::resolve_val(store, d.get(b"Encoding"))? {
                None => {}
                Some(Val::Name(n)) if n.as_ref() == b"WinAnsiEncoding" => {}
                Some(_) => return Ok(None),
            }
            let Some((flags, bytes)) = font_descriptor_and_file2(store, d)? else {
                return Ok(None);
            };
            if (flags & 4) != 0 {
                // Symbolic flag: WinAnsi mapping does not apply.
                return Ok(None);
            }
            let (first_char, widths) = parse_simple_widths(store, d)?;
            Ok(Some(Font {
                inner: Arc::new(FontInner {
                    face: owned(bytes)?,
                    identity_h: false,
                    first_char,
                    widths,
                    dw: 0.0,
                    w_map: std::collections::HashMap::new(),
                }),
            }))
        }
        b"Type0" => {
            // Composite: ONLY /Identity-H with /CIDToGIDMap /Identity (or absent)
            // is supported; /Identity-V, named CMaps, and custom stream CMaps
            // must return None so Tf triggers MuPDF fallback.
            if !matches!(d.get(b"Encoding"), Some(Val::Name(n)) if n.as_ref() == b"Identity-H") {
                return Ok(None);
            }
            let Some(arr) = d.get(b"DescendantFonts").and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            let Some(first) = arr.first() else {
                return Ok(None);
            };
            let cid_val = match first.as_ref() {
                Some((num, _)) => store.get(num)?,
                None => Some(first.clone()),
            };
            let Some(cid_val) = cid_val else {
                return Ok(None);
            };
            let Some(cid) = cid_val.as_dict() else {
                return Ok(None);
            };
            let identity_map = match cid.get(b"CIDToGIDMap") {
                None => true,
                Some(Val::Name(n)) => n.as_ref() == b"Identity",
                Some(_) => false,
            };
            if !identity_map {
                return Ok(None);
            }
            let Some((_, bytes)) = font_descriptor_and_file2(store, cid)? else {
                return Ok(None);
            };
            let (dw, w_map) = parse_cid_widths(store, cid)?;
            Ok(Some(Font {
                inner: Arc::new(FontInner {
                    face: owned(bytes)?,
                    identity_h: true,
                    first_char: 0,
                    widths: Vec::new(),
                    dw,
                    w_map,
                }),
            }))
        }
        _ => Ok(None),
    }
}

fn owned(bytes: Vec<u8>) -> Result<OwnedFace> {
    OwnedFace::from_vec(bytes, 0).map_err(|e| Error(format!("font parse: {e}")))
}
