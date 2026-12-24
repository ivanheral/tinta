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

/// One resolved embedded font (owns its TrueType bytes).
pub struct Font {
    face: OwnedFace,
    /// `/Type0` with `/Identity-H`: 2-byte codes are CIDs used directly as
    /// glyph IDs (`/CIDToGIDMap /Identity`).
    identity_h: bool,
}

impl Font {
    fn face(&self) -> &Face<'_> {
        self.face.as_face_ref()
    }

    /// Glyph id for a character code: a 1-byte WinAnsi code (simple fonts) or
    /// a 2-byte CID (Type0 Identity-H). `None` when unmapped / out of range.
    pub fn glyph(&self, code: u32) -> Option<owned_ttf_parser::GlyphId> {
        let f = self.face();
        if self.identity_h {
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
    let Some(dict) = res
        .as_dict()
        .and_then(|d| d.get(b"Font"))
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

/// The `/FontFile2` stream of a font descriptor, decoded.
fn fontfile2(store: &Store, d: &Dict) -> Result<Option<Vec<u8>>> {
    // /FontDescriptor (maybe indirect).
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
    // /FontFile2 (maybe indirect stream).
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
    Ok(Some(bytes))
}

/// Parse a font dictionary into a rasterisable face, or `None` when the
/// subtype is not engine-supported (base-14 / CFF / Type3).
fn parse_font(store: &Store, d: &Dict) -> Result<Option<Font>> {
    let subtype: Vec<u8> = match d.get(b"Subtype") {
        Some(Val::Name(n)) => n.as_ref().to_vec(),
        _ => return Ok(None),
    };
    match subtype.as_slice() {
        b"TrueType" => {
            let Some(bytes) = fontfile2(store, d)? else {
                return Ok(None);
            };
            Ok(Some(Font {
                face: owned(bytes)?,
                identity_h: false,
            }))
        }
        b"Type0" => {
            // Composite: the descendant CIDFontType2 carries the font file;
            // /Identity-H makes 2-byte codes CIDs == glyph ids.
            let enc_identity =
                matches!(d.get(b"Encoding"), Some(Val::Name(n)) if n.as_ref() == b"Identity-H");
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
            // /CIDToGIDMap must be /Identity (or absent) for GID == CID.
            let identity_map = match cid.get(b"CIDToGIDMap") {
                None => true,
                Some(Val::Name(n)) => n.as_ref() == b"Identity",
                Some(_) => false, // a stream map: not this path
            };
            if !identity_map {
                return Ok(None);
            }
            let Some(bytes) = fontfile2(store, cid)? else {
                return Ok(None);
            };
            Ok(Some(Font {
                face: owned(bytes)?,
                identity_h: enc_identity,
            }))
        }
        _ => Ok(None),
    }
}

fn owned(bytes: Vec<u8>) -> Result<OwnedFace> {
    OwnedFace::from_vec(bytes, 0).map_err(|e| Error(format!("font parse: {e}")))
}
