//! Cross-reference layer: classic tables and compressed xref streams
//! (PDF 1.5+), `/Prev` chains with cycle detection. Nothing beyond the xref
//! stream itself is decompressed at open time.

use std::collections::{HashMap, HashSet};

use crate::decompress;
use crate::error::{Error, Result};
use crate::lex::{Parser, Val};

/// Decompressed-size budget for an xref stream (they are small; guards
/// zip-bomb style `/Length` lies).
const XREF_FLATE_BUDGET: usize = 64 * 1024 * 1024;
/// Cap on one `/W` field width in bytes (a field never needs more than 8).
const MAX_W_FIELD: usize = 8;
/// Cap on decoded entries per xref stream (real streams have few; bounds the
/// items buffer regardless of `/Index`/`/Size` claims).
const MAX_XREF_ITEMS: usize = 1 << 22;

/// One cross-reference entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    Free,
    /// Normal object at a file offset, with its generation.
    Norm {
        off: u64,
        gen: u16,
    },
    /// Object `idx` inside object stream `stm`.
    InStm {
        stm: u32,
        idx: u32,
    },
}

/// Merged xref table, stored **sparse** (only real objects): a giant `/Size`
/// in a hostile file cannot blow up memory, because no dense per-object-number
/// array is allocated. Missing numbers read as `Free`.
#[derive(Debug, Clone)]
pub struct Xref {
    pub entries: HashMap<u32, Entry>,
    /// Catalog object number from the newest trailer/xref-dict `/Root`.
    pub root: Option<u32>,
}

impl Xref {
    pub fn get(&self, num: u32) -> Option<Entry> {
        self.entries.get(&num).copied()
    }

    /// Load the xref chain starting at `startxref_offset`. Newer sections
    /// (reached first) override older ones; `/Prev` cycles terminate safely.
    pub fn load(d: &[u8], startxref_offset: u64) -> Result<Self> {
        let mut sections = Vec::new();
        let mut seen_offsets: HashSet<u64> = HashSet::new();
        let mut cur = Some(startxref_offset);
        while let Some(off) = cur {
            if !seen_offsets.insert(off) {
                break; // /Prev cycle: stop, keep what we have.
            }
            let sec = parse_section(d, off as usize)?;
            cur = sec.prev;
            sections.push(sec);
        }
        if sections.is_empty() {
            return Err(Error("empty xref chain".into()));
        }
        // Sparse merge, oldest section first so newer ones override. Only real
        // (non-Free) entries are stored, keeping memory proportional to the
        // actual object count regardless of `/Size`.
        let mut entries: HashMap<u32, Entry> = HashMap::new();
        for sec in sections.iter().rev() {
            for (num, e) in &sec.items {
                entries.insert(*num, *e);
            }
        }
        // Newest section wins for /Root.
        let root = sections.iter().find_map(|s| s.root);
        Ok(Self { entries, root })
    }
}

struct Section {
    items: Vec<(u32, Entry)>,
    prev: Option<u64>,
    root: Option<u32>,
}

fn skip_ws(d: &[u8], mut off: usize) -> usize {
    while off < d.len() && d[off].is_ascii_whitespace() {
        off += 1;
    }
    off
}

fn read_uint(d: &[u8], off: &mut usize) -> Option<u64> {
    while *off < d.len() && d[*off].is_ascii_whitespace() {
        *off += 1;
    }
    let mut v = 0u64;
    let mut any = false;
    while *off < d.len() && d[*off].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add((d[*off] - b'0') as u64);
        *off += 1;
        any = true;
    }
    if any {
        Some(v)
    } else {
        None
    }
}

/// Classic `xref` table: subsections of fixed 20-byte entries.
fn parse_table(d: &[u8], off: usize) -> Result<Section> {
    let mut off = skip_ws(d, off);
    if !d[off..].starts_with(b"xref") {
        return Err(Error("expected xref keyword".into()));
    }
    off += 4;
    let mut items = Vec::new();
    loop {
        off = skip_ws(d, off);
        let Some(start) = read_uint(d, &mut off) else {
            break;
        };
        let Some(count) = read_uint(d, &mut off) else {
            return Err(Error("malformed xref subsection".into()));
        };
        if count > 64_000_000 || start > u32::MAX as u64 {
            return Err(Error("xref subsection out of range".into()));
        }
        off = skip_ws(d, off); // entries start after the header line break
        for i in 0..count {
            if off + 20 > d.len() {
                return Err(Error("truncated xref entry".into()));
            }
            let ent = &d[off..off + 20];
            off += 20;
            let obj_off = std::str::from_utf8(&ent[0..10])
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let gen = std::str::from_utf8(&ent[11..16])
                .ok()
                .and_then(|s| s.trim().parse::<u16>().ok())
                .unwrap_or(0);
            let num = (start as u32).saturating_add(i as u32);
            if ent[17] == b'n' && obj_off != 0 {
                items.push((num, Entry::Norm { off: obj_off, gen }));
            } else if ent[17] == b'f' {
                items.push((num, Entry::Free));
            }
        }
    }
    // Trailer dict (if present) carries /Root, /Prev, /XRefStm, /Encrypt.
    let mut root = None;
    let mut prev = None;
    let after = skip_ws(d, off);
    if d[after..].starts_with(b"trailer") {
        let mut p = Parser::new(&d[(after + 7).min(d.len())..]);
        if let Some(Val::Dict(dict)) = p.next_val() {
            if matches!(dict.get(b"Encrypt"), Some(v) if !matches!(v, Val::Null)) {
                return Err(Error("encrypted PDF unsupported".into()));
            }
            root = dict.get_ref(b"Root").map(|(n, _)| n);
            prev = match dict.get(b"Prev") {
                Some(Val::Int(v)) if *v >= 0 => Some(*v as u64),
                _ => None,
            };
            // Hybrid-reference PDFs (ISO 32000-1 §7.5.8.4): /XRefStm points to a
            // companion cross-reference stream for this section.
            if let Some(Val::Int(xoff)) = dict.get(b"XRefStm") {
                if *xoff >= 0 && (*xoff as usize) < d.len() {
                    if let Ok(xsec) = parse_xref_stream(d, *xoff as usize) {
                        items.extend(xsec.items);
                        if root.is_none() {
                            root = xsec.root;
                        }
                    }
                }
            }
        }
    }
    Ok(Section { items, prev, root })
}

fn parse_section(d: &[u8], off: usize) -> Result<Section> {
    let off = skip_ws(d, off);
    if d[off..].starts_with(b"xref") {
        return parse_table(d, off);
    }
    parse_xref_stream(d, off)
}

/// Compressed xref stream object (`N G obj << /Type /XRef ... >> stream`).
fn parse_xref_stream(d: &[u8], off: usize) -> Result<Section> {
    let mut p = Parser::new(&d[off.min(d.len())..]);
    let _n = p.next_val();
    let _g = p.next_val();
    if p.next_op() != Some(&b"obj"[..]) {
        return Err(Error("expected obj keyword".into()));
    }
    let v = p
        .next_val()
        .ok_or_else(|| Error("xref stream dict missing".into()))?;
    let Some(dict) = v.as_dict() else {
        return Err(Error("xref object is not a dict".into()));
    };
    if !matches!(dict.get(b"Type"), Some(Val::Name(n)) if &**n == b"XRef") {
        return Err(Error("xref object missing /Type /XRef".into()));
    }
    if matches!(dict.get(b"Encrypt"), Some(v) if !matches!(v, Val::Null)) {
        return Err(Error("encrypted PDF unsupported".into()));
    }
    let size = dict
        .get_int(b"Size")
        .filter(|s| *s >= 0)
        .map(|s| s as u32)
        .unwrap_or(0);
    let prev = match dict.get(b"Prev") {
        Some(Val::Int(v)) if *v >= 0 => Some(*v as u64),
        Some(Val::Array(a)) => a
            .first()
            .and_then(|x| x.as_i64())
            .filter(|v| *v >= 0)
            .map(|v| v as u64),
        _ => None,
    };
    let w = match dict.get(b"W").and_then(|v| v.as_array()) {
        Some(a) if a.len() == 3 => {
            let mut it = a.iter().map(|v| v.as_i64().filter(|n| *n >= 0));
            match (it.next(), it.next(), it.next()) {
                (Some(Some(a)), Some(Some(b)), Some(Some(c))) => {
                    if a > MAX_W_FIELD as i64 || b > MAX_W_FIELD as i64 || c > MAX_W_FIELD as i64 {
                        return Err(Error("/W field wider than 8 bytes".into()));
                    }
                    [a as usize, b as usize, c as usize]
                }
                _ => return Err(Error("malformed /W".into())),
            }
        }
        _ => return Err(Error("xref stream missing /W".into())),
    };
    let index: Vec<(u32, u32)> = match dict.get(b"Index").and_then(|v| v.as_array()) {
        Some(a) => {
            let mut out = Vec::new();
            let mut it = a.iter();
            while let Some(s) = it.next() {
                let Some(c) = it.next() else {
                    return Err(Error("odd /Index".into()));
                };
                let s = s
                    .as_i64()
                    .filter(|n| *n >= 0)
                    .ok_or_else(|| Error("negative /Index start".into()))?;
                let c = c
                    .as_i64()
                    .filter(|n| *n >= 0)
                    .ok_or_else(|| Error("negative /Index count".into()))?;
                out.push((s as u32, c as u32));
            }
            if out.is_empty() {
                vec![(0, size)]
            } else {
                out
            }
        }
        None => vec![(0, size)],
    };
    let (filters, parms) = decompress::filter_chain(dict);
    let Some(len) = dict
        .get_int(b"Length")
        .filter(|l| *l >= 0)
        .map(|l| l as usize)
    else {
        return Err(Error("xref stream /Length missing or indirect".into()));
    };
    let Some(start_rel) = p.enter_stream() else {
        return Err(Error("xref stream data missing".into()));
    };
    let Some(start) = off.checked_add(start_rel) else {
        return Err(Error("xref stream offset overflow".into()));
    };
    let Some(end) = start.checked_add(len) else {
        return Err(Error("xref stream length overflow".into()));
    };
    if end > d.len() {
        return Err(Error("xref stream length beyond EOF".into()));
    }
    let raw = decompress::apply_chain(&d[start..end], &filters, &parms, XREF_FLATE_BUDGET)?;
    let entry_size: usize = w
        .iter()
        .try_fold(0usize, |acc, &x| acc.checked_add(x))
        .ok_or_else(|| Error("/W overflow".into()))?;
    let mut items = Vec::new();
    let mut pos = 0;
    for (istart, icount) in index {
        for i in 0..icount {
            if pos + entry_size > raw.len() {
                return Err(Error("truncated xref stream data".into()));
            }
            let (t, f1, f2) = decode_row(&raw[pos..pos + entry_size], w);
            pos += entry_size;
            let e = match t {
                0 => Entry::Free,
                1 => Entry::Norm {
                    off: f1,
                    gen: f2 as u16,
                },
                2 => Entry::InStm {
                    stm: f1 as u32,
                    idx: f2 as u32,
                },
                _ => continue,
            };
            if items.len() >= MAX_XREF_ITEMS {
                break;
            }
            items.push((istart.saturating_add(i), e));
        }
    }
    let root = dict.get_ref(b"Root").map(|(n, _)| n);
    Ok(Section { items, prev, root })
}

fn decode_row(row: &[u8], w: [usize; 3]) -> (u8, u64, u64) {
    let mut pos = 0;
    let field = |row: &[u8], pos: &mut usize, width: usize| -> u64 {
        if width == 0 {
            return 0;
        }
        let end = (*pos + width).min(row.len());
        let mut v = 0u64;
        for &b in &row[*pos..end] {
            v = (v << 8) | b as u64;
        }
        *pos = end;
        v
    };
    let t = field(row, &mut pos, w[0]) as u8;
    let f1 = field(row, &mut pos, w[1]);
    let f2 = field(row, &mut pos, w[2]);
    (t, f1, f2)
}
