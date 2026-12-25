//! Stream filter pipeline (ISO 32000-1 §7.4).
//!
//! Decoders for the filters PDF streams use, applied in chain order with
//! their `/DecodeParms` (including TIFF Predictor 2 and PNG Predictors 10..15).
//! Filters that are hard or not yet implemented (LZW, DCT/JPEG, CCITT, JBIG2,
//! JPX) return an unsupported-filter error so callers delegate to MuPDF
//! honestly instead of decoding wrong. Every expansion is budget-checked.

use crate::error::{Error, Result};
use crate::lex::{Dict, Val};
use flate2::read::ZlibDecoder;
use std::io::Read;

/// Default decompressed-size budget for a stream (zip-bomb guard).
pub const STREAM_BUDGET: usize = 256 * 1024 * 1024;

pub fn flate(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    ZlibDecoder::new(data)
        .read_to_end(&mut out)
        .map_err(|e| Error(format!("flate decode: {e}")))?;
    Ok(out)
}

/// Decompress with a byte budget: refuses payloads whose decompressed size
/// would exceed `limit` (guards against zip-bomb style xref/object streams).
pub fn flate_limited(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut dec = ZlibDecoder::new(data);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = dec
            .read(&mut buf)
            .map_err(|e| Error(format!("flate decode: {e}")))?;
        if n == 0 {
            break;
        }
        if out.len() + n > limit {
            return Err(Error("decompressed stream exceeds budget".into()));
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

/// `/DecodeParms` values the pipeline needs, extracted as owned ints (no
/// `Dict` lifetime escapes). The predictor/image fields are carried for when
/// native image decoding lands; only `predictor` gates Flate for now.
#[derive(Debug, Clone, Copy, Default)]
pub struct FilterParms {
    pub predictor: i64,
    pub columns: i64,
    pub colors: i64,
    pub bits_per_component: i64,
}

fn parms_from(d: &Dict) -> FilterParms {
    FilterParms {
        predictor: d.get_int(b"Predictor").unwrap_or(1),
        columns: d.get_int(b"Columns").unwrap_or(0),
        colors: d.get_int(b"Colors").unwrap_or(1),
        bits_per_component: d.get_int(b"BitsPerComponent").unwrap_or(8),
    }
}

/// Parse a stream dict's `/Filter` (Name or Array) + `/DecodeParms` (Dict or
/// Array), aligned by index. Missing parms default; a short parms array is
/// padded so every filter has one.
pub fn filter_chain(dict: &Dict) -> (Vec<Vec<u8>>, Vec<FilterParms>) {
    let filters: Vec<Vec<u8>> = match dict.get(b"Filter") {
        Some(Val::Name(n)) => vec![n.to_vec()],
        Some(Val::Array(a)) => a
            .iter()
            .map(|v| match v {
                Val::Name(n) => n.to_vec(),
                _ => b"<invalid-filter>".to_vec(),
            })
            .collect(),
        Some(_) => vec![b"<invalid-filter>".to_vec()],
        None => Vec::new(),
    };
    let mut parms: Vec<FilterParms> = match dict.get(b"DecodeParms") {
        Some(Val::Array(a)) => a
            .iter()
            .map(|v| match v {
                Val::Dict(d) => parms_from(d),
                _ => FilterParms::default(),
            })
            .collect(),
        Some(Val::Dict(d)) => vec![parms_from(d)],
        _ => Vec::new(),
    };
    while parms.len() < filters.len() {
        parms.push(FilterParms::default());
    }
    (filters, parms)
}

/// Apply the filter chain to `data` in order; each filter consumes the
/// previous output and `/DecodeParms[i]` configures filter `i`. An empty
/// chain is identity. `budget` caps every intermediate expansion.
pub fn apply_chain(
    data: &[u8],
    filters: &[Vec<u8>],
    parms: &[FilterParms],
    budget: usize,
) -> Result<Vec<u8>> {
    if filters.is_empty() {
        if data.len() > budget {
            return Err(Error("stream exceeds budget".into()));
        }
        return Ok(data.to_vec());
    }
    let first_parm = parms.first().copied().unwrap_or_default();
    let mut cur = decode_one(data, &filters[0], first_parm, budget)?;
    for (i, name) in filters.iter().enumerate().skip(1) {
        let parm = parms.get(i).copied().unwrap_or_default();
        cur = decode_one(&cur, name, parm, budget)?;
    }
    Ok(cur)
}

fn unsupported(name: &[u8]) -> Error {
    Error(format!(
        "unsupported filter {}",
        String::from_utf8_lossy(name)
    ))
}

fn decode_one(data: &[u8], name: &[u8], parm: FilterParms, budget: usize) -> Result<Vec<u8>> {
    match name {
        b"ASCIIHexDecode" | b"AHx" => ascii_hex(data, budget),
        b"ASCII85Decode" | b"A85" => ascii85(data, budget),
        b"RunLengthDecode" | b"RL" => run_length(data, budget),
        b"FlateDecode" | b"Fl" => {
            let raw = flate_limited(data, budget)?;
            if parm.predictor > 1 {
                unpredict(&raw, parm, budget)
            } else {
                Ok(raw)
            }
        }
        // Hard/complex filters: honest MuPDF fallback for now (Stage B).
        b"LZWDecode" | b"LZW" | b"DCTDecode" | b"DCT" | b"CCITTFaxDecode" | b"CCF"
        | b"JBIG2Decode" | b"JPXDecode" => Err(unsupported(name)),
        other => Err(Error(format!(
            "unknown filter {}",
            String::from_utf8_lossy(other)
        ))),
    }
}

/// Undo TIFF Predictor 2 or PNG Predictors 10..=15 (ISO 32000-1 §7.4.4.4).
pub fn unpredict(raw: &[u8], parm: FilterParms, budget: usize) -> Result<Vec<u8>> {
    let pred = parm.predictor;
    if pred <= 1 {
        return Ok(raw.to_vec());
    }
    let cols = if parm.columns > 0 {
        parm.columns as usize
    } else {
        1
    };
    let colors = if parm.colors > 0 {
        parm.colors as usize
    } else {
        1
    };
    let bpc = if parm.bits_per_component > 0 {
        parm.bits_per_component as usize
    } else {
        8
    };
    if !(1..=16).contains(&bpc) || colors > 16 || cols > 100_000_000 {
        return Err(Error("unsupported predictor geometry".into()));
    }
    let bpp = (colors.saturating_mul(bpc)).div_ceil(8).max(1);
    let row_bits = cols.saturating_mul(colors).saturating_mul(bpc);
    let row_bytes = row_bits.div_ceil(8);
    if row_bytes == 0 {
        return Err(Error("empty predictor row".into()));
    }
    if pred == 2 {
        // TIFF Predictor 2: horizontal differencing.
        if bpc != 8 {
            return Err(Error("TIFF predictor bpc != 8 unsupported".into()));
        }
        let mut out = raw.to_vec();
        for row in out.chunks_exact_mut(row_bytes) {
            for i in bpp..row_bytes {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        return Ok(out);
    }
    if !(10..=15).contains(&pred) {
        return Err(Error(format!("unsupported predictor {pred}")));
    }
    let stride = row_bytes + 1;
    if !raw.len().is_multiple_of(stride) {
        return Err(Error("PNG predictor stream length mismatch".into()));
    }
    let rows = raw.len() / stride;
    let out_len = rows.saturating_mul(row_bytes);
    if out_len > budget {
        return Err(Error("predictor output exceeds budget".into()));
    }
    let mut out = vec![0u8; out_len];
    let mut prev = vec![0u8; row_bytes];
    for r in 0..rows {
        let src = &raw[r * stride..(r + 1) * stride];
        let ftype = src[0];
        let srow = &src[1..];
        let drow = &mut out[r * row_bytes..(r + 1) * row_bytes];
        unfilter_png_row(ftype, srow, &prev, drow, bpp)?;
        prev.copy_from_slice(drow);
    }
    Ok(out)
}

/// Apply one PNG scanline unfilter pass (`ftype` 0..=4) from `srow` using `prev`.
pub fn unfilter_png_row(
    ftype: u8,
    srow: &[u8],
    prev: &[u8],
    drow: &mut [u8],
    bpp: usize,
) -> Result<()> {
    let n = drow.len();
    match ftype {
        0 => drow.copy_from_slice(srow),
        1 => {
            for i in 0..n {
                let left = if i >= bpp { drow[i - bpp] } else { 0 };
                drow[i] = srow[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..n {
                drow[i] = srow[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..n {
                let left = if i >= bpp { drow[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                drow[i] = srow[i].wrapping_add(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..n {
                let a = if i >= bpp { drow[i - bpp] as i32 } else { 0 };
                let b = prev[i] as i32;
                let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                let p = a + b - c;
                let pa = (p - a).abs();
                let pb = (p - b).abs();
                let pc = (p - c).abs();
                let pr = if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                };
                drow[i] = srow[i].wrapping_add(pr as u8);
            }
        }
        _ => return Err(Error(format!("invalid PNG predictor byte {ftype}"))),
    }
    Ok(())
}

/// ASCIIHexDecode (§7.4.2.2): hex digits, `>` ends, whitespace skipped, an
/// odd trailing digit is padded with a trailing 0.
fn ascii_hex(data: &[u8], budget: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for &b in data {
        if b == b'>' {
            break;
        }
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return Err(Error("ASCIIHex: invalid digit".into())),
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h * 16 + v);
                hi = None;
            }
        }
    }
    if let Some(h) = hi {
        out.push(h * 16); // odd digit: pad a trailing 0 (ISO hex rule)
    }
    if out.len() > budget {
        return Err(Error("ASCIIHex output exceeds budget".into()));
    }
    Ok(out)
}

/// ASCII85Decode (§7.4.2.3): groups of 5 chars → 4 bytes, `z` → 4 zero
/// bytes, `~>` ends, whitespace skipped, a truncated final group is padded
/// with `u` and yields `count - 1` bytes.
fn ascii85(data: &[u8], budget: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut group = [0u32; 5];
    let mut count = 0usize;
    for &b in data {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'~' {
            break; // `~>` end-of-data
        }
        if b == b'z' {
            if count != 0 {
                return Err(Error("ASCII85: 'z' inside a group".into()));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            if out.len() > budget {
                return Err(Error("ASCII85 output exceeds budget".into()));
            }
            continue;
        }
        if !(b'!'..=b'u').contains(&b) {
            return Err(Error("ASCII85: invalid character".into()));
        }
        group[count] = (b - b'!') as u32;
        count += 1;
        if count == 5 {
            let mut val = 0u32;
            for &g in &group {
                val = val * 85 + g;
            }
            out.extend_from_slice(&val.to_be_bytes());
            count = 0;
        }
    }
    if count > 0 {
        if count == 1 {
            return Err(Error("ASCII85: dangling character".into()));
        }
        let mut val = 0u32;
        for (i, &g0) in group.iter().enumerate() {
            let g = if i < count { g0 } else { 84 }; // pad with 'u'
            val = val * 85 + g;
        }
        let bytes = val.to_be_bytes();
        out.extend_from_slice(&bytes[..count - 1]);
    }
    if out.len() > budget {
        return Err(Error("ASCII85 output exceeds budget".into()));
    }
    Ok(out)
}

/// RunLengthDecode (§7.4.2.1): `n < 128` copies the next n+1 literals,
/// `129..=255` repeats the next byte 257-n times, `128` is end-of-data.
fn run_length(data: &[u8], budget: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let n = data[i];
        i += 1;
        if n == 128 {
            break; // EOD
        } else if n < 128 {
            let count = (n as usize) + 1;
            if i + count > data.len() {
                return Err(Error("RunLength: truncated literal run".into()));
            }
            out.extend_from_slice(&data[i..i + count]);
            i += count;
        } else {
            if i >= data.len() {
                return Err(Error("RunLength: truncated repeat".into()));
            }
            let b = data[i];
            i += 1;
            let count = 257 - (n as usize);
            if out.len() + count > budget {
                return Err(Error("RunLength output exceeds budget".into()));
            }
            out.resize(out.len() + count, b);
        }
        if out.len() > budget {
            return Err(Error("RunLength output exceeds budget".into()));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lex::Parser;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn zlib_compress(data: &[u8]) -> Vec<u8> {
        let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
        e.write_all(data).unwrap();
        e.finish().unwrap()
    }

    /// Reference ASCII85 encoder (test oracle for the decoder): 4-byte groups
    /// → 5 base-85 digits; a partial group is left-aligned and emits len+1.
    fn ascii85_encode(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in data.chunks(4) {
            let mut v = 0u32;
            for &b in chunk {
                v = (v << 8) | b as u32;
            }
            v <<= (4 - chunk.len()) * 8;
            let mut digits = [0u8; 5];
            let mut tmp = v;
            for i in (0..5).rev() {
                digits[i] = (tmp % 85) as u8;
                tmp /= 85;
            }
            for &d in &digits[..chunk.len() + 1] {
                out.push(b'!' + d);
            }
        }
        out
    }

    #[test]
    fn ascii_hex_basic_and_odd_pad() {
        assert_eq!(ascii_hex(b"48656C6C6F>", 1024).unwrap(), b"Hello");
        assert_eq!(ascii_hex(b"4>", 1024).unwrap(), &[0x40]); // odd digit pads 0
        assert_eq!(ascii_hex(b" 4a b>", 1024).unwrap(), &[0x4a, 0xb0]);
    }

    #[test]
    fn ascii85_groups_z_and_partial() {
        assert_eq!(ascii85(b"z", 1024).unwrap(), &[0, 0, 0, 0]);
        assert_eq!(ascii85(b"!!!!!", 1024).unwrap(), &[0, 0, 0, 0]);
        // 4-char partial group -> 3 bytes (padded with 'u').
        assert_eq!(ascii85(b"!!!!", 1024).unwrap(), &[0, 0, 0]);
        // "!<N?+" decodes to 0x01020304.
        assert_eq!(ascii85(b"!<N?+", 1024).unwrap(), &[1, 2, 3, 4]);
    }

    #[test]
    fn ascii85_roundtrip_encode_decode() {
        let data: Vec<u8> = (0u32..200).map(|i| (i % 256) as u8).collect();
        let enc = ascii85_encode(&data);
        assert_eq!(ascii85(&enc, 1 << 20).unwrap(), data);
    }

    #[test]
    fn run_length_literal_repeat_eod() {
        // n=2 -> copy 3 literals "abc"; then 128 -> EOD.
        assert_eq!(
            run_length(&[2, b'a', b'b', b'c', 128], 1024).unwrap(),
            b"abc"
        );
        // n=255 -> repeat next byte 257-255 = 2 times.
        assert_eq!(run_length(&[255, b'x'], 1024).unwrap(), b"xx");
    }

    #[test]
    fn filter_chain_parses_name_array_and_parms() {
        let v = Parser::new(b"<< /Filter /FlateDecode >>")
            .next_val()
            .unwrap();
        let (f, p) = filter_chain(v.as_dict().unwrap());
        assert_eq!(f, vec![b"FlateDecode".to_vec()]);
        assert_eq!(p.len(), 1);
        let v = Parser::new(
            b"<< /Filter [ /ASCII85Decode /FlateDecode ] \
               /DecodeParms [ << >> << /Predictor 2 >> ] >>",
        )
        .next_val()
        .unwrap();
        let (f, p) = filter_chain(v.as_dict().unwrap());
        assert_eq!(f.len(), 2);
        assert_eq!(p[0].predictor, 1);
        assert_eq!(p[1].predictor, 2);
    }

    #[test]
    fn apply_chain_identity_and_flate() {
        // Empty chain is identity.
        assert_eq!(apply_chain(b"raw", &[], &[], 1024).unwrap(), b"raw");
        // Flate round-trip.
        let comp = zlib_compress(b"hello flate world");
        assert_eq!(
            apply_chain(&comp, &[b"FlateDecode".to_vec()], &[], 1024).unwrap(),
            b"hello flate world"
        );
    }

    #[test]
    fn apply_chain_two_stage_ascii85_flate() {
        let plain = b"streamed content with a chain";
        let enc = ascii85_encode(&zlib_compress(plain));
        let chain = [b"ASCII85Decode".to_vec(), b"FlateDecode".to_vec()];
        assert_eq!(apply_chain(&enc, &chain, &[], 1 << 20).unwrap(), plain);
    }

    #[test]
    fn unsupported_filters_error() {
        for name in [
            "LZWDecode",
            "DCTDecode",
            "CCITTFaxDecode",
            "JBIG2Decode",
            "JPXDecode",
        ] {
            let r = decode_one(b"x", name.as_bytes(), FilterParms::default(), 1024);
            assert!(r.is_err(), "{name} should be unsupported");
        }
        // Flate with an invalid predictor (e.g. 99) or bad payload fails cleanly.
        let parm = FilterParms {
            predictor: 99,
            ..Default::default()
        };
        assert!(decode_one(&zlib_compress(b"abc"), b"FlateDecode", parm, 1024).is_err());
    }

    #[test]
    fn png_and_tiff_predictors_roundtrip() {
        // PNG Up predictor (filter byte 2): row 0 = [10, 20], row 1 delta = [5, 5] -> [15, 25].
        let enc = zlib_compress(&[2, 10, 20, 2, 5, 5]);
        let parm = FilterParms {
            predictor: 12,
            columns: 2,
            colors: 1,
            bits_per_component: 8,
        };
        assert_eq!(
            decode_one(&enc, b"FlateDecode", parm, 1024).unwrap(),
            vec![10, 20, 15, 25]
        );
        // TIFF Predictor 2: [10, 5, 2] -> [10, 15, 17].
        let tiff = zlib_compress(&[10, 5, 2]);
        let parm2 = FilterParms {
            predictor: 2,
            columns: 3,
            colors: 1,
            bits_per_component: 8,
        };
        assert_eq!(
            decode_one(&tiff, b"FlateDecode", parm2, 1024).unwrap(),
            vec![10, 15, 17]
        );
    }
}
