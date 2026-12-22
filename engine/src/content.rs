//! Page content extraction: `/Contents` (single stream or array of streams)
//! decoded to raw bytes, ready for the content interpreter (Phase 3).

use crate::decompress;
use crate::error::{Error, Result};
use crate::lex::Val;
use crate::store::Store;

/// Decompressed-content budget per page. Most content streams are tiny; the
/// cap guards malformed/zip-bomb files. Raised to fit legitimately huge pages
/// (the arena's abismo carries ~414 MB of content on one 381 km page).
const CONTENT_BUDGET: usize = 512 * 1024 * 1024;

/// Decode one content stream object through its `/Filter` chain (identity,
/// Flate, ASCII85/Hex/RunLength, chains). Anything the engine does not
/// implement errors so callers fall back to MuPDF honestly.
fn decode_stream(store: &Store, num: u32) -> Result<Vec<u8>> {
    let v = store
        .get(num)?
        .ok_or_else(|| Error(format!("content stream {num} missing")))?;
    let Val::Stream { dict, data, .. } = v else {
        return Err(Error(format!("object {num} is not a stream")));
    };
    let (filters, parms) = decompress::filter_chain(&dict);
    decompress::apply_chain(data, &filters, &parms, CONTENT_BUDGET)
}

/// Raw bytes of page object `pn`'s content streams, concatenated in order.
/// A page without `/Contents` yields an empty (blank) page.
pub fn page_contents(store: &Store, pn: u32) -> Result<Vec<u8>> {
    let v = store
        .get(pn)?
        .ok_or_else(|| Error(format!("page object {pn} missing")))?;
    let dict = v
        .as_dict()
        .ok_or_else(|| Error(format!("page object {pn} is not a dict")))?;
    match dict.get(b"Contents") {
        None => Ok(Vec::new()),
        Some(Val::Ref(rn, _)) => decode_stream(store, *rn),
        Some(Val::Array(items)) => {
            let mut out = Vec::new();
            for it in items {
                if let Val::Ref(rn, _) = it {
                    let s = decode_stream(store, *rn)?;
                    // Cumulative global budget: a page with many streams must
                    // not bypass the per-stream cap.
                    if out.len().saturating_add(s.len()) > CONTENT_BUDGET {
                        return Err(Error("page content exceeds budget".into()));
                    }
                    out.extend_from_slice(&s);
                }
            }
            Ok(out)
        }
        Some(_) => Err(Error("/Contents is neither a ref nor an array".into())),
    }
}
