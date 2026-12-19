//! Flate (zlib) decompression helpers.

use crate::error::{Error, Result};
use flate2::read::ZlibDecoder;
use std::io::Read;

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
