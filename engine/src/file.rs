//! File access: mmap with a safe read-into-memory fallback, and `startxref`
//! location per ISO 32000-1 §7.5.4 (last occurrence, read from the tail).

use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result};

pub enum FileData {
    Mmap(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl FileData {
    /// Map the file read-only. Prefer a provably-immutable mapping when the
    /// platform can establish one (`map_if_safe`: memfd-sealed / fs-verity on
    /// Linux); otherwise fall back to a plain read-only mapping, which is what
    /// every production PDF reader uses. Only read the whole file into memory
    /// when even the mapping is unavailable. The read-into-memory path is the
    /// last resort on purpose: mapping a multi-gigabyte PDF must never balloon
    /// RSS to the file size.
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| Error(format!("cannot open {}: {e}", path.display())))?;
        match memmap2::Mmap::map_if_safe(&file) {
            Ok(m) => Ok(Self::Mmap(m)),
            Err(_) => {
                // SAFETY: read-only mapping of an immutable-for-our-purposes
                // file. The only unsafety is the file being truncated or
                // rewritten while mapped; a PDF reader opens files it does not
                // mutate, and a concurrent truncation is no more hazardous here
                // than in any mmap-based reader.
                match unsafe { memmap2::Mmap::map(&file) } {
                    Ok(m) => Ok(Self::Mmap(m)),
                    Err(_) => {
                        let mut buf = Vec::new();
                        std::fs::File::open(path)?.read_to_end(&mut buf)?;
                        Ok(Self::Owned(buf))
                    }
                }
            }
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// Offset of the `startxref` target: the last `startxref` keyword in the file
/// followed by a valid object offset. Scans the tail (spec-conformant files
/// keep it within the last 1024 bytes; we allow 64 KiB for sloppy writers).
pub fn find_startxref(d: &[u8]) -> Result<u64> {
    let window = d.len().saturating_sub(65536);
    let tail = &d[window..];
    // Backward scan for the last b"startxref".
    let pat = b"startxref";
    let mut best: Option<u64> = None;
    let mut i = tail.len();
    while i > 0 {
        if i >= pat.len() && &tail[i - pat.len()..i] == pat {
            let mut j = i;
            while j < tail.len() && tail[j].is_ascii_whitespace() {
                j += 1;
            }
            let num_start = j;
            while j < tail.len() && tail[j].is_ascii_digit() {
                j += 1;
            }
            if j > num_start {
                if let Ok(s) = std::str::from_utf8(&tail[num_start..j]) {
                    if let Ok(off) = s.parse::<u64>() {
                        best = Some(off);
                        break;
                    }
                }
            }
            i = i.saturating_sub(1);
            continue;
        }
        i -= 1;
    }
    let off = best.ok_or_else(|| Error("no startxref found".into()))?;
    if off as usize >= d.len() {
        return Err(Error(format!("startxref offset {off} beyond EOF")));
    }
    Ok(off)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_last_startxref() {
        // File long enough for both offsets to be valid.
        let mut d = b"%PDF-1.7\n".to_vec();
        d.extend(std::iter::repeat_n(b'.', 12_000));
        d.extend_from_slice(b"startxref\n1234\n%%EOF\n");
        assert_eq!(find_startxref(&d).unwrap(), 1234);
        // A stale earlier startxref must not win.
        d.extend_from_slice(b"\nstartxref\n9999\n%%EOF\n");
        assert_eq!(find_startxref(&d).unwrap(), 9999);
    }

    #[test]
    fn rejects_missing_and_beyond_eof() {
        assert!(find_startxref(b"%PDF-1.7\nno trailer\n").is_err());
        let d = b"startxref\n999999999\n%%EOF";
        assert!(find_startxref(d).is_err());
    }
}
