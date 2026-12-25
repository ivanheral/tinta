//! Object store: resolves indirect objects through the xref (classic and
//! object-stream entries), with an LRU cache of decompressed object streams
//! bounded by bytes. Indirect chains are depth-guarded; nothing recurses.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::decompress;
use crate::error::{Error, Result};
use crate::lex::{Dict, Parser, Val};
use crate::xref::{Entry, Xref};

const MAX_REF_DEPTH: u32 = 32;

/// Temporary profiling counters: object-stream cache hits vs decompressions.
pub static STM_HITS: AtomicUsize = AtomicUsize::new(0);
pub static STM_DECOMPRESS: AtomicUsize = AtomicUsize::new(0);

/// (hits, decompressions) since process start — diagnostics only.
pub fn cache_stats() -> (usize, usize) {
    (
        STM_HITS.load(Ordering::Relaxed),
        STM_DECOMPRESS.load(Ordering::Relaxed),
    )
}

struct CachedStm {
    data: Vec<u8>,
    /// `/First`: byte offset where the object region starts. Pair offsets in
    /// the header are relative to it (ISO 32000-1 7.5.7 example; MuPDF adds
    /// `/First` to the pair offset — pdf-xref.c `offset = first + ofsbuf[i]`).
    first: usize,
    /// (object number, offset within `data`) pairs from the stream header.
    index: Vec<(u32, u32)>,
    last_used: Cell<u64>,
}

/// LRU cache of decompressed object streams, bounded by total bytes.
pub struct StmCache {
    blobs: HashMap<u32, Rc<CachedStm>>,
    lru: BTreeSet<(u64, u32)>,
    budget: usize,
    used: usize,
    clock: u64,
}

impl StmCache {
    pub fn new(budget: usize) -> Self {
        Self {
            blobs: HashMap::new(),
            lru: BTreeSet::new(),
            budget,
            used: 0,
            clock: 0,
        }
    }

    fn get(&mut self, stm: u32) -> Option<Rc<CachedStm>> {
        let c = self.blobs.get(&stm)?;
        let prev = c.last_used.get();
        self.lru.remove(&(prev, stm));
        c.last_used.set(self.clock);
        self.lru.insert((self.clock, stm));
        self.clock += 1;
        Some(Rc::clone(c))
    }

    fn put(&mut self, stm: u32, blob: Rc<CachedStm>) {
        blob.last_used.set(self.clock);
        // Replacing an existing key must not double-count its bytes or leave a stale lru entry.
        if let Some(old) = self.blobs.insert(stm, Rc::clone(&blob)) {
            self.lru.remove(&(old.last_used.get(), stm));
            self.used = self.used.saturating_sub(old.data.len());
        }
        self.lru.insert((self.clock, stm));
        self.clock += 1;
        self.used += blob.data.len();
        while self.used > self.budget {
            let Some(&(_, victim)) = self.lru.iter().next() else {
                break;
            };
            self.lru.pop_first();
            if let Some(c) = self.blobs.remove(&victim) {
                self.used = self.used.saturating_sub(c.data.len());
            }
        }
    }
}

/// A borrowable view over the file bytes + xref + object-stream cache.
pub struct Store<'a> {
    pub data: &'a [u8],
    pub xref: &'a Xref,
    pub cache: &'a RefCell<StmCache>,
}

impl<'a> Store<'a> {
    pub fn new(data: &'a [u8], xref: &'a Xref, cache: &'a RefCell<StmCache>) -> Self {
        Self { data, xref, cache }
    }

    /// Resolve object `num` to its value (streams included). `None` for free
    /// or out-of-range objects.
    pub fn get(&self, num: u32) -> Result<Option<Val<'a>>> {
        self.get_depth(num, 0)
    }

    fn get_depth(&self, num: u32, depth: u32) -> Result<Option<Val<'a>>> {
        if depth > MAX_REF_DEPTH {
            return Err(Error("indirect reference chain too deep".into()));
        }
        let Some(entry) = self.xref.get(num) else {
            return Ok(None);
        };
        match entry {
            Entry::Free => Ok(None),
            Entry::Norm { off, .. } => self.parse_obj(self.data, off as usize, depth, true),
            Entry::InStm { stm, idx } => {
                // Objects inside an object stream live in the cached buffer;
                // hand back an owned copy so the value outlives the borrow.
                // `idx` is the object's POSITION in the stream (ISO 32000-1
                // 7.5.7, type-2 entry), i.e. the index of its header pair —
                // not its object number.
                let blob = self.load_stm(stm, depth)?;
                let Some(&(_, off)) = blob.index.get(idx as usize) else {
                    return Ok(None);
                };
                let pos = blob.first.saturating_add(off as usize);
                if pos >= blob.data.len() {
                    return Ok(None);
                }
                match self.parse_obj(&blob.data, pos, depth, false)? {
                    Some(v) => Ok(Some(v.to_owned())),
                    None => Ok(None),
                }
            }
        }
    }

    /// Fetch (and cache) a decompressed object stream.
    fn load_stm(&self, stm: u32, depth: u32) -> Result<Rc<CachedStm>> {
        if depth > MAX_REF_DEPTH {
            return Err(Error("object stream chain too deep".into()));
        }
        if let Some(c) = self.cache.borrow_mut().get(stm) {
            STM_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(c);
        }
        STM_DECOMPRESS.fetch_add(1, Ordering::Relaxed);
        // Not cached: locate the stream object and decompress it.
        let Some(entry) = self.xref.get(stm) else {
            return Err(Error(format!("object stream {stm} not in xref")));
        };
        let Entry::Norm { off, .. } = entry else {
            return Err(Error(format!("object stream {stm} is not a normal object")));
        };
        let v = self
            .parse_obj(self.data, off as usize, depth + 1, true)?
            .ok_or_else(|| Error(format!("object stream {stm} unresolvable")))?;
        let Some((dict, _start, _len, data)) = v.as_stream() else {
            return Err(Error(format!("object stream {stm} is not a stream")));
        };
        let dict: Dict = dict.clone();
        let n = dict.get_int(b"N").filter(|n| *n >= 0).unwrap_or(0) as usize;
        let first = dict.get_int(b"First").filter(|f| *f >= 0).unwrap_or(0) as usize;
        // Decode the /Filter chain (bounded so a zip-bomb can't OOM us).
        let (filters, parms) = decompress::filter_chain(&dict);
        let raw = decompress::apply_chain(data, &filters, &parms, decompress::STREAM_BUDGET)?;
        // Header: `n` pairs of (objnum, offset), then the objects.
        // Validate /N and /First against the real buffer before reserving
        // capacity or doing offset arithmetic (hostile headers lie).
        let first = first.min(raw.len());
        let mut p = Parser::new(&raw);
        let mut index = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            let Some(Val::Int(obj_num)) = p.next_val() else {
                break;
            };
            let Some(Val::Int(obj_off)) = p.next_val() else {
                break;
            };
            if obj_off < 0 || obj_off as usize > raw.len() {
                break;
            }
            index.push((obj_num as u32, obj_off as u32));
        }
        let clock = self.cache.borrow().clock;
        let blob = Rc::new(CachedStm {
            data: raw,
            first,
            index,
            last_used: Cell::new(clock),
        });
        self.cache.borrow_mut().put(stm, Rc::clone(&blob));
        Ok(blob)
    }

    /// Parse the object starting at `off`. When `header` is true, `off` must
    /// point at `N G obj`; object-stream members are bare values (`false`).
    fn parse_obj(
        &self,
        d: &'a [u8],
        off: usize,
        depth: u32,
        header: bool,
    ) -> Result<Option<Val<'a>>> {
        if off >= d.len() {
            return Ok(None);
        }
        let mut p = Parser::new(&d[off..]);
        if header {
            let _a = p.next_val();
            let _b = p.next_val();
            if p.next_op() != Some(&b"obj"[..]) {
                return Err(Error(format!("object at {off} missing obj keyword")));
            }
        }
        let Some(v) = p.next_val() else {
            return Err(Error(format!("object at {off} unparseable")));
        };
        // Stream objects: dict followed by the `stream` keyword.
        if matches!(v, Val::Dict(_)) {
            let save = p.pos();
            p.skip_ws();
            let is_stream = matches!(p.next_op(), Some(op) if op == &b"stream"[..]);
            if is_stream {
                if p.peek_byte() == Some(b'\r') {
                    p.advance(1);
                }
                if p.peek_byte() == Some(b'\n') {
                    p.advance(1);
                }
                let start = off + p.pos();
                let Val::Dict(dict) = &v else { unreachable!() };
                let len = match dict.get(b"Length") {
                    Some(Val::Int(i)) if *i >= 0 => *i as usize,
                    Some(Val::Ref(rn, _)) => self
                        .get_depth(*rn, depth + 1)?
                        .and_then(|lv| lv.as_i64())
                        .filter(|l| *l >= 0)
                        .ok_or_else(|| Error("stream indirect /Length invalid".into()))?
                        as usize,
                    _ => return Err(Error("stream missing valid /Length".into())),
                };
                let end = start.saturating_add(len).min(d.len());
                return Ok(Some(Val::Stream {
                    dict: dict.clone(),
                    start,
                    len: Some((end - start) as u64),
                    data: &d[start..end],
                }));
            }
            p.set_pos(save);
        }
        Ok(Some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stm(data: Vec<u8>, index: Vec<(u32, u32)>) -> Rc<CachedStm> {
        Rc::new(CachedStm {
            data,
            first: 0,
            index,
            last_used: Cell::new(0),
        })
    }

    #[test]
    fn lru_evicts_by_budget() {
        let mut cache = StmCache::new(100);
        cache.put(1, stm(vec![0u8; 60], vec![]));
        cache.put(2, stm(vec![0u8; 60], vec![])); // over budget: evict 1 (LRU)
        assert!(cache.get(1).is_none());
        assert!(cache.get(2).is_some());
        assert!(cache.used <= 60);
    }

    #[test]
    fn lru_touch_on_get() {
        let mut cache = StmCache::new(100);
        cache.put(1, stm(vec![0u8; 40], vec![]));
        cache.put(2, stm(vec![0u8; 40], vec![]));
        let _ = cache.get(1); // 1 becomes most recent
        cache.put(3, stm(vec![0u8; 40], vec![])); // evicts 2
        assert!(cache.get(1).is_some());
        assert!(cache.get(2).is_none());
    }
}
