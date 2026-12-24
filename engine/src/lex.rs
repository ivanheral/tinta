//! PDF tokenizer and object model (ISO 32000-1 §7.2), over a byte slice.
//!
//! Zero-copy where possible: numbers/names/strings borrow from the source
//! slice unless an escape sequence forces an allocation. Arrays and dicts are
//! parsed eagerly *per resolved object* (objects are small); the page tree and
//! xref layers stay lazy on top.

use std::borrow::Cow;

/// One parsed PDF object.
#[derive(Debug, Clone)]
pub enum Val<'a> {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    /// Name bytes with `#XX` escapes already decoded.
    Name(Cow<'a, [u8]>),
    /// String bytes with literal/hex escapes already decoded.
    Str(Cow<'a, [u8]>),
    Array(Vec<Val<'a>>),
    Dict(Dict<'a>),
    /// Indirect reference: object number, generation.
    Ref(u32, u16),
    /// Stream: dictionary plus the raw data slice. `/Length` may be an
    /// indirect reference; `Store::get` resolves it and rewrites `data`.
    Stream {
        dict: Dict<'a>,
        start: usize,
        len: Option<u64>,
        data: &'a [u8],
    },
    /// Any other keyword (content-stream operators).
    Op(Cow<'a, [u8]>),
}

/// Dictionary with lookup by name. Insertion order is kept (last duplicate
/// wins on `get`, per ISO 32000-1 §7.3.7).
#[derive(Debug, Clone, Default)]
pub struct Dict<'a>(Vec<(Cow<'a, [u8]>, Val<'a>)>);

impl<'a> Dict<'a> {
    pub fn get(&self, key: &[u8]) -> Option<&Val<'a>> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k.as_ref() == key)
            .map(|(_, v)| v)
    }

    pub fn contains_key(&self, key: &[u8]) -> bool {
        self.get(key).is_some()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, (Cow<'a, [u8]>, Val<'a>)> {
        self.0.iter()
    }

    /// Value of `key` as a reference target.
    pub fn get_ref(&self, key: &[u8]) -> Option<(u32, u16)> {
        match self.get(key) {
            Some(Val::Ref(n, g)) => Some((*n, *g)),
            _ => None,
        }
    }

    /// Value of `key` as an integer.
    pub fn get_int(&self, key: &[u8]) -> Option<i64> {
        match self.get(key) {
            Some(Val::Int(i)) => Some(*i),
            Some(Val::Real(r)) if *r == r.trunc() && r.is_finite() => Some(*r as i64),
            _ => None,
        }
    }

    /// Value of `key` as a float (Int and Real both count as numbers).
    pub fn get_num(&self, key: &[u8]) -> Option<f64> {
        match self.get(key) {
            Some(Val::Int(i)) => Some(*i as f64),
            Some(Val::Real(r)) if r.is_finite() => Some(*r),
            _ => None,
        }
    }
}

impl<'a> Val<'a> {
    pub fn as_dict(&self) -> Option<&Dict<'a>> {
        match self {
            Val::Dict(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Val<'a>]> {
        match self {
            Val::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_ref(&self) -> Option<(u32, u16)> {
        match self {
            Val::Ref(n, g) => Some((*n, *g)),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Val::Int(i) => Some(*i as f64),
            Val::Real(r) if r.is_finite() => Some(*r),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Val::Int(i) => Some(*i),
            Val::Real(r) if r.is_finite() && *r == r.trunc() => Some(*r as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Val::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Val::Null)
    }

    /// Deep-convert borrowed names/strings/operators to owned data. Used for
    /// objects parsed out of cached object streams (whose buffer does not
    /// outlive the resolution call).
    pub fn to_owned(self) -> Val<'static> {
        match self {
            Val::Name(c) => Val::Name(Cow::Owned(c.into_owned())),
            Val::Str(c) => Val::Str(Cow::Owned(c.into_owned())),
            Val::Array(a) => Val::Array(a.into_iter().map(|v| v.to_owned()).collect()),
            Val::Dict(Dict(entries)) => Val::Dict(Dict(
                entries
                    .into_iter()
                    .map(|(k, v)| (Cow::Owned(k.into_owned()), v.to_owned()))
                    .collect(),
            )),
            Val::Op(c) => Val::Op(Cow::Owned(c.into_owned())),
            // Streams never live inside object streams (ISO 32000-1 §7.5.7);
            // defensive: drop the borrowed data reference.
            Val::Stream { .. } => Val::Null,
            Val::Null => Val::Null,
            Val::Bool(b) => Val::Bool(b),
            Val::Int(i) => Val::Int(i),
            Val::Real(r) => Val::Real(r),
            Val::Ref(n, g) => Val::Ref(n, g),
        }
    }

    pub fn as_stream(&self) -> Option<(&Dict<'a>, usize, Option<u64>, &'a [u8])> {
        match self {
            Val::Stream {
                dict,
                start,
                len,
                data,
            } => Some((dict, *start, *len, *data)),
            _ => None,
        }
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, 0x00 | b'\t' | b'\n' | 0x0c | b'\r' | b' ')
}

fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

fn is_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

/// Recursion-depth cap for nested arrays/dicts. ISO allows deep nesting, but
/// hostile files (`arbol_hondo`) must not stack-overflow the parser; 256 is
/// far beyond any real document.
const MAX_DEPTH: usize = 256;
/// Generous cap on one name's raw byte length (real names are < 128 bytes);
/// bounds `nombre_largo`-style monsters without touching real documents.
const MAX_NAME_LEN: usize = 65536;

pub struct Parser<'a> {
    d: &'a [u8],
    pos: usize,
    /// Current array/dict nesting depth (see `MAX_DEPTH`).
    depth: usize,
}

/// Token-level parser. `next_val` parses complete objects (arrays, dicts,
/// streams, indirect refs); `next_op` reads one keyword/operator.
impl<'a> Parser<'a> {
    pub fn new(d: &'a [u8]) -> Self {
        Self {
            d,
            pos: 0,
            depth: 0,
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Move the cursor forward by `n` bytes.
    pub fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.d.len());
    }

    /// Restore a previously saved position.
    pub fn set_pos(&mut self, pos: usize) {
        self.pos = pos.min(self.d.len());
    }

    /// Byte at the cursor without consuming.
    pub fn peek_byte(&self) -> Option<u8> {
        self.d.get(self.pos).copied()
    }

    pub fn skip_ws(&mut self) {
        loop {
            while self.pos < self.d.len() && is_ws(self.d[self.pos]) {
                self.pos += 1;
            }
            if self.pos < self.d.len() && self.d[self.pos] == b'%' {
                while self.pos < self.d.len()
                    && self.d[self.pos] != b'\n'
                    && self.d[self.pos] != b'\r'
                {
                    self.pos += 1;
                }
                continue;
            }
            return;
        }
    }

    /// Like `skip_ws`, but on a bare cursor without moving the parser: used by
    /// the indirect-reference peek, which must not consume on a failed match.
    fn skip_ws_comments(&self, mut p: usize) -> usize {
        loop {
            while p < self.d.len() && is_ws(self.d[p]) {
                p += 1;
            }
            if p < self.d.len() && self.d[p] == b'%' {
                while p < self.d.len() && self.d[p] != b'\n' && self.d[p] != b'\r' {
                    p += 1;
                }
                continue;
            }
            return p;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.d.get(self.pos).copied()
    }

    fn starts_number(&self) -> bool {
        let Some(b) = self.peek() else { return false };
        if is_digit(b) || b == b'.' || b == b'+' || b == b'-' {
            // `+`/`-` only when followed by a digit or dot (else it is an operator).
            if b == b'+' || b == b'-' {
                return matches!(self.d.get(self.pos + 1), Some(x) if is_digit(*x) || *x == b'.');
            }
            return true;
        }
        false
    }

    /// Read one whitespace-delimited token (used for `stream`/`endstream`
    /// keywords and content-stream operators). Returns None at EOF.
    pub fn next_op(&mut self) -> Option<&'a [u8]> {
        self.skip_ws();
        let start = self.pos;
        while let Some(b) = self.peek() {
            if is_ws(b) || is_delim(b) {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            None
        } else {
            Some(&self.d[start..self.pos])
        }
    }

    /// Parse one object, resolving `N G R` into `Val::Ref` (numbers followed
    /// by a number and the keyword `R`). Handles arrays, dicts and streams.
    pub fn next_val(&mut self) -> Option<Val<'a>> {
        self.skip_ws();
        let b = self.peek()?;
        match b {
            b'[' => {
                self.pos += 1;
                if self.depth >= MAX_DEPTH {
                    return None; // hostile deep nesting: give up, don't recurse
                }
                self.depth += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        None => return None,
                        Some(b']') => {
                            self.pos += 1;
                            break;
                        }
                        Some(_) => items.push(self.next_val()?),
                    }
                }
                self.depth -= 1;
                Some(Val::Array(items))
            }
            b'<' if self.d.get(self.pos + 1) == Some(&b'<') => {
                self.pos += 2;
                if self.depth >= MAX_DEPTH {
                    return None;
                }
                self.depth += 1;
                let mut entries: Vec<(Cow<'a, [u8]>, Val<'a>)> = Vec::new();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        None => return None,
                        Some(b'>') if self.d.get(self.pos + 1) == Some(&b'>') => {
                            self.pos += 2;
                            break;
                        }
                        Some(_) => {
                            let key = self.next_name()?;
                            let val = self.next_val()?;
                            entries.push((key, val));
                        }
                    }
                }
                self.depth -= 1;
                Some(Val::Dict(Dict(entries)))
            }
            b'(' => Some(Val::Str(self.next_literal_string()?)),
            b'<' => Some(Val::Str(self.next_hex_string()?)),
            b'/' => Some(Val::Name(self.next_name()?)),
            _ if self.starts_number() => self.next_number_or_ref(),
            _ => self.next_keyword(),
        }
    }

    /// Number token; when it is `N G R`, resolve to `Val::Ref` instead.
    fn next_number_or_ref(&mut self) -> Option<Val<'a>> {
        let v = self.next_number()?;
        let Val::Int(n) = v else { return Some(v) };
        if !(0..=u32::MAX as i64).contains(&n) {
            return Some(Val::Int(n));
        }
        // Peek: whitespace, integer generation, whitespace, `R`. Comments
        // (`%...` to EOL, ISO 32000-1 §7.2.2) count as whitespace between the
        // tokens, so `8 0 %c\nR` is still a reference.
        let mut p = self.skip_ws_comments(self.pos);
        let gen_start = p;
        while p < self.d.len() && is_digit(self.d[p]) {
            p += 1;
        }
        if p > gen_start {
            if let Some(g) = std::str::from_utf8(&self.d[gen_start..p])
                .ok()
                .and_then(|s| s.parse::<u16>().ok())
            {
                let q = self.skip_ws_comments(p);
                if self.d[q..].starts_with(b"R") {
                    let after_r = q + 1;
                    let ok = after_r >= self.d.len()
                        || is_ws(self.d[after_r])
                        || is_delim(self.d[after_r]);
                    if ok {
                        self.pos = after_r;
                        return Some(Val::Ref(n as u32, g));
                    }
                }
            }
        }
        Some(Val::Int(n))
    }

    fn next_number(&mut self) -> Option<Val<'a>> {
        let start = self.pos;
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let mut seen_dot = false;
        let mut seen_exp = false;
        while let Some(b) = self.peek() {
            if is_digit(b) {
                self.pos += 1;
            } else if b == b'.' && !seen_dot && !seen_exp {
                seen_dot = true;
                self.pos += 1;
            } else if (b == b'e' || b == b'E') && !seen_exp {
                // exponent: e/E, optional sign, then at least one digit
                let n1 = self.d.get(self.pos + 1).copied();
                let n2 = self.d.get(self.pos + 2).copied();
                let signed = matches!(n1, Some(x) if x == b'+' || x == b'-');
                let exp = matches!(n1, Some(x) if is_digit(x))
                    || (signed && matches!(n2, Some(x) if is_digit(x)));
                if exp {
                    seen_exp = true;
                    seen_dot = true; // force Real below
                    self.pos += if signed { 2 } else { 1 };
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let text = &self.d[start..self.pos];
        if text.is_empty() {
            return None;
        }
        if !seen_dot && !seen_exp {
            if let Some(i) = std::str::from_utf8(text)
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
            {
                return Some(Val::Int(i));
            }
        }
        std::str::from_utf8(text)
            .ok()?
            .parse::<f64>()
            .ok()
            .map(Val::Real)
    }

    fn next_keyword(&mut self) -> Option<Val<'a>> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if is_ws(b) || is_delim(b) {
                break;
            }
            self.pos += 1;
        }
        let kw = &self.d[start..self.pos];
        match kw {
            b"true" => Some(Val::Bool(true)),
            b"false" => Some(Val::Bool(false)),
            b"null" => Some(Val::Null),
            _ => {
                if kw.is_empty() {
                    None
                } else {
                    Some(Val::Op(Cow::Borrowed(kw)))
                }
            }
        }
    }

    fn next_name(&mut self) -> Option<Cow<'a, [u8]>> {
        self.skip_ws();
        if self.peek()? != b'/' {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        let limit = (start + MAX_NAME_LEN).min(self.d.len());
        while self.pos < limit {
            match self.peek() {
                Some(b) if is_ws(b) || is_delim(b) => break,
                Some(_) => self.pos += 1,
                None => break,
            }
        }
        let raw = &self.d[start..self.pos];
        if raw.contains(&b'#') {
            let mut out = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'#' && i + 2 < raw.len() {
                    let hex = &raw[i + 1..i + 3];
                    if let Ok(s) = std::str::from_utf8(hex) {
                        if let Ok(byte) = u8::from_str_radix(s, 16) {
                            out.push(byte);
                            i += 3;
                            continue;
                        }
                    }
                }
                out.push(raw[i]);
                i += 1;
            }
            Some(Cow::Owned(out))
        } else {
            Some(Cow::Borrowed(raw))
        }
    }

    fn next_literal_string(&mut self) -> Option<Cow<'a, [u8]>> {
        self.skip_ws();
        if self.peek()? != b'(' {
            return None;
        }
        self.pos += 1;
        let mut depth = 1usize;
        let mut out: Vec<u8> = Vec::new();
        while self.pos < self.d.len() {
            let b = self.d[self.pos];
            match b {
                b'(' => {
                    depth += 1;
                    out.push(b);
                    self.pos += 1;
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.pos += 1;
                        break;
                    }
                    out.push(b);
                    self.pos += 1;
                }
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.d.len() {
                        break;
                    }
                    let e = self.d[self.pos];
                    match e {
                        b'n' => {
                            out.push(b'\n');
                            self.pos += 1;
                        }
                        b'r' => {
                            out.push(b'\r');
                            self.pos += 1;
                        }
                        b't' => {
                            out.push(b'\t');
                            self.pos += 1;
                        }
                        b'b' => {
                            out.push(0x08);
                            self.pos += 1;
                        }
                        b'f' => {
                            out.push(0x0c);
                            self.pos += 1;
                        }
                        b'(' | b')' | b'\\' => {
                            out.push(e);
                            self.pos += 1;
                        }
                        b'0'..=b'7' => {
                            let mut oct = 0u32;
                            let mut k = 0;
                            while k < 3
                                && self.pos < self.d.len()
                                && (b'0'..=b'7').contains(&self.d[self.pos])
                            {
                                oct = oct * 8 + (self.d[self.pos] - b'0') as u32;
                                self.pos += 1;
                                k += 1;
                            }
                            out.push(oct as u8);
                        }
                        b'\n' => {
                            self.pos += 1;
                        } // line continuation
                        b'\r' => {
                            self.pos += 1;
                            if self.peek() == Some(b'\n') {
                                self.pos += 1;
                            }
                        }
                        _ => {
                            out.push(e);
                            self.pos += 1;
                        }
                    }
                }
                b'\r' => {
                    // ISO 32000-1 §7.3.4.2: a bare CR or CRLF inside a
                    // literal string becomes a single LF.
                    out.push(b'\n');
                    self.pos += 1;
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                }
                _ => {
                    out.push(b);
                    self.pos += 1;
                }
            }
        }
        Some(Cow::Owned(out))
    }

    fn next_hex_string(&mut self) -> Option<Cow<'a, [u8]>> {
        self.skip_ws();
        if self.peek()? != b'<' {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'>' {
                self.pos += 1;
                break;
            }
            self.pos += 1;
        }
        let raw = &self.d[start..self.pos.saturating_sub(1).max(start)];
        let hex: Vec<u8> = raw
            .iter()
            .filter(|b| b.is_ascii_hexdigit())
            .copied()
            .collect();
        let mut out = Vec::with_capacity(hex.len() / 2 + hex.len() % 2);
        let mut i = 0;
        while i + 1 < hex.len() {
            let s = [hex[i], hex[i + 1]];
            out.push(
                ((s[0] as char).to_digit(16)? as u8) * 16 + ((s[1] as char).to_digit(16)? as u8),
            );
            i += 2;
        }
        if i < hex.len() {
            // ISO 32000-1 §7.3.4.3: an odd trailing nibble is padded with a
            // zero on the right (`<4>` -> 0x40), never doubled.
            let c = (hex[i] as char).to_digit(16)? as u8;
            out.push(c * 16);
        }
        Some(Cow::Owned(out))
    }

    /// After a stream dictionary: consume the `stream` keyword and the single
    /// EOL that follows it; return the data start offset.
    pub fn enter_stream(&mut self) -> Option<usize> {
        self.skip_ws();
        if self.next_op()? != b"stream" {
            return None;
        }
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        Some(self.pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Val<'_> {
        Parser::new(s.as_bytes()).next_val().expect("parse")
    }

    #[test]
    fn numbers() {
        assert!(matches!(parse("42"), Val::Int(42)));
        assert!(matches!(parse("-7"), Val::Int(-7)));
        match parse("3.14") {
            Val::Real(r) => assert_eq!(r, "3.14".parse::<f64>().unwrap()),
            _ => panic!("expected real"),
        }
        match parse("1.5e2") {
            Val::Real(r) => assert_eq!(r, 150.0),
            _ => panic!("expected real"),
        }
        // `1e` without exponent digits is not a number token start.
        let v = Parser::new(b"1e x").next_val();
        assert!(matches!(v, Some(Val::Int(1)) | Some(Val::Op(_))));
    }

    #[test]
    fn literals_and_escapes() {
        match parse("(a\\nb)") {
            Val::Str(s) => assert_eq!(&*s, b"a\nb"),
            _ => panic!(),
        }
        match parse("(\\051\\050)") {
            Val::Str(s) => assert_eq!(&*s, b")("),
            _ => panic!(),
        }
        match parse("(nested (parens) here)") {
            Val::Str(s) => assert_eq!(&*s, b"nested (parens) here"),
            _ => panic!(),
        }
    }

    #[test]
    fn hex_strings_and_names() {
        match parse("<48656C6C6F>") {
            Val::Str(s) => assert_eq!(&*s, b"Hello"),
            _ => panic!(),
        }
        match parse("<4>") {
            Val::Str(s) => assert_eq!(&*s, b"\x40"), // odd digit padded with 0
            _ => panic!(),
        }
        match parse("/Kids") {
            Val::Name(n) => assert_eq!(&*n, b"Kids"),
            _ => panic!(),
        }
        match parse("/A#42") {
            Val::Name(n) => assert_eq!(&*n, b"AB"),
            _ => panic!(),
        }
    }

    #[test]
    fn dicts_arrays_refs() {
        match parse("<< /Kids [3 0 R 4 0 R] /Count 2 >>") {
            Val::Dict(d) => {
                assert_eq!(d.get_int(b"Count"), Some(2));
                assert_eq!(d.get_ref(b"Kids").map(|v| v.0), None); // Kids is an array
                let kids = d.get(b"Kids").and_then(|v| v.as_array()).unwrap();
                assert_eq!(kids[0].as_ref(), Some((3, 0)));
            }
            _ => panic!(),
        }
        match parse("5 0 R") {
            Val::Ref(n, g) => assert_eq!((n, g), (5, 0)),
            _ => panic!(),
        }
        // A bare number followed by a non-R token is not a ref.
        assert!(matches!(
            Parser::new(b"5 0 X").next_val(),
            Some(Val::Int(5))
        ));
    }

    #[test]
    fn refs_tolerate_comments() {
        // ISO 32000-1 §7.2.2: `%...` to EOL is a comment (whitespace); the
        // Pluma in generar.py inserts them between reference tokens.
        match parse("8 0 %783775\nR") {
            Val::Ref(n, g) => assert_eq!((n, g), (8, 0)),
            _ => panic!("expected ref"),
        }
        match parse("<< /Length 8 0 %c\nR >>") {
            Val::Dict(d) => assert_eq!(d.get_ref(b"Length"), Some((8, 0))),
            _ => panic!(),
        }
        // A comment before the generation number too.
        match parse("8 %c\n0 R") {
            Val::Ref(n, g) => assert_eq!((n, g), (8, 0)),
            _ => panic!(),
        }
    }

    #[test]
    fn dict_duplicate_last_wins() {
        match parse("<< /A 1 /A 2 >>") {
            Val::Dict(d) => assert_eq!(d.get_int(b"A"), Some(2)),
            _ => panic!(),
        }
    }

    #[test]
    fn literal_string_cr_normalization() {
        // ISO 32000-1 §7.3.4.2: a bare CR and a CRLF inside a literal string
        // each become a single LF.
        match parse("(a\rb)") {
            Val::Str(s) => assert_eq!(&*s, b"a\nb"),
            _ => panic!(),
        }
        match parse("(a\r\nb)") {
            Val::Str(s) => assert_eq!(&*s, b"a\nb"),
            _ => panic!(),
        }
    }

    #[test]
    fn deep_nesting_is_capped() {
        // Hostile deep nesting must not stack-overflow: past the depth cap
        // the parser gives up (None) instead of recursing unboundedly.
        let deep = vec![b'['; 10_000];
        assert!(Parser::new(&deep).next_val().is_none());
    }
}
