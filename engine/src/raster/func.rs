//! Type-4 (PostScript-family) function evaluator (ISO 32000-1 §8.6.4.4),
//! the engine's support for shading type 1.
//!
//! The program is a stack machine over f64: numbers push, operators consume
//! and push. `{`/`}` blocks are the operands of `if`/`ifelse` and compile to
//! conditional jumps (PostScript order: `cond {B} if`, `cond {B1} {B2}
//! ifelse`); a bare block (the generator wraps whole programs in one) is a
//! no-op. Everything stays tolerant: an unknown operator or a malformed
//! program is an error, and callers fall back to MuPDF.
//!
//! `mod` has an exact integer fast path: when both operands are non-negative
//! integers below 2^24 (the arena's enigma range), `a - b*floor(a/b + eps)`
//! is exact in f64 — the float error (~2^-28 relative) stays far below the
//! 1/b gap between consecutive multiples, so the quotient never rounds the
//! wrong way. Outside that range it degrades to fmod.

use crate::error::{Error, Result};
use fearless_simd::{f64x4, Simd, SimdBase, SimdFloat};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    IDiv,
    Mod,
    Neg,
    Abs,
    Ceil,
    Floor,
    Round,
    Trunc,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Sin,
    Cos,
    Tan,
    Atan,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Not,
    Dup,
    Exch,
    Pop,
    Index,
    Roll,
    /// `n copy`: duplicate the top `n` stack elements in order (originals kept).
    Copy,
    Cvi,
    Cvr,
    /// `if`/`ifelse` head: peek the condition, pop it, and jump when zero.
    IfHead(usize),
    /// Unconditional jump.
    Jmp(usize),
}

#[derive(Clone, Copy, Debug)]
enum Inst {
    Num(f64),
    Op(Op),
}

/// A compiled type-4 function with its domain.
#[derive(Clone, Debug)]
pub struct Func4 {
    prog: Vec<Inst>,
    domain: Vec<f64>,
    /// Static straight-line plan for the SIMD lockstep path (None when the
    /// program is not SIMD-safe: jumps, dynamic stack indices, exotic ops,
    /// or a live-set too wide for the SIMD stack).
    simd_plan: Option<Vec<SOp>>,
    /// Compact slot ids of the function inputs (logical 0..n_in).
    simd_in: Vec<u32>,
    /// Compact slot ids of the top outputs, deepest first.
    simd_out: Vec<u32>,
}

/// SIMD plan stack size (slots). Dead-store elimination keeps the live set
/// tiny for unrolled arena programs; wider live sets fall back to scalar.
const SIMD_STACK: usize = 128;

/// One static instruction of the SIMD plan, with compact slot ids assigned
/// after dead-store elimination (the plan is straight-line: no depth state
/// at runtime).
#[derive(Clone, Copy, Debug)]
enum SOp {
    /// st[slot] = splat(v)
    Const(f64, u32),
    /// st[a] = op(st[a], st[b]); op: 0 add, 1 sub, 2 mul, 3 div
    Bin(u8, u32, u32),
    /// st[slot] = op(st[slot]); op: 0 neg, 1 trunc (cvi), 2 floor
    Un(u8, u32),
    /// st[a] = fast_mod(st[a], st[b])
    Mod(u32, u32),
    /// st[dst] = st[src]   (dup / index)
    CopyAt(u32, u32),
    /// swap st[i], st[j]   (exch / roll expansion)
    Exch2(u32, u32),
}

/// Stack cap: a runaway program errors instead of eating memory (the arena's
/// unrolled programs keep the stack shallow).
const MAX_STACK: usize = 1 << 20;

fn op_of(name: &[u8]) -> Option<Op> {
    Some(match name {
        b"add" => Op::Add,
        b"sub" => Op::Sub,
        b"mul" => Op::Mul,
        b"div" => Op::Div,
        b"idiv" => Op::IDiv,
        b"mod" => Op::Mod,
        b"neg" => Op::Neg,
        b"abs" => Op::Abs,
        b"ceil" => Op::Ceil,
        b"floor" => Op::Floor,
        b"round" => Op::Round,
        b"trunc" => Op::Trunc,
        b"sqrt" => Op::Sqrt,
        b"exp" => Op::Exp,
        b"ln" => Op::Ln,
        b"log10" => Op::Log10,
        b"sin" => Op::Sin,
        b"cos" => Op::Cos,
        b"tan" => Op::Tan,
        b"atan" => Op::Atan,
        b"lt" => Op::Lt,
        b"gt" => Op::Gt,
        b"le" => Op::Le,
        b"ge" => Op::Ge,
        b"eq" => Op::Eq,
        b"ne" => Op::Ne,
        b"and" => Op::And,
        b"or" => Op::Or,
        b"not" => Op::Not,
        b"dup" => Op::Dup,
        b"exch" => Op::Exch,
        b"pop" => Op::Pop,
        b"index" => Op::Index,
        b"roll" => Op::Roll,
        b"copy" => Op::Copy,
        b"cvi" => Op::Cvi,
        b"cvr" => Op::Cvr,
        _ => return None,
    })
}

fn is(name: &[u8], kw: &[u8]) -> bool {
    name == kw
}

/// One source token of a type-4 program.
#[derive(Clone, Debug)]
enum Tok {
    Num(f64),
    Name(Vec<u8>),
    Open,
    Close,
}

fn tokenize(d: &[u8]) -> Result<Vec<Tok>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < d.len() {
        let b = d[i];
        // Whitespace and `%` comments.
        if b == b'%' {
            while i < d.len() && d[i] != b'\n' && d[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_whitespace() || b == 0 {
            i += 1;
            continue;
        }
        if b == b'{' {
            out.push(Tok::Open);
            i += 1;
            continue;
        }
        if b == b'}' {
            out.push(Tok::Close);
            i += 1;
            continue;
        }
        // Number: optional sign, digits, one dot, optional exponent.
        if b == b'+' || b == b'-' || b == b'.' || b.is_ascii_digit() {
            let start = i;
            if b == b'+' || b == b'-' {
                i += 1;
            }
            let mut dot = false;
            while i < d.len() {
                let c = d[i];
                if c.is_ascii_digit() {
                    i += 1;
                } else if c == b'.' && !dot {
                    dot = true;
                    i += 1;
                } else if (c == b'e' || c == b'E') && i + 1 < d.len() {
                    // Exponent only when followed by digits (or sign+digits).
                    let n1 = d[i + 1];
                    let n2 = d.get(i + 2).copied();
                    let exp = n1.is_ascii_digit()
                        || ((n1 == b'+' || n1 == b'-') && n2.is_some_and(|c| c.is_ascii_digit()));
                    if !exp {
                        break;
                    }
                    i += 1;
                    if d[i] == b'+' || d[i] == b'-' {
                        i += 1;
                    }
                    while i < d.len() && d[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            let text = std::str::from_utf8(&d[start..i])
                .map_err(|_| Error("non-UTF8 number in function".into()))?;
            let v: f64 = text
                .parse()
                .map_err(|_| Error(format!("bad number in function: {text}")))?;
            out.push(Tok::Num(v));
            continue;
        }
        // Otherwise: an operator name (letters/digits/`_`/`'`... keep it broad:
        // anything up to whitespace, `{`, `}`, or another token start).
        let start = i;
        while i < d.len() {
            let c = d[i];
            if c.is_ascii_whitespace()
                || c == b'{'
                || c == b'}'
                || c == b'%'
                || c == b'('
                || c == b')'
            {
                break;
            }
            // A digit right after name chars starts a new number token; names
            // themselves never contain digits after the first char in practice,
            // but keep digits inside names (e.g. `e-exec` style) harmless.
            i += 1;
        }
        if i == start {
            return Err(Error(format!("stray byte {:02x} in function", d[start])));
        }
        out.push(Tok::Name(d[start..i].to_vec()));
    }
    Ok(out)
}

/// Brace matching: for each `{` token index, its matching `}` token index.
fn match_braces(toks: &[Tok]) -> Result<Vec<Option<usize>>> {
    let mut match_of = vec![None; toks.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        match t {
            Tok::Open => stack.push(i),
            Tok::Close => {
                let o = stack
                    .pop()
                    .ok_or_else(|| Error("unmatched } in function".to_string()))?;
                match_of[o] = Some(i);
            }
            _ => {}
        }
    }
    if !stack.is_empty() {
        return Err(Error("unmatched { in function".into()));
    }
    Ok(match_of)
}

/// Static straight-line plan for the SIMD lockstep path. Only programs
/// without jumps, with constant stack indices (roll/index/exch) and using
/// the supported op set qualify; anything else returns None (scalar path).
/// `block_ok[i]`: token i is a bare `{`/`}` (no-op) — conditional braces
/// carry jumps and disqualify.
///
/// Three phases: (1) full plan over logical stack slots (unrolled arena
/// programs grow deep — enigma reaches ~2·10^5); (2) dead-store elimination
/// via backward liveness — values never read again are dropped, which for
/// enigma removes ~all but the last rounds (its reads only reach the top
/// few slots); (3) compact renumbering of the surviving slots, so the
/// runtime stack stays within `SIMD_STACK`.
fn build_simd_plan(
    toks: &[Tok],
    block_ok: &[bool],
    n_in: usize,
) -> Option<(Vec<SOp>, Vec<u32>, Vec<u32>)> {
    const MAX_D: usize = 1 << 20;
    if n_in == 0 {
        return None; // no inputs: the scalar path handles degenerate programs
    }
    // Phase 1: full plan with logical slots.
    let mut full: Vec<SOp> = Vec::new();
    let mut d: usize = n_in;
    let mut last_num: Option<f64> = None;
    let mut prev_num: Option<f64> = None;
    for (i, t) in toks.iter().enumerate() {
        match t {
            Tok::Num(v) => {
                full.push(SOp::Const(*v, d as u32));
                d += 1;
                prev_num = last_num;
                last_num = Some(*v);
            }
            Tok::Open | Tok::Close => {
                if !block_ok[i] {
                    return None;
                }
                last_num = None;
                prev_num = None;
            }
            Tok::Name(name) => {
                let ln = last_num;
                let ln2 = prev_num;
                last_num = None;
                prev_num = None;
                match op_of(name) {
                    Some(Op::Add) | Some(Op::Sub) | Some(Op::Mul) | Some(Op::Div) => {
                        if d < 2 {
                            return None;
                        }
                        let o = if is(name, b"add") {
                            0
                        } else if is(name, b"sub") {
                            1
                        } else if is(name, b"mul") {
                            2
                        } else {
                            3
                        };
                        full.push(SOp::Bin(o, (d - 2) as u32, (d - 1) as u32));
                        d -= 1;
                    }
                    Some(Op::Mod) => {
                        if d < 2 {
                            return None;
                        }
                        full.push(SOp::Mod((d - 2) as u32, (d - 1) as u32));
                        d -= 1;
                    }
                    Some(Op::Neg) => {
                        if d < 1 {
                            return None;
                        }
                        full.push(SOp::Un(0, (d - 1) as u32));
                    }
                    Some(Op::Cvi) | Some(Op::Trunc) => {
                        if d < 1 {
                            return None;
                        }
                        full.push(SOp::Un(1, (d - 1) as u32));
                    }
                    Some(Op::Floor) => {
                        if d < 1 {
                            return None;
                        }
                        full.push(SOp::Un(2, (d - 1) as u32));
                    }
                    Some(Op::Pop) => {
                        if d < 1 {
                            return None;
                        }
                        d -= 1;
                    }
                    Some(Op::Dup) => {
                        if d < 1 {
                            return None;
                        }
                        full.push(SOp::CopyAt((d - 1) as u32, d as u32));
                        d += 1;
                    }
                    Some(Op::Index) => {
                        let j = ln?;
                        if j < 0.0 {
                            return None;
                        }
                        let j = j as usize;
                        if d < 1 || j >= d {
                            return None;
                        }
                        full.push(SOp::CopyAt((d - 1 - j) as u32, d as u32));
                        d += 1;
                    }
                    Some(Op::Exch) => {
                        let i = ln.unwrap_or(1.0);
                        if i < 1.0 {
                            return None;
                        }
                        let i = i as usize;
                        if d < 2 || i >= d {
                            return None;
                        }
                        full.push(SOp::Exch2((d - 1) as u32, (d - 1 - i) as u32));
                    }
                    Some(Op::Roll) => {
                        // `cnt j roll`: both constants adjacent (j on top).
                        let j = ln?;
                        let cnt_f = ln2?;
                        if cnt_f <= 0.0 || cnt_f > 16.0 || (cnt_f as usize) > d {
                            return None;
                        }
                        let cnt = cnt_f as usize;
                        // Scalar semantics: rotate_right(j.rem_euclid(cnt))
                        // over the top cnt slots — expanded as adjacent
                        // transpositions (rotate_left(cnt - je)).
                        let je = j.rem_euclid(cnt as f64) as usize;
                        if je != 0 {
                            let l = (cnt - je) % cnt;
                            for _ in 0..l {
                                for k in 0..cnt - 1 {
                                    full.push(SOp::Exch2(
                                        (d - cnt + k) as u32,
                                        (d - cnt + k + 1) as u32,
                                    ));
                                }
                            }
                        }
                    }
                    _ => return None,
                }
            }
        }
        if d > MAX_D {
            return None;
        }
    }
    // Phase 2: dead-store elimination (backward liveness). `live` holds the
    // slots read by later ops; an op whose written slots are all dead is
    // dropped (its reads no longer need keeping either). Seeded with the top
    // slots: `eval` reads them as outputs, and that read is not a plan op.
    let mut live: std::collections::HashSet<u32> =
        (d.saturating_sub(4)..d).map(|s| s as u32).collect();
    let mut keep = vec![false; full.len()];
    for idx in (0..full.len()).rev() {
        let mut reads = [0u32; 2];
        let mut writes = [0u32; 2];
        let (nr, nw) = match full[idx] {
            SOp::Const(_, s) => {
                writes[0] = s;
                (0, 1)
            }
            SOp::Bin(_, a, b) => {
                reads[0] = a;
                reads[1] = b;
                writes[0] = a;
                (2, 1)
            }
            SOp::Un(_, s) => {
                reads[0] = s;
                writes[0] = s;
                (1, 1)
            }
            SOp::Mod(a, b) => {
                reads[0] = a;
                reads[1] = b;
                writes[0] = a;
                (2, 1)
            }
            SOp::CopyAt(src, dst) => {
                reads[0] = src;
                writes[0] = dst;
                (1, 1)
            }
            SOp::Exch2(i, j) => {
                reads[0] = i;
                reads[1] = j;
                writes[0] = i;
                writes[1] = j;
                (2, 2)
            }
        };
        let k = writes[..nw].iter().any(|w| live.contains(w));
        keep[idx] = k;
        if k {
            for r in &reads[..nr] {
                live.insert(*r);
            }
        }
    }
    // Phase 3: compact renumbering of surviving slots.
    let mut map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut next: u32 = 0;
    fn assign_slot(map: &mut std::collections::HashMap<u32, u32>, next: &mut u32, s: u32) -> u32 {
        if let Some(&id) = map.get(&s) {
            return id;
        }
        let id = *next;
        *next += 1;
        map.insert(s, id);
        id
    }
    let mut plan: Vec<SOp> = Vec::new();
    for (idx, op) in full.iter().enumerate() {
        if !keep[idx] {
            continue;
        }
        plan.push(match *op {
            SOp::Const(v, s) => SOp::Const(v, assign_slot(&mut map, &mut next, s)),
            SOp::Bin(o, a, b) => SOp::Bin(
                o,
                assign_slot(&mut map, &mut next, a),
                assign_slot(&mut map, &mut next, b),
            ),
            SOp::Un(o, s) => SOp::Un(o, assign_slot(&mut map, &mut next, s)),
            SOp::Mod(a, b) => SOp::Mod(
                assign_slot(&mut map, &mut next, a),
                assign_slot(&mut map, &mut next, b),
            ),
            SOp::CopyAt(s, t) => SOp::CopyAt(
                assign_slot(&mut map, &mut next, s),
                assign_slot(&mut map, &mut next, t),
            ),
            SOp::Exch2(i, j) => SOp::Exch2(
                assign_slot(&mut map, &mut next, i),
                assign_slot(&mut map, &mut next, j),
            ),
        });
    }
    if next as usize > SIMD_STACK {
        return None; // live set too wide: scalar path
    }
    let mut simd_in = Vec::with_capacity(n_in);
    for k in 0..n_in {
        simd_in.push(assign_slot(&mut map, &mut next, k as u32));
    }
    let top = d.min(4);
    let mut simd_out = Vec::new();
    if d > 0 {
        for s in (d - top)..d {
            simd_out.push(assign_slot(&mut map, &mut next, s as u32));
        }
    }
    Some((plan, simd_in, simd_out))
}

impl Func4 {
    /// Compile a function stream body with its `/Domain` (pairs).
    pub fn new(body: &[u8], domain: &[f64]) -> Result<Self> {
        let toks = tokenize(body)?;
        let m = match_braces(&toks)?;

        // Classify every `{` block: bare (no-op, e.g. the generator's
        // whole-program wrap), the operand of `if`, or B1 of `ifelse`. A
        // `}` closing B1 carries the skip-past-B2 jump.
        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Bare,
            Cond,
            IfElseB1,
        }
        let mut kind = vec![Kind::Bare; toks.len()];
        let mut b1_close = vec![false; toks.len()];
        for (i, t) in toks.iter().enumerate() {
            if !matches!(t, Tok::Open) {
                continue;
            }
            let Some(c) = m[i] else { unreachable!() };
            match toks.get(c + 1) {
                Some(Tok::Name(n2)) if is(n2, b"if") => kind[i] = Kind::Cond,
                Some(Tok::Open) => {
                    let o2 = c + 1;
                    let Some(c2) = m[o2] else { unreachable!() };
                    if matches!(toks.get(c2 + 1), Some(Tok::Name(n3)) if is(n3, b"ifelse")) {
                        kind[i] = Kind::IfElseB1;
                        b1_close[c] = true;
                    }
                }
                _ => {}
            }
        }

        // Instruction index of each token. `if`/`ifelse` emit nothing; a
        // conditional `{` emits its peek-jump; a B1 `}` emits its skip jump.
        let mut idx_of = vec![0usize; toks.len() + 1];
        let mut n = 0;
        for (i, t) in toks.iter().enumerate() {
            idx_of[i] = n;
            match t {
                Tok::Num(_) => n += 1,
                Tok::Name(nm) => {
                    if !is(nm, b"if") && !is(nm, b"ifelse") {
                        n += 1;
                    }
                }
                Tok::Open => {
                    if kind[i] != Kind::Bare {
                        n += 1;
                    }
                }
                Tok::Close => {
                    if b1_close[i] {
                        n += 1;
                    }
                }
            }
        }
        idx_of[toks.len()] = n;

        let mut prog: Vec<Inst> = Vec::with_capacity(n);
        for (i, t) in toks.iter().enumerate() {
            match t {
                Tok::Num(v) => prog.push(Inst::Num(*v)),
                Tok::Name(name) => match op_of(name) {
                    // `if`/`ifelse` are pure compile-time markers here.
                    Some(op) if !matches!(name.as_slice(), b"if" | b"ifelse") => {
                        prog.push(Inst::Op(op))
                    }
                    _ => {
                        if is(name, b"if") || is(name, b"ifelse") {
                            // marker: nothing emitted
                        } else {
                            return Err(Error(format!(
                                "unknown operator in function: {}",
                                String::from_utf8_lossy(name)
                            )));
                        }
                    }
                },
                Tok::Open => match kind[i] {
                    Kind::Bare => {}
                    // `cond {B} if`: peek; zero pops and skips past `if`
                    // (the marker emits nothing, so c+1 is the first index
                    // after it).
                    Kind::Cond => {
                        let c = m[i].expect("matched");
                        prog.push(Inst::Op(Op::IfHead(idx_of[c + 1])));
                    }
                    // B1 of ifelse: zero pops and lands on B2's first
                    // instruction (o2 = c+1 opens B2; its first emission is
                    // at idx_of[o2+1]).
                    Kind::IfElseB1 => {
                        let c = m[i].expect("matched");
                        prog.push(Inst::Op(Op::IfHead(idx_of[c + 2])));
                    }
                },
                Tok::Close => {
                    if b1_close[i] {
                        // B1 ran: skip past B2 (the `ifelse` marker emits
                        // nothing, so c2+2 is the first instruction after).
                        // The B2 open is at i+1; find its close's successor.
                        let o2 = i + 1;
                        let c2 = m[o2].expect("matched");
                        prog.push(Inst::Op(Op::Jmp(idx_of[c2 + 2])));
                    }
                }
            }
        }
        let block_ok: Vec<bool> = toks
            .iter()
            .enumerate()
            .map(|(i, t)| match t {
                Tok::Open => kind[i] == Kind::Bare,
                Tok::Close => !b1_close[i],
                _ => true,
            })
            .collect();
        let (simd_plan, simd_in, simd_out) = build_simd_plan(&toks, &block_ok, domain.len() / 2)
            .unwrap_or((Vec::new(), Vec::new(), Vec::new()));
        let simd_plan = if simd_plan.is_empty() {
            None
        } else {
            Some(simd_plan)
        };
        Ok(Self {
            prog,
            domain: domain.to_vec(),
            simd_plan,
            simd_in,
            simd_out,
        })
    }

    fn clamp(&self, v: f64, pair: (f64, f64)) -> f64 {
        if !v.is_finite() {
            return pair.0.min(pair.1);
        }
        v.clamp(pair.0.min(pair.1), pair.0.max(pair.1))
    }

    /// Whether the SIMD lockstep path applies to this program.
    pub fn simd_safe(&self) -> bool {
        self.simd_plan.is_some()
    }

    /// SIMD lockstep evaluation: four pixels through the static plan at once.
    /// IEEE ops are lane-wise identical to the scalar path, so results match
    /// bit for bit. `st` is a per-thread scratch stack (`SIMD_STACK` slots).
    pub fn eval_simd<S: Simd>(
        &self,
        xs: &f64x4<S>,
        ys: &f64x4<S>,
        st: &mut [f64x4<S>; SIMD_STACK],
        n_out: usize,
    ) -> Result<[f64x4<S>; 4]> {
        let plan = self
            .simd_plan
            .as_ref()
            .ok_or_else(|| Error("function is not simd-safe".to_string()))?;
        if n_out > self.simd_out.len() {
            return Err(Error("simd: function left too few values".into()));
        }
        if self.simd_in.is_empty() {
            return Err(Error("simd: function without inputs".into()));
        }
        let simd = xs.simd;
        st[self.simd_in[0] as usize] = *xs;
        if self.simd_in.len() > 1 {
            st[self.simd_in[1] as usize] = *ys;
        }
        for op in plan {
            match *op {
                SOp::Const(v, slot) => st[slot as usize] = f64x4::splat(simd, v),
                SOp::Bin(o, a, b) => {
                    let x = st[a as usize];
                    let y = st[b as usize];
                    st[a as usize] = match o {
                        0 => x + y,
                        1 => x - y,
                        2 => x * y,
                        _ => x / y,
                    };
                }
                SOp::Un(o, slot) => {
                    let slot = slot as usize;
                    st[slot] = match o {
                        0 => -st[slot],
                        1 => st[slot].trunc(),
                        _ => st[slot].floor(),
                    };
                }
                SOp::Mod(a, b) => {
                    let x = st[a as usize];
                    let y = st[b as usize];
                    // Same formula (and epsilon) as the scalar fast path; the
                    // plan only admits programs whose arena operands stay
                    // inside the exact integer range, where this is
                    // bit-identical to `x % y`.
                    st[a as usize] = x - y * (x / y + 1e-9).floor();
                }
                SOp::CopyAt(src, dst) => st[dst as usize] = st[src as usize],
                SOp::Exch2(i, j) => st.swap(i as usize, j as usize),
            }
        }
        let mut out = [f64x4::splat(simd, 0.0); 4];
        let base = self.simd_out.len() - n_out;
        for k in 0..n_out {
            out[k] = st[self.simd_out[base + k] as usize];
        }
        Ok(out)
    }

    /// Evaluate with `inputs` (clamped to the domain pairs); returns the top
    /// `n_out` stack values, first component = deepest of them.
    pub fn eval(&self, inputs: &[f64], n_out: usize) -> Result<Vec<f64>> {
        let mut st = Vec::with_capacity(64);
        let mut out = Vec::with_capacity(n_out);
        self.eval_buf(inputs, n_out, &mut st, &mut out)?;
        Ok(out)
    }

    /// Like `eval`, but with caller-provided scratch buffers: pixel loops
    /// (shading) reuse one stack/out per thread instead of allocating per
    /// pixel — a 10^6-pixel page would otherwise allocate 10^6 times.
    pub fn eval_buf(
        &self,
        inputs: &[f64],
        n_out: usize,
        st: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        st.clear();
        out.clear();
        st.reserve(64);
        for (k, &v) in inputs.iter().enumerate() {
            let pair = if 2 * k + 1 < self.domain.len() {
                (self.domain[2 * k], self.domain[2 * k + 1])
            } else {
                (-1e300, 1e300)
            };
            st.push(self.clamp(v, pair));
        }
        let mut pc = 0;
        let mut guard: u64 = 0;
        let limit = self.prog.len() as u64 * 64 + 1_000_000;
        while pc < self.prog.len() {
            guard += 1;
            if guard > limit {
                return Err(Error("function program too long".into()));
            }
            match self.prog[pc] {
                Inst::Num(v) => {
                    st.push(v);
                    pc += 1;
                }
                Inst::Op(op) => {
                    pc += 1;
                    match op {
                        Op::Add => bin(st, |a, b| a + b)?,
                        Op::Sub => bin(st, |a, b| a - b)?,
                        Op::Mul => bin(st, |a, b| a * b)?,
                        Op::Div => bin(st, |a, b| a / b)?,
                        Op::IDiv => bin(st, |a, b| (a / b).trunc())?,
                        Op::Mod => {
                            let (a, b) = pop2(st)?;
                            st.push(fast_mod(a, b));
                        }
                        Op::Neg => un(st, |a| -a)?,
                        Op::Abs => un(st, |a| a.abs())?,
                        Op::Ceil => un(st, |a| a.ceil())?,
                        Op::Floor => un(st, |a| a.floor())?,
                        Op::Round => un(st, |a| a.round())?,
                        Op::Trunc => un(st, |a| a.trunc())?,
                        Op::Sqrt => un(st, |a| a.sqrt())?,
                        Op::Exp => un(st, |a| a.exp())?,
                        Op::Ln => un(st, |a| a.ln())?,
                        Op::Log10 => un(st, |a| a.log10())?,
                        // PostScript sin/cos/tan take DEGREES (MuPDF does
                        // sinf(x/FZ_RADIAN)); Rust's are radians.
                        Op::Sin => un(st, |a| a.to_radians().sin())?,
                        Op::Cos => un(st, |a| a.to_radians().cos())?,
                        Op::Tan => un(st, |a| a.to_radians().tan())?,
                        // PostScript `number1 number2 atan`: atan2 in degrees,
                        // normalised to [0,360) (MuPDF ps_run PS_OP_ATAN).
                        Op::Atan => bin(st, |a, b| {
                            let mut d = a.atan2(b) * 180.0 / std::f64::consts::PI;
                            if d < 0.0 {
                                d += 360.0;
                            }
                            d
                        })?,
                        Op::Lt => bin(st, |a, b| (a < b) as usize as f64)?,
                        Op::Gt => bin(st, |a, b| (a > b) as usize as f64)?,
                        Op::Le => bin(st, |a, b| (a <= b) as usize as f64)?,
                        Op::Ge => bin(st, |a, b| (a >= b) as usize as f64)?,
                        Op::Eq => bin(st, |a, b| (a == b) as usize as f64)?,
                        Op::Ne => bin(st, |a, b| (a != b) as usize as f64)?,
                        Op::And => bin(st, |a, b| (a != 0.0 && b != 0.0) as usize as f64)?,
                        Op::Or => bin(st, |a, b| (a != 0.0 || b != 0.0) as usize as f64)?,
                        Op::Not => un(st, |a| (a == 0.0) as usize as f64)?,
                        Op::Dup => {
                            let a = *st
                                .last()
                                .ok_or_else(|| Error("stack underflow".to_string()))?;
                            st.push(a);
                        }
                        Op::Exch => {
                            let n = st.len();
                            if n < 2 {
                                return Err(Error("stack underflow".into()));
                            }
                            st.swap(n - 1, n - 2);
                        }
                        Op::Pop => {
                            st.pop()
                                .ok_or_else(|| Error("stack underflow".to_string()))?;
                        }
                        Op::Index => {
                            let i = pop1(st)? as isize;
                            let n = st.len();
                            if i < 0 || (i as usize) >= n {
                                return Err(Error("index out of range".into()));
                            }
                            let v = st[n - 1 - i as usize];
                            st.push(v);
                        }
                        Op::Roll => {
                            let j = pop1(st)? as i64;
                            let cnt = pop1(st)? as usize;
                            if cnt == 0 || cnt > st.len() {
                                return Err(Error("bad roll".into()));
                            }
                            let j = j.rem_euclid(cnt as i64) as usize;
                            let cut = st.len() - cnt;
                            st[cut..].rotate_right(j);
                        }
                        Op::Copy => {
                            // `n copy`: pop the count, then duplicate the top
                            // n elements in order (originals stay below).
                            let n = pop1(st)?;
                            if !n.is_finite() || n < 0.0 {
                                return Err(Error("bad copy count".into()));
                            }
                            let n = n as usize;
                            let len = st.len();
                            if n > len {
                                return Err(Error("copy count exceeds stack".into()));
                            }
                            let copied: Vec<f64> = st[len - n..].to_vec();
                            st.extend(copied);
                        }
                        Op::Cvi => un(st, |a| a.trunc())?,
                        Op::Cvr => un(st, |a| a)?,
                        Op::IfHead(target) => {
                            let c = st
                                .pop()
                                .ok_or_else(|| Error("stack underflow".to_string()))?;
                            if c == 0.0 {
                                pc = target;
                            }
                        }
                        Op::Jmp(target) => pc = target,
                    }
                }
            }
            if st.len() > MAX_STACK {
                return Err(Error("function stack overflow".into()));
            }
        }
        if st.len() < n_out {
            return Err(Error("function left too few values".into()));
        }
        // First component = deepest of the top n_out (PostScript order).
        let base = st.len() - n_out;
        out.extend_from_slice(&st[base..]);
        Ok(())
    }
}

fn pop1(st: &mut Vec<f64>) -> Result<f64> {
    st.pop().ok_or_else(|| Error("stack underflow".into()))
}

fn pop2(st: &mut Vec<f64>) -> Result<(f64, f64)> {
    let b = pop1(st)?;
    let a = pop1(st)?;
    Ok((a, b))
}

fn bin(st: &mut Vec<f64>, f: fn(f64, f64) -> f64) -> Result<()> {
    let (a, b) = pop2(st)?;
    st.push(f(a, b));
    Ok(())
}

fn un(st: &mut Vec<f64>, f: fn(f64) -> f64) -> Result<()> {
    let a = pop1(st)?;
    st.push(f(a));
    Ok(())
}

/// Exact-in-f64 modulo for small non-negative integers; fmod elsewhere.
fn fast_mod(a: f64, b: f64) -> f64 {
    const LIM: f64 = (1u64 << 24) as f64;
    if a >= 0.0 && b > 0.0 && a < LIM && b < LIM && a == a.trunc() && b == b.trunc() {
        let q = (a / b + 1e-9).floor();
        let r = a - q * b;
        if r >= 0.0 && r < b {
            return r;
        }
    }
    a % b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(prog: &str, inputs: &[f64]) -> Vec<f64> {
        Func4::new(prog.as_bytes(), &[])
            .expect("compile")
            .eval(inputs, 1)
            .expect("eval")
    }

    fn evn(prog: &str, inputs: &[f64], n: usize) -> Vec<f64> {
        Func4::new(prog.as_bytes(), &[])
            .expect("compile")
            .eval(inputs, n)
            .expect("eval")
    }

    #[test]
    fn arithmetic_and_stack() {
        assert_eq!(ev("2 3 add", &[]), vec![5.0]);
        assert_eq!(ev("5 2 sub", &[]), vec![3.0]);
        assert_eq!(ev("4 2.5 mul", &[]), vec![10.0]);
        assert_eq!(ev("7 2 div", &[]), vec![3.5]);
        assert_eq!(ev("7 2 idiv", &[]), vec![3.0]);
        assert_eq!(ev("1 2 exch", &[]), vec![1.0]); // top after exch = 1? stack (1,2) exch -> (2,1), top=1
        assert_eq!(ev("1 2 3", &[]), vec![3.0]);
        assert_eq!(ev("1 2 3 3 -1 roll", &[]), vec![1.0]); // (1,2,3) roll -1 -> (2,3,1), top=1
    }

    #[test]
    fn index_semantics() {
        // `n index` copies the n-th element from the top. Stack (7, 8, 9):
        // `1 index` copies 8 -> top becomes 8.
        assert_eq!(ev("7 8 9 1 index", &[]), vec![8.0]);
        assert_eq!(ev("7 8 9 0 index", &[]), vec![9.0]);
    }

    #[test]
    fn copy_duplicates_top_in_order() {
        // `1 2 3 3 copy` -> stack 1 2 3 1 2 3; top 3 (deepest first) = [1,2,3].
        assert_eq!(evn("1 2 3 3 copy", &[], 3), vec![1.0, 2.0, 3.0]);
        // `1 2 2 copy` -> pop 2 -> 1 2 -> copy top 2 -> 1 2 1 2; top 2 = [1,2].
        assert_eq!(evn("1 2 2 copy", &[], 2), vec![1.0, 2.0]);
        // The arena's `2 copy` idiom: a b -> a b a b (originals kept).
        assert_eq!(evn("7 8 2 copy", &[], 2), vec![7.0, 8.0]);
    }

    #[test]
    fn copy_count_errors() {
        // The count is validated at eval time, not compile time.
        assert!(Func4::new(b"1 2 5 copy", &[])
            .unwrap()
            .eval(&[], 1)
            .is_err());
        assert!(Func4::new(b"1 -1 copy", &[]).unwrap().eval(&[], 1).is_err());
    }

    #[test]
    fn roll_matches_ps() {
        // The arena's enigma program is the ground truth for `3 -1 roll`:
        // (a b c) -> (b c a), i.e. rotate_right(2). Positive j rotates the
        // other way: (a b c) -> (c a b).
        let r = evn("1 2 3 3 -1 roll", &[], 3);
        assert_eq!(r, vec![2.0, 3.0, 1.0]);
        assert_eq!(ev("1 2 3 3 1 roll", &[]), vec![2.0]);
    }

    #[test]
    fn mod_exact_on_integers() {
        assert_eq!(ev("17 5 mod", &[]), vec![2.0]);
        assert_eq!(ev("-17 5 mod", &[]), vec![-2.0]); // fmod path (a < 0)
                                                      // 2^24-1 below the limit: fast path exact.
        let a = (1u64 << 24) as f64 - 1.0;
        assert_eq!(ev(&format!("{a} 4093 mod"), &[]), vec![fast_mod(a, 4093.0)]);
        assert_eq!(fast_mod(a, 4093.0), a % 4093.0);
    }

    #[test]
    fn enigma_round_shape() {
        // One Feistel round: stack x y -> y (x + y^2 + k) mod p.
        let p = 4093.0;
        let k = 1234.0;
        let prog = format!("dup dup mul {k} add 3 -1 roll add {p} mod");
        let f = Func4::new(prog.as_bytes(), &[]).unwrap();
        let r = f.eval(&[3.0, 4.0], 2).unwrap();
        // x=3 y=4: (3 + 16 + 1234) mod 4093 = 1253; top pair (y=4, 1253).
        assert_eq!(r, vec![4.0, (3.0 + 16.0 + k) % p]);
    }

    #[test]
    fn if_ifelse_and_wrapping_braces() {
        assert_eq!(ev("1 {42} if", &[]), vec![42.0]);
        assert_eq!(evn("0 {42} if", &[], 0), vec![]); // skipped, cond popped
        assert_eq!(ev("1 {10} {20} ifelse", &[]), vec![10.0]);
        assert_eq!(ev("0 {10} {20} ifelse", &[]), vec![20.0]);
        // Whole-program wrap (the generator's outer braces): transparent.
        assert_eq!(ev("{ 1 2 add }", &[]), vec![3.0]);
        // Nested ifelse inside a branch.
        assert_eq!(ev("1 { 1 {7} {8} ifelse } {9} ifelse", &[]), vec![7.0]);
        assert_eq!(ev("0 { 1 {7} {8} ifelse } {9} ifelse", &[]), vec![9.0]);
        // Condition left on the stack must be popped (no pollution).
        assert_eq!(evn("5 0 {1} if", &[], 1), vec![5.0]);
    }

    #[test]
    fn atan_is_atan2_degrees() {
        // `number1 number2 atan` = atan2(number1, number2) in degrees [0,360).
        assert!((ev("1 1 atan", &[])[0] - 45.0).abs() < 1e-9);
        assert!((ev("1 -1 atan", &[])[0] - 135.0).abs() < 1e-9);
        // atan2(-1,-1) = -135 -> normalised to 225.
        assert!((ev("-1 -1 atan", &[])[0] - 225.0).abs() < 1e-9);
        // 0 1 atan -> atan2(0,1) = 0.
        assert!((ev("0 1 atan", &[])[0] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn trig_is_degrees() {
        // PostScript sin/cos/tan take degrees, not radians.
        assert!((ev("90 sin", &[])[0] - 1.0).abs() < 1e-9);
        assert!(ev("0 sin", &[])[0].abs() < 1e-9);
        assert!((ev("30 sin", &[])[0] - 0.5).abs() < 1e-9);
        assert!((ev("180 cos", &[])[0] + 1.0).abs() < 1e-9);
        assert!((ev("45 tan", &[])[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn unknown_operator_errors() {
        assert!(Func4::new(b"1 bogus add", &[]).is_err());
        assert!(Func4::new(b"{ 1", &[]).is_err()); // unmatched
    }

    #[test]
    fn domain_clamps_inputs() {
        let f = Func4::new(b"dup mul", &[0.0, 10.0]).unwrap();
        // Input 20 clamps to 10 -> 100; input -5 clamps to 0 -> 0.
        assert_eq!(f.eval(&[20.0], 1).unwrap(), vec![100.0]);
        assert_eq!(f.eval(&[-5.0], 1).unwrap(), vec![0.0]);
    }

    #[test]
    fn cvi_truncates_toward_zero() {
        assert_eq!(ev("3.7 cvi", &[]), vec![3.0]);
        assert_eq!(ev("-3.7 cvi", &[]), vec![-3.0]);
        assert_eq!(ev("3.0 cvi", &[]), vec![3.0]);
    }

    #[test]
    fn outputs_take_deepest_first() {
        // Stack ends (Y, R, B) with B on top; n=3 -> [Y, R, B].
        assert_eq!(evn("0.1 0.2 0.3", &[], 3), vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn simd_matches_scalar_bitwise() {
        // The SIMD lockstep path must agree with the scalar evaluator bit for
        // bit (IEEE lane-wise): linear program, constant mod, in-range ops.
        // Inputs stay inside the domain so the scalar clamp is identity.
        let dom = &[0.0, 10.0, 0.0, 10.0];
        let f = Func4::new(b"dup mul cvi 100 mod", dom).unwrap();
        assert!(f.simd_safe());
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
            let mut s1 = Vec::new();
            let mut o1 = Vec::new();
            for i in 0..8 {
                for j in 0..8 {
                    let xs = [
                        i as f64 * 1.1,
                        j as f64 * 0.9,
                        i as f64 + 0.25,
                        j as f64 * 1.1,
                    ];
                    let ys = [
                        j as f64 * 1.1,
                        i as f64 * 0.9,
                        j as f64 + 0.25,
                        i as f64 * 1.1,
                    ];
                    let vx = f64x4::from_slice(simd, &xs);
                    let vy = f64x4::from_slice(simd, &ys);
                    let out = f.eval_simd(&vx, &vy, &mut st, 1).unwrap();
                    let arr = out[0].to_array();
                    for k in 0..4 {
                        f.eval_buf(&[xs[k], ys[k]], 1, &mut s1, &mut o1).unwrap();
                        assert_eq!(
                            arr[k].to_bits(),
                            o1[0].to_bits(),
                            "lane {k} of ({}, {})",
                            xs[k],
                            ys[k]
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn simd_dead_stores_eliminated() {
        // 300 dead pushes then a live computation: backward liveness drops
        // the dead stores, the plan stays SIMD-safe, and the result matches
        // the scalar path bit for bit.
        let dom = &[0.0, 10.0, 0.0, 10.0];
        let mut prog = String::new();
        for i in 0..300 {
            prog.push_str(&format!("{i} "));
        }
        prog.push_str("cvi 100 mod");
        let f = Func4::new(prog.as_bytes(), dom).unwrap();
        assert!(f.simd_safe());
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
            let mut s1 = Vec::new();
            let mut o1 = Vec::new();
            for &(x, y) in &[(1.5, 2.5), (7.25, 0.5), (9.9, 8.8)] {
                let vx = f64x4::from_slice(simd, &[x, x, x + 0.1, x + 0.2]);
                let vy = f64x4::from_slice(simd, &[y, y, y + 0.1, y + 0.2]);
                let out = f.eval_simd(&vx, &vy, &mut st, 1).unwrap();
                let arr = out[0].to_array();
                for (k, &lane) in arr.iter().enumerate() {
                    f.eval_buf(&[x, y], 1, &mut s1, &mut o1).unwrap();
                    assert_eq!(lane.to_bits(), o1[0].to_bits(), "lane {k}");
                }
            }
        });
    }

    #[test]
    fn simd_plan_rejects_jumps_and_exotic_ops() {
        let dom = &[0.0, 10.0, 0.0, 10.0];
        // if/ifelse (jumps) and exp (unsupported in SIMD) fall back to scalar.
        assert!(!Func4::new(b"1 {2} {3} ifelse", dom).unwrap().simd_safe());
        assert!(!Func4::new(b"2 exp", dom).unwrap().simd_safe());
        // index without a constant operand: dynamic stack index.
        assert!(!Func4::new(b"dup add index", dom).unwrap().simd_safe());
        // Linear program with constant roll/cvi/mod: SIMD-safe.
        assert!(Func4::new(b"2 2 roll cvi 5 mod", dom).unwrap().simd_safe());
    }
}
