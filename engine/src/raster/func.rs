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
use std::sync::OnceLock;

/// Cached CPU parallelism count (avoids syscall on every band dispatch).
pub fn cached_level() -> fearless_simd::Level {
    static LEVEL: OnceLock<fearless_simd::Level> = OnceLock::new();
    *LEVEL.get_or_init(fearless_simd::Level::new)
}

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
    Xor,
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
    /// Static straight-line + structured `if`/`ifelse` plan for the SIMD path.
    simd_plan: Option<Vec<SOp>>,
    /// Compact slot ids of the function inputs (logical 0..n_in).
    simd_in: Vec<u32>,
    /// Compact slot ids of the top outputs, deepest first.
    simd_out: Vec<u32>,
    /// Fast 2-register integer plan when the body is a sequence of bounded
    /// `(x, y) -> (y, f(x, y))` rounds (e.g. Feistel/hash networks).
    feistel: Option<FeistelPlan>,
}

/// One fused 2-register integer Feistel round:
/// `t = (mul_const ? y * c : y * y) + add_const`
/// `t = is_xor ? (t ^ x) : (t + x)`
/// `new_x = y; new_y = is_mask ? (t & mask) : (t % modulus)`
#[derive(Clone, Copy, Debug)]
struct FeistelRound {
    /// `0` means quadratic `y * y`; non-zero means linear `y * mul_const`.
    mul_const: u32,
    add_const: u32,
    /// Bits: bit 0 = is_xor, bit 1 = is_mask (else `% modulus`).
    flags: u8,
    modulus: u32,
    /// Barrett reciprocal `ceil(2^40 / modulus)` for `2 <= modulus <= 65536`
    /// and `v < 2^24` (exact with zero branches).
    magic: u64,
}

impl FeistelRound {
    #[inline(always)]
    fn is_xor(self) -> bool {
        (self.flags & 1) != 0
    }
    #[inline(always)]
    fn is_mask(self) -> bool {
        (self.flags & 2) != 0
    }
}

#[derive(Clone, Debug)]
struct FeistelPlan {
    rounds: Vec<FeistelRound>,
    /// If `true`, prefix was `cvi exch cvi exch` (so slot 0 = trunc(x), slot 1 = trunc(y));
    /// we reject any other prefix for simplicity/exactness.
    tail_ops: Vec<SOp>,
    tail_in: [u32; 2],
    tail_out: Vec<u32>,
    /// Optional fast-path `(d0, d1, complement_third)` matching
    /// `exch d0 div exch d1 div 1 2 index sub`.
    simple_rgb_divs: Option<(f64, f64)>,
}

/// SIMD plan stack size (slots). Dead-store elimination keeps the live set
/// tiny for unrolled arena programs; wider live sets fall back to scalar.
const SIMD_STACK: usize = 128;

/// One structured `cond { body } if` block inside a `RepeatSeq`.
#[derive(Clone, Debug, PartialEq)]
struct CondIf {
    cond_slot: u32,
    cond_ops: Vec<SOp>,
    body_ops: Vec<SOp>,
    /// Distinct slots (< base_d) written by `body_ops` (for fixed-point exit).
    live_writes: Vec<u32>,
    /// Distinct slots touched (read or written) by `body_ops` (for partial lane merge).
    touched_slots: Vec<u32>,
    /// Canonical algebraic fingerprint used only to prove identical repeats.
    sig: u64,
}

/// One static instruction of the SIMD plan, with compact slot ids assigned
/// after dead-store elimination (or structured `RepeatSeq`/`IfElse` blocks).
#[derive(Clone, Debug, PartialEq)]
enum SOp {
    /// st[slot] = splat(v)
    Const(f64, u32),
    /// st[a] = op(st[a], st[b]); op: 0 add, 1 sub, 2 mul, 3 div, 4 idiv
    Bin(u8, u32, u32),
    /// st[slot] = op(st[slot]); op: 0 neg, 1 trunc (cvi), 2 floor, 3 abs, 4 sqrt, 5 sin(deg), 6 cos(deg), 7 not
    Un(u8, u32),
    /// st[a] = op(st[a], st[b]); op: 0 and, 1 or, 2 xor (bitwise on i64)
    Bit(u8, u32, u32),
    /// st[a] = cmp(st[a], st[b]) as 1.0/0.0; op: 0 lt, 1 gt, 2 le, 3 ge, 4 eq, 5 ne
    Cmp(u8, u32, u32),
    /// st[a] = fast_mod(st[a], st[b])
    Mod(u32, u32),
    /// st[a] = fast_mod(st[a], d) with precomputed `1.0 / d` (avoids SIMD div)
    ModConst(u32, f64, f64),
    /// st[dst] = st[src]   (dup / index / copy)
    CopyAt(u32, u32),
    /// swap st[i], st[j]   (exch / roll expansion)
    Exch2(u32, u32),
    /// Repeated cycle of pure `cond { body } if` blocks (`repeat >= 1`).
    /// Because every block is a pure function of `st`, if no block changes
    /// any live slot for a lane during a full cycle, that lane has reached a
    /// fixed point and is retired immediately.
    RepeatSeq {
        items: Vec<CondIf>,
        repeat: u32,
        /// Slots whose bit-exact recurrence proves periodicity (non-counter state).
        brent_state: Vec<u32>,
        /// Pure additive counter slots independent of all conditions/state
        /// (extrapolated in O(1) when `brent_state` repeats bit-for-bit).
        brent_counters: Vec<u32>,
    },
    /// `cond { then_ops } { else_ops } ifelse` where both branches preserve depth.
    IfElse {
        cond_slot: u32,
        cond_ops: Vec<SOp>,
        then_ops: Vec<SOp>,
        else_ops: Vec<SOp>,
        then_writes: Vec<u32>,
        else_writes: Vec<u32>,
    },
}

/// Stack cap: a runaway program errors instead of eating memory (the arena's
/// unrolled programs keep the stack shallow; 8192 stops `ps4_copia_doble`
/// immediately before wasting CPU or RAM).
const MAX_STACK: usize = 8192;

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
        b"xor" => Op::Xor,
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

/// Helper to compile a straight-line token slice (at starting stack depth `d`)
/// into `SOp`s, returning the updated stack depth or `None` if unsupported.
fn compile_linear_ops(toks: &[Tok], d: &mut usize, out: &mut Vec<SOp>, max_d: usize) -> Option<()> {
    let mut last_num: Option<f64> = None;
    let mut prev_num: Option<f64> = None;
    let mut const_val: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for t in toks {
        match t {
            Tok::Num(v) => {
                out.push(SOp::Const(*v, *d as u32));
                const_val.insert(*d, *v);
                *d += 1;
                prev_num = last_num;
                last_num = Some(*v);
            }
            Tok::Open | Tok::Close => {
                last_num = None;
                prev_num = None;
            }
            Tok::Name(name) => {
                let ln = last_num;
                let ln2 = prev_num;
                last_num = None;
                prev_num = None;
                match op_of(name) {
                    Some(Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv) => {
                        if *d < 2 {
                            return None;
                        }
                        let o = match op_of(name)? {
                            Op::Add => 0,
                            Op::Sub => 1,
                            Op::Mul => 2,
                            Op::Div => 3,
                            _ => 4,
                        };
                        const_val.remove(&(*d - 2));
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Bin(o, (*d - 2) as u32, (*d - 1) as u32));
                        *d -= 1;
                    }
                    Some(Op::Mod) => {
                        if *d < 2 {
                            return None;
                        }
                        let divisor = const_val.get(&(*d - 1)).copied();
                        const_val.remove(&(*d - 2));
                        const_val.remove(&(*d - 1));
                        if let Some(yv) = divisor {
                            const LIM: f64 = (1u64 << 24) as f64;
                            if yv > 0.0 && yv < LIM && yv == yv.trunc() {
                                out.push(SOp::ModConst((*d - 2) as u32, yv, 1.0 / yv));
                            } else {
                                out.push(SOp::Mod((*d - 2) as u32, (*d - 1) as u32));
                            }
                        } else {
                            out.push(SOp::Mod((*d - 2) as u32, (*d - 1) as u32));
                        }
                        *d -= 1;
                    }
                    Some(Op::And | Op::Or | Op::Xor) => {
                        if *d < 2 {
                            return None;
                        }
                        let o = match op_of(name)? {
                            Op::And => 0,
                            Op::Or => 1,
                            _ => 2,
                        };
                        const_val.remove(&(*d - 2));
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Bit(o, (*d - 2) as u32, (*d - 1) as u32));
                        *d -= 1;
                    }
                    Some(Op::Lt | Op::Gt | Op::Le | Op::Ge | Op::Eq | Op::Ne) => {
                        if *d < 2 {
                            return None;
                        }
                        let o = match op_of(name)? {
                            Op::Lt => 0,
                            Op::Gt => 1,
                            Op::Le => 2,
                            Op::Ge => 3,
                            Op::Eq => 4,
                            _ => 5,
                        };
                        const_val.remove(&(*d - 2));
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Cmp(o, (*d - 2) as u32, (*d - 1) as u32));
                        *d -= 1;
                    }
                    Some(Op::Neg) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(0, (*d - 1) as u32));
                    }
                    Some(Op::Cvi | Op::Trunc) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(1, (*d - 1) as u32));
                    }
                    Some(Op::Floor) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(2, (*d - 1) as u32));
                    }
                    Some(Op::Abs) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(3, (*d - 1) as u32));
                    }
                    Some(Op::Sqrt) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(4, (*d - 1) as u32));
                    }
                    Some(Op::Sin) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(5, (*d - 1) as u32));
                    }
                    Some(Op::Cos) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(6, (*d - 1) as u32));
                    }
                    Some(Op::Not) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        out.push(SOp::Un(7, (*d - 1) as u32));
                    }
                    Some(Op::Cvr) => {
                        if *d < 1 {
                            return None;
                        }
                    }
                    Some(Op::Pop) => {
                        if *d < 1 {
                            return None;
                        }
                        const_val.remove(&(*d - 1));
                        *d -= 1;
                    }
                    Some(Op::Dup) => {
                        if *d < 1 {
                            return None;
                        }
                        if let Some(&v) = const_val.get(&(*d - 1)) {
                            const_val.insert(*d, v);
                        }
                        out.push(SOp::CopyAt((*d - 1) as u32, *d as u32));
                        *d += 1;
                    }
                    Some(Op::Copy) => {
                        let cnt_f = ln?;
                        if cnt_f < 0.0 || cnt_f > 16.0 {
                            return None;
                        }
                        let cnt = cnt_f as usize;
                        // Pop the constant `n` pushed right before `copy` (`Const` already emitted).
                        *d -= 1;
                        const_val.remove(d);
                        if let Some(SOp::Const(_, slot)) = out.last() {
                            if *slot as usize == *d {
                                out.pop();
                            }
                        }
                        if cnt > *d || *d + cnt > max_d {
                            return None;
                        }
                        let base = *d - cnt;
                        for k in 0..cnt {
                            if let Some(&v) = const_val.get(&(base + k)) {
                                const_val.insert(*d + k, v);
                            }
                            out.push(SOp::CopyAt((base + k) as u32, (*d + k) as u32));
                        }
                        *d += cnt;
                    }
                    Some(Op::Index) => {
                        let j = ln?;
                        if j < 0.0 {
                            return None;
                        }
                        let j = j as usize;
                        // Pop the constant index argument pushed just prior.
                        *d -= 1;
                        const_val.remove(d);
                        if matches!(out.last(), Some(SOp::Const(_, slot)) if *slot as usize == *d) {
                            out.pop();
                        }
                        if *d < 1 || j >= *d {
                            return None;
                        }
                        if let Some(&v) = const_val.get(&(*d - 1 - j)) {
                            const_val.insert(*d, v);
                        }
                        out.push(SOp::CopyAt((*d - 1 - j) as u32, *d as u32));
                        *d += 1;
                    }
                    Some(Op::Exch) => {
                        if *d < 2 {
                            return None;
                        }
                        let a = *d - 1;
                        let b = *d - 2;
                        let va = const_val.remove(&a);
                        let vb = const_val.remove(&b);
                        if let Some(v) = va {
                            const_val.insert(b, v);
                        }
                        if let Some(v) = vb {
                            const_val.insert(a, v);
                        }
                        out.push(SOp::Exch2(a as u32, b as u32));
                    }
                    Some(Op::Roll) => {
                        let j = ln?;
                        let cnt_f = ln2?;
                        if cnt_f <= 0.0 || cnt_f > 16.0 {
                            return None;
                        }
                        let cnt = cnt_f as usize;
                        // Pop `j` and `cnt` pushed just prior.
                        if *d < 2 {
                            return None;
                        }
                        *d -= 2;
                        const_val.remove(d);
                        const_val.remove(&(*d + 1));
                        for expected_slot in [*d + 1, *d] {
                            if matches!(out.last(), Some(SOp::Const(_, slot)) if *slot as usize == expected_slot)
                            {
                                out.pop();
                            }
                        }
                        if cnt > *d {
                            return None;
                        }
                        let je = j.rem_euclid(cnt as f64) as usize;
                        for k in 0..cnt {
                            const_val.remove(&(*d - 1 - k));
                        }
                        if je != 0 {
                            let l = (cnt - je) % cnt;
                            for _ in 0..l {
                                for k in 0..cnt - 1 {
                                    out.push(SOp::Exch2(
                                        (*d - cnt + k) as u32,
                                        (*d - cnt + k + 1) as u32,
                                    ));
                                }
                            }
                        }
                    }
                    _ => return None,
                }
            }
        }
        if *d > max_d {
            return None;
        }
    }
    Some(())
}

fn sop_reads_writes(op: &SOp, reads: &mut Vec<u32>, writes: &mut Vec<u32>) {
    reads.clear();
    writes.clear();
    match op {
        SOp::Const(_, s) => writes.push(*s),
        SOp::Bin(_, a, b) | SOp::Bit(_, a, b) | SOp::Cmp(_, a, b) | SOp::Mod(a, b) => {
            reads.push(*a);
            reads.push(*b);
            writes.push(*a);
        }
        SOp::ModConst(a, _, _) | SOp::Un(_, a) => {
            reads.push(*a);
            writes.push(*a);
        }
        SOp::CopyAt(src, dst) => {
            reads.push(*src);
            writes.push(*dst);
        }
        SOp::Exch2(i, j) => {
            reads.push(*i);
            reads.push(*j);
            writes.push(*i);
            writes.push(*j);
        }
        SOp::RepeatSeq { items, .. } => {
            let mut r2 = Vec::new();
            let mut w2 = Vec::new();
            for item in items {
                for sub in item.cond_ops.iter().chain(item.body_ops.iter()) {
                    sop_reads_writes(sub, &mut r2, &mut w2);
                    reads.extend_from_slice(&r2);
                    writes.extend_from_slice(&w2);
                }
                reads.push(item.cond_slot);
            }
        }
        SOp::IfElse {
            cond_slot,
            cond_ops,
            then_ops,
            else_ops,
            ..
        } => {
            let mut r2 = Vec::new();
            let mut w2 = Vec::new();
            for sub in cond_ops
                .iter()
                .chain(then_ops.iter())
                .chain(else_ops.iter())
            {
                sop_reads_writes(sub, &mut r2, &mut w2);
                reads.extend_from_slice(&r2);
                writes.extend_from_slice(&w2);
            }
            reads.push(*cond_slot);
        }
    }
}

fn assign_slot(map: &mut std::collections::HashMap<u32, u32>, next: &mut u32, s: u32) -> u32 {
    if let Some(&id) = map.get(&s) {
        return id;
    }
    let id = *next;
    *next += 1;
    map.insert(s, id);
    id
}

fn remap_sop(op: &SOp, map: &mut std::collections::HashMap<u32, u32>, next: &mut u32) -> SOp {
    match op {
        SOp::Const(v, s) => SOp::Const(*v, assign_slot(map, next, *s)),
        SOp::Bin(o, a, b) => SOp::Bin(*o, assign_slot(map, next, *a), assign_slot(map, next, *b)),
        SOp::Bit(o, a, b) => SOp::Bit(*o, assign_slot(map, next, *a), assign_slot(map, next, *b)),
        SOp::Cmp(o, a, b) => SOp::Cmp(*o, assign_slot(map, next, *a), assign_slot(map, next, *b)),
        SOp::Un(o, s) => SOp::Un(*o, assign_slot(map, next, *s)),
        SOp::Mod(a, b) => SOp::Mod(assign_slot(map, next, *a), assign_slot(map, next, *b)),
        SOp::ModConst(a, y, inv) => SOp::ModConst(assign_slot(map, next, *a), *y, *inv),
        SOp::CopyAt(s, t) => SOp::CopyAt(assign_slot(map, next, *s), assign_slot(map, next, *t)),
        SOp::Exch2(i, j) => SOp::Exch2(assign_slot(map, next, *i), assign_slot(map, next, *j)),
        SOp::RepeatSeq {
            items,
            repeat,
            brent_state,
            brent_counters,
        } => SOp::RepeatSeq {
            items: items
                .iter()
                .map(|it| CondIf {
                    cond_slot: assign_slot(map, next, it.cond_slot),
                    cond_ops: it
                        .cond_ops
                        .iter()
                        .map(|x| remap_sop(x, map, next))
                        .collect(),
                    body_ops: it
                        .body_ops
                        .iter()
                        .map(|x| remap_sop(x, map, next))
                        .collect(),
                    live_writes: it
                        .live_writes
                        .iter()
                        .map(|&s| assign_slot(map, next, s))
                        .collect(),
                    touched_slots: it
                        .touched_slots
                        .iter()
                        .map(|&s| assign_slot(map, next, s))
                        .collect(),
                    sig: it.sig,
                })
                .collect(),
            repeat: *repeat,
            brent_state: brent_state
                .iter()
                .map(|&s| assign_slot(map, next, s))
                .collect(),
            brent_counters: brent_counters
                .iter()
                .map(|&s| assign_slot(map, next, s))
                .collect(),
        },
        SOp::IfElse {
            cond_slot,
            cond_ops,
            then_ops,
            else_ops,
            then_writes,
            else_writes,
        } => SOp::IfElse {
            cond_slot: assign_slot(map, next, *cond_slot),
            cond_ops: cond_ops.iter().map(|x| remap_sop(x, map, next)).collect(),
            then_ops: then_ops.iter().map(|x| remap_sop(x, map, next)).collect(),
            else_ops: else_ops.iter().map(|x| remap_sop(x, map, next)).collect(),
            then_writes: then_writes
                .iter()
                .map(|&s| assign_slot(map, next, s))
                .collect(),
            else_writes: else_writes
                .iter()
                .map(|&s| assign_slot(map, next, s))
                .collect(),
        },
    }
}

/// Hash-consed symbolic expression AST used to canonicalize algebraically
/// equivalent PostScript stack-manipulation variants at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SymExpr {
    Slot(u32),
    Const(u64),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    IDiv(u32, u32),
    Mod(u32, u32),
    Neg(u32),
    Abs(u32),
    Floor(u32),
    Trunc(u32),
    Sqrt(u32),
    Sin(u32),
    Cos(u32),
    Not(u32),
    Bit(u8, u32, u32),
    Cmp(u8, u32, u32),
}

struct SymPool {
    exprs: Vec<SymExpr>,
    map: std::collections::HashMap<SymExpr, u32>,
}

impl SymPool {
    fn new() -> Self {
        Self {
            exprs: Vec::new(),
            map: std::collections::HashMap::new(),
        }
    }

    fn intern(&mut self, e: SymExpr) -> u32 {
        if let Some(&id) = self.map.get(&e) {
            return id;
        }
        let id = self.exprs.len() as u32;
        self.exprs.push(e);
        self.map.insert(e, id);
        id
    }

    fn c(&mut self, v: f64) -> u32 {
        let norm = if v == 0.0 { 0.0 } else { v };
        self.intern(SymExpr::Const(norm.to_bits()))
    }

    fn as_const(&self, id: u32) -> Option<f64> {
        match self.exprs[id as usize] {
            SymExpr::Const(bits) => Some(f64::from_bits(bits)),
            _ => None,
        }
    }

    fn bin(&mut self, op: u8, a: u32, b: u32) -> u32 {
        match op {
            0 => {
                // Commutative add, drop +0 identity.
                if self.as_const(a) == Some(0.0) {
                    return b;
                }
                if self.as_const(b) == Some(0.0) {
                    return a;
                }
                let (x, y) = if a <= b { (a, b) } else { (b, a) };
                self.intern(SymExpr::Add(x, y))
            }
            1 => {
                // Normalize `a - (-k)` -> `a + k` (e.g. `-1 sub` == `1 add`).
                if let Some(k) = self.as_const(b) {
                    if k < 0.0 {
                        let pk = self.c(-k);
                        return self.bin(0, a, pk);
                    }
                    if k == 0.0 {
                        return a;
                    }
                }
                self.intern(SymExpr::Sub(a, b))
            }
            2 => {
                // Commutative mul, drop *1 identity.
                if self.as_const(a) == Some(1.0) {
                    return b;
                }
                if self.as_const(b) == Some(1.0) {
                    return a;
                }
                let (x, y) = if a <= b { (a, b) } else { (b, a) };
                self.intern(SymExpr::Mul(x, y))
            }
            3 => self.intern(SymExpr::Div(a, b)),
            _ => self.intern(SymExpr::IDiv(a, b)),
        }
    }

    fn un(&mut self, op: u8, a: u32) -> u32 {
        match op {
            0 => match self.exprs[a as usize] {
                SymExpr::Neg(x) => x,
                SymExpr::Const(bits) => self.c(-f64::from_bits(bits)),
                SymExpr::Sub(x, y) => self.intern(SymExpr::Sub(y, x)),
                _ => self.intern(SymExpr::Neg(a)),
            },
            1 => self.intern(SymExpr::Trunc(a)),
            2 => self.intern(SymExpr::Floor(a)),
            3 => match self.exprs[a as usize] {
                SymExpr::Neg(x) => self.intern(SymExpr::Abs(x)),
                SymExpr::Abs(_) => a,
                _ => self.intern(SymExpr::Abs(a)),
            },
            4 => self.intern(SymExpr::Sqrt(a)),
            5 => self.intern(SymExpr::Sin(a)),
            6 => self.intern(SymExpr::Cos(a)),
            _ => match self.exprs[a as usize] {
                // Boolean inversion canonicalization (assumes finite non-NaN inputs
                // inside escape-time loops; `not(a >= b)` == `a < b`).
                SymExpr::Cmp(0, x, y) => self.intern(SymExpr::Cmp(2, y, x)), // !(x < y) => y <= x
                SymExpr::Cmp(2, x, y) => self.intern(SymExpr::Cmp(0, y, x)), // !(x <= y) => y < x
                SymExpr::Cmp(4, x, y) => self.intern(SymExpr::Cmp(5, x, y)),
                SymExpr::Cmp(5, x, y) => self.intern(SymExpr::Cmp(4, x, y)),
                SymExpr::Not(x) => x,
                _ => self.intern(SymExpr::Not(a)),
            },
        }
    }

    fn bit(&mut self, op: u8, a: u32, b: u32) -> u32 {
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.intern(SymExpr::Bit(op, x, y))
    }

    fn cmp(&mut self, op: u8, a: u32, b: u32) -> u32 {
        match op {
            0 => self.intern(SymExpr::Cmp(0, a, b)), // lt
            1 => self.intern(SymExpr::Cmp(0, b, a)), // gt -> swapped lt
            2 => self.intern(SymExpr::Cmp(2, a, b)), // le
            3 => self.intern(SymExpr::Cmp(2, b, a)), // ge -> swapped le
            4 | 5 => {
                let (x, y) = if a <= b { (a, b) } else { (b, a) };
                self.intern(SymExpr::Cmp(op, x, y))
            }
            _ => self.intern(SymExpr::Cmp(op, a, b)),
        }
    }
}

fn sym_eval_sops(
    pool: &mut SymPool,
    slots: &mut std::collections::HashMap<u32, u32>,
    ops: &[SOp],
) -> Option<()> {
    let get = |pool: &mut SymPool, slots: &std::collections::HashMap<u32, u32>, s: u32| -> u32 {
        slots
            .get(&s)
            .copied()
            .unwrap_or_else(|| pool.intern(SymExpr::Slot(s)))
    };
    for op in ops {
        match *op {
            SOp::Const(v, s) => {
                let id = pool.c(v);
                slots.insert(s, id);
            }
            SOp::Bin(o, a, b) => {
                let va = get(pool, slots, a);
                let vb = get(pool, slots, b);
                let res = pool.bin(o, va, vb);
                slots.insert(a, res);
            }
            SOp::Un(o, s) => {
                let vs = get(pool, slots, s);
                let res = pool.un(o, vs);
                slots.insert(s, res);
            }
            SOp::Bit(o, a, b) => {
                let va = get(pool, slots, a);
                let vb = get(pool, slots, b);
                let res = pool.bit(o, va, vb);
                slots.insert(a, res);
            }
            SOp::Cmp(o, a, b) => {
                let va = get(pool, slots, a);
                let vb = get(pool, slots, b);
                let res = pool.cmp(o, va, vb);
                slots.insert(a, res);
            }
            SOp::Mod(a, b) => {
                let va = get(pool, slots, a);
                let vb = get(pool, slots, b);
                let res = pool.intern(SymExpr::Mod(va, vb));
                slots.insert(a, res);
            }
            SOp::ModConst(a, y, _) => {
                let va = get(pool, slots, a);
                let vb = pool.c(y);
                let res = pool.intern(SymExpr::Mod(va, vb));
                slots.insert(a, res);
            }
            SOp::CopyAt(src, dst) => {
                let v = get(pool, slots, src);
                slots.insert(dst, v);
            }
            SOp::Exch2(i, j) => {
                let vi = get(pool, slots, i);
                let vj = get(pool, slots, j);
                slots.insert(i, vj);
                slots.insert(j, vi);
            }
            SOp::RepeatSeq { .. } | SOp::IfElse { .. } => return None,
        }
    }
    Some(())
}

/// Compute a 64-bit canonical hash for `(cond_ops, cond_slot, body_ops)` over
/// logical stack slots `0..base_d`. Two `CondIf` blocks with equal `sig` are
/// semantically identical (up to PostScript stack-shuffling noise).
fn cond_if_sig(
    pool: &mut SymPool,
    base_d: usize,
    cond_slot: u32,
    cond_ops: &[SOp],
    body_ops: &[SOp],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut c_slots = std::collections::HashMap::new();
    let _ = sym_eval_sops(pool, &mut c_slots, cond_ops);
    let cond_id = c_slots
        .get(&cond_slot)
        .copied()
        .unwrap_or_else(|| pool.intern(SymExpr::Slot(cond_slot)));
    let mut b_slots = std::collections::HashMap::new();
    let _ = sym_eval_sops(pool, &mut b_slots, body_ops);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    base_d.hash(&mut h);
    cond_id.hash(&mut h);
    for s in 0..base_d as u32 {
        let sid = b_slots
            .get(&s)
            .copied()
            .unwrap_or_else(|| pool.intern(SymExpr::Slot(s)));
        sid.hash(&mut h);
    }
    h.finish()
}

fn collect_writes_touched(ops: &[SOp], base_d: usize) -> (Vec<u32>, Vec<u32>) {
    let mut live_writes = Vec::new();
    let mut touched = Vec::new();
    let mut r = Vec::new();
    let mut w = Vec::new();
    for op in ops {
        sop_reads_writes(op, &mut r, &mut w);
        for &s in &w {
            if (s as usize) < base_d && !live_writes.contains(&s) {
                live_writes.push(s);
            }
            if !touched.contains(&s) {
                touched.push(s);
            }
        }
        for &s in &r {
            if !touched.contains(&s) {
                touched.push(s);
            }
        }
    }
    (live_writes, touched)
}

fn expr_uses_slot(pool: &SymPool, root: u32, target: u32) -> bool {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match pool.exprs[id as usize] {
            SymExpr::Slot(s) => {
                if s == target {
                    return true;
                }
            }
            SymExpr::Const(_) => {}
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::Div(a, b)
            | SymExpr::IDiv(a, b)
            | SymExpr::Mod(a, b)
            | SymExpr::Bit(_, a, b)
            | SymExpr::Cmp(_, a, b) => {
                stack.push(a);
                stack.push(b);
            }
            SymExpr::Neg(a)
            | SymExpr::Abs(a)
            | SymExpr::Floor(a)
            | SymExpr::Trunc(a)
            | SymExpr::Sqrt(a)
            | SymExpr::Sin(a)
            | SymExpr::Cos(a)
            | SymExpr::Not(a) => {
                stack.push(a);
            }
        }
    }
    false
}

/// Partition `items`'s live written slots into `(state_slots, counter_slots)`
/// for exact bit-equal Brent cycle detection. A counter slot must only ever be
/// incremented by a finite non-zero constant (or left unchanged) and never read
/// by any condition or any other state slot.
fn detect_brent_slots(items: &[CondIf], repeat: u32) -> (Vec<u32>, Vec<u32>) {
    if repeat < 64 || items.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut all_writes: Vec<u32> = Vec::new();
    for it in items {
        for &s in &it.live_writes {
            if !all_writes.contains(&s) {
                all_writes.push(s);
            }
        }
    }
    if all_writes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut pool = SymPool::new();
    let mut cond_ids = Vec::with_capacity(items.len());
    let mut body_maps = Vec::with_capacity(items.len());
    for it in items {
        let mut c_slots = std::collections::HashMap::new();
        if sym_eval_sops(&mut pool, &mut c_slots, &it.cond_ops).is_none() {
            return (Vec::new(), Vec::new());
        }
        let cid = c_slots
            .get(&it.cond_slot)
            .copied()
            .unwrap_or_else(|| pool.intern(SymExpr::Slot(it.cond_slot)));
        cond_ids.push(cid);
        let mut b_slots = std::collections::HashMap::new();
        if sym_eval_sops(&mut pool, &mut b_slots, &it.body_ops).is_none() {
            return (Vec::new(), Vec::new());
        }
        body_maps.push(b_slots);
    }
    let mut counters = Vec::new();
    let mut state = Vec::new();
    for &c in &all_writes {
        let mut is_counter = true;
        let mut updates = false;
        // 1. Must not affect any condition.
        for &cid in &cond_ids {
            if expr_uses_slot(&pool, cid, c) {
                is_counter = false;
                break;
            }
        }
        // 2. Must be pure `c` or `c + Const(dc)` in every item, and must not
        //    feed any other written slot.
        if is_counter {
            for b_map in &body_maps {
                for (&s, &expr_id) in b_map {
                    if s == c {
                        match pool.exprs[expr_id as usize] {
                            SymExpr::Slot(src) if src == c => {}
                            SymExpr::Add(a, b) => {
                                let ok = (pool.exprs[a as usize] == SymExpr::Slot(c)
                                    && pool.as_const(b).is_some_and(|v| v.is_finite() && v != 0.0))
                                    || (pool.exprs[b as usize] == SymExpr::Slot(c)
                                        && pool
                                            .as_const(a)
                                            .is_some_and(|v| v.is_finite() && v != 0.0));
                                if ok {
                                    updates = true;
                                } else {
                                    is_counter = false;
                                }
                            }
                            _ => is_counter = false,
                        }
                    } else if all_writes.contains(&s) && expr_uses_slot(&pool, expr_id, c) {
                        is_counter = false;
                    }
                    if !is_counter {
                        break;
                    }
                }
                if !is_counter {
                    break;
                }
            }
        }
        if is_counter && updates {
            counters.push(c);
        } else {
            state.push(c);
        }
    }
    if counters.is_empty() || state.is_empty() || state.len() > 8 || counters.len() > 4 {
        return (Vec::new(), Vec::new());
    }
    (state, counters)
}

/// Collapse consecutive `SOp::RepeatSeq { items: [x], repeat: 1 }` runs with
/// period 1, 2, or 3 (matching canonical `CondIf::sig`) into compact loops.
fn coalesce_repeats(full: Vec<SOp>) -> Vec<SOp> {
    let mut out: Vec<SOp> = Vec::with_capacity(full.len());
    let mut i = 0;
    while i < full.len() {
        let is_single = |op: &SOp| -> Option<u64> {
            match op {
                SOp::RepeatSeq {
                    items, repeat: 1, ..
                } if items.len() == 1 => Some(items[0].sig),
                _ => None,
            }
        };
        if let Some(s0) = is_single(&full[i]) {
            // Try period 1 first.
            let mut j = i + 1;
            while j < full.len() && is_single(&full[j]) == Some(s0) {
                j += 1;
            }
            if j - i >= 2 {
                if let SOp::RepeatSeq { mut items, .. } = full[i].clone() {
                    let repeat = (j - i) as u32;
                    let (brent_state, brent_counters) = detect_brent_slots(&items, repeat);
                    out.push(SOp::RepeatSeq {
                        items: std::mem::take(&mut items),
                        repeat,
                        brent_state,
                        brent_counters,
                    });
                }
                i = j;
                continue;
            }
            // Try period 2: [A, B, A, B, ...].
            if i + 4 <= full.len() {
                if let (Some(s1), Some(s2), Some(s3)) = (
                    is_single(&full[i + 1]),
                    is_single(&full[i + 2]),
                    is_single(&full[i + 3]),
                ) {
                    if s0 == s2 && s1 == s3 {
                        let mut k = i + 4;
                        while k + 2 <= full.len()
                            && is_single(&full[k]) == Some(s0)
                            && is_single(&full[k + 1]) == Some(s1)
                        {
                            k += 2;
                        }
                        if let (
                            SOp::RepeatSeq { items: mut a, .. },
                            SOp::RepeatSeq { items: mut b, .. },
                        ) = (full[i].clone(), full[i + 1].clone())
                        {
                            a.append(&mut b);
                            let repeat = ((k - i) / 2) as u32;
                            let (brent_state, brent_counters) = detect_brent_slots(&a, repeat);
                            out.push(SOp::RepeatSeq {
                                items: a,
                                repeat,
                                brent_state,
                                brent_counters,
                            });
                        }
                        i = k;
                        continue;
                    }
                }
            }
            // Try period 3: [A, B, C, A, B, C, ...].
            if i + 6 <= full.len() {
                if let (Some(s1), Some(s2), Some(s3), Some(s4), Some(s5)) = (
                    is_single(&full[i + 1]),
                    is_single(&full[i + 2]),
                    is_single(&full[i + 3]),
                    is_single(&full[i + 4]),
                    is_single(&full[i + 5]),
                ) {
                    if s0 == s3 && s1 == s4 && s2 == s5 {
                        let mut k = i + 6;
                        while k + 3 <= full.len()
                            && is_single(&full[k]) == Some(s0)
                            && is_single(&full[k + 1]) == Some(s1)
                            && is_single(&full[k + 2]) == Some(s2)
                        {
                            k += 3;
                        }
                        if let (
                            SOp::RepeatSeq { items: mut a, .. },
                            SOp::RepeatSeq { items: mut b, .. },
                            SOp::RepeatSeq { items: mut c, .. },
                        ) = (full[i].clone(), full[i + 1].clone(), full[i + 2].clone())
                        {
                            a.append(&mut b);
                            a.append(&mut c);
                            let repeat = ((k - i) / 3) as u32;
                            let (brent_state, brent_counters) = detect_brent_slots(&a, repeat);
                            out.push(SOp::RepeatSeq {
                                items: a,
                                repeat,
                                brent_state,
                                brent_counters,
                            });
                        }
                        i = k;
                        continue;
                    }
                }
            }
        }
        out.push(full[i].clone());
        i += 1;
    }
    out
}

/// Split trailing condition ops from `full` for a conditional branch starting at
/// stack depth `base_d`: everything from the last op that is a control block
/// or writes a logical slot `< base_d` belongs to the condition.
fn split_cond_ops(full: &mut Vec<SOp>, base_d: usize) -> Vec<SOp> {
    let mut r = Vec::new();
    let mut w = Vec::new();
    let mut split = 0usize;
    for (idx, op) in full.iter().enumerate() {
        if matches!(op, SOp::RepeatSeq { .. } | SOp::IfElse { .. }) {
            split = idx + 1;
            continue;
        }
        sop_reads_writes(op, &mut r, &mut w);
        if w.iter().any(|&s| (s as usize) < base_d) {
            split = idx + 1;
        }
    }
    full.drain(split..).collect()
}

/// Static straight-line + structured `if`-loop + `ifelse` plan for the SIMD path.
fn build_simd_plan(
    toks: &[Tok],
    match_of: &[Option<usize>],
    kind_cond: &[bool],
    kind_ifelse_b1: &[bool],
    block_ok: &[bool],
    n_in: usize,
) -> Option<(Vec<SOp>, Vec<u32>, Vec<u32>)> {
    const MAX_D: usize = 1 << 20;
    if n_in == 0 {
        return None;
    }
    let mut pool = SymPool::new();
    let mut full: Vec<SOp> = Vec::new();
    let mut d: usize = n_in;
    let mut i = 0;
    while i < toks.len() {
        if matches!(toks[i], Tok::Open) && !block_ok[i] {
            if kind_cond[i] {
                let close = match_of[i]?;
                let body_toks = &toks[i + 1..close];
                if body_toks
                    .iter()
                    .enumerate()
                    .any(|(bi, _)| !block_ok[i + 1 + bi])
                {
                    return None;
                }
                if d < 1 {
                    return None;
                }
                let cond_slot = (d - 1) as u32;
                let base_d = d - 1;
                let mut body_d = base_d;
                let mut body_ops = Vec::new();
                compile_linear_ops(body_toks, &mut body_d, &mut body_ops, MAX_D)?;
                if body_d != base_d {
                    return None; // conditional body changes stack depth
                }
                let tail_cond = split_cond_ops(&mut full, base_d);
                let (live_writes, touched_slots) = collect_writes_touched(&body_ops, base_d);
                let sig = cond_if_sig(&mut pool, base_d, cond_slot, &tail_cond, &body_ops);
                d = base_d;
                full.push(SOp::RepeatSeq {
                    items: vec![CondIf {
                        cond_slot,
                        cond_ops: tail_cond,
                        body_ops,
                        live_writes,
                        touched_slots,
                        sig,
                    }],
                    repeat: 1,
                    brent_state: Vec::new(),
                    brent_counters: Vec::new(),
                });
                i = close + 2; // skip `}` and `if`
                continue;
            }
            if kind_ifelse_b1[i] {
                let close1 = match_of[i]?;
                let open2 = close1 + 1;
                let close2 = match_of[open2]?;
                let then_toks = &toks[i + 1..close1];
                let else_toks = &toks[open2 + 1..close2];
                if then_toks
                    .iter()
                    .enumerate()
                    .any(|(bi, _)| !block_ok[i + 1 + bi])
                    || else_toks
                        .iter()
                        .enumerate()
                        .any(|(bi, _)| !block_ok[open2 + 1 + bi])
                {
                    return None;
                }
                if d < 1 {
                    return None;
                }
                let cond_slot = (d - 1) as u32;
                let base_d = d - 1;
                let mut then_d = base_d;
                let mut then_ops = Vec::new();
                compile_linear_ops(then_toks, &mut then_d, &mut then_ops, MAX_D)?;
                let mut else_d = base_d;
                let mut else_ops = Vec::new();
                compile_linear_ops(else_toks, &mut else_d, &mut else_ops, MAX_D)?;
                if then_d != else_d {
                    return None;
                }
                let tail_cond = split_cond_ops(&mut full, base_d);
                let (_, then_writes) = collect_writes_touched(&then_ops, then_d);
                let (_, else_writes) = collect_writes_touched(&else_ops, else_d);
                d = then_d;
                full.push(SOp::IfElse {
                    cond_slot,
                    cond_ops: tail_cond,
                    then_ops,
                    else_ops,
                    then_writes,
                    else_writes,
                });
                i = close2 + 2; // skip `}` and `ifelse`
                continue;
            }
            return None;
        }
        // Scan a maximal chunk up to the next non-bare `{` / `}`.
        let start = i;
        while i < toks.len() && !(matches!(toks[i], Tok::Open | Tok::Close) && !block_ok[i]) {
            i += 1;
        }
        if i > start {
            compile_linear_ops(&toks[start..i], &mut d, &mut full, MAX_D)?;
        } else {
            return None;
        }
    }

    // Coalesce algebraically identical repeated `if` cycles before DSE.
    let full = coalesce_repeats(full);

    // Phase 2: dead-store elimination.
    let mut live: std::collections::HashSet<u32> =
        (d.saturating_sub(4)..d).map(|s| s as u32).collect();
    let mut keep = vec![false; full.len()];
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for idx in (0..full.len()).rev() {
        sop_reads_writes(&full[idx], &mut reads, &mut writes);
        let k = matches!(full[idx], SOp::RepeatSeq { .. } | SOp::IfElse { .. })
            || writes.iter().any(|w| live.contains(w));
        keep[idx] = k;
        if k {
            for r in &reads {
                live.insert(*r);
            }
        }
    }
    let mut map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut next: u32 = 0;
    let mut plan: Vec<SOp> = Vec::new();
    for (idx, op) in full.iter().enumerate() {
        if keep[idx] {
            plan.push(remap_sop(op, &mut map, &mut next));
        }
    }
    if next as usize > SIMD_STACK {
        return None;
    }
    let mut simd_in = Vec::with_capacity(n_in);
    for k in 0..n_in {
        let slot = if let Some(&id) = map.get(&(k as u32)) {
            id
        } else {
            let id = next;
            next += 1;
            map.insert(k as u32, id);
            id
        };
        if next as usize > SIMD_STACK {
            return None;
        }
        simd_in.push(slot);
    }
    let top = d.min(4);
    let mut simd_out = Vec::new();
    if d > 0 {
        for s in (d - top)..d {
            let slot = *map.get(&(s as u32))?;
            simd_out.push(slot);
        }
    }
    Some((plan, simd_in, simd_out))
}

/// Match a canonical `FeistelRound` from symbolic output expression `expr`
/// over initial slots `[x = Slot(0), y = Slot(1)]`.
fn match_feistel_expr(pool: &SymPool, expr: u32) -> Option<(u32, u32, bool, bool, u32)> {
    const LIM: f64 = (1u64 << 24) as f64;
    let (inner, is_mask, modulus) = match pool.exprs[expr as usize] {
        SymExpr::Mod(a, b) => {
            let pv = pool.as_const(b)?;
            if !((2.0..LIM).contains(&pv) && pv == pv.trunc()) {
                return None;
            }
            let p = pv as u32;
            if p.is_power_of_two() {
                (a, true, p - 1)
            } else {
                (a, false, p)
            }
        }
        SymExpr::Bit(0, a, b) => {
            if let Some(mv) = pool.as_const(b) {
                if !((1.0..LIM).contains(&mv) && mv == mv.trunc()) {
                    return None;
                }
                (a, true, mv as u32)
            } else {
                let mv = pool.as_const(a)?;
                if !((1.0..LIM).contains(&mv) && mv == mv.trunc()) {
                    return None;
                }
                (b, true, mv as u32)
            }
        }
        _ => return None,
    };
    let (term, is_xor) = match pool.exprs[inner as usize] {
        SymExpr::Add(a, b) => {
            if pool.exprs[a as usize] == SymExpr::Slot(0) {
                (b, false)
            } else if pool.exprs[b as usize] == SymExpr::Slot(0) {
                (a, false)
            } else {
                return None;
            }
        }
        SymExpr::Bit(2, a, b) => {
            if pool.exprs[a as usize] == SymExpr::Slot(0) {
                (b, true)
            } else if pool.exprs[b as usize] == SymExpr::Slot(0) {
                (a, true)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let (mul_expr, add_const) = match pool.exprs[term as usize] {
        SymExpr::Add(a, b) => {
            if let Some(kv) = pool.as_const(b) {
                if !((0.0..LIM).contains(&kv) && kv == kv.trunc()) {
                    return None;
                }
                (a, kv as u32)
            } else {
                let kv = pool.as_const(a)?;
                if !((0.0..LIM).contains(&kv) && kv == kv.trunc()) {
                    return None;
                }
                (b, kv as u32)
            }
        }
        SymExpr::Mul(_, _) | SymExpr::Slot(1) => (term, 0),
        _ => return None,
    };
    let mul_const = match pool.exprs[mul_expr as usize] {
        SymExpr::Slot(1) => 1,
        SymExpr::Mul(a, b) => {
            let sa = pool.exprs[a as usize];
            let sb = pool.exprs[b as usize];
            if sa == SymExpr::Slot(1) && sb == SymExpr::Slot(1) {
                0
            } else if sa == SymExpr::Slot(1) {
                let cv = pool.as_const(b)?;
                if !((1.0..LIM).contains(&cv) && cv == cv.trunc()) {
                    return None;
                }
                cv as u32
            } else if sb == SymExpr::Slot(1) {
                let cv = pool.as_const(a)?;
                if !((1.0..LIM).contains(&cv) && cv == cv.trunc()) {
                    return None;
                }
                cv as u32
            } else {
                return None;
            }
        }
        _ => return None,
    };
    Some((mul_const, add_const, is_xor, is_mask, modulus))
}

/// Compile a straight-line 2-input `Func4` whose middle consists purely of
/// bounded unsigned Feistel rounds `(x, y) -> (y, f(x, y))` into a fast `u32`
/// register-resident chunked plan.
fn build_feistel_plan(toks: &[Tok], block_ok: &[bool], domain: &[f64]) -> Option<FeistelPlan> {
    if domain.len() != 4 {
        return None;
    }
    let x_lo = domain[0].min(domain[1]);
    let x_hi = domain[0].max(domain[1]);
    let y_lo = domain[2].min(domain[3]);
    let y_hi = domain[2].max(domain[3]);
    if x_lo < 0.0 || y_lo < 0.0 || x_hi >= (1u64 << 24) as f64 || y_hi >= (1u64 << 24) as f64 {
        return None;
    }
    // Strip outer bare `{` / `}` wrappers.
    let mut inner: Vec<&Tok> = Vec::with_capacity(toks.len());
    for (i, t) in toks.iter().enumerate() {
        if !block_ok[i] {
            return None;
        }
        if !matches!(t, Tok::Open | Tok::Close) {
            inner.push(t);
        }
    }
    // Require exact `cvi exch cvi exch` prefix (guarantees non-negative integer x, y).
    if inner.len() < 12 {
        return None;
    }
    let is_name = |t: &Tok, s: &[u8]| matches!(t, Tok::Name(n) if n.as_slice() == s);
    if !(is_name(inner[0], b"cvi")
        && is_name(inner[1], b"exch")
        && is_name(inner[2], b"cvi")
        && is_name(inner[3], b"exch"))
    {
        return None;
    }
    let owned_inner: Vec<Tok> = inner[4..].iter().map(|&t| t.clone()).collect();
    let mut pool = SymPool::new();
    let mut rounds: Vec<FeistelRound> = Vec::new();
    let mut max_x = x_hi.trunc() as u64;
    let mut max_y = y_hi.trunc() as u64;
    let mut pos = 0usize;
    let mut round_start = 0usize;
    let mut ops_buf = Vec::new();
    let mut sym_slots = std::collections::HashMap::new();
    while pos < owned_inner.len() {
        if is_name(&owned_inner[pos], b"mod") || is_name(&owned_inner[pos], b"and") {
            let mut d = 2usize;
            ops_buf.clear();
            if compile_linear_ops(&owned_inner[round_start..=pos], &mut d, &mut ops_buf, 32)
                .is_none()
            {
                break;
            }
            if d != 2 {
                pos += 1;
                continue;
            }
            sym_slots.clear();
            if sym_eval_sops(&mut pool, &mut sym_slots, &ops_buf).is_none() {
                break;
            }
            let out0 = sym_slots
                .get(&0)
                .copied()
                .unwrap_or_else(|| pool.intern(SymExpr::Slot(0)));
            let out1 = sym_slots
                .get(&1)
                .copied()
                .unwrap_or_else(|| pool.intern(SymExpr::Slot(1)));
            if pool.exprs[out0 as usize] != SymExpr::Slot(1) {
                break;
            }
            let Some((mul_const, add_const, is_xor, is_mask, modulus)) =
                match_feistel_expr(&pool, out1)
            else {
                break;
            };
            // Static range proof: ensure intermediate `v` never exceeds 2^24 - 1
            // (so u32 arithmetic and Barrett reciprocal are bit-exact with fast_mod).
            let term_max = if mul_const == 0 {
                max_y.saturating_mul(max_y)
            } else {
                max_y.saturating_mul(mul_const as u64)
            }
            .saturating_add(add_const as u64);
            let v_max = if is_xor {
                let bits = 64 - (term_max | max_x).leading_zeros();
                if bits >= 63 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                }
            } else {
                term_max.saturating_add(max_x)
            };
            if v_max >= (1u64 << 24) {
                return None;
            }
            if !is_mask && !(2..=65536).contains(&modulus) {
                return None;
            }
            // Exact unsigned identity: for proven non-negative `v` and power-of-two
            // modulus `2^k`, `v mod 2^k == v & (2^k - 1)` with no division.
            let (is_mask, modulus) = if !is_mask && modulus.is_power_of_two() {
                (true, modulus - 1)
            } else {
                (is_mask, modulus)
            };
            let magic = if is_mask {
                0
            } else {
                (1u64 << 40).div_ceil(modulus as u64)
            };
            let next_max_y = if is_mask {
                (modulus as u64).min(v_max)
            } else {
                (modulus as u64 - 1).min(v_max)
            };
            max_x = max_y;
            max_y = next_max_y;
            rounds.push(FeistelRound {
                mul_const,
                add_const,
                flags: (is_xor as u8) | ((is_mask as u8) << 1),
                modulus,
                magic,
            });
            // Bound compile-time RSS: clear symbolic AST pool between rounds.
            pool.exprs.clear();
            pool.map.clear();
            round_start = pos + 1;
        }
        pos += 1;
    }
    if rounds.len() < 8 {
        return None;
    }
    let tail_toks = &owned_inner[round_start..];
    let mut tail_d = 2usize;
    let mut tail_ops_raw = Vec::new();
    compile_linear_ops(tail_toks, &mut tail_d, &mut tail_ops_raw, 64)?;
    let mut map = std::collections::HashMap::new();
    let mut next = 0u32;
    let tail_ops: Vec<SOp> = tail_ops_raw
        .iter()
        .map(|op| remap_sop(op, &mut map, &mut next))
        .collect();
    if next as usize > SIMD_STACK {
        return None;
    }
    let tail_in = [
        *map.get(&0).unwrap_or(&{
            let id = next;
            next += 1;
            id
        }),
        *map.get(&1).unwrap_or(&{
            let id = next;
            next += 1;
            id
        }),
    ];
    if next as usize > SIMD_STACK {
        return None;
    }
    let top = tail_d.min(4);
    let mut tail_out = Vec::new();
    if tail_d > 0 {
        for s in (tail_d - top)..tail_d {
            tail_out.push(*map.get(&(s as u32))?);
        }
    }
    // Check fast RGB tail: `exch d0 div exch d1 div 1 2 index sub`.
    let simple_rgb_divs = if tail_toks.len() == 10
        && is_name(&tail_toks[0], b"exch")
        && is_name(&tail_toks[2], b"div")
        && is_name(&tail_toks[3], b"exch")
        && is_name(&tail_toks[5], b"div")
        && matches!(tail_toks[6], Tok::Num(v) if v == 1.0)
        && matches!(tail_toks[7], Tok::Num(v) if v == 2.0)
        && is_name(&tail_toks[8], b"index")
        && is_name(&tail_toks[9], b"sub")
    {
        if let (Tok::Num(d0), Tok::Num(d1)) = (&tail_toks[1], &tail_toks[4]) {
            Some((*d0, *d1))
        } else {
            None
        }
    } else {
        None
    };
    Some(FeistelPlan {
        rounds,
        tail_ops,
        tail_in,
        tail_out,
        simple_rgb_divs,
    })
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
        let kind_cond: Vec<bool> = kind.iter().map(|&k| k == Kind::Cond).collect();
        let kind_ifelse_b1: Vec<bool> = kind.iter().map(|&k| k == Kind::IfElseB1).collect();
        let feistel = build_feistel_plan(&toks, &block_ok, domain);
        let (simd_plan, simd_in, simd_out) = build_simd_plan(
            &toks,
            &m,
            &kind_cond,
            &kind_ifelse_b1,
            &block_ok,
            domain.len() / 2,
        )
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
            feistel,
        })
    }

    /// Whether the fast 2-register `u32` Feistel plan applies.
    pub fn has_feistel(&self) -> bool {
        self.feistel.is_some()
    }

    /// Evaluate a batch of up to 512 pixels through the `u32` Feistel chunked VM.
    /// Processes all rounds in the outer loop over L1-resident `u32` arrays
    /// (512 pixels amortized per round dispatch, branchless AVX2 inner loops).
    pub fn eval_feistel_batch(
        &self,
        xs_in: &[f64],
        ys_in: &[f64],
        n_out: usize,
        out_vals: &mut [[f64; 4]],
    ) -> Result<()> {
        let fp = self
            .feistel
            .as_ref()
            .ok_or_else(|| Error("function has no feistel plan".into()))?;
        let count = xs_in.len().min(ys_in.len()).min(out_vals.len());
        const FC: usize = 512;
        let mut xs = [0u32; FC];
        let mut ys = [0u32; FC];
        let mut base = 0usize;
        while base < count {
            let chunk = (count - base).min(FC);
            for i in 0..chunk {
                xs[i] = xs_in[base + i].trunc() as u32;
                ys[i] = ys_in[base + i].trunc() as u32;
            }
            run_feistel_rounds(&fp.rounds, &mut xs, &mut ys, chunk);
            if let (Some((d0, d1)), 3) = (fp.simple_rgb_divs, n_out) {
                for i in 0..chunk {
                    let r = xs[i] as f64 / d0;
                    let g = ys[i] as f64 / d1;
                    out_vals[base + i] = [r, g, 1.0 - r, 0.0];
                }
            } else {
                let level = cached_level();
                fearless_simd::dispatch!(level, simd => {
                    let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
                    let mut i = 0;
                    while i < chunk {
                        let take = (chunk - i).min(4);
                        let mut ax = [0.0f64; 4];
                        let mut ay = [0.0f64; 4];
                        for k in 0..take {
                            ax[k] = xs[i + k] as f64;
                            ay[k] = ys[i + k] as f64;
                        }
                        st[fp.tail_in[0] as usize] = f64x4::from_slice(simd, &ax);
                        st[fp.tail_in[1] as usize] = f64x4::from_slice(simd, &ay);
                        exec_simd_ops(simd, &fp.tail_ops, &mut st);
                        let tbase = fp.tail_out.len().saturating_sub(n_out);
                        let mut arrs = [[0.0f64; 4]; 4];
                        for c in 0..n_out.min(4) {
                            arrs[c] = st[fp.tail_out[tbase + c] as usize].to_array();
                        }
                        for k in 0..take {
                            out_vals[base + i + k] = [arrs[0][k], arrs[1][k], arrs[2][k], arrs[3][k]];
                        }
                        i += take;
                    }
                });
            }
            base += chunk;
        }
        Ok(())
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
        exec_simd_ops(simd, plan, st);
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
                        Op::And => {
                            bin(st, |a, b| ((a.trunc() as i64) & (b.trunc() as i64)) as f64)?
                        }
                        Op::Or => bin(st, |a, b| ((a.trunc() as i64) | (b.trunc() as i64)) as f64)?,
                        Op::Xor => {
                            bin(st, |a, b| ((a.trunc() as i64) ^ (b.trunc() as i64)) as f64)?
                        }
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
                            if len.saturating_add(n) > MAX_STACK {
                                return Err(Error("function stack overflow".into()));
                            }
                            st.extend_from_within(len - n..len);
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

fn exec_simd_ops<S: Simd>(simd: S, ops: &[SOp], st: &mut [f64x4<S>; SIMD_STACK]) {
    for op in ops {
        match op {
            SOp::Const(v, slot) => st[*slot as usize] = f64x4::splat(simd, *v),
            SOp::Bin(o, a, b) => {
                let x = st[*a as usize];
                let y = st[*b as usize];
                st[*a as usize] = match o {
                    0 => x + y,
                    1 => x - y,
                    2 => x * y,
                    3 => x / y,
                    _ => (x / y).trunc(),
                };
            }
            SOp::Un(o, slot) => {
                let slot = *slot as usize;
                st[slot] = match o {
                    0 => -st[slot],
                    1 => st[slot].trunc(),
                    2 => st[slot].floor(),
                    3 => st[slot].abs(),
                    4 => st[slot].sqrt(),
                    5 => {
                        let a = st[slot].to_array();
                        f64x4::from_slice(
                            simd,
                            &[
                                a[0].to_radians().sin(),
                                a[1].to_radians().sin(),
                                a[2].to_radians().sin(),
                                a[3].to_radians().sin(),
                            ],
                        )
                    }
                    6 => {
                        let a = st[slot].to_array();
                        f64x4::from_slice(
                            simd,
                            &[
                                a[0].to_radians().cos(),
                                a[1].to_radians().cos(),
                                a[2].to_radians().cos(),
                                a[3].to_radians().cos(),
                            ],
                        )
                    }
                    _ => {
                        let a = st[slot].to_array();
                        f64x4::from_slice(
                            simd,
                            &[
                                (a[0] == 0.0) as u8 as f64,
                                (a[1] == 0.0) as u8 as f64,
                                (a[2] == 0.0) as u8 as f64,
                                (a[3] == 0.0) as u8 as f64,
                            ],
                        )
                    }
                };
            }
            SOp::Bit(o, a, b) => {
                let xa = st[*a as usize].to_array();
                let xb = st[*b as usize].to_array();
                let mut r = [0.0f64; 4];
                for k in 0..4 {
                    let ia = xa[k].trunc() as i64;
                    let ib = xb[k].trunc() as i64;
                    r[k] = match o {
                        0 => (ia & ib) as f64,
                        1 => (ia | ib) as f64,
                        _ => (ia ^ ib) as f64,
                    };
                }
                st[*a as usize] = f64x4::from_slice(simd, &r);
            }
            SOp::Cmp(o, a, b) => {
                let xa = st[*a as usize].to_array();
                let xb = st[*b as usize].to_array();
                let mut r = [0.0f64; 4];
                for k in 0..4 {
                    let ok = match o {
                        0 => xa[k] < xb[k],
                        1 => xa[k] > xb[k],
                        2 => xa[k] <= xb[k],
                        3 => xa[k] >= xb[k],
                        4 => xa[k] == xb[k],
                        _ => xa[k] != xb[k],
                    };
                    r[k] = ok as u8 as f64;
                }
                st[*a as usize] = f64x4::from_slice(simd, &r);
            }
            SOp::Mod(a, b) => {
                let x = st[*a as usize];
                let y = st[*b as usize];
                st[*a as usize] = x - y * (x / y + 1e-9).floor();
            }
            SOp::ModConst(a, y, inv) => {
                let x = st[*a as usize];
                let yv = f64x4::splat(simd, *y);
                let invv = f64x4::splat(simd, *inv);
                st[*a as usize] = x - yv * (x * invv + 1e-9).floor();
            }
            SOp::CopyAt(src, dst) => st[*dst as usize] = st[*src as usize],
            SOp::Exch2(i, j) => st.swap(*i as usize, *j as usize),
            SOp::RepeatSeq {
                items,
                repeat,
                brent_state,
                brent_counters,
            } => {
                let mut active: u8 = 0b1111;
                let mut tmp = [f64x4::splat(simd, 0.0); SIMD_STACK];
                let mut prev = [f64x4::splat(simd, 0.0); 16];
                let use_brent = !brent_state.is_empty() && !brent_counters.is_empty();
                let mut has_tort = [false; 4];
                let mut tortoise = [[0u64; 8]; 4];
                let mut t_ctr = [[0.0f64; 4]; 4];
                let mut t_step = [0u32; 4];
                let mut power = [1u32; 4];
                let mut lam = [0u32; 4];
                let mut rem_left = [u32::MAX; 4];
                let ns = brent_state.len();
                let nc = brent_counters.len();
                for step in 0..*repeat {
                    for (k, &rem) in rem_left.iter().enumerate() {
                        if rem == 0 {
                            active &= !(1 << k);
                        }
                    }
                    if active == 0 {
                        break;
                    }
                    let mut changed_any: u8 = 0;
                    for item in items {
                        exec_simd_ops(simd, &item.cond_ops, st);
                        let cv = st[item.cond_slot as usize].to_array();
                        let mut run_mask = active;
                        for (k, &c) in cv.iter().enumerate() {
                            if c == 0.0 {
                                run_mask &= !(1 << k);
                            }
                        }
                        if run_mask == 0 {
                            continue;
                        }
                        let nw = item.live_writes.len();
                        if run_mask == 0b1111 {
                            if nw <= prev.len() {
                                for (pi, &s) in item.live_writes.iter().enumerate() {
                                    prev[pi] = st[s as usize];
                                }
                                exec_simd_ops(simd, &item.body_ops, st);
                                for (pi, &s) in item.live_writes.iter().enumerate() {
                                    let pa = prev[pi].to_array();
                                    let na = st[s as usize].to_array();
                                    for k in 0..4 {
                                        if pa[k].to_bits() != na[k].to_bits() {
                                            changed_any |= 1 << k;
                                        }
                                    }
                                }
                            } else {
                                exec_simd_ops(simd, &item.body_ops, st);
                                changed_any |= run_mask;
                            }
                        } else {
                            for &s in &item.touched_slots {
                                tmp[s as usize] = st[s as usize];
                            }
                            exec_simd_ops(simd, &item.body_ops, &mut tmp);
                            for &s in &item.live_writes {
                                let si = s as usize;
                                let mut d_arr = st[si].to_array();
                                let s_arr = tmp[si].to_array();
                                let mut dirty = false;
                                for k in 0..4 {
                                    if (run_mask & (1 << k)) != 0
                                        && d_arr[k].to_bits() != s_arr[k].to_bits()
                                    {
                                        d_arr[k] = s_arr[k];
                                        changed_any |= 1 << k;
                                        dirty = true;
                                    }
                                }
                                if dirty {
                                    st[si] = f64x4::from_slice(simd, &d_arr);
                                }
                            }
                        }
                    }
                    active &= changed_any;
                    if active == 0 {
                        break;
                    }
                    if use_brent {
                        let mut cur_states = [[0u64; 8]; 4];
                        for (si, &slot) in brent_state.iter().enumerate() {
                            let arr = st[slot as usize].to_array();
                            for k in 0..4 {
                                cur_states[k][si] = arr[k].to_bits();
                            }
                        }
                        let mut cur_ctrs = [[0.0f64; 4]; 4];
                        for (ci, &slot) in brent_counters.iter().enumerate() {
                            let arr = st[slot as usize].to_array();
                            for k in 0..4 {
                                cur_ctrs[k][ci] = arr[k];
                            }
                        }
                        for k in 0..4 {
                            if (active & (1 << k)) == 0 {
                                continue;
                            }
                            if rem_left[k] != u32::MAX {
                                rem_left[k] -= 1;
                                continue;
                            }
                            if !has_tort[k] {
                                tortoise[k][..ns].copy_from_slice(&cur_states[k][..ns]);
                                t_ctr[k][..nc].copy_from_slice(&cur_ctrs[k][..nc]);
                                t_step[k] = step;
                                power[k] = 1;
                                lam[k] = 0;
                                has_tort[k] = true;
                            } else if cur_states[k][..ns] == tortoise[k][..ns] {
                                let period = step - t_step[k];
                                let rem = (*repeat - 1) - step;
                                let full = rem / period;
                                if full > 0 {
                                    let mut exact = true;
                                    let mut deltas = [0.0f64; 4];
                                    for ci in 0..nc {
                                        let dc = cur_ctrs[k][ci] - t_ctr[k][ci];
                                        let next_c = cur_ctrs[k][ci] + full as f64 * dc;
                                        if !dc.is_finite()
                                            || !next_c.is_finite()
                                            || next_c.abs() >= (1u64 << 52) as f64
                                        {
                                            exact = false;
                                            break;
                                        }
                                        deltas[ci] = next_c;
                                    }
                                    if exact {
                                        for (ci, &slot) in brent_counters.iter().enumerate() {
                                            let mut arr = st[slot as usize].to_array();
                                            arr[k] = deltas[ci];
                                            st[slot as usize] = f64x4::from_slice(simd, &arr);
                                        }
                                        let tail = rem % period;
                                        rem_left[k] = tail;
                                        if tail == 0 {
                                            active &= !(1 << k);
                                        }
                                    }
                                } else {
                                    rem_left[k] = rem;
                                }
                            } else {
                                lam[k] += 1;
                                if lam[k] == power[k] {
                                    tortoise[k][..ns].copy_from_slice(&cur_states[k][..ns]);
                                    t_ctr[k][..nc].copy_from_slice(&cur_ctrs[k][..nc]);
                                    t_step[k] = step;
                                    power[k] = power[k].saturating_mul(2);
                                    lam[k] = 0;
                                }
                            }
                        }
                    }
                }
            }
            SOp::IfElse {
                cond_slot,
                cond_ops,
                then_ops,
                else_ops,
                then_writes,
                else_writes,
            } => {
                exec_simd_ops(simd, cond_ops, st);
                let cv = st[*cond_slot as usize].to_array();
                let mut tmask = 0u8;
                for (k, &c) in cv.iter().enumerate() {
                    if c != 0.0 {
                        tmask |= 1 << k;
                    }
                }
                if tmask == 0b1111 {
                    exec_simd_ops(simd, then_ops, st);
                } else if tmask == 0 {
                    exec_simd_ops(simd, else_ops, st);
                } else {
                    let mut st_else = *st;
                    exec_simd_ops(simd, then_ops, st);
                    exec_simd_ops(simd, else_ops, &mut st_else);
                    for &s in then_writes.iter().chain(else_writes.iter()) {
                        let si = s as usize;
                        let ta = st[si].to_array();
                        let ea = st_else[si].to_array();
                        let mut out = [0.0f64; 4];
                        for k in 0..4 {
                            out[k] = if (tmask & (1 << k)) != 0 {
                                ta[k]
                            } else {
                                ea[k]
                            };
                        }
                        st[si] = f64x4::from_slice(simd, &out);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_feistel_rounds_avx2(
    rounds: &[FeistelRound],
    xs: &mut [u32; 512],
    ys: &mut [u32; 512],
    chunk: usize,
) {
    use core::arch::x86_64::*;
    let n_vec = chunk.div_ceil(8);
    let mut a = xs;
    let mut b = ys;
    for r in rounds {
        let mc = r.mul_const;
        let ac_v = _mm256_set1_epi32(r.add_const as i32);
        let m = r.modulus;
        let m_v = _mm256_set1_epi32(m as i32);
        let is_xor = r.is_xor();
        let is_mask = r.is_mask();
        let quad = mc == 0;
        let mc_v = _mm256_set1_epi32(mc as i32);
        let magic_v = _mm256_set1_epi32(r.magic as i32);
        if is_mask {
            match (quad, is_xor) {
                (true, false) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, vb), ac_v);
                        let v = _mm256_and_si256(_mm256_add_epi32(t, va), m_v);
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), v);
                    }
                }
                (true, true) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, vb), ac_v);
                        let v = _mm256_and_si256(_mm256_xor_si256(t, va), m_v);
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), v);
                    }
                }
                (false, false) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, mc_v), ac_v);
                        let v = _mm256_and_si256(_mm256_add_epi32(t, va), m_v);
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), v);
                    }
                }
                (false, true) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, mc_v), ac_v);
                        let v = _mm256_and_si256(_mm256_xor_si256(t, va), m_v);
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), v);
                    }
                }
            }
        } else if r.magic <= u32::MAX as u64 {
            match (quad, is_xor) {
                (true, false) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, vb), ac_v);
                        let v = _mm256_add_epi32(t, va);
                        let qe = _mm256_srli_epi64::<40>(_mm256_mul_epu32(v, magic_v));
                        let qo = _mm256_srli_epi64::<8>(_mm256_mul_epu32(
                            _mm256_srli_epi64::<32>(v),
                            magic_v,
                        ));
                        let q = _mm256_blend_epi32::<0xAA>(qe, qo);
                        let res = _mm256_sub_epi32(v, _mm256_mullo_epi32(q, m_v));
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), res);
                    }
                }
                (true, true) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, vb), ac_v);
                        let v = _mm256_xor_si256(t, va);
                        let qe = _mm256_srli_epi64::<40>(_mm256_mul_epu32(v, magic_v));
                        let qo = _mm256_srli_epi64::<8>(_mm256_mul_epu32(
                            _mm256_srli_epi64::<32>(v),
                            magic_v,
                        ));
                        let q = _mm256_blend_epi32::<0xAA>(qe, qo);
                        let res = _mm256_sub_epi32(v, _mm256_mullo_epi32(q, m_v));
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), res);
                    }
                }
                (false, false) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, mc_v), ac_v);
                        let v = _mm256_add_epi32(t, va);
                        let qe = _mm256_srli_epi64::<40>(_mm256_mul_epu32(v, magic_v));
                        let qo = _mm256_srli_epi64::<8>(_mm256_mul_epu32(
                            _mm256_srli_epi64::<32>(v),
                            magic_v,
                        ));
                        let q = _mm256_blend_epi32::<0xAA>(qe, qo);
                        let res = _mm256_sub_epi32(v, _mm256_mullo_epi32(q, m_v));
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), res);
                    }
                }
                (false, true) => {
                    for k in 0..n_vec {
                        let off = k * 8;
                        let va = _mm256_loadu_si256(a.as_ptr().add(off).cast());
                        let vb = _mm256_loadu_si256(b.as_ptr().add(off).cast());
                        let t = _mm256_add_epi32(_mm256_mullo_epi32(vb, mc_v), ac_v);
                        let v = _mm256_xor_si256(t, va);
                        let qe = _mm256_srli_epi64::<40>(_mm256_mul_epu32(v, magic_v));
                        let qo = _mm256_srli_epi64::<8>(_mm256_mul_epu32(
                            _mm256_srli_epi64::<32>(v),
                            magic_v,
                        ));
                        let q = _mm256_blend_epi32::<0xAA>(qe, qo);
                        let res = _mm256_sub_epi32(v, _mm256_mullo_epi32(q, m_v));
                        _mm256_storeu_si256(a.as_mut_ptr().add(off).cast(), res);
                    }
                }
            }
        } else {
            for i in 0..chunk {
                let prod = if quad {
                    b[i].wrapping_mul(b[i])
                } else {
                    b[i].wrapping_mul(mc)
                };
                let t0 = prod.wrapping_add(r.add_const);
                let v = if is_xor {
                    t0 ^ a[i]
                } else {
                    t0.wrapping_add(a[i])
                };
                let q = ((v as u64 * r.magic) >> 40) as u32;
                a[i] = v - q * m;
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    if rounds.len() % 2 == 1 {
        std::mem::swap(a, b);
    }
}

#[inline(always)]
fn run_feistel_rounds(
    rounds: &[FeistelRound],
    xs: &mut [u32; 512],
    ys: &mut [u32; 512],
    chunk: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 feature detection; slices are fixed-size [u32; 512].
            unsafe { run_feistel_rounds_avx2(rounds, xs, ys, chunk) };
            return;
        }
    }
    let mut a = xs;
    let mut b = ys;
    for r in rounds {
        let mc = r.mul_const;
        let ac = r.add_const;
        let m = r.modulus;
        let is_xor = r.is_xor();
        let is_mask = r.is_mask();
        let magic = r.magic;
        match (mc == 0, is_xor, is_mask) {
            (true, false, true) => {
                for i in 0..chunk {
                    a[i] = (b[i].wrapping_mul(b[i]).wrapping_add(ac).wrapping_add(a[i])) & m;
                }
            }
            (true, true, true) => {
                for i in 0..chunk {
                    a[i] = (b[i].wrapping_mul(b[i]).wrapping_add(ac) ^ a[i]) & m;
                }
            }
            (false, false, true) => {
                for i in 0..chunk {
                    a[i] = (b[i].wrapping_mul(mc).wrapping_add(ac).wrapping_add(a[i])) & m;
                }
            }
            (false, true, true) => {
                for i in 0..chunk {
                    a[i] = (b[i].wrapping_mul(mc).wrapping_add(ac) ^ a[i]) & m;
                }
            }
            (true, false, false) => {
                for i in 0..chunk {
                    let v = b[i].wrapping_mul(b[i]).wrapping_add(ac).wrapping_add(a[i]);
                    let q = ((v as u64 * magic) >> 40) as u32;
                    a[i] = v - q * m;
                }
            }
            (true, true, false) => {
                for i in 0..chunk {
                    let v = b[i].wrapping_mul(b[i]).wrapping_add(ac) ^ a[i];
                    let q = ((v as u64 * magic) >> 40) as u32;
                    a[i] = v - q * m;
                }
            }
            (false, false, false) => {
                for i in 0..chunk {
                    let v = b[i].wrapping_mul(mc).wrapping_add(ac).wrapping_add(a[i]);
                    let q = ((v as u64 * magic) >> 40) as u32;
                    a[i] = v - q * m;
                }
            }
            (false, true, false) => {
                for i in 0..chunk {
                    let v = b[i].wrapping_mul(mc).wrapping_add(ac) ^ a[i];
                    let q = ((v as u64 * magic) >> 40) as u32;
                    a[i] = v - q * m;
                }
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    if rounds.len() % 2 == 1 {
        // Odd round count leaves the logical (x, y) swapped relative to caller buffers.
        std::mem::swap(a, b);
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
        // `ifelse` is now SIMD-safe when both branches preserve stack depth.
        let ie = Func4::new(b"1 {2} {3} ifelse", dom).unwrap();
        assert!(ie.simd_safe());
        assert_eq!(ie.eval(&[1.0, 2.0], 1).unwrap(), vec![2.0]);
        // `exp` (unsupported in SIMD) still falls back to scalar.
        assert!(!Func4::new(b"2 exp", dom).unwrap().simd_safe());
        // index without a constant operand: dynamic stack index.
        assert!(!Func4::new(b"dup add index", dom).unwrap().simd_safe());
        // Linear program with constant roll/cvi/mod: SIMD-safe.
        assert!(Func4::new(b"2 2 roll cvi 5 mod", dom).unwrap().simd_safe());
    }

    #[test]
    fn xor_and_bitwise_match_enigma_twins() {
        assert_eq!(ev("12 10 and", &[]), vec![8.0]);
        assert_eq!(ev("12 10 or", &[]), vec![14.0]);
        assert_eq!(ev("12 10 xor", &[]), vec![6.0]);
        let dom = &[0.0, 4096.0, 0.0, 4096.0];
        let prog = b"2 copy add 4095 and xor 17 mod";
        let f = Func4::new(prog, dom).unwrap();
        assert!(f.simd_safe(), "enigma twin ops should be SIMD-safe");
        let level = cached_level();
        fearless_simd::dispatch!(level, simd => {
            let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
            let mut s1 = Vec::new();
            let mut o1 = Vec::new();
            let xs = [13.0, 100.0, 2048.0, 4095.0];
            let ys = [7.0, 300.0, 1024.0, 1.0];
            let vx = f64x4::from_slice(simd, &xs);
            let vy = f64x4::from_slice(simd, &ys);
            let out = f.eval_simd(&vx, &vy, &mut st, 1).unwrap();
            let arr = out[0].to_array();
            for k in 0..4 {
                f.eval_buf(&[xs[k], ys[k]], 1, &mut s1, &mut o1).unwrap();
                assert_eq!(arr[k], o1[0], "lane {k}");
            }
        });
    }

    #[test]
    fn repeat_if_simd_matches_scalar_mandelbrot() {
        // Unrolled Mandelbrot-style conditional loop with diverging lanes.
        let dom = &[-2.0, 2.0, -2.0, 2.0];
        let step = "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 2 mul 3 index add 3 1 roll dup mul exch dup mul sub 4 index add exch 3 -1 roll 1 add 3 1 roll } if ";
        let mut prog = String::from("0 0 0 ");
        for _ in 0..16 {
            prog.push_str(step);
        }
        prog.push_str("exch pop exch pop 3 1 roll pop pop 16 div");
        let f = Func4::new(prog.as_bytes(), dom).unwrap();
        assert!(f.simd_safe(), "RepeatIf loop should be SIMD-safe");
        let level = cached_level();
        fearless_simd::dispatch!(level, simd => {
            let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
            let mut s1 = Vec::new();
            let mut o1 = Vec::new();
            // Mix inside (0, 0), boundary (-1, 0), and fast-escaping (1.8, 1.8) lanes.
            let xs = [0.0, -1.0, 1.8, 0.3];
            let ys = [0.0, 0.0, 1.8, 0.5];
            let vx = f64x4::from_slice(simd, &xs);
            let vy = f64x4::from_slice(simd, &ys);
            let out = f.eval_simd(&vx, &vy, &mut st, 1).unwrap();
            let arr = out[0].to_array();
            for k in 0..4 {
                f.eval_buf(&[xs[k], ys[k]], 1, &mut s1, &mut o1).unwrap();
                assert_eq!(arr[k].to_bits(), o1[0].to_bits(), "lane {k}");
            }
        });
    }

    #[test]
    fn ps4_copia_doble_hits_stack_cap_fast() {
        let mut prog = String::from("1 1 ");
        for k in 1..=30 {
            prog.push_str(&format!("{} copy ", 1usize << k));
        }
        let f = Func4::new(prog.as_bytes(), &[]).unwrap();
        assert!(f.eval(&[0.0, 0.0], 1).is_err());
    }

    #[test]
    fn repeat_seq_coalesces_variants_and_ifelse_matches_scalar() {
        // Syntactic variants of an escape-time loop (4 ge not vs 4 lt,
        // exch sub abs vs sub neg abs, 3 2 roll vs 3 -1 roll, -1 sub vs 1 add)
        // followed by a trailing ifelse.
        let dom = &[-2.0, 2.0, -2.0, 2.0];
        let v1 = "2 copy dup mul exch dup mul add 4 ge not { 2 copy mul 1.96 mul 3 1 roll dup mul exch dup mul sub neg abs 4 index add exch 3 index add 3 2 roll 1 add 3 -2 roll } if ";
        let v2 = "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 1.96 mul 3 -2 roll dup mul exch 1 copy mul exch sub abs 4 index add exch 3 index add 3 -1 roll -1 sub 3 1 roll } if ";
        let mut prog = String::from("{ 0 0 0 ");
        for _ in 0..40 {
            prog.push_str(v1);
            prog.push_str(v2);
        }
        prog.push_str("pop pop 3 -2 roll pop pop dup 80 ge { pop 0 0 0 } { sqrt 42.6 mul dup 348 add sin 1 add 2 div exch dup 402 exch add sin -1 sub 2 div exch 468 add sin 1 add 2 div } ifelse }");
        let f = Func4::new(prog.as_bytes(), dom).unwrap();
        assert!(f.simd_safe());
        // Coalesced into a single RepeatSeq(repeat=80, Brent enabled) plus trailing IfElse.
        let plan = f.simd_plan.as_ref().unwrap();
        let repeats: Vec<(u32, usize, usize)> = plan
            .iter()
            .filter_map(|op| match op {
                SOp::RepeatSeq {
                    repeat,
                    brent_state,
                    brent_counters,
                    ..
                } => Some((*repeat, brent_state.len(), brent_counters.len())),
                _ => None,
            })
            .collect();
        assert_eq!(
            repeats,
            vec![(80, 2, 1)],
            "expected single coalesced RepeatSeq(80) with Brent (2 state, 1 ctr), got {repeats:?}"
        );
        let level = cached_level();
        fearless_simd::dispatch!(level, simd => {
            let mut st = std::array::from_fn(|_| f64x4::splat(simd, 0.0));
            let mut s1 = Vec::new();
            let mut o1 = Vec::new();
            let xs = [0.0, -1.0, 1.8, 0.25];
            let ys = [0.0, 0.0, 1.8, -0.35];
            let vx = f64x4::from_slice(simd, &xs);
            let vy = f64x4::from_slice(simd, &ys);
            let out = f.eval_simd(&vx, &vy, &mut st, 3).unwrap();
            let c0 = out[0].to_array();
            let c1 = out[1].to_array();
            let c2 = out[2].to_array();
            for k in 0..4 {
                f.eval_buf(&[xs[k], ys[k]], 3, &mut s1, &mut o1).unwrap();
                assert!((c0[k] - o1[0]).abs() < 1e-12, "r lane {k}: {} vs {}", c0[k], o1[0]);
                assert!((c1[k] - o1[1]).abs() < 1e-12, "g lane {k}: {} vs {}", c1[k], o1[1]);
                assert!((c2[k] - o1[2]).abs() < 1e-12, "b lane {k}: {} vs {}", c2[k], o1[2]);
            }
        });
    }

    #[test]
    fn feistel_plan_matches_scalar_bitwise() {
        let dom = &[0.0, 1000.0, 0.0, 1000.0];
        let mut prog = String::from("{ cvi exch cvi exch ");
        for k in 0..11 {
            let c = 100 + k * 7;
            if k % 3 == 0 {
                prog.push_str(&format!("dup dup mul {c} add 3 2 roll add 3571 mod "));
            } else if k % 3 == 1 {
                prog.push_str(&format!("dup {c} mul 42 add 3 -1 roll xor 4096 mod "));
            } else {
                prog.push_str(&format!("dup dup mul {c} exch add 3 2 roll xor 4095 and "));
            }
        }
        prog.push_str("exch 4095 div exch 4095 div 1 2 index sub }");
        let f = Func4::new(prog.as_bytes(), dom).unwrap();
        assert!(f.has_feistel(), "feistel plan should compile");
        let xs = [0.0, 1.7, 13.2, 999.9, 500.0, 42.5, 314.1, 777.8];
        let ys = [0.0, 2.3, 987.6, 0.4, 250.0, 99.9, 159.2, 888.1];
        let mut out = [[0.0f64; 4]; 8];
        f.eval_feistel_batch(&xs, &ys, 3, &mut out).unwrap();
        let mut s1 = Vec::new();
        let mut o1 = Vec::new();
        for k in 0..xs.len() {
            f.eval_buf(&[xs[k], ys[k]], 3, &mut s1, &mut o1).unwrap();
            for c in 0..3 {
                assert_eq!(out[k][c].to_bits(), o1[c].to_bits(), "px {k} ch {c}");
            }
        }
    }
}
