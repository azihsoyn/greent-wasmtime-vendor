//! greent patch (on unless `GREENT_CRANELIFT_SHARE_ADDEND=0`): adds a constant
//! in one instruction when a nearby sum is at hand.
//!
//! On aarch64 `x + c` takes two instructions when `c` does not fit in an
//! immediate. Code that reads several elements of a static array computes
//! `x + c1`, `x + c2` and so on, with constants close to each other. Once the
//! first sum is there, the others are one `add` or `sub` away from it.

use crate::FxHashMap;
use crate::cursor::{Cursor, FuncCursor};
use crate::ir::{Function, InstBuilder, InstructionData, Opcode, Value, types};
use smallvec::SmallVec;

/// Enough for a loop over a few arrays. Each may keep a register busy.
const MAX_SUMS: usize = 4;

/// The constant as the immediate of an `add` or, negated, a `sub`.
fn fits(c: i32) -> bool {
    let c = c.unsigned_abs();
    c < 1 << 12 || (c & 0xfff == 0 && c < 1 << 24)
}

/// Runs after the egraph pass, which would fold the sums back.
pub(crate) fn do_share_addends(func: &mut Function) {
    if !enabled() {
        return;
    }
    // The latest sums for each value added to, oldest first.
    let mut sums: FxHashMap<Value, SmallVec<[(Value, i32); MAX_SUMS]>> = FxHashMap::default();
    let mut pos = FuncCursor::new(func);
    while let Some(_block) = pos.next_block() {
        // Within a block only, so that no sum stays live across others.
        sums.clear();
        while let Some(inst) = pos.next_inst() {
            let InstructionData::Binary {
                opcode: Opcode::Iadd,
                args: [x, y],
            } = pos.func.dfg.insts[inst]
            else {
                continue;
            };
            let sum = pos.func.dfg.first_result(inst);
            if pos.func.dfg.value_type(sum) != types::I32 {
                continue;
            }
            let (x, c) = match (constant(pos.func, x), constant(pos.func, y)) {
                (None, Some(c)) => (x, c),
                (Some(c), None) => (y, c),
                _ => continue,
            };
            if fits(c) {
                continue;
            }
            let near = sums.entry(x).or_default();
            if let Some(&(base, n)) = near.iter().find(|(_, n)| fits(c.wrapping_sub(*n))) {
                let d = c.wrapping_sub(n) as u32;
                let d = pos.ins().iconst(types::I32, i64::from(d));
                pos.func.dfg.insts[inst] = InstructionData::Binary {
                    opcode: Opcode::Iadd,
                    args: [base, d],
                };
            }
            if near.len() == MAX_SUMS {
                near.remove(0);
            }
            near.push((sum, c));
        }
    }
}

fn constant(func: &Function, v: Value) -> Option<i32> {
    let inst = func.dfg.value_def(v).inst()?;
    match func.dfg.insts[inst] {
        InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } => Some(imm.bits() as i32),
        _ => None,
    }
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_SHARE_ADDEND").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
