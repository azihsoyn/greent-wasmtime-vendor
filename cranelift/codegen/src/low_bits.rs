//! greent patch (on unless `GREENT_CRANELIFT_LOW_BITS=0`): finds the 64-bit
//! integers of which nothing uses the upper 32 bits.
//!
//! Code that computes modulo 2^32 in `i64`, such as a hash, extends 32-bit
//! values and masks sums with `0xffffffff` on the way. Addition and the like
//! carry only upwards, so where every path ends in the low 32 bits, such a
//! step is the value it had. Lowering leaves it out, which saves an instruction
//! and often a register, for both values were in use at once.

use crate::ir::types::I64;
use crate::ir::{Function, Inst, InstructionData, Opcode, Value, ValueDef};
use alloc::vec::Vec;
use cranelift_entity::SecondaryMap;

/// The values whose upper 32 bits matter, or `None` if that would change
/// nothing.
pub(crate) fn upper_bits_used(func: &Function) -> Option<SecondaryMap<Value, bool>> {
    if !enabled() || !has_candidate(func) {
        return None;
    }
    let dfg = &func.dfg;
    let mut used = SecondaryMap::with_default(false);
    let mut todo = Vec::new();
    // What the predecessors pass for each block parameter, as linked lists.
    let mut passed: Vec<(Value, u32)> = Vec::new();
    let mut first: SecondaryMap<Value, u32> = SecondaryMap::with_default(u32::MAX);
    let mut mark = |v: Value, todo: &mut Vec<Value>| {
        if dfg.value_type(v) == I64 && !used[v] {
            used[v] = true;
            todo.push(v);
        }
    };
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if !carries_upwards(func, inst) && !takes_low_bits(func, inst) {
                for &v in dfg.inst_args(inst) {
                    mark(v, &mut todo);
                }
            } else if dfg.insts[inst].opcode() == Opcode::Select {
                // The condition is the whole first argument.
                mark(dfg.inst_args(inst)[0], &mut todo);
            } else if dfg.insts[inst].opcode().can_store() {
                // The data is the first argument, then the address.
                for &v in &dfg.inst_args(inst)[1..] {
                    mark(v, &mut todo);
                }
            }
        }
        let Some(end) = func.layout.last_inst(block) else {
            continue;
        };
        for call in dfg.insts[end].branch_destination(&dfg.jump_tables, &dfg.exception_tables) {
            let params = dfg.block_params(call.block(&dfg.value_lists));
            for (&param, arg) in params.iter().zip(call.args(&dfg.value_lists)) {
                if let Some(arg) = arg.as_value()
                    && dfg.value_type(arg) == I64
                {
                    passed.push((arg, first[param]));
                    first[param] = passed.len() as u32 - 1;
                }
            }
        }
    }
    while let Some(v) = todo.pop() {
        match dfg.value_def(v) {
            ValueDef::Result(inst, _) if carries_upwards(func, inst) => {
                let low = masked(func, inst);
                for &arg in dfg.inst_args(inst) {
                    if Some(arg) != low {
                        mark(arg, &mut todo);
                    }
                }
            }
            ValueDef::Result(..) | ValueDef::Union(..) => {}
            ValueDef::Param(..) => {
                let mut next = first[v];
                while let Some(&(arg, rest)) = passed.get(next as usize) {
                    mark(arg, &mut todo);
                    next = rest;
                }
            }
        }
    }
    Some(used)
}

/// Whether the function extends or masks anything.
fn has_candidate(func: &Function) -> bool {
    let dfg = &func.dfg;
    let mut insts = func.layout.blocks().flat_map(|b| func.layout.block_insts(b));
    insts.any(|inst| match dfg.insts[inst].opcode() {
        Opcode::Uextend => dfg.ctrl_typevar(inst) == I64,
        Opcode::Band => masked(func, inst).is_some(),
        _ => false,
    })
}

/// For `x & mask` with a constant below 2^32, which is the same whatever the
/// upper bits of `x` are: `x`.
fn masked(func: &Function, inst: Inst) -> Option<Value> {
    let dfg = &func.dfg;
    if dfg.insts[inst].opcode() != Opcode::Band {
        return None;
    }
    let &[x, y] = dfg.inst_args(inst) else {
        return None;
    };
    let is_low = |v: Value| {
        let ValueDef::Result(def, _) = dfg.value_def(v) else {
            return false;
        };
        matches!(dfg.insts[def], InstructionData::UnaryImm { opcode: Opcode::Iconst, imm }
            if u32::try_from(imm.bits()).is_ok())
    };
    if is_low(y) {
        Some(x)
    } else if is_low(x) {
        Some(y)
    } else {
        None
    }
}

/// Whether the low 32 bits of the result depend only on those of the arguments.
fn carries_upwards(func: &Function, inst: Inst) -> bool {
    matches!(
        func.dfg.insts[inst].opcode(),
        Opcode::Iadd
            | Opcode::Isub
            | Opcode::Imul
            | Opcode::Ineg
            | Opcode::Band
            | Opcode::Bor
            | Opcode::Bxor
            | Opcode::Bnot
            | Opcode::Ishl
            | Opcode::Select
    )
}

/// Whether the instruction uses only the low 32 bits of its first argument.
fn takes_low_bits(func: &Function, inst: Inst) -> bool {
    matches!(
        func.dfg.insts[inst].opcode(),
        Opcode::Ireduce | Opcode::Istore8 | Opcode::Istore16 | Opcode::Istore32
    )
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_LOW_BITS").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
