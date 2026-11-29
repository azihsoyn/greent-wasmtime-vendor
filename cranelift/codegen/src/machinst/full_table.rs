//! greent patch (on unless `GREENT_CRANELIFT_FULL_TABLE=0`): a `br_table` whose
//! index is a byte, or a byte plus or minus a constant, as in most interpreters,
//! gets a table with an entry for each of the 256 bytes, and the byte is the
//! index. Nothing is left to check: no byte is outside of the table, not even
//! when the CPU speculates.

use crate::ir::{DataFlowGraph, InstructionData, Opcode, Value, types};
use crate::machinst::MachLabel;
use alloc::vec::Vec;

const BYTES: usize = 256;

/// Smaller tables would grow by more than this many times.
const MAX_GROWTH: usize = 4;

/// The byte that an index comes from, and what is added to it, for a table of
/// `len` targets without the default one.
pub(crate) fn index(dfg: &DataFlowGraph, idx: Value, len: usize) -> Option<(Value, u32)> {
    if len * MAX_GROWTH < BYTES || dfg.value_type(idx) != types::I32 || !enabled() {
        return None;
    }
    let inst = dfg.value_def(idx).inst()?;
    let (value, add) = match dfg.insts[inst] {
        InstructionData::Binary {
            opcode: Opcode::Iadd,
            args: [x, y],
        } => match (constant(dfg, x), constant(dfg, y)) {
            (_, Some(c)) => (x, c),
            (Some(c), _) => (y, c),
            _ => return None,
        },
        InstructionData::Binary {
            opcode: Opcode::Isub,
            args: [x, y],
        } => (x, constant(dfg, y)?.wrapping_neg()),
        _ => (idx, 0),
    };
    is_byte(dfg, value).then_some((value, add))
}

/// The targets for the bytes; `slice` starts with the default one.
pub(crate) fn targets(slice: &[MachLabel], add: u32) -> Vec<MachLabel> {
    (0..BYTES as u32)
        .map(|byte| {
            let i = byte.wrapping_add(add) as usize;
            *slice[1..].get(i).unwrap_or(&slice[0])
        })
        .collect()
}

fn constant(dfg: &DataFlowGraph, v: Value) -> Option<u32> {
    match dfg.insts[dfg.value_def(v).inst()?] {
        InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } => Some(imm.bits() as u32),
        _ => None,
    }
}

fn is_byte(dfg: &DataFlowGraph, v: Value) -> bool {
    let Some(inst) = dfg.value_def(v).inst() else {
        return false;
    };
    match dfg.insts[inst] {
        InstructionData::Binary {
            opcode: Opcode::Band,
            args,
        } => args
            .iter()
            .any(|&x| constant(dfg, x).is_some_and(|c| c < BYTES as u32)),
        InstructionData::Unary {
            opcode: Opcode::Uextend,
            arg,
        } => dfg.value_type(arg) == types::I8,
        _ => dfg.insts[inst].opcode() == Opcode::Uload8,
    }
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_FULL_TABLE").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
