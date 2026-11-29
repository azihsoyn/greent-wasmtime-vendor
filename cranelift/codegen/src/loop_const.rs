//! greent patch: integers that a small innermost loop on aarch64 made again in
//! every round.
//!
//! - `GREENT_CRANELIFT_TABLE_BASE` (on unless `0`): the address of an entry of a
//!   static table, `heap + zext(x + c)`, where `x` is a loaded byte or the like
//!   and the sum can't wrap, is `(heap + c) + zext(x)`, with `heap + c` made
//!   once in front of the loop.
//! - `GREENT_CRANELIFT_LOOP_CONST` (on unless `0`): so are the constants that
//!   take several instructions to make.
//!
//! They are made right in front of the loop, not of the loops around it, and
//! only in loops without calls, as each keeps a register busy.

use crate::cursor::{Cursor, FuncCursor};
use crate::flowgraph::ControlFlowGraph;
use crate::ir::{Function, Inst, InstBuilder, InstructionData, Opcode, Value, ValueDef, types};
use crate::loop_address::{remove_unused, sum};
use crate::loop_analysis::{Loop, LoopAnalysis};
use crate::{FxHashMap, FxHashSet};
use alloc::vec::Vec;

/// Loops of more blocks are left alone.
const MAX_BLOCKS: usize = 16;
/// Bases and constants made in front of one loop at most.
const MAX_MADE: usize = 6;
/// Integers in use in a loop at most, with those made here. There are about 26
/// registers for them.
const MAX_LIVE: usize = 20;

/// `cheap`: whether a constant takes one instruction at most.
pub(crate) fn do_loop_constants(
    func: &mut Function,
    cfg: &ControlFlowGraph,
    loops: &LoopAnalysis,
    cheap: impl Fn(u64, crate::ir::Type) -> bool,
) {
    let mut changed = Vec::new();
    let all: Vec<Loop> = loops.loops().collect();
    let outer: FxHashSet<Loop> = all.iter().filter_map(|&lp| loops.loop_parent(lp)).collect();
    let mut insts: FxHashMap<Loop, (usize, Vec<Inst>)> = FxHashMap::default();
    for block in func.layout.blocks() {
        if let Some(lp) = loops.innermost_loop(block).filter(|lp| !outer.contains(lp)) {
            let (blocks, insts) = insts.entry(lp).or_default();
            *blocks += 1;
            insts.extend(func.layout.block_insts(block));
        }
    }
    for lp in all {
        let Some((blocks, insts)) = insts.remove(&lp) else { continue };
        if blocks > MAX_BLOCKS || insts.iter().any(|&i| func.dfg.insts[i].opcode().is_call()) {
            continue;
        }
        let header = loops.loop_header(lp);
        let mut entries = cfg.pred_iter(header).filter(|p| !loops.is_in_loop(p.block, lp));
        let (Some(entry), None) = (entries.next(), entries.next()) else { continue };
        let entry = entry.inst;

        let outside = |func: &Function, v| match func.dfg.value_def(v) {
            ValueDef::Param(block, _) => !loops.is_in_loop(block, lp),
            ValueDef::Result(inst, _) => {
                func.layout.inst_block(inst).is_some_and(|b| !loops.is_in_loop(b, lp))
            }
            _ => false,
        };
        let mut live: FxHashSet<Value> = func.dfg.block_params(header).iter().copied().collect();
        for &inst in &insts {
            live.extend(func.dfg.inst_values(inst).filter(|&v| outside(func, v)));
        }
        live.retain(|&v| func.dfg.value_type(v).is_int());
        let mut room = MAX_LIVE.saturating_sub(live.len()).min(MAX_MADE);

        if table_base() {
            let mut made: FxHashMap<(Value, i64), Value> = FxHashMap::default();
            for &inst in &insts {
                let Some((heap, x, c)) = table_access(func, inst) else { continue };
                if !outside(func, heap) {
                    continue;
                }
                let base = if let Some(&base) = made.get(&(heap, c)) {
                    base
                } else if room > 0 {
                    room -= 1;
                    let mut pos = FuncCursor::new(func).at_inst(entry);
                    let k = pos.ins().iconst(types::I64, c);
                    let base = pos.ins().iadd(heap, k);
                    made.insert((heap, c), base);
                    base
                } else {
                    continue;
                };
                let mut pos = FuncCursor::new(func).at_inst(inst);
                let index = pos.ins().uextend(types::I64, x);
                let to = pos.ins().iadd(base, index);
                match &mut func.dfg.insts[inst] {
                    InstructionData::Load { arg, .. } => *arg = to,
                    InstructionData::Store { args, .. } => args[1] = to,
                    _ => unreachable!(),
                }
                if changed.last() != Some(&lp) {
                    changed.push(lp);
                }
            }
        }
        if loop_const() {
            // The same constant may be made in several blocks.
            let mut made: FxHashMap<(u64, crate::ir::Type), Value> = FxHashMap::default();
            for &inst in &insts {
                let InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } = func.dfg.insts[inst]
                else {
                    continue;
                };
                let v = func.dfg.first_result(inst);
                let ty = func.dfg.value_type(v);
                let bits = imm.bits() as u64 & (u64::MAX >> (64 - ty.bits()));
                if ty.bits() < 32 || cheap(bits, ty) {
                    continue;
                }
                if let Some(&other) = made.get(&(bits, ty)) {
                    func.dfg.clear_results(inst);
                    func.dfg.change_to_alias(v, other);
                    func.layout.remove_inst(inst);
                } else if room > 0 {
                    room -= 1;
                    func.layout.remove_inst(inst);
                    func.layout.insert_inst(inst, entry);
                    made.insert((bits, ty), v);
                }
            }
        }
    }
    if !changed.is_empty() {
        remove_unused(func, loops, &changed);
    }
    func.dfg.resolve_all_aliases();
}

/// `heap`, `x` and `c` of an access to `heap + zext(x + c)` where the sum can't
/// wrap.
fn table_access(func: &Function, inst: Inst) -> Option<(Value, Value, i64)> {
    let addr = match func.dfg.insts[inst] {
        InstructionData::Load { arg, .. } => arg,
        InstructionData::Store { args: [_, addr], .. } => addr,
        _ => return None,
    };
    let def = |v| func.dfg.value_def(v).inst().map(|i| func.dfg.insts[i]);
    let InstructionData::Binary { opcode: Opcode::Iadd, args: [a, b] } = def(addr)? else {
        return None;
    };
    let index = |v| match def(v) {
        Some(InstructionData::Unary { opcode: Opcode::Uextend, arg })
            if func.dfg.value_type(arg) == types::I32 =>
        {
            sum(func, arg)
        }
        _ => None,
    };
    let (heap, (x, c)) = match (index(a), index(b)) {
        (None, Some(s)) => (a, s),
        (Some(s), None) => (b, s),
        _ => return None,
    };
    let c = u64::from(u32::try_from(c).ok()?);
    let fits = crate::opts::max_value(&func.dfg, x, 4)? + c <= u64::from(u32::MAX);
    fits.then_some((heap, x, c as i64))
}

#[cfg(feature = "std")]
fn on(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| v != "0")
}

#[cfg(feature = "std")]
fn table_base() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on("GREENT_CRANELIFT_TABLE_BASE"))
}

#[cfg(feature = "std")]
fn loop_const() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on("GREENT_CRANELIFT_LOOP_CONST"))
}

#[cfg(not(feature = "std"))]
fn table_base() -> bool {
    true
}

#[cfg(not(feature = "std"))]
fn loop_const() -> bool {
    true
}
