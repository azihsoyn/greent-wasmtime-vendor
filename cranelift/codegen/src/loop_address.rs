//! greent patch (on unless `GREENT_CRANELIFT_LOOP_ADDRESS=0`): addresses in a
//! loop that counts between two constants.
//!
//! A wasm loop over static arrays often counts up to 0 and adds a constant to
//! the count for each access. The sum is a 32-bit one, so an address needed an
//! `add` (or two) of its own, as the sum could wrap. It cannot when all the
//! values the count takes are known: then `heap + zext(i + c)` is
//! `(heap + c) + sext(i)`, with `heap + c` made once before the loop (aarch64)
//! or `c` in the instruction (x86_64).

use crate::FxHashMap;
use crate::cursor::{Cursor, FuncCursor};
use crate::flowgraph::ControlFlowGraph;
use crate::ir::condcodes::IntCC;
use crate::ir::{
    Block, Function, Inst, InstBuilder, InstructionData, Opcode, Value, ValueDef, types,
};
use crate::loop_analysis::{Loop, LoopAnalysis};
use alloc::vec::Vec;

/// Bases made before a loop at most, as each keeps a register busy in it.
const MAX_BASES: usize = 6;

/// A load or a store whose address is `heap + zext(i + c)`.
struct Access {
    inst: Inst,
    heap: Value,
    /// `c` and the offset of the instruction.
    disp: i64,
}

/// `bases`: whether to make `heap + c` before the loop, or else to leave `c`
/// to the instruction. Runs after the egraph pass, which would undo it.
pub(crate) fn do_loop_addresses(
    func: &mut Function,
    cfg: &ControlFlowGraph,
    loops: &LoopAnalysis,
    bases: bool,
) {
    if !enabled() {
        return;
    }
    let mut changed = Vec::new();
    for lp in loops.loops() {
        let header = loops.loop_header(lp);
        let Some((entry, latch)) = edges(func, cfg, loops, lp) else {
            continue;
        };
        let counts = counts(func, header, entry, latch);
        let Some(rounds) = rounds(func, header, latch, &counts) else {
            continue;
        };
        let mut made = FxHashMap::default();
        for Count { i, first, step, .. } in counts {
            // In lockstep with the count that ends the loop.
            let Some(last) = step.checked_mul(rounds - 1).map(|d| first + d) else {
                continue;
            };
            if i32::try_from(last).is_err() {
                continue;
            }
            let accesses = accesses(func, loops, lp, i, (first.min(last), first.max(last)));
            // On x86_64 a `movslq` takes the place of the `lea`s.
            if accesses.len() < if bases { 1 } else { 2 } {
                continue;
            }
            rewrite(func, header, entry, i, &accesses, bases, &mut made);
            changed.push(lp);
        }
    }
    if !changed.is_empty() {
        remove_unused(func, loops, &changed);
    }
}

/// The branches that enter the loop and go around it, when there is one each.
fn edges(
    func: &Function,
    cfg: &ControlFlowGraph,
    loops: &LoopAnalysis,
    lp: Loop,
) -> Option<(Inst, Inst)> {
    let header = loops.loop_header(lp);
    let (mut entry, mut latch) = (None, None);
    for pred in cfg.pred_iter(header) {
        let edge = if loops.is_in_loop(pred.block, lp) { &mut latch } else { &mut entry };
        if edge.replace(pred.inst).is_some() {
            return None;
        }
    }
    let edges = (entry?, latch?);
    let once = |inst| {
        let dfg = &func.dfg;
        dfg.insts[inst]
            .branch_destination(&dfg.jump_tables, &dfg.exception_tables)
            .iter()
            .filter(|call| call.block(&dfg.value_lists) == header)
            .count()
            == 1
    };
    (once(edges.0) && once(edges.1)).then_some(edges)
}

/// What `inst` passes for parameter `index` of `header`.
fn passed(func: &Function, inst: Inst, header: Block, index: usize) -> Option<Value> {
    let dfg = &func.dfg;
    let call = dfg.insts[inst]
        .branch_destination(&dfg.jump_tables, &dfg.exception_tables)
        .iter()
        .find(|call| call.block(&dfg.value_lists) == header)?;
    call.args(&dfg.value_lists).nth(index)?.as_value()
}

/// A parameter that starts at a constant and changes by a constant.
struct Count {
    i: Value,
    next: Value,
    first: i64,
    step: i64,
}

fn counts(func: &Function, header: Block, entry: Inst, latch: Inst) -> Vec<Count> {
    let count = |(index, &i): (usize, &Value)| {
        if func.dfg.value_type(i) != types::I32 {
            return None;
        }
        let first = i64::from(constant(func, passed(func, entry, header, index)?)?);
        let next = passed(func, latch, header, index)?;
        let (x, step) = sum(func, next)?;
        (x == i).then_some(Count { i, next, first, step: i64::from(step) })
    };
    func.dfg.block_params(header).iter().enumerate().filter_map(count).collect()
}

/// How often the loop runs at most, when it goes on until a count is a constant.
fn rounds(func: &Function, header: Block, latch: Inst, counts: &[Count]) -> Option<i64> {
    let InstructionData::Brif { arg, blocks, .. } = func.dfg.insts[latch] else {
        return None;
    };
    // The loop goes on while `tested` is not `end`.
    let (mut tested, mut end, mut while_not) = (arg, 0, true);
    while let Some(inst) = func.dfg.value_def(tested).inst() {
        match func.dfg.insts[inst] {
            InstructionData::Unary { opcode: Opcode::Uextend, arg } => tested = arg,
            InstructionData::IntCompare {
                opcode: Opcode::Icmp,
                cond: cond @ (IntCC::Equal | IntCC::NotEqual),
                args: [x, y],
            } if func.dfg.value_type(x) == types::I32 => {
                (tested, end) = (x, constant(func, y)?);
                while_not = cond == IntCC::NotEqual;
                break;
            }
            _ => break,
        }
    }
    let taken = blocks[0].block(&func.dfg.value_lists) == header;
    // The egraph pass may have made a test of the next value one of this one.
    let count = counts.iter().find(|c| c.next == tested || c.i == tested)?;
    let way = i64::from(end) - count.first;
    // It meets `end` exactly, on the way there from `first`, so it never wraps.
    if taken != while_not || count.step == 0 || way % count.step != 0 {
        return None;
    }
    let rounds = way / count.step + i64::from(count.i == tested);
    (rounds >= 1).then_some(rounds)
}

fn accesses(
    func: &Function,
    loops: &LoopAnalysis,
    lp: Loop,
    i: Value,
    (least, greatest): (i64, i64),
) -> Vec<Access> {
    let outside = |v| match func.dfg.value_def(v) {
        ValueDef::Param(block, _) => !loops.is_in_loop(block, lp),
        ValueDef::Result(inst, _) => {
            func.layout.inst_block(inst).is_some_and(|b| !loops.is_in_loop(b, lp))
        }
        _ => false,
    };
    let mut out = Vec::new();
    let blocks = func.layout.blocks().filter(|&b| loops.is_in_loop(b, lp));
    for inst in blocks.flat_map(|b| func.layout.block_insts(b)) {
        let (addr, offset) = match func.dfg.insts[inst] {
            InstructionData::Load { arg, offset, .. } => (arg, offset),
            InstructionData::Store { args: [_, addr], offset, .. } => (addr, offset),
            _ => continue,
        };
        let Some(InstructionData::Binary { opcode: Opcode::Iadd, args: [x, y] }) =
            func.dfg.value_def(addr).inst().map(|a| func.dfg.insts[a])
        else {
            continue;
        };
        let count = |v| match func.dfg.insts[func.dfg.value_def(v).inst()?] {
            InstructionData::Unary { opcode: Opcode::Uextend, arg } => Some(arg),
            _ => None,
        };
        let (heap, mut v) = match (count(x), count(y)) {
            (None, Some(v)) => (x, v),
            (Some(v), None) => (y, v),
            _ => continue,
        };
        if func.dfg.value_type(v) != types::I32 || !outside(heap) {
            continue;
        }
        let mut c = 0i32;
        while v != i {
            let Some((x, more)) = sum(func, v) else { break };
            (v, c) = (x, c.wrapping_add(more));
        }
        if v != i || c == 0 {
            continue;
        }
        // `zext(i + c)` is `i + c`, or that and 2^32, for all values of `i`.
        let fits = |c: &i64| least + c >= 0 && greatest + c <= i64::from(u32::MAX);
        let c = i64::from(c);
        if let Some(c) = [c, c + (1 << 32)].into_iter().find(fits) {
            let disp = c + i64::from(i32::from(offset));
            out.push(Access { inst, heap, disp });
        }
    }
    out
}

fn rewrite(
    func: &mut Function,
    header: Block,
    entry: Inst,
    i: Value,
    accesses: &[Access],
    bases: bool,
    made: &mut FxHashMap<(Value, i64), Value>,
) {
    let mut pos = FuncCursor::new(func).at_first_insertion_point(header);
    let index = pos.ins().sextend(types::I64, i);
    for &Access { inst, heap, disp } in accesses {
        let base = if !bases {
            if i32::try_from(disp).is_err() {
                continue;
            }
            heap
        } else if let Some(&base) = made.get(&(heap, disp)) {
            base
        } else if made.len() < MAX_BASES {
            let mut pos = FuncCursor::new(func).at_inst(entry);
            let c = pos.ins().iconst(types::I64, disp);
            let base = pos.ins().iadd(heap, c);
            made.insert((heap, disp), base);
            base
        } else {
            continue;
        };
        let mut pos = FuncCursor::new(func).at_inst(inst);
        let to = pos.ins().iadd(base, index);
        let new = if bases { 0 } else { disp as i32 };
        match &mut func.dfg.insts[inst] {
            InstructionData::Load { arg, offset, .. } => (*arg, *offset) = (to, new.into()),
            InstructionData::Store { args, offset, .. } => (args[1], *offset) = (to, new.into()),
            _ => unreachable!(),
        }
    }
}

/// Removes the sums that no access needs any more.
pub(crate) fn remove_unused(func: &mut Function, loops: &LoopAnalysis, changed: &[Loop]) {
    let mut uses: FxHashMap<Value, u32> = FxHashMap::default();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            for v in func.dfg.inst_values(inst) {
                *uses.entry(v).or_default() += 1;
            }
        }
    }
    let blocks: Vec<_> = func.layout.blocks().collect();
    for block in blocks.into_iter().rev() {
        if !changed.iter().any(|&lp| loops.is_in_loop(block, lp)) {
            continue;
        }
        let insts: Vec<_> = func.layout.block_insts(block).collect();
        for inst in insts.into_iter().rev() {
            if !matches!(
                func.dfg.insts[inst].opcode(),
                Opcode::Iadd | Opcode::Uextend | Opcode::Sextend | Opcode::Iconst
            ) || uses.get(&func.dfg.first_result(inst)).is_some_and(|&n| n > 0)
            {
                continue;
            }
            for v in func.dfg.inst_values(inst).collect::<Vec<_>>() {
                *uses.get_mut(&v).unwrap() -= 1;
            }
            func.layout.remove_inst(inst);
        }
    }
}

/// `v` as `x + c`.
pub(crate) fn sum(func: &Function, v: Value) -> Option<(Value, i32)> {
    let InstructionData::Binary { opcode: Opcode::Iadd, args: [x, y] } =
        func.dfg.insts[func.dfg.value_def(v).inst()?]
    else {
        return None;
    };
    match (constant(func, x), constant(func, y)) {
        (None, Some(c)) => Some((x, c)),
        (Some(c), None) => Some((y, c)),
        _ => None,
    }
}

fn constant(func: &Function, v: Value) -> Option<i32> {
    match func.dfg.insts[func.dfg.value_def(v).inst()?] {
        InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => Some(imm.bits() as i32),
        _ => None,
    }
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_LOOP_ADDRESS").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
