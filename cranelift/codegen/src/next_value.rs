//! greent patch (on unless `GREENT_CRANELIFT_NEXT_VALUE=0`): in a loop,
//! computes the next value of a variable after the last use of the current one.
//!
//! The egraph pass places computations in the order in which a jump passes
//! them. A loop that computes the next `x` and then the next `y` from the
//! current `x` needs both values of `x` at once, so they get two registers and
//! every iteration copies one to the other. When the copy is a part of the
//! loop's longest computation, it costs its whole latency: 2 cycles for a
//! vector register on Neoverse N2 and V3.

use crate::inst_predicates::is_pure_for_egraph;
use crate::ir::{Block, Function, Inst, Value, ValueDef};
use alloc::vec::Vec;
use cranelift_entity::SecondaryMap;

/// Blocks with more instructions, and jumps that pass more values, stay as
/// they are, which bounds the time this pass takes.
const MAX_INSTS: usize = 512;
const MAX_VALUES: usize = 32;

/// Runs last of the passes that change the order in a block.
pub(crate) fn do_next_values(func: &mut Function) {
    if !enabled() {
        return;
    }
    let mut places: SecondaryMap<Inst, u32> = SecondaryMap::with_default(u32::MAX);
    let mut pairs: Vec<(Value, Value)> = Vec::new();
    let mut order: Vec<Inst> = Vec::new();
    let blocks: Vec<Block> = func.layout.blocks().collect();
    for block in blocks {
        pairs.clear();
        next_values(func, block, &mut pairs);
        if pairs.is_empty() || pairs.len() > MAX_VALUES {
            continue;
        }
        order.clear();
        order.extend(func.layout.block_insts(block).take(MAX_INSTS + 1));
        if order.len() > MAX_INSTS {
            continue;
        }
        for (i, &inst) in order.iter().enumerate() {
            places[inst] = i as u32;
        }
        let mut changed = false;
        for &(now, next) in &pairs {
            changed |= delay(func, &pairs, &mut order, &mut places, now, next);
        }
        let end = order.pop().unwrap();
        if changed {
            for &inst in &order {
                func.layout.remove_inst(inst);
                func.layout.insert_inst(inst, end);
            }
        }
        for &inst in order.iter().chain([&end]) {
            places[inst] = u32::MAX;
        }
    }
}

/// The parameters of blocks that `block` jumps back to and the values that it
/// passes for them, where it makes the value itself. Only floats and vectors:
/// a copy between integer registers takes no time on most CPUs.
fn next_values(func: &Function, block: Block, pairs: &mut Vec<(Value, Value)>) {
    let dfg = &func.dfg;
    let Some(end) = func.layout.last_inst(block) else {
        return;
    };
    for call in dfg.insts[end].branch_destination(&dfg.jump_tables, &dfg.exception_tables) {
        let to = call.block(&dfg.value_lists);
        let params = dfg.block_params(to);
        for (&now, arg) in params.iter().zip(call.args(&dfg.value_lists)) {
            let Some(next) = arg.as_value() else {
                continue;
            };
            let ty = dfg.value_type(next);
            if (ty.is_float() || ty.is_vector())
                && made_in(func, next) == Some(block)
                && !pairs.contains(&(now, next))
            {
                pairs.push((now, next));
            }
        }
    }
}

/// The block whose instruction makes a value.
fn made_in(func: &Function, v: Value) -> Option<Block> {
    match func.dfg.value_def(v) {
        ValueDef::Result(inst, _) => func.layout.inst_block(inst),
        _ => None,
    }
}

/// Moves the instruction that makes `next` behind the last one that uses `now`.
fn delay(
    func: &Function,
    pairs: &[(Value, Value)],
    order: &mut [Inst],
    places: &mut SecondaryMap<Inst, u32>,
    now: Value,
    next: Value,
) -> bool {
    let dfg = &func.dfg;
    let uses = |inst: Inst, v: Value| dfg.inst_values(inst).any(|u| u == v);
    let Some(make) = dfg.value_def(next).inst() else {
        return false;
    };
    let from = places[make] as usize;
    let end = order.len() - 1;
    // Where the jump itself uses the current value, both are needed at once.
    if !is_pure_for_egraph(func, make) || dfg.inst_results(make).len() != 1 || uses(order[end], now) {
        return false;
    }
    let Some(last) = (from + 1..end).rev().find(|&i| uses(order[i], now)) else {
        return false;
    };
    if order[from + 1..=last].iter().any(|&i| uses(i, next)) {
        return false;
    }
    // The instruction would use another variable after the next value of that
    // one is made: one copy for another.
    let swaps = pairs.iter().any(|&(other, value)| {
        other != now
            && uses(make, other)
            && dfg.value_def(value).inst().is_some_and(|i| {
                let i = places[i] as usize;
                from < i && i <= last
            })
    });
    if swaps {
        return false;
    }
    order[from..=last].rotate_left(1);
    for (i, &inst) in order.iter().enumerate().take(last + 1).skip(from) {
        places[inst] = i as u32;
    }
    true
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_NEXT_VALUE").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
