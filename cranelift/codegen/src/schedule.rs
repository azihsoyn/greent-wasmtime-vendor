//! greent patch (on unless `GREENT_CRANELIFT_SCHEDULE=0`): in a loop that does
//! little but compute, puts the instructions that the longest computations wait
//! for first.
//!
//! The egraph pass leaves a computation next to its first use, one after the
//! other, and the machine code keeps that order. An out-of-order CPU finds the
//! instructions that are ready on its own, but some, such as Neoverse N2, give
//! an instruction a place to run as it comes in, and lose time when each
//! instruction waits for the one before it.
//!
//! Which order is fastest depends on the CPU: the setting `schedule_for`.

use crate::inst_predicates::is_pure_for_egraph;
use crate::ir::{Block, Function, Inst, InstructionData, Opcode, Value, ValueDef};
use crate::settings::ScheduleFor;
use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;
use cranelift_entity::SecondaryMap;

/// Values that a block may keep at once in the new order. With more of them
/// (xchacha20), which order is faster depends on the CPU: Neoverse V3 gets
/// another one, and elsewhere the old one stays.
const MAX_LIVE: usize = 10;

/// A block with fewer instructions has little to reorder.
const MIN_INSTS: u32 = 8;

/// Instructions whose heights fall in the same `STEP` cycles keep the old
/// order. With 1, siphash gets faster on Neoverse N2 but slower on V3.
const STEP: u32 = 2;
const STEP_N2: u32 = 1;

/// On Neoverse V3, for blocks that would keep more than `MAX_LIVE` values.
/// With 1 or 2, xchacha20 gets less fast there.
const STEP_V3_MANY: u32 = 3;

/// Outside loops, blocks with this many instructions get the order of
/// `by_start`, for a CPU that starts `WIDTH` instructions per cycle. In
/// siphash's loop, that order is slower on Neoverse N2 than the one by height.
const LONG: usize = 32;
const WIDTH: u32 = 4;

/// Cycles from an instruction to the ones that use its result, roughly.
fn latency(func: &Function, inst: Inst, uses: &SecondaryMap<Value, u32>) -> u32 {
    use Opcode::*;
    let data = &func.dfg.insts[inst];
    let op = data.opcode();
    match op {
        // Often a part of the instruction that uses it.
        Iconst | Uextend | Ireduce => 0,
        Rotl | Rotr | Ishl | Ushr | Sshr => {
            let by_constant = func.dfg.inst_args(inst).get(1).is_some_and(|&v| constant(func, v));
            u32::from(!by_constant || uses[func.dfg.first_result(inst)] != 1)
        }
        Imul | Umulhi | Smulhi => 3,
        Udiv | Sdiv | Urem | Srem => 10,
        _ if op.can_load() => 4,
        _ => 1,
    }
}

fn constant(func: &Function, v: Value) -> bool {
    func.dfg.value_def(v).inst().is_some_and(|i| {
        matches!(
            func.dfg.insts[i],
            InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                ..
            }
        )
    })
}

/// Whether a block jumps back to itself.
fn is_loop(func: &Function, block: Block) -> bool {
    let dfg = &func.dfg;
    func.layout.last_inst(block).is_some_and(|end| {
        dfg.insts[end]
            .branch_destination(&dfg.jump_tables, &dfg.exception_tables)
            .iter()
            .any(|to| to.block(&dfg.value_lists) == block)
    })
}

/// Whether a block is a whole loop that does little but compute: it jumps back
/// to itself, calls nothing, works on integers only, and at most one in 16 of
/// its instructions uses memory. SIMD table lookups need given registers, and
/// another order can add moves to them. With `straight`, longer blocks that are
/// not loops count too, if at most one in 8 instructions uses memory.
fn computes(func: &Function, block: Block, straight: bool) -> bool {
    let dfg = &func.dfg;
    let is_loop = is_loop(func, block);
    if !is_loop && !straight {
        return false;
    }
    let (mut all, mut memory) = (0, 0);
    for inst in func.layout.block_insts(block) {
        let op = dfg.insts[inst].opcode();
        let integers = dfg
            .inst_results(inst)
            .iter()
            .all(|&v| dfg.value_type(v).is_int());
        if op.is_call() || !integers {
            return false;
        }
        all += u32::from(op != Opcode::Iconst);
        memory += u32::from(op.can_load() || op.can_store());
    }
    if is_loop {
        all >= MIN_INSTS && memory * 16 <= all
    } else {
        all >= 2 * MIN_INSTS && memory * 8 <= all
    }
}

/// Runs after the egraph pass, which makes the order.
pub(crate) fn do_schedule(func: &mut Function, cpu: ScheduleFor) {
    if !enabled() {
        return;
    }
    let n2 = cpu == ScheduleFor::NeoverseN2;
    // The orders to try: heights per step, and values that a block may keep.
    let orders: &[(u32, usize)] = match cpu {
        ScheduleFor::Generic => &[(STEP, MAX_LIVE)],
        ScheduleFor::NeoverseN2 => &[(STEP_N2, MAX_LIVE)],
        ScheduleFor::NeoverseV3 => &[(STEP, MAX_LIVE), (STEP_V3_MANY, usize::MAX)],
    };
    let blocks: Vec<Block> = func
        .layout
        .blocks()
        .filter(|&b| computes(func, b, n2))
        .collect();
    if blocks.is_empty() {
        return;
    }
    let mut uses: SecondaryMap<Value, u32> = SecondaryMap::new();
    // Whether a block other than the one that makes the value uses it.
    let mut outside: SecondaryMap<Value, bool> = SecondaryMap::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            for v in func.dfg.inst_values(inst) {
                uses[v] += 1;
                outside[v] |= home(func, v) != Some(block);
            }
        }
    }
    // How long the longest computation is that starts with an instruction.
    let mut height: SecondaryMap<Inst, u32> = SecondaryMap::new();
    let mut counted: SecondaryMap<Value, bool> = SecondaryMap::new();
    let mut old: Vec<Inst> = Vec::new();
    let mut new: Vec<Inst> = Vec::new();
    for b in blocks {
        old.clear();
        old.extend(func.layout.block_insts(b));
        let Some((&end, body)) = old.split_last() else {
            continue;
        };
        // Instructions with effects keep their order among themselves: none
        // counts for less than the ones after it.
        let mut effects = 0;
        for &inst in body.iter().rev() {
            let mut h = height[inst] + latency(func, inst, &uses);
            if !is_pure_for_egraph(func, inst) {
                h = h.max(effects);
                effects = h;
            }
            height[inst] = h;
            for v in func.dfg.inst_values(inst) {
                if let Some(def) = func.dfg.value_def(v).inst()
                    && func.layout.inst_block(def) == Some(b)
                {
                    height[def] = height[def].max(h);
                }
            }
        }
        let start = body.len() >= LONG && !is_loop(func, b) && start_enabled();
        let start = start.then_some((None, MAX_LIVE));
        let orders = orders.iter().map(|&(step, live)| (Some(step), live));
        for (step, max_live) in start.into_iter().chain(orders) {
            new.clear();
            if let Some(step) = step {
                // What an instruction uses is never less high than itself, and
                // the sort is stable, so it stays before the instruction.
                new.extend_from_slice(body);
                new.sort_by_key(|&i| Reverse(height[i] / step));
            } else {
                by_start(func, body, &height, &uses, &mut new);
            }
            new.push(end);
            if live(func, b, &new, &outside, &mut counted) > max_live {
                continue;
            }
            if new != old {
                for &inst in &new[..new.len() - 1] {
                    func.layout.remove_inst(inst);
                    func.layout.insert_inst(inst, end);
                }
            }
            break;
        }
    }
}

/// Puts instructions in the order in which a CPU could start them, the highest
/// first among those that are ready. An instruction then comes some places
/// after the ones it waits for, where the order by height often puts it next
/// to them.
fn by_start(
    func: &Function,
    body: &[Inst],
    height: &SecondaryMap<Inst, u32>,
    uses: &SecondaryMap<Value, u32>,
    order: &mut Vec<Inst>,
) {
    let mut place: SecondaryMap<Inst, Option<u32>> = SecondaryMap::new();
    // For each instruction, the ones that wait for it, how many it waits for,
    // and the cycle in which all of those are done.
    let mut users: Vec<Vec<usize>> = Vec::new();
    let mut waits: Vec<u32> = Vec::new();
    let mut done: Vec<u32> = Vec::new();
    users.resize_with(body.len(), Vec::new);
    waits.resize(body.len(), 0);
    done.resize(body.len(), 0);
    let mut last_effect: Option<usize> = None;
    for (i, &inst) in body.iter().enumerate() {
        for v in func.dfg.inst_values(inst) {
            if let Some(def) = func.dfg.value_def(v).inst()
                && let Some(def) = place[def]
            {
                users[def as usize].push(i);
                waits[i] += 1;
            }
        }
        // Instructions with effects keep their order among themselves.
        if !is_pure_for_egraph(func, inst)
            && let Some(before) = last_effect.replace(i)
        {
            users[before].push(i);
            waits[i] += 1;
        }
        place[inst] = Some(i as u32);
    }
    // Instructions that wait for none, by the cycle in which they can start,
    // and those of them that can start now.
    let mut later: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    let mut ready: BinaryHeap<(u32, Reverse<usize>)> = BinaryHeap::new();
    later.extend(
        (0..body.len())
            .filter(|&i| waits[i] == 0)
            .map(|i| Reverse((0, i))),
    );
    let (mut cycle, mut started) = (0, 0);
    loop {
        while let Some(&Reverse((at, i))) = later.peek()
            && at <= cycle
        {
            later.pop();
            ready.push((height[body[i]], Reverse(i)));
        }
        let Some((_, Reverse(i))) = ready.pop() else {
            let Some(&Reverse((at, _))) = later.peek() else {
                break;
            };
            (cycle, started) = (at, 0);
            continue;
        };
        order.push(body[i]);
        let takes = latency(func, body[i], uses);
        for &user in &users[i] {
            done[user] = done[user].max(cycle + takes);
            waits[user] -= 1;
            if waits[user] == 0 {
                later.push(Reverse((done[user], user)));
            }
        }
        // What becomes a part of another instruction does not count.
        started += u32::from(takes != 0);
        if started == WIDTH {
            (cycle, started) = (cycle + 1, 0);
        }
    }
    debug_assert_eq!(order.len(), body.len());
}

/// The block that makes a value.
fn home(func: &Function, v: Value) -> Option<Block> {
    match func.dfg.value_def(v) {
        ValueDef::Result(i, _) => func.layout.inst_block(i),
        ValueDef::Param(b, _) => Some(b),
        ValueDef::Union(..) => None,
    }
}

/// The most values that a block's instructions, in this order, keep at once.
fn live(
    func: &Function,
    b: Block,
    order: &[Inst],
    outside: &SecondaryMap<Value, bool>,
    counted: &mut SecondaryMap<Value, bool>,
) -> usize {
    let (mut now, mut most) = (0, 0);
    for &inst in order {
        for &v in func.dfg.inst_results(inst) {
            counted[v] = outside[v];
            now += usize::from(outside[v]);
        }
        for v in func.dfg.inst_values(inst) {
            if home(func, v) != Some(b) {
                counted[v] = false;
            }
        }
    }
    // Backwards: a value starts to count at its last use.
    for &inst in order.iter().rev() {
        for &v in func.dfg.inst_results(inst) {
            now -= usize::from(counted[v]);
        }
        for v in func.dfg.inst_values(inst) {
            if !counted[v] && !constant(func, v) {
                counted[v] = true;
                now += 1;
            }
        }
        most = most.max(now);
    }
    most
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_SCHEDULE").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}

/// Turns off `by_start` alone.
#[cfg(feature = "std")]
fn start_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("GREENT_CRANELIFT_START_ORDER").is_none_or(|v| v != "0")
    })
}

#[cfg(not(feature = "std"))]
fn start_enabled() -> bool {
    true
}
