//! greent patch: jump threading through small blocks.
//!
//! A Wasm `if (result i32) ... else i32.const 0 end` followed by `br_if`
//! becomes a block that only branches on its parameter, reached by jumps
//! that pass a constant or a just-computed condition. Each such jump is
//! replaced by a copy of the small block's branch, so a constant picks its
//! target here, and a condition can be lowered together with its compare.
//!
//! A small block holds only `iconst`s and a `jump` or `brif`. Off with
//! `GREENT_CRANELIFT_JUMP_THREADING=0`.
//!
//! One that ends in a `jump` may also hold `select`s on its parameters. Jumps
//! that pass constants for these are threaded, and the `select`s go away. Off
//! with `GREENT_CRANELIFT_THREAD_SELECT=0`.

use crate::cursor::{Cursor, FuncCursor};
use crate::ir::{
    BlockArg, BlockCall, Function, Inst, InstBuilder, InstructionData, Opcode, Value, ValueDef,
};
use alloc::vec::Vec;
use crate::ir::condcodes::IntCC;
use crate::{FxHashMap, FxHashSet};

/// At most this many `iconst`s in a block that is threaded through.
const MAX_CONSTS: usize = 4;
/// At most this many `select`s.
const MAX_SELECTS: usize = 2;
/// Rounds over the function; each round threads every jump once.
const MAX_ROUNDS: usize = 8;

fn enabled() -> bool {
    #[cfg(feature = "std")]
    {
        std::env::var("GREENT_CRANELIFT_JUMP_THREADING").map_or(true, |v| v != "0")
    }
    #[cfg(not(feature = "std"))]
    {
        true
    }
}

#[cfg(feature = "std")]
fn selects_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_THREAD_SELECT").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn selects_enabled() -> bool {
    true
}

/// Blocks reachable from the entry. Earlier rounds leave unreachable blocks
/// behind, and their uses must not keep a block from being threaded.
fn reachable(func: &Function) -> FxHashSet<crate::ir::Block> {
    let mut seen = FxHashSet::default();
    let mut stack: Vec<_> = func.layout.entry_block().into_iter().collect();
    while let Some(block) = stack.pop() {
        if !seen.insert(block) {
            continue;
        }
        let Some(term) = func.layout.last_inst(block) else {
            continue;
        };
        for call in func.dfg.insts[term]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        {
            stack.push(call.block(&func.dfg.value_lists));
        }
    }
    seen
}

/// Values used outside the block that defines them. A block whose values
/// are used elsewhere (by blocks it dominates) is not threaded through.
fn used_elsewhere(func: &Function, live: &FxHashSet<crate::ir::Block>) -> FxHashSet<Value> {
    let mut out = FxHashSet::default();
    for block in func.layout.blocks().filter(|b| live.contains(b)) {
        for inst in func.layout.block_insts(block) {
            for arg in func.dfg.inst_values(inst) {
                let v = func.dfg.resolve_aliases(arg);
                let def = match func.dfg.value_def(v) {
                    ValueDef::Param(b, _) => Some(b),
                    ValueDef::Result(i, _) => func.layout.inst_block(i),
                    _ => None,
                };
                if def != Some(block) {
                    out.insert(v);
                }
            }
        }
    }
    out
}

/// A small block: its terminator, its `iconst`s, and for a `brif`, the
/// value it really tests and whether the test is negated. `uextend` and
/// `icmp_imm eq/ne _, 0` in the block (Wasm's `i32.eqz`) only feed the test.
struct Small {
    term: Inst,
    consts: Vec<Inst>,
    /// What feeds the test, last first. The branch may also pass these values
    /// to its targets (Wasm's `local.tee` before a `br_if`).
    chain: Vec<Inst>,
    test: Option<(Value, bool)>,
    /// The block's `select`s, and the parameter that each one tests.
    selects: Vec<(Inst, Value)>,
}

fn small_block(
    func: &Function,
    block: crate::ir::Block,
    elsewhere: &FxHashSet<Value>,
) -> Option<Small> {
    if func.dfg.block_params(block).iter().any(|v| elsewhere.contains(v)) {
        return None;
    }
    let term = func.layout.last_inst(block)?;
    if !matches!(
        func.dfg.insts[term],
        InstructionData::Jump { .. } | InstructionData::Brif { .. }
    ) {
        return None;
    }
    // Follow the brif's test back through uextend and compares with 0.
    let mut test = None;
    let mut chain = Vec::new();
    if let InstructionData::Brif { arg, .. } = func.dfg.insts[term] {
        let (mut v, mut neg) = (func.dfg.resolve_aliases(arg), false);
        loop {
            let ValueDef::Result(i, _) = func.dfg.value_def(v) else {
                break;
            };
            if func.layout.inst_block(i) != Some(block) {
                break;
            }
            match func.dfg.insts[i] {
                InstructionData::Unary {
                    opcode: Opcode::Uextend,
                    arg,
                } => v = arg,
                InstructionData::IntCompare {
                    opcode: Opcode::Icmp,
                    cond,
                    args: [arg, zero],
                } if constant(func, zero) == Some(0)
                    && matches!(cond, IntCC::Equal | IntCC::NotEqual) =>
                {
                    neg ^= cond == IntCC::Equal;
                    v = arg;
                }
                _ => break,
            }
            if elsewhere.contains(&func.dfg.first_result(i)) {
                return None;
            }
            chain.push(i);
            v = func.dfg.resolve_aliases(v);
        }
        test = Some((v, neg));
    }
    let mut consts = Vec::new();
    let mut selects = Vec::new();
    for inst in func.layout.block_insts(block) {
        if inst == term {
            break;
        }
        if chain.contains(&inst) {
            continue;
        }
        match func.dfg.insts[inst] {
            InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                ..
            } if consts.len() < MAX_CONSTS
                && !elsewhere.contains(&func.dfg.first_result(inst)) =>
            {
                consts.push(inst)
            }
            // `select`s that test a parameter, in a block that ends in a
            // `jump`: a copy where the parameter is a constant is one of the
            // two values.
            InstructionData::Ternary {
                opcode: Opcode::Select,
                args: [c, ..],
            } if test.is_none()
                && selects.len() < MAX_SELECTS
                && selects_enabled()
                && !elsewhere.contains(&func.dfg.first_result(inst)) =>
            {
                let c = func.dfg.resolve_aliases(c);
                if !func.dfg.block_params(block).contains(&c) {
                    return None;
                }
                selects.push((inst, c));
            }
            _ => return None,
        }
    }
    Some(Small { term, consts, chain, test, selects })
}

fn values_of(call: &BlockCall, func: &Function) -> Option<Vec<Value>> {
    call.args(&func.dfg.value_lists)
        .map(|a| a.as_value())
        .collect()
}

/// Whether `v` is an `iconst`, and its value.
fn constant(func: &Function, v: Value) -> Option<i64> {
    let ValueDef::Result(inst, _) = func.dfg.value_def(func.dfg.resolve_aliases(v)) else {
        return None;
    };
    match func.dfg.insts[inst] {
        InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } => Some(imm.bits()),
        _ => None,
    }
}

/// Threads jumps through small blocks. Returns whether anything changed.
pub fn do_jump_threading(func: &mut Function) -> bool {
    if !enabled() {
        return false;
    }
    let entry = func.layout.entry_block();
    let mut changed = false;
    for _ in 0..MAX_ROUNDS {
        let mut round = false;
        let live = reachable(func);
        let blocks: Vec<_> = func.layout.blocks().filter(|b| live.contains(b)).collect();
        let elsewhere = used_elsewhere(func, &live);
        for pred in blocks {
            let Some(jump) = func.layout.last_inst(pred) else {
                continue;
            };
            let InstructionData::Jump { destination, .. } = func.dfg.insts[jump] else {
                continue;
            };
            let target = destination.block(&func.dfg.value_lists);
            if target == pred || Some(target) == entry {
                continue;
            }
            let Some(Small { term, consts, chain, test, selects }) = small_block(func, target, &elsewhere) else {
                continue;
            };
            let Some(args) = values_of(&destination, func) else {
                continue;
            };
            // What the small block's values are in `pred`.
            let mut map: FxHashMap<Value, Value> = func
                .dfg
                .block_params(target)
                .iter()
                .copied()
                .zip(args)
                .collect();
            if selects.iter().any(|(_, c)| constant(func, map[c]).is_none()) {
                continue;
            }
            let mut pos = FuncCursor::new(func).at_inst(jump);
            for c in &consts {
                let InstructionData::UnaryImm { imm, .. } = pos.func.dfg.insts[*c] else {
                    unreachable!()
                };
                let old = pos.func.dfg.first_result(*c);
                let ty = pos.func.dfg.value_type(old);
                let new = pos.ins().iconst(ty, imm);
                map.insert(old, new);
            }
            for &i in selects.iter().map(|(i, _)| i).chain(chain.iter().rev()) {
                let old = pos.func.dfg.first_result(i);
                let copy = pos.func.dfg.clone_inst(i);
                let args: Vec<_> = pos
                    .func
                    .dfg
                    .inst_values(copy)
                    .map(|v| {
                        let v = pos.func.dfg.resolve_aliases(v);
                        *map.get(&v).unwrap_or(&v)
                    })
                    .collect();
                pos.func
                    .dfg
                    .overwrite_inst_values(copy, args.into_iter());
                pos.insert_inst(copy);
                map.insert(old, pos.func.dfg.first_result(copy));
            }
            let func = pos.func;
            let sub = |v: Value| {
                let v = func.dfg.resolve_aliases(v);
                *map.get(&v).unwrap_or(&v)
            };
            let call = |func: &Function, call: &BlockCall| -> Option<(crate::ir::Block, Vec<BlockArg>)> {
                let args = values_of(call, func)?;
                Some((
                    call.block(&func.dfg.value_lists),
                    args.into_iter().map(|v| BlockArg::Value(sub(v))).collect(),
                ))
            };
            match func.dfg.insts[term] {
                InstructionData::Jump { destination, .. } => {
                    let Some((b, a)) = call(func, &destination) else {
                        continue;
                    };
                    func.replace(jump).jump(b, &a);
                }
                InstructionData::Brif {
                    blocks: [then, els],
                    ..
                } => {
                    let (Some((tb, ta)), Some((eb, ea))) = (call(func, &then), call(func, &els))
                    else {
                        continue;
                    };
                    let (arg, neg) = test.unwrap();
                    let ((tb, ta), (eb, ea)) = if neg { ((eb, ea), (tb, ta)) } else { ((tb, ta), (eb, ea)) };
                    let c = sub(arg);
                    match constant(func, c) {
                        Some(0) => func.replace(jump).jump(eb, &ea),
                        Some(_) => func.replace(jump).jump(tb, &ta),
                        None => func.replace(jump).brif(c, tb, &ta, eb, &ea),
                    };
                }
                _ => unreachable!(),
            }
            round = true;
        }
        if !round {
            break;
        }
        changed = true;
    }
    changed
}
