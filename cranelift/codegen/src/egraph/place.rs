//! greent patch (on unless `GREENT_CRANELIFT_KEEP_PLACE=0`): computes a value
//! before a check where the program did so.
//!
//! Elaboration computes a value right before the first instruction with an
//! effect that needs it. Between a check, such as that of an array's bounds,
//! and that use there may be many more loads, each with its check, and what
//! they loaded for computations that were put off is all live at once. The
//! only way on from a check that doesn't end in a trap is the next block, so a
//! value that is needed after it is always needed, and costs nothing if it is
//! computed where the program computes it.

use crate::inst_predicates::is_pure_for_egraph;
use crate::ir::{Block, Function, Opcode, Value, ValueDef};
use alloc::vec::Vec;
use cranelift_entity::SecondaryMap;
use cranelift_entity::packed_option::{PackedOption, ReservedValue};

/// The values that the pass took out of each block.
#[derive(Default)]
pub(crate) struct Places {
    values: Vec<Value>,
    ends: SecondaryMap<Block, (u32, u32)>,
}

impl Places {
    /// A computation in `block`, whose value is now `value`. All of a block's
    /// are added before those of the next one.
    pub(crate) fn add(&mut self, block: Block, value: Value) {
        let end = self.values.len() as u32;
        let range = &mut self.ends[block];
        if range.0 == range.1 {
            *range = (end, end);
        }
        range.1 += 1;
        self.values.push(value);
    }

    pub(crate) fn of(&self, block: Block) -> core::ops::Range<usize> {
        let (start, end) = self.ends[block];
        start as usize..end as usize
    }

    pub(crate) fn value(&self, i: usize) -> Value {
        self.values[i]
    }
}

/// Which block follows each check.
#[derive(Default)]
pub(crate) struct Checks {
    pub(crate) next: SecondaryMap<Block, PackedOption<Block>>,
    pub(crate) follows: SecondaryMap<Block, bool>,
}

impl Checks {
    pub(crate) fn new(func: &Function) -> Checks {
        let mut checks = Checks::default();
        if !enabled() {
            return checks;
        }
        let dfg = &func.dfg;
        let traps = |block: Block| {
            let end = func.layout.last_inst(block);
            end.is_some_and(|end| dfg.insts[end].opcode() == Opcode::Trap)
        };
        let mut preds: SecondaryMap<Block, u32> = SecondaryMap::with_default(0);
        for block in func.layout.blocks() {
            let Some(end) = func.layout.last_inst(block) else {
                continue;
            };
            let mut next = None;
            let mut ways = 0;
            for call in dfg.insts[end].branch_destination(&dfg.jump_tables, &dfg.exception_tables) {
                let to = call.block(&dfg.value_lists);
                preds[to] += 1;
                if !traps(to) {
                    ways += 1;
                    next = Some(to);
                }
            }
            let checks_something = matches!(dfg.insts[end].opcode(), Opcode::Brif | Opcode::Jump);
            if ways == 1 && checks_something {
                checks.next[block] = next.into();
            }
        }
        for block in func.layout.blocks() {
            if let Some(next) = checks.next[block].expand() {
                if preds[next] == 1 {
                    checks.follows[next] = true;
                } else {
                    checks.next[block] = None.into();
                }
            }
        }
        checks
    }
}

/// Marks what the blocks from `block` on need, as far as `computed` doesn't
/// say that it is there already.
pub(crate) fn mark_needed(
    func: &Function,
    checks: &Checks,
    block: Block,
    needed: &mut SecondaryMap<Value, bool>,
    best: impl Fn(Value) -> Value,
    computed: impl Fn(Value) -> bool,
) {
    let mut todo: Vec<Value> = Vec::new();
    let mut at = Some(block);
    while let Some(b) = at {
        for inst in func.layout.block_insts(b) {
            todo.extend(func.dfg.inst_values(inst));
            while let Some(v) = todo.pop() {
                let v = best(v);
                if v == Value::reserved_value() || needed[v] || computed(v) {
                    continue;
                }
                needed[v] = true;
                if let ValueDef::Result(def, _) = func.dfg.value_def(v)
                    && is_pure_for_egraph(func, def)
                {
                    todo.extend(func.dfg.inst_values(def));
                }
            }
        }
        at = checks.next[b].expand();
    }
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_KEEP_PLACE").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
