//! greent patch: what the register allocator put in is improved, before the
//! allocator's checker runs, if it is on.
//!
//! First, a reload of a slot whose value is still in a register becomes a move
//! from it, and a spilled value that is reloaded soon is also copied to a
//! register that is free until then.
//!
//! Then (unless `GREENT_CRANELIFT_RENAME_MOVES=0`) moves between registers are
//! removed. When the allocator splits the range of a value, the parts can get
//! different registers, with a move between them. Often one of the two
//! registers is free for as long as the value is in the other, and the move is
//! not needed: what computes the value can put it in the second register at
//! once, or what uses it can read it from the first. Both are looked for within
//! a block.

use super::slot_copies::{SlotCopies, early_reload_enabled, reload_copy_enabled};
use alloc::vec::Vec;
use regalloc2::{
    Allocation, Edit, Function, Inst, Operand, OperandConstraint, OperandKind,
    OperandPos, Output, PReg, PRegSet, ProgPoint, RegClass, SpillSlot,
};

/// Items that a rename changes: an index into the block's, and the operand of
/// the instruction, or 0 for a move's source and 1 for its destination.
type Changes = Vec<(usize, usize)>;

/// How many instructions and moves to look at on each side of a move.
const WINDOW: usize = 256;

#[derive(Clone, Copy)]
enum Item {
    Inst(Inst),
    /// An index into the output's edits.
    Edit(usize),
}

/// `early` is whether a spill may also copy its value to a register for a
/// reload that follows soon.
pub(super) fn rename_moves<F: Function>(func: &F, out: &mut Output, early: bool) {
    if out.edits.is_empty() {
        return;
    }
    let mut items: Vec<Item> = Vec::new();
    let mut removed = reload_copy_enabled() && copy_reloads(func, out, &mut items, early);
    // Debug info says which register a value is in.
    if enabled() && out.debug_locations.is_empty() {
        removed |= rename(func, out, &mut items);
    }
    if removed {
        out.edits.retain(|(_, Edit::Move { from, to })| from != to);
    }
}

/// Removes moves by using one of the two registers for both parts of a value.
/// Returns whether there were any.
fn rename<F: Function>(func: &F, out: &mut Output, items: &mut Vec<Item>) -> bool {
    let mut removed = false;
    let mut changes = Changes::new();
    let mut next = 0;
    for block in 0..func.num_blocks() {
        if !block_items(func, out, block, &mut next, items, |edit| reg_move(edit).is_some()) {
            continue;
        }
        for n in 0..items.len() {
            let Item::Edit(e) = items[n] else { continue };
            let Some((from, to)) = reg_move(&out.edits[e].1) else {
                continue;
            };
            let new = if backwards(func, out, items, n, from, to, &mut changes) {
                to
            } else if forwards(func, out, items, n, from, to, &mut changes) {
                from
            } else {
                continue;
            };
            for &(i, operand) in &changes {
                match items[i] {
                    Item::Inst(inst) => {
                        let at = out.inst_alloc_offsets[inst.index()] as usize + operand;
                        out.allocs[at] = Allocation::reg(new);
                    }
                    Item::Edit(e) => {
                        let Edit::Move { from, to } = &mut out.edits[e].1;
                        *(if operand == 0 { from } else { to }) = Allocation::reg(new);
                    }
                }
            }
            // A move to the same register is dropped at the end.
            out.edits[e].1 = Edit::Move {
                from: Allocation::reg(new),
                to: Allocation::reg(new),
            };
            removed = true;
        }
    }
    removed
}

/// Whether an edit is a spill or a reload.
fn touches_slot(edit: &Edit) -> bool {
    let Edit::Move { from, to } = edit;
    from.is_stack() || to.is_stack()
}

/// Fills `items` with what is in a block, whose edits start at `next`. Returns
/// whether any of the edits is one that is `wanted`; if not, it stops there.
fn block_items<F: Function>(
    func: &F,
    out: &Output,
    block: usize,
    next: &mut usize,
    items: &mut Vec<Item>,
    wanted: impl Fn(&Edit) -> bool,
) -> bool {
    items.clear();
    let insts = func.block_insns(regalloc2::Block::new(block));
    let end = ProgPoint::before(insts.last());
    let first = *next;
    while *next < out.edits.len() && out.edits[*next].0 <= end {
        *next += 1;
    }
    if !(first..*next).any(|e| wanted(&out.edits[e].1)) {
        return false;
    }
    let mut e = first;
    for inst in insts.iter() {
        while e < *next && out.edits[e].0 <= ProgPoint::before(inst) {
            items.push(Item::Edit(e));
            e += 1;
        }
        items.push(Item::Inst(inst));
    }
    true
}

/// Makes reloads of a slot whose value is still in a register moves from it,
/// and copies a value that is spilled to a register that is free until a
/// reload that follows soon. Returns whether some reloads are not needed.
fn copy_reloads<F: Function>(
    func: &F,
    out: &mut Output,
    items: &mut Vec<Item>,
    early: bool,
) -> bool {
    let early = early && early_reload_enabled();
    let mut copies = SlotCopies::default();
    let mut removed = false;
    let mut added: Vec<(usize, Edit)> = Vec::new();
    let mut reserved: Vec<(usize, PReg)> = Vec::new();
    let mut next = 0;
    for block in 0..func.num_blocks() {
        if !block_items(func, out, block, &mut next, items, touches_slot) {
            continue;
        }
        copies.clear();
        reserved.clear();
        for k in 0..items.len() {
            match items[k] {
                Item::Inst(inst) => {
                    if copies.is_empty() {
                        continue;
                    }
                    let first = out.inst_alloc_offsets[inst.index()] as usize;
                    let ops = func.inst_operands(inst);
                    // An early def is written before the uses are read.
                    for pos in [OperandPos::Early, OperandPos::Late] {
                        for (i, op) in ops.iter().enumerate() {
                            let a = out.allocs[first + i];
                            if op.kind() == OperandKind::Def && op.pos() == pos {
                                if let Some(reg) = a.as_reg() {
                                    copies.kill_reg(reg);
                                } else if let Some(slot) = a.as_stack() {
                                    copies.kill_slot(slot, func.spillslot_size(op.class()));
                                }
                            }
                        }
                        if pos == OperandPos::Late {
                            break;
                        }
                        // An instruction that can read a slot can read a
                        // register that still holds its value.
                        for (i, op) in ops.iter().enumerate() {
                            if op.kind() == OperandKind::Use
                                && op.pos() == OperandPos::Early
                                && let Some(slot) = out.allocs[first + i].as_stack()
                                && let Some(reg) = copies.find(slot)
                            {
                                out.allocs[first + i] = Allocation::reg(reg);
                            }
                        }
                    }
                    copies.kill_regs(func.inst_clobbers(inst));
                }
                Item::Edit(e) => {
                    let Edit::Move { from, to } = out.edits[e].1.clone();
                    match (from.as_reg(), to.as_reg(), from.as_stack(), to.as_stack()) {
                        (Some(from), Some(to), ..) => copies.copy(from, to),
                        (Some(from), _, _, Some(slot)) => {
                            copies.spill(from, slot, func.spillslot_size(from.class()));
                            reserved.retain(|r| r.0 > k);
                            if early
                                && let Some((end, reg)) =
                                    early_reload(func, out, items, k, from, slot, &reserved)
                            {
                                reserved.push((end, reg));
                                let copy = Edit::Move {
                                    from: Allocation::reg(from),
                                    to: Allocation::reg(reg),
                                };
                                added.push((e, copy));
                                copies.copy(from, reg);
                            }
                        }
                        (_, Some(to), Some(slot), _) => {
                            if let Some(reg) = copies.find(slot) {
                                out.edits[e].1 = Edit::Move {
                                    from: Allocation::reg(reg),
                                    to: Allocation::reg(to),
                                };
                                removed |= reg == to;
                            }
                            copies.reload(to, slot);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if !added.is_empty() {
        let mut edits = Vec::with_capacity(out.edits.len() + added.len());
        let mut added = added.into_iter().peekable();
        for (e, edit) in out.edits.drain(..).enumerate() {
            let at = edit.0;
            edits.push(edit);
            if let Some((_, copy)) = added.next_if(|a| a.0 == e) {
                edits.push((at, copy));
            }
        }
        out.edits = edits;
    }
    removed
}

/// A register that can hold `reg`, which edit `k` spills to
/// `slot`, until a later edit in `items` reloads it, and the index of that
/// edit. Nothing in between writes `slot`, and something writes `reg`. It
/// is the register that is reloaded if nothing uses that one until then,
/// or else, in a long block, one that is written before it is next read.
/// Never one that is reserved.
fn early_reload<F: Function>(
    func: &F,
    out: &Output,
    items: &[Item],
    k: usize,
    reg: PReg,
    slot: SpillSlot,
    reserved: &[(usize, PReg)],
) -> Option<(usize, PReg)> {
    const WINDOW: usize = 32;
    // In a long block a chain of reloads can take longer than the rest of
    // the work, so it is worth another instruction.
    const LONG_BLOCK: usize = 256;
    const LONG_WINDOW: usize = 80;
    const NEXT_DEF: usize = 128;
    if reg.class() != RegClass::Int {
        return None;
    }
    let long = items.len() >= LONG_BLOCK;
    let window = if long { LONG_WINDOW } else { WINDOW };
    let rest = &items[k + 1..items.len().min(k + 1 + window)];
    let (len, to) = rest.iter().enumerate().find_map(|(j, item)| match item {
        Item::Edit(e) => {
            let Edit::Move { from, to } = &out.edits[*e].1;
            if from.as_stack() != Some(slot) {
                return None;
            }
            Some((j, to.as_reg()?))
        }
        _ => None,
    })?;
    let mut overwritten = false;
    let mut touched = PRegSet::empty();
    for item in &rest[..len] {
        match item {
            Item::Inst(iix) => {
                if func.inst_clobbers(*iix) != PRegSet::empty() {
                    return None;
                }
                for (op, a) in func.inst_operands(*iix).iter().zip(out.inst_allocs(*iix)) {
                    let def = op.kind() == OperandKind::Def;
                    if def && a.as_stack() == Some(slot) {
                        return None;
                    }
                    if let Some(r) = a.as_reg() {
                        touched.add(r);
                    }
                    overwritten |= def && a.as_reg() == Some(reg);
                }
            }
            Item::Edit(e) => {
                let Edit::Move { from, to: dst } = &out.edits[*e].1;
                if dst.as_stack() == Some(slot) {
                    return None;
                }
                for r in [from.as_reg(), dst.as_reg()].into_iter().flatten() {
                    touched.add(r);
                }
                overwritten |= dst.as_reg() == Some(reg);
            }
        }
    }
    if !overwritten || to == reg {
        return None;
    }
    let end = k + 1 + len;
    let free = |r: PReg, touched: PRegSet| {
        r.class() == RegClass::Int && !touched.contains(r) && !reserved.iter().any(|q| q.1 == r)
    };
    if free(to, touched) {
        return Some((end, to));
    }
    if !long {
        return None;
    }
    // Another register that nothing uses until the reload, and that is
    // written before it is read after it.
    for item in items[end + 1..].iter().take(NEXT_DEF) {
        match item {
            Item::Inst(iix) => {
                if func.inst_clobbers(*iix) != PRegSet::empty() {
                    return None;
                }
                let allocs = out.inst_allocs(*iix);
                let ops = func.inst_operands(*iix).iter().zip(allocs);
                for (op, a) in ops.clone() {
                    if op.kind() == OperandKind::Use
                        && let Some(r) = a.as_reg()
                    {
                        touched.add(r);
                    }
                }
                for (op, a) in ops {
                    if op.kind() == OperandKind::Def
                        && let Some(r) = a.as_reg()
                        && free(r, touched)
                    {
                        return Some((end, r));
                    }
                }
            }
            Item::Edit(e) => {
                let Edit::Move { from, to } = &out.edits[*e].1;
                if let Some(r) = from.as_reg() {
                    touched.add(r);
                }
                if let Some(r) = to.as_reg()
                    && free(r, touched)
                {
                    return Some((end, r));
                }
            }
        }
    }
    None
}

/// The two registers of a move that is still needed.
fn reg_move(edit: &Edit) -> Option<(PReg, PReg)> {
    let Edit::Move { from, to } = edit;
    match (from.as_reg(), to.as_reg()) {
        (Some(from), Some(to)) if from != to && from.class() == to.class() => Some((from, to)),
        _ => None,
    }
}

fn any_register(op: &Operand) -> bool {
    matches!(
        op.constraint(),
        OperandConstraint::Any | OperandConstraint::Reg
    )
}

/// The operands of an instruction with where they are.
fn operands<'a, F: Function>(
    func: &'a F,
    out: &'a Output,
    inst: Inst,
) -> impl Iterator<Item = (usize, &'a Operand, Option<PReg>)> + Clone {
    func.inst_operands(inst)
        .iter()
        .zip(out.inst_allocs(inst))
        .enumerate()
        .map(|(i, (op, a))| (i, op, a.as_reg()))
}

/// Whether what writes `from` before the move at `n` can write `to` instead,
/// and the uses of `from` in between can read it there. Nothing in between may
/// touch `to`, and nothing after the move may read `from`.
fn backwards<F: Function>(
    func: &F,
    out: &Output,
    items: &[Item],
    n: usize,
    from: PReg,
    to: PReg,
    changes: &mut Changes,
) -> bool {
    changes.clear();
    let mut found = false;
    for i in (n.saturating_sub(WINDOW)..n).rev() {
        match items[i] {
            Item::Edit(e) => {
                let Edit::Move { from: f, to: t } = &out.edits[e].1;
                if f == t {
                    continue;
                }
                if t.as_reg() == Some(from) {
                    changes.push((i, 1));
                    found = true;
                    break;
                }
                if f.as_reg() == Some(to) || t.as_reg() == Some(to) {
                    return false;
                }
                if f.as_reg() == Some(from) {
                    changes.push((i, 0));
                }
            }
            Item::Inst(inst) => {
                let clobbers = func.inst_clobbers(inst);
                if clobbers.contains(from) || clobbers.contains(to) {
                    return false;
                }
                let ops = operands(func, out, inst);
                let mut defs = ops
                    .clone()
                    .filter(|(_, op, a)| op.kind() == OperandKind::Def && *a == Some(from));
                if let Some((o, op, _)) = defs.next() {
                    // What the instruction reads from `to` it reads before.
                    if defs.next().is_some()
                        || !any_register(op)
                        || op.pos() != OperandPos::Late
                        || ops.clone().any(|(_, op, a)| {
                            a == Some(to)
                                && (op.kind() == OperandKind::Def || op.pos() == OperandPos::Late)
                        })
                    {
                        return false;
                    }
                    changes.push((i, o));
                    found = true;
                    break;
                }
                for (o, op, a) in ops {
                    if a == Some(to) {
                        return false;
                    }
                    if a == Some(from) {
                        if !any_register(op) {
                            return false;
                        }
                        changes.push((i, o));
                    }
                }
            }
        }
    }
    found && dead_after(func, out, items, n, from)
}

/// Whether `reg` is written before it is read after `n`.
fn dead_after<F: Function>(
    func: &F,
    out: &Output,
    items: &[Item],
    n: usize,
    reg: PReg,
) -> bool {
    for item in items[n + 1..].iter().take(WINDOW) {
        match *item {
            Item::Edit(e) => {
                let Edit::Move { from, to } = &out.edits[e].1;
                if from == to {
                    continue;
                }
                if from.as_reg() == Some(reg) {
                    return false;
                }
                if to.as_reg() == Some(reg) {
                    return true;
                }
            }
            Item::Inst(inst) => {
                let mut written = func.inst_clobbers(inst).contains(reg);
                for (_, op, a) in operands(func, out, inst) {
                    if a == Some(reg) {
                        if op.kind() == OperandKind::Use {
                            return false;
                        }
                        written = true;
                    }
                }
                if written {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether everything that reads `to` after the move at `n` can read `from`
/// instead, which must keep the value until then.
fn forwards<F: Function>(
    func: &F,
    out: &Output,
    items: &[Item],
    n: usize,
    from: PReg,
    to: PReg,
    changes: &mut Changes,
) -> bool {
    changes.clear();
    let mut kept = true;
    for i in n + 1..items.len().min(n + 1 + WINDOW) {
        match items[i] {
            Item::Edit(e) => {
                let Edit::Move { from: f, to: t } = &out.edits[e].1;
                if f == t {
                    continue;
                }
                if f.as_reg() == Some(to) {
                    if !kept {
                        return false;
                    }
                    changes.push((i, 0));
                }
                if t.as_reg() == Some(to) {
                    return true;
                }
                kept &= t.as_reg() != Some(from);
            }
            Item::Inst(inst) => {
                let clobbers = func.inst_clobbers(inst);
                let ops = operands(func, out, inst);
                let is_def = |r: PReg| {
                    clobbers.contains(r)
                        || ops
                            .clone()
                            .any(|(_, op, a)| op.kind() == OperandKind::Def && a == Some(r))
                };
                let from_written = is_def(from);
                for (o, op, a) in ops.clone() {
                    if op.kind() == OperandKind::Use && a == Some(to) {
                        let reused = ops
                            .clone()
                            .any(|(_, d, _)| d.constraint() == OperandConstraint::Reuse(o));
                        // An instruction that writes `from` may do so before
                        // it reads its late uses, or write it early.
                        if !kept || !any_register(op) || reused {
                            return false;
                        }
                        if from_written
                            && (op.pos() == OperandPos::Late
                                || ops.clone().any(|(_, d, a)| {
                                    d.kind() == OperandKind::Def
                                        && d.pos() == OperandPos::Early
                                        && a == Some(from)
                                }))
                        {
                            return false;
                        }
                        changes.push((i, o));
                    }
                }
                if is_def(to) {
                    return true;
                }
                kept &= !from_written;
            }
        }
    }
    false
}

#[cfg(feature = "std")]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_RENAME_MOVES").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn enabled() -> bool {
    true
}
