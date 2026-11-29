//! greent patch: what the register allocator put in is improved, before the
//! allocator's checker runs, if it is on.
//!
//! First, a reload of a slot whose value is still in a register becomes a move
//! from it, and a spilled value that is reloaded soon is also copied to a
//! register that is free until then. What the registers hold is known from the
//! start of the block, or, if one other block leads to it, from that one.
//!
//! Then (unless `GREENT_CRANELIFT_RENAME_MOVES=0`) moves between registers are
//! removed. When the allocator splits the range of a value, the parts can get
//! different registers, with a move between them. Often one of the two
//! registers is free for as long as the value is in the other, and the move is
//! not needed: what computes the value can put it in the second register at
//! once, or what uses it can read it from the first. Both are looked for within
//! a block.

use super::slot_copies::{
    SlotCopies, early_reload_enabled, reload_across_enabled, reload_copy_enabled,
    reload_merge_enabled,
};
use crate::FxHashMap;
use alloc::{vec, vec::Vec};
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
/// reload that follows soon, and `across` whether what registers hold is
/// followed from one block to the next.
pub(super) fn rename_moves<F: Function>(func: &F, out: &mut Output, early: bool, across: bool) {
    if out.edits.is_empty() {
        return;
    }
    let mut items: Vec<Item> = Vec::new();
    let mut removed = false;
    if reload_copy_enabled() {
        let mut merges = Merges::new(func, out, across && reload_across_enabled());
        removed = copy_reloads(func, out, &mut items, early, &mut merges);
        if merges.choose(func, out) {
            removed |= copy_reloads(func, out, &mut items, false, &mut merges);
        }
    }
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
        let wanted = |edit: &Edit| reg_move(edit).is_some();
        if !block_items(func, out, block, &mut next, items, wanted, false) {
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
/// whether any of the edits is one that is `wanted`; if not, it stops there,
/// unless `always` is set.
fn block_items<F: Function>(
    func: &F,
    out: &Output,
    block: usize,
    next: &mut usize,
    items: &mut Vec<Item>,
    wanted: impl Fn(&Edit) -> bool,
    always: bool,
) -> bool {
    items.clear();
    let insts = func.block_insns(regalloc2::Block::new(block));
    let end = ProgPoint::before(insts.last());
    let first = *next;
    while *next < out.edits.len() && out.edits[*next].0 <= end {
        *next += 1;
    }
    if !always && !(first..*next).any(|e| wanted(&out.edits[e].1)) {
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
    merges: &mut Merges,
) -> bool {
    let early = early && early_reload_enabled();
    let mut copies = SlotCopies::default();
    let mut removed = false;
    let mut added: Vec<(usize, Edit)> = Vec::new();
    let mut reserved: Vec<(usize, PReg)> = Vec::new();
    // What the registers hold at the end of blocks that alone lead to a later one.
    let mut ends: FxHashMap<regalloc2::Block, SlotCopies> = FxHashMap::default();
    let mut next = 0;
    for block in 0..func.num_blocks() {
        copies.clear();
        let this = regalloc2::Block::new(block);
        let follow = merges.follow.get(block).is_some_and(|f| *f);
        if follow
            && let [pred] = func.block_preds(this)
            && let Some(at_end) = ends.get(pred)
        {
            copies.clone_from(at_end);
        }
        merges.enter(func, this, &mut copies);
        let always = !copies.is_empty() || merges.root.is_some();
        if !block_items(func, out, block, &mut next, items, touches_slot, always) {
            continue;
        }
        reserved.clear();
        for k in 0..items.len() {
            match items[k] {
                Item::Inst(inst) => {
                    merges.inst(func, out, inst);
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
                            } else {
                                merges.reload(slot, to);
                            }
                            copies.reload(to, slot);
                        }
                        _ => {}
                    }
                    merges.edit(func, &out.edits[e].1);
                }
            }
        }
        if !copies.is_empty() && alone_leads_to(func, this, &merges.follow) {
            ends.insert(this, copies.clone());
        }
        merges.leave(func, this, &copies);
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

/// Slots whose value nearly all ways into a block have in the same register, and
/// that are reloaded to it after that block, as an interpreter's handlers do
/// after the dispatch. The other ways in then get a move or a reload, and those
/// reloads are not needed.
#[derive(Default)]
struct Merges {
    /// Whether each block, or one that it alone leads to, has a reload. Empty if
    /// registers are not followed from one block to the next.
    reloads: Vec<bool>,
    /// The same, or whether such a block is one that several lead to.
    follow: Vec<bool>,
    /// Whether to look for them; false once they are chosen.
    collect: bool,
    /// The block with several ways in that alone leads to the current one, and
    /// what was written since its start.
    root: Option<regalloc2::Block>,
    regs: PRegSet,
    slots: Vec<core::ops::Range<usize>>,
    /// `root`, `regs` and `slots` at the end of blocks.
    paths: FxHashMap<regalloc2::Block, (regalloc2::Block, PRegSet, Vec<core::ops::Range<usize>>)>,
    /// How many reloads there are.
    wanted: FxHashMap<(regalloc2::Block, SpillSlot, PReg), usize>,
    /// What registers hold at the end of blocks that lead to such a block.
    ends: FxHashMap<regalloc2::Block, SlotCopies>,
    chosen: FxHashMap<regalloc2::Block, Vec<(PReg, SpillSlot)>>,
}

impl Merges {
    fn new<F: Function>(func: &F, out: &Output, across: bool) -> Self {
        let mut this = Merges::default();
        if !across {
            return this;
        }
        this.collect = reload_merge_enabled();
        this.reloads = vec![false; func.num_blocks()];
        let mut edits = out.edits.iter().rev().peekable();
        for b in (0..func.num_blocks()).rev() {
            let block = regalloc2::Block::new(b);
            let start = ProgPoint::before(func.block_insns(block).first());
            let mut reload = alone_leads_to(func, block, &this.reloads);
            while let Some((_, Edit::Move { from, .. })) = edits.next_if(|e| e.0 >= start) {
                reload |= from.is_stack();
            }
            this.reloads[b] = reload;
        }
        this.follow = this.reloads.clone();
        if this.collect {
            for b in (0..func.num_blocks()).rev() {
                let block = regalloc2::Block::new(b);
                this.follow[b] |= matches!(func.block_succs(block), [succ]
                        if this.reloads[succ.index()] && func.block_preds(*succ).len() > 1)
                    || alone_leads_to(func, block, &this.follow);
            }
        }
        this
    }

    fn enter<F: Function>(&mut self, func: &F, block: regalloc2::Block, copies: &mut SlotCopies) {
        if let Some(chosen) = self.chosen.get(&block) {
            for &(reg, slot) in chosen {
                copies.reload(reg, slot);
            }
            return;
        }
        self.root = None;
        if !self.collect || !self.reloads[block.index()] {
            return;
        }
        self.regs = PRegSet::empty();
        self.slots.clear();
        match func.block_preds(block) {
            [] => {}
            [pred] => {
                if let Some((root, regs, slots)) = self.paths.get(pred) {
                    self.root = Some(*root);
                    self.regs = *regs;
                    self.slots.clone_from(slots);
                }
            }
            _ if block != func.entry_block() => self.root = Some(block),
            _ => {}
        }
    }

    fn inst<F: Function>(&mut self, func: &F, out: &Output, inst: Inst) {
        if !self.collect || self.root.is_none() {
            return;
        }
        self.regs.union_from(func.inst_clobbers(inst));
        for (op, a) in func.inst_operands(inst).iter().zip(out.inst_allocs(inst)) {
            if op.kind() == OperandKind::Def {
                self.write(*a, func.spillslot_size(op.class()));
            }
        }
    }

    fn write(&mut self, to: Allocation, size: usize) {
        if let Some(reg) = to.as_reg() {
            self.regs.add(reg);
        } else if let Some(slot) = to.as_stack() {
            self.slots.push(slot.index()..slot.index() + size);
        }
    }

    fn reload(&mut self, slot: SpillSlot, reg: PReg) {
        if let Some(root) = self.root
            && self.collect
            && reg.class() == RegClass::Int
            && !self.regs.contains(reg)
            && !self.slots.iter().any(|s| s.contains(&slot.index()))
        {
            *self.wanted.entry((root, slot, reg)).or_default() += 1;
        }
    }

    fn edit<F: Function>(&mut self, func: &F, edit: &Edit) {
        if self.collect && self.root.is_some() {
            let Edit::Move { from, to } = edit;
            let class = from.as_reg().or(to.as_reg()).map_or(RegClass::Vector, |r| r.class());
            if from != to {
                self.write(*to, func.spillslot_size(class));
            }
        }
    }

    fn leave<F: Function>(&mut self, func: &F, block: regalloc2::Block, copies: &SlotCopies) {
        if !self.collect {
            return;
        }
        if let Some(root) = self.root
            && alone_leads_to(func, block, &self.reloads)
        {
            self.paths.insert(block, (root, self.regs, self.slots.clone()));
        }
        if let [succ] = func.block_succs(block)
            && !copies.is_empty()
            && self.reloads[succ.index()]
            && func.block_preds(*succ).len() > 1
        {
            self.ends.insert(block, copies.clone());
        }
    }

    /// Chooses the slots and registers, and adds the moves and reloads to the
    /// blocks that need them. Returns whether there are any.
    fn choose<F: Function>(&mut self, func: &F, out: &mut Output) -> bool {
        self.collect = false;
        self.root = None;
        let mut wanted: Vec<_> = self.wanted.drain().map(|(k, n)| (k.0, n, k.1, k.2)).collect();
        // The most reloads first, in an order that is always the same.
        wanted.sort_unstable_by_key(|w| (w.0, usize::MAX - w.1, w.2, w.3));
        let mut live: Option<Vec<PRegSet>> = None;
        let mut added: Vec<(ProgPoint, Edit)> = Vec::new();
        for (block, _, slot, reg) in wanted {
            let preds = func.block_preds(block);
            let has = |p: &regalloc2::Block| self.ends.get(p).is_some_and(|c| c.holds(reg, slot));
            let missing = preds.iter().filter(|p| !has(p)).count();
            if missing * 4 > preds.len()
                || !preds.iter().all(|&p| only_jumps(func, p))
                || self.chosen.get(&block).is_some_and(|c| c.iter().any(|c| c.0 == reg))
            {
                continue;
            }
            // Nothing after the start of the block reads what `reg` held.
            let live = live.get_or_insert_with(|| live_in(func, out));
            if live[block.index()].contains(reg) {
                continue;
            }
            for pred in preds.iter().filter(|p| !has(p)) {
                // An earlier move may have written the register.
                let used = |r: &PReg| {
                    let chosen = self.chosen.get(&block);
                    chosen.is_some_and(|c| c.iter().any(|c| c.0 == *r))
                };
                let from = self.ends.get(pred).and_then(|c| c.find(slot));
                let from = from.filter(|r| !used(r));
                let from = from.map_or(Allocation::stack(slot), Allocation::reg);
                let at = ProgPoint::before(func.block_insns(*pred).last());
                let to = Allocation::reg(reg);
                added.push((at, Edit::Move { from, to }));
            }
            self.chosen.entry(block).or_default().push((reg, slot));
        }
        out.edits.append(&mut added);
        // A stable sort: the new ones come after those at the same place.
        out.edits.sort_by_key(|e| e.0);
        !self.chosen.is_empty()
    }
}

/// Whether one of the `wanted` blocks is a later one that `block` alone leads to.
fn alone_leads_to<F: Function>(func: &F, block: regalloc2::Block, wanted: &[bool]) -> bool {
    let mut succs = func.block_succs(block).iter();
    !wanted.is_empty()
        && succs.any(|b| *b > block && wanted[b.index()] && func.block_preds(*b).len() == 1)
}

/// Whether a block ends in a jump that writes no register.
fn only_jumps<F: Function>(func: &F, block: regalloc2::Block) -> bool {
    let last = func.block_insns(block).last();
    func.block_succs(block).len() == 1
        && func.inst_clobbers(last) == PRegSet::empty()
        && func.inst_operands(last).is_empty()
}

/// The registers that are read after the start of each block before they are
/// written.
fn live_in<F: Function>(func: &F, out: &Output) -> Vec<PRegSet> {
    let blocks = func.num_blocks();
    let mut reads = Vec::with_capacity(blocks);
    let mut writes = Vec::with_capacity(blocks);
    let mut items = Vec::new();
    let mut next = 0;
    for block in 0..blocks {
        let (mut read, mut written) = (PRegSet::empty(), PRegSet::empty());
        block_items(func, out, block, &mut next, &mut items, |_| true, true);
        for item in &items {
            match *item {
                Item::Edit(e) => {
                    let Edit::Move { from, to } = &out.edits[e].1;
                    if let Some(r) = from.as_reg()
                        && !written.contains(r)
                    {
                        read.add(r);
                    }
                    if let Some(r) = to.as_reg() {
                        written.add(r);
                    }
                }
                Item::Inst(inst) => {
                    for kind in [OperandKind::Use, OperandKind::Def] {
                        for (_, op, a) in operands(func, out, inst) {
                            if let Some(r) = a
                                && op.kind() == kind
                            {
                                if kind == OperandKind::Def {
                                    written.add(r);
                                } else if !written.contains(r) {
                                    read.add(r);
                                }
                            }
                        }
                    }
                    written.union_from(func.inst_clobbers(inst));
                }
            }
        }
        reads.push(read);
        writes.push(written);
    }
    let mut live = reads.clone();
    loop {
        let mut changed = false;
        for block in (0..blocks).rev() {
            let mut now = reads[block];
            for succ in func.block_succs(regalloc2::Block::new(block)) {
                for r in live[succ.index()] {
                    if !writes[block].contains(r) {
                        now.add(r);
                    }
                }
            }
            if now != live[block] {
                live[block] = now;
                changed = true;
            }
        }
        if !changed {
            return live;
        }
    }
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
