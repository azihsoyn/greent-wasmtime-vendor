//! greent patch: which registers hold the same value as a spill slot.
//!
//! Used while a block is emitted, after register allocation: an instruction
//! that would read a spill slot can read such a register instead, without
//! waiting for the store to the slot, and a reload can be a copy.

use regalloc2::{PReg, PRegSet, RegClass, SpillSlot};
use smallvec::SmallVec;

/// The integer registers known to hold the value of a spill slot.
#[derive(Clone, Default)]
pub struct SlotCopies {
    copies: SmallVec<[(PReg, SpillSlot); 16]>,
}

impl SlotCopies {
    /// Forgets everything, at the start of a block.
    pub fn clear(&mut self) {
        self.copies.clear();
    }

    /// A register holding the same value as `slot`.
    pub fn find(&self, slot: SpillSlot) -> Option<PReg> {
        self.copies.iter().rev().find(|c| c.1 == slot).map(|c| c.0)
    }

    /// Whether `reg` holds the same value as `slot`.
    pub fn holds(&self, reg: PReg, slot: SpillSlot) -> bool {
        self.copies.contains(&(reg, slot))
    }

    /// `reg` was written.
    pub fn kill_reg(&mut self, reg: PReg) {
        self.copies.retain(|c| c.0 != reg);
    }

    /// The registers in `regs` were written.
    pub fn kill_regs(&mut self, regs: PRegSet) {
        self.copies.retain(|c| !regs.contains(c.0));
    }

    /// The `size` slots starting at `slot` were written.
    pub fn kill_slot(&mut self, slot: SpillSlot, size: usize) {
        let written = slot.index()..slot.index() + size;
        self.copies.retain(|c| !written.contains(&c.1.index()));
    }

    /// `from` was stored to `slot`, which has `size` slots.
    pub fn spill(&mut self, from: PReg, slot: SpillSlot, size: usize) {
        self.kill_slot(slot, size);
        if from.class() == RegClass::Int {
            self.copies.push((from, slot));
        }
    }

    /// `slot` was loaded into `to`.
    pub fn reload(&mut self, to: PReg, slot: SpillSlot) {
        self.kill_reg(to);
        if to.class() == RegClass::Int {
            self.copies.push((to, slot));
        }
    }

    /// `from` was copied to `to`.
    pub fn copy(&mut self, from: PReg, to: PReg) {
        if from == to {
            return;
        }
        self.kill_reg(to);
        for i in 0..self.copies.len() {
            let (reg, slot) = self.copies[i];
            if reg == from {
                self.copies.push((to, slot));
            }
        }
    }

    /// Whether no register is known to hold the value of a slot.
    pub fn is_empty(&self) -> bool {
        self.copies.is_empty()
    }
}

/// Whether a reload is a copy when a register still holds the value.
#[cfg(feature = "std")]
pub fn reload_copy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_RELOAD_COPY").is_none_or(|v| v != "0"))
}

/// Whether a reload is a copy when a register still holds the value.
#[cfg(not(feature = "std"))]
pub fn reload_copy_enabled() -> bool {
    true
}

/// Whether what the registers hold is still known in a block that only one other
/// block leads to.
#[cfg(feature = "std")]
pub fn reload_across_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_RELOAD_ACROSS").is_none_or(|v| v != "0"))
}

/// Whether what the registers hold is still known in a block that only one other
/// block leads to.
#[cfg(not(feature = "std"))]
pub fn reload_across_enabled() -> bool {
    true
}

/// Whether nearly all ways into a block having a value in a register is made all.
#[cfg(feature = "std")]
pub fn reload_merge_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_RELOAD_MERGE").is_none_or(|v| v != "0"))
}

/// Whether nearly all ways into a block having a value in a register is made all.
#[cfg(not(feature = "std"))]
pub fn reload_merge_enabled() -> bool {
    true
}

/// Whether a spill also copies the value to a register for a reload that
/// follows soon.
#[cfg(feature = "std")]
pub fn early_reload_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_EARLY_RELOAD").is_none_or(|v| v != "0"))
}

/// Whether a spill also copies the value to a register for a reload that
/// follows soon.
#[cfg(not(feature = "std"))]
pub fn early_reload_enabled() -> bool {
    true
}

/// Whether two spills to adjacent slots become one instruction.
#[cfg(feature = "std")]
pub fn pair_spills_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_PAIR_SPILLS").is_none_or(|v| v != "0"))
}

/// Whether two spills to adjacent slots become one instruction.
#[cfg(not(feature = "std"))]
pub fn pair_spills_enabled() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(n: usize) -> PReg {
        PReg::new(n, RegClass::Int)
    }

    fn slot(n: usize) -> SpillSlot {
        SpillSlot::new(n)
    }

    #[test]
    fn finds_a_spilled_and_a_reloaded_register() {
        let mut c = SlotCopies::default();
        assert_eq!(c.find(slot(0)), None);
        c.spill(int(1), slot(0), 1);
        assert_eq!(c.find(slot(0)), Some(int(1)));
        c.reload(int(2), slot(0));
        c.kill_reg(int(1));
        assert_eq!(c.find(slot(0)), Some(int(2)));
        c.clear();
        assert_eq!(c.find(slot(0)), None);
    }

    #[test]
    fn forgets_a_written_register() {
        let mut c = SlotCopies::default();
        c.spill(int(1), slot(0), 1);
        c.kill_reg(int(1));
        assert_eq!(c.find(slot(0)), None);

        c.spill(int(1), slot(0), 1);
        c.kill_regs(PRegSet::empty().with(int(1)));
        assert_eq!(c.find(slot(0)), None);

        c.spill(int(1), slot(0), 1);
        c.reload(int(1), slot(1));
        assert_eq!(c.find(slot(0)), None);
        assert_eq!(c.find(slot(1)), Some(int(1)));
    }

    #[test]
    fn forgets_a_written_slot() {
        let mut c = SlotCopies::default();
        c.spill(int(1), slot(1), 1);
        c.spill(int(2), slot(1), 1);
        c.kill_reg(int(2));
        assert_eq!(c.find(slot(1)), None);

        // A vector takes two slots, and is not tracked itself.
        c.spill(int(1), slot(1), 1);
        c.spill(PReg::new(0, RegClass::Float), slot(0), 2);
        assert_eq!(c.find(slot(0)), None);
        assert_eq!(c.find(slot(1)), None);

        c.spill(int(1), slot(1), 1);
        c.kill_slot(slot(0), 2);
        assert_eq!(c.find(slot(1)), None);
    }

    #[test]
    fn follows_copies() {
        let mut c = SlotCopies::default();
        c.spill(int(1), slot(0), 1);
        c.copy(int(1), int(2));
        c.copy(int(2), int(2));
        c.kill_reg(int(1));
        assert_eq!(c.find(slot(0)), Some(int(2)));
        c.copy(int(3), int(2));
        assert_eq!(c.find(slot(0)), None);
    }
}
