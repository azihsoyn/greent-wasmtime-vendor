/*
 * Released under the terms of the Apache 2.0 license with LLVM
 * exception. See `LICENSE` for details.
 */

//! Lightweight CFG analyses.

use crate::alloc::vec::Vec;

use crate::ion::liveranges::{spill_weight_from_constraint, SpillWeight};
use crate::{
    postorder, Block, Function, Inst, OperandConstraint, ProgPoint, RegAllocError, VecExt,
};
use smallvec::{smallvec, SmallVec};

/// greent patch: how often a cold block is taken to run per run of the block
/// before it.
const COLD_SHARE: f32 = 0.001;

/// Whether spill weights use block shares; off with
/// `GREENT_CRANELIFT_REGALLOC_FREQ=0`.
#[cfg(feature = "std")]
fn shares_enabled() -> bool {
    extern crate std;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("GREENT_CRANELIFT_REGALLOC_FREQ").map_or(true, |v| v != "0")
    })
}

#[derive(Debug, Default)]
pub struct CFGInfoCtx {
    visited: Vec<bool>,
    backedge: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct CFGInfo {
    /// Postorder traversal of blocks.
    pub postorder: Vec<Block>,
    /// For each instruction, the block it belongs to.
    pub insn_block: Vec<Block>,
    /// For each block, the first instruction.
    pub block_entry: Vec<ProgPoint>,
    /// For each block, the last instruction.
    pub block_exit: Vec<ProgPoint>,
    /// For each block, what is the approximate loop depth?
    ///
    /// This measure is fully precise iff the input CFG is reducible
    /// and blocks are in RPO, so that loop backedges are precisely
    /// those whose block target indices are less than their source
    /// indices. Otherwise, it will be approximate, but should still
    /// be usable for heuristic purposes.
    pub approx_loop_depth: Vec<u32>,
    /// For each block, the factor its spill weights are scaled by (see
    /// `weigh_by_share`). Empty if they go by loop depth only.
    weight_scale: Vec<f32>,
    /// Whether each block is cold.
    pub cold: Vec<bool>,
    /// Is any block cold?
    pub any_cold: bool,
}

impl CFGInfo {
    pub fn new<F: Function>(f: &F) -> Result<Self, RegAllocError> {
        let mut ctx = CFGInfoCtx::default();
        let mut this = Self::default();
        this.init(f, &mut ctx)?;
        Ok(this)
    }

    pub fn init<F: Function>(&mut self, f: &F, ctx: &mut CFGInfoCtx) -> Result<(), RegAllocError> {
        let nb = f.num_blocks();

        postorder::calculate(
            nb,
            f.entry_block(),
            &mut ctx.visited,
            &mut self.postorder,
            |block| f.block_succs(block),
        )?;

        let insn_block = self.insn_block.repopulate(f.num_insts(), Block::invalid());
        let block_entry = self
            .block_entry
            .repopulate(nb, ProgPoint::before(Inst::invalid()));
        let block_exit = self
            .block_exit
            .repopulate(nb, ProgPoint::before(Inst::invalid()));
        let (backedge_in, backedge_out) = ctx.backedge.repopulate(nb * 2, 0).split_at_mut(nb);
        let cold = self.cold.repopulate(nb, false);
        let mut any_cold = false;

        for block in 0..f.num_blocks() {
            let block = Block::new(block);
            for inst in f.block_insns(block).iter() {
                insn_block[inst.index()] = block;
            }
            block_entry[block.index()] = ProgPoint::before(f.block_insns(block).first());
            block_exit[block.index()] = ProgPoint::after(f.block_insns(block).last());
            let block_is_cold = f.is_block_cold(block);
            cold[block.index()] = block_is_cold;
            any_cold |= block_is_cold;

            // Check critical edge condition: if there is more than
            // one predecessor, each must have only one successor
            // (this block).
            let preds = f.block_preds(block).len() + if block == f.entry_block() { 1 } else { 0 };
            if preds > 1 {
                for &pred in f.block_preds(block) {
                    let succs = f.block_succs(pred).len();
                    if succs > 1 {
                        return Err(RegAllocError::CritEdge(pred, block));
                    }
                }
            }

            // Check branch-arg condition: if any successors have more
            // than one predecessor (given above, there will only be
            // one such successor), then the last instruction of this
            // block (the branch) cannot have any args other than the
            // blockparams.
            let mut require_no_branch_args = false;
            for &succ in f.block_succs(block) {
                let preds = f.block_preds(succ).len() + if succ == f.entry_block() { 1 } else { 0 };
                if preds > 1 {
                    require_no_branch_args = true;
                    break;
                }
            }
            if require_no_branch_args {
                let last = f.block_insns(block).last();
                if !f.inst_operands(last).is_empty() {
                    return Err(RegAllocError::DisallowedBranchArg(last));
                }
            }

            for &succ in f.block_succs(block) {
                if succ.index() <= block.index() {
                    backedge_in[succ.index()] += 1;
                    backedge_out[block.index()] += 1;
                }
            }
        }

        self.any_cold = any_cold;

        let approx_loop_depth = self.approx_loop_depth.cleared();
        let mut backedge_stack: SmallVec<[u32; 4]> = smallvec![];
        let mut cur_depth = 0;
        for block in 0..nb {
            if backedge_in[block] > 0 {
                cur_depth += 1;
                backedge_stack.push(backedge_in[block]);
            }

            approx_loop_depth.push(cur_depth);

            while backedge_stack.len() > 0 && backedge_out[block] > 0 {
                backedge_out[block] -= 1;
                *backedge_stack.last_mut().unwrap() -= 1;
                if *backedge_stack.last().unwrap() == 0 {
                    cur_depth -= 1;
                    backedge_stack.pop();
                }
            }
        }

        self.weight_scale.clear();
        #[cfg(feature = "std")]
        if shares_enabled() {
            self.weigh_by_share(f);
        }

        Ok(())
    }

    /// Estimates each block's share of its loop's iterations (of the calls,
    /// outside of loops) in one pass in block order, splitting a block's share
    /// evenly over the successors that stay in the loop. An interpreter's
    /// handlers, all at one loop depth, then weigh less than its dispatch.
    ///
    /// Weights are scaled by the square root of the share: branches are not
    /// really even, and the full share lost more where the guess is wrong.
    #[cfg(feature = "std")]
    fn weigh_by_share<F: Function>(&mut self, f: &F) {
        let (cold, depth) = (&self.cold, &self.approx_loop_depth);
        let share = &mut self.weight_scale;
        share.resize(f.num_blocks(), 0.0);
        share[f.entry_block().index()] = 1.0;
        for block in 0..f.num_blocks() {
            share[block] = share[block].min(1.0);
            let succs = f.block_succs(Block::new(block));
            let stays = |s: usize| !cold[s] && depth[s] >= depth[block];
            let staying = succs.iter().filter(|s| stays(s.index())).count();
            for succ in succs.iter().map(|s| s.index()).filter(|&s| s > block) {
                let part = if cold[succ] {
                    COLD_SHARE
                } else if stays(succ) {
                    1.0 / staying as f32
                } else {
                    // Leaving the loop happens once however often it runs.
                    1.0
                };
                share[succ] += share[block] * part;
            }
        }
        for (share, &cold) in share.iter_mut().zip(cold) {
            // Cold blocks already weigh as if outside of every loop.
            *share = if cold { 1.0 } else { share.sqrt() };
        }
    }

    /// The spill weight of a use or def with `constraint` in `block`.
    pub fn spill_weight(
        &self,
        constraint: OperandConstraint,
        block: Block,
        is_def: bool,
    ) -> SpillWeight {
        let depth = self.spill_weight_loop_depth(block) as usize;
        let weight = spill_weight_from_constraint(constraint, depth, is_def);
        match self.weight_scale.get(block.index()) {
            // Not 0, which is the weight of a bundle without uses.
            Some(scale) => SpillWeight::from_f32((weight.to_f32() * scale).max(1.0)),
            None => weight,
        }
    }

    /// The loop depth to use when weighing spill costs in `block`.
    ///
    /// Cold blocks are weighted as if they were outside of every loop, so that
    /// their uses don't make hot code pay to keep values in registers.
    fn spill_weight_loop_depth(&self, block: Block) -> u32 {
        if self.cold[block.index()] {
            0
        } else {
            self.approx_loop_depth[block.index()]
        }
    }
}
