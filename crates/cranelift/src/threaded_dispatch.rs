//! greent patch: experimental "threaded dispatch" for interpreter loops.
//!
//! An interpreter compiled to wasm dispatches through one `br_table` in a
//! small block that every handler jumps back to. This pass copies that
//! dispatch block into each predecessor ending in `jump`, so every handler
//! gets its own indirect branch (what computed goto does natively), then
//! repairs SSA for values of the dispatch block used elsewhere.
//!
//! Enabled by `GREENT_CRANELIFT_THREADED=1`; off by default.

use cranelift_codegen::flowgraph::ControlFlowGraph;
use cranelift_codegen::ir::{
    self, Block, BlockArg, Function, Inst, InstructionData, JumpTableData, Opcode, Type, Value,
};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// A `br_table` needs at least this many targets to be treated as a dispatch.
const MIN_TARGETS: usize = 32;
/// The dispatch block may hold at most this many non-terminator instructions.
const MAX_DISPATCH_INSTS: usize = 16;
/// Copy only when this many predecessors end in `jump` to the dispatch block.
const MIN_JUMP_PREDS: usize = 4;

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_THREADED").is_some_and(|v| v == "1"))
}

pub fn debug() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("GREENT_CRANELIFT_THREADED_DEBUG").is_some_and(|v| v == "1")
    })
}

/// Returns the number of dispatch copies made.
pub fn run(func: &mut Function, symbol: &str) -> usize {
    // The repair appends arguments to every edge kind; exception edges are
    // not handled, so leave functions with `try_call` alone.
    for block in func.layout.blocks() {
        if let Some(term) = func.layout.last_inst(block) {
            if matches!(
                func.dfg.insts[term].opcode(),
                Opcode::TryCall | Opcode::TryCallIndirect
            ) {
                return 0;
            }
        }
    }
    let dispatches: Vec<Block> = func
        .layout
        .blocks()
        .filter(|&b| is_dispatch(func, b))
        .collect();
    if dispatches.is_empty() {
        return 0;
    }
    func.dfg.resolve_all_aliases();
    unshare_jump_tables(func);

    let mut copies = 0;
    let mut cfg = ControlFlowGraph::new();
    for b in dispatches {
        cfg.compute(func);
        let preds: Vec<(Block, Inst)> = cfg
            .pred_iter(b)
            .filter(|p| p.block != b && func.dfg.insts[p.inst].opcode() == Opcode::Jump)
            .map(|p| (p.block, p.inst))
            .collect();
        if preds.len() < MIN_JUMP_PREDS {
            continue;
        }
        let (defined, clone_defs) = copy_dispatch(func, b, &preds);
        cfg.compute(func);
        let phis = repair_ssa(func, &cfg, b, &defined, &clone_defs);
        copies += preds.len();
        if debug() {
            eprintln!(
                "threaded-dispatch: {symbol}: {b}: {} insts, {} params, {} jump preds, {} defined values, {} phis",
                func.layout.block_insts(b).count() - 1,
                func.dfg.block_params(b).len(),
                preds.len(),
                defined.len(),
                phis,
            );
        }
    }
    copies
}

fn is_dispatch(func: &Function, b: Block) -> bool {
    let Some(term) = func.layout.last_inst(b) else {
        return false;
    };
    let InstructionData::BranchTable { table, .. } = func.dfg.insts[term] else {
        return false;
    };
    if func.dfg.jump_tables[table].all_branches().len() < MIN_TARGETS + 1 {
        return false;
    }
    let mut n = 0;
    for inst in func.layout.block_insts(b) {
        if inst == term {
            break;
        }
        n += 1;
        if n > MAX_DISPATCH_INSTS {
            return false;
        }
        let op = func.dfg.insts[inst].opcode();
        if op.is_call()
            || op.is_branch()
            || op.is_terminator()
            || op.can_store()
            || op.other_side_effects()
            || (op.can_trap() && !op.can_load())
        {
            return false;
        }
    }
    true
}

/// Gives every `br_table` its own jump table, so that appending edge
/// arguments for one branch does not change another.
fn unshare_jump_tables(func: &mut Function) {
    let mut seen = HashSet::new();
    let blocks: Vec<Block> = func.layout.blocks().collect();
    for block in blocks {
        let Some(term) = func.layout.last_inst(block) else {
            continue;
        };
        if let InstructionData::BranchTable { table, .. } = func.dfg.insts[term] {
            if !seen.insert(table) {
                let copy = copy_jump_table(func, table, |v| v);
                if let InstructionData::BranchTable { table, .. } = &mut func.dfg.insts[term] {
                    *table = copy;
                }
            }
        }
    }
}

fn copy_jump_table(
    func: &mut Function,
    table: ir::JumpTable,
    mut map: impl FnMut(Value) -> Value,
) -> ir::JumpTable {
    let dfg = &mut func.dfg;
    let old: Vec<ir::BlockCall> = dfg.jump_tables[table].all_branches().to_vec();
    let mut new = Vec::with_capacity(old.len());
    for bc in old {
        let mut bc = bc.deep_clone(&mut dfg.value_lists);
        bc.update_args(&mut dfg.value_lists, |a| match a {
            BlockArg::Value(v) => BlockArg::Value(map(v)),
            other => other,
        });
        new.push(bc);
    }
    // `all_branches` puts the default first.
    dfg.jump_tables
        .push(JumpTableData::new(new[0], &new[1..]))
}

/// Replaces each predecessor's `jump b(args)` with a copy of `b`. Returns the
/// values defined in `b` and, for each predecessor, the copies of them.
fn copy_dispatch(
    func: &mut Function,
    b: Block,
    preds: &[(Block, Inst)],
) -> (Vec<Value>, Vec<(Block, Vec<Value>)>) {
    let term = func.layout.last_inst(b).unwrap();
    let body: Vec<Inst> = func
        .layout
        .block_insts(b)
        .take_while(|&i| i != term)
        .collect();
    let params: Vec<Value> = func.dfg.block_params(b).to_vec();
    let mut defined = params.clone();
    for &inst in &body {
        defined.extend_from_slice(func.dfg.inst_results(inst));
    }
    let InstructionData::BranchTable { arg: index, table, .. } = func.dfg.insts[term] else {
        unreachable!()
    };

    let mut clone_defs = Vec::with_capacity(preds.len());
    for &(p, jump) in preds {
        let args: Vec<Value> = func.dfg.insts[jump].branch_destination(
            &func.dfg.jump_tables,
            &func.dfg.exception_tables,
        )[0]
        .args(&func.dfg.value_lists)
        .map(|a| a.as_value().unwrap())
        .collect();
        let mut map: HashMap<Value, Value> = params.iter().copied().zip(args).collect();
        for &inst in &body {
            let new = func.dfg.clone_inst(inst);
            func.dfg.map_inst_values(new, |v| *map.get(&v).unwrap_or(&v));
            for (&old, &new) in func
                .dfg
                .inst_results(inst)
                .iter()
                .zip(func.dfg.inst_results(new))
            {
                map.insert(old, new);
            }
            func.layout.insert_inst(new, jump);
            func.srclocs[new] = func.srclocs[inst];
        }
        let lookup = |v: Value| *map.get(&v).unwrap_or(&v);
        let jt = copy_jump_table(func, table, lookup);
        func.dfg.insts[jump] = InstructionData::BranchTable {
            opcode: Opcode::BrTable,
            arg: lookup(index),
            table: jt,
        };
        func.srclocs[jump] = func.srclocs[term];
        clone_defs.push((p, defined.iter().map(|&v| lookup(v)).collect()));
    }
    (defined, clone_defs)
}


/// Where a variable (a value of the dispatch block) is defined in a block.
#[derive(Clone, Copy)]
enum Def {
    Value(Value),
    /// A copy whose jump passed another dispatch value through: the
    /// definition is that variable's value on entry to the block.
    EntryOf(usize),
}

/// Rewrites uses of `b`'s values outside `b` to the reaching definition
/// (`b` or one of its copies), adding block parameters where they merge.
/// Returns the number of block parameters added.
fn repair_ssa(
    func: &mut Function,
    cfg: &ControlFlowGraph,
    b: Block,
    defined: &[Value],
    clone_defs: &[(Block, Vec<Value>)],
) -> usize {
    let index: HashMap<Value, usize> = defined.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let vars = defined
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut defs = HashMap::with_capacity(clone_defs.len() + 1);
            defs.insert(b, Def::Value(v));
            for (p, vals) in clone_defs {
                let d = match index.get(&vals[i]) {
                    Some(&k) => Def::EntryOf(k),
                    None => Def::Value(vals[i]),
                };
                defs.insert(*p, d);
            }
            Var {
                defs,
                memo: HashMap::new(),
                ty: func.dfg.value_type(v),
                orig: v,
            }
        })
        .collect();
    let mut r = Repair {
        vars,
        pending: Vec::new(),
        created: Vec::new(),
        incoming: HashMap::new(),
    };

    let mut uses: Vec<(Block, Inst)> = Vec::new();
    for block in func.layout.blocks() {
        if block == b {
            continue;
        }
        for inst in func.layout.block_insts(block) {
            if func.dfg.inst_values(inst).any(|v| index.contains_key(&v)) {
                uses.push((block, inst));
            }
        }
    }
    for (block, inst) in uses {
        let used: Vec<Value> = func
            .dfg
            .inst_values(inst)
            .filter(|v| index.contains_key(v))
            .collect();
        let mut repl: HashMap<Value, Value> = HashMap::new();
        for v in used {
            if !repl.contains_key(&v) {
                let val = r.value_at_entry(func, cfg, index[&v], block);
                repl.insert(v, val);
            }
        }
        r.finish(func, cfg);
        func.dfg
            .map_inst_values(inst, |v| *repl.get(&v).unwrap_or(&v));
    }
    r.append_args(func);
    r.created.len()
}

struct Var {
    defs: HashMap<Block, Def>,
    memo: HashMap<Block, Value>,
    ty: Type,
    orig: Value,
}

struct Repair {
    vars: Vec<Var>,
    pending: Vec<(usize, Block, Value)>,
    created: Vec<(Block, Value)>,
    incoming: HashMap<Value, Vec<(Inst, Value)>>,
}

impl Repair {
    fn value_at_end(
        &mut self,
        func: &mut Function,
        cfg: &ControlFlowGraph,
        var: usize,
        b: Block,
    ) -> Value {
        match self.vars[var].defs.get(&b) {
            Some(&d) => self.resolve(func, cfg, d, b),
            None => self.value_at_entry(func, cfg, var, b),
        }
    }

    fn resolve(&mut self, func: &mut Function, cfg: &ControlFlowGraph, d: Def, b: Block) -> Value {
        match d {
            Def::Value(v) => v,
            Def::EntryOf(k) => self.value_at_entry(func, cfg, k, b),
        }
    }

    fn value_at_entry(
        &mut self,
        func: &mut Function,
        cfg: &ControlFlowGraph,
        var: usize,
        x: Block,
    ) -> Value {
        let mut path = Vec::new();
        let mut on_path = HashSet::new();
        let mut cur = x;
        let v = loop {
            let state = &mut self.vars[var];
            if let Some(&v) = state.memo.get(&cur) {
                break v;
            }
            if !on_path.insert(cur) {
                // A single-predecessor cycle is unreachable.
                break state.orig;
            }
            let mut preds = cfg.pred_iter(cur);
            match (preds.next(), preds.next()) {
                (None, _) => break state.orig,
                (Some(p), None) => {
                    path.push(cur);
                    if let Some(&d) = state.defs.get(&p.block) {
                        break self.resolve(func, cfg, d, p.block);
                    }
                    cur = p.block;
                }
                _ => {
                    let phi = func.dfg.append_block_param(cur, state.ty);
                    state.memo.insert(cur, phi);
                    self.created.push((cur, phi));
                    self.pending.push((var, cur, phi));
                    break phi;
                }
            }
        };
        let state = &mut self.vars[var];
        for p in path {
            state.memo.insert(p, v);
        }
        v
    }

    /// Computes the incoming values of every block parameter created.
    fn finish(&mut self, func: &mut Function, cfg: &ControlFlowGraph) {
        while let Some((var, x, phi)) = self.pending.pop() {
            let mut incoming = Vec::new();
            for p in cfg.pred_iter(x).collect::<Vec<_>>() {
                incoming.push((p.inst, self.value_at_end(func, cfg, var, p.block)));
            }
            self.incoming.insert(phi, incoming);
        }
    }

    /// Appends the edge arguments, per block in parameter order.
    fn append_args(&self, func: &mut Function) {
        for &(x, phi) in &self.created {
            for &(inst, val) in &self.incoming[&phi] {
                let dfg = &mut func.dfg;
                for bc in dfg.insts[inst]
                    .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
                {
                    if bc.block(&dfg.value_lists) == x {
                        bc.append_argument(val, &mut dfg.value_lists);
                    }
                }
            }
        }
    }
}
