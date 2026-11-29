//! Optimization driver using ISLE rewrite rules on an egraph.

mod div_const;

use crate::egraph::{NewOrExistingInst, OptimizeCtx, inst_ctrl_type};
pub use crate::ir::condcodes::{FloatCC, IntCC};
use crate::ir::dfg::ValueDef;
pub use crate::ir::immediates::{Ieee16, Ieee32, Ieee64, Ieee128, Imm64, Offset32, Uimm8, V128Imm};
use crate::ir::instructions::InstructionFormat;
pub use crate::ir::types::*;
pub use crate::ir::{
    AtomicRmwOp, Block, BlockCall, Constant, DynamicStackSlot, FuncRef, GlobalValue, Immediate,
    InstructionData, JumpTable, MemFlagsData, Opcode, StackSlot, TrapCode, Type, Value,
};
use crate::isle_common_prelude_methods;
use crate::machinst::isle::*;
use crate::trace;
use core::marker::PhantomData;
use cranelift_entity::packed_option::ReservedValue;
use smallvec::{SmallVec, smallvec};

pub type Unit = ();
pub type ValueArray2 = [Value; 2];
pub type ValueArray3 = [Value; 3];

const MAX_ISLE_RETURNS: usize = 8;

pub type ConstructorVec<T> = SmallVec<[T; MAX_ISLE_RETURNS]>;

type TypeAndInstructionData = (Type, InstructionData);

impl<T: smallvec::Array> generated_code::Length for SmallVec<T> {
    #[inline]
    fn len(&self) -> usize {
        SmallVec::len(self)
    }
}

pub(crate) mod generated_code;
use generated_code::{ContextIter, IntoContextIter};

pub(crate) struct IsleContext<'a, 'b, 'c> {
    pub(crate) ctx: &'a mut OptimizeCtx<'b, 'c>,
}

impl IsleContext<'_, '_, '_> {
    #[allow(dead_code, reason = "dead code, only on nightly rust at this time")]
    pub(crate) fn dfg(&self) -> &crate::ir::DataFlowGraph {
        &self.ctx.func.dfg
    }
}

pub(crate) struct InstDataEtorIter<'a, 'b, 'c> {
    stack: SmallVec<[Value; 8]>,
    _phantom1: PhantomData<&'a ()>,
    _phantom2: PhantomData<&'b ()>,
    _phantom3: PhantomData<&'c ()>,
}

impl Default for InstDataEtorIter<'_, '_, '_> {
    fn default() -> Self {
        InstDataEtorIter {
            stack: SmallVec::default(),
            _phantom1: PhantomData,
            _phantom2: PhantomData,
            _phantom3: PhantomData,
        }
    }
}

impl<'a, 'b, 'c> InstDataEtorIter<'a, 'b, 'c> {
    fn new(root: Value) -> Self {
        debug_assert_ne!(root, Value::reserved_value());
        trace!("new iter from root {root}");
        Self {
            stack: smallvec![root],
            _phantom1: PhantomData,
            _phantom2: PhantomData,
            _phantom3: PhantomData,
        }
    }
}

impl<'a, 'b, 'c> ContextIter for InstDataEtorIter<'a, 'b, 'c>
where
    'b: 'a,
    'c: 'b,
{
    type Context = IsleContext<'a, 'b, 'c>;
    type Output = (Type, InstructionData);

    fn next(&mut self, ctx: &mut IsleContext<'a, 'b, 'c>) -> Option<Self::Output> {
        while let Some(value) = self.stack.pop() {
            debug_assert!(ctx.ctx.func.dfg.value_is_real(value));
            trace!("iter: value {:?}", value);
            match ctx.ctx.func.dfg.value_def(value) {
                ValueDef::Union(x, y) => {
                    debug_assert_ne!(x, Value::reserved_value());
                    debug_assert_ne!(y, Value::reserved_value());
                    trace!(" -> {}, {}", x, y);
                    self.stack.push(x);
                    self.stack.push(y);
                    continue;
                }
                ValueDef::Result(inst, _) if ctx.ctx.func.dfg.inst_results(inst).len() == 1 => {
                    // Charge one unit of fuel per yielded match. When
                    // fuel is exhausted, terminate iteration early:
                    // returning no matches is always semantically valid
                    // (we just skip would-be rewrites) and bounds work
                    // per top-level ISLE invocation.
                    if ctx.ctx.extractor_fuel == 0 {
                        ctx.ctx.stats.rewrite_fuel_exhausted += 1;
                        trace!(" -> rewrite fuel exhausted");
                        return None;
                    }
                    ctx.ctx.extractor_fuel -= 1;
                    // The type we yield is the instruction's controlling
                    // type, matching what `make_inst` takes when a rule
                    // constructs an instruction. For most opcodes this is
                    // the result type, but e.g. `icmp`'s controlling type
                    // is the operand type while its result is `i8`.
                    let ty = inst_ctrl_type(&ctx.ctx.func.dfg, inst);
                    trace!(" -> controlling type {}", ty);
                    return Some((ty, ctx.ctx.func.dfg.insts[inst]));
                }
                _ => {}
            }
        }
        None
    }
}

impl<'a, 'b, 'c> IntoContextIter for InstDataEtorIter<'a, 'b, 'c>
where
    'b: 'a,
    'c: 'b,
{
    type Context = IsleContext<'a, 'b, 'c>;
    type Output = (Type, InstructionData);
    type IntoIter = Self;

    fn into_context_iter(self) -> Self {
        self
    }
}

#[derive(Default)]
pub(crate) struct MaybeUnaryEtorIter<'a, 'b, 'c> {
    opcode: Option<Opcode>,
    inner: InstDataEtorIter<'a, 'b, 'c>,
    fallback: Option<Value>,
}

impl MaybeUnaryEtorIter<'_, '_, '_> {
    fn new(opcode: Opcode, value: Value) -> Self {
        debug_assert_eq!(opcode.format(), InstructionFormat::Unary);
        Self {
            opcode: Some(opcode),
            inner: InstDataEtorIter::new(value),
            fallback: Some(value),
        }
    }
}

impl<'a, 'b, 'c> ContextIter for MaybeUnaryEtorIter<'a, 'b, 'c>
where
    'b: 'a,
    'c: 'b,
{
    type Context = IsleContext<'a, 'b, 'c>;
    type Output = (Type, Value);

    fn next(&mut self, ctx: &mut IsleContext<'a, 'b, 'c>) -> Option<Self::Output> {
        debug_assert_ne!(self.opcode, None);
        while let Some((ty, inst_def)) = self.inner.next(ctx) {
            let InstructionData::Unary { opcode, arg } = inst_def else {
                continue;
            };
            if Some(opcode) == self.opcode {
                self.fallback = None;
                return Some((ty, arg));
            }
        }

        self.fallback.take().map(|value| {
            let ty = generated_code::Context::value_type(ctx, value);
            (ty, value)
        })
    }
}

impl<'a, 'b, 'c> IntoContextIter for MaybeUnaryEtorIter<'a, 'b, 'c>
where
    'b: 'a,
    'c: 'b,
{
    type Context = IsleContext<'a, 'b, 'c>;
    type Output = (Type, Value);
    type IntoIter = Self;

    fn into_context_iter(self) -> Self {
        self
    }
}

impl<'a, 'b, 'c> generated_code::Context for IsleContext<'a, 'b, 'c> {
    isle_common_prelude_methods!();

    fn zero_constant(&mut self, ty: Type) -> Constant {
        let data = vec![0; ty.bytes() as usize];
        self.ctx.func.dfg.constants.insert(data.into())
    }

    fn f16_zero(&mut self) -> Ieee16 {
        Ieee16::with_bits(0)
    }

    fn ty_vector(&mut self, ty: Type) -> Option<Type> {
        ty.is_vector().then_some(ty)
    }

    type inst_data_value_etor_returns = InstDataEtorIter<'a, 'b, 'c>;

    fn inst_data_value_etor(&mut self, eclass: Value, returns: &mut InstDataEtorIter<'a, 'b, 'c>) {
        *returns = InstDataEtorIter::new(eclass);
    }

    type inst_data_value_tupled_etor_returns = InstDataEtorIter<'a, 'b, 'c>;

    fn inst_data_value_tupled_etor(
        &mut self,
        eclass: Value,
        returns: &mut InstDataEtorIter<'a, 'b, 'c>,
    ) {
        // Literally identical to `inst_data_value_etor`, just a different nominal type in ISLE
        self.inst_data_value_etor(eclass, returns);
    }

    fn make_inst_ctor(&mut self, ty: Type, op: &InstructionData) -> Value {
        trace!("make_inst_ctor: creating {:?}", op);
        let value = self.ctx.insert_pure_enode(NewOrExistingInst::New(*op, ty));
        trace!("make_inst_ctor: {:?} -> {}", op, value);
        value
    }

    fn make_skeleton_inst_ctor(&mut self, data: &InstructionData) -> Inst {
        let inst = self.ctx.func.dfg.make_inst(*data);
        self.ctx
            .func
            .dfg
            .make_inst_results(inst, Default::default());
        inst
    }

    fn inst_data_etor(&mut self, inst: Inst) -> Option<InstructionData> {
        Some(self.ctx.func.dfg.insts[inst])
    }

    fn value_array_2_ctor(&mut self, arg0: Value, arg1: Value) -> ValueArray2 {
        [arg0, arg1]
    }

    fn value_array_3_ctor(&mut self, arg0: Value, arg1: Value, arg2: Value) -> ValueArray3 {
        [arg0, arg1, arg2]
    }

    #[inline]
    fn value_type(&mut self, val: Value) -> Type {
        self.ctx.func.dfg.value_type(val)
    }

    fn resolve_jump_table_entry(&mut self, table: JumpTable, index: u64) -> BlockCall {
        let jt_data = &self.ctx.func.dfg.jump_tables[table];
        let entries = jt_data.as_slice();
        if let Ok(index) = usize::try_from(index)
            && index < entries.len()
        {
            entries[index]
        } else {
            jt_data.default_block()
        }
    }

    fn block_call_block(&mut self, block_call: BlockCall) -> Block {
        block_call.block(&self.ctx.func.dfg.value_lists)
    }

    fn colocated_func_ref(&mut self, func_ref: FuncRef) -> Option<FuncRef> {
        if self.ctx.func.dfg.ext_funcs[func_ref].colocated {
            Some(func_ref)
        } else {
            None
        }
    }

    fn just_trap_block(&mut self, block: &Block) -> Option<TrapCode> {
        self.ctx
            .branch_to_trap_analysis
            .analyze_block(self.ctx.func, *block)
    }

    fn iconst_sextend_etor(
        &mut self,
        (ty, inst_data): (Type, InstructionData),
    ) -> Option<(Type, i64)> {
        if let InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } = inst_data
        {
            Some((ty, self.i64_sextend_imm64(ty, imm)))
        } else {
            None
        }
    }

    fn all_zero_etor(&mut self, (ty, inst_data): (Type, InstructionData)) -> Option<Type> {
        let is_all_zero = match inst_data {
            InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                imm,
            } => imm.bits() == 0,
            InstructionData::UnaryIeee16 {
                opcode: Opcode::F16const,
                imm,
            } => imm.bits() == 0,
            InstructionData::UnaryIeee32 {
                opcode: Opcode::F32const,
                imm,
            } => imm.bits() == 0,
            InstructionData::UnaryIeee64 {
                opcode: Opcode::F64const,
                imm,
            } => imm.bits() == 0,
            InstructionData::UnaryConst {
                opcode: Opcode::F128const | Opcode::Vconst,
                constant_handle,
            } => {
                let constant = self.ctx.func.dfg.constants.get(constant_handle);
                constant.len() == ty.bytes() as usize && constant.iter().all(|&byte| byte == 0)
            }
            _ => false,
        };

        is_all_zero.then_some(ty)
    }

    fn remat(&mut self, value: Value) -> Value {
        trace!("remat: {}", value);
        self.ctx.remat_values.insert(value);
        self.ctx.stats.remat += 1;
        value
    }

    fn subsume(&mut self, value: Value) -> Value {
        trace!("subsume: {}", value);
        self.ctx.subsume_values.insert(value);
        self.ctx.stats.subsume += 1;
        value
    }

    fn splat64(&mut self, val: u64) -> Constant {
        let val = u128::from(val);
        let val = val | (val << 64);
        let imm = V128Imm(val.to_le_bytes());
        self.ctx.func.dfg.constants.insert(imm.into())
    }

    fn scalar_to_vector_const64(&mut self, val: u64) -> Constant {
        let imm = V128Imm(u128::from(val).to_le_bytes());
        self.ctx.func.dfg.constants.insert(imm.into())
    }

    type sextend_maybe_etor_returns = MaybeUnaryEtorIter<'a, 'b, 'c>;
    fn sextend_maybe_etor(&mut self, value: Value, returns: &mut Self::sextend_maybe_etor_returns) {
        *returns = MaybeUnaryEtorIter::new(Opcode::Sextend, value);
    }

    type uextend_maybe_etor_returns = MaybeUnaryEtorIter<'a, 'b, 'c>;
    fn uextend_maybe_etor(&mut self, value: Value, returns: &mut Self::uextend_maybe_etor_returns) {
        *returns = MaybeUnaryEtorIter::new(Opcode::Uextend, value);
    }

    // NB: Cranelift's defined semantics for `fcvt_from_{s,u}int` match Rust's
    // own semantics for converting an integer to a float, so these are all
    // implemented with `as` conversions in Rust.
    fn f32_from_uint(&mut self, n: u64) -> Ieee32 {
        Ieee32::with_float(n as f32)
    }

    fn f64_from_uint(&mut self, n: u64) -> Ieee64 {
        Ieee64::with_float(n as f64)
    }

    fn f32_from_sint(&mut self, n: i64) -> Ieee32 {
        Ieee32::with_float(n as f32)
    }

    fn f64_from_sint(&mut self, n: i64) -> Ieee64 {
        Ieee64::with_float(n as f64)
    }

    fn u64_bswap16(&mut self, n: u64) -> u64 {
        (n as u16).swap_bytes() as u64
    }

    fn u64_bswap32(&mut self, n: u64) -> u64 {
        (n as u32).swap_bytes() as u64
    }

    fn u64_bswap64(&mut self, n: u64) -> u64 {
        n.swap_bytes()
    }

    fn ieee128_constant_extractor(&mut self, n: Constant) -> Option<Ieee128> {
        self.ctx.func.dfg.constants.get(n).try_into().ok()
    }

    fn ieee128_constant(&mut self, n: Ieee128) -> Constant {
        self.ctx.func.dfg.constants.insert(n.into())
    }

    fn div_const_magic_u32(&mut self, d: u32) -> generated_code::DivConstMagicU32 {
        let div_const::MU32 {
            mul_by,
            do_add,
            shift_by,
        } = div_const::magic_u32(d);
        generated_code::DivConstMagicU32::U32 {
            mul_by,
            do_add,
            shift_by: shift_by.try_into().unwrap(),
        }
    }

    fn div_const_magic_u64(&mut self, d: u64) -> generated_code::DivConstMagicU64 {
        let div_const::MU64 {
            mul_by,
            do_add,
            shift_by,
        } = div_const::magic_u64(d);
        generated_code::DivConstMagicU64::U64 {
            mul_by,
            do_add,
            shift_by: shift_by.try_into().unwrap(),
        }
    }

    fn div_const_magic_s32(&mut self, d: i32) -> generated_code::DivConstMagicS32 {
        let div_const::MS32 { mul_by, shift_by } = div_const::magic_s32(d);
        generated_code::DivConstMagicS32::S32 {
            mul_by,
            shift_by: shift_by.try_into().unwrap(),
        }
    }

    fn split_and_not(&mut self) -> bool {
        !and_not_enabled()
    }

    fn invert_fcmp(&mut self) -> bool {
        fcmp_not_enabled()
    }

    fn remat_cmp(&mut self) -> bool {
        remat_cmp_enabled()
    }

    fn sum_fits_u32(&mut self, x: Value, c: u64) -> bool {
        // As part of an address, `c` is a signed 32-bit number.
        self.ctx.wide_sums
            && wide_sum()
            && c <= i32::MAX as u64
            && max_value(&self.ctx.func.dfg, x, 4)
                .is_some_and(|m| m + c <= u64::from(u32::MAX))
    }

    fn shl_fits_u32(&mut self, x: Value, k: u64) -> bool {
        // An address can scale its index by 2, 4 or 8.
        self.ctx.wide_shifts
            && wide_shl()
            && (1..=3).contains(&k)
            && max_value(&self.ctx.func.dfg, x, 4)
                .is_some_and(|m| m << k <= u64::from(u32::MAX))
    }

    fn or_is_sum(&mut self, x: Value, c: u64, k: u64) -> bool {
        // The new constant is small enough to be part of an address.
        or_sum()
            && c < 1 << 8
            && k < 8
            && c < 1 << low_zeros(self.ctx.func, self.ctx.cfg, x, true)
    }

    fn remat_iconst(&mut self, k: u64) -> bool {
        // The complement of a 32-bit constant is taken in 32 bits.
        !self.ctx.hoist_large_constants
            || k <= 0xffff
            || !k <= 0xffff
            || (k <= 0xffff_ffff && (!k & 0xffff_ffff) <= 0xffff)
    }

    fn div_const_magic_s64(&mut self, d: i64) -> generated_code::DivConstMagicS64 {
        let div_const::MS64 { mul_by, shift_by } = div_const::magic_s64(d);
        generated_code::DivConstMagicS64::S64 {
            mul_by,
            shift_by: shift_by.try_into().unwrap(),
        }
    }
}

#[cfg(feature = "std")]
fn and_not_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_AND_NOT").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn and_not_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn remat_cmp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_REMAT_CMP").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn remat_cmp_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn fcmp_not_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_FCMP_NOT").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn fcmp_not_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn wide_sum() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_WIDE_SUM").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn wide_sum() -> bool {
    true
}

#[cfg(feature = "std")]
fn wide_shl() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_WIDE_SHL").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn wide_shl() -> bool {
    true
}

#[cfg(feature = "std")]
fn or_sum() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_OR_SUM").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn or_sum() -> bool {
    true
}

/// How many of the low bits of `v`, up to 8, are easy to see to be zero: it was
/// shifted left, on every way into its block if it is a parameter of it.
fn low_zeros(
    func: &crate::ir::Function,
    cfg: &crate::flowgraph::ControlFlowGraph,
    v: Value,
    params: bool,
) -> u32 {
    let dfg = &func.dfg;
    match dfg.value_def(v) {
        ValueDef::Union(x, y) => {
            low_zeros(func, cfg, x, params).max(low_zeros(func, cfg, y, params))
        }
        ValueDef::Result(inst, 0) => match dfg.insts[inst] {
            InstructionData::Binary { opcode: Opcode::Ishl, args: [_, k] } => {
                let bits = u64::from(dfg.value_type(v).bits());
                constant(dfg, k).map_or(0, |k| (k % bits).min(8) as u32)
            }
            _ => 0,
        },
        ValueDef::Param(block, i) if params && Some(block) != func.layout.entry_block() => {
            let mut zeros = 8;
            let mut preds = 0;
            for pred in cfg.pred_iter(block) {
                preds += 1;
                if preds > 4 {
                    return 0;
                }
                let calls = dfg.insts[pred.inst]
                    .branch_destination(&dfg.jump_tables, &dfg.exception_tables);
                for call in calls.iter().filter(|c| c.block(&dfg.value_lists) == block) {
                    let arg = call.args(&dfg.value_lists).nth(i).and_then(|a| a.as_value());
                    zeros = zeros.min(arg.map_or(0, |a| low_zeros(func, cfg, a, false)));
                }
            }
            if preds == 0 { 0 } else { zeros }
        }
        _ => 0,
    }
}

/// An upper bound below 2^32 of the unsigned value of `v`, a 32-bit integer,
/// if one is easy to see. Looks at most `depth` instructions back.
pub(crate) fn max_value(dfg: &crate::ir::DataFlowGraph, v: Value, depth: usize) -> Option<u64> {
    const MAX: u64 = u32::MAX as u64;
    let inst = match dfg.value_def(v) {
        ValueDef::Union(x, y) => {
            return match (max_value(dfg, x, depth), max_value(dfg, y, depth)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            };
        }
        ValueDef::Result(inst, 0) if depth > 0 => inst,
        _ => return None,
    };
    let max = |v| max_value(dfg, v, depth - 1);
    let bound = match dfg.insts[inst] {
        InstructionData::Load { opcode: Opcode::Uload8, .. } => 0xff,
        InstructionData::Load { opcode: Opcode::Uload16, .. } => 0xffff,
        InstructionData::Unary { opcode: Opcode::Uextend, arg } => {
            dfg.value_type(arg).bits().try_into().ok().filter(|&b: &u32| b < 32)
                .map(|b| (1 << b) - 1)?
        }
        InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => imm.bits() as u64 & MAX,
        InstructionData::Binary { opcode, args: [x, y] } => match opcode {
            Opcode::Band => match (max(x), max(y)) {
                (Some(x), Some(y)) => x.min(y),
                (x, y) => x.or(y)?,
            },
            Opcode::Iadd => max(x)? + max(y)?,
            Opcode::Ishl => max(x)? << constant(dfg, y).filter(|&k| k < 32)?,
            Opcode::Ushr => max(x).unwrap_or(MAX) >> constant(dfg, y).filter(|&k| k < 32)?,
            _ => return None,
        },
        _ => return None,
    };
    (bound <= MAX).then_some(bound)
}

/// The value of `v`, if one of its forms is an `iconst`.
fn constant(dfg: &crate::ir::DataFlowGraph, v: Value) -> Option<u64> {
    match dfg.value_def(v) {
        ValueDef::Union(x, y) => constant(dfg, x).or_else(|| constant(dfg, y)),
        ValueDef::Result(inst, 0) => match dfg.insts[inst] {
            InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => Some(imm.bits() as u64),
            _ => None,
        },
        _ => None,
    }
}
