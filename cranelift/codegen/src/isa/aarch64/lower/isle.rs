//! ISLE integration glue code for aarch64 lowering.

// Pull in the ISLE generated code.
pub mod generated_code;
use generated_code::{Context, ImmExtend};

// Types that the generated ISLE code uses via `use super::*`.
use super::{
    ASIMDFPModImm, ASIMDMovModImm, BranchTarget, CallInfo, Cond, CondBrKind, ExtendOp, FPUOpRI,
    FPUOpRIMod, FloatCC, Imm12, ImmLogic, ImmShift, Inst as MInst, IntCC, MachLabel, MemLabel,
    MoveWideConst, MoveWideOp, NZCV, Opcode, OperandSize, Reg, SImm9, ScalarSize, ShiftOpAndAmt,
    UImm5, UImm6, UImm12Scaled, VecMisc2, VectorSize, fp_reg, lower_condcode, stack_reg,
    writable_link_reg, writable_zero_reg, zero_reg,
};
use crate::ir::condcodes;
use crate::isa::aarch64::AArch64Backend;
use crate::isa::aarch64::inst::{FPULeftShiftImm, FPURightShiftImm, ReturnCallInfo};
use crate::machinst::isle::*;
use crate::{
    binemit::CodeOffset,
    ir::{
        BlockCall, ExternalName, Inst, InstructionData, MemFlagsData, TrapCode, Value, ValueList,
        immediates::*, types::*,
    },
    isa::aarch64::abi::AArch64MachineDeps,
    isa::aarch64::inst::SImm7Scaled,
    isa::aarch64::inst::args::{AtomicCAS128Args, ShiftOp, ShiftOpShiftImm},
    machinst::{
        CallArgList, CallRetList, InstOutput, MachInst, VCodeConstant, VCodeConstantData,
        abi::ArgPair, ty_bits,
    },
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use regalloc2::PReg;

type BoxCallInfo = Box<CallInfo<ExternalName>>;
type BoxCallIndInfo = Box<CallInfo<Reg>>;
type BoxReturnCallInfo = Box<ReturnCallInfo<ExternalName>>;
type BoxReturnCallIndInfo = Box<ReturnCallInfo<Reg>>;
type VecMachLabel = Vec<MachLabel>;
type BoxExternalName = Box<ExternalName>;
type BoxedSliceArgPair = Box<[ArgPair]>;
type BoxAtomicCAS128Args = Box<AtomicCAS128Args>;

/// The main entry point for lowering with ISLE.
pub(crate) fn lower(
    lower_ctx: &mut Lower<MInst>,
    backend: &AArch64Backend,
    inst: Inst,
) -> Option<InstOutput> {
    // TODO: reuse the ISLE context across lowerings so we can reuse its
    // internal heap allocations.
    let mut isle_ctx = IsleContext { lower_ctx, backend };
    generated_code::constructor_lower(&mut isle_ctx, inst)
}

pub(crate) fn lower_branch(
    lower_ctx: &mut Lower<MInst>,
    backend: &AArch64Backend,
    branch: Inst,
    targets: &[MachLabel],
) -> Option<()> {
    // TODO: reuse the ISLE context across lowerings so we can reuse its
    // internal heap allocations.
    let mut isle_ctx = IsleContext { lower_ctx, backend };
    generated_code::constructor_lower_branch(&mut isle_ctx, branch, targets)
}

pub struct ExtendedValue {
    val: Value,
    extend: ExtendOp,
}

impl Context for IsleContext<'_, '_, MInst, AArch64Backend> {
    isle_lower_prelude_methods!();

    fn gen_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
        patchable: bool,
    ) -> BoxCallInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);

        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, patchable),
        )
    }

    fn gen_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
    ) -> BoxCallIndInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);

        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, false),
        )
    }

    fn gen_return_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
    ) -> BoxReturnCallInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);

        let call_conv = self.lower_ctx.abi().call_conv();
        let key = AArch64MachineDeps::select_api_key(&self.backend.isa_flags, call_conv, true);

        Box::new(ReturnCallInfo {
            dest,
            uses,
            key,
            sign_return_address_all: self.backend.isa_flags.sign_return_address_all(),
            new_stack_arg_size,
            call_conv,
        })
    }

    fn gen_return_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
    ) -> BoxReturnCallIndInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);

        let call_conv = self.lower_ctx.abi().call_conv();
        let key = AArch64MachineDeps::select_api_key(&self.backend.isa_flags, call_conv, true);

        // `return_call_indirect` keeps the callee address in `x9` (see
        // `aarch64_get_operands`), so it must be neither an argument
        // register nor restored by the callee-save epilogue.
        let x9 = super::regs::xreg(9);
        debug_assert!(
            uses.iter().all(|u| u.preg != x9),
            "x9 is used to pass an argument in the {call_conv} calling convention"
        );
        debug_assert!(
            AArch64MachineDeps::get_regs_clobbered_by_call(call_conv, false)
                .contains(super::regs::xreg_preg(9)),
            "x9 is callee-saved in the {call_conv} calling convention"
        );

        Box::new(ReturnCallInfo {
            dest,
            uses,
            key,
            sign_return_address_all: self.backend.isa_flags.sign_return_address_all(),
            new_stack_arg_size,
            call_conv,
        })
    }

    fn sign_return_address_disabled(&mut self) -> Option<()> {
        if self.backend.isa_flags.sign_return_address() {
            None
        } else {
            Some(())
        }
    }

    fn use_lse(&mut self, _: Inst) -> Option<()> {
        if self.backend.isa_flags.has_lse() {
            Some(())
        } else {
            None
        }
    }

    fn atomic_cas_128_args(
        &mut self,
        rd_lo: WritableReg,
        rd_hi: WritableReg,
        rs_lo: Reg,
        rs_hi: Reg,
        rt_lo: Reg,
        rt_hi: Reg,
        rn: Reg,
        flags: MemFlagsData,
    ) -> BoxAtomicCAS128Args {
        Box::new(AtomicCAS128Args {
            rd_lo,
            rd_hi,
            rs_lo,
            rs_hi,
            rt_lo,
            rt_hi,
            rn,
            flags,
        })
    }

    fn use_dotprod(&mut self, _: Inst) -> Option<()> {
        if self.backend.isa_flags.has_dotprod() {
            Some(())
        } else {
            None
        }
    }

    fn use_cssc(&mut self, _: Inst) -> Option<()> {
        if self.backend.isa_flags.has_cssc() && cssc_enabled() {
            Some(())
        } else {
            None
        }
    }

    fn use_i8mm(&mut self, _: Inst) -> Option<()> {
        if self.backend.isa_flags.has_i8mm() {
            Some(())
        } else {
            None
        }
    }

    fn use_fp16(&mut self) -> bool {
        self.backend.isa_flags.has_fp16()
    }

    fn use_csdb(&mut self) -> bool {
        self.backend.isa_flags.use_csdb()
    }

    fn move_wide_const_from_u64(&mut self, ty: Type, n: u64) -> Option<MoveWideConst> {
        let bits = ty.bits();
        let n = if bits < 64 {
            n & !(u64::MAX << bits)
        } else {
            n
        };
        MoveWideConst::maybe_from_u64(n)
    }

    fn move_wide_const_from_inverted_u64(&mut self, ty: Type, n: u64) -> Option<MoveWideConst> {
        self.move_wide_const_from_u64(ty, !n)
    }

    fn imm_logic_from_u64(&mut self, ty: Type, n: u64) -> Option<ImmLogic> {
        ImmLogic::maybe_from_u64(n, ty)
    }

    fn imm_size_from_type(&mut self, ty: Type) -> Option<u16> {
        match ty {
            I32 => Some(32),
            I64 => Some(64),
            _ => None,
        }
    }

    fn imm_logic_from_imm64(&mut self, ty: Type, n: Imm64) -> Option<ImmLogic> {
        let ty = if ty.bits() < 32 { I32 } else { ty };
        self.imm_logic_from_u64(ty, n.bits() as u64)
    }

    fn imm12_from_u64(&mut self, n: u64) -> Option<Imm12> {
        Imm12::maybe_from_u64(n)
    }

    fn lse_swp_enabled(&mut self) -> bool {
        lse_swp_enabled()
    }

    fn sadd_overflow_enabled(&mut self) -> bool {
        sadd_overflow_enabled()
    }

    fn ccmp_enabled(&mut self) -> bool {
        ccmp_enabled()
    }

    fn nzcv_for(&mut self, cond: &Cond) -> NZCV {
        match cond {
            Cond::Eq | Cond::Le => NZCV::new(false, true, false, false),
            Cond::Hs | Cond::Hi => NZCV::new(false, false, true, false),
            Cond::Mi | Cond::Lt => NZCV::new(true, false, false, false),
            Cond::Vs => NZCV::new(false, false, false, true),
            _ => NZCV::new(false, false, false, false),
        }
    }

    fn uimm5_from_u64(&mut self, x: u64) -> Option<UImm5> {
        UImm5::maybe_from_u8(u8::try_from(x).ok()?)
    }

    /// greent patch: `m`, when it is also `c` and `cmp` can't have it as an
    /// immediate.
    fn all_bits_mask(&mut self, ty: Type, m: u64, c: u64) -> Option<ImmLogic> {
        if m != c || Imm12::maybe_from_u64(c).is_some() || !all_bits_enabled() {
            return None;
        }
        ImmLogic::maybe_from_u64(c, ty)
    }

    fn test_band_enabled(&mut self) -> bool {
        test_band_enabled()
    }

    /// greent patch: `-c` as an `Imm12`, for `cmn`.
    fn imm12_from_negated(&mut self, ty: Type, c: u64) -> Option<Imm12> {
        if !cmn_enabled() {
            return None;
        }
        let ones = if ty.bits() >= 64 { u64::MAX } else { (1u64 << ty.bits()) - 1 };
        let n = c.wrapping_neg() & ones;
        if n == 0 { None } else { Imm12::maybe_from_u64(n) }
    }

    /// greent patch: `k`, when `c` is 2^k + 1.
    fn mul_add_shift(&mut self, ty: Type, c: u64) -> Option<ShiftOpAndAmt> {
        let shifted = c.checked_sub(1)?;
        if !mul_add_enabled() || shifted < 2 || !shifted.is_power_of_two() {
            return None;
        }
        self.lshl_from_u64(ty, shifted.trailing_zeros().into())
    }

    fn addp_enabled(&mut self) -> bool {
        addp_enabled()
    }

    fn mask_mov_enabled(&mut self) -> bool {
        mask_mov_enabled()
    }

    /// greent patch: `k`, when `(x << k) & mask` is the low 32 bits of `x << k`.
    fn shl32_amount(&mut self, k: u64, mask: u64) -> Option<u8> {
        if !mask32_enabled() || !(1..32).contains(&k) {
            return None;
        }
        (mask | ((1 << k) - 1) == 0xffff_ffff).then_some(k as u8)
    }

    /// greent patch: the last bit of the field that `(x >> k) & mask` extracts.
    fn field_last_bit(&mut self, ty: Type, k: u64, mask: u64) -> Option<UImm6> {
        let bits = u64::from(ty.bits());
        let len = u64::from(mask.trailing_ones());
        if !mask32_enabled()
            || !(1..bits).contains(&k)
            || len == 0
            || mask.checked_shr(len as u32).unwrap_or(0) != 0
        {
            return None;
        }
        UImm6::maybe_from_u8((k + len).min(bits) as u8 - 1)
    }

    /// The first bit of that field, which is less than 64.
    fn field_first_bit(&mut self, k: u64) -> UImm6 {
        UImm6::maybe_from_u8(k as u8).unwrap()
    }

    fn store_zero_enabled(&mut self) -> bool {
        store_zero_enabled()
    }

    /// greent patch: `c - 1` (`inc` false) or `c + 1` (`inc` true), when it
    /// takes fewer instructions to materialize than `c` and does not wrap
    /// around in `ty` (signed or unsigned).
    fn cheaper_cmp_const(&mut self, ty: Type, c: u64, signed: bool, inc: bool) -> Option<u64> {
        if !cmp_const_enabled() {
            return None;
        }
        let bits = ty.bits();
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let c = c & mask;
        let (min, max) = if signed {
            (1u64 << (bits - 1), (1u64 << (bits - 1)) - 1)
        } else {
            (0, mask)
        };
        let n = match inc {
            false if c != min => c.wrapping_sub(1) & mask,
            true if c != max => c.wrapping_add(1) & mask,
            _ => return None,
        };
        (materialize_cost(ty, n) < materialize_cost(ty, c)).then_some(n)
    }

    fn imm_shift_from_u8(&mut self, n: u8) -> ImmShift {
        ImmShift::maybe_from_u64(n.into()).unwrap()
    }

    /// Compute the `immr` value for an `sbfm` instruction,
    /// derived by fusing an `ishl` by amount `a`, with an `sshr` by amount `b`.
    fn bfm_immr(&mut self, ty: Type, a: u64, b: u64) -> UImm6 {
        let w = ty.lane_bits() as u8;
        debug_assert!(w <= 64);

        let a = (a as u8) & (w - 1);
        let b = (b as u8) & (w - 1);
        let result = if a <= b { b - a } else { w - (a - b) };
        UImm6::maybe_from_u8(result).expect("result is always less than 64")
    }

    /// Compute the `imms` value for an `sbfm` instruction,
    /// derived by fusing an `ishl` by amount `a`, with an `sshr` by amount `b`.
    fn bfm_imms(&mut self, ty: Type, a: u64, _b: u64) -> UImm6 {
        let w = ty.lane_bits() as u8;
        debug_assert!(w <= 64);

        let a = (a as u8) & (w - 1);
        let result = w - 1 - (a & (w - 1));
        UImm6::maybe_from_u8(result).expect("result is always less than 64")
    }

    fn lshr_from_u64(&mut self, ty: Type, n: u64) -> Option<ShiftOpAndAmt> {
        let shiftimm = ShiftOpShiftImm::maybe_from_shift(n)?;
        if let Ok(bits) = u8::try_from(ty_bits(ty)) {
            let shiftimm = shiftimm.mask(bits);
            Some(ShiftOpAndAmt::new(ShiftOp::LSR, shiftimm))
        } else {
            None
        }
    }

    fn lshl_from_imm64(&mut self, ty: Type, n: Imm64) -> Option<ShiftOpAndAmt> {
        self.lshl_from_u64(ty, n.bits() as u64)
    }

    fn lshl_from_u64(&mut self, ty: Type, n: u64) -> Option<ShiftOpAndAmt> {
        let shiftimm = ShiftOpShiftImm::maybe_from_shift(n)?;
        let shiftee_bits = ty_bits(ty);
        if shiftee_bits <= u8::MAX as usize {
            let shiftimm = shiftimm.mask(shiftee_bits as u8);
            Some(ShiftOpAndAmt::new(ShiftOp::LSL, shiftimm))
        } else {
            None
        }
    }

    fn imm24_ready(&mut self, x: Value) -> bool {
        matches!(
            self.lower_ctx.dfg().value_def(x),
            crate::ir::ValueDef::Param(..)
        )
    }

    fn imm24_high(&mut self, ty: Type, c: Imm64) -> Option<Imm12> {
        Some(imm24(ty, c, false)?.0)
    }

    fn imm24_low(&mut self, ty: Type, c: Imm64) -> Option<Imm12> {
        Some(imm24(ty, c, false)?.1)
    }

    fn imm24_neg_high(&mut self, ty: Type, c: Imm64) -> Option<Imm12> {
        Some(imm24(ty, c, true)?.0)
    }

    fn imm24_neg_low(&mut self, ty: Type, c: Imm64) -> Option<Imm12> {
        Some(imm24(ty, c, true)?.1)
    }

    /// greent patch: see `shift_used_once` in inst.isle.
    fn shift_used_once(&mut self, ty: Type, val: Value) -> Option<ShiftOpAndAmt> {
        if !matches!(ty, I32 | I64) || !shift_logic_enabled() {
            return None;
        }
        let (opcode, _, amt) = self.shift_by_const(val)?;
        let mask = u64::from(ty.bits()) - 1;
        let (op, amt) = match opcode {
            Opcode::Rotl => (ShiftOp::ROR, amt.wrapping_neg()),
            Opcode::Rotr => (ShiftOp::ROR, amt),
            Opcode::Ushr => (ShiftOp::LSR, amt),
            Opcode::Sshr => (ShiftOp::ASR, amt),
            _ => return None,
        };
        let amt = ShiftOpShiftImm::maybe_from_shift(amt & mask)?;
        Some(ShiftOpAndAmt::new(op, amt))
    }

    fn shift_used_once_src(&mut self, val: Value) -> Option<Value> {
        Some(self.shift_by_const(val)?.1)
    }

    fn ashr_from_u64(&mut self, ty: Type, n: u64) -> Option<ShiftOpAndAmt> {
        let shiftimm = ShiftOpShiftImm::maybe_from_shift(n)?;
        let shiftee_bits = ty_bits(ty);
        if shiftee_bits <= u8::MAX as usize {
            let shiftimm = shiftimm.mask(shiftee_bits as u8);
            Some(ShiftOpAndAmt::new(ShiftOp::ASR, shiftimm))
        } else {
            None
        }
    }

    fn integral_ty(&mut self, ty: Type) -> Option<Type> {
        match ty {
            I8 | I16 | I32 | I64 => Some(ty),
            _ => None,
        }
    }

    fn is_zero_simm9(&mut self, imm: &SImm9) -> Option<()> {
        if imm.value() == 0 { Some(()) } else { None }
    }

    fn is_zero_uimm12(&mut self, imm: &UImm12Scaled) -> Option<()> {
        if imm.value() == 0 { Some(()) } else { None }
    }

    /// This is target-word-size dependent.  And it excludes booleans and reftypes.
    fn valid_atomic_transaction(&mut self, ty: Type) -> Option<Type> {
        match ty {
            I8 | I16 | I32 | I64 | I128 => Some(ty),
            _ => None,
        }
    }

    /// This is the fallback case for loading a 64-bit integral constant into a
    /// register.
    ///
    /// The logic here is nontrivial enough that it's not really worth porting
    /// this over to ISLE.
    fn load_constant_full(
        &mut self,
        ty: Type,
        extend: &ImmExtend,
        extend_to: &OperandSize,
        value: u64,
    ) -> Reg {
        let bits = ty.bits();

        let value = match (extend_to, *extend) {
            (OperandSize::Size32, ImmExtend::Sign) if bits < 32 => {
                let shift = 32 - bits;
                let value = value as i32;

                // we cast first to a u32 and then to a u64, to ensure that we are representing a
                // i32 in a u64, and not a i64. This is important, otherwise value will not fit in
                // 32 bits
                ((value << shift) >> shift) as u32 as u64
            }
            (OperandSize::Size32, ImmExtend::Zero) if bits < 32 => {
                value & !((u32::MAX as u64) << bits)
            }
            (OperandSize::Size64, ImmExtend::Sign) if bits < 64 => {
                let shift = 64 - bits;
                let value = value as i64;

                ((value << shift) >> shift) as u64
            }
            (OperandSize::Size64, ImmExtend::Zero) if bits < 64 => value & !(u64::MAX << bits),
            _ => value,
        };

        // greent patch (on unless `GREENT_CRANELIFT_SHORT_CONST=0`).
        if let Some((a, b)) = short_const(value) {
            return self.emit_short_const(a, b);
        }

        // Divide the value into 16-bit slices that we can manipulate using
        // `movz`, `movn`, and `movk`.
        fn get(value: u64, shift: u8) -> u16 {
            (value >> (shift * 16)) as u16
        }
        fn replace(mut old: u64, new: u16, shift: u8) -> u64 {
            let offset = shift * 16;
            old &= !(0xffff << offset);
            old |= u64::from(new) << offset;
            old
        }

        // The 32-bit versions of `movz`/`movn`/`movk` will clear the upper 32
        // bits, so if that's the outcome we want we might as well use them. For
        // simplicity and ease of reading the disassembly, we use the same size
        // for all instructions in the sequence.
        let size = if value >> 32 == 0 {
            OperandSize::Size32
        } else {
            OperandSize::Size64
        };

        // The `movz` instruction initially sets all bits to zero, while `movn`
        // initially sets all bits to one. A good choice of initial value can
        // reduce the number of `movk` instructions we need afterward, so we
        // check both variants to determine which is closest to the constant
        // we actually wanted. In case they're equally good, we prefer `movz`
        // because the assembly listings are generally harder to read when the
        // operands are negated.
        let (mut running_value, op, first) =
            [(MoveWideOp::MovZ, 0), (MoveWideOp::MovN, size.max_value())]
                .into_iter()
                .map(|(op, base)| {
                    // Both `movz` and `movn` can overwrite one slice after setting
                    // the initial value; we get to pick which one. 32-bit variants
                    // can only modify the lower two slices.
                    let first = (0..(size.bits() / 16))
                        // Pick one slice that's different from the initial value
                        .find(|&i| get(base ^ value, i) != 0)
                        // If none are different, we still have to pick one
                        .unwrap_or(0);
                    // Compute the value we'll get from this `movz`/`movn`
                    (replace(base, get(value, first), first), op, first)
                })
                // Count how many `movk` instructions we'll need.
                .min_by_key(|(base, ..)| (0..4).filter(|&i| get(base ^ value, i) != 0).count())
                // `variants` isn't empty so `min_by_key` always returns something.
                .unwrap();

        // Build the initial instruction we chose above, putting the result
        // into a new temporary virtual register. Note that the encoding for the
        // immediate operand is bitwise-inverted for `movn`.
        let mut rd = self.temp_writable_reg(I64);
        self.lower_ctx.emit(MInst::MovWide {
            op,
            rd,
            imm: MoveWideConst {
                bits: match op {
                    MoveWideOp::MovZ => get(value, first),
                    MoveWideOp::MovN => !get(value, first),
                },
                shift: first,
            },
            size,
        });

        // Emit a `movk` instruction for each remaining slice of the desired
        // constant that does not match the initial value constructed above.
        for shift in (first + 1)..(size.bits() / 16) {
            let bits = get(value, shift);
            if bits != get(running_value, shift) {
                let rn = rd.to_reg();
                rd = self.temp_writable_reg(I64);
                self.lower_ctx.emit(MInst::MovK {
                    rd,
                    rn,
                    imm: MoveWideConst { bits, shift },
                    size,
                });
                running_value = replace(running_value, bits, shift);
            }
        }

        debug_assert_eq!(value, running_value);
        return rd.to_reg();
    }

    fn zero_reg(&mut self) -> Reg {
        zero_reg()
    }

    fn stack_reg(&mut self) -> Reg {
        stack_reg()
    }

    fn fp_reg(&mut self) -> Reg {
        fp_reg()
    }

    fn writable_link_reg(&mut self) -> WritableReg {
        writable_link_reg()
    }

    fn extended_value_from_value(&mut self, val: Value) -> Option<ExtendedValue> {
        let (val, extend) = super::get_as_extended_value(self.lower_ctx, val)?;
        Some(ExtendedValue { val, extend })
    }

    /// greent patch: the value, if it is a zero-extended `i32` that a load or a
    /// 32-bit instruction gave (`GREENT_CRANELIFT_ADD_COMPUTED=0` leaves out
    /// the latter). Those clear the upper half of the register, and moves,
    /// spills and reloads keep all 64 bits.
    fn loaded_u32(&mut self, v: &ExtendedValue) -> Option<Value> {
        if !matches!(v.extend, ExtendOp::UXTW) || !add_loaded_enabled() {
            return None;
        }
        let dfg = self.lower_ctx.dfg();
        let inst = dfg.value_def(v.val).inst()?;
        let op = dfg.insts[inst].opcode();
        let zeroed = match op {
            Opcode::Load | Opcode::Uload8 | Opcode::Uload16 => true,
            // These are 32-bit instructions for an `i32`.
            Opcode::Iadd
            | Opcode::Isub
            | Opcode::Imul
            | Opcode::Band
            | Opcode::Bor
            | Opcode::Bxor
            | Opcode::Ishl
            | Opcode::Ushr => add_computed_enabled(),
            _ => false,
        };
        zeroed.then_some(v.val)
    }

    fn put_extended_in_reg(&mut self, reg: &ExtendedValue) -> Reg {
        self.put_in_reg(reg.val)
    }

    fn get_extended_op(&mut self, reg: &ExtendedValue) -> ExtendOp {
        reg.extend
    }

    fn emit(&mut self, inst: &MInst) -> Unit {
        self.lower_ctx.emit(inst.clone());
    }

    fn cond_br_zero(&mut self, reg: Reg, size: &OperandSize) -> CondBrKind {
        CondBrKind::Zero(reg, *size)
    }

    fn cond_br_not_zero(&mut self, reg: Reg, size: &OperandSize) -> CondBrKind {
        CondBrKind::NotZero(reg, *size)
    }

    fn cond_br_cond(&mut self, cond: &Cond) -> CondBrKind {
        CondBrKind::Cond(*cond)
    }

    fn nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) -> NZCV {
        NZCV::new(n, z, c, v)
    }

    fn u8_into_uimm5(&mut self, x: u8) -> UImm5 {
        UImm5::maybe_from_u8(x).unwrap()
    }

    fn u8_into_uimm6(&mut self, x: u8) -> UImm6 {
        UImm6::maybe_from_u8(x).unwrap()
    }

    fn u8_into_imm12(&mut self, x: u8) -> Imm12 {
        Imm12::maybe_from_u64(x.into()).unwrap()
    }

    fn writable_zero_reg(&mut self) -> WritableReg {
        writable_zero_reg()
    }

    fn shift_mask(&mut self, ty: Type) -> ImmLogic {
        debug_assert!(ty.lane_bits().is_power_of_two());

        let mask = (ty.lane_bits() - 1) as u64;
        ImmLogic::maybe_from_u64(mask, I32).unwrap()
    }

    fn imm_shift_from_imm64(&mut self, ty: Type, val: Imm64) -> Option<ImmShift> {
        let imm_value = (val.bits() as u64) & ((ty.bits() - 1) as u64);
        ImmShift::maybe_from_u64(imm_value)
    }

    fn u64_into_imm_logic(&mut self, ty: Type, val: u64) -> ImmLogic {
        ImmLogic::maybe_from_u64(val, ty).unwrap()
    }

    fn negate_imm_shift(&mut self, ty: Type, mut imm: ImmShift) -> ImmShift {
        let size = u8::try_from(ty.bits()).unwrap();
        imm.imm = size.wrapping_sub(imm.value());
        imm.imm &= size - 1;
        imm
    }

    fn rotr_mask(&mut self, ty: Type) -> ImmLogic {
        ImmLogic::maybe_from_u64((ty.bits() - 1) as u64, I32).unwrap()
    }

    fn rotr_opposite_amount(&mut self, ty: Type, val: ImmShift) -> ImmShift {
        let amount = val.value() & u8::try_from(ty.bits() - 1).unwrap();
        ImmShift::maybe_from_u64(u64::from(ty.bits()) - u64::from(amount)).unwrap()
    }

    fn icmp_zero_cond(&mut self, cond: &IntCC) -> Option<IntCC> {
        match cond {
            &IntCC::Equal
            | &IntCC::SignedGreaterThanOrEqual
            | &IntCC::SignedGreaterThan
            | &IntCC::SignedLessThanOrEqual
            | &IntCC::SignedLessThan => Some(*cond),
            _ => None,
        }
    }

    fn fcmp_zero_cond(&mut self, cond: &FloatCC) -> Option<FloatCC> {
        match cond {
            &FloatCC::Equal
            | &FloatCC::GreaterThanOrEqual
            | &FloatCC::GreaterThan
            | &FloatCC::LessThanOrEqual
            | &FloatCC::LessThan => Some(*cond),
            _ => None,
        }
    }

    fn fcmp_zero_cond_not_eq(&mut self, cond: &FloatCC) -> Option<FloatCC> {
        match cond {
            &FloatCC::NotEqual => Some(FloatCC::NotEqual),
            _ => None,
        }
    }

    fn icmp_zero_cond_not_eq(&mut self, cond: &IntCC) -> Option<IntCC> {
        match cond {
            &IntCC::NotEqual => Some(IntCC::NotEqual),
            _ => None,
        }
    }

    fn float_cc_cmp_zero_to_vec_misc_op(&mut self, cond: &FloatCC) -> VecMisc2 {
        match cond {
            &FloatCC::Equal => VecMisc2::Fcmeq0,
            &FloatCC::GreaterThanOrEqual => VecMisc2::Fcmge0,
            &FloatCC::LessThanOrEqual => VecMisc2::Fcmle0,
            &FloatCC::GreaterThan => VecMisc2::Fcmgt0,
            &FloatCC::LessThan => VecMisc2::Fcmlt0,
            _ => panic!(),
        }
    }

    fn int_cc_cmp_zero_to_vec_misc_op(&mut self, cond: &IntCC) -> VecMisc2 {
        match cond {
            &IntCC::Equal => VecMisc2::Cmeq0,
            &IntCC::SignedGreaterThanOrEqual => VecMisc2::Cmge0,
            &IntCC::SignedLessThanOrEqual => VecMisc2::Cmle0,
            &IntCC::SignedGreaterThan => VecMisc2::Cmgt0,
            &IntCC::SignedLessThan => VecMisc2::Cmlt0,
            _ => panic!(),
        }
    }

    fn float_cc_cmp_zero_to_vec_misc_op_swap(&mut self, cond: &FloatCC) -> VecMisc2 {
        match cond {
            &FloatCC::Equal => VecMisc2::Fcmeq0,
            &FloatCC::GreaterThanOrEqual => VecMisc2::Fcmle0,
            &FloatCC::LessThanOrEqual => VecMisc2::Fcmge0,
            &FloatCC::GreaterThan => VecMisc2::Fcmlt0,
            &FloatCC::LessThan => VecMisc2::Fcmgt0,
            _ => panic!(),
        }
    }

    fn int_cc_cmp_zero_to_vec_misc_op_swap(&mut self, cond: &IntCC) -> VecMisc2 {
        match cond {
            &IntCC::Equal => VecMisc2::Cmeq0,
            &IntCC::SignedGreaterThanOrEqual => VecMisc2::Cmle0,
            &IntCC::SignedLessThanOrEqual => VecMisc2::Cmge0,
            &IntCC::SignedGreaterThan => VecMisc2::Cmlt0,
            &IntCC::SignedLessThan => VecMisc2::Cmgt0,
            _ => panic!(),
        }
    }

    fn cond_code(&mut self, cc: &condcodes::IntCC) -> Cond {
        lower_condcode(*cc)
    }

    fn invert_cond(&mut self, cond: &Cond) -> Cond {
        (*cond).invert()
    }
    fn preg_sp(&mut self) -> PReg {
        super::regs::stack_reg().to_real_reg().unwrap().into()
    }

    fn preg_fp(&mut self) -> PReg {
        super::regs::fp_reg().to_real_reg().unwrap().into()
    }

    fn preg_link(&mut self) -> PReg {
        super::regs::link_reg().to_real_reg().unwrap().into()
    }

    fn preg_pinned(&mut self) -> PReg {
        super::regs::pinned_reg().to_real_reg().unwrap().into()
    }

    fn branch_target(&mut self, label: MachLabel) -> BranchTarget {
        BranchTarget::Label(label)
    }

    fn targets_jt_space(&mut self, elements: &BoxVecMachLabel) -> CodeOffset {
        // calculate the number of bytes needed for the jumptable sequence:
        // 4 bytes per instruction, with 8 instructions base + the size of
        // the jumptable more (including the default entry).
        (4 * (8 + elements.len() + 1)).try_into().unwrap()
    }

    fn min_fp_value(&mut self, signed: bool, in_bits: u8, out_bits: u8) -> Reg {
        if in_bits == 32 {
            // From float32.
            let min = match (signed, out_bits) {
                (true, 8) => i8::MIN as f32 - 1.,
                (true, 16) => i16::MIN as f32 - 1.,
                (true, 32) => i32::MIN as f32, // I32_MIN - 1 isn't precisely representable as a f32.
                (true, 64) => i64::MIN as f32, // I64_MIN - 1 isn't precisely representable as a f32.

                (false, _) => -1.,
                _ => unimplemented!(
                    "unexpected {} output size of {} bits for 32-bit input",
                    if signed { "signed" } else { "unsigned" },
                    out_bits
                ),
            };

            generated_code::constructor_constant_f32(self, min.to_bits())
        } else if in_bits == 64 {
            // From float64.
            let min = match (signed, out_bits) {
                (true, 8) => i8::MIN as f64 - 1.,
                (true, 16) => i16::MIN as f64 - 1.,
                (true, 32) => i32::MIN as f64 - 1.,
                (true, 64) => i64::MIN as f64,

                (false, _) => -1.,
                _ => unimplemented!(
                    "unexpected {} output size of {} bits for 64-bit input",
                    if signed { "signed" } else { "unsigned" },
                    out_bits
                ),
            };

            generated_code::constructor_constant_f64(self, min.to_bits())
        } else {
            unimplemented!(
                "unexpected input size for min_fp_value: {} (signed: {}, output size: {})",
                in_bits,
                signed,
                out_bits
            );
        }
    }

    fn max_fp_value(&mut self, signed: bool, in_bits: u8, out_bits: u8) -> Reg {
        if in_bits == 32 {
            // From float32.
            let max = match (signed, out_bits) {
                (true, 8) => i8::MAX as f32 + 1.,
                (true, 16) => i16::MAX as f32 + 1.,
                (true, 32) => (i32::MAX as u64 + 1) as f32,
                (true, 64) => (i64::MAX as u64 + 1) as f32,

                (false, 8) => u8::MAX as f32 + 1.,
                (false, 16) => u16::MAX as f32 + 1.,
                (false, 32) => (u32::MAX as u64 + 1) as f32,
                (false, 64) => (u64::MAX as u128 + 1) as f32,
                _ => unimplemented!(
                    "unexpected {} output size of {} bits for 32-bit input",
                    if signed { "signed" } else { "unsigned" },
                    out_bits
                ),
            };

            generated_code::constructor_constant_f32(self, max.to_bits())
        } else if in_bits == 64 {
            // From float64.
            let max = match (signed, out_bits) {
                (true, 8) => i8::MAX as f64 + 1.,
                (true, 16) => i16::MAX as f64 + 1.,
                (true, 32) => i32::MAX as f64 + 1.,
                (true, 64) => (i64::MAX as u64 + 1) as f64,

                (false, 8) => u8::MAX as f64 + 1.,
                (false, 16) => u16::MAX as f64 + 1.,
                (false, 32) => u32::MAX as f64 + 1.,
                (false, 64) => (u64::MAX as u128 + 1) as f64,
                _ => unimplemented!(
                    "unexpected {} output size of {} bits for 64-bit input",
                    if signed { "signed" } else { "unsigned" },
                    out_bits
                ),
            };

            generated_code::constructor_constant_f64(self, max.to_bits())
        } else {
            unimplemented!(
                "unexpected input size for max_fp_value: {} (signed: {}, output size: {})",
                in_bits,
                signed,
                out_bits
            );
        }
    }

    fn fpu_op_ri_ushr(&mut self, ty_bits: u8, shift: u8) -> FPUOpRI {
        if ty_bits == 32 {
            FPUOpRI::UShr32(FPURightShiftImm::maybe_from_u8(shift, ty_bits).unwrap())
        } else if ty_bits == 64 {
            FPUOpRI::UShr64(FPURightShiftImm::maybe_from_u8(shift, ty_bits).unwrap())
        } else {
            unimplemented!(
                "unexpected input size for fpu_op_ri_ushr: {} (shift: {})",
                ty_bits,
                shift
            );
        }
    }

    fn fpu_op_ri_sli(&mut self, ty_bits: u8, shift: u8) -> FPUOpRIMod {
        if ty_bits == 32 {
            FPUOpRIMod::Sli32(FPULeftShiftImm::maybe_from_u8(shift, ty_bits).unwrap())
        } else if ty_bits == 64 {
            FPUOpRIMod::Sli64(FPULeftShiftImm::maybe_from_u8(shift, ty_bits).unwrap())
        } else {
            unimplemented!(
                "unexpected input size for fpu_op_ri_sli: {} (shift: {})",
                ty_bits,
                shift
            );
        }
    }

    fn vec_extract_imm4_from_immediate(&mut self, imm: Immediate) -> Option<u8> {
        let bytes = self.lower_ctx.get_immediate_data(imm).as_slice();

        if bytes.array_windows().all(|[a, b]| *a + 1 == *b) && bytes[0] < 16 {
            Some(bytes[0])
        } else {
            None
        }
    }

    fn shuffle_dup8_from_imm(&mut self, imm: Immediate) -> Option<u8> {
        let bytes = self.lower_ctx.get_immediate_data(imm).as_slice();
        if bytes.iter().all(|b| *b == bytes[0]) && bytes[0] < 16 {
            Some(bytes[0])
        } else {
            None
        }
    }
    fn shuffle_dup16_from_imm(&mut self, imm: Immediate) -> Option<u8> {
        let (a, b, c, d, e, f, g, h) = self.shuffle16_from_imm(imm)?;
        if a == b && b == c && c == d && d == e && e == f && f == g && g == h && a < 8 {
            Some(a)
        } else {
            None
        }
    }
    fn shuffle_dup32_from_imm(&mut self, imm: Immediate) -> Option<u8> {
        let (a, b, c, d) = self.shuffle32_from_imm(imm)?;
        if a == b && b == c && c == d && a < 4 {
            Some(a)
        } else {
            None
        }
    }
    fn shuffle_dup64_from_imm(&mut self, imm: Immediate) -> Option<u8> {
        let (a, b) = self.shuffle64_from_imm(imm)?;
        if a == b && a < 2 { Some(a) } else { None }
    }

    fn asimd_mov_mod_imm_zero(&mut self, size: &ScalarSize) -> ASIMDMovModImm {
        ASIMDMovModImm::zero(*size)
    }

    fn asimd_mov_mod_imm_from_u64(
        &mut self,
        val: u64,
        size: &ScalarSize,
    ) -> Option<ASIMDMovModImm> {
        ASIMDMovModImm::maybe_from_u64(val, *size)
    }

    fn asimd_fp_mod_imm_from_u64(&mut self, val: u64, size: &ScalarSize) -> Option<ASIMDFPModImm> {
        ASIMDFPModImm::maybe_from_u64(val, *size)
    }

    fn u64_low32_bits_unset(&mut self, val: u64) -> Option<u64> {
        if val & 0xffffffff == 0 {
            Some(val)
        } else {
            None
        }
    }

    fn shift_masked_imm(&mut self, ty: Type, imm: u64) -> u8 {
        (imm as u8) & ((ty.lane_bits() - 1) as u8)
    }

    fn simm7_scaled_from_i64(&mut self, val: i64, ty: Type) -> Option<SImm7Scaled> {
        SImm7Scaled::maybe_from_i64(val, ty)
    }

    fn simm9_from_i64(&mut self, val: i64) -> Option<SImm9> {
        SImm9::maybe_from_i64(val)
    }

    fn uimm12_scaled_from_i64(&mut self, val: i64, ty: Type) -> Option<UImm12Scaled> {
        UImm12Scaled::maybe_from_i64(val, ty)
    }

    /// Like `uimm12_scaled_from_i64`, but rejects a zero value so `base + index
    /// + 0` keeps its single-instruction `RegExtended` amode.
    fn uimm12_scaled_nonzero_from_i64(&mut self, val: i64, ty: Type) -> Option<UImm12Scaled> {
        if val == 0 {
            return None;
        }
        UImm12Scaled::maybe_from_i64(val, ty)
    }

    fn test_and_compare_bit_const(&mut self, ty: Type, n: u64) -> Option<u8> {
        if n.count_ones() != 1 {
            return None;
        }
        let bit = n.trailing_zeros();
        if bit >= ty.bits() {
            return None;
        }
        Some(bit as u8)
    }

    /// Use as a helper when generating `AluRRRShift` for `extr` instructions.
    fn a64_extr_imm(&mut self, ty: Type, shift: ImmShift) -> ShiftOpAndAmt {
        // The `ShiftOpAndAmt` immediate is used with `AluRRRShift` shape which
        // requires `ShiftOpAndAmt` so the shift of `ty` and `shift` are
        // translated into `ShiftOpAndAmt` here. The `ShiftOp` value here is
        // only used for its encoding, not its logical meaning.
        let (op, expected) = match ty {
            types::I32 => (ShiftOp::LSL, 0b00),
            types::I64 => (ShiftOp::LSR, 0b01),
            _ => unreachable!(),
        };
        assert_eq!(op.bits(), expected);
        ShiftOpAndAmt::new(
            op,
            ShiftOpShiftImm::maybe_from_shift(shift.value().into()).unwrap(),
        )
    }

    fn is_pic(&mut self) -> bool {
        self.backend.flags.is_pic()
    }
}

impl IsleContext<'_, '_, MInst, AArch64Backend> {
    /// greent patch: see `short_const`.
    fn emit_short_const(&mut self, first: ImmLogic, then: Then) -> Reg {
        let size = OperandSize::Size64;
        let orr = |ctx: &mut Self, rn, imml| {
            let rd = ctx.temp_writable_reg(I64);
            ctx.lower_ctx.emit(MInst::AluRRImmLogic { alu_op: crate::isa::aarch64::inst::ALUOp::Orr, size, rd, rn, imml });
            rd.to_reg()
        };
        let rn = orr(self, zero_reg(), first);
        match then {
            Then::Orr(imml) => orr(self, rn, imml),
            Then::MovK(imm) => {
                let rd = self.temp_writable_reg(I64);
                self.lower_ctx.emit(MInst::MovK { rd, rn, imm, size });
                rd.to_reg()
            }
        }
    }

    /// greent patch: the opcode, the shifted value and the constant amount of
    /// the instruction that defines `val`, when one operand alone names `val`.
    fn shift_by_const(&self, val: Value) -> Option<(Opcode, Value, u64)> {
        if !self.lower_ctx.has_one_direct_use(val) {
            return None;
        }
        let (inst, _) = self.lower_ctx.get_value_as_source_or_const(val).inst.as_inst()?;
        let InstructionData::Binary { opcode, args } = *self.lower_ctx.data(inst) else {
            return None;
        };
        let amt = self.lower_ctx.get_value_as_source_or_const(args[1]).constant?;
        Some((opcode, args[0], amt))
    }
}

/// greent patch: the upper and lower 12 bits of the 24-bit constant `c`, or of
/// `-c` if `neg`, when `c` itself takes several instructions to materialize.
fn imm24(ty: Type, c: Imm64, neg: bool) -> Option<(Imm12, Imm12)> {
    if !matches!(ty, I32 | I64) || !add_imm24_enabled() {
        return None;
    }
    let mask = if ty == I32 { u64::from(u32::MAX) } else { u64::MAX };
    let c = c.bits() as u64 & mask;
    if materialize_cost(ty, c) < 2 {
        return None;
    }
    let v = if neg { c.wrapping_neg() & mask } else { c };
    if v >> 24 != 0 {
        return None;
    }
    Some((Imm12::maybe_from_u64(v & 0xfff000)?, Imm12::maybe_from_u64(v & 0xfff)?))
}

/// greent patch: the second of two instructions that make a constant, after an
/// `orr` of the zero register and a logical immediate.
enum Then {
    /// Another `orr` of a logical immediate.
    Orr(ImmLogic),
    /// The halfword that differs.
    MovK(MoveWideConst),
}

/// greent patch: a constant that takes three or four instructions with `movz`,
/// `movn` and `movk`, in two. Such constants work on the bytes of a word at a
/// time: 0x5c5c5c5c5c5c5c5c, 0xfefefefefefefeff.
fn short_const(value: u64) -> Option<(ImmLogic, Then)> {
    let half = |i: u32| (value >> (16 * i)) & 0xffff;
    let others = |fill: u64| (0..4).filter(|&i| half(i) != fill).count();
    if value >> 32 == 0 || others(0) < 3 || others(0xffff) < 3 || !short_const_enabled() {
        return None;
    }
    for i in 0..4 {
        let rest = value & !(0xffff << (16 * i));
        for j in 0..4 {
            if let Some(imm) = ImmLogic::maybe_from_u64(rest | (half(j) << (16 * i)), I64) {
                let bits = half(i) as u16;
                return Some((imm, Then::MovK(MoveWideConst { bits, shift: i as u8 })));
            }
        }
    }
    // A logical immediate is a run of ones, repeated. Take one of two runs away.
    let size = [8, 16, 32].into_iter().find(|&n| value.rotate_right(n) == value).unwrap_or(64);
    // The lowest bit of a run, and the bits from there to the next zero.
    let starts = value & !value.rotate_left(1);
    let start = starts.trailing_zeros();
    let len = (!value.rotate_right(start)).trailing_zeros();
    let one = ((1u64 << len) - 1).rotate_left(start);
    let run = (0..64 / size).fold(0, |all, i| all | one.rotate_left(i * size));
    let a = ImmLogic::maybe_from_u64(run, I64)?;
    let b = ImmLogic::maybe_from_u64(value & !run, I64)?;
    Some((a, Then::Orr(b)))
}

/// greent patch: whether `value`, an I32 or I64, takes one instruction to put in
/// a register, or is an immediate of an addition.
pub(crate) fn one_instruction_constant(value: u64, ty: Type) -> bool {
    let not = !value & (u64::MAX >> (64 - ty.bits()));
    MoveWideConst::maybe_from_u64(value).is_some()
        || MoveWideConst::maybe_from_u64(not).is_some()
        || Imm12::maybe_from_u64(value).is_some()
        || ImmLogic::maybe_from_u64(value, ty).is_some()
}

#[cfg(feature = "std")]
fn short_const_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_SHORT_CONST").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn short_const_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn add_imm24_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_ADD_IMM24").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn add_imm24_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn shift_logic_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_SHIFT_LOGIC").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn shift_logic_enabled() -> bool {
    true
}

/// greent patch: instructions to get `v` (masked to `ty`) into a register for a
/// compare: none for an `imm12`, one for a logical immediate, otherwise the
/// `movz`/`movn` and `movk`s `load_constant_full` emits.
fn materialize_cost(ty: Type, v: u64) -> usize {
    if Imm12::maybe_from_u64(v).is_some() {
        return 0;
    }
    if ImmLogic::maybe_from_u64(v, ty).is_some() {
        return 1;
    }
    let halves = if v >> 32 == 0 { 2 } else { 4 };
    let ones = if halves == 2 { u64::from(u32::MAX) } else { u64::MAX };
    let differing = |base: u64| (0..halves).filter(|i| ((v ^ base) >> (i * 16)) & 0xffff != 0).count();
    differing(0).min(differing(ones)).max(1)
}

#[cfg(feature = "std")]
fn cmp_const_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_CMP_CONST").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn cmp_const_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn store_zero_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_STORE_ZERO").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn store_zero_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn mul_add_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_MUL_ADD").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn mul_add_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn add_computed_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_ADD_COMPUTED").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn add_computed_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn add_loaded_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_ADD_LOADED").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn add_loaded_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn cssc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_CSSC").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn cssc_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn addp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_ADDP").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn addp_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn mask_mov_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_MASK_MOV").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn mask_mov_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn mask32_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_MASK32").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn mask32_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn cmn_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_CMN").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn cmn_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn lse_swp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_LSE_SWP").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn lse_swp_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn ccmp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_CCMP").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn ccmp_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn sadd_overflow_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_SADD_OVERFLOW").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn sadd_overflow_enabled() -> bool {
    true
}

#[cfg(feature = "std")]
fn all_bits_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_ALL_BITS").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn all_bits_enabled() -> bool {
    true
}

/// greent patch: whether `icmp cc (band a b), 0` lowers to `tst a, b` for signed `cc`.
#[cfg(feature = "std")]
fn test_band_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GREENT_CRANELIFT_TEST_BAND").is_none_or(|v| v != "0"))
}

#[cfg(not(feature = "std"))]
fn test_band_enabled() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the two instructions of `short_const` make is the constant.
    #[test]
    fn short_consts() {
        let check = |value: u64| {
            let Some((first, then)) = short_const(value) else { return false };
            let made = match then {
                Then::Orr(second) => first.value() | second.value(),
                Then::MovK(MoveWideConst { bits, shift }) => {
                    let shift = 16 * u32::from(shift);
                    first.value() & !(0xffff << shift) | u64::from(bits) << shift
                }
            };
            assert_eq!(made, value, "{value:#x}");
            true
        };
        assert!(check(0x5c5c_5c5c_5c5c_5c5c));
        assert!(check(0xfefe_fefe_fefe_feff));
        assert!(check(0xdfdf_dfdf_dfdf_dfe0));
        assert!(!check(0x1234_5678_9abc_def0));
        for byte in 0..=0xffu64 {
            check(byte * 0x0101_0101_0101_0101);
        }
        for half in 0..=0xffffu64 {
            check(half * 0x0001_0001_0001_0001);
            check(half * 0x0001_0001_0001_0001 ^ 0x0f0f);
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Two runs of ones.
            let run = |x: u64| (u64::MAX >> (x % 63 + 1)).rotate_left((x >> 6) as u32 % 64);
            check(run(x) | run(x >> 12));
            check(run(x) ^ run(x >> 12) ^ (x >> 48));
        }
    }
}
