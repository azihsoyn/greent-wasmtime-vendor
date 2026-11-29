//! Waiter queues of the shared-everything-threads proposal.
//!
//! A queue is an i31-tagged reference to a process-wide key, so it is valid in
//! every store and thread without a shared GC heap. Without a
//! [`WaitqueueParker`](crate::WaitqueueParker) a wait blocks the OS thread on
//! a process-wide `ParkingSpot`.

use crate::prelude::*;
use crate::runtime::vm::parking_spot::{ParkingSpot, Waiter};
use crate::runtime::vm::{I31, VMGcRef, WaitResult};
use crate::Trap;
use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// The next key to hand out. Key 0 is never used, so a queue is never the
/// same i31 as `ref.i31 0`'s reference; keys must fit in an i31.
static NEXT_KEY: AtomicU32 = AtomicU32::new(1);
const MAX_KEY: u32 = (1 << 31) - 1;

thread_local! {
    static WAITER: RefCell<Waiter> = const { RefCell::new(Waiter::new()) };
}

fn spot() -> &'static ParkingSpot {
    static SPOT: OnceLock<ParkingSpot> = OnceLock::new();
    SPOT.get_or_init(ParkingSpot::default)
}

/// A fresh queue, as its raw i31-tagged reference.
pub fn new_raw() -> Result<u32, Trap> {
    let key = NEXT_KEY
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |k| {
            (k <= MAX_KEY).then_some(k + 1)
        })
        .map_err(|_| Trap::AllocationTooLarge)?;
    Ok(VMGcRef::from_i31(I31::wrapping_u32(key)).as_raw_u32())
}

/// The key of the queue `raw`, trapping on null.
pub fn key(raw: u32) -> Result<u64, Trap> {
    let r = VMGcRef::from_raw_u32(raw).ok_or(Trap::NullReference)?;
    Ok(u64::from(r.as_i31().unwrap().get_u32()))
}

/// Blocks the OS thread on `key` while `validate` holds.
pub fn wait_blocking(key: u64, validate: impl FnOnce() -> bool, timeout: Option<Duration>) -> u32 {
    let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
    let result = WAITER.with(|w| spot().wait_key(key, validate, deadline, &mut w.borrow_mut()));
    match result {
        WaitResult::Ok => 0,
        WaitResult::Mismatch => 1,
        WaitResult::TimedOut => 2,
    }
}

/// Wakes up to `count` threads blocked on `key` by `wait_blocking`.
pub fn notify_blocking(key: u64, count: u32) -> u32 {
    spot().notify_key(key, count)
}
