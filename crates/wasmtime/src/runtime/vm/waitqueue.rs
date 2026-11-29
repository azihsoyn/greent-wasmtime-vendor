//! Waiter queues of the shared-everything-threads proposal.
//!
//! A queue is an object in the GC heap that holds a process-wide key. Without
//! a [`WaitqueueParker`](crate::WaitqueueParker) a wait blocks the OS thread
//! on a process-wide `ParkingSpot`.
//!
//! The GC heap that holds a queue gives its key back here when a collection
//! finds nothing refers to the queue any more (or the heap goes away), and a
//! later `waitqueue.new` takes it again. A key with a wait in progress is
//! not reused until the wait ends: the waiting frame does not keep the
//! queue alive, and a `notify` on the queue that reuses the key must not wake
//! it.

use crate::prelude::*;
use crate::runtime::vm::parking_spot::{ParkingSpot, Waiter};
use crate::runtime::vm::WaitResult;
use crate::Trap;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Keys fit in 31 bits, as they did when a queue was an i31; 0 is never used.
const MAX_KEY: u32 = (1 << 31) - 1;

#[derive(Default)]
struct Keys {
    /// The next key never handed out.
    next: u32,
    /// Keys given back, free to hand out again.
    free: Vec<u32>,
    /// The number of waits in progress on each key that has any.
    waiting: HashMap<u32, u32>,
    /// Keys given back while a wait on them was in progress.
    given_back_while_waiting: HashSet<u32>,
}

fn keys() -> std::sync::MutexGuard<'static, Keys> {
    static KEYS: OnceLock<Mutex<Keys>> = OnceLock::new();
    KEYS.get_or_init(|| {
        Mutex::new(Keys {
            next: 1,
            ..Keys::default()
        })
    })
    .lock()
    .unwrap()
}

/// A key for a new queue.
pub fn take_key() -> Result<u32, Trap> {
    let mut keys = keys();
    if let Some(key) = keys.free.pop() {
        return Ok(key);
    }
    if keys.next > MAX_KEY {
        return Err(Trap::AllocationTooLarge);
    }
    keys.next += 1;
    Ok(keys.next - 1)
}

/// Give back the key of a queue nothing refers to any more.
pub fn give_back_key(key: u32) {
    give_back_keys(core::iter::once(key));
}

/// Give back the keys of queues nothing refers to any more.
pub fn give_back_keys(given_back: impl Iterator<Item = u32>) {
    let mut keys = keys();
    let Keys {
        free,
        waiting,
        given_back_while_waiting,
        ..
    } = &mut *keys;
    for key in given_back {
        if !waiting.is_empty() && waiting.contains_key(&key) {
            given_back_while_waiting.insert(key);
        } else {
            free.push(key);
        }
    }
}

/// The number of keys handed out and not given back.
#[doc(hidden)]
pub fn keys_in_use() -> u32 {
    let keys = keys();
    keys.next - 1 - u32::try_from(keys.free.len()).unwrap()
}

/// Keeps `key` from being reused while a wait on it is in progress.
pub struct Waiting(u32);

impl Waiting {
    pub fn new(key: u32) -> Self {
        *keys().waiting.entry(key).or_default() += 1;
        Waiting(key)
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut keys = keys();
        let count = keys.waiting.get_mut(&self.0).unwrap();
        *count -= 1;
        if *count == 0 {
            keys.waiting.remove(&self.0);
            if keys.given_back_while_waiting.remove(&self.0) {
                keys.free.push(self.0);
            }
        }
    }
}

thread_local! {
    static WAITER: RefCell<Waiter> = const { RefCell::new(Waiter::new()) };
}

fn spot() -> &'static ParkingSpot {
    static SPOT: OnceLock<ParkingSpot> = OnceLock::new();
    SPOT.get_or_init(ParkingSpot::default)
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
