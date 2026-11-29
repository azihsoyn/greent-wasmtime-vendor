//! greent patch: the keys of the waitqueue objects in one GC heap, which go
//! back to the process-wide pool when the collector finds nothing refers to
//! their queue any more, or when the heap goes away.

use crate::hash_set::HashSet;
use crate::prelude::*;
use crate::sync::Mutex;

#[derive(Default)]
pub struct WaitqueueKeys {
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    /// The keys of the queues allocated in this heap, including any in
    /// `given_back`. A vector, so allocating a queue only pushes.
    keys: Vec<u32>,
    /// Keys the DRC collector gave back one by one, still in `keys`.
    #[cfg(feature = "gc-drc")]
    given_back: HashSet<u32>,
}

impl WaitqueueKeys {
    /// Record the key of a queue just allocated in this heap.
    pub fn insert(&self, key: u32) {
        self.inner.lock().keys.push(key);
    }

    /// The queue with `key` was freed: give its key back.
    #[cfg(feature = "gc-drc")]
    pub fn give_back(&self, key: u32) {
        give_back_keys(core::iter::once(key));
        let mut inner = self.inner.lock();
        inner.given_back.insert(key);
        // Drop the keys given back from `keys` once they are most of it.
        if inner.given_back.len() > 64 && inner.given_back.len() * 2 > inner.keys.len() {
            let Inner { keys, given_back } = &mut *inner;
            keys.retain(|k| !given_back.contains(k));
            given_back.clear();
        }
    }

    /// After a collection that found the queues with keys `live`, and only
    /// those, still referred to: give back the keys of the rest.
    pub fn keep_only(&self, live: Vec<u32>) {
        let mut inner = self.inner.lock();
        // `live` is a subset of `keys`, so the same length means the same keys.
        if inner.keys.len() != live.len() {
            let live_set: HashSet<u32> = live.iter().copied().collect();
            give_back_keys(inner.keys.iter().copied().filter(|k| !live_set.contains(k)));
        }
        inner.keys = live;
    }

    /// Give back every key, as the heap's objects are all gone.
    pub fn give_back_all(&self) {
        let mut inner = self.inner.lock();
        #[cfg(feature = "gc-drc")]
        {
            let Inner { keys, given_back } = &mut *inner;
            keys.retain(|k| !given_back.contains(k));
            given_back.clear();
        }
        give_back_keys(core::mem::take(&mut inner.keys).into_iter());
    }
}

impl Drop for WaitqueueKeys {
    fn drop(&mut self) {
        self.give_back_all();
    }
}

#[cfg(feature = "threads")]
fn give_back_keys(keys: impl Iterator<Item = u32>) {
    crate::runtime::vm::waitqueue::give_back_keys(keys);
}

// Without threads there is no `waitqueue.new`, so no keys.
#[cfg(not(feature = "threads"))]
fn give_back_keys(_keys: impl Iterator<Item = u32>) {}
