//! greent patch: the keys of the waitqueue objects in one GC heap, which go
//! back to the process-wide pool when a collection finds nothing refers to
//! their queue any more, or when the heap goes away.

use crate::hash_set::HashSet;
use crate::sync::Mutex;

#[derive(Default)]
pub struct WaitqueueKeys {
    keys: Mutex<HashSet<u32>>,
}

impl WaitqueueKeys {
    /// Record the key of a queue just allocated in this heap.
    pub fn insert(&self, key: u32) {
        self.keys.lock().insert(key);
    }

    /// The queue with `key` is dead: give its key back.
    #[cfg(feature = "gc-drc")]
    pub fn give_back(&self, key: u32) {
        if self.keys.lock().remove(&key) {
            give_back_key(key);
        }
    }

    /// After a collection that found the queues with keys `live`, and only
    /// those, still referred to: give back the keys of the rest.
    pub fn keep_only(&self, live: &[u32]) {
        let mut keys = self.keys.lock();
        if keys.len() == live.len() {
            return;
        }
        let mut dead = core::mem::take(&mut *keys);
        for key in live {
            dead.remove(key);
            keys.insert(*key);
        }
        for key in dead {
            give_back_key(key);
        }
    }

    /// Give back every key, as the heap's objects are all gone.
    pub fn give_back_all(&self) {
        for key in core::mem::take(&mut *self.keys.lock()) {
            give_back_key(key);
        }
    }
}

impl Drop for WaitqueueKeys {
    fn drop(&mut self) {
        self.give_back_all();
    }
}

#[cfg(feature = "threads")]
fn give_back_key(key: u32) {
    crate::runtime::vm::waitqueue::give_back_key(key);
}

// Without threads there is no `waitqueue.new`, so no keys.
#[cfg(not(feature = "threads"))]
fn give_back_key(_key: u32) {}
