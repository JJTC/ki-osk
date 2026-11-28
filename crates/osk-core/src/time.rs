//! Monotonic-time abstraction. Kept pluggable so tests can drive time directly.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Monotonic milliseconds. `Instant::now()` on native; test-controlled in
/// `TestClock`.
pub trait Clock: Send + Sync {
    /// Monotonic millisecond counter; only the difference between two
    /// successive readings is meaningful.
    fn now_ms(&self) -> u64;
}

/// Real wall-clock backed by `Instant::now()`.
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// Construct a new system clock anchored to the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// Deterministic clock for tests. `advance_ms` bumps the reading.
pub struct TestClock {
    current: AtomicU64,
}

impl TestClock {
    /// Start at t=0.
    #[must_use]
    pub fn new() -> Self {
        Self {
            current: AtomicU64::new(0),
        }
    }
    /// Advance by `ms`.
    pub fn advance_ms(&self, ms: u64) {
        self.current.fetch_add(ms, Ordering::SeqCst);
    }
}

impl Default for TestClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for TestClock {
    fn now_ms(&self) -> u64 {
        self.current.load(Ordering::SeqCst)
    }
}
