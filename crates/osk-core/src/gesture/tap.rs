//! Deliberately minimal helpers for tap recognition. The real state lives in
//! `GestureEngine`; this module just carries a trivial debounce utility used
//! by the renderer to suppress duplicate taps from spurious compositor
//! resends.

/// Debounce duplicate `(key_index, time)` pairs coming from the compositor.
/// Keyboard controllers occasionally re-emit the same touch-up within
/// microseconds; we gate on last-tap time.
pub struct TapRecognizer {
    last_key: Option<usize>,
    last_time_ms: u64,
    min_interval_ms: u64,
}

impl TapRecognizer {
    /// Build with the given minimum interval between accepted taps.
    #[must_use]
    pub fn new(min_interval_ms: u64) -> Self {
        Self {
            last_key: None,
            last_time_ms: 0,
            min_interval_ms,
        }
    }

    /// Returns `true` when the tap should be accepted, `false` when it is a
    /// duplicate that falls inside the debounce window.
    pub fn accept(&mut self, key_index: usize, time_ms: u64) -> bool {
        if self.last_key == Some(key_index)
            && time_ms.saturating_sub(self.last_time_ms) < self.min_interval_ms
        {
            return false;
        }
        self.last_key = Some(key_index);
        self.last_time_ms = time_ms;
        true
    }
}

impl Default for TapRecognizer {
    fn default() -> Self {
        Self::new(20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_tap_is_dropped() {
        let mut r = TapRecognizer::new(50);
        assert!(r.accept(3, 100));
        assert!(!r.accept(3, 110));
        assert!(r.accept(3, 200));
    }

    #[test]
    fn different_keys_are_not_debounced() {
        let mut r = TapRecognizer::new(50);
        assert!(r.accept(1, 100));
        assert!(r.accept(2, 110));
    }
}
