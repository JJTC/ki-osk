//! Modifier state machine — tap to latch Shift, tap again to lock, third tap
//! to clear. Separate from the evdev modifier bits so layout switching logic
//! can introspect it without cracking open xkb state.

use std::time::Duration;

/// One of the "soft" modifiers the OSK tracks itself.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mod {
    /// Shift: Base → latched-for-one-key → locked → Base cycle.
    Shift,
}

/// Latch state for Shift.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum ShiftState {
    /// No shift.
    #[default]
    Off,
    /// One-shot: next keypress is shifted, then revert to Off.
    Latched,
    /// Caps-lock-like: every keypress is shifted until toggled off.
    Locked,
}

/// Tracks soft modifier state + tap-latch/lock transitions.
#[derive(Debug, Default)]
pub struct ModifierState {
    shift: ShiftState,
    last_shift_tap_ms: Option<u64>,
}

impl ModifierState {
    /// Construct a new, empty state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current Shift status.
    #[must_use]
    pub fn shift(&self) -> ShiftState {
        self.shift
    }

    /// True if the next letter keypress should be shifted.
    #[must_use]
    pub fn shift_active(&self) -> bool {
        matches!(self.shift, ShiftState::Latched | ShiftState::Locked)
    }

    /// Tap the Shift key. Double-tap within `DOUBLE_TAP_MS` locks; single tap
    /// cycles Off→Latched→Off (or Off→Latched→Locked→Off if the tap was fast).
    pub fn tap_shift(&mut self, now_ms: u64) {
        const DOUBLE_TAP_MS: u64 = 400;
        let is_double = self
            .last_shift_tap_ms
            .is_some_and(|t| now_ms.saturating_sub(t) <= DOUBLE_TAP_MS);
        self.last_shift_tap_ms = Some(now_ms);

        self.shift = match (self.shift, is_double) {
            (ShiftState::Off, _) => ShiftState::Latched,
            (ShiftState::Latched, true) => ShiftState::Locked,
            (ShiftState::Latched, false) | (ShiftState::Locked, _) => ShiftState::Off,
        };
    }

    /// A non-shift key was pressed — consume latched state.
    pub fn consumed_keystroke(&mut self) {
        if self.shift == ShiftState::Latched {
            self.shift = ShiftState::Off;
        }
    }

    /// The window for double-tap detection on Shift. Public so the renderer
    /// can show a feedback hint.
    #[must_use]
    pub fn double_tap_window() -> Duration {
        Duration::from_millis(400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_cycles_off_latched_off_on_slow_taps() {
        let mut m = ModifierState::new();
        m.tap_shift(0);
        assert_eq!(m.shift, ShiftState::Latched);
        m.tap_shift(1000);
        assert_eq!(m.shift, ShiftState::Off);
    }

    #[test]
    fn shift_locks_on_double_tap() {
        let mut m = ModifierState::new();
        m.tap_shift(0);
        assert_eq!(m.shift, ShiftState::Latched);
        m.tap_shift(100);
        assert_eq!(m.shift, ShiftState::Locked);
        m.tap_shift(200);
        assert_eq!(m.shift, ShiftState::Off);
    }

    #[test]
    fn latched_is_consumed_by_keystroke() {
        let mut m = ModifierState::new();
        m.tap_shift(0);
        m.consumed_keystroke();
        assert_eq!(m.shift, ShiftState::Off);
    }

    #[test]
    fn locked_survives_keystroke() {
        let mut m = ModifierState::new();
        m.tap_shift(0);
        m.tap_shift(50); // locked
        m.consumed_keystroke();
        assert_eq!(m.shift, ShiftState::Locked);
    }
}

/// Which finger is holding a modifier key down, for two-finger use: hold Shift with one finger, tap letters with another.
///
/// Lives here rather than in the daemon because it is a state machine
/// with four distinct outcomes and no Wayland in it, which a binary crate
/// could not unit-test. The wiring stays in the daemon; the decisions
/// are here.
///
/// The subtlety worth keeping in mind is the *release*: springing the view
/// back is correct only if another finger actually typed while the
/// modifier was held. A plain tap on Shift with no second finger must
/// still latch, exactly as it did before two-finger support existed.
#[derive(Debug, Default)]
pub struct HeldModifier<V: Copy + PartialEq> {
    held: Option<HeldState<V>>,
}

#[derive(Debug, Copy, Clone)]
struct HeldState<V: Copy + PartialEq> {
    /// Touch id of the finger parked on the modifier.
    id: i32,
    /// What to go back to if the hold is used as a modifier.
    restore: V,
    /// Whether another finger typed while this one was down.
    used: bool,
}

/// What the caller should do when a touch is released.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Release<V: Copy + PartialEq> {
    /// This id was the one holding the modifier, so its own release tap
    /// must be suppressed — otherwise the tap handler toggles the view
    /// straight back and a plain tap on Shift becomes a no-op.
    pub was_held: bool,
    /// View to restore, set only when the hold was actually used.
    pub restore: Option<V>,
}

impl<V: Copy + PartialEq> HeldModifier<V> {
    /// Empty state.
    #[must_use]
    pub fn new() -> Self {
        Self { held: None }
    }

    /// Whether a finger is currently holding the modifier.
    #[must_use]
    pub fn is_held(&self) -> bool {
        self.held.is_some()
    }

    /// Record that `id` pressed the modifier, remembering `restore` as the
    /// view to return to. Ignored when a finger is already holding it —
    /// two fingers on Shift is not two holds.
    ///
    /// Returns whether this press started a hold.
    pub fn press(&mut self, id: i32, restore: V) -> bool {
        if self.held.is_some() {
            return false;
        }
        self.held = Some(HeldState {
            id,
            restore,
            used: false,
        });
        true
    }

    /// Note that `id` tapped something. Only a DIFFERENT finger counts:
    /// the modifier finger's own release tap must not mark the hold used,
    /// or every plain tap on Shift would spring back instead of latching.
    pub fn note_tap(&mut self, id: i32) {
        if let Some(h) = self.held.as_mut()
            && h.id != id
        {
            h.used = true;
        }
    }

    /// Resolve a release. See [`Release`].
    pub fn release(&mut self, id: i32) -> Release<V> {
        match self.held {
            Some(h) if h.id == id => {
                self.held = None;
                Release {
                    was_held: true,
                    restore: h.used.then_some(h.restore),
                }
            }
            _ => Release {
                was_held: false,
                restore: None,
            },
        }
    }

    /// Drop any hold without restoring — for layout switches and hides,
    /// where the view is being replaced anyway.
    pub fn clear(&mut self) {
        self.held = None;
    }
}

#[cfg(test)]
mod held_tests {
    use super::*;

    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    enum V {
        Base,
        Shift,
    }

    #[test]
    fn hold_then_other_finger_types_springs_back() {
        let mut h = HeldModifier::new();
        assert!(h.press(1, V::Base));
        h.note_tap(2); // a second finger typed a letter
        let r = h.release(1);
        assert!(r.was_held);
        assert_eq!(r.restore, Some(V::Base), "used hold must restore the view");
    }

    #[test]
    fn plain_tap_on_the_modifier_still_latches() {
        // No second finger: the press already switched the view, and the
        // release must NOT undo it — this is the ordinary tap-to-latch,
        // and getting it wrong turns Shift into a no-op.
        let mut h = HeldModifier::new();
        h.press(1, V::Base);
        let r = h.release(1);
        assert!(r.was_held, "its own release tap is still suppressed");
        assert_eq!(r.restore, None, "unused hold must leave the view latched");
    }

    #[test]
    fn the_holding_fingers_own_tap_does_not_count_as_use() {
        let mut h = HeldModifier::new();
        h.press(7, V::Base);
        h.note_tap(7); // same finger — e.g. its own release-tap dispatch
        assert_eq!(h.release(7).restore, None);
    }

    #[test]
    fn releasing_an_unrelated_finger_changes_nothing() {
        let mut h = HeldModifier::new();
        h.press(1, V::Base);
        let r = h.release(2);
        assert!(!r.was_held, "an unrelated finger must not be suppressed");
        assert_eq!(r.restore, None);
        assert!(h.is_held(), "the real hold survives");
    }

    #[test]
    fn a_second_press_does_not_replace_the_first() {
        let mut h = HeldModifier::new();
        assert!(h.press(1, V::Base));
        assert!(!h.press(2, V::Shift), "two fingers on Shift is one hold");
        // The original finger still owns it.
        assert!(!h.release(2).was_held);
        assert!(h.release(1).was_held);
    }

    #[test]
    fn clear_drops_the_hold_without_restoring() {
        let mut h = HeldModifier::new();
        h.press(1, V::Base);
        h.note_tap(2);
        h.clear();
        assert!(!h.is_held());
        assert_eq!(h.release(1).restore, None);
    }
}
