//! Gesture recognizer: translates low-level `TouchEvent`s into high-level
//! `Gesture`s. Tap, long-press, drag, swipe-type. Multi-touch aware.
//!
//! No coordinates-to-key mapping happens here — `GestureEngine` produces
//! gestures relative to (surface x, y); the caller hit-tests once at
//! `touch_down` and again in `Gesture::Tap`.
//!
//! Three behaviors this module is careful about:
//!
//! - A touch point that moves **away** from its initial key during the
//!   long-press window *cancels* the long-press (matches mobile UX).
//! - The **40 px / 400 ms** thresholds: keep them in sync with the
//!   rendering code's trail display.
//! - Once a touch point crosses the swipe threshold we do not ever fall back
//!   to tap — swipe recognizers hate ambiguity.

pub mod swipe;
pub mod tap;

pub use swipe::{SwipePath, SwipePoint};
pub use tap::TapRecognizer;

/// Phase of a low-level touch event.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum TouchPhase {
    /// Finger lands.
    Down,
    /// Finger moves.
    Motion,
    /// Finger lifts.
    Up,
    /// Compositor pulled the grab away.
    Cancel,
}

/// Wire-level touch event (already translated to surface coordinates).
#[derive(Debug, Copy, Clone)]
pub struct TouchEvent {
    /// Unique id assigned by the compositor.
    pub id: i32,
    /// `wl_touch::*` phase.
    pub phase: TouchPhase,
    /// Surface-local x, in pixels.
    pub x: f32,
    /// Surface-local y, in pixels.
    pub y: f32,
    /// Compositor-supplied millisecond timestamp.
    pub time_ms: u64,
}

/// High-level gesture emitted by the recognizer. Many events fold into one.
#[derive(Debug, Clone)]
pub enum Gesture {
    /// Single-finger tap at `(x,y)`.
    Tap {
        /// Touch id.
        id: i32,
        /// Surface x.
        x: f32,
        /// Surface y.
        y: f32,
        /// Time.
        time_ms: u64,
    },
    /// Long press — finger held still beyond the 400 ms threshold.
    LongPress {
        /// Touch id.
        id: i32,
        /// Surface x.
        x: f32,
        /// Surface y.
        y: f32,
        /// Time.
        time_ms: u64,
    },
    /// Swipe finished; the path can be scored into a word.
    Swipe(SwipePath),
    /// Used for rendering a live preview of a swipe in progress.
    SwipeInProgress(SwipePath),
    /// Touch was cancelled by the compositor; caller should drop any
    /// in-progress visuals.
    Cancel {
        /// Touch id.
        id: i32,
    },
}

/// Millimetric thresholds. Exposed for tests.
pub mod thresholds {
    /// Movement in pixels beyond which a tap becomes a swipe.
    pub const SWIPE_PX: f32 = 40.0;
    /// Milliseconds of stillness after `Down` that elevates tap → long-press,
    /// unless [`super::GestureEngine::set_long_press_ms`] says otherwise.
    pub const LONG_PRESS_MS: u64 = 400;
    /// The shortest and the longest long press a deployment may choose
    /// ([`super::GestureEngine::set_long_press_ms`]): shorter, and a tap
    /// that lingers opens a menu; longer, and holding a key seems to do
    /// nothing.
    pub const LONG_PRESS_RANGE_MS: std::ops::RangeInclusive<u64> = 100..=2000;
    /// Max movement during the long-press window (jitter).
    pub const LONG_PRESS_SLOP_PX: f32 = 10.0;
}

/// The recognizer. Instantiate once; call `feed` for each `TouchEvent`; drain
/// via `take_gestures`.
pub struct GestureEngine {
    active: Vec<Track>,
    emitted: Vec<Gesture>,
    swipe_enabled: bool,
    /// Multiplier applied to the distance thresholds, matching the buffer
    /// scale of the surface feeding this engine.
    ///
    /// The thresholds below are LOGICAL distances — they describe how far a
    /// finger travelled, which is a property of the human, not of the
    /// panel's pixel density. The daemon scales input coordinates into
    /// buffer space before feeding them here (one conversion point, so the
    /// hit-test grid and the events agree), which would silently halve
    /// every threshold on a scale-2 screen: a 40 px swipe would trigger
    /// after 20 logical px. Scaling the thresholds by the same factor keeps
    /// the gesture feel identical across densities.
    coord_scale: f32,
    /// How long a still finger is held before it is a long press
    /// ([`thresholds::LONG_PRESS_MS`] unless set).
    long_press_ms: u64,
}

#[derive(Debug)]
struct Track {
    id: i32,
    start_x: f32,
    start_y: f32,
    start_ms: u64,
    last_x: f32,
    last_y: f32,
    last_ms: u64,
    kind: TrackKind,
    swipe: SwipePath,
    long_press_fired: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum TrackKind {
    Pending,
    Swiping,
    /// Moved off the origin key but hasn't crossed the swipe threshold.
    DraggingPending,
}

impl GestureEngine {
    /// Construct a recognizer. `swipe_enabled=false` makes it never emit
    /// swipes — use on layouts where swipe doesn't apply (IME, numeric, emoji).
    #[must_use]
    pub fn new(swipe_enabled: bool) -> Self {
        Self {
            active: Vec::new(),
            emitted: Vec::new(),
            swipe_enabled,
            coord_scale: 1.0,
            long_press_ms: thresholds::LONG_PRESS_MS,
        }
    }

    /// How long a still finger is held before it is a long press, in
    /// milliseconds, kept within [`thresholds::LONG_PRESS_RANGE_MS`]: a
    /// user's choice (a slower hand, or a faster one).
    pub fn set_long_press_ms(&mut self, ms: u64) {
        self.long_press_ms = ms.clamp(
            *thresholds::LONG_PRESS_RANGE_MS.start(),
            *thresholds::LONG_PRESS_RANGE_MS.end(),
        );
    }

    /// How long a still finger is held before it is a long press
    /// ([`Self::set_long_press_ms`]), for a caller that arms a timer for it.
    #[must_use]
    pub fn long_press_ms(&self) -> u64 {
        self.long_press_ms
    }

    /// Tell the engine what scale its input coordinates are in, so the
    /// distance thresholds stay logical. See `coord_scale`.
    pub fn set_coord_scale(&mut self, scale: f32) {
        self.coord_scale = if scale > 0.0 { scale } else { 1.0 };
    }

    /// A distance threshold in the coordinate space the events arrive in.
    fn px(&self, logical: f32) -> f32 {
        logical * self.coord_scale
    }

    /// The physical pixels its input coordinates have to the logical one
    /// (`set_coord_scale`): for a caller measuring finger travel too.
    #[must_use]
    pub fn coord_scale(&self) -> f32 {
        self.coord_scale
    }

    /// Flip swipe enablement (e.g. when the user switches layouts).
    pub fn set_swipe_enabled(&mut self, enabled: bool) {
        self.swipe_enabled = enabled;
        if !enabled {
            // Downgrade any in-progress swipes back to pending taps. This is
            // a rare edge case (user switches layout mid-swipe) and a Cancel
            // is the safest interpretation.
            for t in &mut self.active {
                if t.kind == TrackKind::Swiping {
                    self.emitted.push(Gesture::Cancel { id: t.id });
                    t.kind = TrackKind::Pending;
                }
            }
        }
    }

    /// Feed one touch event. Recognizer may emit any number of gestures;
    /// drain with `take_gestures`.
    pub fn feed(&mut self, ev: TouchEvent) {
        match ev.phase {
            TouchPhase::Down => self.on_down(ev),
            TouchPhase::Motion => self.on_motion(ev),
            TouchPhase::Up => self.on_up(ev),
            TouchPhase::Cancel => self.on_cancel(ev),
        }
    }

    /// Called periodically (or on frame) to check whether any active tracks
    /// have crossed the long-press threshold without moving.
    pub fn tick(&mut self, now_ms: u64) {
        // Same borrow reason as `on_motion`: resolve the scaled slop before
        // the loop takes `&mut self.active`.
        let slop_px = self.px(thresholds::LONG_PRESS_SLOP_PX);
        let long_press_ms = self.long_press_ms;
        for t in &mut self.active {
            if t.long_press_fired || t.kind != TrackKind::Pending {
                continue;
            }
            if now_ms.saturating_sub(t.start_ms) >= long_press_ms {
                let dx = t.last_x - t.start_x;
                let dy = t.last_y - t.start_y;
                if dx * dx + dy * dy <= slop_px * slop_px {
                    t.long_press_fired = true;
                    self.emitted.push(Gesture::LongPress {
                        id: t.id,
                        x: t.start_x,
                        y: t.start_y,
                        time_ms: now_ms,
                    });
                }
            }
        }
    }

    /// Take all currently buffered gestures.
    pub fn take_gestures(&mut self) -> Vec<Gesture> {
        std::mem::take(&mut self.emitted)
    }

    fn on_down(&mut self, ev: TouchEvent) {
        // Drop any stale track with the same id (shouldn't happen but be safe).
        self.active.retain(|t| t.id != ev.id);
        self.active.push(Track {
            id: ev.id,
            start_x: ev.x,
            start_y: ev.y,
            start_ms: ev.time_ms,
            last_x: ev.x,
            last_y: ev.y,
            last_ms: ev.time_ms,
            kind: TrackKind::Pending,
            swipe: SwipePath::new(ev.id),
            long_press_fired: false,
        });
    }

    fn on_motion(&mut self, ev: TouchEvent) {
        // Resolve the scaled thresholds and the swipe flag BEFORE taking the
        // mutable track borrow: both read `&self`, and the borrow below
        // lives until the end of the function.
        let swipe_px = self.px(thresholds::SWIPE_PX);
        let slop_px = self.px(thresholds::LONG_PRESS_SLOP_PX);
        let swipe_enabled = self.swipe_enabled;
        // Find + update the track, then decide what to emit without holding
        // the borrow across the push.
        let Some(t) = self.active.iter_mut().find(|t| t.id == ev.id) else {
            return;
        };
        t.last_x = ev.x;
        t.last_y = ev.y;
        t.last_ms = ev.time_ms;

        let dx = ev.x - t.start_x;
        let dy = ev.y - t.start_y;
        let dist2 = dx * dx + dy * dy;

        if swipe_enabled && dist2 > swipe_px * swipe_px {
            if t.kind != TrackKind::Swiping {
                t.kind = TrackKind::Swiping;
                t.swipe.push(SwipePoint {
                    x: t.start_x,
                    y: t.start_y,
                    t_ms: t.start_ms,
                });
            }
            t.swipe.push(SwipePoint {
                x: ev.x,
                y: ev.y,
                t_ms: ev.time_ms,
            });
            let path = t.swipe.clone();
            self.emitted.push(Gesture::SwipeInProgress(path));
        } else if t.kind == TrackKind::Pending && dist2 > slop_px * slop_px {
            t.kind = TrackKind::DraggingPending;
        }
    }

    fn on_up(&mut self, ev: TouchEvent) {
        let Some(pos) = self.active.iter().position(|t| t.id == ev.id) else {
            return;
        };
        let track = self.active.swap_remove(pos);
        // The `wl_touch.up` event carries NO coordinates (unlike down /
        // motion) — the protocol only gives us a time and an id. Callers
        // therefore can't supply a meaningful `ev.x`/`ev.y` for up and
        // tend to pass a stale surface-wide cursor position, which makes
        // a clean tap (down → up with no intervening motion) resolve at
        // the *previous* touch's location, the same key over and over.
        // Use the track's own last-known position instead:
        // `on_down` seeds it and `on_motion` maintains it, per touch id,
        // so it is always this finger's real release point.
        let (up_x, up_y) = (track.last_x, track.last_y);
        match track.kind {
            TrackKind::Swiping => {
                let mut path = track.swipe;
                path.push(SwipePoint {
                    x: up_x,
                    y: up_y,
                    t_ms: ev.time_ms,
                });
                self.emitted.push(Gesture::Swipe(path));
            }
            TrackKind::Pending | TrackKind::DraggingPending => {
                if track.long_press_fired {
                    return; // already emitted
                }
                // Emit a tap at *release* position — this is what the user
                // expects on mobile: small drags still tap the destination.
                self.emitted.push(Gesture::Tap {
                    id: ev.id,
                    x: up_x,
                    y: up_y,
                    time_ms: ev.time_ms,
                });
            }
        }
    }

    fn on_cancel(&mut self, ev: TouchEvent) {
        self.active.retain(|t| t.id != ev.id);
        self.emitted.push(Gesture::Cancel { id: ev.id });
    }

    /// Cancel every in-flight track. The Wayland `wl_touch.cancel`
    /// event has no id — the spec says "all currently active touch
    /// sequences on this `wl_touch` are cancelled" — so the daemon
    /// drains all known tracks at once instead of doing per-id
    /// bookkeeping. Without this, a `touch_cancel` mid-swipe (e.g. a
    /// surface re-arrangement) would leave the engine's `active`
    /// vector populated, and the next genuine `Down` could be
    /// misinterpreted as a continuation.
    pub fn cancel_all(&mut self) {
        for t in self.active.drain(..) {
            self.emitted.push(Gesture::Cancel { id: t.id });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(id: i32, phase: TouchPhase, x: f32, y: f32, t: u64) -> TouchEvent {
        TouchEvent {
            id,
            phase,
            x,
            y,
            time_ms: t,
        }
    }

    #[test]
    fn tap_then_release_emits_tap() {
        let mut e = GestureEngine::new(true);
        e.feed(ev(1, TouchPhase::Down, 10.0, 10.0, 0));
        e.feed(ev(1, TouchPhase::Up, 11.0, 11.0, 100));
        let g = e.take_gestures();
        assert_eq!(g.len(), 1);
        assert!(matches!(g[0], Gesture::Tap { .. }));
    }

    #[test]
    fn clean_tap_resolves_at_down_position_not_stale_up_coords() {
        // wl_touch.up carries no coordinates, so the daemon passes a
        // placeholder for the up event's x/y. A clean tap (down then up,
        // no motion) must resolve at the DOWN location, not whatever stale
        // value the caller supplies for up.
        let mut e = GestureEngine::new(true);
        e.feed(ev(1, TouchPhase::Down, 300.0, 50.0, 0));
        // Deliberately bogus up coordinates: the engine must ignore them.
        e.feed(ev(1, TouchPhase::Up, 999.0, 999.0, 80));
        let gs = e.take_gestures();
        assert_eq!(gs.len(), 1);
        match gs[0] {
            Gesture::Tap { x, y, .. } => {
                assert!(
                    (x - 300.0).abs() < f32::EPSILON,
                    "tap x = {x}, want the down x 300"
                );
                assert!(
                    (y - 50.0).abs() < f32::EPSILON,
                    "tap y = {y}, want the down y 50"
                );
            }
            ref other => panic!("expected Tap, got {other:?}"),
        }
    }

    #[test]
    fn drag_tap_resolves_at_last_motion_not_stale_up_coords() {
        // Small drags tap their destination: with a real motion, the tap
        // lands at the last motion point (still ignoring the coordinate-free up event).
        let mut e = GestureEngine::new(false); // swipe off → drag stays a tap
        e.feed(ev(1, TouchPhase::Down, 100.0, 50.0, 0));
        e.feed(ev(1, TouchPhase::Motion, 120.0, 55.0, 30));
        e.feed(ev(1, TouchPhase::Up, 999.0, 999.0, 60));
        let gs = e.take_gestures();
        match gs.iter().find(|g| matches!(g, Gesture::Tap { .. })) {
            Some(Gesture::Tap { x, y, .. }) => {
                assert!(
                    (x - 120.0).abs() < f32::EPSILON,
                    "tap x = {x}, want last motion x 120"
                );
                assert!(
                    (y - 55.0).abs() < f32::EPSILON,
                    "tap y = {y}, want last motion y 55"
                );
            }
            _ => panic!("expected a Tap at the last motion point"),
        }
    }

    #[test]
    fn long_still_press_emits_long_press() {
        let mut e = GestureEngine::new(true);
        e.feed(ev(1, TouchPhase::Down, 10.0, 10.0, 0));
        e.tick(500);
        e.feed(ev(1, TouchPhase::Up, 10.0, 10.0, 600));
        let gs = e.take_gestures();
        assert!(matches!(gs[0], Gesture::LongPress { .. }));
    }

    #[test]
    fn a_long_press_waits_as_long_as_it_is_set_to() {
        let mut e = GestureEngine::new(true);
        e.set_long_press_ms(700);
        assert_eq!(e.long_press_ms(), 700);
        e.feed(ev(1, TouchPhase::Down, 10.0, 10.0, 0));
        // Past the default, short of the setting: still a press.
        e.tick(500);
        assert!(e.take_gestures().is_empty());
        e.tick(700);
        assert!(matches!(e.take_gestures()[..], [Gesture::LongPress { .. }]));
        // Shorter: a press held 200 ms is a long one.
        let mut e = GestureEngine::new(true);
        e.set_long_press_ms(200);
        e.feed(ev(1, TouchPhase::Down, 10.0, 10.0, 0));
        e.tick(200);
        assert!(matches!(e.take_gestures()[..], [Gesture::LongPress { .. }]));
        // Kept within its range.
        e.set_long_press_ms(5);
        assert_eq!(e.long_press_ms(), *thresholds::LONG_PRESS_RANGE_MS.start());
        e.set_long_press_ms(60_000);
        assert_eq!(e.long_press_ms(), *thresholds::LONG_PRESS_RANGE_MS.end());
    }

    #[test]
    fn big_movement_becomes_swipe() {
        let mut e = GestureEngine::new(true);
        e.feed(ev(1, TouchPhase::Down, 0.0, 0.0, 0));
        for i in 1u8..=5 {
            e.feed(ev(
                1,
                TouchPhase::Motion,
                f32::from(i) * 15.0,
                0.0,
                u64::from(i) * 10,
            ));
        }
        e.feed(ev(1, TouchPhase::Up, 100.0, 0.0, 60));
        let gs = e.take_gestures();
        assert!(gs.iter().any(|g| matches!(g, Gesture::Swipe(_))));
        assert!(!gs.iter().any(|g| matches!(g, Gesture::Tap { .. })));
    }

    #[test]
    fn swipe_disabled_means_only_taps() {
        let mut e = GestureEngine::new(false);
        e.feed(ev(1, TouchPhase::Down, 0.0, 0.0, 0));
        e.feed(ev(1, TouchPhase::Motion, 100.0, 0.0, 50));
        e.feed(ev(1, TouchPhase::Up, 100.0, 0.0, 60));
        let gs = e.take_gestures();
        assert!(gs.iter().any(|g| matches!(g, Gesture::Tap { .. })));
        assert!(!gs.iter().any(|g| matches!(g, Gesture::Swipe(_))));
    }

    #[test]
    fn cancel_drops_gesture() {
        let mut e = GestureEngine::new(true);
        e.feed(ev(1, TouchPhase::Down, 0.0, 0.0, 0));
        e.feed(ev(1, TouchPhase::Cancel, 0.0, 0.0, 10));
        let gs = e.take_gestures();
        assert!(matches!(gs[0], Gesture::Cancel { .. }));
    }

    #[test]
    fn multi_touch_tracks_are_independent() {
        let mut e = GestureEngine::new(true);
        e.feed(ev(1, TouchPhase::Down, 0.0, 0.0, 0));
        e.feed(ev(2, TouchPhase::Down, 200.0, 0.0, 5));
        e.feed(ev(1, TouchPhase::Up, 0.0, 0.0, 100));
        e.feed(ev(2, TouchPhase::Up, 200.0, 0.0, 110));
        let gs = e.take_gestures();
        assert_eq!(
            gs.iter()
                .filter(|g| matches!(g, Gesture::Tap { .. }))
                .count(),
            2
        );
    }
}
