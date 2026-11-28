//! Touches: what a tap, a hold, a drag and a key-repeat tick *do* to the
//! keyboard. `osk_core::gesture` classifies a path into a tap, swipe or
//! long press; these methods turn that verdict into keystrokes, view
//! switches and popups. The swipe trail's animation is the platform's.

// This module is an extension of `session` rather than a peer: the names
// it needs are exactly the ones the engine is made of.
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::cast_possible_truncation, // surface-pixel coordinate math throughout,
    clippy::cast_possible_wrap,       // bounded by panel dimensions (≤ a few thousand px)
    clippy::cast_sign_loss,           // and clamped before indexing
    clippy::cast_precision_loss
)]

use super::session::*;
use crate::action::{Action, Timer};
use crate::geometry::{EMOJI_STRIP_SLOTS, SUGGEST_HEIGHT};
use crate::keys::key_label_is;
use crate::{LOG_TARGET, logged};
use osk_core::gesture::{Gesture, TouchEvent, TouchPhase};
use osk_core::ime::KeyEvent;
use osk_core::layout::{KeyAction, KeyOutput, ViewId};

/// A repeatable key held down. The compositor's keyboard
/// autorepeat doesn't drive `zwp_virtual_keyboard_v1`, so the OSK runs
/// its own: `500 ms` delay then `30 ms` interval while the finger stays
/// on the key. Backspace/space/enter and plain character keys repeat;
/// keys with a `long_press` menu, modifiers/switches, and IME
/// composition do not.
pub(crate) struct RepeatState {
    /// Touch id that started the hold, so `up`/`motion` for other
    /// fingers don't disturb it.
    id: i32,
    /// Surface-space position of the held key — the repeat re-runs the
    /// tap here, and a `motion` far from it cancels.
    x: f32,
    y: f32,
    /// Whether the timer has fired at least once. `up` suppresses the
    /// release tap when true (the key was already delivered by repeat).
    fired: bool,
    /// Monotonic timestamp handed to each synthetic re-tap; bumped by the
    /// repeat interval per fire so the keycode events don't share one.
    next_time: u64,
}

/// Held-key repeat cadence: delay before the first repeat, then
/// the steady interval. Compositor autorepeat is unreliable over
/// `virtual-keyboard`, so the OSK owns this.
const REPEAT_DELAY_MS: u64 = 500;
const REPEAT_INTERVAL_MS: u64 = 30;
/// Sliding this far (px) from the held key cancels its repeat — the
/// finger is moving to another key or starting a swipe.
const REPEAT_MOVE_CANCEL: f32 = 25.0;

/// A finger on the space bar or on Backspace, which may slide.
///
/// Along the space bar it moves the caret: once it has gone [`SLIDE_START_PX`] sideways the caret moves a
/// character that way, and one more for every [`SLIDE_STEP_PX`] after, the
/// arrow keys pressed for it, and lifting the finger types no space.
///
/// Left from Backspace it deletes words: once it has gone [`SLIDE_START_PX`] left the word before the caret
/// goes, and one more for every [`WORD_STEP_PX`] after; sliding back
/// right puts the last ones back, and lifting the finger deletes nothing
/// more, the strip offering what went back ([`Engine::offer_deletion_undo`]).
/// Only where the engine knows the text before the caret.
///
/// Until then it is a press of its key like any other.
pub(crate) struct CaretSlide {
    /// The finger.
    id: i32,
    /// Where it went down, surface-local.
    x: f32,
    y: f32,
    /// Where the caret last moved, or the last word went, once the finger
    /// slides.
    at: Option<f32>,
    /// The key it is on.
    kind: SlideKind,
    /// What a slide from Backspace deleted, a word at a time, the latest
    /// last: what sliding back puts back first.
    deleted: Vec<String>,
}

/// What a sliding finger does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlideKind {
    /// On the space bar: it moves the caret.
    Caret,
    /// On Backspace: it deletes words.
    Delete,
}

/// How far (logical px) a finger goes sideways on the space bar before the
/// caret moves: past the 25 that stop the bar's repeat, short of the 40
/// that make a glide, so a slide never draws one.
const SLIDE_START_PX: f32 = 30.0;
/// How far (logical px) a slide goes for each further character.
const SLIDE_STEP_PX: f32 = 12.0;
/// How far (logical px) a slide from Backspace goes for each further word.
const WORD_STEP_PX: f32 = 24.0;
/// The arrow keys a slide presses (evdev codes), which the platforms
/// already map: Left, Right.
const KEY_LEFT: u32 = 105;
const KEY_RIGHT: u32 = 106;

impl Engine {
    /// Handle a single tap at (x, y) surface-local pixels. Returns true if
    /// a key was dispatched (either as a commit or as a view/layout change).
    #[allow(clippy::too_many_lines)] // priority-ordered dispatch: popup → strip → keys
    pub(crate) fn handle_tap(&mut self, x: f32, y: f32, time_ms: u64) -> bool {
        // Variant popup takes absolute priority — if one's open, every
        // subsequent tap either commits from it (if inside the strip) or
        // dismisses it (if outside). Either way, the keyboard tap is
        // consumed this iteration.
        if self.variant_popup.is_some() {
            // An ANCHORED popup floats above its key, so its hit region
            // is that rect — not the strip. Resolved through the same
            // `popup_geometry` the painter uses, so a tap cannot land
            // somewhere the popup was not drawn.
            if let Some(anchor) = self.popup_anchor {
                let alts = self.variant_popup.take().unwrap_or_default();
                self.popup_anchor = None;
                #[allow(clippy::cast_precision_loss)]
                let rect = self.key_rect_active(anchor.0, anchor.1).map(|rc| {
                    (
                        rc.x(),
                        rc.y() + SUGGEST_HEIGHT as f32,
                        rc.width(),
                        rc.height(),
                    )
                });
                #[allow(clippy::cast_precision_loss)]
                if let Some(rect) = rect
                    && let Some(g) = crate::geometry::popup_geometry(
                        rect,
                        alts.len(),
                        self.active_width() as f32,
                        self.active_height() as f32,
                    )
                    && let Some(slot) = crate::geometry::popup_slot_at(&g, x, y, alts.len())
                    && let Some(alt) = alts.get(slot)
                {
                    log::info!(target: LOG_TARGET,
                        "osk_daemon: popup pick slot={slot} → {}",
                        logged(alt, self.content_sensitive)
                    );
                    self.commit_pick(&alt.clone(), time_ms);
                    self.taps_committed += 1;
                }
                // A tap outside the popup dismisses it and is consumed —
                // the same rule the strip version uses, so a stray tap
                // never both dismisses and types.
                self.note_full_repaint();
                self.redraw();
                return true;
            }
            if y >= 0.0 && y < SUGGEST_HEIGHT as f32 {
                let popup = self.variant_popup.take().unwrap();
                // The strip's menu for a word: a tap on it blocks the word.
                if let Some(word) = self.strip_menu.take() {
                    if crate::geometry::strip_slot_at(
                        x,
                        self.active_width(),
                        popup.len(),
                        popup.len(),
                    )
                    .is_some()
                    {
                        self.block_word(&word);
                    }
                    self.note_full_repaint();
                    self.redraw();
                    return true;
                }
                // Layout picker: same popup, different meaning for a tap.
                if let Some(ids) = self.layout_popup_ids.take() {
                    if let Some(slot) =
                        crate::geometry::strip_slot_at(x, self.active_width(), ids.len(), ids.len())
                        && let Some(id) = ids.get(slot).cloned()
                    {
                        log::info!(target: LOG_TARGET, "osk_daemon: layout picker slot={slot} → {id:?}");
                        if id != self.layout.id
                            && let Some(def) = self.catalog.get(&id).cloned()
                        {
                            self.switch_layout_to(def);
                        }
                    }
                    self.redraw();
                    return true;
                }
                // No `is_empty` guard: `strip_slot_at` returns None for
                // zero entries, so an empty popup falls through here.
                if let Some(slot) =
                    crate::geometry::strip_slot_at(x, self.active_width(), popup.len(), popup.len())
                    && let Some(alt) = popup.get(slot)
                {
                    log::info!(target: LOG_TARGET,
                        "osk_daemon: variant pick slot={slot} → {}",
                        logged(alt, self.content_sensitive)
                    );
                    self.commit_pick(&alt.clone(), time_ms);
                    self.taps_committed += 1;
                }
                self.redraw();
                return true;
            }
            // Tap outside the strip: dismiss + re-dispatch this tap.
            self.variant_popup = None;
            self.layout_popup_ids = None;
            self.strip_menu = None;
            self.popup_anchor = None;
        }
        // Prediction / recents strip takes priority — taps in the top
        // SUGGEST_HEIGHT rows commit a word or recent emoji. Below that,
        // shift y into the keyboard-local coord space used by the cache.
        if let Some(slot) = self.suggestion_slot_at(x, y) {
            // Autocorrect undo chip: a tap on the strip while it shows the
            // chip reverts the last correction instead of committing. Only
            // while it shows it: an armed undo must never take over a tap on
            // another strip.
            if self.shows_undo_chip()
                && let Some(undo) = self.autocorrect_undo.take()
            {
                self.revert_autocorrect(&undo);
                self.suggestions.clear();
                self.redraw();
                return true;
            }
            // Or the text just copied: it is pasted.
            if self.shows_paste_chip()
                && let Some(text) = self.clipboard.offer.take()
            {
                self.clipboard.mark_used();
                if self.restore_text(&text) {
                    log::info!(target: LOG_TARGET,
                        "osk_daemon: pasted {} character(s) from the strip",
                        text.chars().count()
                    );
                }
                self.suggestions.clear();
                self.redraw();
                return true;
            }
            // Or what a slide from Backspace deleted: it is typed back.
            if self.shows_undo_chip()
                && let Some(text) = self.deletion_undo.take()
            {
                self.out.push(Action::CancelTimer(Timer::AutocorrectUndo));
                if self.restore_text(&text) {
                    log::info!(target: LOG_TARGET, "osk_daemon: backspace slide undone");
                }
                self.suggestions.clear();
                self.redraw();
                return true;
            }
            // Swipe alternates: the strip is showing the candidates
            // for a word that is ALREADY in the client, so a tap replaces
            // it rather than committing another word after it.
            if let Some(committed) = self.swipe_alternates.clone() {
                // Do NOT take() the offer here. An earlier version did, and
                // then called dismiss_swipe_alternates() to cancel the
                // timer — but dismiss only clears the strip when the offer
                // is still set, so the strip kept showing the candidates
                // with no offer behind them. The next tap on it fell
                // through to the ordinary prediction branch and *appended*
                // a second word instead of replacing ("there three ").
                //
                // Keeping the offer live is also better behaviour: the
                // candidate list is what the swipe matched, so a second
                // thought can override again. Only the word currently in
                // the client changes, and the window restarts from this tap.
                match self.suggestions.get(slot).cloned() {
                    Some(pick) if pick == committed => {
                        log::info!(target: LOG_TARGET,
                            "osk_daemon: swipe alternate slot={slot} is the committed word — no change"
                        );
                    }
                    Some(pick) => {
                        log::info!(target: LOG_TARGET,
                            "osk_daemon: swipe alternate slot={slot} → {} (replacing {})",
                            logged(&pick, false),
                            logged(&committed, false)
                        );
                        let after = self.space_after(&committed);
                        if self.replace_committed_word(&committed, &pick, after) {
                            self.swipe_alternates = Some(pick);
                        }
                    }
                    // Unreachable: `suggestion_slot_at` bounds-checks the
                    // slot against `suggestions`. Belt and braces.
                    None => {}
                }
                self.arm_swipe_alt_expiry();
                self.redraw();
                return true;
            }
            // CJK candidate selection: while composing, the strip shows
            // the composer's candidates and a tap picks one; after a
            // commit, the next words a composer offers, which a tap types.
            if self.composer_strip() {
                let resp = self.ime.as_mut().expect("ime present").feed_candidate(slot);
                self.apply_ime_response(&resp);
                self.redraw();
                return true;
            }
            let word = self.suggestions[slot].clone();
            log::info!(target: LOG_TARGET,
                "osk_daemon: suggestion tap slot={slot} word={}",
                logged(&word, false)
            );
            // That word is in: offer what comes after it.
            if self.commit_suggestion(&word) {
                self.refresh_suggestions();
            }
            self.redraw();
            return true;
        }
        // Emoji picker top strip: recents, or the search box + ranked
        // results while searching. Tapping a glyph commits it. Slot
        // geometry mirrors `draw_recents_strip` (equal slots, capped).
        if self.layout.id == "emoji" && y >= 0.0 && y < SUGGEST_HEIGHT as f32 {
            let items = self.emoji_strip_items();
            if !items.is_empty() {
                let slots = items.len().min(EMOJI_STRIP_SLOTS);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let slot = (x / (self.active_width() as f32 / slots as f32)) as usize;
                // While searching, slot 0 is the (non-tappable) query box;
                // results start at slot 1 and index into `emoji_hits`.
                let glyph = if self.emoji_search.is_some() {
                    slot.checked_sub(1)
                        .and_then(|i| self.emoji_hits.get(i))
                        .cloned()
                } else {
                    items.get(slot).cloned()
                };
                if let Some(g) = glyph {
                    log::info!(target: LOG_TARGET, "osk_daemon: emoji strip tap slot={slot} → {g:?}");
                    self.commit_output(&KeyOutput::Text { text: g }, time_ms);
                    self.redraw();
                    return true;
                }
            }
        }
        let kb_y = y - SUGGEST_HEIGHT as f32;
        // Whatever the tap recorded for the corrector (`tap_key`) lasts as
        // long as its dispatch: nothing typed after it has its position.
        let handled = self.tap_key(x, kb_y, time_ms);
        self.tap_at = None;
        handled
    }

    /// A letter picked from a long press, typed as a tap would type it: on
    /// a layout that composes, through its composer (Vai's ŋ goes on
    /// composing the word, a Vai full stop ends it first), where it had gone
    /// past the word composing and landed before it; elsewhere as its key
    /// would type it.
    fn commit_pick(&mut self, alt: &KeyOutput, time_ms: u64) {
        if let KeyOutput::Text { text } = alt
            && let Some(ime) = self.ime.as_mut()
            && !text.is_empty()
            && text.chars().count() <= 4
        {
            let ev = KeyEvent {
                text: text.clone(),
                shift: false,
                time_ms,
            };
            let resp = ime.feed_key(&ev);
            self.apply_ime_response(&resp);
            return;
        }
        self.commit_output(alt, time_ms);
    }

    /// Feed what a key just typed into the auto-caps tail and re-evaluate
    /// for the next character — this is what makes ". " arm Shift for
    /// clients that never send `surrounding_text`. Keycode output is read
    /// back through the uploaded keymap: Latin letters and the full stop
    /// both go out as key codes, so a Text-only tail would miss the
    /// sentence end entirely.
    fn feed_caps_tail(&mut self, output: &KeyOutput, was_shifted: bool) {
        let by_rules = std::mem::take(&mut self.typed_by_rules);
        if !self.config.auto_capitalize {
            return;
        }
        // The text rules typed something else in the key's place (`. `
        // where the space a strip word typed was): what is before the caret
        // says what was typed.
        if by_rules && let Some(before) = self.before_caret.clone() {
            self.apply_auto_caps(&before);
            return;
        }
        let typed: Option<String> = match output {
            KeyOutput::Text { text } => Some(text.clone()),
            KeyOutput::Keycode { code } => self.char_for(*code, was_shifted).map(String::from),
            _ => None,
        };
        if let Some(typed) = typed {
            let mut tail = std::mem::take(&mut self.caps_tail);
            tail.push_str(&typed);
            self.apply_auto_caps(&tail);
        }
    }

    /// A tap on the keyboard below the strip, at `(x, kb_y)` in keyboard
    /// coordinates: the key under it is pressed.
    fn tap_key(&mut self, x: f32, kb_y: f32, time_ms: u64) -> bool {
        let Some(hit) = self.hit_test_active(x, kb_y) else {
            log::debug!(target: LOG_TARGET, "osk_daemon: tap at ({x:.1}, {kb_y:.1}) below the strip hit nothing");
            return false;
        };
        // The tapped tile may flash for feedback: the platform's choice
        // (`--press-feedback`); touchscreen kiosks want it, VNC-over-cursor
        // sessions have the cursor as feedback.
        self.out.push(Action::KeyPressed {
            row: hit.row,
            col: hit.col,
        });
        // Pull label / output / action from the *current* view — the one we
        // rendered into the SHM buffer — so what the user sees is what gets
        // dispatched.
        let Some((label, output, action)) = self
            .layout
            .view(self.current_view)
            .and_then(|v| v.rows.get(hit.row))
            .and_then(|r| r.keys.get(hit.col))
            .map(|k| (k.label.clone(), k.output.clone(), k.action))
        else {
            return false;
        };
        // Where the finger landed, for the corrector, with the view it was
        // on and the letter of the key: only that letter, typed on the view
        // the corrector measures, keeps the position.
        self.tap_at = Some(crate::text::TapAt {
            at: osk_core::prediction::correct::Pt { x, y: kb_y },
            view: self.current_view,
            key: osk_core::prediction::correct::key_letter(&label)
                .map(osk_core::prediction::correct::lower),
        });
        log::info!(target: LOG_TARGET,
            "osk_daemon: tap → {} view={:?} action={:?} (row={}, col={})",
            logged(&label, self.content_sensitive),
            self.current_view,
            action,
            hit.row,
            hit.col
        );
        self.taps_committed += 1;
        // Tell any connected AT-SPI consumers (screen readers) what
        // the user just hit. Best-effort; no-op if the a11y bus
        // wasn't running at daemon start.
        self.out.push(Action::KeyTapped(label.clone()));

        // The clipboard panel's keys are its own: a clip, the way back,
        // Clear.
        if self.panel_tap(hit.row, hit.col, time_ms) {
            self.redraw();
            return true;
        }

        // Actions come first — they either change OSK state (shift, view,
        // layout) or emit a well-known keycode (backspace, enter, space).
        // If a key has BOTH an action and an output (e.g. space has both a
        // keycode 57 and action=space) the action wins so we don't double-type.
        if let Some(act) = action {
            if !self.action_to_composer(act, time_ms) {
                self.apply_action(act, time_ms);
            }
            return true;
        }

        // Emoji search: in the Search view, letter/space taps build the
        // query string (re-ranking the results strip) rather than
        // committing text to the focused field.
        if self.current_view == ViewId::Search
            && self.emoji_search.is_some()
            && let KeyOutput::Text { text } = &output
        {
            if let Some(q) = self.emoji_search.as_mut() {
                q.push_str(text);
            }
            self.update_emoji_hits();
            self.redraw();
            return true;
        }

        // IME layouts (cn-pinyin, jp-romaji, kr-2set) feed text-producing
        // taps into their composer and emit preedit / commit / candidates
        // via input-method-v2 rather than synthesizing raw keycodes. The
        // label is what the user sees on the key, and for Pinyin/Kana
        // that IS the latin letter being typed; for Hangul it's a jamo.
        if self.ime.is_some() && !label.is_empty() && label.chars().count() <= 4 {
            let ev = KeyEvent {
                text: label.clone(),
                shift: false,
                time_ms,
            };
            let resp = self.ime.as_mut().expect("ime present").feed_key(&ev);
            self.apply_ime_response(&resp);
            // One-shot shift here too (as for a key typed directly, below):
            // a capital from a composer's Shift view (Ge'ez's ejective T, a
            // transliteration's capital) is one key, and the letters' view
            // comes back.
            if self.current_view == ViewId::Shift
                && !self.held_shift.is_held()
                && !self.shift_locked
            {
                self.switch_view(ViewId::Base);
            }
            // apply_ime_response only marks the strip dirty; the strip
            // won't repaint until something calls redraw. The predict
            // worker (which drives the strip for Latin layouts) isn't in
            // this path, so repaint here or the CJK candidate bar never
            // appears while composing.
            self.redraw();
            if self.config.exit_after_first {
                self.out.push(Action::Exit);
            }
            return true;
        }

        let was_shifted = self.current_view == ViewId::Shift;
        self.commit_output(&output, time_ms);
        // What it typed, which a space after it follows (the double-space
        // full stop's word end, where the text is not known).
        self.last_typed = match &output {
            KeyOutput::Text { text } => text.chars().last(),
            KeyOutput::Keycode { code } => self.char_for(*code, was_shifted),
            _ => None,
        };
        // ORDER MATTERS. The one-shot unshift below consumes the Shift
        // that applied to the character just typed; auto-caps then
        // decides about the NEXT one. Run them the other way round and
        // auto-caps arms Shift only for the unshift to clear it again
        // one line later, which looks exactly like the feature not
        // working.
        // One-shot shift: a tap on Shift arms it for exactly one
        // character, and committing that character disarms it.
        //
        // `osk_core::ModifierState` has always modelled it this way —
        // `e2e_us_shift_latch_then_q_still_keycode_but_state_clears`
        // asserts `shift_active()` goes false after the letter — but the
        // daemon's *view* did not follow, so the keyboard stayed on the
        // Shift page and every subsequent letter came out capitalised.
        // Two representations of "shift is on" and only one of them
        // cleared. Holding Shift with a second finger is unaffected:
        // that path is `held_shift`, and it springs back on release.
        if self.current_view == ViewId::Shift && !self.held_shift.is_held() && !self.shift_locked {
            self.switch_view(ViewId::Base);
        }
        self.feed_caps_tail(&output, was_shifted);
        // A letter tap may have updated the suggestion buffer — repaint
        // the strip so the user sees fresh candidates. Cheap: one 1280×44
        // region + the usual keyboard draw.
        if self.layout.prediction_enabled {
            self.redraw();
        }
        if self.config.exit_after_first {
            self.out.push(Action::Exit);
        }
        true
    }

    /// Run the core swipe matcher over the tile geometry we just
    /// painted and commit the top-1 word as if the user had tapped a
    /// suggestion. Falls through to no-op when the layout disables
    /// swipe or the matcher produces no candidates.
    pub(crate) fn commit_swipe(&mut self, path: &osk_core::gesture::SwipePath) {
        if !self.layout.swipe_enabled {
            return;
        }
        // A glide resolves to a DICTIONARY word, which is never what a
        // password field wants, and the match would be drawn in the strip.
        if self.content_sensitive {
            return;
        }
        let Some(dict) = &self.predict_dict else {
            return;
        };
        // KeyGrid adapter: walk the cached rects, match letter-labelled
        // keys to the centre of the rendered tile. Shifted by SUGGEST_HEIGHT
        // since the path's y coordinate is surface-local.
        #[allow(clippy::items_after_statements)] // kept next to its single use
        struct CacheGrid<'a> {
            cache: &'a crate::geometry::KeyboardLayoutCache,
            layout: &'a osk_core::layout::LayoutDef,
            view_id: ViewId,
            y_off: f32,
        }
        #[allow(clippy::items_after_statements)] // kept next to its single use
        impl osk_core::swipe::KeyGrid for CacheGrid<'_> {
            fn center(&self, letter: char) -> Option<osk_core::swipe::Pt> {
                let view = self.layout.view(self.view_id)?;
                for (ri, ci, rect) in self.cache.rects() {
                    let key = view.rows.get(ri).and_then(|r| r.keys.get(ci))?;
                    if key_label_is(&key.label, letter) {
                        return Some(osk_core::swipe::Pt {
                            x: rect.x() + rect.width() / 2.0,
                            y: rect.y() + rect.height() / 2.0 + self.y_off,
                        });
                    }
                }
                None
            }
        }
        // The glide happened on one screen; match it against that
        // screen's key centres.
        let cache = self.key_cache();
        let grid = CacheGrid {
            cache: &cache,
            layout: &self.layout,
            view_id: self.current_view,
            #[allow(clippy::cast_precision_loss)]
            y_off: SUGGEST_HEIGHT as f32,
        };
        // Box<dyn Dictionary> doesn't itself impl Dictionary; deref
        // once so match_swipe's generic bound resolves against the
        // trait-implementing type underneath.
        // Without IM-v2 the word is typed key by key: only what the
        // uploaded keymap can type whole, in the case it will be committed
        // in, is a candidate. Asked for more, to keep three.
        let typed_by_im = self.typed_by_im();
        let mut cands =
            osk_core::swipe::match_swipe(path, &grid, &**dict, if typed_by_im { 3 } else { 9 });
        if !typed_by_im {
            cands.retain(|c| self.can_type(&self.cased(&c.word)));
            cands.truncate(3);
        }
        let Some(top) = cands.first() else {
            log::info!(target: LOG_TARGET, "osk_daemon: swipe matched no word");
            return;
        };
        log::info!(target: LOG_TARGET, "osk_daemon: swipe → {}", logged(&top.word, false));
        // `commit_suggestion` takes care of deleting any partial typed
        // prefix + emitting the word+space.
        // Cased at the point of commit, not just where the strip is
        // drawn — see `cased`.
        // After a hyphen or an apostrophe the user typed (`anak-`, `Tom'`),
        // the glided word goes on from it: committed as the rest of that
        // word, never in place of it.
        let prefix = if self
            .current_word
            .ends_with(['-', '\'', '\u{2019}', '\u{2010}', '\u{2011}'])
        {
            self.current_word.clone()
        } else {
            String::new()
        };
        let word = format!("{prefix}{}", self.cased(&self.usual(&top.word)));
        let alts: Vec<String> = cands
            .iter()
            .map(|c| format!("{prefix}{}", c.word))
            .collect();
        // A glide retires an undo chip, as any typing does: its alternates
        // must not share the strip with an armed undo.
        self.drop_autocorrect_undo();
        if !self.commit_suggestion(&word) {
            return;
        }
        // The runner-ups stay on the strip so a wrong
        // top-1 can be overridden. `commit_suggestion` just cleared the
        // strip, so this has to come after it.
        self.offer_swipe_alternates(word, alts);
    }

    /// Arm held-key repeat if `down` landed on a repeatable key.
    /// No-op on the strip, during IME composition, for keys with a
    /// `long_press` menu (those open the variant popup on release, during
    /// composition too: a pick goes through the composer), and for
    /// modifier/switch keys — they keep their existing hold semantics.
    pub(crate) fn maybe_arm_repeat(&mut self, id: i32, x: f32, y: f32, time_ms: u64) {
        self.cancel_repeat(); // at most one active repeat
        if y < SUGGEST_HEIGHT as f32 {
            // A word on the strip may be held for its menu.
            if self.strip_word_at(x, y).is_some() {
                self.arm_longpress_tick(time_ms);
            }
            return;
        }
        let Some(hit) = self.hit_test_active(x, y - SUGGEST_HEIGHT as f32) else {
            return;
        };
        let Some(key) = self
            .layout
            .view(self.current_view)
            .and_then(|v| v.rows.get(hit.row))
            .and_then(|r| r.keys.get(hit.col))
        else {
            return;
        };
        if !key.long_press.is_empty() {
            // Variant-menu key: poll for a long-press instead of
            // repeating — but only when the gesture is enabled. With
            // `--long-press-alternates` off (the default) these keys
            // behave like any other, so resting a finger on one commits
            // it rather than opening a menu the user did not ask for;
            // except on a layout whose own letters are on long presses
            // (`long_press_letters`: Polish `ł`, Vietnamese tones, Vai's
            // ŋ amid a word its composer is composing), which could not
            // be typed without them.
            if self.config.long_press_alternates || self.layout.long_press_letters {
                self.arm_longpress_tick(time_ms);
                return;
            }
        }
        if self.ime.as_ref().is_some_and(|i| i.is_composing()) {
            return;
        }
        // The globe carries no `long_press` data — its menu is built at
        // runtime from --enabled-layouts — so it needs the
        // long-press tick armed explicitly. Without this the picker could
        // never open: the hold resolved as an ordinary tap and cycled one
        // layout instead, which is exactly what the first run of the
        // picker phase reported.
        if matches!(key.action, Some(KeyAction::Globe | KeyAction::SwitchLayout)) {
            self.arm_longpress_tick(time_ms);
            return;
        }
        // So does the emoji key, whose long press opens the clipboard panel
        // (`--clipboard-history`) or the editing panel (`--editing-panel`),
        // and the clipboard panel's keys, which a long press pins.
        let emoji_key = key.action == Some(KeyAction::Emoji)
            && (self.config.clipboard_history || self.config.editing_panel);
        let clip = self.config.clipboard_history && self.layout.id == crate::clipboard::PANEL_ID;
        if emoji_key || clip {
            self.arm_longpress_tick(time_ms);
            return;
        }
        // Shift likewise carries no `long_press` data — a hold on it
        // engages caps lock, which is behaviour rather than an
        // alternative character — so its tick has to be armed here too.
        if matches!(key.action, Some(KeyAction::Shift)) {
            self.arm_longpress_tick(time_ms);
            return;
        }
        let repeatable = match key.action {
            None => matches!(
                key.output,
                KeyOutput::Keycode { .. } | KeyOutput::Text { .. }
            ),
            Some(KeyAction::Backspace | KeyAction::Space | KeyAction::Enter | KeyAction::Tab) => {
                true
            }
            Some(_) => false,
        };
        if !repeatable {
            return;
        }
        self.repeat = Some(RepeatState {
            id,
            x,
            y,
            fired: false,
            next_time: time_ms.wrapping_add(REPEAT_DELAY_MS),
        });
        self.set_timer(Timer::Repeat, REPEAT_DELAY_MS);
    }

    /// Repeat-timer callback: re-run the held key, then reschedule at the
    /// steady interval. Reuses `handle_tap` so backspace deletes and
    /// space/enter/char re-emit exactly as a real tap would.
    pub(crate) fn poll_repeat(&mut self) {
        // No repeat during IME composition. A held key may have
        // *started* composition since it was armed (e.g. a Pinyin
        // letter), so re-check here and stop if so.
        if self.ime.as_ref().is_some_and(|i| i.is_composing()) {
            self.cancel_repeat();
            return;
        }
        let Some((id, x, y, t)) = self.repeat.as_mut().map(|r| {
            r.fired = true;
            let t = r.next_time;
            r.next_time = r.next_time.wrapping_add(REPEAT_INTERVAL_MS);
            (r.id, r.x, r.y, t)
        }) else {
            return;
        };
        // A space bar held until it repeats typed spaces: that finger does
        // not slide the caret after them.
        if self.caret_slide.as_ref().is_some_and(|s| s.id == id) {
            self.caret_slide = None;
        }
        self.handle_tap(x, y, t);
        // handle_tap may have cleared repeat (layout switch etc.); honour it.
        if self.repeat.is_some() {
            self.set_timer(Timer::Repeat, REPEAT_INTERVAL_MS);
        }
    }

    /// Stop repeat for touch `id` (its finger lifted). Returns whether
    /// the repeat had fired, so `up` can suppress the now-redundant
    /// release tap.
    pub(crate) fn stop_repeat(&mut self, id: i32) -> bool {
        if self.repeat.as_ref().is_some_and(|r| r.id == id) {
            let fired = self.repeat.as_ref().is_some_and(|r| r.fired);
            self.cancel_repeat();
            return fired;
        }
        false
    }

    /// Drop any active repeat + its timer (finger moved off, a fresh
    /// press supersedes it, or the layout changed under it).
    pub(crate) fn cancel_repeat(&mut self) {
        if self.repeat.take().is_some() {
            self.out.push(Action::CancelTimer(Timer::Repeat));
        }
    }

    /// Schedule a one-shot poll of the gesture engine at the long-press
    /// threshold. The platform's loop is otherwise purely event-driven and
    /// never ticks the engine mid-hold, so without this a motionless held
    /// finger never crosses into a `LongPress` and the variant popups
    /// (accent menus, emoji skin tones, dead-key diacritics like Latvian
    /// `a`→`ā`) never open. Armed by `maybe_arm_repeat` only for keys that
    /// actually have a menu — repeatable keys use the repeat timer instead,
    /// and the two are mutually exclusive. If the finger has already lifted
    /// or moved when it fires, `GestureEngine::tick` finds no eligible track
    /// and it's a no-op; the timer then drops.
    pub(crate) fn arm_longpress_tick(&mut self, down_time_ms: u64) {
        // The engine compares against event-clock timestamps, so the tick
        // looks at the gestures as of the down time advanced by the
        // threshold, not a wall clock.
        let after = self.gesture.long_press_ms();
        let at = down_time_ms.wrapping_add(after);
        self.set_timer(Timer::LongPress { at }, after);
    }

    /// Drain and act on the gestures the engine has emitted — taps commit a
    /// key, long-presses open the variant popup (or fall back to a tap),
    /// swipes commit a word. Shared by the touch/pointer `up` handler and
    /// the long-press tick timer. `suppress_tap` drops a release tap whose
    /// key already fired via the repeat timer.
    pub(crate) fn dispatch_gestures(&mut self, suppress_tap: bool) {
        for g in self.gesture.take_gestures() {
            match g {
                Gesture::Tap { .. } if suppress_tap => {}
                Gesture::Tap { id, x, y, time_ms } => {
                    // A tap from a finger OTHER than the one holding Shift
                    // is what "held" means; note it so the release springs
                    // the view back instead of latching.
                    self.note_shifted_tap(id);
                    if self.config.payload.is_some() {
                        self.type_payload();
                        self.out.push(Action::Exit);
                    } else {
                        self.handle_tap(x, y, time_ms);
                    }
                }
                Gesture::LongPress { x, y, time_ms, .. } => {
                    // Open the variant picker if the key has alternatives;
                    // otherwise fall back to a normal tap.
                    if self.handle_long_press(x, y, time_ms) {
                        self.redraw();
                    } else {
                        self.handle_tap(x, y, time_ms);
                    }
                }
                Gesture::Swipe(path) => {
                    log::info!(target: LOG_TARGET,
                        "osk_daemon: swipe ({} points, {:.1}px total)",
                        path.points.len(),
                        path.length(),
                    );
                    self.commit_swipe(&path);
                    self.redraw();
                }
                Gesture::SwipeInProgress(_) | Gesture::Cancel { .. } => {}
            }
        }
    }

    /// Feed a press into the gesture engine and arm the repeat / long-press
    /// timers. Shared by real touch and the pointer path (which passes
    /// `POINTER_INPUT_ID`), so both get taps, long-presses, and swipes.
    pub(crate) fn gesture_down(&mut self, id: i32, x: f32, y: f32, time_ms: u64) {
        self.gesture.feed(TouchEvent {
            id,
            phase: TouchPhase::Down,
            x,
            y,
            time_ms,
        });
        self.maybe_arm_repeat(id, x, y, time_ms);
        self.maybe_hold_shift(id, x, y);
        self.maybe_start_caret_slide(id, x, y);
    }

    /// A press on the space bar, which may slide the caret, or on
    /// Backspace, which may delete words ([`CaretSlide`]): noted, unless
    /// its switch is off, a popup is open (a tap goes to it) or a composer
    /// is composing (its text is not the client's yet), or another finger
    /// slides already. On Backspace only where the engine knows the text
    /// before the caret, its words to delete, and not in a password field,
    /// whose text it does not follow.
    fn maybe_start_caret_slide(&mut self, id: i32, x: f32, y: f32) {
        if self.caret_slide.is_some()
            || self.variant_popup.is_some()
            || self.ime.as_ref().is_some_and(|i| i.is_composing())
            || y < SUGGEST_HEIGHT as f32
        {
            return;
        }
        let action = self
            .hit_test_active(x, y - SUGGEST_HEIGHT as f32)
            .and_then(|hit| {
                self.layout
                    .view(self.current_view)
                    .and_then(|v| v.rows.get(hit.row))
                    .and_then(|r| r.keys.get(hit.col))
            })
            .and_then(|k| k.action);
        let kind = match action {
            Some(KeyAction::Space) if !self.config.no_caret_slide => SlideKind::Caret,
            Some(KeyAction::Backspace)
                if !self.config.no_delete_slide
                    && !self.content_sensitive
                    && self.before_caret.as_deref().is_some_and(|t| !t.is_empty()) =>
            {
                SlideKind::Delete
            }
            _ => return,
        };
        self.caret_slide = Some(CaretSlide {
            id,
            x,
            y,
            at: None,
            kind,
            deleted: Vec::new(),
        });
    }

    /// Follow a finger that went down on the space bar or on Backspace:
    /// `true` while it slides, its moves the slide's and not the gesture
    /// recognizer's.
    fn follow_caret_slide(&mut self, id: i32, x: f32, y: f32, time_ms: u64) -> bool {
        let scale = self.gesture.coord_scale();
        let popup = self.variant_popup.is_some();
        let Some(slide) = self.caret_slide.as_mut().filter(|s| s.id == id) else {
            return false;
        };
        let kind = slide.kind;
        let steps = if let Some(at) = slide.at {
            let step = match kind {
                SlideKind::Caret => SLIDE_STEP_PX,
                SlideKind::Delete => WORD_STEP_PX,
            } * scale;
            let n = ((x - at) / step).trunc();
            slide.at = Some(at + n * step);
            n as i32
        } else {
            let (dx, dy) = (x - slide.x, y - slide.y);
            let start = SLIDE_START_PX * scale;
            if dy.abs() >= start || popup {
                // Off the key's row (a glide, a key above), or a popup
                // opened by holding it: not a slide.
                self.caret_slide = None;
                return false;
            }
            // Backspace slides left only: right of it is the panel's edge.
            if dx.abs() < start || dx.abs() <= dy.abs() || (kind == SlideKind::Delete && dx > 0.0) {
                return false;
            }
            slide.at = Some(x);
            match kind {
                SlideKind::Caret => self.start_caret_slide(id),
                SlideKind::Delete => self.start_delete_slide(id),
            }
            if dx < 0.0 { -1 } else { 1 }
        };
        match kind {
            SlideKind::Caret => {
                let code = if steps < 0 { KEY_LEFT } else { KEY_RIGHT };
                for _ in 0..steps.unsigned_abs() {
                    self.send_keycode(code, time_ms);
                }
            }
            SlideKind::Delete => self.slide_words(steps),
        }
        true
    }

    /// A slide from Backspace went `steps` words: left (negative), the
    /// words before the caret go, one at a time; right, the last of those
    /// it deleted come back.
    fn slide_words(&mut self, steps: i32) {
        for _ in 0..steps.unsigned_abs() {
            if steps < 0 {
                let Some(word) = self.delete_word_before() else {
                    break;
                };
                if let Some(slide) = self.caret_slide.as_mut() {
                    slide.deleted.push(word);
                }
            } else {
                let Some(word) = self.caret_slide.as_mut().and_then(|s| s.deleted.pop()) else {
                    break;
                };
                if !self.restore_text(&word) {
                    if let Some(slide) = self.caret_slide.as_mut() {
                        slide.deleted.push(word);
                    }
                    break;
                }
            }
        }
    }

    /// Touch `id` lifted or was cancelled: if it was the finger on the space
    /// bar or on Backspace, its slide ends with it.
    pub(crate) fn drop_caret_slide(&mut self, id: i32) {
        if self.caret_slide.as_ref().is_some_and(|s| s.id == id)
            && let Some(slide) = self.caret_slide.take()
        {
            self.end_slide(&slide);
        }
    }

    /// A slide ended: what a slide from Backspace deleted is offered back.
    pub(crate) fn end_slide(&mut self, slide: &CaretSlide) {
        if slide.kind == SlideKind::Delete && !slide.deleted.is_empty() {
            self.offer_deletion_undo(&slide.deleted);
        }
    }

    /// The finger on Backspace slides: its press is neither a backspace nor
    /// a glide, so the recognizer forgets it and its repeat stops, and the
    /// strip's offers go: it shows what the slide deleted once it ends.
    fn start_delete_slide(&mut self, id: i32) {
        self.gesture.feed(TouchEvent {
            id,
            phase: TouchPhase::Cancel,
            x: 0.0,
            y: 0.0,
            time_ms: self.now,
        });
        self.stop_repeat(id);
        self.out.push(Action::SwipeEnded);
        if self.shift_held {
            self.out.push(Action::Modifiers(0));
            self.shift_held = false;
        }
        self.clear_offers();
        self.space_typed_at = None;
        self.last_typed = None;
        self.auto_space = false;
        log::info!(target: LOG_TARGET, "osk_daemon: backspace slide: deleting words");
    }

    /// The finger on the space bar slides: its press is neither a space nor
    /// a glide, so the recognizer forgets it and its repeat stops; and what
    /// prediction knew of the text before the caret is not what the client
    /// will hold, so it goes until the client says what it holds.
    fn start_caret_slide(&mut self, id: i32) {
        self.gesture.feed(TouchEvent {
            id,
            phase: TouchPhase::Cancel,
            x: 0.0,
            y: 0.0,
            time_ms: self.now,
        });
        self.stop_repeat(id);
        self.out.push(Action::SwipeEnded);
        // An arrow pressed with Shift would select.
        if self.shift_held {
            self.out.push(Action::Modifiers(0));
            self.shift_held = false;
        }
        self.clear_offers();
        self.prediction_lost_track();
        // The caret is elsewhere: no space before it to make a full stop of.
        self.space_typed_at = None;
        self.last_typed = None;
        log::info!(target: LOG_TARGET, "osk_daemon: space-bar slide: moving the caret");
    }

    /// Feed a release, resolve the pending gesture, and drop any swipe
    /// trail. The engine ignores the up event's coordinates and resolves at
    /// the track's own last-known position (the stuck-key fix), so 0,0 is
    /// fine here for both touch and pointer.
    pub(crate) fn gesture_up(&mut self, id: i32, time_ms: u64) {
        // A finger that slid the caret has no gesture left to resolve (the
        // recognizer forgot it); one that did not types its space.
        self.drop_caret_slide(id);
        self.gesture.feed(TouchEvent {
            id,
            phase: TouchPhase::Up,
            x: 0.0,
            y: 0.0,
            time_ms,
        });
        // Resolve the held-Shift BEFORE dispatching. The release tap on the
        // Shift key itself is suppressed either way: the press already
        // switched the view, and letting `apply_action(Shift)` also fire
        // would toggle straight back — turning a plain tap on Shift into a
        // no-op.
        // `was_held` suppresses the modifier finger's own release tap;
        // `restore` is Some only when another finger actually typed. Both
        // decisions, and why they differ, live in `osk_core::modifier`.
        let shift = self.held_shift.release(id);
        let spring_back = shift.restore;
        let suppress_tap = self.stop_repeat(id) || shift.was_held;
        self.dispatch_gestures(suppress_tap);
        if let Some(view) = spring_back {
            log::debug!(target: LOG_TARGET, "osk_daemon: shift released — back to {view:?}");
            self.switch_view(view);
        } else if shift.was_held {
            // The armed highlight changed state on this release and
            // nothing else will repaint: the modifier's own tap is
            // suppressed (see above), so no key action runs and no
            // redraw follows. `maybe_hold_shift` drew the shifted view
            // at touch-DOWN, while the finger was still down and the
            // key therefore not yet "armed", so without this the lit
            // frame is never painted at all.
            self.note_full_repaint();
            self.redraw();
        }
        // The trail goes with the finger: the platform's to clear and draw.
        self.out.push(Action::SwipeEnded);
    }

    /// Feed a held-drag motion and update the live swipe trail. Sliding off
    /// a held key cancels its repeat.
    pub(crate) fn gesture_motion(&mut self, id: i32, x: f32, y: f32, time_ms: u64) {
        if self.follow_caret_slide(id, x, y, time_ms) {
            return;
        }
        self.gesture.feed(TouchEvent {
            id,
            phase: TouchPhase::Motion,
            x,
            y,
            time_ms,
        });
        if let Some(r) = self.repeat.as_ref() {
            let (dx, dy) = (x - r.x, y - r.y);
            if r.id == id && dx * dx + dy * dy > REPEAT_MOVE_CANCEL * REPEAT_MOVE_CANCEL {
                self.cancel_repeat();
            }
        }
        let mut trail = None;
        for g in self.gesture.take_gestures() {
            // Only draw the swipe trail where swipe actually commits
            // (`commit_swipe` also gates on this). On a non-Latin layout a
            // glide is inert, so a fading trail would be a dead-end.
            if let Gesture::SwipeInProgress(path) = g
                && self.layout.swipe_enabled
                && !self.content_sensitive
            {
                // The path so far: the platform keeps the time each of its
                // points first arrived, which the trail fades by.
                trail = Some(path.points.iter().map(|p| (p.x, p.y)).collect());
            }
        }
        if let Some(points) = trail {
            self.out.push(Action::SwipeTrail(points));
        }
    }

    /// A finger parked on Shift shifts whatever a *second* finger
    /// taps, and the view springs back when it lifts.
    ///
    /// This is deliberately additive to the tap-toggle: pressing Shift
    /// switches to the shift view immediately (which is what a tap would
    /// have done anyway), and the release only reverts when the hold
    /// actually served another key. So a quick tap still latches, exactly
    /// as before, and a hold-and-type behaves like every phone keyboard.
    pub(crate) fn maybe_hold_shift(&mut self, id: i32, x: f32, y: f32) {
        if self.held_shift.is_held() || y < SUGGEST_HEIGHT as f32 {
            return;
        }
        let Some(hit) = self.hit_test_active(x, y - SUGGEST_HEIGHT as f32) else {
            return;
        };
        let is_shift = matches!(
            self.layout
                .view(self.current_view)
                .and_then(|v| v.rows.get(hit.row))
                .and_then(|r| r.keys.get(hit.col))
                .and_then(|k| k.action),
            Some(KeyAction::Shift)
        );
        if !is_shift {
            return;
        }
        // If the shifted view is ALREADY live, do not take the hold.
        // Taking it makes `release` suppress this finger's own tap, so
        // `apply_action(Shift)` never runs and Shift cannot be tapped off.
        // There is nothing for the hold to switch anyway; letting the tap
        // through is all that is needed, and a long press still re-arms
        // via `handle_long_press`. The rule is about the view, however it
        // got there (caps lock, auto-capitalisation on every empty field).
        if self.current_view == ViewId::Shift {
            return;
        }
        log::debug!(target: LOG_TARGET, "osk_daemon: shift held by touch {id}");
        self.held_shift.press(id, self.current_view);
        // Switch NOW rather than on release: hit-testing runs against the
        // live view, so a second finger landing before this finger lifts
        // would otherwise hit the unshifted key and commit lower case.
        if self.current_view != ViewId::Shift {
            self.switch_view(ViewId::Shift);
        }
    }

    /// Note that a key was typed while Shift was held, so the release
    /// knows to spring back rather than leave the view latched.
    pub(crate) fn note_shifted_tap(&mut self, id: i32) {
        self.held_shift.note_tap(id);
    }

    /// Long-press handler: populate the variant picker with the key's
    /// `long_press` alternatives (rendered into the suggestion strip).
    /// Returns true if a popup was opened; false if the key has no
    /// alternatives (caller falls back to a regular tap).
    pub(crate) fn handle_long_press(&mut self, x: f32, y: f32, _time_ms: u64) -> bool {
        // A word on the strip: a menu to block it.
        if y < SUGGEST_HEIGHT as f32 {
            return self.open_strip_menu(x, y);
        }
        // Keys live below the suggestion strip; convert to keyboard-relative
        // Y exactly as handle_tap does. Without this the popup hit-test was
        // one strip-height too low and never matched the pressed key.
        let Some(hit) = self.hit_test_active(x, y - SUGGEST_HEIGHT as f32) else {
            return false;
        };
        // On the clipboard panel a long press pins a clip, or unpins it.
        if self.panel_long_press(hit.row, hit.col) {
            return true;
        }
        // Long-pressing the emoji key opens the clipboard panel
        // (`--clipboard-history`), or else the editing panel
        // (`--editing-panel`).
        if self
            .layout
            .view(self.current_view)
            .and_then(|v| v.rows.get(hit.row))
            .and_then(|r| r.keys.get(hit.col))
            .is_some_and(|k| k.action == Some(KeyAction::Emoji))
            && (self.open_clipboard() || self.open_editing())
        {
            return true;
        }
        // Long-pressing Shift locks it (caps lock): the shifted view
        // then survives committing a character and is cleared only by
        // tapping Shift again. Handled here rather than as `long_press`
        // data because it produces no alternative character, and
        // deliberately NOT gated behind `--long-press-alternates`:
        // that flag is about accent menus, and a kiosk that turns those
        // off still wants caps lock.
        if matches!(
            self.layout
                .view(self.current_view)
                .and_then(|v| v.rows.get(hit.row))
                .and_then(|r| r.keys.get(hit.col))
                .and_then(|k| k.action.as_ref()),
            Some(osk_core::layout::KeyAction::Shift)
        ) {
            self.shift_locked = true;
            log::info!(target: LOG_TARGET, "osk_daemon: caps lock on (long-press Shift)");
            if self.current_view != ViewId::Shift {
                self.switch_view(ViewId::Shift);
            }
            self.note_full_repaint();
            self.redraw();
            return true;
        }
        // Long-pressing the globe opens a picker over the enabled
        // layouts rather than cycling one step. The globe carries no
        // `long_press` entries in any layout file — it could not, since the
        // list is a runtime thing (--enabled-layouts), which is why this is
        // built here instead of as data.
        if matches!(
            self.layout
                .view(self.current_view)
                .and_then(|v| v.rows.get(hit.row))
                .and_then(|r| r.keys.get(hit.col))
                .and_then(|k| k.action),
            Some(KeyAction::Globe | KeyAction::SwitchLayout)
        ) && self.open_layout_picker()
        {
            return true;
        }
        // Skin tones need no special case here: emoji.json's People
        // view already carries them as `long_press` on each of its 49
        // skin-tone-capable keys, so the ordinary variant-popup path
        // covers them. (The base/food/objects views have no long_press,
        // which is correct — those emoji have no tone variants.)
        let alts = self
            .layout
            .view(self.current_view)
            .and_then(|v| v.rows.get(hit.row))
            .and_then(|r| r.keys.get(hit.col))
            .map_or_default(|k| k.long_press.clone());
        if alts.is_empty() {
            return false;
        }
        log::info!(target: LOG_TARGET, "osk_daemon: long-press → popup with {} alts", alts.len());
        // Anchored to the pressed key: the popup floats above it, in the
        // usual soft-keyboard style, rather than appearing in the strip at
        // the far end of the panel where the user is not looking.
        self.mount_popup(alts, None, Some((hit.row, hit.col)));
        true
    }

    /// Arm or disarm Shift to match what the field needs next.
    ///
    /// Called wherever the daemon learns what is before the caret: on
    /// IM-v2 activate (a freshly focused field) and on every
    /// `surrounding_text` update. The decision itself is
    /// `osk_core::autocaps`, whose abbreviation guard keeps "U.S. " from
    /// capitalising.
    ///
    /// Only ever moves between Base and Shift, and only when the user
    /// has not taken over: a held Shift, a symbol page or an IME
    /// composing session all mean the keyboard is showing something the
    /// user chose, and stealing the view from under them would be worse
    /// than a missing capital.
    pub(crate) fn apply_auto_caps(&mut self, before_caret: &str) {
        // Keep the tail bounded: `should_capitalise` never looks back
        // further than the last sentence terminator.
        let tail = before_caret.char_indices().rev().nth(63).map_or_else(
            || before_caret.to_string(),
            |(i, _)| before_caret[i..].to_string(),
        );
        // A changed context is a new question, so any Shift override the
        // user set for the old one no longer applies.
        if tail != self.caps_tail {
            self.auto_caps_overridden = false;
        }
        self.caps_tail = tail;
        if !self.config.auto_capitalize || self.layout.ime.is_some() {
            return;
        }
        // The emoji picker's `Shift` view is the People & Body CATEGORY,
        // not a letter case: auto-caps would open the picker on People
        // instead of Smileys on every empty field. Identified by id, as
        // the strip logic in both renderers does.
        if self.layout.id == "emoji" {
            return;
        }
        // A script with no capitals (Thai, Arabic, Hebrew, the Indic
        // scripts) has other letters on its Shift view, and a sentence's
        // first letter is not one of them.
        if !has_capitals(&self.layout) {
            return;
        }
        if self.auto_caps_overridden {
            return;
        }
        // An email address is lower case, so do not shift into one.
        if self.content_email {
            return;
        }
        if self.held_shift.is_held() || self.shift_locked {
            return;
        }
        if !matches!(self.current_view, ViewId::Base | ViewId::Shift) {
            return;
        }
        let want = osk_core::autocaps::should_capitalise(&self.caps_tail);
        let have = self.current_view == ViewId::Shift;
        if want != have {
            log::debug!(target: LOG_TARGET, "osk_daemon: auto-caps {have} → {want} (before caret {before_caret:?})");
            self.switch_view(if want { ViewId::Shift } else { ViewId::Base });
        }
    }

    /// Cells to draw lit: the armed dead key and, when Shift is latched,
    /// the Shift key.
    ///
    /// Shift counts as armed only when it is *latched* — the user tapped
    /// it and the next letter will be capitalised. While a finger is
    /// physically holding it the view is already visibly the shifted
    /// page and the finger is on the key, so lighting it adds nothing.
    #[must_use]
    pub fn armed_cells(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        if let Some(c) = self.armed_dead_cell() {
            out.push(c);
        }
        // The editing panel's Select, while it is on.
        if let Some(c) = self.select_cell() {
            out.push(c);
        }
        // A LOCK lights up straight away — it is set by a long press, so
        // the finger is by definition still down, and waiting for the
        // lift made the feedback feel delayed. A one-shot latch still
        // waits, because while a finger is on Shift the shifted view is
        // already the visible state and the finger is on the key.
        if (self.shift_locked || (self.current_view == ViewId::Shift && !self.held_shift.is_held()))
            && let Some(c) = self.shift_cell()
        {
            out.push(c);
        }
        out
    }

    /// Grid cell of the Shift key in the live view, if it has one.
    pub(crate) fn shift_cell(&self) -> Option<(usize, usize)> {
        let view = self.layout.view(self.current_view)?;
        for (ri, row) in view.rows.iter().enumerate() {
            for (ci, key) in row.keys.iter().enumerate() {
                if matches!(key.action, Some(osk_core::layout::KeyAction::Shift)) {
                    return Some((ri, ci));
                }
            }
        }
        None
    }

    /// Grid cell of the key holding the armed dead key, if any.
    ///
    /// Matched by the mark the key *emits*, not by its label: a layout
    /// can spell the same combining mark with more than one keycap, and
    /// matching on the label would light the wrong key — or none.
    pub(crate) fn armed_dead_cell(&self) -> Option<(usize, usize)> {
        let mark = self.pending_dead?;
        let view = self.layout.view(self.current_view)?;
        for (ri, row) in view.rows.iter().enumerate() {
            for (ci, key) in row.keys.iter().enumerate() {
                if let osk_core::layout::KeyOutput::DeadKey { mark: m } = &key.output
                    && *m == mark
                {
                    return Some((ri, ci));
                }
            }
        }
        None
    }
}

/// Whether `layout`'s Shift view holds the capitals of its letters: the
/// upper case of a letter on its base view is a key of its Shift view. Not
/// in a script with no capitals, whose Shift view holds other letters
/// (Thai), nor in one whose capitals are not written at a sentence's start
/// (Georgian's Mtavruli, on no key).
fn has_capitals(layout: &osk_core::layout::LayoutDef) -> bool {
    let labels = |id| {
        layout
            .view(id)
            .into_iter()
            .flat_map(|v| v.rows.iter())
            .flat_map(|r| r.keys.iter())
            .map(|k| k.label.as_str())
    };
    labels(ViewId::Base).any(|l| {
        let mut chars = l.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            return false;
        };
        let upper: String = c.to_uppercase().collect();
        c.is_lowercase() && upper != l && labels(ViewId::Shift).any(|s| s == upper)
    })
}

#[cfg(test)]
mod tests {
    use super::has_capitals;
    use osk_core::layout::LayoutCatalog;

    #[test]
    fn only_a_script_with_capitals_on_its_shift_view_has_them() {
        let dir = osk_core::data_paths::checkout_data_dir().join("layouts");
        let catalog = LayoutCatalog::from_dirs(&[dir]).expect("layouts (make fetch-lang)");
        for (id, capitals) in [
            ("us", true),
            ("ru", true),
            ("el", true),
            ("hy", true),
            ("th", false),
            ("ar", false),
            ("he", false),
            ("hi", false),
            ("ka", false),
        ] {
            let layout = catalog.get(id).unwrap_or_else(|| panic!("no layout {id}"));
            assert_eq!(has_capitals(layout), capitals, "{id}");
        }
    }
}
