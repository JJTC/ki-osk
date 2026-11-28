//! The engine's side of a composer (Pinyin, Kana, Hangul…): its preedit's
//! lifecycle, the hardware-keyboard grab it asks for, and applying its
//! response as preedit, commits and candidate slots. The composers
//! themselves are `osk_core::ime`'s, made by the platform
//! ([`crate::Host::composer`]), which also decodes a grabbed keyboard's
//! keys.

// This module is an extension of `session` rather than a peer: the names
// it needs are exactly the ones the engine is made of.
#![allow(clippy::wildcard_imports)]

use super::session::*;
use crate::LOG_TARGET;
use crate::action::Action;
use osk_core::ime::{ImeResponse, KeyEvent};
use osk_core::layout::KeyAction;

impl Engine {
    /// Drop any in-flight composition and tell the client the preedit is
    /// gone, without committing it.
    ///
    /// Hiding must not simply walk away from a preedit: the text is the compositor's to render until we say
    /// otherwise, so abandoning it leaves the half-composed string sitting
    /// in the focused field with no keyboard left to finish it.
    pub(crate) fn clear_ime_preedit(&mut self) {
        if !self.ime.as_ref().is_some_and(|i| i.is_composing()) {
            return;
        }
        log::info!(target: LOG_TARGET, "osk_daemon: hiding mid-composition — clearing the preedit");
        if let Some(resp) = self.ime.as_mut().map(|ime| ime.cancel()) {
            self.apply_ime_response(&resp);
        }
    }

    /// If the composer has preedit staged, `finish()` commits it, so the
    /// focused client gets the best approximation of the user's partial
    /// input rather than silently dropping it. Before a layout change.
    pub(crate) fn flush_ime_on_layout_change(&mut self) {
        // The old layout's suggestions go; what is before the caret stays
        // (`switch_layout_to` decides), unless a composer commits below.
        self.suggestions.clear();
        self.ime_offered.clear();
        // Forget any pending AT-SPI Action.DoAction tap. The index is an
        // offset into the OLD layout's published key tree; carrying it
        // across a switch fires the tap on whatever happens to live at the
        // same offset in the NEW layout (e.g. assistive request for ABC's
        // "Q" lands on emoji's "🙂"). The new tree is published on the
        // next draw, and the AT can re-issue against fresh indices if it
        // still wants the action.
        self.out.push(Action::DropAccessibleTap);
        // Release any keyboard grab held by the previous composer;
        // otherwise it'd hang around intercepting hardware keys even after
        // we've switched to a non-IME layout.
        if std::mem::take(&mut self.im_grab) {
            self.out.push(Action::GrabKeyboard(false));
        }
        let Some(ime) = self.ime.as_mut() else { return };
        if !ime.is_composing() {
            return;
        }
        let resp = ime.finish();
        self.apply_ime_response(&resp);
        // What the composer commits now is not followed: not known.
        self.lose_track();
    }

    /// (`grab_for_physical_keyboard`) Grab the hardware keyboard for the
    /// whole focus session when an IME layout activates, so the *first*
    /// physical key is captured and composition can start from the
    /// keyboard alone — the compose-time grab only engages once a key has
    /// already landed. No-op for non-IME layouts (Latin keys keep flowing
    /// straight to the client).
    pub(crate) fn acquire_grab_for_physical_keyboard(&mut self) {
        if self.ime.is_none() || self.im_grab {
            return;
        }
        if self.im_bound {
            log::info!(
                target: LOG_TARGET,
                "osk_daemon: IM-v2 grab_keyboard (acquired for physical keyboard)"
            );
            self.im_grab = true;
            self.out.push(Action::GrabKeyboard(true));
        }
    }

    /// Apply a composer's response: its preedit and commit to the field,
    /// its candidates to the strip, and the hardware-keyboard grab it asks
    /// for.
    // The preedit's cursor offsets go out as the protocol's i32s, as they
    // always have.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub(crate) fn apply_ime_response(&mut self, resp: &ImeResponse) {
        // IME observability: the composed preedit and any commit, so an
        // operator (or an e2e harness) can confirm what the composer
        // produced without reading the client's rendered field.
        if resp.preedit.is_some() || resp.commit.is_some() {
            log::debug!(
                target: LOG_TARGET,
                "osk_daemon: IME preedit={:?} commit={:?}",
                resp.preedit.as_ref().map(|(t, ..)| t.as_str()),
                resp.commit.as_deref(),
            );
        }
        // Acquire / release the hardware-keyboard grab as the composer
        // requests. CJK IMEs in the middle of composition want hardware
        // keys routed to them; releasing on non-composing state hands keys
        // back to the focused client. Only while composing: with
        // `grab_for_physical_keyboard` the grab is held for the whole
        // focus session instead, and dropping it here between words would
        // undo that.
        if !self.config.grab_for_physical_keyboard && self.im_bound {
            if resp.grab_keys && !self.im_grab && self.im_active {
                log::info!(target: LOG_TARGET, "osk_daemon: IM-v2 grab_keyboard (acquired)");
                self.im_grab = true;
                self.out.push(Action::GrabKeyboard(true));
            } else if !resp.grab_keys && self.im_grab {
                log::info!(target: LOG_TARGET, "osk_daemon: IM-v2 grab_keyboard (released)");
                self.im_grab = false;
                self.out.push(Action::GrabKeyboard(false));
            }
        }
        if !self.im_bound {
            if resp.commit.is_some() || resp.preedit.is_some() {
                log::info!(
                    target: LOG_TARGET,
                    "osk_daemon: IME response with no IM-v2 binding — commit={:?} preedit={:?}",
                    resp.commit,
                    resp.preedit
                );
            }
            return;
        }
        if !self.im_active {
            // No focused text-input client; fall back to plain text commit
            // via the keymap so taps still produce visible output in
            // foot-without-text-input-v3.
            if let Some(text) = &resp.commit {
                // Through the keymap, like every typed text; what it
                // cannot type (most composed text) is skipped, as the US
                // table skipped it before.
                self.type_text(text, 0);
            }
            return;
        }
        if let Some((text, begin, end)) = &resp.preedit {
            self.out.push(Action::SetPreedit {
                text: text.clone(),
                cursor_begin: *begin as i32,
                cursor_end: *end as i32,
            });
        } else {
            // Clear preedit explicitly — cage keeps the previous preedit
            // until we overwrite it.
            self.out.push(Action::SetPreedit {
                text: String::new(),
                cursor_begin: 0,
                cursor_end: 0,
            });
        }
        if let Some(text) = &resp.commit {
            self.out.push(Action::CommitString(text.clone()));
        }
        self.out.push(Action::Commit);
        // Surface the composer's candidate bar in the suggestion strip
        // (top 3 fit the 3-slot strip): while it composes, and, from a
        // composer that offers them, the next words after a commit (never
        // in a password field). Otherwise drop them so ordinary predictions
        // resume on the next word.
        let composing = self.composing();
        let offers = !composing
            && !self.content_sensitive
            && self.ime.as_ref().is_some_and(|i| i.offers_next());
        if composing || offers {
            self.suggestions = resp.candidates.iter().take(3).cloned().collect();
        } else {
            self.suggestions.clear();
        }
        self.ime_offered = if offers {
            self.suggestions.clone()
        } else {
            Vec::new()
        };
        self.note_strip_dirty();
    }

    /// A key's action, to the composer where it is the composer's: whether
    /// it was. While a CJK IME is composing, Space/Enter/Backspace drive
    /// the composer (commit the top candidate / edit the preedit) rather
    /// than sending a raw keycode straight past it. With nothing composed,
    /// a composer that offers the next word takes Space: it types it, and
    /// offers (a sentence's first word once its stop has its space).
    /// Backspace, Enter and Tab are then the field's, and the composer
    /// forgets what it wrote, its offers leaving the strip.
    pub(crate) fn action_to_composer(&mut self, act: KeyAction, time_ms: u64) -> bool {
        let Some(ime) = self.ime.as_mut() else {
            return false;
        };
        let text = if ime.is_composing() {
            match act {
                KeyAction::Space => " ",
                KeyAction::Enter => "\n",
                KeyAction::Backspace => "\u{8}",
                _ => return false,
            }
        } else if ime.offers_next() {
            match act {
                KeyAction::Space => " ",
                KeyAction::Backspace | KeyAction::Enter | KeyAction::Tab => {
                    ime.lose_context();
                    if self.composer_strip() {
                        self.suggestions.clear();
                        self.note_strip_dirty();
                    }
                    self.ime_offered.clear();
                    return false;
                }
                _ => return false,
            }
        } else {
            return false;
        };
        let resp = ime.feed_key(&KeyEvent {
            text: text.to_string(),
            shift: false,
            time_ms,
        });
        self.apply_ime_response(&resp);
        self.redraw();
        true
    }

    /// Commit `text` through the input method, applied at once. Only
    /// used when a field is focused; caller must check beforehand.
    pub(crate) fn ime_commit_string(&mut self, text: &str) {
        if !self.im_bound {
            return;
        }
        self.out.push(Action::CommitString(text.to_string()));
        self.out.push(Action::Commit);
    }
}
