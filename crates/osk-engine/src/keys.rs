//! What keys do: the layout and view they are on, the actions of the
//! keys that change those, and what a key that types something types —
//! through the input method when there is one, else key by key through
//! the keymap. The platform keeps the fonts a layout draws with and the
//! keymap's upload.

// This module is an extension of `session` rather than a peer: the names
// it needs are exactly the ones the engine is made of.
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::cast_possible_truncation, // surface-pixel coordinate math throughout,
    clippy::cast_possible_wrap,       // bounded by panel dimensions (≤ a few thousand px)
    clippy::cast_sign_loss,           // and clamped before indexing
    clippy::cast_precision_loss
)]

use std::sync::Arc;

use super::session::*;
use crate::action::{Action, FieldKind};
use crate::config::Config;
use crate::models::{forms_for, models_for, other_languages};
use crate::text::WordEnd;
use crate::{LOG_TARGET, logged};
use osk_core::layout::{KeyAction, KeyOutput, LayoutDef, LayoutExt, ViewId};

/// How many emoji the recents list retains. Distinct from
/// [`EMOJI_STRIP_SLOTS`], which is how many of them fit on screen — the two
/// were conflated in a comment that claimed the cap was 10.
const RECENTS_CAP: usize = 50;

/// One key temporarily replaced by `@` for an email field, with what it
/// was, so the revert restores exactly that rather than guessing.
pub(crate) struct EmailKeyCell {
    view: usize,
    row: usize,
    col: usize,
    label: String,
    output: osk_core::layout::def::KeyOutput,
}

/// `def` as the session uses it: with the keys the deployment asked for
/// (`--tab-key`, no dismiss key, `--long-press-alternates`, `--number-row`,
/// `--split-keys`). Applied on
/// EVERY adoption, not just at startup: the catalog hands back a pristine
/// layout each time, so injecting only once would make the Tab key
/// disappear on the first globe tap.
pub(crate) fn adopt(mut def: LayoutDef, config: &Config) -> LayoutDef {
    if config.tab_key {
        def.inject_tab_key();
    }
    if config.no_dismiss_key {
        def.remove_hide_key();
    }
    if config.long_press_alternates {
        def.inject_accent_alternates();
        def.inject_editing_alternates();
    }
    // Not over the emoji picker, nor the clipboard panel, which keeps the
    // rows it is made with; the digits not into a composer, whose digits
    // choose its candidates.
    let picker = def.id == "emoji" || crate::clipboard::is_panel(&def.id);
    if config.number_row && !picker && def.ime.is_none() {
        def.inject_number_row();
    }
    if config.split_keys && !picker {
        def.split_rows();
    }
    def
}

impl Engine {
    /// Switch to `target` view iff the current layout actually defines it.
    /// Missing views would yield an empty layout cache and blank the OSK,
    /// so we just log and no-op instead — otherwise tapping shift on a
    /// layout that only has a Base view (de, fr-azerty, …) would wipe the
    /// keyboard off screen until the user restarted the daemon.
    pub(crate) fn switch_view(&mut self, target: ViewId) {
        if self.layout.view(target).is_none() {
            log::info!(target: LOG_TARGET,
                "osk_daemon: layout {} has no {:?} view; action no-op",
                self.layout.id,
                target
            );
            return;
        }
        self.current_view = target;
        // Emoji search: entering the Search view starts a fresh query;
        // leaving it (☺ back to a category tab) tears the query and its
        // results down so the strip reverts to recents.
        if target == ViewId::Search {
            self.emoji_search = Some(String::new());
            self.update_emoji_hits();
        } else if self.emoji_search.take().is_some() {
            self.emoji_hits.clear();
        }
        // Every key tile changes when the view flips
        // (Base ↔ Shift, Symbol1 etc.). Full repaint.
        self.note_full_repaint();
        self.redraw();
    }

    /// Cycle through language layouts (from `enabled_layouts`, excluding
    /// `emoji` — which is reached via the dedicated ☺ key). Loads the
    /// next one and swaps the xkb keymap so typed characters match.
    pub(crate) fn cycle_layout(&mut self) {
        let langs: Vec<&String> = self
            .enabled_layouts
            .iter()
            .filter(|id| id.as_str() != "emoji")
            .collect();
        if langs.len() <= 1 {
            return;
        }
        let current_idx = langs
            .iter()
            .position(|id| id.as_str() == self.layout.id)
            // If we're on emoji (reached via ☺), the globe key should
            // return to the first language rather than stay on emoji.
            .unwrap_or(usize::MAX);
        let next_idx = if current_idx == usize::MAX {
            0
        } else {
            (current_idx + 1) % langs.len()
        };
        let next_id = langs[next_idx].clone();
        let next = self.catalog.get(&next_id).cloned();
        if let Some(next) = next {
            log::info!(target: LOG_TARGET, "osk_daemon: cycle layout {} → {}", self.layout.id, next_id);
            // Funnel through switch_layout_to rather than repeating its
            // body, so the globe key does all a layout switch does.
            self.note_full_repaint();
            self.switch_layout_to(next);
        } else {
            log::warn!(target: LOG_TARGET, "osk_daemon: enabled layout {next_id:?} not in catalog; skipping");
        }
    }

    pub(crate) fn switch_layout_to(&mut self, def: osk_core::layout::LayoutDef) {
        self.clear_pending_dead();
        self.dismiss_swipe_alternates();
        // Remember it for the next start. The emoji picker is a
        // transient view rather than a language choice, so it is not worth
        // restoring — coming back to a keyboard showing emoji would be a
        // strange thing for a kiosk to do after a restart.
        if def.id != "emoji" && !crate::clipboard::is_panel(&def.id) {
            self.out.push(Action::SaveLayout(def.id.clone()));
        }
        self.cancel_repeat(); // held-key position no longer maps to the same key
        self.flush_ime_on_layout_change();
        // What was typed on a layout prediction does not follow (emoji, an
        // IME, the keypad) is not known, so neither is what is before the
        // caret; and on one, nothing follows the text, so a glide there
        // must not take the last word for its own. Elsewhere the text is
        // the same.
        if !self.layout.prediction_enabled || !def.prediction_enabled {
            self.lose_track();
        }
        // A word in progress may go on, but its taps were measured on the
        // old layout's keys: from here on they count by their letters.
        self.forget_tap_positions();
        self.drop_autocorrect_undo();
        self.layout = adopt(def, &self.config);
        // A new layout is a new picture, drawn whole: whatever was drawn
        // since the switch began (dismissing alternates paints the strip at
        // once) still showed the old keys.
        self.note_full_repaint();
        self.current_view = ViewId::Base;
        self.ime = self.host.composer(&self.layout);
        // The fonts its script needs, before it is drawn.
        self.out.push(Action::LayoutChanged);
        self.reload_user_words();
        // physical-keyboard: re-evaluate the session grab for the new
        // layout — an IME layout grabs the HW keyboard, a Latin one hands
        // it back so its keys reach the client.
        if self.config.grab_for_physical_keyboard {
            if std::mem::take(&mut self.im_grab) {
                self.out.push(Action::GrabKeyboard(false));
            }
            if self.im_active {
                self.acquire_grab_for_physical_keyboard();
            }
        }
        let lang = self.prediction_lang().to_string();
        let models = models_for(
            &mut *self.host,
            &lang,
            self.layout.dialect.as_deref(),
            &self.config,
        );
        self.predict_dict = models.dict;
        self.predict_rescorer = models.rescorer;
        self.usual_forms = forms_for(&mut *self.host, &lang, &self.config);
        // The languages typed with it: what was learned in the last ones is
        // kept first. None on a layout prediction does not follow.
        self.flush_other_words();
        self.others = if self.layout.prediction_enabled {
            other_languages(&mut *self.host, &lang, &self.config)
        } else {
            Vec::new()
        };
        self.update_weights();
        self.text_rules = Arc::new(self.host.text_rules(&lang));
        self.word_list = self.host.word_list(&lang).map(Arc::new);
        self.word_end = None;
        // The text is the same; only the language reading it changed. Its
        // models know nothing of words in another one, which costs only
        // their context. The old language's strip goes.
        self.clear_strip();
        self.out.push(Action::ModelsChanged);
        self.out.push(Action::Keymap);
        self.redraw();
    }

    /// Open the layout picker: one popup slot per enabled layout,
    /// the current one marked. Returns false when there is nothing to pick
    /// from, so the caller can fall back to an ordinary tap (a cycle).
    ///
    /// The mark is a read-only checkbox: this picker
    /// *chooses* a layout, it does not edit which layouts are enabled —
    /// that set comes from `--enabled-layouts` and belongs to whoever
    /// deployed the kiosk, not to whoever is standing at it.
    pub(crate) fn open_layout_picker(&mut self) -> bool {
        let ids: Vec<String> = self
            .enabled_layouts
            .iter()
            .filter(|id| id.as_str() != "emoji")
            .cloned()
            .collect();
        if ids.len() < 2 {
            return false;
        }
        let labels: Vec<KeyOutput> = ids
            .iter()
            .map(|id| {
                let mark = if *id == self.layout.id {
                    "\u{2713} "
                } else {
                    ""
                };
                KeyOutput::Text {
                    text: format!("{mark}{}", layout_code(id)),
                }
            })
            .collect();
        log::info!(target: LOG_TARGET,
            "osk_daemon: layout picker → {ids:?} (current {:?})",
            self.layout.id
        );
        self.variant_popup = Some(labels);
        self.layout_popup_ids = Some(ids);
        self.strip_menu = None;
        // The picker is a list of layouts, not alternatives to one key,
        // so it keeps the full-width strip presentation rather than
        // floating above the globe.
        self.popup_anchor = None;
        self.note_popup_dirty();
        true
    }

    #[allow(clippy::too_many_lines)] // one match arm per key action
    pub(crate) fn apply_action(&mut self, act: KeyAction, time_ms: u64) {
        // The space bar's last space, which a second space may make a full
        // stop of, and what the key before typed: any key takes them.
        let space_before = self.space_typed_at.take();
        let typed_before = self.last_typed.take();
        // What a key that changes the text finds before the caret: the
        // space a strip word typed, which only that key may move. Shift,
        // view and layout keys leave it: switching to the symbols view to
        // reach a question mark must not.
        let auto_space = matches!(
            act,
            KeyAction::Space | KeyAction::Enter | KeyAction::Backspace | KeyAction::Tab
        ) && std::mem::take(&mut self.auto_space);
        // These three change what the client already holds, which retires
        // any swipe-alternate offer: the swiped word stops being the last
        // thing in the buffer, so "replace it" no longer has a target.
        // (Plain characters go through `commit_output`, which does the
        // same.) Shift, view and layout keys leave the text alone and are
        // deliberately not listed — switching to the symbols view to look
        // for a punctuation mark should not throw the alternates away.
        // So does an undo chip's: the corrected word stops being the last
        // thing typed. Before Space's own autocorrection, which may arm a
        // new one.
        if matches!(
            act,
            KeyAction::Space | KeyAction::Enter | KeyAction::Backspace | KeyAction::Tab
        ) {
            self.dismiss_swipe_alternates();
            self.drop_autocorrect_undo();
        }
        match act {
            KeyAction::Shift => {
                // An explicit tap is the user's decision, so stop
                // auto-capitalisation from undoing it on the next
                // `surrounding_text` for this same context. Set for BOTH
                // directions: turning Shift on where auto-caps would not
                // have is just as deliberate as turning it off.
                self.auto_caps_overridden = true;
                // A tap always clears caps lock, so the long-press
                // state has an obvious way out — the same key that set
                // it. Falls through to the ordinary toggle below, which
                // takes the view back to Base.
                if self.shift_locked {
                    log::info!(target: LOG_TARGET, "osk_daemon: caps lock off");
                    self.shift_locked = false;
                    self.switch_view(ViewId::Base);
                    self.redraw();
                    return;
                }
                // Tap toggles Base ↔ Shift. No lock/latch distinction yet —
                // once shifted, the next tap goes through as the shift view
                // and stays there until the user hits shift again.
                let target = match self.current_view {
                    ViewId::Shift => ViewId::Base,
                    _ => ViewId::Shift,
                };
                self.switch_view(target);
            }
            KeyAction::SwitchView(v) => {
                self.switch_view(v);
            }
            KeyAction::Backspace => {
                // Backspace with a mark armed cancels the dead key
                // instead of deleting the previous character — nothing
                // has been committed yet, so there is nothing to delete.
                if let Some(mark) = self.pending_dead.take() {
                    log::info!(target: LOG_TARGET, "osk_daemon: dead key {mark:?} cancelled by backspace");
                    self.redraw();
                    return;
                }

                // In the emoji search view, backspace edits the query
                // (and re-ranks the results) instead of deleting text.
                if let Some(q) = self.emoji_search.as_mut() {
                    q.pop();
                    self.update_emoji_hits();
                    self.redraw();
                    return;
                }
                self.send_keycode(14, time_ms);
                self.prediction_backspace();
                self.redraw();
            }
            KeyAction::Enter => {
                self.send_keycode(28, time_ms);
                // Enter ends the word. Route it through prediction_observe
                // rather than dropping current_word on the floor — see the
                // note on Space below.
                self.prediction_observe('\n');
                self.suggestions.clear();
                self.redraw();
            }
            KeyAction::Tab => {
                // No modifier, deliberately: `commit_output`'s keycode path
                // would apply Shift whenever the shifted view is live, and
                // auto-capitalisation makes it live on every empty field,
                // which turned Tab into Shift+Tab and walked the form
                // backwards. Any latched Shift is also dropped on the
                // protocol side first, in case an earlier path left it set.
                if self.shift_held {
                    self.out.push(Action::Modifiers(0));
                    self.shift_held = false;
                }
                self.send_keycode(15, time_ms);
                // Tab ends the word and leaves the field, same as Enter.
                self.prediction_observe('\t');
                self.suggestions.clear();
                self.redraw();
            }
            KeyAction::Space => {
                // Dead key + space is how you type the accent itself, so
                // it commits the spacing form and swallows the space
                // rather than emitting an accent AND a space.
                if let Some(mark) = self.pending_dead.take() {
                    let text = osk_core::deadkey::spacing_form(mark).to_string();
                    log::info!(target: LOG_TARGET,
                        "osk_daemon: dead key {mark:?} + space → {}",
                        logged(&text, self.content_sensitive)
                    );
                    self.commit_output(&KeyOutput::Text { text }, time_ms);
                    self.redraw();
                    return;
                }
                // A second space, quickly: the sentence ends (`word. `).
                if self.double_space_full_stop(space_before, auto_space, time_ms) {
                    self.redraw();
                    return;
                }
                // Autocorrect (opt-in): if the top suggestion is a
                // correction of the just-typed word, replace it. The
                // correction path commits "<word> " with its own trailing
                // space and leaves an undo chip, so skip the normal space
                // keystroke below when it fires.
                let corrected = self.config.autocorrect
                    && !self.current_word.is_empty()
                    && self.try_autocorrect(WordEnd::Space);
                // Or the text rules type it (a space after `«` and its
                // no-break space types nothing).
                let plain = !corrected && self.type_by_rules(' ', auto_space).is_none();
                if plain {
                    // Explicitly drop the Shift modifier on the protocol
                    // side before sending Space — every Keycode-commit
                    // path leaves shift_held=false, but a sequence that
                    // exits commit_output via early return (panic in
                    // send_keycode, IM-v2 grab acquisition mid-modifier)
                    // could leave it stuck high. Sending Shift+Space gets
                    // interpreted by some apps as "select-line", which
                    // is the worst possible side-effect. Belt-and-braces.
                    if self.shift_held {
                        self.out.push(Action::Modifiers(0));
                        self.shift_held = false;
                    }
                    self.send_keycode(57, time_ms);
                    // Space is how a word normally ends, so it flushes the
                    // word in progress as a typed comma or full stop does:
                    // the context ring and --learn-user-words see it.
                    // prediction_observe clears current_word itself, and
                    // does nothing when prediction is off.
                    self.prediction_observe(' ');
                    self.suggestions.clear();
                }
                // A space after a word, the correction's or the key's: the
                // first of two that end the sentence.
                if (corrected || plain) && self.space_ends_word(typed_before) {
                    self.space_typed_at = Some(time_ms);
                }
                // After space, auto-unshift: mobile-keyboard UX expects
                // a one-shot shift to apply to a single word, not the
                // whole session. Caps LOCK is the opposite promise — it
                // holds until tapped off — so it survives space.
                if matches!(self.current_view, ViewId::Shift) && !self.shift_locked {
                    self.current_view = ViewId::Base;
                }
                self.redraw();
            }
            KeyAction::Globe | KeyAction::SwitchLayout => {
                // Leaving the emoji picker entirely — drop any live search.
                self.emoji_search = None;
                self.emoji_hits.clear();
                // On the emoji picker, Globe (and the "ABC" key that
                // piggy-backs on this action) means "return to whatever
                // language layout I was on before the emoji tap", not
                // "cycle languages". Otherwise: normal language cycle.
                if self.layout.id == "emoji"
                    && let Some(prev_id) = self.prev_layout_id.take()
                {
                    // Clone the next-layout definition before any &mut
                    // self calls so we don't hold `self.catalog`
                    // immutably across `flush_ime_on_layout_change`.
                    let prev = self.catalog.get(&prev_id).cloned();
                    if let Some(prev) = prev {
                        log::info!(target: LOG_TARGET, "osk_daemon: leave emoji → {prev_id}");
                        // Third copy of the layout-change body, now also
                        // funnelled — see the note in `cycle_layout`.
                        self.switch_layout_to(prev);
                        return;
                    }
                }
                self.cycle_layout();
            }
            KeyAction::Emoji => {
                if self.config.no_emoji {
                    log::info!(target: LOG_TARGET, "osk_daemon: --no-emoji set, ignoring emoji key");
                    return;
                }
                // Switch to the emoji layout if it's in the enabled set.
                // Remember where we came from so Globe/ABC can return.
                if self.enabled_layouts.iter().any(|s| s == "emoji") {
                    let emoji = self.catalog.get("emoji").cloned();
                    if let Some(emoji) = emoji {
                        self.prev_layout_id = Some(self.layout.id.clone());
                        // The layout-change body, funnelled like the
                        // others: pending dead key cleared, swipe
                        // alternates dismissed, key repeat cancelled, fonts
                        // ensured for the new layout. One deliberate
                        // difference: the emoji
                        // layout disables prediction, and we keep the
                        // language's dictionary bound so the user comes
                        // back to familiar suggestions after closing the
                        // picker. Both handles are `Arc`, so this is two
                        // refcount bumps.
                        let keep_dict = self.predict_dict.clone();
                        let keep_rescorer = Arc::clone(&self.predict_rescorer);
                        let keep_forms = self.usual_forms.clone();
                        let keep_others = std::mem::take(&mut self.others);
                        self.switch_layout_to(emoji);
                        self.predict_dict = keep_dict;
                        self.predict_rescorer = keep_rescorer;
                        self.usual_forms = keep_forms;
                        self.others = keep_others;
                        self.update_weights();
                    }
                } else {
                    log::info!(target: LOG_TARGET, "osk_daemon: emoji layout not enabled, ignoring");
                }
            }
            KeyAction::Hide => {
                log::info!(target: LOG_TARGET, "osk_daemon: Hide key → hiding OSK");
                self.set_visible(false);
            }
        }
    }

    /// Drop any armed dead-key mark. A pending combining mark belongs to
    /// the layout and the focus it was armed in: carrying it across a
    /// layout switch or a hide/show would silently accent an unrelated
    /// later keystroke, possibly on a layout where that accent does not
    /// exist.
    pub(crate) fn clear_pending_dead(&mut self) {
        if let Some(mark) = self.pending_dead.take() {
            log::debug!(target: LOG_TARGET, "osk_daemon: dropping armed dead key {mark:?}");
        }
    }

    /// Apply the focused field's content type: privacy, and the keypad.
    ///
    /// `sensitive` turns prediction, learning and swipe off for the field.
    ///
    /// `numeric` swaps in the keypad, remembering what to go back to. It
    /// bypasses `--enabled-layouts` deliberately: that set is what the
    /// GLOBE key may cycle through, a choice about the user's options,
    /// whereas this is the application stating what the field accepts. A
    /// deployment that lists only `us` still gets a keypad on a number
    /// field, which is the point.
    /// Swap the comma key for `@` while an email field is focused, and
    /// back again afterwards.
    ///
    /// `@` is the one character an email address needs that a letter
    /// layout hides behind the symbol page, and the comma is the one
    /// bottom-row key an address never wants.
    ///
    /// Only keys that really are a comma are touched, per view. Mapping
    /// the base view's comma cell onto the same position in the shift view
    /// does NOT work — us-intl's shift row is a key shorter and that
    /// position is the globe, which would have been replaced by `@`.
    ///
    /// The shift view simply has no comma. That is fine because an email
    /// field also suppresses auto-capitalisation (see `apply_auto_caps`),
    /// so the base view is the one on screen — without that, auto-caps
    /// showed the shift page and the swap appeared not to happen at all.
    ///
    /// Each cell's original label and output are recorded so the revert
    /// restores exactly what was there, `,` on one page and `!` on the
    /// other, without assuming either.
    pub(crate) fn set_email_key(&mut self, on: bool) {
        use osk_core::layout::def::{KeyOutput, ViewId};
        self.content_email = on;
        if on != self.email_key_cells.is_empty() {
            return;
        }
        if on {
            for (vi, view) in self.layout.views.iter_mut().enumerate() {
                if !matches!(view.id, ViewId::Base | ViewId::Shift) {
                    continue;
                }
                for (ri, row) in view.rows.iter_mut().enumerate() {
                    for (ci, key) in row.keys.iter_mut().enumerate() {
                        if !matches!(&key.output, KeyOutput::Text { text } if text == ",") {
                            continue;
                        }
                        self.email_key_cells.push(EmailKeyCell {
                            view: vi,
                            row: ri,
                            col: ci,
                            label: std::mem::replace(&mut key.label, "@".to_string()),
                            output: std::mem::replace(
                                &mut key.output,
                                KeyOutput::Text {
                                    text: "@".to_string(),
                                },
                            ),
                        });
                    }
                }
            }
            if !self.email_key_cells.is_empty() {
                log::info!(target: LOG_TARGET, "osk_daemon: email field → comma key shows @");
            }
        } else {
            for cell in std::mem::take(&mut self.email_key_cells) {
                if let Some(key) = self
                    .layout
                    .views
                    .get_mut(cell.view)
                    .and_then(|v| v.rows.get_mut(cell.row))
                    .and_then(|r| r.keys.get_mut(cell.col))
                {
                    key.label = cell.label;
                    key.output = cell.output;
                }
            }
        }
    }

    pub(crate) fn apply_content_type(&mut self, sensitive: bool, numeric: bool, kind: FieldKind) {
        let email = kind == FieldKind::Email;
        self.set_email_key(email);
        self.content_url = kind == FieldKind::Url;
        // Suppressing auto-caps is not enough on its own: `activate`
        // arms Shift before the content type arrives, so an email field
        // came up on the shifted page — which is also the page that has
        // no comma, so the `@` swap appeared not to work at all. Undo the
        // arm, unless the user is holding or has locked Shift themselves.
        if email
            && self.current_view == ViewId::Shift
            && !self.held_shift.is_held()
            && !self.shift_locked
        {
            self.switch_view(ViewId::Base);
        }
        if sensitive != self.content_sensitive {
            log::info!(target: LOG_TARGET, "osk_daemon: content sensitive = {sensitive}");
            self.content_sensitive = sensitive;
            if sensitive {
                // Drop everything prediction holds: the field before this
                // one may have left a partial word, context, an undo chip
                // or swipe alternates whose timers would refill the strip.
                self.reset_prediction_state();
            }
        }
        let want_numeric = numeric && !self.content_sensitive;
        let on_numeric = self.layout.id == "numeric";
        if want_numeric && !on_numeric {
            let Some(def) = self.catalog.get("numeric") else {
                return;
            };
            log::info!(target: LOG_TARGET, "osk_daemon: numeric field → keypad layout");
            self.auto_layout_prev = Some(self.layout.id.clone());
            self.switch_layout_to(def.clone());
        } else if !want_numeric
            && on_numeric
            && let Some(prev) = self.auto_layout_prev.take()
            && let Some(def) = self.catalog.get(&prev)
        {
            log::info!(target: LOG_TARGET, "osk_daemon: leaving numeric field → back to {prev}");
            self.switch_layout_to(def.clone());
        }
    }
}

impl Engine {
    pub(crate) fn send_keycode(&mut self, code: u32, time_ms: u64) {
        // The press and the release carry DISTINCT timestamps (t, t+2),
        // which is what a client needs to see them as a press and a
        // release rather than one event; a wall-clock gap adds nothing on
        // top of that, and the platform sends them without one.
        self.out.push(Action::Key { code, time_ms });
    }

    /// Type the queued payload then exit. Used when `--daemon-type-payload`
    /// was passed; each tap commits the entire payload.
    pub(crate) fn type_payload(&mut self) {
        let Some(payload) = self.config.payload.clone() else {
            return;
        };
        log::info!(target: LOG_TARGET,
            "osk_daemon: typing payload on tap ({} chars)",
            payload.len()
        );
        self.type_text(&payload, 0);
        // Terminating Enter so foot's read-loop flushes.
        self.send_keycode(28, 0);
    }

    /// The key, and whether with Shift, that types `c` on the uploaded
    /// keymap (US QWERTY before one is uploaded).
    fn key_for(&self, c: char) -> Option<(u32, bool)> {
        match &self.keymap {
            Some(k) => k.key_of(c),
            None => crate::keymap::ascii_to_evdev(c),
        }
        // Return and Tab read back as control characters, which are not
        // text; a composer's commit can still end in a new line or a tab.
        .or(match c {
            '\n' => Some((28, false)),
            '\t' => Some((15, false)),
            _ => None,
        })
    }

    /// What a key types on the uploaded keymap (US QWERTY before one is
    /// uploaded).
    pub(crate) fn char_for(&self, code: u32, shift: bool) -> Option<char> {
        match &self.keymap {
            Some(k) => k.char_of(code, shift),
            None => crate::keymap::evdev_to_ascii(code, shift),
        }
    }

    /// Whether the uploaded keymap types every character of `text`.
    pub(crate) fn can_type(&self, text: &str) -> bool {
        text.chars().all(|c| self.key_for(c).is_some())
    }

    /// Type `text` on the virtual keyboard, key by key through the
    /// uploaded keymap. A character it has no key for is skipped; callers
    /// that must not type half a word check [`App::can_type`] first.
    pub(crate) fn type_text(&mut self, text: &str, time_ms: u64) {
        for c in text.chars() {
            let Some((code, shift)) = self.key_for(c) else {
                // Not the character: on this path a password field is not
                // known to be one.
                log::debug!(target: LOG_TARGET, "osk_daemon: a character has no key on this keymap; skipped");
                continue;
            };
            if shift != self.shift_held {
                self.out.push(Action::Modifiers(u32::from(shift)));
                self.shift_held = shift;
            }
            self.send_keycode(code, time_ms);
        }
        if self.shift_held {
            self.out.push(Action::Modifiers(0));
            self.shift_held = false;
        }
    }

    /// Type `base` composed with `mark`, the dead key armed: the
    /// composed character is not on the keymap, so it goes as text.
    fn commit_composed(&mut self, mark: char, base: char, time_ms: u64) {
        let composed = osk_core::deadkey::compose(base, mark);
        log::info!(target: LOG_TARGET,
            "osk_daemon: dead key {mark:?} + {} → {}",
            logged(&base, self.content_sensitive),
            logged(&composed, self.content_sensitive)
        );
        self.commit_output(&KeyOutput::Text { text: composed }, time_ms);
    }

    pub(crate) fn commit_output(&mut self, out: &KeyOutput, time_ms: u64) {
        // Typing a new character closes the autocorrect undo window, and
        // with it any swipe-alternate offer: the swiped word is no longer
        // the last thing in the client, so it can no longer be replaced.
        // Both leave the strip with their offer, whatever the key types.
        self.drop_autocorrect_undo();
        self.dismiss_swipe_alternates();
        // The space a strip word typed, if it is what this key finds before
        // the caret: only this key may move it.
        let auto_space = std::mem::take(&mut self.auto_space);
        self.typed_by_rules = false;
        self.space_typed_at = None;
        self.last_typed = None;
        match out {
            KeyOutput::Keycode { code } => {
                let want_shift = matches!(self.current_view, ViewId::Shift);
                // A pending dead key absorbs this keystroke: compose and
                // commit text instead of forwarding the raw keycode,
                // since the composed character is not on the keymap.
                if let Some(mark) = self.pending_dead.take()
                    && let Some(base) = self.char_for(*code, want_shift)
                {
                    self.commit_composed(mark, base, time_ms);
                    return;
                }
                // Autocorrect on the word the character ends, and the text
                // rules, which may type something else in its place.
                let typed = self.char_for(*code, want_shift);
                if let Some(c) = typed
                    && self.type_character(c, auto_space)
                {
                    return;
                }
                if want_shift != self.shift_held {
                    self.out.push(Action::Modifiers(u32::from(want_shift)));
                    self.shift_held = want_shift;
                }
                self.send_keycode(*code, time_ms);
                if self.shift_held {
                    self.out.push(Action::Modifiers(0));
                    self.shift_held = false;
                }
                // Observe for prediction: what the key types on the
                // uploaded keymap. A key that types nothing readable (a
                // caret movement) leaves prediction not knowing the text.
                if let Some(ch) = typed {
                    self.prediction_observe(ch);
                    self.typed_after_correction(&ch.to_string());
                } else {
                    self.prediction_lost_track();
                }
            }
            KeyOutput::Editing { action } => {
                // Ctrl+<letter>. `MOD_CTRL` is the xkb Control mod bit;
                // the depressed-mask is what `modifiers` takes, so the
                // chord is "hold ctrl, tap the key, release ctrl".
                //
                // Any latched Shift goes down first: Ctrl+Shift+V is
                // paste-without-formatting in a browser, not paste, and
                // auto-capitalisation leaves the shifted view live on an
                // empty field — the same trap that sent Tab backwards.
                const MOD_CTRL: u32 = 4;
                if self.shift_held {
                    self.shift_held = false;
                }
                self.out.push(Action::Modifiers(MOD_CTRL));
                self.send_keycode(action.keycode(), time_ms);
                self.out.push(Action::Modifiers(0));
                log::info!(target: LOG_TARGET, "osk_daemon: editing command {:?}", action.label());
                // These rewrite the field wholesale, so the word being
                // predicted is no longer what the client holds.
                self.prediction_lost_track();
            }
            KeyOutput::Text { text } => {
                // Same absorption for text keys (complex-script layouts).
                if let Some(mark) = self.pending_dead.take()
                    && let Some(base) = text.chars().next()
                    && text.chars().count() == 1
                {
                    self.commit_composed(mark, base, time_ms);
                    return;
                }
                // Recents LRU — only on the emoji layout. Most-recently
                // committed emoji floats to the front; dupes get lifted.
                if self.layout.id == "emoji" && !text.is_empty() {
                    // The LRU semantics live in osk_core's RecentEmojis
                    // (move-to-front, cap 50) rather than being open-coded
                    // here a second time. Persistence stays in the daemon:
                    // the core type deliberately has no filesystem opinion.
                    let mut lru = osk_core::emoji::RecentEmojis::new(RECENTS_CAP);
                    for g in self.recents.iter().rev() {
                        lru.record(g.clone());
                    }
                    lru.record(text.clone());
                    self.recents = lru.iter().map(ToOwned::to_owned).collect();
                    self.out.push(Action::SaveRecents(self.recents.clone()));
                }
                let mut one = text.chars();
                if let (Some(c), None) = (one.next(), one.next())
                    && self.layout.id != "emoji"
                    && self.type_character(c, auto_space)
                {
                    return;
                }
                if self.typed_by_im() {
                    self.ime_commit_string(text);
                } else {
                    self.type_text(text, time_ms);
                }
                // Prediction: observe each char typed via Text path too.
                for c in text.chars() {
                    self.prediction_observe(c);
                }
                self.typed_after_correction(text);
            }
            KeyOutput::DeadKey { mark } => {
                // Pressing a second dead key commits the first as its
                // standalone accent — the conventional way to type the
                // accent itself — and arms the new one.
                if let Some(prev) = self.pending_dead.replace(*mark) {
                    let text = osk_core::deadkey::spacing_form(prev).to_string();
                    self.commit_output(&KeyOutput::Text { text }, time_ms);
                    self.pending_dead = Some(*mark);
                }
                log::info!(target: LOG_TARGET, "osk_daemon: dead key {mark:?} armed");
            }
            KeyOutput::None => {}
        }
    }
}

/// Short code shown on the globe key. Takes a layout id like
/// `"fr-azerty"` or `"us-intl"` and returns `"FR"` / `"US"` — the user
/// sees what's active, phone-keyboard style. Purely cosmetic; the
/// layout id is the source of truth for cycling.
#[must_use]
pub fn layout_code(id: &str) -> String {
    // The VARIANT has to survive, or two enabled layouts show the same
    // code and the globe key cannot tell them apart. Keeping only the
    // first segment collided three ways among the shipped set —
    // `us`/`us-intl`, `pt`/`pt-br`, `sr`/`sr-latn` — and `us` with
    // `us-intl` is the pair a deployment is most likely to enable
    // together, since one exists precisely to add accents to the other.
    let mut parts = id.split('-');
    let base = parts.next().unwrap_or(id).to_uppercase();
    match parts.next() {
        // Three characters of the variant: enough to read (`US-INT`,
        // `FR-AZE`, `PT-BR`) and short enough for a one-unit keycap.
        Some(v) if !v.is_empty() => {
            let v: String = v.chars().take(3).collect::<String>().to_uppercase();
            format!("{base}-{v}")
        }
        _ => base,
    }
}

/// Does this keycap carry `letter`, ignoring case?
///
/// The swipe matcher asks for the letters of a DICTIONARY word, which are
/// lower case, while the keycaps of the shifted view are upper case, as
/// on every empty field (auto-capitalisation). Without key centres the
/// geometry term drops out and every glide returns the same frequent
/// word.
pub(crate) fn key_label_is(label: &str, letter: char) -> bool {
    label
        .chars()
        .next()
        .is_some_and(|c| c.to_lowercase().eq(letter.to_lowercase()))
}

#[cfg(test)]
mod tests {
    /// Shift or caps lock makes every letter cap upper case while the
    /// matcher asks for the lower-case letters of a dictionary word.
    #[test]
    fn the_swipe_grid_matches_keycaps_in_either_case() {
        assert!(super::key_label_is("h", 'h'), "base view");
        assert!(super::key_label_is("H", 'h'), "shifted view");
        assert!(super::key_label_is("Å", 'å'), "non-ascii shifted cap");
        assert!(super::key_label_is("å", 'å'));
        assert!(!super::key_label_is("j", 'h'), "a different letter");
        assert!(!super::key_label_is("", 'h'), "an empty cap");
        // Multi-character caps (space, ABC, ?123) match on their first
        // character only.
        assert!(!super::key_label_is("ABC", 'h'));
    }
}
