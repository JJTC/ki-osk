//! What was copied (`Config::clipboard_history`): the clipboard's recent
//! texts and those pinned, for the strip's paste chip and the clipboard
//! panel. The platform says what is copied ([`crate::Event::Copied`]) and
//! keeps the pins ([`crate::Event::PinnedClips`],
//! [`crate::Action::SavePinnedClips`]); the recent ones live in memory
//! only.

use crate::LOG_TARGET;
use crate::action::Action;
use crate::session::Engine;
use osk_core::layout::def::{Key, KeyOutput, Row, View};
use osk_core::layout::{LayoutDef, ViewId};

/// How many recent clips are kept.
pub(crate) const RECENT_MAX: usize = 12;

/// How many clips may be pinned.
pub(crate) const PINNED_MAX: usize = 24;

/// How long after a copy the strip offers to paste it, in milliseconds:
/// long enough to go to another app and find its field.
pub(crate) const OFFER_MS: u64 = 180_000;

/// The longest text kept, in characters: a whole document copied is not
/// one to offer on the strip.
pub(crate) const CLIP_MAX_CHARS: usize = 20_000;

/// A text copied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Clip {
    /// What was copied.
    pub(crate) text: String,
    /// When, on the input clock.
    pub(crate) at: u64,
    /// A password or the like (the platform's say): offered masked, and
    /// never in the panel or pinned.
    pub(crate) sensitive: bool,
}

/// The clipboard's history.
#[derive(Debug, Default)]
pub(crate) struct Clipboard {
    /// The latest first, without repeats.
    recent: Vec<Clip>,
    /// Pinned texts, the latest pinned first.
    pinned: Vec<String>,
    /// The latest clip was pasted from the strip: not offered again.
    used: bool,
    /// The text the strip's paste chip pastes, while it shows it
    /// ([`Engine::offer_paste`]); the next key clears it.
    pub(crate) offer: Option<String>,
    /// What each key of the clipboard panel or the editing panel does, row
    /// by row, while one is open ([`Engine::open_clipboard`],
    /// [`Engine::open_editing`]).
    pub(crate) panel: Option<Vec<Vec<PanelKey>>>,
    /// The editing panel's arrows select ([`crate::editing::EditKey::Select`]).
    pub(crate) select: bool,
}

impl Clipboard {
    /// `text` was copied at `at`: it comes first, once. Whether it was
    /// kept (not empty, not too long).
    pub(crate) fn copied(&mut self, text: &str, at: u64, sensitive: bool) -> bool {
        if text.trim().is_empty() || text.chars().count() > CLIP_MAX_CHARS {
            return false;
        }
        self.recent.retain(|c| c.text != text);
        self.recent.insert(
            0,
            Clip {
                text: text.to_string(),
                at,
                sensitive,
            },
        );
        self.recent.truncate(RECENT_MAX);
        self.used = false;
        true
    }

    /// The latest clip while it is new: copied within [`OFFER_MS`] of
    /// `now`, and not pasted from the strip yet. Each field focused
    /// meanwhile is offered it: a copy can land while the field it was
    /// copied from still has the focus, before the one it is for.
    pub(crate) fn fresh(&self, now: u64) -> Option<&Clip> {
        if self.used {
            return None;
        }
        self.recent
            .first()
            .filter(|c| now.saturating_sub(c.at) <= OFFER_MS)
    }

    /// The latest clip was pasted from the strip: it is not offered again.
    pub(crate) fn mark_used(&mut self) {
        self.used = true;
    }

    /// What the panel lists, each with whether it is pinned: the pinned
    /// first, then the recent ones not pinned, none sensitive.
    pub(crate) fn entries(&self) -> Vec<(String, bool)> {
        let pinned = self.pinned.iter().map(|t| (t.clone(), true));
        let recent = self
            .recent
            .iter()
            .filter(|c| !c.sensitive && !self.pinned.contains(&c.text))
            .map(|c| (c.text.clone(), false));
        pinned.chain(recent).collect()
    }

    /// Pin `text`, or unpin it if it is pinned: whether it is pinned now.
    pub(crate) fn toggle_pin(&mut self, text: &str) -> bool {
        if let Some(i) = self.pinned.iter().position(|t| t == text) {
            self.pinned.remove(i);
            return false;
        }
        self.pinned.insert(0, text.to_string());
        self.pinned.truncate(PINNED_MAX);
        true
    }

    /// Forget the recent clips; the pinned stay.
    pub(crate) fn clear_recent(&mut self) {
        self.recent.clear();
    }

    /// The pinned texts, as the platform kept them.
    pub(crate) fn set_pinned(&mut self, pinned: Vec<String>) {
        self.pinned = pinned;
        self.pinned.retain(|t| !t.trim().is_empty());
        self.pinned.truncate(PINNED_MAX);
    }

    /// The pinned texts, for the platform to keep.
    pub(crate) fn pinned(&self) -> &[String] {
        &self.pinned
    }
}

/// `text` shortened for a key or a chip: on one line, at most `max`
/// characters, an ellipsis for the rest.
pub(crate) fn shown(text: &str, max: usize) -> String {
    let line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= max {
        return line;
    }
    let head: String = line.chars().take(max.saturating_sub(1)).collect();
    format!("{}\u{2026}", head.trim_end())
}

/// The clipboard panel's layout id: a layout the engine makes, never one
/// of the catalog's.
pub(crate) const PANEL_ID: &str = "clipboard";

/// Whether `id` is a panel's the engine makes (the clipboard's, the
/// editing one's): never a layout to start on, nor one the deployment's
/// additions go over.
pub(crate) fn is_panel(id: &str) -> bool {
    id == PANEL_ID || id == crate::editing::EDITING_ID
}

/// How much of a clip a panel key shows, in characters.
const PANEL_SHOWN_CHARS: usize = 28;

/// What a key of the clipboard panel or the editing panel does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PanelKey {
    /// Paste this text.
    Clip(String),
    /// Back to the letters.
    Back,
    /// Forget the recent clips.
    Clear,
    /// To the editing panel.
    ToEditing,
    /// To the clipboard panel.
    ToClipboard,
    /// An editing key ([`crate::editing::EditKey`]).
    Edit(crate::editing::EditKey),
    /// Nothing: the panel is empty there.
    Nothing,
}

impl Engine {
    /// The platform says `text` was copied: it joins the history, and the
    /// strip offers to paste it if the keyboard is on a field with nothing
    /// typed yet. Nothing without `--clipboard-history`.
    pub(crate) fn copied(&mut self, text: &str, sensitive: bool) {
        if !self.config.clipboard_history || !self.clipboard.copied(text, self.now, sensitive) {
            return;
        }
        log::info!(target: LOG_TARGET,
            "osk_daemon: copied {} character(s){}",
            text.chars().count(),
            if sensitive { ", sensitive" } else { "" }
        );
        if self.visible && self.im_active {
            self.offer_paste();
        }
    }

    /// The strip offers the latest clip, while it is new and until it is
    /// pasted ([`Clipboard::fresh`]), as a chip a tap pastes (`📋 text`,
    /// masked when sensitive), only where nothing is being typed and the
    /// strip offers nothing else of the kind. The next key takes it.
    pub(crate) fn offer_paste(&mut self) {
        if !self.config.clipboard_history
            || !self.current_word.is_empty()
            || self.layout.ime.is_some()
            || is_panel(&self.layout.id)
            || self.shows_undo_chip()
            || self.swipe_alternates.is_some()
        {
            return;
        }
        let Some(clip) = self.clipboard.fresh(self.now).cloned() else {
            return;
        };
        let label = if clip.sensitive {
            "\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}".to_string()
        } else {
            shown(&clip.text, crate::text::UNDO_SHOWN_CHARS)
        };
        self.suggestions = vec![format!("{PASTE_MARK} {label}")];
        self.suggestions_for.clear();
        self.clipboard.offer = Some(clip.text);
        self.note_strip_dirty();
        self.redraw();
    }

    /// Open the clipboard panel, over the keys: the clips, pinned first, two
    /// to a row, and a row with the way back and Clear. As many rows as the
    /// keys it covers, so the keyboard keeps its height. Whether it opened:
    /// not without `--clipboard-history`.
    pub(crate) fn open_clipboard(&mut self) -> bool {
        if !self.config.clipboard_history {
            return false;
        }
        let (def, panel) = self.panel_layout(self.panel_rows());
        log::info!(target: LOG_TARGET,
            "osk_daemon: clipboard panel: {} clip(s)",
            panel.iter().flatten().filter(|k| matches!(k, PanelKey::Clip(_))).count()
        );
        self.show_panel(def, panel);
        true
    }

    /// How many rows a panel has: as many as the keys it covers, so the
    /// keyboard keeps its height.
    pub(crate) fn panel_rows(&self) -> usize {
        self.layout
            .views
            .iter()
            .find(|v| v.id == ViewId::Base)
            .map_or(4, |v| v.rows.len())
            .clamp(2, 6)
    }

    /// Show a panel, `def` and what its keys do, over the keys: the layout
    /// it covers remembered for the way back (another panel's, not), its
    /// language's models kept meanwhile, as the emoji picker keeps them.
    pub(crate) fn show_panel(&mut self, def: LayoutDef, panel: Vec<Vec<PanelKey>>) {
        if !is_panel(&self.layout.id) && self.layout.id != "emoji" {
            self.prev_layout_id = Some(self.layout.id.clone());
        }
        let prev = self.prev_layout_id.clone();
        let keep_dict = self.predict_dict.clone();
        let keep_rescorer = std::sync::Arc::clone(&self.predict_rescorer);
        let keep_forms = self.usual_forms.clone();
        let keep_others = std::mem::take(&mut self.others);
        self.switch_layout_to(def);
        self.predict_dict = keep_dict;
        self.predict_rescorer = keep_rescorer;
        self.usual_forms = keep_forms;
        self.others = keep_others;
        self.update_weights();
        self.prev_layout_id = prev;
        self.clipboard.panel = Some(panel);
        self.redraw();
    }

    /// A panel's layout, made from the one it covers (its keymap and
    /// direction kept), with `rows` of keys labelled `label`.
    pub(crate) fn panel_def(&self, id: &str, name: &str, rows: Vec<Row>) -> LayoutDef {
        let mut def = self.layout.clone();
        def.id = id.to_string();
        def.name = name.to_string();
        def.ime = None;
        def.swipe_enabled = false;
        def.prediction_enabled = false;
        def.prediction_lang = None;
        def.dialect = None;
        def.long_press_letters = false;
        def.views = vec![View {
            id: ViewId::Base,
            rows,
        }];
        def
    }

    /// The panel's layout, `rows` rows of keys, and what each key does, row
    /// by row. Made from the layout it covers, whose keymap and direction
    /// it keeps.
    fn panel_layout(&self, rows: usize) -> (LayoutDef, Vec<Vec<PanelKey>>) {
        let entries = self.clipboard.entries();
        let mut panel: Vec<Vec<PanelKey>> = entries
            .iter()
            .take((rows - 1) * 2)
            .map(|(text, _)| PanelKey::Clip(text.clone()))
            .collect::<Vec<_>>()
            .chunks(2)
            .map(<[PanelKey]>::to_vec)
            .collect();
        if panel.is_empty() {
            panel.push(vec![PanelKey::Nothing]);
        }
        panel.push(if self.config.editing_panel {
            vec![PanelKey::Back, PanelKey::ToEditing, PanelKey::Clear]
        } else {
            vec![PanelKey::Back, PanelKey::Clear]
        });
        let pinned = |text: &str| entries.iter().any(|(t, p)| *p && t == text);
        let mut view_rows: Vec<Row> = panel
            .iter()
            .map(|row| Row {
                height_units: 1.0,
                keys: row
                    .iter()
                    .map(|k| {
                        panel_key(match k {
                            PanelKey::Clip(text) if pinned(text) => {
                                format!("\u{1F4CC} {}", shown(text, PANEL_SHOWN_CHARS))
                            }
                            PanelKey::Clip(text) => shown(text, PANEL_SHOWN_CHARS),
                            PanelKey::Nothing => "Nothing copied yet".to_string(),
                            other => crate::editing::panel_label(other),
                        })
                    })
                    .collect(),
            })
            .collect();
        fill_rows(&mut view_rows, &mut panel, rows);
        (self.panel_def(PANEL_ID, "Clipboard", view_rows), panel)
    }

    /// Leave the panel open for the layout it covered.
    pub(crate) fn leave_clipboard(&mut self) {
        self.clipboard.panel = None;
        self.clipboard.select = false;
        let prev = self
            .prev_layout_id
            .take()
            .and_then(|id| self.catalog.get(&id).cloned())
            .or_else(|| {
                self.enabled_layouts
                    .iter()
                    .find(|id| id.as_str() != "emoji")
                    .and_then(|id| self.catalog.get(id).cloned())
            });
        if let Some(prev) = prev {
            log::info!(target: LOG_TARGET, "osk_daemon: leave the panel → {}", prev.id);
            self.switch_layout_to(prev);
        }
        self.redraw();
    }

    /// A tap on the clipboard panel's key at `row`, `col`: a clip is pasted
    /// and the letters come back; Clear forgets the recent clips; ABC goes
    /// back. Whether it was the panel's.
    pub(crate) fn panel_tap(&mut self, row: usize, col: usize, time_ms: u64) -> bool {
        if !is_panel(&self.layout.id) {
            return false;
        }
        let key = self
            .clipboard
            .panel
            .as_ref()
            .and_then(|p| p.get(row))
            .and_then(|r| r.get(col))
            .cloned();
        match key {
            Some(PanelKey::Clip(text)) => {
                // The latest, pasted here, is not offered on the strip again.
                if self
                    .clipboard
                    .fresh(self.now)
                    .is_some_and(|c| c.text == text)
                {
                    self.clipboard.mark_used();
                }
                self.leave_clipboard();
                if self.restore_text(&text) {
                    log::info!(target: LOG_TARGET,
                        "osk_daemon: pasted {} character(s) from the clipboard panel",
                        text.chars().count()
                    );
                }
            }
            Some(PanelKey::Back) => self.leave_clipboard(),
            Some(PanelKey::Clear) => {
                self.clipboard.clear_recent();
                self.reopen_clipboard();
            }
            Some(PanelKey::ToEditing) => {
                self.open_editing();
            }
            Some(PanelKey::ToClipboard) => {
                self.open_clipboard();
            }
            Some(PanelKey::Edit(key)) => self.edit_key(key, time_ms),
            Some(PanelKey::Nothing) | None => {}
        }
        true
    }

    /// A long press on the clipboard panel's key at `row`, `col`: a clip is
    /// pinned, or unpinned, and the platform keeps the pins. Whether it was
    /// the panel's.
    pub(crate) fn panel_long_press(&mut self, row: usize, col: usize) -> bool {
        if self.layout.id != PANEL_ID {
            return false;
        }
        if let Some(PanelKey::Clip(text)) = self
            .clipboard
            .panel
            .as_ref()
            .and_then(|p| p.get(row))
            .and_then(|r| r.get(col))
            .cloned()
        {
            let pinned = self.clipboard.toggle_pin(&text);
            log::info!(target: LOG_TARGET,
                "osk_daemon: clipboard: a clip {}",
                if pinned { "pinned" } else { "unpinned" }
            );
            self.out
                .push(Action::SavePinnedClips(self.clipboard.pinned().to_vec()));
            self.reopen_clipboard();
        }
        true
    }

    /// The panel again, its clips as they are now, over the same layout.
    fn reopen_clipboard(&mut self) {
        let (def, panel) = self.panel_layout(self.panel_rows());
        self.show_panel(def, panel);
    }
}

/// A panel's key labelled `label`: one the engine handles by its place.
pub(crate) fn panel_key(label: String) -> Key {
    Key {
        width_units: 1.0,
        label,
        output: KeyOutput::None,
        long_press: Vec::new(),
        action: None,
    }
}

/// Blank rows before a panel's last, until it has `rows`, so the keyboard
/// keeps its height.
pub(crate) fn fill_rows(view_rows: &mut Vec<Row>, panel: &mut Vec<Vec<PanelKey>>, rows: usize) {
    while view_rows.len() < rows {
        let at = view_rows.len() - 1;
        view_rows.insert(
            at,
            Row {
                height_units: 1.0,
                keys: vec![panel_key(String::new())],
            },
        );
        panel.insert(at, vec![PanelKey::Nothing]);
    }
}

/// What starts the strip's paste chip.
pub(crate) const PASTE_MARK: char = '\u{1F4CB}';

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_comes_first_once_and_is_fresh_until_pasted() {
        let mut c = Clipboard::default();
        assert!(c.copied("one", 1_000, false));
        assert!(c.copied("two", 2_000, false));
        assert!(c.copied("one", 3_000, false));
        assert_eq!(c.entries(), [("one".into(), false), ("two".into(), false)]);
        assert_eq!(
            c.fresh(3_000 + OFFER_MS).map(|c| c.text.as_str()),
            Some("one")
        );
        assert!(c.fresh(3_001 + OFFER_MS).is_none(), "too old");
        c.mark_used();
        assert!(c.fresh(3_000).is_none(), "pasted");
        assert!(!c.copied("  \n", 4_000, false), "nothing to keep");
    }

    #[test]
    fn pinned_come_first_and_the_sensitive_are_never_listed() {
        let mut c = Clipboard::default();
        c.copied("a note", 1_000, false);
        c.copied("hunter2", 2_000, true);
        c.copied("an address", 3_000, false);
        assert!(c.toggle_pin("a note"));
        assert_eq!(
            c.entries(),
            [("a note".into(), true), ("an address".into(), false)]
        );
        c.clear_recent();
        assert_eq!(c.entries(), [("a note".into(), true)]);
        assert!(!c.toggle_pin("a note"));
        assert_eq!(c.entries(), Vec::<(String, bool)>::new());
        assert_eq!(c.fresh(3_000).map(|c| c.text.as_str()), None);
    }

    #[test]
    fn recent_clips_are_capped() {
        let mut c = Clipboard::default();
        for i in 0..20 {
            c.copied(&format!("clip {i}"), i, false);
        }
        assert_eq!(c.entries().len(), RECENT_MAX);
        assert_eq!(c.entries()[0].0, "clip 19");
    }

    #[test]
    fn a_long_text_is_shown_on_one_line_cut_short() {
        assert_eq!(shown("one\ntwo  three", 24), "one two three");
        assert_eq!(shown("abcdefghij", 5), "abcd\u{2026}");
    }
}
