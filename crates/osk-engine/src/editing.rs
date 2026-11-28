//! The editing panel (`Config::editing_panel`): keys over the letters that
//! edit the field rather than type into it: select all, copy, cut and paste; undo and redo;
//! the caret moved by arrows, Home and End, or the selection stretched by
//! them with Select on; Backspace. Reached by a long press on the emoji
//! key, or from the clipboard panel's ✎.
//!
//! Each command goes out as the key or the chord a physical keyboard would
//! send, which every platform already takes: the arrows, Home and End
//! (with Shift while Select is on), and Ctrl with a letter for the rest,
//! undo Ctrl+Z and redo Ctrl+Shift+Z. A client that keeps no undo of its
//! own (WebKit-WPE) does nothing with those, as with any keyboard's.

use crate::LOG_TARGET;
use crate::action::Action;
use crate::clipboard::{PanelKey, fill_rows, panel_key};
use crate::session::Engine;
use osk_core::layout::KeyAction;
use osk_core::layout::def::Row;

/// The editing panel's layout id: a layout the engine makes.
pub(crate) const EDITING_ID: &str = "editing";

/// The xkb modifier bits the chords are pressed with.
const MOD_SHIFT: u32 = 1;
const MOD_CTRL: u32 = 4;

/// What a key of the editing panel does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EditKey {
    /// Select the field's whole text.
    SelectAll,
    /// Copy the selection.
    Copy,
    /// Cut it.
    Cut,
    /// Paste.
    Paste,
    /// Undo the field's last edit.
    Undo,
    /// Redo it.
    Redo,
    /// The caret to the line's start.
    Home,
    /// To its end.
    End,
    /// A character back.
    Left,
    /// A line up.
    Up,
    /// A line down.
    Down,
    /// A character on.
    Right,
    /// The arrows, Home and End stretch the selection, or move the caret.
    Select,
    /// Delete back.
    Backspace,
}

impl EditKey {
    /// The evdev key it presses, and whether with Ctrl (and Shift).
    fn chord(self) -> Option<(u32, u32)> {
        Some(match self {
            Self::SelectAll => (30, MOD_CTRL),
            Self::Copy => (46, MOD_CTRL),
            Self::Cut => (45, MOD_CTRL),
            Self::Paste => (47, MOD_CTRL),
            Self::Undo => (44, MOD_CTRL),
            Self::Redo => (44, MOD_CTRL | MOD_SHIFT),
            Self::Home => (102, 0),
            Self::End => (107, 0),
            Self::Left => (105, 0),
            Self::Up => (103, 0),
            Self::Down => (108, 0),
            Self::Right => (106, 0),
            Self::Select | Self::Backspace => return None,
        })
    }

    /// Whether it moves the caret, which Select makes stretch the selection.
    fn moves(self) -> bool {
        matches!(
            self,
            Self::Home | Self::End | Self::Left | Self::Up | Self::Down | Self::Right
        )
    }
}

/// What a panel's key that is not a clip says.
pub(crate) fn panel_label(key: &PanelKey) -> String {
    match key {
        PanelKey::Back => "ABC",
        PanelKey::Clear => "Clear",
        PanelKey::ToEditing => "\u{270E} Edit",
        PanelKey::ToClipboard => "\u{1F4CB}",
        PanelKey::Edit(k) => match k {
            EditKey::SelectAll => "Select all",
            EditKey::Copy => "Copy",
            EditKey::Cut => "Cut",
            EditKey::Paste => "Paste",
            EditKey::Undo => "\u{21B6} Undo",
            EditKey::Redo => "\u{21B7} Redo",
            EditKey::Home => "\u{21E4}",
            EditKey::End => "\u{21E5}",
            EditKey::Left => "\u{25C0}",
            EditKey::Up => "\u{25B2}",
            EditKey::Down => "\u{25BC}",
            EditKey::Right => "\u{25B6}",
            EditKey::Select => "Select",
            EditKey::Backspace => "\u{232B}",
        },
        PanelKey::Clip(_) | PanelKey::Nothing => "",
    }
    .to_string()
}

impl Engine {
    /// Open the editing panel over the keys, as many rows as they have.
    /// Whether it opened: not without `--editing-panel`.
    pub(crate) fn open_editing(&mut self) -> bool {
        use EditKey as E;
        if !self.config.editing_panel {
            return false;
        }
        let rows = self.panel_rows();
        let mut panel: Vec<Vec<PanelKey>> = [
            vec![E::SelectAll, E::Copy, E::Cut, E::Paste],
            vec![E::Undo, E::Redo, E::Home, E::End],
            vec![E::Select, E::Left, E::Up, E::Down, E::Right],
        ]
        .into_iter()
        .take(rows - 1)
        .map(|r| r.into_iter().map(PanelKey::Edit).collect())
        .collect();
        let mut last = vec![PanelKey::Back];
        if self.config.clipboard_history {
            last.push(PanelKey::ToClipboard);
        }
        last.push(PanelKey::Edit(E::Backspace));
        panel.push(last);
        let mut view_rows: Vec<Row> = panel
            .iter()
            .map(|r| Row {
                height_units: 1.0,
                keys: r.iter().map(|k| panel_key(panel_label(k))).collect(),
            })
            .collect();
        fill_rows(&mut view_rows, &mut panel, rows);
        let def = self.panel_def(EDITING_ID, "Editing", view_rows);
        log::info!(target: LOG_TARGET, "osk_daemon: editing panel");
        self.show_panel(def, panel);
        true
    }

    /// A key of the editing panel: its chord pressed, the arrows with Shift
    /// while Select is on; Select turned on or off; Backspace as the
    /// letters' own. What prediction knew of the text goes, the field's to
    /// say again.
    pub(crate) fn edit_key(&mut self, key: EditKey, time_ms: u64) {
        match key {
            EditKey::Select => {
                self.clipboard.select = !self.clipboard.select;
                self.note_full_repaint();
            }
            EditKey::Backspace => self.apply_action(KeyAction::Backspace, time_ms),
            _ => {
                let Some((code, mut mods)) = key.chord() else {
                    return;
                };
                if key.moves() && self.clipboard.select {
                    mods |= MOD_SHIFT;
                }
                if self.shift_held {
                    self.shift_held = false;
                }
                if mods != 0 {
                    self.out.push(Action::Modifiers(mods));
                }
                self.send_keycode(code, time_ms);
                if mods != 0 {
                    self.out.push(Action::Modifiers(0));
                }
                log::info!(target: LOG_TARGET, "osk_daemon: editing panel: {key:?}");
                if key != EditKey::Copy {
                    self.prediction_lost_track();
                }
            }
        }
        self.redraw();
    }

    /// The editing panel's Select key, lit while it is on.
    pub(crate) fn select_cell(&self) -> Option<(usize, usize)> {
        if self.layout.id != EDITING_ID || !self.clipboard.select {
            return None;
        }
        let panel = self.clipboard.panel.as_ref()?;
        panel.iter().enumerate().find_map(|(r, row)| {
            row.iter()
                .position(|k| *k == PanelKey::Edit(EditKey::Select))
                .map(|c| (r, c))
        })
    }
}
