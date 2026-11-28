//! The layout format, and what the keyboard adds to a layout.
//!
//! The format — what a layout file holds and the checks it must pass — is
//! ki-osk-lang-content's (`osk_data::layout`), where the layouts are; it
//! is re-exported here. What the keyboard does with a layout beyond its
//! file is this crate's: [`LayoutExt`].

pub use osk_data::layout::{
    CURRENT_SCHEMA_VERSION, Direction, EditAction, ImeKind, Key, KeyAction, KeyOutput, LayoutDef,
    LayoutError, LayoutId, Row, View, ViewId,
};

/// What the keyboard adds to a layout: the dismiss key always, a Tab key,
/// the standard accent menus and the editing commands on request.
pub trait LayoutExt: Sized {
    /// Parse a layout file the way the keyboard loads one: validated
    /// ([`LayoutDef::parse`]), with the dismiss key before the space bar.
    ///
    /// # Errors
    /// Returns `LayoutError::Parse` on JSON errors and `LayoutError::Invalid`
    /// for semantic issues.
    fn from_json(src: &str) -> Result<Self, LayoutError>;

    /// Insert a Tab key (`⇥`) in the classic position: the left of the row
    /// directly above Shift.
    fn inject_tab_key(&mut self);

    /// Standard accent menus for the Latin letters.
    fn inject_accent_alternates(&mut self);

    /// Append clipboard / editing commands to the long-press menus of the
    /// letters they are conventionally bound to.
    fn inject_editing_alternates(&mut self);

    /// Remove the dismiss key again, giving its unit back to the space bar.
    fn remove_hide_key(&mut self);

    /// Insert a dismiss key (`⌄`, [`KeyAction::Hide`]) immediately before
    /// the space bar in every view's bottom row.
    fn inject_hide_key(&mut self);

    /// A row of the digits, 1 to 0, at the top of the letters' views (Base
    /// and Shift), as a phone's number row, where no row of digits is there
    /// already; for a right-to-left layout, whose keys are kept in reading
    /// order, 0 to 1, so they read 1 to 0 from the left all the same.
    fn inject_number_row(&mut self);

    /// Split every row of every view in two, for two thumbs: a gap a fifth
    /// of the panel's width in its middle, between the keys either side of
    /// it, or through the space bar, which becomes a space bar each side.
    fn split_rows(&mut self);
}

impl LayoutExt for LayoutDef {
    fn from_json(src: &str) -> Result<Self, LayoutError> {
        let mut def = Self::parse(src)?;
        def.inject_hide_key();
        Ok(def)
    }

    /// Insert a Tab key (`⇥`) in the classic position: the left of the
    /// row directly above Shift.
    ///
    /// Opt-in (`--tab-key`): a Tab costs width on a panel that has
    /// little to spare, and most kiosk pages are a single field where it
    /// does nothing. Applied by the daemon on every layout adoption
    /// rather than in `from_json`, because it depends on a runtime flag
    /// rather than on the layout file.
    ///
    /// Emits evdev `KEY_TAB` (15) as a raw keycode rather than a `Text`
    /// commit. Tab's job is to move focus, which the *client* does in
    /// response to a key press; committing a `\t` string would insert a
    /// tab character into the field instead — the opposite of the point.
    ///
    /// The position is found from Shift rather than hardcoded: the row
    /// above whichever row holds a [`KeyAction::Shift`] key. That also
    /// means Tab appears only on the views that *have* a Shift — the
    /// letter pages — and not on the symbol pages, which is where you
    /// would not look for it anyway.
    ///
    /// Where the row carries pads at each end (the home row is often
    /// inset half a unit on both sides) the leading pad becomes Tab and
    /// the row still sums to the same total, so no letter moves. A row
    /// with no pad gets a new key instead: rows are laid out against their
    /// own unit total, so that narrows this row's keys by a tenth and
    /// affects no other row.
    fn inject_tab_key(&mut self) {
        const TAB: &str = "\u{21e5}"; // ⇥ rightwards arrow to bar
        for view in &mut self.views {
            let Some(shift_row) = view
                .rows
                .iter()
                .position(|r| r.keys.iter().any(|k| k.action == Some(KeyAction::Shift)))
            else {
                continue; // no Shift here, so no "above Shift" either
            };
            if shift_row == 0 {
                continue; // Shift is already on the top row
            }
            let row = &mut view.rows[shift_row - 1];
            if row.keys.iter().any(|k| k.label == TAB) {
                continue; // already injected; keep this idempotent
            }
            let Some(first) = row.keys.first() else {
                continue;
            };
            // A leading spacer can simply BECOME the Tab key, which costs
            // the row nothing. Without one (a home row of letters edge to
            // edge: `us-intl`, `de`, `gb`…), insert a new key instead.
            //
            // Inserting is safe because rows are laid out independently:
            // `KeyboardLayoutCache` divides the panel width by each row's
            // OWN unit total, so the extra unit narrows this row's keys by
            // a tenth and leaves every other row alone. Physical keyboards
            // do the same thing — the row with Tab on it has narrower keys.
            if !matches!(first.output, KeyOutput::None) || first.action.is_some() {
                row.keys.insert(
                    0,
                    Key {
                        width_units: 1.0,
                        label: TAB.to_string(),
                        output: KeyOutput::Keycode { code: 15 },
                        long_press: Vec::new(),
                        action: Some(KeyAction::Tab),
                    },
                );
                continue;
            }
            // Borrow the rest of a full unit from the trailing spacer so
            // the row's total width is unchanged.
            let want = 1.0 - row.keys[0].width_units;
            if want > 0.0 {
                match row.keys.last_mut() {
                    Some(last)
                        if matches!(last.output, KeyOutput::None)
                            && last.action.is_none()
                            && last.width_units >= want =>
                    {
                        last.width_units -= want;
                    }
                    // No trailing spacer to borrow from: keep the
                    // spacer's own width rather than widening and
                    // overflowing the row.
                    _ => {}
                }
            }
            let key = &mut row.keys[0];
            key.width_units = key.width_units.max(1.0).min(1.0 + want.max(0.0));
            key.label = TAB.to_string();
            // Action, not a bare keycode — see [`KeyAction::Tab`]. The
            // output stays so a layout dump still shows what it sends,
            // but `apply_action` takes precedence and emits it unshifted.
            key.output = KeyOutput::Keycode { code: 15 };
            key.action = Some(KeyAction::Tab);
        }
    }

    /// Standard accent menus for the Latin letters.
    ///
    /// The layout JSON is the authority and its entries come first; this
    /// only appends what a letter is missing. It exists because the
    /// promised menus were mostly absent: of 155 layouts only 95 carried
    /// any `long_press` data at all, and **`us-intl` — the layout whose
    /// entire purpose is accented input — had entries for `e` and nothing
    /// else**, so long-pressing `o` offered no `ø`, `ö` or `ô`.
    ///
    /// Keyed on the key's LABEL, not its keycode. Keycodes are positional:
    /// 30 is `a` on QWERTY and `q` on AZERTY, so a keycode table would put
    /// `á à â` on the wrong letters for half the shipped layouts. The label
    /// is the character the key produces, which is exactly what the menu is
    /// about.
    ///
    /// Case follows the view, so the shifted page offers `Ø` rather than
    /// `ø`. An accent whose uppercase expands to more than one character
    /// (`ß` → `SS`) is dropped from the shifted menu rather than shown as a
    /// digraph.
    fn inject_accent_alternates(&mut self) {
        for view in &mut self.views {
            for row in &mut view.rows {
                for key in &mut row.keys {
                    // Only single-letter character keys; an action key or a
                    // multi-character cap is not a letter with accents.
                    let mut chars = key.label.chars();
                    let (Some(base), None) = (chars.next(), chars.next()) else {
                        continue;
                    };
                    if !base.is_alphabetic() || key.action.is_some() {
                        continue;
                    }
                    let upper = base.is_uppercase();
                    let lower = base.to_lowercase().next().unwrap_or(base);
                    let Some(accents) = accents_for(lower) else {
                        continue;
                    };
                    for a in accents {
                        let text = if upper {
                            let up: String = a.to_uppercase().collect();
                            // `ß` → `SS`: not an accent, so leave it out.
                            if up.chars().count() != 1 {
                                continue;
                            }
                            up
                        } else {
                            a.to_string()
                        };
                        let entry = KeyOutput::Text { text };
                        if key.long_press.contains(&entry) {
                            continue;
                        }
                        key.long_press.push(entry);
                    }
                }
            }
        }
    }

    /// Append clipboard / editing commands to the long-press menus of
    /// the letters they are conventionally bound to: `a` → Select all,
    /// `z` → Undo, `x` → Cut, `c` → Copy, `v` → Paste.
    ///
    /// A touch kiosk has no physical `Ctrl` to hold, so a long press is
    /// the only place these fit. Appended after any accents the key
    /// already offers rather than replacing them, so `a` still reaches
    /// `á à â ä`.
    ///
    /// Only touches keys whose output is the matching evdev keycode, so a
    /// layout that puts `x` somewhere else — or does not have it as a
    /// keycode at all, like the IME and complex-script layouts — is left
    /// alone. Idempotent.
    fn inject_editing_alternates(&mut self) {
        for view in &mut self.views {
            for row in &mut view.rows {
                for key in &mut row.keys {
                    let KeyOutput::Keycode { code } = key.output else {
                        continue;
                    };
                    let Some(action) = EditAction::for_keycode(code) else {
                        continue;
                    };
                    let entry = KeyOutput::Editing { action };
                    if key.long_press.contains(&entry) {
                        continue;
                    }
                    key.long_press.push(entry);
                }
            }
        }
    }

    /// Insert a dismiss key (`⌄`, [`KeyAction::Hide`]) immediately before
    /// the space bar in every view's bottom row, shrinking the space bar
    /// by one unit so the row width is unchanged. The daemon hides the OSK
    /// on this key while the field stays focused, so tapping the field
    /// again re-shows it (the auto-show path). Done here — rather than in
    /// each layout JSON — so all layouts (built-in and user overlays) get
    /// a consistent dismiss key regardless of their hand-written shape.
    /// Idempotent (skips a row that already has a hide key) and a no-op
    /// for layouts with no space bar (e.g. the numeric pad).
    /// Remove the dismiss key again, giving its unit back to the space bar.
    ///
    /// For `--no-dismiss-key`. The key is present by default; this exists
    /// for deployments that would rather the panel never went away.
    ///
    /// Returning the width matters either way: without it every key after
    /// the space bar shifts a unit and taps land one key over.
    fn remove_hide_key(&mut self) {
        for view in &mut self.views {
            for row in &mut view.rows {
                let Some(hi) = row
                    .keys
                    .iter()
                    .position(|k| k.action == Some(KeyAction::Hide))
                else {
                    continue;
                };
                let width = row.keys[hi].width_units;
                row.keys.remove(hi);
                // Hand the width back to the space bar so the row's total width
                // is unchanged; without it every key after it shifts.
                if let Some(si) = row
                    .keys
                    .iter()
                    .position(|k| k.action == Some(KeyAction::Space))
                {
                    row.keys[si].width_units += width;
                }
            }
        }
    }

    fn inject_hide_key(&mut self) {
        for view in &mut self.views {
            for row in &mut view.rows {
                if row.keys.iter().any(|k| k.action == Some(KeyAction::Hide)) {
                    continue;
                }
                let Some(si) = row
                    .keys
                    .iter()
                    .position(|k| k.action == Some(KeyAction::Space))
                else {
                    continue;
                };
                if row.keys[si].width_units > 1.0 {
                    row.keys[si].width_units -= 1.0;
                }
                row.keys.insert(
                    si,
                    Key {
                        width_units: 1.0,
                        label: "\u{2304}".to_string(), // ⌄ down arrowhead
                        output: KeyOutput::None,
                        long_press: Vec::new(),
                        action: Some(KeyAction::Hide),
                    },
                );
            }
        }
    }

    fn inject_number_row(&mut self) {
        let rtl = self.direction == Direction::Rtl;
        let is_digit = |k: &Key| {
            let mut c = k.label.chars();
            matches!((c.next(), c.next()), (Some(d), None) if d.is_ascii_digit())
        };
        for view in &mut self.views {
            if !matches!(view.id, ViewId::Base | ViewId::Shift)
                || view
                    .rows
                    .iter()
                    .any(|r| r.keys.iter().filter(|k| is_digit(k)).count() >= 8)
            {
                continue;
            }
            let mut digits: Vec<char> = "1234567890".chars().collect();
            if rtl {
                digits.reverse();
            }
            let height = view.rows.first().map_or(1.0, |r| r.height_units);
            let keys = digits
                .into_iter()
                .map(|d| Key {
                    width_units: 1.0,
                    label: d.to_string(),
                    output: KeyOutput::Text {
                        text: d.to_string(),
                    },
                    long_press: Vec::new(),
                    action: None,
                })
                .collect();
            view.rows.insert(
                0,
                Row {
                    height_units: height,
                    keys,
                },
            );
        }
    }

    fn split_rows(&mut self) {
        for view in &mut self.views {
            for row in &mut view.rows {
                split_row(row);
            }
        }
    }
}

/// Split `row` in two ([`LayoutExt::split_rows`]): a gap a quarter of its
/// units wide (a fifth of the row once added) at its middle, between the
/// keys either side (after the key the middle falls in, on a tie), or
/// through the space bar there, which becomes one each side.
fn split_row(row: &mut Row) {
    let total: f32 = row.keys.iter().map(|k| k.width_units).sum();
    if total <= 0.0 || row.keys.len() < 2 {
        return;
    }
    let mid = total / 2.0;
    let gap = Key {
        width_units: total / 4.0,
        label: String::new(),
        output: KeyOutput::None,
        long_press: Vec::new(),
        action: None,
    };
    let mut start = 0.0_f32;
    for i in 0..row.keys.len() {
        let end = start + row.keys[i].width_units;
        if end + f32::EPSILON < mid {
            start = end;
            continue;
        }
        if row.keys[i].action == Some(KeyAction::Space) && mid > start + 0.25 && mid < end - 0.25 {
            let mut right = row.keys[i].clone();
            right.width_units = end - mid;
            row.keys[i].width_units = mid - start;
            row.keys.insert(i + 1, gap);
            row.keys.insert(i + 2, right);
        } else if mid - start < end - mid {
            row.keys.insert(i, gap);
        } else {
            row.keys.insert(i + 1, gap);
        }
        return;
    }
}

/// Conventional accent menu for a lowercase Latin letter, most common
/// first — the order a mobile keyboard presents them in.
///
/// Covers the letters that actually take diacritics in the languages the
/// shipped layouts serve. A letter absent here simply gets no menu.
fn accents_for(base: char) -> Option<&'static [char]> {
    Some(match base {
        'a' => &['à', 'á', 'â', 'ä', 'æ', 'ã', 'å', 'ā'],
        'c' => &['ç', 'ć', 'č'],
        'd' => &['ð', 'ď', 'đ'],
        'e' => &['è', 'é', 'ê', 'ë', 'ē', 'ė', 'ę', 'ě'],
        'g' => &['ğ', 'ģ'],
        'i' => &['î', 'ï', 'í', 'ì', 'ī', 'į', 'ı'],
        'l' => &['ł', 'ĺ', 'ľ'],
        'n' => &['ñ', 'ń', 'ň', 'ņ'],
        'o' => &['ô', 'ö', 'ò', 'ó', 'õ', 'ø', 'œ', 'ō'],
        'r' => &['ř', 'ŕ'],
        's' => &['ß', 'ś', 'š', 'ş'],
        't' => &['ť', 'ţ', 'þ'],
        'u' => &['û', 'ü', 'ù', 'ú', 'ū', 'ů', 'ų'],
        'y' => &['ÿ', 'ý'],
        'z' => &['ž', 'ź', 'ż'],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn letters_layout(direction: &str) -> LayoutDef {
        let json = format!(
            r#"{{
            "id": "t", "name": "T", "direction": "{direction}",
            "views": [
              {{ "id": "base", "rows": [
                {{ "height_units": 1.0, "keys": [
                    {{ "width_units": 1, "label": "q", "output": {{"kind":"keycode","code":16}} }},
                    {{ "width_units": 1, "label": "w", "output": {{"kind":"keycode","code":17}} }},
                    {{ "width_units": 1, "label": "e", "output": {{"kind":"keycode","code":18}} }},
                    {{ "width_units": 1, "label": "r", "output": {{"kind":"keycode","code":19}} }}
                ]}},
                {{ "height_units": 1.0, "keys": [
                    {{ "width_units": 1.5, "label": "?123", "output": {{"kind":"none"}}, "action": {{"switch_view": "symbol1"}} }},
                    {{ "width_units": 4, "label": "space", "output": {{"kind":"keycode","code":57}}, "action": "space" }},
                    {{ "width_units": 1.5, "label": "⏎", "output": {{"kind":"keycode","code":28}}, "action": "enter" }}
                ]}}
              ]}},
              {{ "id": "symbol1", "rows": [
                {{ "height_units": 1.0, "keys": [
                    {{ "width_units": 1, "label": "1", "output": {{"kind":"text","text":"1"}} }},
                    {{ "width_units": 1, "label": "2", "output": {{"kind":"text","text":"2"}} }}
                ]}}
              ]}}
            ]
        }}"#
        );
        LayoutDef::parse(&json).expect("parses")
    }

    fn labels(row: &Row) -> Vec<String> {
        row.keys.iter().map(|k| k.label.clone()).collect()
    }

    #[test]
    fn a_number_row_tops_the_letters_views_once() {
        let mut def = letters_layout("ltr");
        def.inject_number_row();
        def.inject_number_row();
        let base = &def.views[0];
        assert_eq!(base.rows.len(), 3, "once");
        assert_eq!(
            labels(&base.rows[0]),
            ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
        );
        assert_eq!(
            base.rows[0].keys[0].output,
            KeyOutput::Text { text: "1".into() }
        );
        assert_eq!(def.views[1].rows.len(), 1, "not on a symbols view");
        let mut rtl = letters_layout("rtl");
        rtl.inject_number_row();
        assert_eq!(
            labels(&rtl.views[0].rows[0])[0],
            "0",
            "kept in reading order"
        );
    }

    #[test]
    fn a_split_row_has_a_gap_in_its_middle_and_the_space_bar_either_side() {
        let mut def = letters_layout("ltr");
        def.split_rows();
        let rows = &def.views[0].rows;
        assert_eq!(labels(&rows[0]), ["q", "w", "", "e", "r"]);
        assert!(
            (rows[0].keys[2].width_units - 1.0).abs() < 1e-6,
            "a quarter of 4 units"
        );
        assert_eq!(labels(&rows[1]), ["?123", "space", "", "space", "\u{23ce}"]);
        let space: Vec<f32> = rows[1]
            .keys
            .iter()
            .filter(|k| k.action == Some(KeyAction::Space))
            .map(|k| k.width_units)
            .collect();
        assert_eq!(space, [2.0, 2.0]);
        assert_eq!(rows[1].keys[2].output, KeyOutput::None);
        assert_eq!(rows[1].keys[2].action, None);
    }

    #[test]
    fn hide_key_injected_before_space() {
        let json = r#"{
            "id": "t", "name": "T",
            "views": [{ "id": "base", "rows": [
                { "height_units": 1.0, "keys": [
                    { "width_units": 1, "label": "a", "output": {"kind":"keycode","code":30} },
                    { "width_units": 4, "label": "space", "output": {"kind":"keycode","code":57}, "action": "space" }
                ]}
            ]}]
        }"#;
        let def = LayoutDef::from_json(json).unwrap();
        let keys = &def.views[0].rows[0].keys;
        assert_eq!(keys.len(), 3, "hide key inserted before space");
        assert_eq!(keys[1].action, Some(KeyAction::Hide));
        assert_eq!(keys[1].label, "\u{2304}");
        assert_eq!(keys[2].action, Some(KeyAction::Space));
        assert!(
            (keys[2].width_units - 3.0).abs() < f32::EPSILON,
            "space bar shrunk 4 -> 3"
        );
    }

    #[test]
    fn hide_key_noop_without_space_bar() {
        let json = r#"{
            "id": "n", "name": "N",
            "views": [{ "id": "base", "rows": [
                { "height_units": 1.0, "keys": [
                    { "width_units": 1, "label": "1", "output": {"kind":"text","text":"1"} }
                ]}
            ]}]
        }"#;
        let def = LayoutDef::from_json(json).unwrap();
        assert_eq!(
            def.views[0].rows[0].keys.len(),
            1,
            "no space bar -> no hide key"
        );
    }
}
