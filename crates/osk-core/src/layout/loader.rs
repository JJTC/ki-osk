//! The layout catalog: the layouts installed beside the keyboard, from the
//! language packs of ki-osk-lang-content, over the one built in.
//!
//! Search order, lowest to highest priority:
//!
//!   1. Built in: the numeric keypad, `numeric.json` (it types no language)
//!   2. `/usr/share/ki-osk/layouts/`
//!   3. `$XDG_DATA_DIRS/ki-osk/layouts/` (colon-split, the first the most
//!      important)
//!   4. `$XDG_DATA_HOME/ki-osk/layouts/`
//!   5. `$KI_OSK_DATA_DIR/layouts/` (several directories, separated as
//!      `PATH`'s are, the first the most important)
//!   6. Caller-supplied `--layouts-dir` paths (in declared order)
//!
//! Each layer overrides earlier layers by `id`. New `id`s just append —
//! which is all a pack's layouts do, each in a file of its own.
//!
//! Loader policy: a malformed layout file logs `WARN`, is dropped, and the
//! catalog continues. The daemon never refuses to start because of a bad
//! layout file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use thiserror::Error;

use super::def::{LayoutDef, LayoutError, LayoutExt, LayoutId};

/// Result of loading the built-in catalog.
pub type Catalog = BTreeMap<LayoutId, LayoutDef>;

/// Errors specific to catalog loading.
#[derive(Debug, Error)]
pub enum LoadError {
    /// Underlying layout validation error.
    #[error(transparent)]
    Layout(#[from] LayoutError),
    /// Same id appears in two different layout files.
    #[error("duplicate layout id: {0}")]
    DuplicateId(LayoutId),
}

/// The layouts a keyboard can show.
pub struct LayoutCatalog {
    layouts: Catalog,
}

impl LayoutCatalog {
    /// The layouts built into the binary: the numeric keypad alone. Every
    /// language's layouts are data, installed from its pack.
    ///
    /// # Errors
    /// Returns a `LoadError` if a built-in layout fails validation or two
    /// share an id (a broken build, not a user mistake).
    pub fn builtin() -> Result<Self, LoadError> {
        let mut map: Catalog = BTreeMap::new();
        for src in builtin_sources() {
            let def = LayoutDef::from_json(src)?;
            if map.contains_key(&def.id) {
                return Err(LoadError::DuplicateId(def.id));
            }
            map.insert(def.id.clone(), def);
        }
        Ok(Self { layouts: map })
    }

    /// Merge a user-supplied JSON layout into an existing catalog. A layout
    /// with the same id replaces the built-in one (for distribution overrides).
    ///
    /// # Errors
    /// Propagates `LayoutError` from parsing/validation.
    pub fn merge(&mut self, src: &str) -> Result<(), LoadError> {
        let def = LayoutDef::from_json(src)?;
        self.layouts.insert(def.id.clone(), def);
        Ok(())
    }

    /// The installed layouts: every `*.json` of the resolved layout
    /// directories (see the module docs) on top of the built-in set, then
    /// `extra`, the callers' `--layouts-dir` paths, highest priority.
    ///
    /// Each `*.json` in a directory is parsed independently. Files that
    /// fail to parse / validate log a warning and are dropped — the
    /// daemon continues with whatever did load. This avoids a single
    /// typo'd user-dir layout taking the kiosk down.
    ///
    /// # Errors
    /// Returns `LoadError` only if the *built-in* set fails to load
    /// (which would indicate a broken build, not a user mistake).
    pub fn with_overlays(extra: &[PathBuf]) -> Result<Self, LoadError> {
        Self::from_dirs(&resolve_overlay_dirs(extra))
    }

    /// The layouts of `dirs` alone (later ones winning) on top of the
    /// built-in set, nothing taken from the environment: for a platform
    /// that knows where its data is (an app's files), and for tests.
    ///
    /// # Errors
    /// As [`Self::with_overlays`].
    pub fn from_dirs(dirs: &[PathBuf]) -> Result<Self, LoadError> {
        let mut cat = Self::builtin()?;
        for dir in dirs {
            cat.merge_dir(dir);
        }
        Ok(cat)
    }

    /// Scan `dir` for `*.json` and merge each. Per-file errors are
    /// logged and skipped; the catalog is left in a valid state.
    fn merge_dir(&mut self, dir: &Path) {
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                log::warn!("layouts: cannot read overlay dir {}: {e}", dir.display());
                return;
            }
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|d| d.path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        files.sort(); // deterministic load order across runs
        for path in files {
            match std::fs::read_to_string(&path) {
                Ok(src) => match LayoutDef::from_json(&src) {
                    Ok(def) => {
                        log::info!("layouts: overlay {} → id={}", path.display(), def.id);
                        self.layouts.insert(def.id.clone(), def);
                    }
                    Err(e) => log::warn!("layouts: dropping {}: {e}", path.display()),
                },
                Err(e) => log::warn!("layouts: cannot read {}: {e}", path.display()),
            }
        }
    }

    /// Borrow a layout by id.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&LayoutDef> {
        self.layouts.get(id)
    }

    /// Iterate all layouts in id order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &LayoutDef)> {
        self.layouts.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Count of known layouts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layouts.len()
    }

    /// True when no layouts are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }
}

/// Resolve the ordered list of layout directories from the environment
/// and caller flags. Returns paths from lowest to highest priority — the
/// caller iterates and applies in order so later layers win.
///
/// Order:
///   `/usr/share/ki-osk/layouts/`
///   each entry of `$XDG_DATA_DIRS` joined with `ki-osk/layouts/`, the
///   last first: the first listed is the most important
///   `$XDG_DATA_HOME/ki-osk/layouts/` (or `~/.local/share/...` when unset)
///   `$KI_OSK_DATA_DIR/layouts/`, of each of its directories, the last
///   first: the first is the most important
///   each path in `extra` (caller's `--layouts-dir` flag, in order)
///
/// Non-existent paths are kept in the list — the caller's `merge_dir`
/// silently skips them.
fn resolve_overlay_dirs(extra: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();

    // Hard-coded system path. Distros that install layouts under a
    // different prefix can override via XDG_DATA_DIRS.
    dirs.push(PathBuf::from("/usr/share/ki-osk/layouts"));

    if let Ok(xdg_dirs) = std::env::var("XDG_DATA_DIRS") {
        for d in xdg_dirs.split(':').filter(|s| !s.is_empty()).rev() {
            dirs.push(PathBuf::from(d).join("ki-osk/layouts"));
        }
    }

    // XDG_DATA_HOME falls back to ~/.local/share.
    let user_data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    if let Some(p) = user_data {
        dirs.push(p.join("ki-osk/layouts"));
    }

    for d in crate::data_paths::override_dirs().into_iter().rev() {
        dirs.push(d.join("layouts"));
    }

    dirs.extend_from_slice(extra);
    dirs
}

/// The catalog osk-core's tests read: the layouts of the packs `make
/// fetch-lang` installs, over the built-in keypad.
#[cfg(test)]
pub(crate) fn test_catalog() -> LayoutCatalog {
    let dir = crate::data_paths::checkout_data_dir().join("layouts");
    let cat = LayoutCatalog::from_dirs(&[dir]).expect("catalog");
    assert!(
        cat.get("us").is_some(),
        "the packs' layouts are not fetched: make fetch-lang"
    );
    cat
}

/// The layouts built into the binary: the numeric keypad, which types no
/// language and so is ki-osk's own. Every other layout is language data,
/// in its language's pack.
fn builtin_sources() -> [&'static str; 1] {
    [include_str!("numeric.json")]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layouts the packs install: the fetched release's (`lang.lock`).
    fn layouts_dir() -> PathBuf {
        crate::data_paths::checkout_data_dir().join("layouts")
    }

    #[test]
    fn the_numeric_keypad_alone_is_built_in() {
        let cat = LayoutCatalog::builtin().expect("builtin layouts must load");
        let ids: Vec<&str> = cat.iter().map(|(id, _)| id).collect();
        assert_eq!(ids, ["numeric"], "languages' layouts are pack data");
    }

    #[test]
    fn the_installed_catalog_holds_every_layout_of_the_packs() {
        let cat = LayoutCatalog::from_dirs(&[layouts_dir()]).expect("catalog");
        assert!(cat.get("us").is_some(), "the en pack's us layout");
        assert!(cat.get("numeric").is_some(), "built in");
        assert!(cat.len() >= 150, "only {} layouts", cat.len());
        for (id, def) in cat.iter() {
            assert_eq!(id, def.id, "id field mismatch");
            def.validate().unwrap_or_else(|e| panic!("{id}: {e}"));
        }
    }

    /// Removing the dismiss key restores the space bar, so nothing shifts.
    ///
    /// It is off by default because it strands the keyboard: the client
    /// sends no re-enable when another field is clicked, so nothing
    /// re-activates the OSK. If the removal changed row widths every key
    /// after the space bar would move, which is the sort of thing that
    /// makes taps land one key over.
    #[test]
    fn removing_the_dismiss_key_gives_its_width_back() {
        use crate::layout::def::{KeyAction, LayoutDef};

        let dir = layouts_dir();
        for id in ["us", "us-intl", "de", "emoji"] {
            let src = std::fs::read_to_string(dir.join(format!("{id}.json")))
                .unwrap_or_else(|_| panic!("{id}.json"));
            // `from_json` injects the dismiss key, so this starts with one.
            let mut def = LayoutDef::from_json(&src).expect("parse");
            let before: Vec<Vec<f32>> = def
                .views
                .iter()
                .map(|v| {
                    v.rows
                        .iter()
                        .map(|r| r.keys.iter().map(|k| k.width_units).sum())
                        .collect()
                })
                .collect();
            // All four have a space bar, so `from_json` gave each one a
            // dismiss key; if that stops being true the removal below is
            // testing nothing.
            assert!(
                def.views
                    .iter()
                    .flat_map(|v| v.rows.iter())
                    .any(|r| r.keys.iter().any(|k| k.action == Some(KeyAction::Hide))),
                "{id}: expected from_json to inject a dismiss key"
            );

            def.remove_hide_key();

            assert!(
                !def.views
                    .iter()
                    .flat_map(|v| v.rows.iter())
                    .any(|r| r.keys.iter().any(|k| k.action == Some(KeyAction::Hide))),
                "{id}: a dismiss key survived removal"
            );
            for (vi, view) in def.views.iter().enumerate() {
                for (ri, row) in view.rows.iter().enumerate() {
                    let total: f32 = row.keys.iter().map(|k| k.width_units).sum();
                    assert!(
                        (total - before[vi][ri]).abs() < 0.001,
                        "{id} view {vi} row {ri}: width changed {} → {total}",
                        before[vi][ri]
                    );
                }
            }
            // Idempotent, and harmless on a layout that no longer has one.
            def.remove_hide_key();
        }
    }

    /// Every Latin letter that takes diacritics gets its standard menu,
    /// and `o` offers `ø` — the specific gap that surfaced this.
    #[test]
    fn accent_alternates_fill_in_the_standard_menus() {
        use crate::layout::def::{KeyOutput, LayoutDef, ViewId};

        let dir = layouts_dir();
        let src = std::fs::read_to_string(dir.join("us-intl.json")).expect("us-intl.json");
        let mut def = LayoutDef::from_json(&src).expect("parse");

        // us-intl shipped alternates for `e` alone. Keep them, and keep
        // them FIRST — the layout file is the authority on ordering.
        let e_before: Vec<KeyOutput> = letter(&def, ViewId::Base, 'e')
            .expect("e")
            .long_press
            .clone();
        assert!(!e_before.is_empty(), "us-intl ships alternates on e");

        def.inject_accent_alternates();

        let o = letter(&def, ViewId::Base, 'o').expect("o");
        for want in ['ø', 'ö', 'ô', 'ó', 'ò', 'õ'] {
            assert!(
                o.long_press.contains(&KeyOutput::Text {
                    text: want.to_string()
                }),
                "long-pressing o must offer {want}, has {:?}",
                o.long_press
            );
        }
        let e = letter(&def, ViewId::Base, 'e').expect("e");
        assert_eq!(
            &e.long_press[..e_before.len()],
            &e_before[..],
            "the layout's own entries stay first"
        );
        assert!(
            e.long_press.len() > e_before.len(),
            "and the missing ones are appended"
        );

        // The shifted page offers capitals, not lowercase.
        let o_up = letter(&def, ViewId::Shift, 'O').expect("O");
        assert!(
            o_up.long_press.contains(&KeyOutput::Text {
                text: "Ø".to_string()
            }),
            "the shifted menu must be uppercase, has {:?}",
            o_up.long_press
        );
        // …and never a digraph: ß uppercases to SS, which is not an accent.
        let s_up = letter(&def, ViewId::Shift, 'S').expect("S");
        assert!(
            !s_up.long_press.contains(&KeyOutput::Text {
                text: "SS".to_string()
            }),
            "ß must be dropped from the shifted menu, not shown as SS"
        );

        // A letter with no conventional accents gets no menu.
        let q = letter(&def, ViewId::Base, 'q').expect("q");
        assert!(q.long_press.is_empty(), "q takes no diacritics");

        // Idempotent: injected on every layout adoption.
        let n = letter(&def, ViewId::Base, 'o').expect("o").long_press.len();
        def.inject_accent_alternates();
        assert_eq!(
            letter(&def, ViewId::Base, 'o').expect("o").long_press.len(),
            n,
            "injection must be idempotent"
        );
    }

    /// The key labelled `label` in `view`.
    fn letter(
        def: &crate::layout::def::LayoutDef,
        view: crate::layout::def::ViewId,
        label: char,
    ) -> Option<&crate::layout::def::Key> {
        def.views
            .iter()
            .find(|v| v.id == view)?
            .rows
            .iter()
            .flat_map(|r| r.keys.iter())
            .find(|k| k.label.chars().eq(std::iter::once(label)))
    }

    /// The Latin accent menus land on Latin letters only.
    ///
    /// `ru` and `he` began as clones of `us.json`, and the clone kept the
    /// US menus on the keycodes they sat on, so `у` and `ק` (the US `e`
    /// position) offered é è ê ë, `ф` and `ש` offered á à â ä, and `ы` and
    /// `ד` offered ß. Neither alphabet has any of them. The injection is
    /// keyed on the label, so it adds nothing to a Cyrillic or Hebrew
    /// letter. This pins both the injection and the files, with everything
    /// `--long-press-alternates` applies, while `us` keeps its menus on
    /// both letter pages.
    #[test]
    fn latin_accents_stay_off_cyrillic_and_hebrew_letters() {
        use crate::layout::def::{KeyOutput, LayoutDef, ViewId};

        // Latin script: ASCII, Latin-1, Latin Extended-A/B and IPA, plus
        // Latin Extended Additional (Vietnamese, among others).
        fn latin(c: char) -> bool {
            c.is_alphabetic()
                && (c.is_ascii_alphabetic()
                    || matches!(c, '\u{00C0}'..='\u{02AF}' | '\u{1E00}'..='\u{1EFF}'))
        }
        let dir = layouts_dir();
        let adopt = |id: &str| {
            let src = std::fs::read_to_string(dir.join(format!("{id}.json")))
                .unwrap_or_else(|_| panic!("{id}.json"));
            let mut def = LayoutDef::from_json(&src).expect("parse");
            def.inject_accent_alternates();
            def.inject_editing_alternates();
            def
        };

        // The letter each layout has where US has `e`: proof that the
        // layout is in its own script, so the check below is not vacuous.
        for (id, on_e) in [("ru", 'у'), ("he", 'ק')] {
            let def = adopt(id);
            assert!(
                letter(&def, ViewId::Base, on_e).is_some(),
                "{id}: no {on_e} key on the base view"
            );
            for view in &def.views {
                for key in view.rows.iter().flat_map(|r| &r.keys) {
                    let offered: Vec<&str> = key
                        .long_press
                        .iter()
                        .filter_map(|o| match o {
                            KeyOutput::Text { text } if text.chars().any(latin) => {
                                Some(text.as_str())
                            }
                            _ => None,
                        })
                        .collect();
                    assert!(
                        offered.is_empty(),
                        "{id} {:?}: {:?} offers Latin {offered:?}",
                        view.id,
                        key.label
                    );
                }
            }
        }

        let us = adopt("us");
        for (view, label, want) in [
            (ViewId::Base, 'e', "é"),
            (ViewId::Base, 'a', "à"),
            (ViewId::Base, 'n', "ñ"),
            (ViewId::Shift, 'E', "É"),
            (ViewId::Shift, 'O', "Ø"),
        ] {
            let key = letter(&us, view, label).unwrap_or_else(|| panic!("us {view:?}: no {label}"));
            assert!(
                key.long_press.contains(&KeyOutput::Text {
                    text: want.to_string()
                }),
                "us {view:?}: {label} should offer {want}, has {:?}",
                key.long_press
            );
        }
    }

    /// Long-press on the conventional letters offers the clipboard and
    /// editing commands, without losing the accents already there.
    #[test]
    fn editing_alternates_are_appended_to_the_conventional_letters() {
        use crate::layout::def::{EditAction, KeyOutput, LayoutDef};

        let dir = layouts_dir();
        let src = std::fs::read_to_string(dir.join("us.json")).expect("us.json");
        let mut def = LayoutDef::from_json(&src).expect("parse");

        // What `a` offered before, so the append can be shown not to
        // replace it — a long press on `a` must still reach á à â ä.
        let accents_before = find_key(&def, 30).map_or(0, |k| k.long_press.len());

        def.inject_editing_alternates();

        for (code, want) in [
            (30u32, EditAction::SelectAll),
            (45, EditAction::Cut),
            (46, EditAction::Copy),
            (47, EditAction::Paste),
        ] {
            let key = find_key(&def, code).unwrap_or_else(|| panic!("keycode {code} in us.json"));
            assert!(
                key.long_press
                    .contains(&KeyOutput::Editing { action: want }),
                "keycode {code} should offer {want:?}, has {:?}",
                key.long_press
            );
        }
        let a = find_key(&def, 30).expect("a");
        assert_eq!(
            a.long_press.len(),
            accents_before + 1,
            "the command is APPENDED; the accents must survive"
        );
        // `z` carries none: there is no Undo, as cog does not act on
        // Ctrl+Z.
        let z = find_key(&def, 44).expect("z");
        assert!(
            !z.long_press
                .iter()
                .any(|o| matches!(o, KeyOutput::Editing { .. })),
            "z should offer no editing command"
        );
        // A letter with no conventional command must be untouched.
        let q = find_key(&def, 16).expect("q");
        assert!(
            !q.long_press
                .iter()
                .any(|o| matches!(o, KeyOutput::Editing { .. })),
            "q has no editing command bound to it"
        );

        // Idempotent: injected on every layout adoption.
        def.inject_editing_alternates();
        let a = find_key(&def, 30).expect("a");
        assert_eq!(
            a.long_press
                .iter()
                .filter(|o| matches!(o, KeyOutput::Editing { .. }))
                .count(),
            1,
            "injection must be idempotent"
        );
    }

    /// First key in the base view emitting `code`.
    fn find_key(
        def: &crate::layout::def::LayoutDef,
        code: u32,
    ) -> Option<&crate::layout::def::Key> {
        use crate::layout::def::{KeyOutput, ViewId};
        def.views
            .iter()
            .find(|v| v.id == ViewId::Base)?
            .rows
            .iter()
            .flat_map(|r| r.keys.iter())
            .find(|k| matches!(k.output, KeyOutput::Keycode { code: c } if c == code))
    }

    /// A layout whose home row has no spacer must still get a Tab (us-intl,
    /// de, gb, es, fr-azerty).
    #[test]
    fn tab_is_injected_even_without_a_spacer_to_repurpose() {
        use crate::layout::def::{KeyAction, LayoutDef};
        const TAB: &str = "\u{21e5}";
        let dir = layouts_dir();
        // A layout whose home row has NO spacer must still get a Tab.
        for id in ["us-intl", "de", "gb", "es", "fr-azerty"] {
            let src = std::fs::read_to_string(dir.join(format!("{id}.json")))
                .unwrap_or_else(|_| panic!("{id}.json"));
            let mut d = LayoutDef::from_json(&src).expect("parse");
            d.inject_tab_key();
            let base = d
                .views
                .iter()
                .find(|v| v.id == crate::layout::def::ViewId::Base)
                .expect("base view");
            let shift_row = base
                .rows
                .iter()
                .position(|r| r.keys.iter().any(|k| k.action == Some(KeyAction::Shift)))
                .expect("a shift row");
            let tab = &base.rows[shift_row - 1].keys[0];
            assert_eq!(tab.label, TAB, "{id}: no Tab above Shift");
            assert_eq!(
                tab.action,
                Some(KeyAction::Tab),
                "{id}: Tab is not the action"
            );
            // Idempotent here too — inserting twice would push the letters
            // right by a whole key each adoption.
            let n = base.rows[shift_row - 1].keys.len();
            d.inject_tab_key();
            let base = d
                .views
                .iter()
                .find(|v| v.id == crate::layout::def::ViewId::Base)
                .expect("base view");
            assert_eq!(
                base.rows[shift_row - 1].keys.len(),
                n,
                "{id}: not idempotent"
            );
        }
    }

    #[test]
    fn tab_key_injection_puts_a_real_tab_above_shift() {
        use crate::layout::def::{KeyAction, KeyOutput, LayoutDef};
        const TAB: &str = "\u{21e5}";

        let dir = layouts_dir();
        let src = std::fs::read_to_string(dir.join("us.json")).expect("us.json");
        let mut def = LayoutDef::from_json(&src).expect("parse");

        let widths: Vec<Vec<f32>> = def
            .views
            .iter()
            .map(|v| {
                v.rows
                    .iter()
                    .map(|r| r.keys.iter().map(|k| k.width_units).sum())
                    .collect()
            })
            .collect();

        def.inject_tab_key();

        let mut views_with_tab = 0;
        for (vi, view) in def.views.iter().enumerate() {
            // Row widths must be untouched, or every key below shifts.
            for (ri, row) in view.rows.iter().enumerate() {
                let total: f32 = row.keys.iter().map(|k| k.width_units).sum();
                assert!(
                    (total - widths[vi][ri]).abs() < 0.001,
                    "view {vi} row {ri}: width changed {} → {total}",
                    widths[vi][ri]
                );
            }
            let Some(shift_row) = view
                .rows
                .iter()
                .position(|r| r.keys.iter().any(|k| k.action == Some(KeyAction::Shift)))
            else {
                // No Shift (symbol pages) → no Tab, by design.
                assert!(
                    !view
                        .rows
                        .iter()
                        .any(|r| r.keys.iter().any(|k| k.label == TAB)),
                    "view {vi} has no Shift, so it should have no Tab either"
                );
                continue;
            };
            assert!(shift_row > 0, "us.json has Shift below the top row");
            let tab = &view.rows[shift_row - 1].keys[0];
            assert_eq!(tab.label, TAB, "view {vi}: Tab is not directly above Shift");
            assert!(
                matches!(tab.output, KeyOutput::Keycode { code: 15 }),
                "Tab must emit KEY_TAB (15), not commit text — committing \\t \
                 inserts a tab INTO the field instead of moving focus: {:?}",
                tab.output
            );
            assert!(
                tab.width_units >= 1.0,
                "Tab is too narrow to hit: {}",
                tab.width_units
            );
            // …and it must be an ACTION, not just that keycode. A bare
            // keycode commit applies the Shift modifier whenever the
            // shifted view is live, and auto-capitalisation makes it live
            // on every empty field — which sent Shift+Tab and walked the
            // form backwards, re-arming on each empty field it reached.
            assert_eq!(
                tab.action,
                Some(KeyAction::Tab),
                "view {vi}: Tab must be KeyAction::Tab so it is emitted \
                 unmodified, like Enter and Backspace"
            );
            views_with_tab += 1;
        }
        assert!(
            views_with_tab >= 2,
            "expected Tab on the base and shift views"
        );

        // Idempotent: the daemon injects on every layout adoption.
        def.inject_tab_key();
        for view in &def.views {
            for row in &view.rows {
                assert!(
                    row.keys.iter().filter(|k| k.label == TAB).count() <= 1,
                    "injection must be idempotent"
                );
            }
        }
    }

    /// A user-supplied layout file with a known id must REPLACE the
    /// built-in layout, not merge with it. The override carries the
    /// new `name` and `prediction_lang` through unchanged.
    #[test]
    fn with_overlays_user_dir_replaces_builtin_id() {
        let tmp = std::env::temp_dir().join(format!("ki-osk-overlay-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let f = tmp.join("numeric.json");
        std::fs::write(
            &f,
            r#"{
            "schema_version": 1,
            "id": "numeric",
            "name": "Custom keypad",
            "swipe_enabled": false,
            "views": [{"id": "base", "rows": [
                {"height_units": 1.0, "keys": [
                    {"width_units": 1.0, "label": "z",
                     "output": {"kind": "keycode", "code": 44}}
                ]}
            ]}]
        }"#,
        )
        .unwrap();
        let cat = LayoutCatalog::with_overlays(std::slice::from_ref(&tmp)).unwrap();
        let pad = cat.get("numeric").unwrap();
        assert_eq!(pad.name, "Custom keypad");
        assert_eq!(
            pad.views[0].rows[0].keys.len(),
            1,
            "override carried through"
        );
        std::fs::remove_dir_all(&tmp).ok();
    }

    /// New ids in a user dir are appended; built-in layouts stay
    /// alongside.
    #[test]
    fn with_overlays_appends_new_id() {
        let tmp = std::env::temp_dir().join(format!("ki-osk-overlay-new-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let f = tmp.join("klingon.json");
        std::fs::write(
            &f,
            r#"{
            "schema_version": 1,
            "id": "klingon",
            "name": "Klingon (PqaD)",
            "views": [{"id": "base", "rows": [
                {"height_units": 1.0, "keys": [
                    {"width_units": 1.0, "label": "Q",
                     "output": {"kind": "text", "text": "tlhIngan"}}
                ]}
            ]}]
        }"#,
        )
        .unwrap();
        let cat = LayoutCatalog::with_overlays(std::slice::from_ref(&tmp)).unwrap();
        assert!(cat.get("klingon").is_some(), "new id appears in catalog");
        assert!(cat.get("numeric").is_some(), "built-in set untouched");
        std::fs::remove_dir_all(&tmp).ok();
    }

    /// A malformed layout file must NOT crash the loader. Logs a warn
    /// and falls back to whatever existed before.
    #[test]
    fn with_overlays_skips_malformed_files() {
        let tmp = std::env::temp_dir().join(format!("ki-osk-overlay-bad-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("broken.json"), "{not valid json").unwrap();
        // Build still succeeds — broken file dropped, built-in set served.
        let cat = LayoutCatalog::with_overlays(std::slice::from_ref(&tmp)).unwrap();
        assert!(cat.get("numeric").is_some());
        std::fs::remove_dir_all(&tmp).ok();
    }

    /// Layouts marked with a `schema_version` higher than the loader
    /// understands are rejected so the daemon doesn't apply unknown
    /// invariants.
    #[test]
    fn with_overlays_rejects_unknown_schema() {
        let tmp =
            std::env::temp_dir().join(format!("ki-osk-overlay-future-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("future.json"),
            r#"{
            "schema_version": 99,
            "id": "future",
            "name": "future",
            "views": [{"id":"base","rows":[
                {"height_units":1.0,"keys":[
                    {"width_units":1.0,"label":"a",
                     "output":{"kind":"keycode","code":30}}
                ]}
            ]}]
        }"#,
        )
        .unwrap();
        let cat = LayoutCatalog::with_overlays(std::slice::from_ref(&tmp)).unwrap();
        assert!(
            cat.get("future").is_none(),
            "unknown schema version must be skipped"
        );
        std::fs::remove_dir_all(&tmp).ok();
    }

    /// Caller-supplied dirs win against any earlier resolved sources.
    /// Cheap validation: pass two dirs, second one defines the same id
    /// → second wins.
    #[test]
    fn with_overlays_later_dir_wins() {
        let base = std::env::temp_dir().join(format!("ki-osk-overlay-prio-{}", std::process::id()));
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        let body = |name: &str| {
            format!(
                r#"{{
            "schema_version": 1, "id": "us", "name": "{name}",
            "views": [{{"id":"base","rows":[
                {{"height_units":1.0,"keys":[
                    {{"width_units":1.0,"label":"a",
                     "output":{{"kind":"keycode","code":30}}}}
                ]}}
            ]}}]
        }}"#
            )
        };
        std::fs::write(dir_a.join("us.json"), body("From A")).unwrap();
        std::fs::write(dir_b.join("us.json"), body("From B")).unwrap();
        let cat = LayoutCatalog::with_overlays(&[dir_a.clone(), dir_b.clone()]).unwrap();
        assert_eq!(cat.get("us").unwrap().name, "From B");
        std::fs::remove_dir_all(&base).ok();
    }
}
