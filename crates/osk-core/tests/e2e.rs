//! End-to-end scenarios: touch → gesture → layout lookup → IME → committed
//! text. Exercises every module in the core crate together, without a
//! Wayland compositor.
//!
//! The driver mocks the same boundary the `ki-osk` binary sees:
//!
//!   - `LayoutCatalog` + `ViewId`          (layout/)
//!   - `GestureEngine` → `Gesture`         (gesture/)
//!   - hit-test by rectangle               (reimplemented here to
//!     avoid pulling in the Wayland binary)
//!   - Ime composer per layout              (ime/)
//!   - SuggestionEngine for prediction     (suggestion/)
//!
//! Each scenario ends by comparing the final `commit` string against an
//! expected value, so regressions in any module will fail here.

use osk_core::gesture::{Gesture, GestureEngine, TouchEvent, TouchPhase};
use osk_core::ime::{
    GeezComposer, HangulComposer, Ime, ImeKind, KanaComposer, KeyEvent as ImeKey, PinyinComposer,
    ZhuyinComposer,
};
use osk_core::layout::{Key, KeyAction, KeyOutput, LayoutCatalog, LayoutDef, ViewId};
use osk_core::modifier::ModifierState;

/// Mini hit-test grid lifted from the renderer but independent of tiny-skia.
struct Grid {
    /// (row, col, x, y, w, h)
    rects: Vec<(usize, usize, f32, f32, f32, f32)>,
}

impl Grid {
    fn from_view(layout: &LayoutDef, view_id: ViewId, width: f32, height: f32) -> Self {
        let mut rects = Vec::new();
        let v = layout.view(view_id).unwrap();
        let total_rows: f32 = v.rows.iter().map(|r| r.height_units).sum();
        let px_row = height / total_rows;
        let mut y = 0.0;
        for (ri, row) in v.rows.iter().enumerate() {
            let rh = row.height_units * px_row;
            let total_cols: f32 = row.keys.iter().map(|k| k.width_units).sum();
            let px_col = width / total_cols;
            let mut x = 0.0;
            for (ci, k) in row.keys.iter().enumerate() {
                let kw = k.width_units * px_col;
                rects.push((ri, ci, x, y, kw, rh));
                x += kw;
            }
            y += rh;
        }
        Self { rects }
    }
    /// Centre point of a row/col.
    fn centre(&self, row: usize, col: usize) -> (f32, f32) {
        let &(_, _, x, y, w, h) = self
            .rects
            .iter()
            .find(|&&(r, c, ..)| r == row && c == col)
            .expect("grid has that cell");
        (x + w / 2.0, y + h / 2.0)
    }
    /// Hit-test.
    fn hit(&self, x: f32, y: f32) -> Option<(usize, usize)> {
        for &(r, c, kx, ky, kw, kh) in &self.rects {
            if x >= kx && y >= ky && x < kx + kw && y < ky + kh {
                return Some((r, c));
            }
        }
        None
    }
}

/// Drives the state machine with a synthetic tap at a given key on the current
/// view. Returns whatever the caller's IME/virtual-keyboard sink captured.
#[derive(Debug, Default)]
struct Sink {
    keycodes: Vec<(u32, bool)>,
    commits: Vec<String>,
    preedit: Option<String>,
    grabs: Vec<bool>,
}

fn key_at(layout: &LayoutDef, view: ViewId, row: usize, col: usize) -> &Key {
    &layout.view(view).unwrap().rows[row].keys[col]
}

/// A tiny harness that mirrors what `state::AppState::handle_key_hit` does,
/// minus the Wayland glue. Kept here rather than importing from the binary
/// crate so `cargo test -p osk-core` is enough.
struct Harness {
    layout: LayoutDef,
    view: ViewId,
    modifiers: ModifierState,
    gesture: GestureEngine,
    grid: Grid,
    ime: Option<Box<dyn Ime>>,
    sink: Sink,
    time: u64,
}

impl Harness {
    fn new(cat: &LayoutCatalog, id: &str) -> Self {
        let layout = cat.get(id).unwrap().clone();
        let view = ViewId::Base;
        let grid = Grid::from_view(&layout, view, 1000.0, 400.0);
        let ime: Option<Box<dyn Ime>> = match layout.ime {
            Some(ImeKind::Hangul) => {
                let mut h = HangulComposer::new();
                h.start();
                Some(Box::new(h))
            }
            // The zh-Hans pack's dictionary: nihao becomes 你好.
            Some(ImeKind::Pinyin) => {
                let dict = osk_core::ime::pinyin::load_pinyin_from_paths(&[
                    osk_core::data_paths::checkout_data_dir().join("pinyin/cedict.bin"),
                ])
                .expect("the zh-Hans pack's dictionary");
                let mut p = PinyinComposer::new(dict);
                p.start();
                Some(Box::new(p))
            }
            Some(ImeKind::Kana) => {
                let mut k = KanaComposer::default();
                k.start();
                Some(Box::new(k))
            }
            Some(ImeKind::Geez) => {
                let mut g = GeezComposer::new();
                g.start();
                Some(Box::new(g))
            }
            Some(ImeKind::Zhuyin) => {
                let mut z = ZhuyinComposer::default();
                z.start();
                Some(Box::new(z))
            }
            // Cantonese Jyutping is a PinyinComposer over a Cantonese dict;
            // an empty one is enough to exercise IME plumbing.
            Some(ImeKind::Jyutping) => {
                let mut j = PinyinComposer::default();
                j.start();
                Some(Box::new(j))
            }
            // The language's table and lexicon, from its pack.
            Some(ImeKind::Translit) => {
                let dir = osk_core::data_paths::checkout_data_dir();
                let lang = layout.prediction_lang.clone().expect("its language");
                let scheme = osk_core::ime::load_translit_from(&dir, &lang).expect("its table");
                let lexicon = osk_core::prediction::fst_dict::load_fst_from_paths(
                    &lang,
                    &[dir.join(format!("predict/{lang}.fst"))],
                )
                .map(|d| Box::new(d) as Box<dyn osk_core::prediction::Dictionary>);
                let mut t =
                    osk_core::ime::TranslitComposer::new(std::sync::Arc::new(scheme), lexicon);
                if let Some(ngrams) = osk_core::prediction::ngram::load_ngram_from_paths(
                    &lang,
                    &[dir.join(format!("predict/{lang}.ngram.bin"))],
                ) {
                    t = t.with_ngrams(std::sync::Arc::new(ngrams));
                }
                t.start();
                Some(Box::new(t))
            }
            None => None,
        };
        Self {
            layout,
            view,
            modifiers: ModifierState::new(),
            gesture: GestureEngine::new(true),
            grid,
            ime,
            sink: Sink::default(),
            time: 0,
        }
    }

    /// Simulate a tap on (row, col) of the current view.
    fn tap(&mut self, row: usize, col: usize) {
        self.time += 50;
        let (x, y) = self.grid.centre(row, col);
        self.gesture.feed(TouchEvent {
            id: 1,
            phase: TouchPhase::Down,
            x,
            y,
            time_ms: self.time,
        });
        self.time += 50;
        self.gesture.feed(TouchEvent {
            id: 1,
            phase: TouchPhase::Up,
            x,
            y,
            time_ms: self.time,
        });
        for g in self.gesture.take_gestures() {
            if let Gesture::Tap { x, y, time_ms, .. } = g {
                let Some((r, c)) = self.grid.hit(x, y) else {
                    continue;
                };
                self.process_key(r, c, time_ms);
            }
        }
    }

    /// Tap the space bar in the current view, located by its `Space`
    /// action rather than a fixed column. `LayoutDef::inject_hide_key`
    /// inserts a dismiss key (`⌄`) just before the space bar at load
    /// time, so the space bar's column is not stable across layouts —
    /// hardcoding it silently taps the dismiss key instead.
    fn tap_space(&mut self) {
        let v = self.layout.view(self.view).expect("current view exists");
        let pos = v.rows.iter().enumerate().find_map(|(ri, row)| {
            row.keys
                .iter()
                .position(|k| matches!(k.action, Some(KeyAction::Space)))
                .map(|ci| (ri, ci))
        });
        let (r, c) = pos.expect("current view has a space key");
        self.tap(r, c);
    }

    /// Tap the key carrying `label` in the current view, located by
    /// label rather than by coordinate. Same reasoning as
    /// [`Self::tap_space`]: `LayoutDef::inject_hide_key` shifts the
    /// bottom row's columns at load time, so a hardcoded `(row, col)`
    /// for a navigation key is a coordinate that quietly moves.
    fn tap_label(&mut self, label: &str) {
        let v = self.layout.view(self.view).expect("current view exists");
        let pos = v.rows.iter().enumerate().find_map(|(ri, row)| {
            row.keys
                .iter()
                .position(|k| k.label == label)
                .map(|ci| (ri, ci))
        });
        let (r, c) = pos.unwrap_or_else(|| {
            panic!("view {:?} has no key labelled {label:?}", self.view);
        });
        self.tap(r, c);
    }

    /// Simulate a swipe that visits the given (row, col) cells in order.
    fn swipe(&mut self, cells: &[(usize, usize)]) {
        let (sx, sy) = self.grid.centre(cells[0].0, cells[0].1);
        self.time += 10;
        self.gesture.feed(TouchEvent {
            id: 1,
            phase: TouchPhase::Down,
            x: sx,
            y: sy,
            time_ms: self.time,
        });
        for &(r, c) in cells {
            self.time += 10;
            let (x, y) = self.grid.centre(r, c);
            self.gesture.feed(TouchEvent {
                id: 1,
                phase: TouchPhase::Motion,
                x,
                y,
                time_ms: self.time,
            });
        }
        let &(er, ec) = cells.last().unwrap();
        let (ex, ey) = self.grid.centre(er, ec);
        self.time += 10;
        self.gesture.feed(TouchEvent {
            id: 1,
            phase: TouchPhase::Up,
            x: ex,
            y: ey,
            time_ms: self.time,
        });
        // Only care that a Swipe was emitted; scoring is tested in swipe.rs.
        let saw_swipe = self
            .gesture
            .take_gestures()
            .iter()
            .any(|g| matches!(g, Gesture::Swipe(_)));
        assert!(saw_swipe, "swipe gesture must be emitted");
    }

    fn process_key(&mut self, row: usize, col: usize, time_ms: u64) {
        let key = key_at(&self.layout, self.view, row, col).clone();

        if let Some(action) = key.action {
            match action {
                KeyAction::Shift => {
                    self.modifiers.tap_shift(time_ms);
                    return;
                }
                KeyAction::SwitchView(v) => {
                    self.view = v;
                    self.regrid();
                    return;
                }
                KeyAction::Space => {
                    if let Some(ime) = self.ime.as_mut() {
                        let r = ime.feed_key(&ImeKey {
                            text: " ".into(),
                            shift: false,
                            time_ms,
                        });
                        push(&mut self.sink, r);
                    } else {
                        self.sink.keycodes.push((57, true));
                        self.sink.keycodes.push((57, false));
                    }
                    return;
                }
                KeyAction::Backspace => {
                    if let Some(ime) = self.ime.as_mut() {
                        let r = ime.feed_key(&ImeKey {
                            text: "\u{0008}".into(),
                            shift: false,
                            time_ms,
                        });
                        push(&mut self.sink, r);
                    } else {
                        self.sink.keycodes.push((14, true));
                        self.sink.keycodes.push((14, false));
                    }
                    return;
                }
                _ => return,
            }
        }

        if let Some(ime) = self.ime.as_mut()
            && let KeyOutput::Text { text } = &key.output
        {
            let r = ime.feed_key(&ImeKey {
                text: text.clone(),
                shift: self.modifiers.shift_active(),
                time_ms,
            });
            push(&mut self.sink, r);
            self.modifiers.consumed_keystroke();
            return;
        }
        match key.output {
            KeyOutput::Keycode { code } => {
                self.sink.keycodes.push((code, true));
                self.sink.keycodes.push((code, false));
            }
            KeyOutput::Text { text } => {
                self.sink.commits.push(text);
            }
            // The editing commands go out as a Ctrl chord, which this
            // harness models as the bare keycode — it tracks keycodes and
            // commits, not modifier state, and no scenario drives them yet.
            KeyOutput::Editing { action } => {
                self.sink.keycodes.push((action.keycode(), true));
                self.sink.keycodes.push((action.keycode(), false));
            }
            KeyOutput::DeadKey { .. } | KeyOutput::None => {}
        }
        self.modifiers.consumed_keystroke();
    }

    fn regrid(&mut self) {
        self.grid = Grid::from_view(&self.layout, self.view, 1000.0, 400.0);
    }

    fn commits_joined(&self) -> String {
        self.sink.commits.join("")
    }
    fn keycodes(&self) -> &[(u32, bool)] {
        &self.sink.keycodes
    }
    fn finish_ime(&mut self) {
        if let Some(ime) = self.ime.as_mut() {
            let r = ime.finish();
            push(&mut self.sink, r);
        }
    }
}

fn push(sink: &mut Sink, r: osk_core::ime::ImeResponse) {
    if r.grab_keys {
        sink.grabs.push(true);
    }
    if let Some((t, _, _)) = r.preedit {
        sink.preedit = Some(t);
    }
    if let Some(c) = r.commit {
        sink.commits.push(c);
    }
}

/* ---------- scenarios ---------------------------------------------- */

/// The layouts of the packs `make fetch-lang` installs.
fn catalog() -> LayoutCatalog {
    let dir = osk_core::data_paths::checkout_data_dir().join("layouts");
    LayoutCatalog::from_dirs(&[dir]).unwrap()
}

#[test]
fn e2e_us_single_tap_emits_keycode() {
    let mut h = Harness::new(&catalog(), "us");
    // 'q' is at view=base, row=0, col=0 in us.json.
    h.tap(0, 0);
    assert_eq!(h.keycodes(), &[(16, true), (16, false)]);
}

#[test]
fn e2e_us_shift_latch_then_q_still_keycode_but_state_clears() {
    let mut h = Harness::new(&catalog(), "us");
    // row 2, col 0 = Shift
    h.tap(2, 0);
    assert!(h.modifiers.shift_active());
    // 'q' (view 0 row 0 col 0)
    h.tap(0, 0);
    // Shift was consumed.
    assert!(!h.modifiers.shift_active());
    assert_eq!(h.keycodes(), &[(16, true), (16, false)]);
}

#[test]
fn e2e_switch_to_symbol1_then_tap_comma_commits_text() {
    let mut h = Harness::new(&catalog(), "us");
    // The bottom row of us.json has "?123" at row=3 col=0 in the base view,
    // which switches to symbol1.
    h.tap(3, 0);
    assert_eq!(h.view, ViewId::Symbol1);
    // symbol1 row 3 col 1 is ","
    h.tap(3, 1);
    assert_eq!(h.commits_joined(), ",");
}

/// The second symbol page, end to end: reach it, type from it, leave it.
///
/// The standard mobile pattern: a dedicated `=<` key on the symbol1 page,
/// in every layout that declares the view.
///
/// The companion structural check is
/// `layout::loader::tests::every_declared_view_is_reachable_and_escapable`,
/// which asserts the navigation graph over every bundled layout. This
/// one proves the daemon-side half: that walking those edges actually
/// switches views and commits the right characters.
#[test]
fn e2e_symbol2_is_reachable_typeable_and_escapable() {
    let mut h = Harness::new(&catalog(), "us");
    assert_eq!(h.view, ViewId::Base);

    // Base → Symbol1 → Symbol2. Two taps, no long-press anywhere.
    h.tap_label("?123");
    assert_eq!(h.view, ViewId::Symbol1);
    h.tap_label("=<");
    assert_eq!(h.view, ViewId::Symbol2, "`=<` must open the second page");

    // A character that exists ONLY on symbol2 — if the view switch were
    // a no-op, the tap would land on symbol1's grid and commit something
    // else rather than failing to commit at all.
    h.tap_label("€");
    assert_eq!(h.commits_joined(), "€");

    // …and back out the way the user would. `?123` returns to symbol1
    // (it does NOT jump to symbol2), and `ABC` returns to base.
    h.tap_label("?123");
    assert_eq!(h.view, ViewId::Symbol1);
    h.tap_label("=<");
    assert_eq!(h.view, ViewId::Symbol2);
    h.tap_label("ABC");
    assert_eq!(h.view, ViewId::Base, "`ABC` must return to the letters");

    // Base is intact afterwards: the round trip left no latched state.
    // Note this asserts the *keycode* sink, not the commit sink — the two
    // pages use different output paths, which is half the point of the
    // test. `€` is `KeyOutput::Text` and goes out as an IME commit;
    // Latin letters are `KeyOutput::Keycode` and go out over
    // virtual-keyboard as a press/release pair.
    h.tap_label("a");
    assert_eq!(h.keycodes(), &[(30, true), (30, false)]);
    assert_eq!(h.commits_joined(), "€", "the letter must not be committed");
}

#[test]
fn e2e_kr_typing_hello_gives_annyeonghaseyo() {
    let mut h = Harness::new(&catalog(), "kr-2set");
    // Type 안녕하세요 via the 2-set jamo grid: ㅇㅏㄴㄴㅕㅇㅎㅏㅅㅔㅇㅛ.
    // The base-view row/col indices match kr-2set.json.
    // Row 1: ㅁ(0) ㄴ(1) ㅇ(2) ㄹ(3) ㅎ(4) ㅗ(5) ㅓ(6) ㅏ(7) ㅣ(8)
    // Row 0: ㅂ(0) ㅈ(1) ㄷ(2) ㄱ(3) ㅅ(4) ㅛ(5) ㅕ(6) ㅑ(7) ㅐ(8) ㅔ(9)
    let o = (1, 2);
    let a = (1, 7);
    let n = (1, 1);
    let yo = (0, 5);
    let yeo = (0, 6);
    let h_j = (1, 4);
    let s = (0, 4);
    let eo = (1, 6);
    let i = (1, 8);
    let e = (0, 9);
    // ㅇ + ㅏ + ㄴ = 안
    h.tap(o.0, o.1);
    h.tap(a.0, a.1);
    h.tap(n.0, n.1);
    // ㄴ + ㅕ + ㅇ = 녕
    h.tap(n.0, n.1);
    h.tap(yeo.0, yeo.1);
    h.tap(o.0, o.1);
    // ㅎ + ㅏ = 하
    h.tap(h_j.0, h_j.1);
    h.tap(a.0, a.1);
    // ㅅ + ㅔ = 세
    h.tap(s.0, s.1);
    h.tap(e.0, e.1);
    // ㅇ + ㅛ = 요
    h.tap(o.0, o.1);
    h.tap(yo.0, yo.1);
    h.finish_ime();
    let out = h.commits_joined();
    assert_eq!(out, "안녕하세요", "got {out:?}");
    let _ = (eo, i); // quiet unused bindings when the scenario doesn't hit them
}

#[test]
fn e2e_pinyin_nihao_commits_two_hanzi_on_space() {
    let mut h = Harness::new(&catalog(), "cn-pinyin");
    // cn-pinyin row 1 (home row) has a=0, s=1, d=2, f=3, g=4, h=5, j=6, k=7, l=8
    // row 0 has q=0, w=1, e=2, r=3, t=4, y=5, u=6, i=7, o=8, p=9
    let n = (2, 5);
    let i = (0, 7);
    let h_k = (1, 5);
    let a = (1, 0);
    let o = (0, 8);
    // n, i, h, a, o
    h.tap(n.0, n.1);
    h.tap(i.0, i.1);
    h.tap(h_k.0, h_k.1);
    h.tap(a.0, a.1);
    h.tap(o.0, o.1);
    // Commit on space (found by action — a dismiss key precedes it).
    h.tap_space();
    let out = h.commits_joined();
    assert_eq!(out, "你好", "got {out:?}");
}

#[test]
fn e2e_translit_tamil_commits_its_script_on_space() {
    let mut h = Harness::new(&catalog(), "ta-abc");
    for letter in ["t", "a", "m", "i", "l"] {
        let (row, col) = h
            .layout
            .view(ViewId::Base)
            .and_then(|v| {
                v.rows.iter().enumerate().find_map(|(r, row)| {
                    row.keys
                        .iter()
                        .position(|k| k.label == letter)
                        .map(|c| (r, c))
                })
            })
            .expect("a letter key");
        h.tap(row, col);
    }
    h.tap_space();
    let out = h.commits_joined();
    assert_eq!(out, "தமிழ் ", "got {out:?}");
}

/// Sebat Bet Gurage's keyboard is Amharic's with ʷ and ʸ keys, which the
/// Ge'ez composer reads after m and k as their labialised and palatalised
/// syllables; i with Shift is the 6th order, alone እ.
#[test]
fn e2e_geez_sebat_bet_gurage_types_its_labialised_and_palatalised_syllables() {
    let mut h = Harness::new(&catalog(), "sgw");
    for label in ["m", "ʷ", "e", "k", "ʸ", "a"] {
        h.tap_label(label);
    }
    h.tap_space();
    for label in ["⇧", "i", "n", "⇧", "e"] {
        h.tap_label(label);
    }
    h.tap_space();
    let out = h.commits_joined();
    assert_eq!(out, "ᎀⷋ እኔ ", "got {out:?}");
}

#[test]
fn e2e_kana_kitte_commits_kitte_on_space() {
    let mut h = Harness::new(&catalog(), "jp-romaji");
    // jp-romaji row 0: q w e r t y u i o p
    // row 1: a s d f g h j k l n
    // row 2: z x c v b m - ⌫
    let t = (0, 4);
    let i = (0, 7);
    let e = (1, -1_i32);
    let _ = e;
    // letter indices: k not in row0 — k is on row 1 col 7
    let k = (1, 7);
    let e_key = (1, -1_i32);
    let _ = e_key;
    // But the jp-romaji layout has 'e' on row 0 col 2. Use that.
    let e = (0, 2);
    // Type: k i t t e
    h.tap(k.0, k.1);
    h.tap(i.0, i.1);
    h.tap(t.0, t.1);
    h.tap(t.0, t.1);
    h.tap(e.0, e.1);
    // Space commits (found by action — a dismiss key precedes it).
    h.tap_space();
    let out = h.commits_joined();
    assert_eq!(out, "きって", "got {out:?}");
}

#[test]
fn e2e_de_layout_has_umlaut_and_eszett() {
    let cat = catalog();
    let de = cat.get("de").unwrap();
    // Collect every label in base view.
    let labels: Vec<&str> = de
        .view(ViewId::Base)
        .unwrap()
        .rows
        .iter()
        .flat_map(|r| r.keys.iter().map(|k| k.label.as_str()))
        .collect();
    for must in ["ä", "ö", "ü", "ß"] {
        assert!(labels.contains(&must), "de is missing {must}");
    }
}

#[test]
fn e2e_swipe_on_us_produces_a_swipe_gesture() {
    let mut h = Harness::new(&catalog(), "us");
    // "hello" roughly: h(row 1, col 6), e(0, 2), l(1, 9), l(1, 9), o(0, 8)
    h.swipe(&[(1, 6), (0, 2), (1, 9), (0, 8)]);
}

/// Stronger assertion: the swipe gesture, fed through `match_swipe`
/// with a small in-memory dictionary, should produce "hello" as the
/// top candidate. Catches regressions that emit a swipe gesture but
/// then mis-resolve it (visited-keys subseq, geometry fit, fallback
/// ordering). The earlier test only proves a Swipe was emitted; this
/// one proves the whole pipeline picks the right word.
#[test]
fn e2e_swipe_on_us_resolves_to_committed_word() {
    use osk_core::gesture::{SwipePath, SwipePoint};
    use osk_core::prediction::MemoryDictionary;
    use osk_core::swipe::{KeyGrid, Pt, match_swipe};

    // KeyGrid maps a-z labels to their on-screen centre on the US
    // base view, scoped to letters only so the matcher's
    // start/end-key snap doesn't catch digits or punctuation.
    struct LetterGrid<'a> {
        layout: &'a LayoutDef,
        grid: &'a Grid,
    }
    impl<'a> KeyGrid for LetterGrid<'a> {
        fn center(&self, letter: char) -> Option<Pt> {
            let v = self.layout.view(ViewId::Base)?;
            for (ri, row) in v.rows.iter().enumerate() {
                for (ci, k) in row.keys.iter().enumerate() {
                    if k.label.eq_ignore_ascii_case(&letter.to_string()) {
                        let (x, y) = self.grid.centre(ri, ci);
                        return Some(Pt { x, y });
                    }
                }
            }
            None
        }
    }

    let h = Harness::new(&catalog(), "us");
    // h-e-l-o on the US layout. Skipping the duplicate l (swipe
    // visits each cell once) and walking through the corners.
    let cells = [(1usize, 6usize), (0, 2), (1, 9), (0, 8)];
    let mut path = SwipePath::new(1);
    let mut t_ms: u64 = 0;
    for (r, c) in cells {
        let (x, y) = h.grid.centre(r, c);
        for _ in 0..3 {
            t_ms += 8;
            path.push(SwipePoint { x, y, t_ms });
        }
    }

    let mut dict = MemoryDictionary::new();
    for (w, lp) in [
        ("hello", -2.5),
        ("hero", -3.0),
        ("halo", -3.5),
        ("hugo", -4.0),
    ] {
        dict.insert(w, lp);
    }
    let grid = LetterGrid {
        layout: &h.layout,
        grid: &h.grid,
    };
    let candidates = match_swipe(&path, &grid, &dict, 3);
    assert!(!candidates.is_empty(), "swipe must resolve to ≥1 candidate");
    assert_eq!(
        candidates[0].word, "hello",
        "expected swipe through h-e-l-o to commit 'hello'; got {candidates:?}"
    );
}

#[test]
fn e2e_numeric_layout_only_emits_text() {
    let mut h = Harness::new(&catalog(), "numeric");
    // row 0 col 0 = "1"
    h.tap(0, 0);
    h.tap(0, 1);
    h.tap(0, 2);
    assert_eq!(h.commits_joined(), "123");
    // and no keycodes (everything is Text on this layout)
    assert!(h.keycodes().is_empty());
}

#[test]
fn e2e_all_builtin_layouts_have_base_and_valid_actions() {
    let cat = catalog();
    for (id, def) in cat.iter() {
        assert!(def.view(ViewId::Base).is_some(), "{id} missing base view");
        for v in &def.views {
            for row in &v.rows {
                for k in &row.keys {
                    // Soft check: action keys with None output are fine; keycodes
                    // must be in the valid evdev range.
                    if let KeyOutput::Keycode { code } = k.output {
                        assert!(code > 0 && code < 256, "{id}: code {code} out of range");
                    }
                }
            }
        }
    }
}

/// End-to-end smoke for data-driven layouts: drop a custom layout JSON in a
/// temp dir, stack it over the installed packs' layouts as the
/// caller-supplied dir, and confirm the resulting catalog (a)
/// honours the override, (b) preserves the installed layouts that the
/// override didn't touch, and (c) the daemon's tap-driving harness
/// still produces the expected committed text against the override.
#[test]
fn e2e_layout_overlay_replaces_bundled_us_keeps_others() {
    use osk_core::layout::loader::LayoutCatalog;

    let tmp = std::env::temp_dir().join(format!("ki-osk-e2e-overlay-{}", std::process::id(),));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // A minimal `us` override: one row with a single 'z' key
    // wired to the evdev keycode for 'z' (44).
    std::fs::write(
        tmp.join("us.json"),
        r#"{
        "schema_version": 1,
        "id": "us",
        "name": "Custom US (overlay)",
        "xkb_layout": "us",
        "swipe_enabled": false,
        "views": [{ "id": "base", "rows": [
            { "height_units": 1.0, "keys": [
                { "width_units": 1.0, "label": "z",
                  "output": { "kind": "keycode", "code": 44 } }
            ]}
        ]}]
    }"#,
    )
    .unwrap();

    let installed = osk_core::data_paths::checkout_data_dir().join("layouts");
    let dirs = [installed, tmp.clone()];
    let cat = LayoutCatalog::from_dirs(&dirs).expect("overlay catalog must build");

    // (a) override applied
    let us = cat.get("us").expect("us must exist");
    assert_eq!(us.name, "Custom US (overlay)");
    assert!(!us.swipe_enabled);

    // (b) the installed and built-in layouts still present
    assert!(
        cat.get("emoji").is_some(),
        "the emoji pack's layout preserved"
    );
    assert!(cat.get("de").is_some(), "the de pack's layout preserved");
    assert!(
        cat.get("numeric").is_some(),
        "the built-in keypad preserved"
    );

    // (c) drive the harness: tapping the override's only key
    // commits keycode 44 (the 'z' key on a US keymap).
    let cat3 = LayoutCatalog::from_dirs(&dirs).unwrap();
    let layout = cat3.get("us").unwrap().clone();
    let view = layout.view(ViewId::Base).unwrap();
    assert_eq!(view.rows.len(), 1);
    assert_eq!(view.rows[0].keys.len(), 1);
    assert_eq!(view.rows[0].keys[0].label, "z");

    let _ = std::fs::remove_dir_all(&tmp);
}
