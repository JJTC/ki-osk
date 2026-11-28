//! `--filter-offensive` against the dictionary that actually ships.
//!
//! The unit tests in `offensive.rs` and `prediction::dictionary` use a
//! four-word fixture, which proves the mechanism but not that it does
//! anything here. These use the `en` pack's `predict/en.fst`: 35 of the
//! 558 suppressed English words are in it, and for nine prefixes one of
//! them reaches the **top three** — the slots the panel actually shows.
//! That is the behaviour the flag exists to change.
//!
//! No suppressed word is named in this file. The prefixes are enough to
//! locate the behaviour, and a word list is not improved by being
//! restated in source.

use osk_core::offensive::OffensiveWords;
use osk_core::prediction::Dictionary as _;
use osk_core::prediction::FilteredDictionary;
use osk_core::prediction::fst_dict::{FstDictionary, load_fst_from_paths};

/// Prefixes measured to surface a suppressed word in the visible three.
const REACHABLE: &[&str] = &["coc", "dic", "fuc", "nip", "nud", "pis", "sex", "xx"];

fn en() -> Option<FstDictionary> {
    let dir = osk_core::data_paths::checkout_data_dir();
    let d = load_fst_from_paths("en", &[dir.join("predict/en.fst")]);
    assert!(d.is_some(), "the en pack is not fetched: make fetch-lang");
    d
}

/// The `offensive` pack's English list.
fn list() -> OffensiveWords {
    OffensiveWords::load_from(&osk_core::data_paths::checkout_data_dir(), "en")
        .expect("the offensive pack is not fetched: make fetch-lang")
}

#[test]
fn without_the_filter_the_shipped_dictionary_suggests_them() {
    // The control. If this ever stops holding — a corpus change, a
    // re-ranked FST — the test below is passing vacuously and this one
    // says so instead of both going quietly green.
    let Some(d) = en() else { return };
    let w = list();
    let hits = REACHABLE
        .iter()
        .filter(|p| d.prefix(p, 3).iter().any(|e| w.contains(&e.word)))
        .count();
    assert!(
        hits > 0,
        "no suppressed word reaches the top 3 of the shipped en.fst any more; \
         the filter test below no longer proves anything"
    );
}

#[test]
fn with_the_filter_none_of_them_reach_the_strip() {
    let Some(d) = en() else { return };
    let f = FilteredDictionary::new(d, list());
    let w = list();
    for p in REACHABLE {
        let got: Vec<String> = f.prefix(p, 3).into_iter().map(|e| e.word).collect();
        assert!(
            got.iter().all(|g| !w.contains(g)),
            "{p:?} still offers a suppressed word ({} candidates)",
            got.len()
        );
    }
}

#[test]
fn ordinary_words_are_untouched() {
    // The false-positive guard. `via` is an ordinary word whose top 3
    // contains a suppressed one — filtering must remove the neighbour
    // and keep `via` itself. Anything else is the Scunthorpe failure in
    // its live form.
    let Some(d) = en() else { return };
    let f = FilteredDictionary::new(d, list());
    let got: Vec<String> = f.prefix("via", 3).into_iter().map(|e| e.word).collect();
    assert!(
        got.iter().any(|g| g == "via"),
        "via itself vanished: {got:?}"
    );

    for p in ["th", "wh", "co", "pe", "ne", "yo", "cla", "ass"] {
        let plain: Vec<String> = en()
            .unwrap()
            .prefix(p, 3)
            .into_iter()
            .map(|e| e.word)
            .collect();
        let filtered: Vec<String> = f.prefix(p, 3).into_iter().map(|e| e.word).collect();
        assert_eq!(
            plain, filtered,
            "{p:?} changed but contains nothing suppressed"
        );
    }
}
