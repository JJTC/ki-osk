//! Whether a swipe has anything to *offer* as an alternative, measured
//! against the dictionary the kiosk actually ships (the `en` pack's `predict/en.fst`,
//! not a four-word stub).
//!
//! The runner-up candidates go in the suggestion strip after a swipe
//! commits, so a wrong top-1 can be overridden. Whether there
//! ARE runner-ups is a property of the matcher plus the dictionary, and it
//! is not obvious: `match_swipe` filters the prefix pool down hard — a word
//! must start with the first visited letter, end with the last, and contain
//! every corner as an ordered subsequence. For a distinctive glide that
//! leaves exactly one survivor.
//!
//! These two tests pin both sides, and they are why `osk-swipe.sh` glides
//! "hello" for its end-to-end commit assertions but "the" for the
//! alternates ones. Getting that backwards cost a full VM round-trip.

use osk_core::gesture::{SwipePath, SwipePoint};
use osk_core::prediction::fst_dict::load_fst_from_paths;
use osk_core::swipe::{KeyGrid, Pt, SwipeCandidate, match_swipe};

/// The us base view as the e2e VM renders it: 1280 px wide, 10 columns,
/// keyboard rows of 65 px starting at y=540. Same geometry
/// ki-osk-wayland's `scripts/tap-coords.py` prints, so the glides here are
/// the ones the scenario injects.
///
/// SOURCE OF TRUTH: `KEYBOARD_HEIGHT` / `SUGGEST_HEIGHT` in the Wayland
/// daemon (ki-osk-wayland's `crates/osk`), whose doc comment lists every
/// mirror of these numbers. Drift is silent here — this fixture is self-consistent,
/// so the tests below would keep passing against geometry the daemon no
/// longer has.
struct VmQwerty;

impl KeyGrid for VmQwerty {
    fn center(&self, letter: char) -> Option<Pt> {
        let (row, col) = [
            ("qwertyuiop", 0.0_f32),
            ("asdfghjkl", 1.0),
            ("zxcvbnm", 2.0),
        ]
        .iter()
        .find_map(|(keys, row)| {
            keys.find(letter).map(|i| {
                // The bottom two rows are inset by half a key and one key
                // respectively on a phone grid; only z-row's offset matters
                // for the letters these glides visit.
                #[allow(clippy::cast_precision_loss)]
                let col = i as f32 + if *row > 1.5 { 1.0 } else { 0.0 };
                (*row, col)
            })
        })?;
        let w = 1280.0 / 10.0;
        Some(Pt {
            x: w * (col + 0.5),
            y: 540.0 + 65.0 * (row + 0.5),
        })
    }
}

/// Interpolate a glide through the letters' centres, as
/// ki-osk-wayland's `tap-coords.py path` does for the injector.
fn glide(letters: &str, steps: usize) -> SwipePath {
    let centres: Vec<Pt> = letters.chars().filter_map(|c| VmQwerty.center(c)).collect();
    let mut path = SwipePath::new(0);
    let mut t_ms = 0;
    for pair in centres.windows(2) {
        for s in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let f = s as f32 / steps as f32;
            path.push(SwipePoint {
                x: pair[0].x + (pair[1].x - pair[0].x) * f,
                y: pair[0].y + (pair[1].y - pair[0].y) * f,
                t_ms,
            });
            t_ms += 8;
        }
    }
    if let Some(last) = centres.last() {
        path.push(SwipePoint {
            x: last.x,
            y: last.y,
            t_ms,
        });
    }
    path
}

fn candidates(word: &str) -> Vec<SwipeCandidate> {
    let dict = load_fst_from_paths(
        "en",
        &[osk_core::data_paths::checkout_data_dir().join("predict/en.fst")],
    )
    .expect("the en pack is not fetched: make fetch-lang");
    match_swipe(&glide(word, 6), &VmQwerty, &dict, 3)
}

#[test]
fn ambiguous_glide_offers_runner_ups() {
    let cands = candidates("the");
    let words: Vec<&str> = cands.iter().map(|c| c.word.as_str()).collect();
    assert!(
        cands.len() >= 2,
        "t-h-e must leave runner-ups to override with, got {words:?}"
    );
    assert_eq!(
        words[0], "the",
        "top-1 should be the word glided: {words:?}"
    );
    assert!(
        words.contains(&"there"),
        "expected 'there' among the alternates: {words:?}"
    );
}

#[test]
fn distinctive_glide_offers_nothing_to_override() {
    // Not a defect: nothing else in the lexicon starts with h, ends with o
    // and contains h-e-l-o in order. The daemon suppresses the strip offer
    // in this case rather than showing a one-item "alternatives" list.
    let cands = candidates("hello");
    let words: Vec<&str> = cands.iter().map(|c| c.word.as_str()).collect();
    assert_eq!(words, vec!["hello"], "expected exactly one survivor");
}
