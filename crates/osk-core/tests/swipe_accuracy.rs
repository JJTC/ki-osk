//! Swipe-typing accuracy benchmark.
//!
//! Synthesises glide paths over a realistic staggered QWERTY grid and runs
//! them through the real `match_swipe` matcher against the bundled English
//! dictionary, then reports top-1 / top-3 accuracy. The corpus is sampled
//! from the dictionary itself (top words per first letter, length 3–8) so
//! every target is in-vocabulary — this measures the *matcher's ranking*,
//! not lexicon coverage.
//!
//! Run `cargo test -p osk-core --test swipe_accuracy -- --nocapture` to see
//! the numbers. The asserts are floors so accuracy can't silently regress.

use osk_core::gesture::swipe::{SwipePath, SwipePoint};
use osk_core::prediction::fst_dict::load_fst_from_paths;
use osk_core::prediction::{Dictionary, FstDictionary};
use osk_core::swipe::{KeyGrid, Pt, match_swipe};

/// Staggered QWERTY, roughly a 1280-px-wide panel (128-px keys, ~half-key
/// row stagger) — the geometry `match_swipe` sees on the `us` layout.
struct Qwerty;

fn qwerty_center(ch: char) -> Option<Pt> {
    const ROWS: [&str; 3] = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];
    const KEY_W: f32 = 128.0;
    const KEY_H: f32 = 120.0;
    const STAGGER: [f32; 3] = [0.0, 64.0, 128.0];
    for (r, row) in ROWS.iter().enumerate() {
        if let Some(col) = row.find(ch) {
            #[allow(clippy::cast_precision_loss)]
            let x = STAGGER[r] + col as f32 * KEY_W + KEY_W / 2.0;
            #[allow(clippy::cast_precision_loss)]
            let y = r as f32 * KEY_H + KEY_H / 2.0;
            return Some(Pt { x, y });
        }
    }
    None
}

impl KeyGrid for Qwerty {
    fn center(&self, letter: char) -> Option<Pt> {
        qwerty_center(letter)
    }
}

/// Synthesise a glide: interpolate `steps` points between each consecutive
/// pair of letter centres. `jitter` adds a deterministic sinusoidal wobble
/// (perpendicular-ish drift) so the path isn't a perfect polyline — real
/// swipes curve and overshoot.
fn synth_path(word: &str, steps: usize, jitter: f32) -> SwipePath {
    let centers: Vec<Pt> = word.chars().filter_map(qwerty_center).collect();
    let mut path = SwipePath::new(0);
    let mut t = 0u64;
    let mut n = 0.0_f32;
    let push = |path: &mut SwipePath, x: f32, y: f32, t: &mut u64, n: &mut f32| {
        let wob = if jitter > 0.0 {
            (*n * 0.7).sin() * jitter
        } else {
            0.0
        };
        path.push(SwipePoint {
            x: x + wob,
            y: y + (*n * 0.9).cos() * jitter * 0.5,
            t_ms: *t,
        });
        *t += 8;
        *n += 1.0;
    };
    for pair in centers.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        for s in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let f = s as f32 / steps as f32;
            push(
                &mut path,
                a.x + (b.x - a.x) * f,
                a.y + (b.y - a.y) * f,
                &mut t,
                &mut n,
            );
        }
    }
    if let Some(last) = centers.last() {
        push(&mut path, last.x, last.y, &mut t, &mut n);
    }
    path
}

fn dictionary() -> FstDictionary {
    let asset = osk_core::data_paths::checkout_data_dir().join("predict/en.fst");
    load_fst_from_paths("en", &[asset]).expect("bundled en.fst loads")
}

/// Sample a corpus from the dictionary: words length 3–9 per first letter,
/// ranked by frequency and taken `top` deep. `top = 5` is an easy
/// common-word set; going deeper (e.g. 25) pulls in medium-frequency and
/// longer words where geometry, not raw frequency, has to carry the match.
fn corpus(dict: &FstDictionary, top: usize) -> Vec<String> {
    let mut out = Vec::new();
    for letter in 'a'..='z' {
        let mut words: Vec<_> = dict
            .prefix(&letter.to_string(), 400)
            .into_iter()
            .filter(|e| {
                (3..=9).contains(&e.word.chars().count())
                    && e.word.chars().all(|c| c.is_ascii_lowercase())
            })
            .collect();
        words.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        out.extend(words.into_iter().take(top).map(|e| e.word));
    }
    out
}

fn measure(dict: &FstDictionary, corpus: &[String], jitter: f32) -> (usize, usize, usize) {
    let (mut top1, mut top3, mut total) = (0, 0, 0);
    for word in corpus {
        let path = synth_path(word, 6, jitter);
        let cands = match_swipe(&path, &Qwerty, dict, 3);
        total += 1;
        if cands.first().is_some_and(|c| &c.word == word) {
            top1 += 1;
        }
        if cands.iter().take(3).any(|c| &c.word == word) {
            top3 += 1;
        }
    }
    (top1, top3, total)
}

#[allow(clippy::cast_precision_loss)]
fn pct(n: usize, d: usize) -> f32 {
    if d == 0 {
        0.0
    } else {
        100.0 * n as f32 / d as f32
    }
}

#[test]
fn swipe_accuracy_benchmark() {
    let dict = dictionary();
    let easy = corpus(&dict, 5); // ~130 top-common words
    let hard = corpus(&dict, 25); // ~500 incl. medium-frequency + longer
    assert!(hard.len() > 300, "corpus too small: {}", hard.len());

    for (label, c) in [
        ("common (top-5/letter) ", &easy),
        ("broad  (top-25/letter)", &hard),
    ] {
        let (t1i, t3i, n) = measure(&dict, c, 0.0);
        let (_, t3w, _) = measure(&dict, c, 28.0);
        let (t1h, t3h, _) = measure(&dict, c, 45.0);
        eprintln!(
            "{label}: {n:3} words | ideal t1 {:.1}% t3 {:.1}% | wobble28 t3 {:.1}% | wobble45 t1 {:.1}% t3 {:.1}%",
            pct(t1i, n),
            pct(t3i, n),
            pct(t3w, n),
            pct(t1h, n),
            pct(t3h, n),
        );
    }

    // Regression floors on the harder broad corpus, ~6 pts below the
    // measured numbers (deterministic, so no flakiness margin needed).
    let (t1, t3, n) = measure(&dict, &hard, 0.0);
    let (_, t3_wobble, _) = measure(&dict, &hard, 45.0);
    assert!(
        pct(t1, n) >= 90.0,
        "broad ideal top-1 regressed: {:.1}%",
        pct(t1, n)
    );
    assert!(
        pct(t3, n) >= 96.0,
        "broad ideal top-3 regressed: {:.1}%",
        pct(t3, n)
    );
    // Guards the 65° corner threshold's robustness to wobble.
    assert!(
        pct(t3_wobble, n) >= 85.0,
        "heavy-wobble top-3 regressed: {:.1}%",
        pct(t3_wobble, n)
    );
}
