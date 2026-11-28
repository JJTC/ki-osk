//! `toolbox bench` — timings for the paths that sit on a user-visible
//! budget, measured against the data the kiosk actually ships.
//!
//! Not a microbenchmark suite for its own sake. Each case answers "does
//! this fit in the budget the design assumed?":
//!
//! - **Per keystroke**: the daemon holds the suggestion strip for
//!   `STRIP_DEADLINE` (16 ms) waiting for the prediction worker. Anything
//!   here over ~16 ms means the strip visibly lags the typing.
//! - **Per swipe**: `match_swipe` runs once on release, before the word is
//!   committed. Over ~50 ms and the glide feels like it stalled.
//! - **Per layout switch**: catalog + dictionary + n-gram loads, which the
//!   globe key pays for synchronously.
//! - **Per startup**: what a kiosk pays before the first frame.
//!
//! Run with the real assets, from the repo root:
//!
//! ```sh
//! make fetch-lang
//! KI_OSK_DATA_DIR=$PWD/lang cargo run --release -p toolbox --bin bench
//! ```
//!
//! (`make bench` does both.) Without `KI_OSK_DATA_DIR` the cases that need
//! the language packs — the layouts, the FST/n-gram, the CJK dictionaries
//! — are skipped.

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use osk_core::gesture::{SwipePath, SwipePoint};
use osk_core::ime::kana::{KanaComposer, load_kana_from_paths};
use osk_core::ime::pinyin::{PinyinComposer, load_pinyin_from_paths};
use osk_core::ime::{Ime, KeyEvent};
use osk_core::layout::LayoutCatalog;
use osk_core::prediction::fst_dict::load_fst_from_paths;
use osk_core::prediction::ngram::load_ngram_from_paths;
use osk_core::prediction::{Dictionary, MemoryDictionary};
use osk_core::prediction::{NgramRescorer, Rescorer as _};
use osk_core::suggestion::SuggestionEngine;
use osk_core::swipe::{KeyGrid, Pt, match_swipe};

/// Repeat `f` until at least `min_total` has elapsed (and at least
/// `min_iters` times), then report the per-iteration distribution.
///
/// Wall-clock repetition rather than a fixed count: the fast cases need
/// thousands of iterations to be measurable and the slow ones must not
/// take a minute.
fn bench(name: &str, budget_ms: f64, mut f: impl FnMut()) {
    let min_total = Duration::from_millis(400);
    let min_iters = 20;
    let mut samples: Vec<f64> = Vec::new();
    let start = Instant::now();
    while start.elapsed() < min_total || samples.len() < min_iters {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
        if samples.len() >= 200_000 {
            break;
        }
    }
    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
    let max = samples[samples.len() - 1];
    let verdict = if p95 <= budget_ms {
        "ok"
    } else if p95 <= budget_ms * 2.0 {
        "TIGHT"
    } else {
        "OVER"
    };
    println!(
        "{name:38} n={:6}  median={median:8.3}  p95={p95:8.3}  max={max:8.3} ms   \
         budget={budget_ms:6.1}  {verdict}",
        samples.len()
    );
}

/// The us base view at 1280x800, as ki-osk-wayland's
/// `scripts/tap-coords.py` computes it.
struct Qwerty;

impl KeyGrid for Qwerty {
    fn center(&self, letter: char) -> Option<Pt> {
        let (row, col) = [
            ("qwertyuiop", 0.0_f32),
            ("asdfghjkl", 1.0),
            ("zxcvbnm", 2.0),
        ]
        .iter()
        .find_map(|(keys, row)| {
            keys.find(letter).map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let col = i as f32 + if *row > 1.5 { 1.0 } else { 0.0 };
                (*row, col)
            })
        })?;
        Some(Pt {
            x: 128.0 * (col + 0.5),
            y: 540.0 + 65.0 * (row + 0.5),
        })
    }
}

fn glide(word: &str, steps: usize) -> SwipePath {
    let centres: Vec<Pt> = word.chars().filter_map(|c| Qwerty.center(c)).collect();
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
    if let Some(l) = centres.last() {
        path.push(SwipePoint {
            x: l.x,
            y: l.y,
            t_ms,
        });
    }
    path
}

fn asset(rel: &str) -> Option<PathBuf> {
    osk_core::data_paths::override_dirs()
        .into_iter()
        .map(|dir| dir.join(rel))
        .find(|p| p.exists())
}

fn main() {
    println!("ki-osk bench — budgets are per the design notes, not aspirations\n");

    // ---- startup ------------------------------------------------------
    if let Some(dir) = asset("layouts") {
        bench("startup: layout catalog (every pack's)", 200.0, || {
            black_box(LayoutCatalog::from_dirs(std::slice::from_ref(&dir)).expect("catalog"));
        });
    }

    let Some(fst_path) = asset("predict/en.fst") else {
        println!(
            "\nKI_OSK_DATA_DIR unset or missing predict/en.fst — \
                  skipping every case that needs the shipped dictionary."
        );
        return;
    };
    let ngram_path = asset("predict/en.ngram.bin");

    bench("startup: load en.fst", 200.0, || {
        black_box(load_fst_from_paths("en", std::slice::from_ref(&fst_path)).expect("fst"));
    });
    if let Some(np) = ngram_path.clone() {
        bench("startup: load en.ngram.bin", 200.0, || {
            black_box(load_ngram_from_paths("en", std::slice::from_ref(&np)).expect("ngram"));
        });
    }

    let dict = load_fst_from_paths("en", &[fst_path]).expect("fst");
    let rescorer = ngram_path
        .and_then(|p| load_ngram_from_paths("en", &[p]))
        .map_or_else(NgramRescorer::empty, NgramRescorer::new);

    // ---- per keystroke: the 16 ms strip budget -------------------------
    for prefix in ["t", "th", "thi", "thin"] {
        let label = format!("keystroke: fast_top(3) prefix {prefix:?}");
        bench(&label, 16.0, || {
            let mut e = SuggestionEngine::new(&dict, &rescorer);
            e.set_context_words(["the".to_string(), "quick".to_string()]);
            e.set_word_in_progress(prefix.to_string());
            black_box(e.fast_top(3));
        });
    }
    bench("keystroke: rescored top(3) prefix \"thi\"", 16.0, || {
        let mut e = SuggestionEngine::new(&dict, &rescorer);
        e.set_context_words(["the".to_string(), "quick".to_string()]);
        e.set_word_in_progress("thi".to_string());
        black_box(e.top(3));
    });
    // The word likely to come next, offered before its first letter. A
    // layout switch makes a new rescorer, and its first next-word request
    // builds the successor index: on the prediction worker, not the input
    // loop (`fast_top` offers nothing before the first letter), but still
    // within the strip's keystroke budget. Timed on a fresh model each
    // round, the clone of the model included, so an upper bound.
    let model = rescorer.model.clone();
    bench(
        "keystroke: first next words after a layout switch (builds the index)",
        16.0,
        || {
            let fresh = NgramRescorer::new(model.clone());
            let mut e = SuggestionEngine::new(&dict, &fresh);
            e.set_context_words(["one".to_string(), "of".to_string()]);
            black_box(e.top(3));
        },
    );
    let _ = rescorer.next_words(&["one", "of"], 15);
    bench("keystroke: next words after \"one of\"", 16.0, || {
        let mut e = SuggestionEngine::new(&dict, &rescorer);
        e.set_context_words(["one".to_string(), "of".to_string()]);
        black_box(e.top(3));
    });
    // Correction: every keystroke decodes the word's taps against the
    // layout's keys. The cost grows with the word, so the long ones are
    // the worst case; these are typed with one key wrong in each.
    let layouts = asset("layouts").expect("the packs' layouts beside the en lexicon");
    let us = LayoutCatalog::from_dirs(&[layouts]).expect("layouts");
    let keys = osk_core::prediction::correct::KeyMap::from_layout(
        us.get("us").expect("us layout"),
        osk_core::layout::ViewId::Base,
        1080,
        260,
    );
    for typed in ["teh", "hwllo", "intwrnational", "responsibilitirs"] {
        let label = format!(
            "keystroke: corrected strip for {typed:?} ({} taps)",
            typed.len()
        );
        bench(&label, 16.0, || {
            let mut e = SuggestionEngine::new(&dict, &rescorer);
            e.set_keys(&keys);
            e.set_context_words(["the".to_string(), "new".to_string()]);
            e.set_word_in_progress(typed.to_string());
            black_box(e.strip(3));
        });
    }
    bench("keystroke: dict.prefix(\"th\", 500)", 16.0, || {
        black_box(dict.prefix("th", 500));
    });
    // A single-letter prefix is the worst case for the pool scan: it is
    // what the FIRST keystroke of every word costs.
    bench("keystroke: dict.prefix(\"e\", 500)", 16.0, || {
        black_box(dict.prefix("e", 500));
    });

    // ---- per swipe ----------------------------------------------------
    for (word, steps) in [("the", 6), ("hello", 6), ("keyboard", 6), ("hello", 20)] {
        let path = glide(word, steps);
        let label = format!("swipe: match_swipe {word:?} ({} pts)", path.points.len());
        bench(&label, 50.0, || {
            black_box(match_swipe(&path, &Qwerty, &dict, 3));
        });
    }

    // ---- CJK composition, per keystroke -------------------------------
    // The IMEs sit on the same 16 ms budget as Latin prediction, and kana
    // is the one with real work behind it: a candidate-level Viterbi over
    // mozc's POS-bigram connection matrix. Measured with the packs'
    // dicts.
    if let Some(pinyin_path) = asset("pinyin/cedict.bin")
        && let Some(pd) = load_pinyin_from_paths(std::slice::from_ref(&pinyin_path))
    {
        // One composer, reset per iteration: constructing it would time
        // the dictionary move, not the composition.
        let mut c = PinyinComposer::new(pd);
        bench("cjk: pinyin feed 'zhongwen' (8 keys)", 16.0, || {
            c.cancel();
            c.start();
            for ch in "zhongwen".chars() {
                black_box(c.feed_key(&KeyEvent {
                    text: ch.to_string(),
                    shift: false,
                    time_ms: 0,
                }));
            }
        });
    } else {
        println!("(no pinyin/cedict.bin — skipping the Pinyin case)");
    }
    if let Some(kana_path) = asset("kana/mozc-kanji.bin")
        && let Some(kd) = load_kana_from_paths(std::slice::from_ref(&kana_path))
    {
        // A full clause: romaji → kana → the Viterbi run that picks kanji.
        let mut c = KanaComposer::new(kd);
        bench("cjk: kana feed 'nihongo' (7 keys)", 16.0, || {
            c.cancel();
            c.start();
            for ch in "nihongo".chars() {
                black_box(c.feed_key(&KeyEvent {
                    text: ch.to_string(),
                    shift: false,
                    time_ms: 0,
                }));
            }
        });
        bench("cjk: kana finish() — Viterbi convert", 16.0, || {
            c.cancel();
            c.start();
            for ch in "nihongowobenkyousuru".chars() {
                c.feed_key(&KeyEvent {
                    text: ch.to_string(),
                    shift: false,
                    time_ms: 0,
                });
            }
            black_box(c.finish());
        });
    } else {
        println!("(no kana/mozc-kanji.bin — skipping the Kana cases)");
    }

    // ---- user-word overlay --------------------------------------------
    let mut learned = MemoryDictionary::new();
    for i in 0..2000 {
        learned.insert(format!("word{i}"), -6.0);
    }
    bench("learned: MemoryDictionary prefix (2k words)", 16.0, || {
        black_box(learned.prefix("word1", 3));
    });
}
