//! Fuzzy Pinyin: tolerate the distinctions many speakers do not make.
//!
//! Standard Pinyin distinguishes retroflex `zh ch sh` from dental `z c s`,
//! and `-n` from `-ng`. Large parts of the Mandarin-speaking world merge
//! one or both — the southern merger of retroflexes and the widespread
//! `-n`/`-ng` merger are the two big ones — so a speaker types `zong` for
//! 中 and gets nothing.
//!
//! Off by default (`--pinyin-fuzzy`), because it is a trade: turning it on
//! merges genuinely different syllables, so `si` also offers 十 and the
//! candidate list for every ambiguous key gets longer. A user who does
//! distinguish them is better off without it.
//!
//! ## What this is not
//!
//! It is not a typo corrector. The pairs below are *phonological* mergers
//! that a speaker makes consistently, not slips of the finger. Adding
//! adjacent-key substitutions here would produce a different feature with
//! a much worse candidate list.

use osk_data::pinyin::Syllables;

/// A fuzzy equivalence: two spellings a speaker may not distinguish.
///
/// Applied at a *syllable* level and only where the affix matches, so
/// `z`→`zh` fires on `zong` but not on the `z` inside `xiaozi`'s final.
struct Rule {
    /// The form as typed.
    from: &'static str,
    /// The form to also try.
    to: &'static str,
    /// Whether this rewrites the syllable INITIAL (prefix) or the FINAL
    /// (suffix).
    initial: bool,
}

/// The standard fuzzy set, matching what Sogou/Google Pinyin call
/// 模糊音. Each pair is applied in BOTH directions — a speaker who merges
/// them may type either form for either sound.
static RULES: &[Rule] = &[
    // Retroflex vs dental initials. The classic southern merger.
    Rule {
        from: "z",
        to: "zh",
        initial: true,
    },
    Rule {
        from: "c",
        to: "ch",
        initial: true,
    },
    Rule {
        from: "s",
        to: "sh",
        initial: true,
    },
    // n/l — Sichuanese and much of the south-west.
    Rule {
        from: "n",
        to: "l",
        initial: true,
    },
    // f/h — Hunan, Fujian.
    Rule {
        from: "f",
        to: "h",
        initial: true,
    },
    // Nasal finals. The -n/-ng merger is the most common of all.
    Rule {
        from: "an",
        to: "ang",
        initial: false,
    },
    Rule {
        from: "en",
        to: "eng",
        initial: false,
    },
    Rule {
        from: "in",
        to: "ing",
        initial: false,
    },
    Rule {
        from: "ian",
        to: "iang",
        initial: false,
    },
    Rule {
        from: "uan",
        to: "uang",
        initial: false,
    },
];

/// Cap on generated variants.
///
/// Each fuzzy syllable roughly doubles the set, so a five-syllable run of
/// ambiguous syllables is 32 lookups and a ten-syllable one is 1024. The
/// cap keeps a long buffer from turning every keystroke into a burst of
/// dictionary work on a kiosk CPU; hitting it simply means the later
/// combinations are not tried, and the exact spelling is always first.
const MAX_VARIANTS: usize = 32;

/// Expand one syllable into itself plus its fuzzy equivalents.
///
/// The syllable as typed is always first — including when it is not (yet)
/// a syllable at all, since a half-typed buffer still has to be looked
/// up — so an exact dictionary hit keeps its position ahead of anything
/// fuzzy matching brought in.
///
/// Rewrites that do not land on a real syllable are dropped. The rules
/// are affix substitutions and fire on shape alone, so `hao` would
/// otherwise yield `fao` via the f/h merger: a guaranteed dictionary miss
/// costing a lookup per keystroke.
#[must_use]
pub fn syllable_variants(syllable: &str, syllables: &Syllables) -> Vec<String> {
    let mut out = vec![syllable.to_string()];
    for r in RULES {
        // Both directions: `zh`→`z` as well as `z`→`zh`.
        for (from, to) in [(r.from, r.to), (r.to, r.from)] {
            // No guard on the remainder being non-empty: the validity
            // filter below is the real check, and requiring one would
            // block the vowel-initial syllables, where the whole word is
            // the affix — `an`/`ang` and `in`/`ing` are exactly the
            // merger this is for.
            let rewritten = if r.initial {
                syllable
                    .strip_prefix(from)
                    .map(|rest| format!("{to}{rest}"))
            } else {
                syllable
                    .strip_suffix(from)
                    .map(|head| format!("{head}{to}"))
            };
            if let Some(v) = rewritten
                && syllables.contains(&v)
                && !out.contains(&v)
            {
                out.push(v);
            }
        }
    }
    out
}

/// Every fuzzy spelling of a parsed syllable run, exact form first.
///
/// Returns the cartesian product of each syllable's variants, capped at
/// [`MAX_VARIANTS`]. The first entry is always the run exactly as typed.
#[must_use]
pub fn run_variants(run: &[&str], syllables: &Syllables) -> Vec<Vec<String>> {
    let mut runs: Vec<Vec<String>> = vec![Vec::with_capacity(run.len())];
    for syl in run {
        let variants = syllable_variants(syl, syllables);
        let mut next =
            Vec::with_capacity(runs.len().saturating_mul(variants.len()).min(MAX_VARIANTS));
        for run in &runs {
            for v in &variants {
                if next.len() >= MAX_VARIANTS {
                    break;
                }
                let mut r = run.clone();
                r.push(v.clone());
                next.push(r);
            }
        }
        runs = next;
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `zh-Hans` pack's inventory, as `make fetch-lang` installs it.
    fn inv() -> Syllables {
        let p = crate::data_paths::checkout_data_dir().join("pinyin/syllables.txt");
        Syllables::parse(&std::fs::read_to_string(p).expect("pinyin/syllables.txt"))
            .expect("the inventory parses")
    }

    #[test]
    fn the_exact_spelling_always_comes_first() {
        // A user who types correctly must not have their own spelling
        // demoted below a fuzzy alternative.
        assert_eq!(syllable_variants("zhong", &inv())[0], "zhong");
        assert_eq!(run_variants(&["ni", "hao"], &inv())[0], vec!["ni", "hao"]);
    }

    #[test]
    fn retroflex_and_dental_initials_are_interchangeable() {
        let v = syllable_variants("zong", &inv());
        assert!(v.contains(&"zhong".to_string()), "{v:?}");
        let back = syllable_variants("zhong", &inv());
        assert!(back.contains(&"zong".to_string()), "{back:?}");
    }

    #[test]
    fn nasal_finals_are_interchangeable() {
        assert!(syllable_variants("shan", &inv()).contains(&"shang".to_string()));
        assert!(syllable_variants("shang", &inv()).contains(&"shan".to_string()));
        assert!(syllable_variants("bin", &inv()).contains(&"bing".to_string()));
        assert!(syllable_variants("jian", &inv()).contains(&"jiang".to_string()));
    }

    #[test]
    fn a_bare_consonant_is_never_offered_as_a_syllable() {
        // A partial buffer is looked up as typed, but the rules must not
        // turn it into another bare consonant: `z` → `zh` and `n` → `l`
        // are both rejected because neither result is a syllable.
        for partial in ["z", "c", "s", "n", "f", "zh", "ch", "sh"] {
            assert_eq!(
                syllable_variants(partial, &inv()),
                vec![partial.to_string()],
                "{partial} gained a variant that is not a syllable"
            );
        }
    }

    #[test]
    fn vowel_initial_syllables_merge_too() {
        // The whole syllable is the affix here, which an earlier
        // non-empty-remainder guard wrongly excluded — `an`/`ang` is one
        // of the commonest instances of the merger this exists for.
        assert!(syllable_variants("an", &inv()).contains(&"ang".to_string()));
        assert!(syllable_variants("ang", &inv()).contains(&"an".to_string()));
        assert!(syllable_variants("en", &inv()).contains(&"eng".to_string()));
    }

    #[test]
    fn unambiguous_syllables_expand_to_themselves_only() {
        // Either no rule touches these, or the rewrite is not a syllable
        // (`hao` → `fao`) and gets dropped. Either way the lookup cost is
        // unchanged for most of the language.
        for plain in ["ma", "wo", "hao", "guo", "xue"] {
            assert_eq!(syllable_variants(plain, &inv()), vec![plain.to_string()]);
        }
    }

    #[test]
    fn variants_that_are_not_syllables_are_dropped() {
        // The rules fire on affix shape alone, so every one of them can
        // produce a non-syllable. None may reach the dictionary.
        let inv = inv();
        for syl in inv.iter() {
            for v in syllable_variants(syl, &inv) {
                assert!(inv.contains(&v), "{syl} produced the non-syllable {v}");
            }
        }
    }

    #[test]
    fn the_variant_count_is_capped() {
        // Ten ambiguous syllables would be 1024 dictionary lookups per
        // keystroke without this.
        let run = vec!["zong"; 10];
        assert!(run_variants(&run, &inv()).len() <= MAX_VARIANTS);
        // And the exact spelling survives the cap.
        assert_eq!(run_variants(&run, &inv())[0], vec!["zong"; 10]);
    }
}
