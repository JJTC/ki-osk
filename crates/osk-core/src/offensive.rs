//! Offensive-word suppression for the suggestion strip (opt-in).
//!
//! A kiosk is used in public by people who did not choose to be there,
//! and the suggestion strip completes words from a two-letter prefix. On
//! an unattended panel that means a slur can appear above the keyboard
//! without anyone having typed it. `--filter-offensive` suppresses those
//! completions.
//!
//! **What this is not.** It does not censor the keyboard: every key
//! still types what it says, and a user who wants to type one of these
//! words can. Blocking input would be a different and worse thing —
//! among other reasons, these lists contain ordinary words in other
//! languages, and several are legitimate medical or anatomical terms.
//! The claim is only "the machine will not *propose* it".
//!
//! Off by default, because the right policy is deployment-specific: a
//! medical kiosk wants anatomical terms suggested, a children's museum
//! does not, and a list drawn up in one country reads differently in
//! another.
//!
//! **Matching is whole-word and case-insensitive.** Never substring:
//! that is the Scunthorpe problem, and a suggestion strip that refuses
//! to complete "class" or "assess" is a worse bug than the one being
//! fixed.
//!
//! Data: the `offensive` pack of ki-osk-lang-content — LDNOOBW (CC BY
//! 4.0) for 26 languages, merged for English with the `flags=offensive`
//! entries of the AOSP `LatinIME` wordlist (Apache 2.0); its `NOTICES.md`
//! says more. A list that is not installed is not a silent no-op:
//! [`OffensiveWords::load`] says there is none, and a platform turning
//! the filter on without the pack refuses to — a safety filter that
//! quietly does nothing is worse than no filter at all, since the
//! operator believes it is on.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// The suppression set for one language.
#[derive(Debug, Clone, Default)]
pub struct OffensiveWords {
    words: HashSet<String>,
}

impl OffensiveWords {
    /// The set for `lang`, plus English, from the installed `offensive`
    /// pack (`offensive/<lang>.txt` and `offensive/en.txt`, see
    /// [`crate::data_paths`]).
    ///
    /// English is always included, so a language without a list of its
    /// own still gets English's rather than silently none — which is the
    /// failure mode an operator who passed `--filter-offensive` would
    /// never notice. `None` when the pack is not installed: no English
    /// list.
    #[must_use]
    pub fn load(lang: &str) -> Option<Self> {
        Self::load_with(lang, &|rel| crate::data_paths::runtime_data_paths(rel))
    }

    /// [`Self::load`] from an install tree at `dir` (no env access).
    #[must_use]
    pub fn load_from(dir: &Path, lang: &str) -> Option<Self> {
        Self::load_with(lang, &|rel| vec![dir.join(rel)])
    }

    fn load_with(lang: &str, paths: &dyn Fn(&str) -> Vec<PathBuf>) -> Option<Self> {
        let read = |l: &str| {
            crate::data_paths::read_first(&paths(&format!("offensive/{l}.txt")))
                .and_then(|(_, bytes)| String::from_utf8(bytes).ok())
        };
        let english = read("en")?;
        // "pt-br" -> "pt", "en-gb" -> "en".
        let base = lang.split(['-', '_']).next().unwrap_or(lang);
        let own = if base == "en" { None } else { read(base) };
        Some(Self::from_lists(&[
            english.as_str(),
            own.as_deref().unwrap_or(""),
        ]))
    }

    /// The set of `lists`, each one word a line.
    #[must_use]
    pub fn from_lists(lists: &[&str]) -> Self {
        Self {
            words: lists
                .iter()
                .flat_map(|l| osk_data::offensive::words(l))
                .collect(),
        }
    }

    /// Is `word` suppressed? Whole-word, case-insensitive.
    #[must_use]
    pub fn contains(&self, word: &str) -> bool {
        self.words.contains(&word.to_lowercase())
    }

    /// Number of suppressed words — for the startup log, so an operator
    /// can see the flag took effect.
    #[must_use]
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Whether the set is empty (no list matched).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `offensive` pack, as `make fetch-lang` installs it.
    fn installed(lang: &str) -> OffensiveWords {
        OffensiveWords::load_from(&crate::data_paths::checkout_data_dir(), lang)
            .expect("the offensive pack is installed")
    }

    #[test]
    fn without_the_pack_there_is_no_set_rather_than_an_empty_one() {
        let nowhere = std::path::Path::new("/nonexistent/ki-osk-offensive");
        assert!(OffensiveWords::load_from(nowhere, "en").is_none());
    }

    #[test]
    fn matching_is_case_insensitive_and_whole_word() {
        let w = installed("en");
        // A word from the list, in three cases. `damn` is mild enough to
        // name in a test and is on the AOSP list.
        assert!(w.contains("damn"));
        assert!(w.contains("DAMN"));
        assert!(w.contains("Damn"));
        // THE Scunthorpe guard: substrings must not match. A strip that
        // refuses to complete these is a worse bug than the one being
        // fixed, and this is the assertion that keeps someone from
        // "improving" the matcher into `contains()`.
        for innocent in ["class", "assess", "grass", "analysis", "shitake"] {
            assert!(!w.contains(innocent), "{innocent} must not be suppressed");
        }
    }

    #[test]
    fn a_language_without_a_list_still_gets_english() {
        // Welsh has no list. The operator passed the flag; they should
        // not silently get nothing.
        let w = installed("cy");
        assert!(!w.is_empty());
        assert!(w.contains("damn"));
    }

    #[test]
    fn regional_codes_fall_back_to_the_base_language() {
        let br = installed("pt-br");
        let pt = installed("pt");
        assert_eq!(br.len(), pt.len());
        assert!(br.len() > installed("en").len());
    }

    #[test]
    fn a_nonsense_word_is_not_suppressed() {
        let w = installed("en");
        assert!(!w.contains("zyxwq"));
        assert!(!w.contains(""));
    }
}
