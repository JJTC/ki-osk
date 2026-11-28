//! Word lexicon. Abstract over storage so tests can use an in-memory map and
//! the binary can plug in an `fst::Set` from an installed `predict/<lang>.fst`.

use std::collections::BTreeMap;

/// One entry in the lexicon: word string + its unigram log-probability.
#[derive(Debug, Clone)]
pub struct LexiconEntry {
    /// The word as typed.
    pub word: String,
    /// Natural log of P(word). More negative = rarer.
    pub log_prob: f32,
}

/// Abstract over storage so this crate can be tested without loading FSTs.
pub trait Dictionary: Send + Sync {
    /// Return up to `limit` entries whose word begins with `prefix`, most
    /// probable first.
    fn prefix(&self, prefix: &str, limit: usize) -> Vec<LexiconEntry>;
    /// Fetch the unigram log-probability for an exact word, if known.
    fn unigram(&self, word: &str) -> Option<f32>;
    /// Whether `word` is a known vocabulary entry (independent of prob).
    fn contains(&self, word: &str) -> bool {
        self.unigram(word).is_some()
    }
    /// Whether some word starts with `prefix`: the corrector asks this
    /// for every spelling it tries, so a dictionary that can answer
    /// without collecting matches should.
    fn has_prefix(&self, prefix: &str) -> bool {
        !self.prefix(prefix, 1).is_empty()
    }
    /// The log-probability of the dictionary's rarest word, when known. A
    /// typed word it does not know is weighed against its corrections
    /// below this, so a dictionary on another scale (the built-in seed's)
    /// is read on its own, not as if all its words were common.
    fn floor_log_prob(&self) -> Option<f32> {
        None
    }
    /// Whether `word`, one of the dictionary's, glues the next word on: an
    /// elided word (French `c'`), which the next follows without a space.
    /// A spelling may then run on from it into the next word (`c'est`
    /// for `cest`). None by default.
    fn glues_on(&self, word: &str) -> bool {
        let _ = word;
        false
    }
    /// The log-probability of `word` as typed: [`Dictionary::unigram`],
    /// except that a word filtered off the strip keeps its own, since a
    /// word typed right is no less likely for not being offered.
    fn typed_log_prob(&self, word: &str) -> Option<f32> {
        self.unigram(word)
    }
    /// How the dictionary's users write `word`, when they do not write it
    /// so: the spelling their variety of the language uses for a word it
    /// does not accept (`colour` for `color` in en-GB,
    /// [`crate::prediction::VarietyDictionary`]). Autocorrect writes it in
    /// the word's place. None by default.
    fn respelled(&self, word: &str) -> Option<&str> {
        let _ = word;
        None
    }
    /// Whether `other` is only another spelling of `typed`, in a language
    /// each writer spells as they choose ([`crate::prediction::spelling`]):
    /// autocorrect then leaves the word as typed. Never by default.
    fn respells(&self, typed: &str, other: &str) -> bool {
        let _ = (typed, other);
        false
    }
}

/// Sorted-map dictionary used for tests and user-word-learning overlay.
#[derive(Debug, Default)]
pub struct MemoryDictionary {
    /// Sorted by word.
    entries: BTreeMap<String, f32>,
}

impl MemoryDictionary {
    /// Empty dict.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or update a word with the given log-prob.
    pub fn insert(&mut self, word: impl Into<String>, log_prob: f32) {
        self.entries.insert(word.into(), log_prob);
    }

    /// Number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the dictionary is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Dictionary for MemoryDictionary {
    fn prefix(&self, prefix: &str, limit: usize) -> Vec<LexiconEntry> {
        // BTreeMap gives us lexicographic order. Walk the range, filter by
        // prefix, collect, then sort by log_prob desc.
        let mut hits: Vec<_> = self
            .entries
            .range(prefix.to_string()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, &p)| LexiconEntry {
                word: k.clone(),
                log_prob: p,
            })
            .collect();
        hits.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        hits.truncate(limit);
        hits
    }
    fn unigram(&self, word: &str) -> Option<f32> {
        self.entries.get(word).copied()
    }
    fn has_prefix(&self, prefix: &str) -> bool {
        self.entries
            .range(prefix.to_string()..)
            .next()
            .is_some_and(|(k, _)| k.starts_with(prefix))
    }
    fn floor_log_prob(&self) -> Option<f32> {
        self.entries.values().copied().reduce(f32::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_returns_by_prob() {
        let mut d = MemoryDictionary::new();
        d.insert("the", -0.5);
        d.insert("they", -2.0);
        d.insert("there", -1.5);
        d.insert("the_quick", -3.0);
        let r = d.prefix("the", 3);
        assert_eq!(r[0].word, "the");
        assert_eq!(r[1].word, "there");
    }
    #[test]
    fn prefix_respects_limit() {
        let mut d = MemoryDictionary::new();
        for i in 0..20u8 {
            d.insert(format!("foo{i}"), -f32::from(i));
        }
        let r = d.prefix("foo", 5);
        assert_eq!(r.len(), 5);
    }
}

/// A [`Dictionary`] with offensive words removed (`--filter-offensive`).
///
/// Wrapping the DICTIONARY rather than filtering each display site is
/// deliberate. The strip is assigned from seven places, and a glide and
/// an autocorrection both commit text without going through any of them
/// — but every one of those paths ultimately asks a `Dictionary` for
/// words. One wrapper covers them all, and a path added later is
/// covered without anyone remembering to filter it.
///
/// `unigram` returning `None` matters as much as `prefix` filtering:
/// autocorrect gates on the candidate's unigram score, so an unknown
/// score means it will not replace what the user typed with a
/// suppressed word.
pub struct FilteredDictionary<D> {
    inner: D,
    words: crate::offensive::OffensiveWords,
}

impl<D: Dictionary> FilteredDictionary<D> {
    /// Wrap `inner`, suppressing the words in `words`.
    pub fn new(inner: D, words: crate::offensive::OffensiveWords) -> Self {
        Self { inner, words }
    }
}

impl<D: Dictionary> Dictionary for FilteredDictionary<D> {
    fn prefix(&self, prefix: &str, limit: usize) -> Vec<LexiconEntry> {
        // Over-fetch, then filter: asking for `limit` and dropping some
        // would silently shrink the strip to two slots whenever a
        // suppressed word ranked in the top three.
        self.inner
            .prefix(prefix, limit.saturating_mul(4).max(limit + 8))
            .into_iter()
            .filter(|e| !self.words.contains(&e.word))
            .take(limit)
            .collect()
    }

    fn unigram(&self, word: &str) -> Option<f32> {
        if self.words.contains(word) {
            return None;
        }
        self.inner.unigram(word)
    }

    fn contains(&self, word: &str) -> bool {
        !self.words.contains(word) && self.inner.contains(word)
    }

    /// The inner dictionary's answer, suppressed words included: a
    /// spelling that only leads to them is a dead end the corrector
    /// explores for nothing, but its words are still never offered,
    /// since `prefix` filters them.
    fn has_prefix(&self, prefix: &str) -> bool {
        self.inner.has_prefix(prefix)
    }

    fn floor_log_prob(&self) -> Option<f32> {
        self.inner.floor_log_prob()
    }

    fn glues_on(&self, word: &str) -> bool {
        self.inner.glues_on(word)
    }

    fn respells(&self, typed: &str, other: &str) -> bool {
        self.inner.respells(typed, other)
    }

    /// The word's own probability, filtered or not: autocorrect must not
    /// read a suppressed word typed exactly as one nobody would type.
    fn typed_log_prob(&self, word: &str) -> Option<f32> {
        self.inner.unigram(word)
    }

    /// Never a suppressed word: autocorrect writes it in place of the
    /// word typed.
    fn respelled(&self, word: &str) -> Option<&str> {
        self.inner
            .respelled(word)
            .filter(|w| !self.words.contains(w))
    }
}

#[cfg(test)]
mod filtered_tests {
    use super::*;
    use crate::offensive::OffensiveWords;

    fn dict() -> MemoryDictionary {
        let mut d = MemoryDictionary::new();
        // The list holds `damn`; the rest are not on it.
        for (w, p) in [
            ("damn", -1.0),
            ("day", -2.0),
            ("dance", -3.0),
            ("dark", -4.0),
        ] {
            d.insert(w, p);
        }
        d
    }

    #[test]
    fn a_suppressed_word_never_reaches_the_strip() {
        let f = FilteredDictionary::new(dict(), OffensiveWords::from_lists(&["damn"]));
        let got: Vec<String> = f.prefix("da", 3).into_iter().map(|e| e.word).collect();
        assert!(!got.iter().any(|w| w == "damn"), "{got:?}");
        assert_eq!(got, ["day", "dance", "dark"], "the strip still gets three");
    }

    #[test]
    fn the_strip_does_not_shrink_when_a_word_is_dropped() {
        // Filtering AFTER taking `limit` would leave two
        // suggestions where there should be three, which reads as "the
        // predictor got worse" rather than "the filter is on".
        let f = FilteredDictionary::new(dict(), OffensiveWords::from_lists(&["damn"]));
        assert_eq!(f.prefix("da", 3).len(), 3);
    }

    #[test]
    fn autocorrect_cannot_target_a_suppressed_word() {
        // `try_autocorrect` refuses a candidate whose unigram is unknown,
        // so returning None here is what stops a typo being "corrected"
        // into a slur.
        let f = FilteredDictionary::new(dict(), OffensiveWords::from_lists(&["damn"]));
        assert!(f.unigram("damn").is_none());
        assert!(f.unigram("day").is_some());
        assert!(!f.contains("damn"));
        assert!(f.contains("day"));
    }

    #[test]
    fn without_the_filter_the_word_is_present() {
        // The control: the wrapper is doing the work, not the fixture.
        let d = dict();
        assert!(d.prefix("da", 4).iter().any(|e| e.word == "damn"));
        assert!(d.unigram("damn").is_some());
    }
}
