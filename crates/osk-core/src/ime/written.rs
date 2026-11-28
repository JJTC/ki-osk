//! What a composer that writes a language's words knows of the text it
//! wrote: its last words, which its language's n-grams rank the next one
//! after, and the words they expect next, which it offers before a key as
//! the strip of a keyboard without a composer does
//! (`SuggestionEngine`'s next words).

use std::sync::Arc;

use crate::context::SENTENCE_START;
use crate::prediction::rescorer::NextWords;
use crate::prediction::{Dictionary, NgramModel};

/// How many words back the n-grams look.
const KEPT: usize = 2;

/// How many of the n-grams' next words are asked for each one offered:
/// those the lexicon does not know are dropped.
const ASKED_PER_OFFER: usize = 5;

/// The words a composer wrote last, and its language's n-grams
/// ([module docs](self)).
#[derive(Default)]
pub(crate) struct Written {
    /// The last words written, most recent last, the sentence's start
    /// ([`SENTENCE_START`]) first after a sentence's end; none where
    /// nothing is known (the composer started again, or the text changed
    /// behind it).
    words: Vec<String>,
    /// Whether what was written last ends where a word starts: in a space,
    /// or with a word whose script puts none after it. An offered word is
    /// typed there, and nowhere else (not glued onto a comma).
    at_word_start: bool,
    ngrams: Option<Arc<NgramModel>>,
    next: NextWords,
}

impl Written {
    /// Rank and offer by `ngrams`, the language's.
    pub(crate) fn set_ngrams(&mut self, ngrams: Arc<NgramModel>) {
        self.ngrams = Some(ngrams);
        self.next = NextWords::default();
    }

    /// The language's n-grams, when the composer has them.
    pub(crate) fn ngrams(&self) -> Option<&NgramModel> {
        self.ngrams.as_deref()
    }

    /// The word written last, which the next one is ranked after: none at
    /// a sentence's start, nor where nothing is known.
    pub(crate) fn before(&self) -> Option<&str> {
        self.words
            .last()
            .map(String::as_str)
            .filter(|w| *w != SENTENCE_START)
    }

    /// `word` written, then `tail`: the next word follows it, or, where
    /// `tail` holds one of `ends`, the sentence's start. A word with no
    /// tail ends where the next starts (a script written without spaces).
    pub(crate) fn wrote(&mut self, word: &str, tail: &str, ends: &[char]) {
        if tail.contains(ends) {
            self.words = vec![SENTENCE_START.to_string()];
        } else if !word.is_empty() {
            self.words.push(word.to_string());
            let extra = self.words.len().saturating_sub(KEPT);
            self.words.drain(..extra);
        }
        self.at_word_start = tail.is_empty() || tail.ends_with(char::is_whitespace);
    }

    /// The words before the caret, most recent last, the sentence's start
    /// first at one, said by what knows the text (eval-predict): a word
    /// starts there.
    pub(crate) fn set(&mut self, words: &[&str]) {
        let from = words.len().saturating_sub(KEPT);
        self.words = words[from..].iter().map(|w| (*w).to_string()).collect();
        self.at_word_start = true;
    }

    /// Nothing is known of the text before the caret.
    pub(crate) fn forget(&mut self) {
        self.words.clear();
        self.at_word_start = false;
    }

    /// The words the n-grams expect next that `dict` knows, best first, at
    /// most `n`: none but where a word starts after words written.
    pub(crate) fn offers(&self, dict: &dyn Dictionary, n: usize) -> Vec<String> {
        let Some(model) = self.ngrams.as_deref() else {
            return Vec::new();
        };
        if !self.at_word_start || self.words.is_empty() {
            return Vec::new();
        }
        let context: Vec<&str> = self.words.iter().map(String::as_str).collect();
        self.next
            .after(model, &context, n * ASKED_PER_OFFER)
            .into_iter()
            .filter(|w| dict.unigram(w).is_some())
            .take(n)
            .collect()
    }
}

impl std::fmt::Debug for Written {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Written")
            .field("words", &self.words)
            .field("at_word_start", &self.at_word_start)
            .field("ngrams", &self.ngrams.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::MemoryDictionary;

    fn model() -> Arc<NgramModel> {
        let mut m = NgramModel::empty();
        m.add_bigram("<s>", "i", -1.0);
        m.add_bigram("i", "am", -1.0);
        m.add_bigram("i", "was", -1.5);
        m.add_bigram("i", "zzz", -0.5);
        m.add_trigram("<s>", "i", "was", -0.2);
        Arc::new(m)
    }

    fn dict() -> MemoryDictionary {
        let mut d = MemoryDictionary::new();
        for w in ["i", "am", "was"] {
            d.insert(w, -3.0);
        }
        d
    }

    #[test]
    fn the_words_offered_follow_the_last_two_written_and_the_lexicon_knows() {
        let mut w = Written::default();
        w.set_ngrams(model());
        w.wrote("i", " ", &['.']);
        // zzz is likelier but no word of the lexicon's.
        assert_eq!(w.offers(&dict(), 3), ["am", "was"]);
        // After a sentence's end, its start is what the next word follows.
        w.wrote("", ".", &['.']);
        assert_eq!(w.before(), None);
        assert!(w.offers(&dict(), 3).is_empty(), "no space after the stop");
        w.wrote("", " ", &['.']);
        assert_eq!(w.offers(&dict(), 3), ["i"]);
        w.wrote("i", " ", &['.']);
        assert_eq!(w.before(), Some("i"));
        assert_eq!(w.offers(&dict(), 3), ["was", "am"], "the triple first");
    }

    #[test]
    fn nothing_is_offered_glued_on_nor_once_forgotten() {
        let mut w = Written::default();
        w.set_ngrams(model());
        w.wrote("i", ",", &['.']);
        assert_eq!(w.offers(&dict(), 3), Vec::<String>::new());
        w.wrote("", " ", &['.']);
        assert_eq!(w.offers(&dict(), 3), ["am", "was"]);
        w.forget();
        assert_eq!(w.offers(&dict(), 3), Vec::<String>::new());
        assert_eq!(w.before(), None);
        // A word with no tail ends where the next starts.
        w.wrote("i", "", &['.']);
        assert_eq!(w.offers(&dict(), 1), ["am"]);
    }

    #[test]
    fn without_ngrams_nothing_is_offered() {
        let mut w = Written::default();
        w.wrote("i", " ", &['.']);
        assert_eq!(w.offers(&dict(), 3), Vec::<String>::new());
        assert_eq!(w.before(), Some("i"));
    }
}
