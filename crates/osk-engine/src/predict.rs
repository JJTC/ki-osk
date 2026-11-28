//! The strip's full answer: the words a request's letters, taps and
//! context make likeliest, rescored by the language's n-grams, and the
//! correction autocorrect would make; with several languages typed, all of
//! theirs, each weighed by how likely it is to be the sentence's
//! (`osk_core::suggestion::mix_strips`). Computed by [`answer_mixed`],
//! inline by the engine or on a platform's own thread (the daemon's
//! worker), which are therefore the same computation.

use std::sync::Arc;

use osk_core::prediction::correct::{KeyMap, Tap};
use osk_core::prediction::{Dictionary, Rescorer};
use osk_core::suggestion::{StripParts, Suggestion, SuggestionEngine, mix_strips};

/// The word a request is for: its letters, where each was tapped, and the
/// letter keys the taps landed on, for the corrector.
#[derive(Debug, Clone, Default)]
pub struct Word {
    /// The letters, lower case.
    pub prefix: String,
    /// One per letter when known; empty otherwise, and the letters are
    /// corrected as if typed on their keys' centres.
    pub taps: Vec<Tap>,
    /// The letter keys of the panel typed on; without them nothing is
    /// corrected.
    pub keys: Option<Arc<KeyMap>>,
}

impl From<String> for Word {
    fn from(prefix: String) -> Self {
        Self {
            prefix,
            ..Self::default()
        }
    }
}

/// What a request is answered with: the strip, and what space would
/// commit.
#[derive(Debug, Clone, Default)]
pub struct Answer {
    /// Top-N rescored suggestions.
    pub suggestions: Vec<Suggestion>,
    /// The correction autocorrect would make (see `Strip::correction`).
    pub correction: Option<String>,
}

/// A request for the strip ([`crate::Action::Predict`]).
#[derive(Debug, Clone)]
pub struct Request {
    /// The word in progress.
    pub word: Word,
    /// The words before it, oldest first.
    pub context: Vec<String>,
    /// How likely each language typed is to be the sentence's, the
    /// layout's first ([`crate::Engine::models`] holds their models in
    /// that order); `[1.0]` with one.
    pub weights: Vec<f32>,
    /// The fast answer, by unigram frequency, for the strip to show if the
    /// full one is late ([`crate::Event::PredictedFast`]).
    pub fast: Vec<Suggestion>,
    /// How many words to answer with.
    pub n: usize,
}

/// A language's models, as a strip is drawn from them.
pub type Models<'a> = (&'a dyn Dictionary, &'a dyn Rescorer);

/// The strip for `word` after `context`, from each language of `models`
/// weighed by `weights` ([`Request::weights`]): its `n` likeliest words,
/// and the correction autocorrect would make. With one language, its own
/// ([`answer`]).
#[must_use]
pub fn answer_mixed(
    models: &[Models<'_>],
    weights: &[f32],
    word: Word,
    context: Vec<String>,
    surrounding_text: String,
    n: usize,
) -> Answer {
    if let [(dict, rescorer)] = models {
        return answer(*dict, *rescorer, word, context, surrounding_text, n);
    }
    let Word { prefix, taps, keys } = word;
    // The taps when they spell the word, its letters alone otherwise.
    let spelled: String = taps.iter().map(|t| t.letter).collect();
    let parts: Vec<(f32, StripParts)> = models
        .iter()
        .zip(weights)
        .map(|((dict, rescorer), w)| {
            let mut engine = SuggestionEngine::new(*dict, *rescorer);
            engine.set_context_words(context.iter().cloned());
            engine.set_surrounding_text(surrounding_text.clone());
            if let Some(keys) = keys.as_deref() {
                engine.set_keys(keys);
            }
            if !taps.is_empty() && spelled == prefix {
                engine.set_taps(taps.clone());
            } else {
                engine.set_word_in_progress(prefix.clone());
            }
            (*w, engine.strip_parts(n))
        })
        .collect();
    let strip = mix_strips(&parts, n);
    Answer {
        suggestions: strip.suggestions,
        correction: strip.correction,
    }
}

/// The fast answer for `prefix` after `context`: each language's words by
/// their frequency alone (`SuggestionEngine::fast_top`), each scored with
/// the log of its language's weight, a word several languages have scoring
/// its best; `n` of them. With one language, its own.
#[must_use]
pub fn fast_mixed(
    models: &[Models<'_>],
    weights: &[f32],
    prefix: &str,
    context: &[String],
    n: usize,
) -> Vec<Suggestion> {
    let fast = |(dict, rescorer): &Models<'_>| {
        let mut engine = SuggestionEngine::new(*dict, *rescorer);
        engine.set_context_words(context.iter().cloned());
        engine.set_word_in_progress(prefix.to_string());
        engine.fast_top(n)
    };
    if let [one] = models {
        return fast(one);
    }
    let mut merged: Vec<Suggestion> = Vec::new();
    for (m, w) in models.iter().zip(weights) {
        let ln = w.max(f32::MIN_POSITIVE).ln();
        for s in fast(m) {
            let score = s.score + ln;
            match merged.iter_mut().find(|x| x.word == s.word) {
                Some(x) => x.score = x.score.max(score),
                None => merged.push(Suggestion {
                    word: s.word,
                    score,
                }),
            }
        }
    }
    merged.sort_by(|a, b| b.score.total_cmp(&a.score));
    merged.truncate(n);
    merged
}

/// The strip for `word` after `context`: its `n` likeliest words, and the
/// correction autocorrect would make.
#[must_use]
pub fn answer(
    dict: &dyn Dictionary,
    rescorer: &dyn Rescorer,
    word: Word,
    context: Vec<String>,
    surrounding_text: String,
    n: usize,
) -> Answer {
    let Word { prefix, taps, keys } = word;
    let mut engine = SuggestionEngine::new(dict, rescorer);
    engine.set_context_words(context);
    engine.set_surrounding_text(surrounding_text);
    if let Some(keys) = keys.as_deref() {
        engine.set_keys(keys);
    }
    // The taps when they spell the word, its letters alone otherwise.
    let spelled: String = taps.iter().map(|t| t.letter).collect();
    if !taps.is_empty() && spelled == prefix {
        engine.set_taps(taps);
    } else {
        engine.set_word_in_progress(prefix);
    }
    let strip = engine.strip(n);
    Answer {
        suggestions: strip.suggestions,
        correction: strip.correction,
    }
}
