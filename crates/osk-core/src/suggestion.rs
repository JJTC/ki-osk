//! Combines the dictionary + n-gram model into a single suggestion engine.
//!
//! The engine keeps two mutable pieces of state:
//!   - `word_in_progress`: letters typed since the last space.
//!   - `context`: last two committed words.
//!
//! On every keystroke call `feed_letter` / `feed_space` / `feed_backspace`
//! (or set the word's taps), and read `strip(N)` for the suggestion bar
//! and what space would commit.

use std::collections::{HashMap, HashSet};

use crate::prediction::correct::{self, Costs, KeyMap, Tap};
use crate::prediction::{Dictionary, LexiconEntry, Rescorer};

/// Below this unigram log-probability a word is never worth autocorrecting
/// to. Without a floor, any top suggestion would overwrite what was typed,
/// including a rare word that merely sorted first for a typo, which is
/// worse than leaving the typo alone. Common words sit around -3 to -8 in
/// the shipped lexicons, and the long tail falls well below -12.
pub const AUTOCORRECT_MIN_LOG_PROB: f32 = -12.0;

/// What the strip shows for the word in progress, and what space would put
/// in its place.
#[derive(Debug, Clone, Default)]
pub struct Strip {
    /// The suggestions, best first.
    pub suggestions: Vec<Suggestion>,
    /// The word autocorrect would commit in place of the word in progress,
    /// taken as complete, lower case; `None` when it stays as typed. It is
    /// among the suggestions when there is room, or when no word starts
    /// with the letters typed.
    pub correction: Option<String>,
}

/// A strip before its correction is placed, with what weighing it against
/// other languages' strips needs ([`mix_strips`]).
#[derive(Debug, Clone, Default)]
pub struct StripParts {
    /// The suggestions, best first, at most the slots asked for; before
    /// the first letter, the next words in their order, scored by rank.
    pub suggestions: Vec<Suggestion>,
    /// The correction of the word in progress and its score, when it beats
    /// the word as typed in this language.
    pub correction: Option<(String, f32)>,
    /// The word as typed, scored as a whole word as a correction is: `None`
    /// before the first letter, or for a word too short to correct.
    pub typed_score: Option<f32>,
    /// The word as typed, written as the variety of the language writes it
    /// (`colour` for `color` in en-GB), when that is another spelling.
    pub respelling: Option<String>,
    /// Some word of this language starts with the letters typed.
    pub has_prefix: bool,
    /// Nothing is typed: the suggestions are next words, ranked.
    pub next_words: bool,
}

/// What [`SuggestionEngine::weighed`] makes of a word in progress.
struct Weighed {
    suggestions: Vec<Suggestion>,
    correction: Option<(String, f32)>,
    typed_score: Option<f32>,
    respelling: Option<String>,
}

/// How much weight to give each signal in the re-ranker.
#[derive(Debug, Copy, Clone)]
pub struct Weights {
    /// Weight on unigram log-probability (from the dictionary).
    pub unigram: f32,
    /// Weight on bigram/trigram log-probability (from the model).
    pub context: f32,
    /// Weight on prefix length (small bonus for longer matches).
    pub length: f32,
    /// Rank the strip by how likely each word is after the words before
    /// it ([`crate::prediction::Rescorer::conditional`]), where the
    /// rescorer says, rather than by the word's likelihood and its
    /// context's score weighed apart.
    pub conditional: bool,
    /// Shortest prefix whose corrections' completions join the strip.
    /// Short prefixes have too many plausible completions for corrected
    /// ones to earn a slot.
    pub typo_min_len: usize,
    /// At most this many corrections are completed for the strip, and as
    /// many weighed for space (a latency cap).
    pub typo_cap: usize,
    /// What a correction pays for fitting the taps worse than the letters
    /// typed, per unit of log-likelihood: at 1 the corrector's fit counts
    /// as much as the language models' probabilities. Above 1, the letters
    /// as typed are trusted more than the tap model alone says, which keeps
    /// correct words from being changed (`eval-predict` with taps astray:
    /// a third as many words typed right changed at 4.5 as at 2.5, as many
    /// of the others corrected).
    pub correction: f32,
    /// Shortest word in progress that autocorrect corrects.
    pub autocorrect_min_len: usize,
    /// How much better than the word as typed a correction must score for
    /// autocorrect to make it, in log-probability: the bias for leaving
    /// the user's letters alone.
    pub autocorrect_margin: f32,
    /// The log-probability a typed word the dictionary does not know is
    /// given, when its corrections are weighed against it; never more than
    /// a nat below the dictionary's rarest word
    /// ([`Dictionary::floor_log_prob`]), so a dictionary on another scale
    /// keeps its own.
    pub unknown_word: f32,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            unigram: 1.0,
            context: 0.7,
            length: 0.05,
            conditional: true,
            typo_min_len: 2,
            typo_cap: 12,
            correction: 4.5,
            autocorrect_min_len: 2,
            autocorrect_margin: 0.0,
            unknown_word: -14.0,
        }
    }
}

/// How many of the words seen after the words before are asked for, to
/// join the strip's pool where they start as the word in progress does.
const SUCCESSORS_ASKED: usize = 512;

/// One candidate shown in the suggestion bar.
#[derive(Debug, Clone)]
pub struct Suggestion {
    /// The word to commit.
    pub word: String,
    /// Combined score (higher = better).
    pub score: f32,
}

/// Main suggestion engine. Generic over dictionary so tests can
/// substitute fakes without the `fst` crate; the rescorer is a trait
/// object so other context models compose with the n-gram one without
/// changing the engine.
pub struct SuggestionEngine<'a, D: Dictionary + ?Sized> {
    dict: &'a D,
    rescorer: &'a dyn Rescorer,
    /// Raw text immediately before the caret, for rescorers that want
    /// more context than the last committed words. The n-gram
    /// rescorer ignores it.
    surrounding_text: String,
    weights: Weights,
    word_in_progress: String,
    /// The word in progress tap by tap, one per letter.
    taps: Vec<Tap>,
    /// The letter keys being typed on, when known: corrections then come
    /// from where the taps landed on them ([`correct::decode`]) rather
    /// than from a QWERTY table.
    keys: Option<&'a KeyMap>,
    costs: Costs,
    context: Vec<String>,
    /// Max committed words to keep in context.
    max_context: usize,
    /// Hard ceiling on rescore latency, in microseconds. When the
    /// rescorer's [`Rescorer::expected_latency_us`] exceeds this,
    /// `top()` skips rescoring and returns suggestions ranked by
    /// unigram + length only. The default 16 000 µs (~60 Hz frame
    /// budget) is far above the n-gram rescorer's cost; raise it only
    /// for a heavier rescorer that should run even when it eats most
    /// of the frame budget.
    latency_budget_us: u32,
}

impl<'a, D: Dictionary + ?Sized> SuggestionEngine<'a, D> {
    /// New engine with default weights, scoring via `rescorer`.
    pub fn new(dict: &'a D, rescorer: &'a dyn Rescorer) -> Self {
        Self {
            dict,
            rescorer,
            surrounding_text: String::new(),
            weights: Weights::default(),
            word_in_progress: String::new(),
            taps: Vec::new(),
            keys: None,
            costs: Costs::default(),
            context: Vec::new(),
            max_context: 2,
            latency_budget_us: 16_000,
        }
    }

    /// Cap the per-keystroke rescore budget. When the rescorer
    /// reports `expected_latency_us` above this value, `top()`
    /// silently bypasses the rescore call and returns
    /// dictionary-only ranking. Useful when running on weak
    /// hardware or when shipping a deliberately heavy rescorer
    /// behind a feature flag.
    pub fn set_latency_budget_us(&mut self, budget: u32) {
        self.latency_budget_us = budget;
    }

    /// Update the raw-text context window passed to the rescorer.
    /// Called from the daemon's `surrounding_text` handler.
    pub fn set_surrounding_text(&mut self, s: impl Into<String>) {
        self.surrounding_text = s.into();
    }

    /// Replace the in-progress word wholesale. Used by the prediction
    /// worker to rebuild engine state per request without
    /// re-feeding letters one at a time.
    pub fn set_word_in_progress(&mut self, s: impl Into<String>) {
        self.word_in_progress = s.into();
        self.taps = Tap::letters(&self.word_in_progress);
    }

    /// Replace the in-progress word with the letters of `taps`, keeping
    /// where each one landed for the corrector.
    pub fn set_taps(&mut self, taps: Vec<Tap>) {
        self.word_in_progress = taps.iter().map(|t| t.letter).collect();
        self.taps = taps;
    }

    /// The letter keys being typed on, in the coordinates of the taps.
    pub fn set_keys(&mut self, keys: &'a KeyMap) {
        self.keys = Some(keys);
    }

    /// Override what the corrector allows and charges (for tuning).
    pub fn set_costs(&mut self, costs: Costs) {
        self.costs = costs;
    }

    /// Replace the committed-word context wholesale. Caps to
    /// `max_context` from the most recent end. Same audience as
    /// `set_word_in_progress` — used by the prediction worker
    /// rebuilding state per request.
    pub fn set_context_words<I, S>(&mut self, words: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.context.clear();
        for w in words {
            self.push_context(w.into());
        }
    }

    /// Override ranking weights (for tuning).
    pub fn set_weights(&mut self, w: Weights) {
        self.weights = w;
    }

    /// What the user has typed since the last space.
    #[must_use]
    pub fn word_in_progress(&self) -> &str {
        &self.word_in_progress
    }

    /// Clear all state (e.g. when the IME takes over or the surface loses focus).
    pub fn reset(&mut self) {
        self.word_in_progress.clear();
        self.taps.clear();
        self.context.clear();
    }

    /// Append a letter to the word-in-progress.
    pub fn feed_letter(&mut self, c: char) {
        self.word_in_progress.push(c);
        self.taps.push(Tap {
            letter: c,
            at: None,
        });
    }

    /// User committed the current word via space. Returns the word that
    /// entered context (which may be the auto-corrected form if the caller
    /// supplies it).
    pub fn feed_space(&mut self) -> Option<String> {
        if self.word_in_progress.is_empty() {
            return None;
        }
        let w = std::mem::take(&mut self.word_in_progress);
        self.taps.clear();
        self.push_context(w.clone());
        Some(w)
    }

    /// Backspace within the current word.
    pub fn feed_backspace(&mut self) {
        self.word_in_progress.pop();
        self.taps.pop();
    }

    /// Commit a suggestion pick (e.g. from a tap on the bar).
    pub fn commit_suggestion(&mut self, word: &str) {
        self.word_in_progress.clear();
        self.taps.clear();
        self.push_context(word.to_string());
    }

    fn push_context(&mut self, w: String) {
        self.context.push(w);
        if self.context.len() > self.max_context {
            self.context.remove(0);
        }
    }

    /// Fast-path ranking: dictionary prefix hits ordered by
    /// `unigram * log_prob + length * len_bonus`. No rescorer call,
    /// no typo-variant expansion, no context lookup. Synchronous and
    /// allocation-light — safe to call on the input loop on every
    /// keystroke. The prediction worker uses this as the
    /// "render-first, refine-later" baseline that paints before the
    /// worker's full ranking comes back.
    ///
    /// With nothing typed it returns nothing: next words come from
    /// [`SuggestionEngine::top`] alone, so the successor index they need
    /// is built on the worker, never on the input loop.
    #[must_use]
    pub fn fast_top(&self, n: usize) -> Vec<Suggestion> {
        let prefix = &self.word_in_progress;
        if prefix.is_empty() {
            return Vec::new();
        }
        let pool = self.dict.prefix(prefix, n * 5);
        let mut scored: Vec<Suggestion> = pool
            .into_iter()
            .map(|entry| {
                #[allow(clippy::cast_precision_loss)]
                let len_bonus = entry.word.chars().count().min(12) as f32;
                let score = self.weights.unigram * entry.log_prob + self.weights.length * len_bonus;
                Suggestion {
                    word: entry.word,
                    score,
                }
            })
            .collect();
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(n);
        scored
    }

    /// Up to `n` suggestions, best first: [`SuggestionEngine::strip`]'s.
    #[must_use]
    pub fn top(&self, n: usize) -> Vec<Suggestion> {
        self.strip(n).suggestions
    }

    /// What the strip shows for the word in progress, in `n` slots, and
    /// what space would put in its place.
    ///
    /// The suggestions are two pools, ranked together:
    ///   * the dictionary's completions of the letters typed;
    ///   * with the layout's keys known ([`SuggestionEngine::set_keys`]),
    ///     the completions of the spellings the taps could have meant
    ///     ([`correct::decode`]), each paying for how much worse it fits
    ///     the taps than the letters typed.
    ///
    /// The correction is decided apart, taking the word as complete: of
    /// the dictionary words the taps could have meant, the one the
    /// language models and the taps together find likeliest. It replaces
    /// the word as typed only when it scores better, by
    /// [`Weights::autocorrect_margin`]; a typed word the dictionary does
    /// not know scores [`Weights::unknown_word`]. A correction is shown
    /// when there is room for it, or when no word starts with the letters
    /// typed.
    ///
    /// With nothing typed yet, the strip is the words the rescorer expects
    /// next ([`Rescorer::next_words`]), in its order, and nothing is
    /// corrected.
    #[must_use]
    pub fn strip(&self, n: usize) -> Strip {
        let prefix = &self.word_in_progress;
        if prefix.is_empty() {
            return self.next_word_strip(n);
        }
        let typed = prefix.to_lowercase();
        let Some(weighed) = self.weighed(n, &typed, false) else {
            return Strip::default();
        };
        let mut scored = weighed.suggestions;
        // Written as the dictionary's users write it: their variety of the
        // language's spelling of a word it does not accept, corrected to
        // or typed (`colour` for `color` in en-GB).
        let correction = weighed.correction.map(|(c, _)| c).or(weighed.respelling);
        self.show_correction(&mut scored, correction.as_deref(), &typed, n);
        Strip {
            suggestions: scored,
            correction,
        }
    }

    /// The strip's parts, for setting it beside other languages' strips
    /// ([`mix_strips`]): the suggestions before the correction is placed
    /// among them, the correction with its score, and the score of the word
    /// as typed, which is weighed whether or not this language corrects it,
    /// since another may.
    #[must_use]
    pub fn strip_parts(&self, n: usize) -> StripParts {
        let prefix = &self.word_in_progress;
        if prefix.is_empty() {
            return StripParts {
                suggestions: self.next_word_strip(n).suggestions,
                next_words: true,
                ..StripParts::default()
            };
        }
        let typed = prefix.to_lowercase();
        let has_prefix = self.dict.has_prefix(&typed);
        let weighed = self.weighed(n, &typed, true).unwrap_or(Weighed {
            suggestions: Vec::new(),
            correction: None,
            typed_score: None,
            respelling: None,
        });
        StripParts {
            suggestions: weighed.suggestions,
            correction: weighed.correction,
            typed_score: weighed.typed_score,
            respelling: weighed.respelling,
            has_prefix,
            next_words: false,
        }
    }

    /// The suggestions for `typed`, the word in progress in lower case,
    /// best first and at most `n`, and the correction space would make,
    /// with its score; `None` when there is nothing to offer or correct.
    /// `mixing`: for [`SuggestionEngine::strip_parts`], the word as typed is
    /// scored even where nothing here could replace it.
    fn weighed(&self, n: usize, typed: &str, mixing: bool) -> Option<Weighed> {
        let prefix = &self.word_in_progress;
        let typed = typed.to_string();
        let len = prefix.chars().count();
        let ctx: Vec<&str> = self.context.iter().map(String::as_str).collect();
        let w = &self.weights;

        // Build the whole pool first, then rescore it in one call, so a
        // rescorer with per-call setup pays it once per keystroke.
        let mut entries: Vec<(LexiconEntry, f32)> = self
            .dict
            .prefix(prefix, n * 5)
            .into_iter()
            .map(|e| (e, 0.0)) // (entry, penalty)
            .collect();
        self.add_successors(&mut entries, &ctx, prefix);
        let (spellings, literal_fit) = self.decode_taps(len);
        let penalty = |fit: f32| w.correction * (literal_fit - fit).max(0.0);
        let corrected = || spellings.iter().filter(|s| s.prefix != typed);
        // Candidates that are an elided word and the word after it
        // (`c'est`), by the word they are, with the elided word: weighed as
        // the text they are, the elided word as any word is and the next
        // as it follows it ([`SuggestionEngine::after_elided`]).
        let mut pairs: HashMap<String, String> = HashMap::new();
        if len >= w.typo_min_len {
            let mut seen: HashSet<String> = entries.iter().map(|(e, _)| e.word.clone()).collect();
            for s in corrected().take(w.typo_cap) {
                for hit in self.completions(&ctx, &s.prefix, &mut pairs) {
                    if seen.insert(hit.word.clone()) {
                        entries.push((hit, penalty(s.fit)));
                    }
                }
            }
        }
        // For space: the spellings that are words, with their
        // log-probabilities, penalties and the rarest of their words'; an
        // elided word and a word after it, both.
        let mut words: Vec<(String, f32, f32, f32)> = Vec::new();
        if len >= w.autocorrect_min_len {
            let typed_known = self.dict.typed_log_prob(&typed).is_some();
            for s in corrected() {
                // Another spelling of the word typed, where each writer
                // spells as they choose (Hinglish), corrects nothing.
                if self.dict.respells(&typed, &s.prefix) {
                    continue;
                }
                if let Some((lp, rarest)) =
                    self.whole_word(&ctx, &s.prefix, typed_known, &mut pairs)
                {
                    words.push((s.prefix.clone(), lp, penalty(s.fit), rarest));
                    if words.len() >= w.typo_cap {
                        break;
                    }
                }
            }
        }
        if entries.is_empty() && words.is_empty() {
            if !mixing {
                return None;
            }
            // Nothing here would replace it, but another language's
            // correction may: the word as typed is weighed all the same.
            return Some(Weighed {
                suggestions: Vec::new(),
                correction: None,
                typed_score: (len >= w.autocorrect_min_len).then(|| self.typed_score(&ctx, &typed)),
                respelling: None,
            });
        }

        // One rescore call: the strip's pool, then the word as typed and
        // its corrections.
        let mut asked: Vec<&str> = entries.iter().map(|(e, _)| e.word.as_str()).collect();
        let pool = asked.len();
        if !words.is_empty() {
            asked.push(&typed);
            asked.extend(words.iter().map(|(word, _, _, _)| word.as_str()));
        }
        let mut rescores = self.rescore_all(&ctx, &asked);
        // An elided word and the word after it are in context as the
        // elided word is.
        if rescores.len() == asked.len() {
            for (i, word) in asked.iter().enumerate() {
                if let Some(head) = pairs.get(*word)
                    && let Some(&c) = self.rescore_all(&ctx, &[head.as_str()]).first()
                {
                    rescores[i] = c;
                }
            }
        }
        // At a sentence's start, space weighs the words by themselves: the
        // words that start sentences are what the strip may offer, not
        // evidence against the one typed.
        let starts = ctx == [crate::context::SENTENCE_START];
        let (correction, as_typed) = if starts && !words.is_empty() {
            let alone = self.rescore_all(&[], &asked[pool..]);
            self.space_correction(&typed, &words, &alone)
        } else {
            self.space_correction(&typed, &words, &rescores[pool.min(rescores.len())..])
        };
        let typed_score = as_typed.or_else(|| {
            (mixing && len >= w.autocorrect_min_len).then(|| self.typed_score(&ctx, &typed))
        });
        // Written as the dictionary's users write it: their variety of the
        // language's spelling of a word it does not accept, corrected to
        // or typed (`colour` for `color` in en-GB).
        let correction =
            correction.map(|(c, score)| (self.dict.respelled(&c).map_or(c, str::to_string), score));
        let respelling = self.dict.respelled(&typed).map(str::to_string);

        let likely = self.likely(&ctx, &asked[..pool]);
        let scored = self.ranked(
            entries,
            likely.as_deref().unwrap_or(&rescores),
            likely.is_some(),
            n,
        );
        Some(Weighed {
            suggestions: scored,
            correction,
            typed_score,
            respelling,
        })
    }

    /// The words seen after the words before (`ctx`) that start with
    /// `prefix`, which the dictionary's commonest words that do may leave
    /// out, joined to the strip's pool `entries`.
    fn add_successors(&self, entries: &mut Vec<(LexiconEntry, f32)>, ctx: &[&str], prefix: &str) {
        if !self.weights.conditional || ctx.is_empty() {
            return;
        }
        let lower = prefix.to_lowercase();
        for word in self.rescorer.next_words(ctx, SUCCESSORS_ASKED) {
            if word.starts_with(&lower)
                && word != lower
                && !entries.iter().any(|(e, _)| e.word == word)
                && let Some(log_prob) = self.dict.unigram(&word)
            {
                entries.push((LexiconEntry { word, log_prob }, 0.0));
            }
        }
    }

    /// How likely each of `words` is after `ctx`, where the rescorer says
    /// ([`Rescorer::conditional`]): what then ranks the strip, backing off
    /// to the word alone.
    fn likely(&self, ctx: &[&str], words: &[&str]) -> Option<Vec<f32>> {
        if !self.weights.conditional
            || ctx.is_empty()
            || self.rescorer.expected_latency_us() > self.latency_budget_us
        {
            return None;
        }
        self.rescorer
            .conditional(ctx, words, &|w| self.dict.unigram(w))
    }

    /// The pool's words, `entries` with their penalties, scored with their
    /// context scores (`rescores`, in the same order), best first and at
    /// most `n`.
    fn ranked(
        &self,
        entries: Vec<(LexiconEntry, f32)>,
        rescores: &[f32],
        conditional: bool,
        n: usize,
    ) -> Vec<Suggestion> {
        let w = &self.weights;
        let ctx_score = |i: usize| rescores.get(i).copied().unwrap_or(0.0);
        let mut scored: Vec<Suggestion> = entries
            .into_iter()
            .enumerate()
            .map(|(i, (entry, penalty))| {
                // Length bonus: char count, not byte len, so multibyte
                // languages (de "ß", fr accents) don't get an unfair
                // pump. Capped at 12 — long enough to prefer "thanks"
                // over "thank" but small enough that
                // "Donaudampfschiffahrtsgesellschaftskapitän" can't
                // out-rank "der" by sheer length even with a tiny
                // length weight. Length matters until the word is
                // recognisable; past that it's noise.
                #[allow(clippy::cast_precision_loss)]
                let len_bonus = entry.word.chars().count().min(12) as f32;
                // A conditional likelihood holds the word's own already.
                let score = if conditional {
                    ctx_score(i) + w.length * len_bonus - penalty
                } else {
                    w.unigram * entry.log_prob + w.context * ctx_score(i) + w.length * len_bonus
                        - penalty
                };
                Suggestion {
                    word: entry.word,
                    score,
                }
            })
            .collect();

        // total_cmp gives a consistent total order including NaN /
        // ±inf — partial_cmp + unwrap_or(Equal) sort-of works but
        // produces non-transitive orderings when any score is NaN
        // (e.g. a buggy rescorer returning NaN from a 0/0 ngram).
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(n);
        scored
    }

    /// The word as typed, `typed`, scored as a whole word after `ctx`, as
    /// space weighs it against a correction ([`Self::space_correction`]):
    /// at a sentence's start by itself.
    fn typed_score(&self, ctx: &[&str], typed: &str) -> f32 {
        let starts = ctx == [crate::context::SENTENCE_START];
        let c = self
            .rescore_all(if starts { &[] } else { ctx }, &[typed])
            .first()
            .copied()
            .unwrap_or(0.0);
        self.whole_typed(typed, c)
    }

    /// The word as typed scored as a whole word, its context score `c`: a
    /// word the dictionary does not know gets [`Weights::unknown_word`],
    /// never more than a nat below the dictionary's rarest word.
    fn whole_typed(&self, typed: &str, c: f32) -> f32 {
        let w = &self.weights;
        let unknown = self
            .dict
            .floor_log_prob()
            .map_or(w.unknown_word, |floor| w.unknown_word.max(floor - 1.0));
        w.unigram * self.dict.typed_log_prob(typed).unwrap_or(unknown) + w.context * c
    }

    /// Before the first letter: the words the rescorer expects next, in its
    /// own order. Those seen after both context words come first, then
    /// those seen after the last one, each list best first. Its scores are
    /// joint n-gram probabilities, which rank the words of one list but not
    /// of the two together: a word seen after both context words would
    /// lose to one seen only after the last. Only words the dictionary
    /// knows: the strip offers nothing a typed prefix could not, and a word
    /// the dictionary filters (`--filter-offensive`) stays out of it.
    fn next_word_strip(&self, n: usize) -> Strip {
        let ctx: Vec<&str> = self.context.iter().map(String::as_str).collect();
        Strip {
            suggestions: self
                .rescorer
                .next_words(&ctx, n * 5)
                .into_iter()
                .filter(|w| self.dict.unigram(w).is_some())
                .take(n)
                .zip(0u16..)
                .map(|(word, i)| Suggestion {
                    word,
                    score: -f32::from(i),
                })
                .collect(),
            correction: None,
        }
    }

    /// What the taps of the word in progress could have meant, and how
    /// well they fit the letters typed: decoded once per request, for the
    /// strip and for space alike. Nothing without the layout's keys, or
    /// for a word too short for either use. A spelling may run on from an
    /// elided word into the next ([`elision`]).
    fn decode_taps(&self, len: usize) -> (Vec<correct::Spelling>, f32) {
        let w = &self.weights;
        match self.keys.filter(|k| !k.is_empty()) {
            Some(keys) if len >= w.typo_min_len.min(w.autocorrect_min_len) => {
                let dict = self.dict;
                let has_prefix = |p: &str| dict.has_prefix(p) || elision(dict, p).is_some();
                (
                    correct::decode(&self.taps, keys, &has_prefix, &self.costs),
                    correct::literal_fit(&self.taps, keys, &self.costs),
                )
            }
            _ => (Vec::new(), 0.0),
        }
    }

    /// A corrected spelling's completions, at most three, best first: the
    /// dictionary's, or, for one that runs on from an elided word
    /// (`c'es`, [`elision`]), the next word's start completed after it,
    /// each recorded in `pairs` with the elided word.
    fn completions(
        &self,
        ctx: &[&str],
        spelling: &str,
        pairs: &mut HashMap<String, String>,
    ) -> Vec<LexiconEntry> {
        let hits = self.dict.prefix(spelling, 3);
        let Some((head, tail)) = elision(self.dict, spelling).filter(|_| hits.is_empty()) else {
            return hits;
        };
        let head_lp = self.dict.unigram(head).unwrap_or(0.0);
        self.dict
            .prefix(tail, 3)
            .into_iter()
            .map(|hit| {
                let word = format!("{head}{}", hit.word);
                let log_prob = head_lp + self.after_elided(ctx, head, &hit.word, hit.log_prob);
                pairs.insert(word.clone(), head.to_string());
                LexiconEntry { word, log_prob }
            })
            .collect()
    }

    /// A corrected spelling taken as a whole word, for space: its
    /// log-probability, and the lowest of its words' own, which is what
    /// [`AUTOCORRECT_MIN_LOG_PROB`] is held to (two common words are not a
    /// rare one). The dictionary's word; or, in place of a word typed that
    /// the dictionary does not know (`typed_known` false), an elided word
    /// and the word after it (`c'est` for `cest`, recorded in `pairs`),
    /// weighed as that word after it: the elided word's letters were
    /// typed, and the question is what the rest of them are. A word typed
    /// that is one (`quelle`, not `qu'elle`) is never two.
    fn whole_word(
        &self,
        ctx: &[&str],
        spelling: &str,
        typed_known: bool,
        pairs: &mut HashMap<String, String>,
    ) -> Option<(f32, f32)> {
        if let Some(lp) = self.dict.unigram(spelling) {
            return Some((lp, lp));
        }
        let (head, tail) = elision(self.dict, spelling).filter(|_| !typed_known)?;
        let tail_lp = self.dict.unigram(tail)?;
        let head_lp = self.dict.unigram(head)?;
        let lp = self.after_elided(ctx, head, tail, tail_lp);
        pairs.insert(spelling.to_string(), head.to_string());
        Some((lp, head_lp.min(tail_lp)))
    }

    /// How likely `tail` is right after `head`, an elided word, after the
    /// context `ctx`: the rescorer's log-probability, or `tail_lp`, its
    /// own, when that is higher (the rescorer has not seen the two
    /// together, and gives its floor).
    fn after_elided(&self, ctx: &[&str], head: &str, tail: &str, tail_lp: f32) -> f32 {
        let mut after = ctx.to_vec();
        after.push(head);
        self.rescore_all(&after, &[tail])
            .first()
            .map_or(tail_lp, |c| c.max(tail_lp))
    }

    /// The rescorer's context scores for `asked`, or none if it reports a
    /// cost over the per-keystroke budget: under load (a slow rescorer on
    /// weak hardware, or a composite that stacks heavy members) it is
    /// better to drop context ranking than to stall the strip.
    fn rescore_all(&self, ctx: &[&str], asked: &[&str]) -> Vec<f32> {
        if self.rescorer.expected_latency_us() > self.latency_budget_us {
            log::debug!(
                "suggestion: rescore skipped — expected {} µs > budget {} µs",
                self.rescorer.expected_latency_us(),
                self.latency_budget_us,
            );
            return Vec::new();
        }
        let r = self.rescorer.rescore(ctx, &self.surrounding_text, asked);
        debug_assert_eq!(r.len(), asked.len());
        r
    }

    /// Space's choice: of `words` (each with its log-probability, its
    /// penalty for fitting the taps worse, and the rarest of its words'
    /// log-probabilities), the best-scoring, if it beats the word as typed
    /// by [`Weights::autocorrect_margin`]. `rescores` holds the context
    /// scores of the word as typed, then of `words`.
    fn space_correction(
        &self,
        typed: &str,
        words: &[(String, f32, f32, f32)],
        rescores: &[f32],
    ) -> (Option<(String, f32)>, Option<f32>) {
        if words.is_empty() {
            return (None, None);
        }
        let w = &self.weights;
        let ctx_score = |i: usize| rescores.get(i).copied().unwrap_or(0.0);
        let whole = |lp: f32, c: f32| w.unigram * lp + w.context * c;
        let as_typed = self.whole_typed(typed, ctx_score(0));
        let correction = words
            .iter()
            .enumerate()
            .filter(|(_, (_, _, _, rarest))| *rarest >= AUTOCORRECT_MIN_LOG_PROB)
            .map(|(i, (word, lp, pen, _))| (word, whole(*lp, ctx_score(1 + i)) - pen))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, score)| *score > as_typed + w.autocorrect_margin)
            .map(|(word, score)| (word.clone(), score));
        (correction, Some(as_typed))
    }

    /// What space would commit is shown when there is room for it, or when
    /// no word starts with the letters typed, so that the strip holds only
    /// corrections anyway. It does not push out a completion of a prefix
    /// still being typed: measured, that cost more keystrokes than it
    /// saved, even with every tap astray.
    fn show_correction(
        &self,
        scored: &mut Vec<Suggestion>,
        correction: Option<&str>,
        typed: &str,
        n: usize,
    ) {
        if let Some(c) = correction
            && n > 0
            && !scored.iter().any(|s| s.word == c)
            && (scored.len() < n || !self.dict.has_prefix(typed))
        {
            let score = scored.last().map_or(0.0, |s| s.score);
            scored.truncate(n - 1);
            scored.push(Suggestion {
                word: c.to_string(),
                score,
            });
        }
    }
}

/// The strip of several languages at once, in `n` slots: each language's
/// parts ([`SuggestionEngine::strip_parts`]) with how likely it is to be
/// the one being written, a probability
/// ([`crate::prediction::languages::weights`]).
///
/// A word scores what its language gives it plus the log of the language's
/// weight, and a word several languages offer scores its best. Before the
/// first letter, where next words are ranked rather than scored, the strip
/// is the likeliest language's. The correction is the best of the
/// languages' own, weighed the same way, and it is made only when it beats
/// the word as typed weighed in all of them together: a word one language
/// writes is left alone by another's correction as far as that language is
/// likely. It is placed in the strip as one language's is
/// ([`SuggestionEngine::strip`]). With one language at weight 1, this is
/// that language's strip.
#[must_use]
pub fn mix_strips(parts: &[(f32, StripParts)], n: usize) -> Strip {
    let ln = |w: f32| w.max(f32::MIN_POSITIVE).ln();
    // The likeliest of `scored`, the first of equals.
    let likeliest = |scored: &mut dyn Iterator<Item = (f32, usize)>| {
        scored
            .fold(None, |best: Option<(f32, usize)>, (s, i)| match best {
                Some((b, _)) if b >= s => best,
                _ => Some((s, i)),
            })
            .map(|(_, i)| i)
    };
    if parts.iter().any(|(_, p)| p.next_words) {
        let i = likeliest(&mut parts.iter().enumerate().map(|(i, (w, _))| (*w, i)));
        return Strip {
            suggestions: i.map_or_else(Vec::new, |i| parts[i].1.suggestions.clone()),
            correction: None,
        };
    }
    let mut merged: Vec<Suggestion> = Vec::new();
    for (w, p) in parts {
        for s in &p.suggestions {
            let score = s.score + ln(*w);
            match merged.iter_mut().find(|m| m.word == s.word) {
                Some(m) => m.score = m.score.max(score),
                None => merged.push(Suggestion {
                    word: s.word.clone(),
                    score,
                }),
            }
        }
    }
    // Stable: equal scores keep the languages' order, and each one's.
    merged.sort_by(|a, b| b.score.total_cmp(&a.score));
    merged.truncate(n);
    let typed: Vec<(f32, usize)> = parts
        .iter()
        .enumerate()
        .filter_map(|(i, (w, p))| p.typed_score.map(|a| (a + ln(*w), i)))
        .collect();
    let as_typed = typed.iter().map(|(a, _)| *a).reduce(log_add);
    let best = likeliest(
        &mut parts
            .iter()
            .enumerate()
            .filter_map(|(i, (w, p))| p.correction.as_ref().map(|(_, s)| (s + ln(*w), i))),
    );
    let margin = Weights::default().autocorrect_margin;
    let correction = best.and_then(|i| {
        let (w, p) = &parts[i];
        let (word, score) = p.correction.as_ref()?;
        as_typed
            .is_none_or(|a| score + ln(*w) > a + margin)
            .then(|| word.clone())
    });
    // A word left as typed is written as the variety of the language
    // likeliest to write it writes it.
    let correction = correction.or_else(|| {
        let i = likeliest(&mut typed.iter().copied())
            .or_else(|| likeliest(&mut parts.iter().enumerate().map(|(i, (w, _))| (*w, i))))?;
        parts[i].1.respelling.clone()
    });
    if let Some(c) = correction.as_deref()
        && n > 0
        && !merged.iter().any(|s| s.word == c)
        && (merged.len() < n || !parts.iter().any(|(_, p)| p.has_prefix))
    {
        let score = merged.last().map_or(0.0, |s| s.score);
        merged.truncate(n - 1);
        merged.push(Suggestion {
            word: c.to_string(),
            score,
        });
    }
    Strip {
        suggestions: merged,
        correction,
    }
}

/// `ln(e^a + e^b)`, without overflow.
fn log_add(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    if m == f32::NEG_INFINITY {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// `p` as an elided word and the start of the word after it (`c'` and
/// `es` in `c'es`): a word of the dictionary that glues the next on
/// ([`Dictionary::glues_on`]), up to an apostrophe, and then the start of
/// one. The first such split, so that `qu'aujourd'h` is `qu'` and the
/// start of `aujourd'hui`.
fn elision<'p, D: Dictionary + ?Sized>(dict: &D, p: &'p str) -> Option<(&'p str, &'p str)> {
    p.match_indices('\'').find_map(|(i, _)| {
        let (head, tail) = p.split_at(i + 1);
        (!tail.is_empty()
            && dict.glues_on(head)
            && dict.unigram(head).is_some()
            && dict.has_prefix(tail))
        .then_some((head, tail))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::{MemoryDictionary, NgramModel, NgramRescorer};

    fn next_word_fixture() -> (MemoryDictionary, NgramRescorer) {
        let mut d = MemoryDictionary::new();
        for (w, p) in [("you", -2.0), ("god", -4.0), ("the", -0.5)] {
            d.insert(w, p);
        }
        let mut m = NgramModel::empty();
        m.add_bigram("thank", "you", -0.1);
        m.add_bigram("thank", "god", -2.5);
        // Seen in the tables but not in the dictionary: never offered.
        m.add_bigram("thank", "unlisted", -0.05);
        (d, NgramRescorer::new(m))
    }

    #[test]
    fn before_the_first_letter_the_strip_offers_what_comes_next() {
        let (d, r) = next_word_fixture();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_context_words(["thank"]);
        let top: Vec<String> = s.top(3).into_iter().map(|x| x.word).collect();
        assert_eq!(top, ["you", "god"], "known successors only, best first");
        assert!(
            s.fast_top(3).is_empty(),
            "next words come from top() alone, off the input loop"
        );
    }

    #[test]
    fn words_seen_after_both_context_words_come_first() {
        // The tables hold joint probabilities, so a trigram scores below
        // any bigram it extends; it is still the better evidence.
        let mut d = MemoryDictionary::new();
        for w in ["cake", "time"] {
            d.insert(w, -3.0);
        }
        let mut m = NgramModel::empty();
        m.add_trigram("piece", "of", "cake", -9.0);
        m.add_bigram("of", "time", -4.0);
        let r = NgramRescorer::new(m);
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_context_words(["piece", "of"]);
        let top: Vec<String> = s.top(3).into_iter().map(|x| x.word).collect();
        assert_eq!(top, ["cake", "time"]);
    }

    #[test]
    fn nothing_is_offered_before_the_first_word() {
        let (d, r) = next_word_fixture();
        let s = SuggestionEngine::new(&d, &r);
        assert!(s.top(3).is_empty());
        assert!(s.fast_top(3).is_empty());
    }

    #[test]
    fn a_filtered_word_is_not_offered_next_either() {
        // Next words come from the n-gram tables, which the offensive
        // filter does not wrap; the dictionary check is what keeps a
        // suppressed word out of this pool too.
        let mut dict = MemoryDictionary::new();
        dict.insert("damn", -0.5);
        dict.insert("day", -1.0);
        let filtered = crate::prediction::FilteredDictionary::new(
            dict,
            crate::offensive::OffensiveWords::from_lists(&["damn"]),
        );
        let mut model = NgramModel::empty();
        model.add_bigram("what", "damn", -0.1);
        model.add_bigram("what", "day", -0.5);
        let rescorer = NgramRescorer::new(model);
        let mut engine = SuggestionEngine::new(&filtered, &rescorer);
        engine.set_context_words(["what"]);
        let top: Vec<String> = engine.top(3).into_iter().map(|x| x.word).collect();
        assert_eq!(top, ["day"]);
    }

    fn fixture() -> (MemoryDictionary, NgramRescorer) {
        let mut d = MemoryDictionary::new();
        d.insert("the", -0.5);
        d.insert("they", -2.0);
        d.insert("there", -1.5);
        let mut m = NgramModel::empty();
        m.add_bigram("hi", "there", -0.1); // strongly boost "there" after "hi"
        (d, NgramRescorer::new(m))
    }

    #[test]
    fn context_reranks_candidates() {
        let (d, r) = fixture();
        let mut s = SuggestionEngine::new(&d, &r);
        s.feed_letter('t');
        s.feed_letter('h');
        let no_ctx = s.top(3);
        assert_eq!(no_ctx[0].word, "the");
        s.commit_suggestion("hi");
        s.feed_letter('t');
        s.feed_letter('h');
        let with_ctx = s.top(3);
        assert_eq!(with_ctx[0].word, "there");
    }

    #[test]
    fn a_word_the_context_predicts_joins_the_strip() {
        // Twenty commoner words start with b; "bread" is none of the
        // fifteen the dictionary offers, but it is what follows "rye".
        let mut d = MemoryDictionary::new();
        for i in 0u16..20 {
            d.insert(
                format!("b{}", "a".repeat(usize::from(i) + 1)),
                -2.0 - 0.01 * f32::from(i),
            );
        }
        d.insert("bread", -9.0);
        d.insert("rye", -8.0);
        let mut m = NgramModel::empty();
        m.unk_log_prob = -20.0;
        m.add_bigram("rye", "bread", -9.5);
        let r = NgramRescorer::new(m);
        let mut s = SuggestionEngine::new(&d, &r);
        s.commit_suggestion("rye");
        s.feed_letter('b');
        let top: Vec<String> = s.top(3).into_iter().map(|x| x.word).collect();
        assert_eq!(top[0], "bread", "{top:?}");
    }

    /// `fast_top` must rank by unigram + length only, never invoking
    /// the rescorer. A rescorer that panics on call confirms the
    /// fast path bypasses it entirely.
    #[test]
    fn fast_top_skips_rescorer_completely() {
        struct PanickyRescorer;
        impl Rescorer for PanickyRescorer {
            fn rescore(&self, _: &[&str], _: &str, _: &[&str]) -> Vec<f32> {
                panic!("fast_top must not call rescore");
            }
        }
        let (d, _) = fixture();
        let r = PanickyRescorer;
        let mut s = SuggestionEngine::new(&d, &r);
        // Even with a bigram-rich context, fast_top doesn't touch it.
        s.commit_suggestion("hi");
        s.feed_letter('t');
        s.feed_letter('h');
        let top = s.fast_top(3);
        // Best by unigram log-prob: "the" (-0.5) beats "there" (-1.5)
        // and "they" (-2.0).
        assert_eq!(top[0].word, "the");
    }

    #[test]
    fn fast_top_empty_prefix_yields_nothing() {
        let (d, r) = fixture();
        let s = SuggestionEngine::new(&d, &r);
        assert!(s.fast_top(5).is_empty());
    }

    /// Default `Rescorer::is_cancelled` returns `false` — Sprint
    /// 2.1's worker overrides this in the cancellable wrapper.
    #[test]
    fn rescorer_default_is_not_cancelled() {
        let r = NgramRescorer::empty();
        assert!(!r.is_cancelled());
    }

    /// The us layout's letter keys, 100 px square.
    fn us_keys() -> KeyMap {
        let cat = crate::layout::loader::test_catalog();
        KeyMap::from_layout(
            cat.get("us").unwrap(),
            crate::layout::ViewId::Base,
            1000,
            400,
        )
    }

    /// A lexicon of `words`, with a real one's floor: its rarest words sit
    /// near -16, and a typed word it does not know is weighed against that
    /// ([`Dictionary::floor_log_prob`]).
    fn dict(words: &[(&str, f32)]) -> MemoryDictionary {
        let mut d = MemoryDictionary::new();
        d.insert("qqqq", -16.0);
        for &(w, p) in words {
            d.insert(w, p);
        }
        d
    }

    #[test]
    fn without_the_layouts_keys_nothing_is_corrected() {
        let d = dict(&[("the", -0.3)]);
        let r = NgramRescorer::empty();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_word_in_progress("teh");
        let strip = s.strip(3);
        assert!(strip.suggestions.is_empty() && strip.correction.is_none());
    }

    #[test]
    fn one_language_mixed_is_its_own_strip() {
        // Every word in progress of a few, as letters on the US keys,
        // after a few contexts: the mixture of one language at weight 1 is
        // that language's strip, word for word, score for score.
        let d = dict(&[
            ("the", -0.3),
            ("tea", -3.5),
            ("ten", -4.0),
            ("there", -2.0),
            ("their", -2.5),
            ("then", -2.2),
            ("hand", -5.0),
            ("hunt", -6.0),
        ]);
        let mut m = NgramModel::empty();
        m.add_bigram("the", "there", -0.5);
        let r = NgramRescorer::new(m);
        let keys = us_keys();
        for ctx in [vec![], vec!["the"], vec![crate::context::SENTENCE_START]] {
            for typed in ["", "t", "th", "teh", "thr", "hund", "hnad", "zz", "q"] {
                let mut s = SuggestionEngine::new(&d, &r);
                s.set_keys(&keys);
                s.set_context_words(ctx.iter().copied());
                for c in typed.chars() {
                    s.feed_letter(c);
                }
                let one = s.strip(3);
                let mixed = mix_strips(&[(1.0, s.strip_parts(3))], 3);
                let words = |st: &Strip| -> Vec<(String, u32)> {
                    st.suggestions
                        .iter()
                        .map(|x| (x.word.clone(), x.score.to_bits()))
                        .collect()
                };
                assert_eq!(words(&one), words(&mixed), "{ctx:?} {typed:?}");
                assert_eq!(one.correction, mixed.correction, "{ctx:?} {typed:?}");
            }
        }
    }

    #[test]
    fn a_word_another_language_writes_is_not_corrected_into_this_ones() {
        // `ved` is a common word of the second language. Alone, the first
        // corrects it to its own `bed`, a key away; typed with the second,
        // weighed as likely, it is left as typed.
        let en = dict(&[("bed", -3.0), ("the", -0.3)]);
        let da = dict(&[("ved", -5.0), ("og", -1.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let parts = |d: &MemoryDictionary| {
            let mut s = SuggestionEngine::new(d, &r);
            s.set_keys(&keys);
            for c in "ved".chars() {
                s.feed_letter(c);
            }
            s.strip_parts(3)
        };
        let alone = mix_strips(&[(1.0, parts(&en))], 3);
        assert_eq!(alone.correction.as_deref(), Some("bed"), "{alone:?}");
        let both = mix_strips(&[(0.6, parts(&en)), (0.4, parts(&da))], 3);
        assert_eq!(both.correction, None, "{both:?}");
        assert_eq!(both.suggestions[0].word, "ved", "{both:?}");
    }

    #[test]
    fn a_word_neither_language_writes_is_corrected_by_the_likelier() {
        let en = dict(&[("the", -0.3), ("tea", -3.5)]);
        let da = dict(&[("og", -1.0), ("tre", -4.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let parts = |d: &MemoryDictionary| {
            let mut s = SuggestionEngine::new(d, &r);
            s.set_keys(&keys);
            for c in "teh".chars() {
                s.feed_letter(c);
            }
            s.strip_parts(3)
        };
        let both = mix_strips(&[(0.6, parts(&en)), (0.4, parts(&da))], 3);
        assert_eq!(both.correction.as_deref(), Some("the"), "{both:?}");
    }

    #[test]
    fn a_swapped_pair_is_corrected() {
        let d = dict(&[("the", -0.3), ("tea", -3.5), ("ten", -4.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        for c in "teh".chars() {
            s.feed_letter(c);
        }
        let strip = s.strip(3);
        assert_eq!(strip.suggestions[0].word, "the", "{strip:?}");
        assert_eq!(strip.correction.as_deref(), Some("the"));
    }

    #[test]
    fn where_the_tap_landed_decides_the_correction() {
        // "tge" is a word too, a rarer one. A tap on the middle of g means
        // g; one at its edge, towards h, is likelier a missed h.
        let d = dict(&[("the", -3.0), ("tge", -5.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let at = |c: char, dx: f32| {
            let k = keys.key(c).unwrap();
            Tap {
                letter: c,
                at: Some(correct::Pt {
                    x: k.center.x + dx * k.width,
                    y: k.center.y,
                }),
            }
        };
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_taps(vec![at('t', 0.0), at('g', 0.0), at('e', 0.0)]);
        assert_eq!(s.strip(3).correction, None, "a tap on g's middle is g");
        s.set_taps(vec![at('t', 0.0), at('g', 0.45), at('e', 0.0)]);
        assert_eq!(s.strip(3).correction.as_deref(), Some("the"));
    }

    #[test]
    fn a_known_word_typed_right_is_left_alone() {
        // "from" is far commoner, and a swap away; "form" was typed.
        let d = dict(&[("form", -6.0), ("from", -2.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("form");
        assert_eq!(s.strip(3).correction, None);
    }

    #[test]
    fn space_never_commits_a_completion() {
        // "japan" starts with what a slip of "nap" could be ("jap"), and is
        // so much commoner that a completion would win; but space ends the
        // word typed, and "nap" is one.
        let d = dict(&[("nap", -9.0), ("japan", -3.5)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("nap");
        assert_eq!(s.strip(3).correction, None);
    }

    #[test]
    fn the_correction_takes_the_last_slot_when_nothing_starts_with_the_letters() {
        // The completions of "the" outrank "the" itself on the strip, so
        // only show_correction puts what space commits there.
        let d = dict(&[
            ("the", -3.0),
            ("then", -1.0),
            ("there", -1.0),
            ("these", -1.0),
        ]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("teh");
        let strip = s.strip(3);
        assert_eq!(strip.correction.as_deref(), Some("the"));
        assert_eq!(strip.suggestions.len(), 3);
        assert_eq!(strip.suggestions[2].word, "the", "{strip:?}");
        // With room, it is added rather than put in place of another.
        let roomy = s.strip(5);
        assert!(roomy.suggestions.iter().any(|x| x.word == "the"));
        assert!(roomy.suggestions.iter().any(|x| x.word == "these"));
    }

    #[test]
    fn a_full_strip_for_a_prefix_still_being_typed_keeps_its_completions() {
        // "tha" starts words, and three of them fill the strip: the
        // correction (to "the", a slip of a onto e... here "thw" is typed,
        // w next to e) is not pushed in over them.
        let d = dict(&[
            ("the", -3.0),
            ("thwart", -1.0),
            ("thwarts", -1.5),
            ("thwarted", -1.6),
        ]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("thw");
        let strip = s.strip(3);
        assert_eq!(strip.correction.as_deref(), Some("the"));
        let words: Vec<&str> = strip.suggestions.iter().map(|x| x.word.as_str()).collect();
        assert!(!words.contains(&"the"), "{words:?}");
    }

    /// A lexicon whose words ending in an apostrophe glue the next on, as
    /// French elides: `c'est` is two words.
    struct Eliding(MemoryDictionary);

    impl Dictionary for Eliding {
        fn prefix(&self, prefix: &str, limit: usize) -> Vec<LexiconEntry> {
            self.0.prefix(prefix, limit)
        }
        fn unigram(&self, word: &str) -> Option<f32> {
            self.0.unigram(word)
        }
        fn floor_log_prob(&self) -> Option<f32> {
            self.0.floor_log_prob()
        }
        fn glues_on(&self, word: &str) -> bool {
            word.ends_with('\'')
        }
    }

    #[test]
    fn a_word_typed_without_its_elided_one_s_apostrophe_is_both() {
        let d = Eliding(dict(&[("c'", -4.0), ("est", -3.0), ("cesse", -9.0)]));
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("cest");
        let strip = s.strip(3);
        assert_eq!(strip.correction.as_deref(), Some("c'est"), "{strip:?}");
        assert!(strip.suggestions.iter().any(|x| x.word == "c'est"));
        // And its start, completed after it.
        s.set_word_in_progress("ces");
        let strip = s.strip(3);
        assert!(
            strip.suggestions.iter().any(|x| x.word == "c'est"),
            "{strip:?}"
        );
        // Nor in place of a word typed that is one.
        let d = Eliding(dict(&[("c'", -4.0), ("est", -3.0), ("cest", -9.0)]));
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("cest");
        assert_eq!(s.strip(3).correction, None);
        // Not where the lexicon does not elide.
        let plain = dict(&[("c'", -4.0), ("est", -3.0)]);
        let mut s = SuggestionEngine::new(&plain, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("cest");
        assert_ne!(s.strip(3).correction.as_deref(), Some("c'est"));
    }

    #[test]
    fn a_sentence_start_offers_its_words_but_does_not_correct_to_them() {
        use crate::context::SENTENCE_START;
        // `jello` often starts a sentence, `hello` never did.
        let d = dict(&[("hello", -10.0), ("jello", -3.0)]);
        let mut m = NgramModel::empty();
        m.add_bigram(SENTENCE_START, "jello", -1.0);
        m.add_bigram("eat", "jello", -1.0);
        m.unk_log_prob = -15.0;
        let r = NgramRescorer::new(m);
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_context_words([SENTENCE_START]);
        // Before the first letter, the strip offers it.
        assert_eq!(s.strip(3).suggestions[0].word, "jello");
        // `hello` typed right stays: space weighs the words by themselves.
        s.set_word_in_progress("hello");
        assert_eq!(s.strip(3).correction, None);
        // Elsewhere the context is evidence, and moves it.
        s.set_context_words(["eat"]);
        assert_eq!(s.strip(3).correction.as_deref(), Some("jello"));
    }

    #[test]
    fn a_missed_tap_is_corrected_on_space() {
        let d = dict(&[("hello", -1.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("helo");
        assert_eq!(s.strip(3).correction.as_deref(), Some("hello"));
    }

    #[test]
    fn an_unknown_word_with_only_a_rare_neighbour_stays() {
        // Below AUTOCORRECT_MIN_LOG_PROB a word is never corrected to.
        let d = dict(&[("zebu", -13.0), ("the", -1.0)]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("zebi");
        assert_eq!(s.strip(3).correction, None);
    }

    #[test]
    fn a_seed_scale_dictionary_does_not_rewrite_unknown_words() {
        // Every word near 0, as in the built-in seed: an unknown typed
        // word is weighed just below the rarest, not at an absolute -14.
        let mut d = MemoryDictionary::new();
        for (w, p) in [("time", -0.5), ("the", -0.1), ("rare", -3.6)] {
            d.insert(w, p);
        }
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("times");
        assert_eq!(s.strip(3).correction, None, "the plural keeps its s");
    }

    #[test]
    fn context_decides_between_the_typed_word_and_a_correction() {
        // "form" typed exactly, "from" a swap away: after "a" the typed word
        // fits and stays; after "came" its correction is likelier, swap and
        // all.
        let d = dict(&[("form", -6.0), ("from", -5.0)]);
        let mut m = NgramModel::empty();
        m.unk_log_prob = -12.0;
        m.add_bigram("came", "from", -0.5);
        m.add_bigram("a", "form", -1.0);
        let r = NgramRescorer::new(m);
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("form");
        s.set_context_words(["a"]);
        assert_eq!(s.strip(3).correction, None);
        s.set_context_words(["came"]);
        assert_eq!(s.strip(3).correction.as_deref(), Some("from"));
    }

    #[test]
    fn a_filtered_word_typed_exactly_is_not_corrected_away() {
        let mut inner = MemoryDictionary::new();
        inner.insert("qqqq", -16.0);
        inner.insert("damn", -9.0);
        inner.insert("dame", -6.0);
        let d = crate::prediction::FilteredDictionary::new(
            inner,
            crate::offensive::OffensiveWords::from_lists(&["damn"]),
        );
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("damn");
        assert_eq!(s.strip(3).correction, None);
    }

    #[test]
    fn the_correction_is_shown_when_nothing_starts_with_the_letters() {
        // Nothing starts with "teh", so the strip is corrections only and
        // what space commits is among them.
        let d = dict(&[
            ("the", -0.3),
            ("then", -2.0),
            ("they", -2.0),
            ("there", -2.5),
        ]);
        let r = NgramRescorer::empty();
        let keys = us_keys();
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_keys(&keys);
        s.set_word_in_progress("teh");
        let strip = s.strip(3);
        let words: Vec<&str> = strip.suggestions.iter().map(|x| x.word.as_str()).collect();
        assert!(words.contains(&"the"), "{words:?}");
        assert_eq!(strip.correction.as_deref(), Some("the"));
    }

    /// A rescorer whose self-reported latency is huge, so the engine
    /// should skip rescoring entirely and ignore the made-up scores.
    struct SlowRescorer;
    impl Rescorer for SlowRescorer {
        fn rescore(&self, _: &[&str], _: &str, candidates: &[&str]) -> Vec<f32> {
            // If the engine ever called us, it would let the bigram-
            // less "they" rank top via a giant boost — exactly the
            // wrong answer for the assertion below.
            vec![1_000.0; candidates.len()]
        }
        fn expected_latency_us(&self) -> u32 {
            1_000_000
        }
    }

    #[test]
    fn rescore_skipped_when_latency_exceeds_budget() {
        let (d, _) = fixture();
        let r = SlowRescorer;
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_latency_budget_us(10_000);
        s.feed_letter('t');
        s.feed_letter('h');
        let top = s.top(3);
        // SlowRescorer's giant scores were ignored, so the dictionary's
        // unigram log-prob picks "the" (-0.5, highest) over "they" /
        // "there" — proving rescore was skipped.
        assert_eq!(top[0].word, "the");
    }

    #[test]
    fn context_reranking_survives_an_asset_roundtrip() {
        let (d, r) = fixture();
        let bytes = r.model.to_bytes().unwrap();
        let m2 = NgramModel::from_bytes(&bytes).unwrap();
        let r2 = NgramRescorer::new(m2);
        let mut s = SuggestionEngine::new(&d, &r2);
        s.commit_suggestion("hi");
        s.feed_letter('t');
        s.feed_letter('h');
        let top = s.top(3);
        assert_eq!(top[0].word, "there");
    }

    /// The surrounding-text setter must reach the rescorer unchanged.
    #[test]
    fn surrounding_text_is_passed_to_rescorer() {
        struct CaptureRescorer(std::sync::Mutex<String>);
        impl Rescorer for CaptureRescorer {
            fn rescore(&self, _ctx: &[&str], surrounding: &str, candidates: &[&str]) -> Vec<f32> {
                *self.0.lock().unwrap() = surrounding.to_string();
                vec![0.0; candidates.len()]
            }
        }
        let mut d = MemoryDictionary::new();
        d.insert("hello", -1.0);
        let r = CaptureRescorer(std::sync::Mutex::new(String::new()));
        let mut s = SuggestionEngine::new(&d, &r);
        s.set_surrounding_text("hi there ");
        s.feed_letter('h');
        let _ = s.top(1);
        assert_eq!(*r.0.lock().unwrap(), "hi there ");
    }
}
