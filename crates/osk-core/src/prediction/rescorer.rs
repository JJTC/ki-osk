//! Pluggable candidate-scoring abstraction.
//!
//! A `Rescorer` takes a list of dictionary candidates and an
//! evolving textual context, and returns a parallel list of log-prob
//! adjustments — higher means "more likely in this context."
//! [`crate::suggestion::SuggestionEngine`] calls one per refresh and
//! folds the result into its blended ranking.
//!
//! The trait exists so context models can coexist and compose (see
//! [`CompositeRescorer`]). [`NgramRescorer`] wraps the
//! [`NgramModel`](crate::prediction::NgramModel): pure Rust, zero extra
//! deps, microsecond-class latency, and the default everywhere.
//!
//! `Send + Sync` so the daemon can hand a `Box<dyn Rescorer>` between
//! its main loop and (in future) a background warm-up task.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::prediction::NgramModel;

/// A re-ranker over dictionary candidates. Implementors may use any
/// signal — n-gram tables, learned user history, lookup tables — as long
/// as they return a score per candidate. Callers treat the scores as
/// log-probabilities, but absolute scale doesn't matter; only the
/// relative ordering is consumed.
pub trait Rescorer: Send + Sync {
    /// Score `candidates` in place. Returns a `Vec<f32>` of the same
    /// length, aligned with the input.
    ///
    /// `context_words` are the last few committed words (most recent
    /// last); `surrounding_text` is the raw text immediately before
    /// the caret, for impls that want more than the last few words.
    /// N-gram impls ignore it.
    fn rescore(
        &self,
        context_words: &[&str],
        surrounding_text: &str,
        candidates: &[&str],
    ) -> Vec<f32>;

    /// Hint at the typical wall-clock cost of one [`rescore`] call,
    /// in microseconds. Callers may skip rescoring on a given
    /// keystroke when this exceeds the available budget. Default 0
    /// for negligible-cost rescorers (n-gram, lookup tables).
    fn expected_latency_us(&self) -> u32 {
        0
    }

    /// Cooperative cancellation hook. The prediction worker wraps long-running rescorers in
    /// a `CancellableRescorer` that flips this flag when a newer
    /// keystroke supersedes the in-flight request. Heavyweight impls
    /// check this every N candidates and bail early with an empty
    /// result.
    /// The default `false` means "I never cancel"; cheap rescorers
    /// run to completion.
    fn is_cancelled(&self) -> bool {
        false
    }

    /// The words likely to follow `context_words` (most recent last), best
    /// first, at most `limit`: the strip before the first letter of the
    /// next word, in this order. The engine drops words the dictionary does
    /// not know but re-ranks nothing, so best first is the contract, not a
    /// hint. The default proposes nothing, for a context model that can
    /// only re-rank.
    fn next_words(&self, _context_words: &[&str], _limit: usize) -> Vec<String> {
        Vec::new()
    }

    /// How likely each of `candidates` is to come after `context_words`
    /// (a natural log), backing off as the evidence thins: after the last
    /// two words, where the model holds the three; else after the last,
    /// where it holds the two, at [`BACKOFF`]; else the word alone
    /// (`unigram`, the dictionary's), at twice that. `None` where the
    /// rescorer cannot say, the default: the engine then weighs the word
    /// alone and the rescorer's score apart.
    fn conditional(
        &self,
        _context_words: &[&str],
        _candidates: &[&str],
        _unigram: &dyn Fn(&str) -> Option<f32>,
    ) -> Option<Vec<f32>> {
        None
    }
}

/// What backing off one step costs a word's likelihood in
/// [`Rescorer::conditional`] (a natural log): ln 0.4, "stupid backoff"'s
/// (Brants et al., 2007).
pub const BACKOFF: f32 = -0.916;

/// Re-rank by bigram/trigram log-probability. Wraps an
/// [`NgramModel`]. When the model is empty (no `.ngram.bin` shipped
/// for the active language), every candidate scores at
/// `unk_log_prob`, which is a constant — equivalent to "no
/// re-ranking, pass through to unigram order." That makes this the
/// safe default for `SuggestionEngine`.
pub struct NgramRescorer {
    /// The wrapped n-gram table.
    pub model: NgramModel,
    /// What follows each context, for [`Rescorer::next_words`].
    next: NextWords,
    /// Each word's share of the text as the bigrams after it hold it, for
    /// a context word the dictionary does not know (the sentence's start):
    /// built the first time one is asked for.
    marginals: OnceLock<HashMap<u32, f32>>,
}

/// How many successors are kept per context: the strip shows three, and
/// the engine re-ranks a few times that.
const SUCCESSORS_KEPT: usize = 256;

/// What an n-gram model expects after each context of one or two words,
/// best first: the strip before a word's first letter, for
/// [`NgramRescorer`] and for the composers that offer the next word
/// (`crate::ime`). The tables are keyed for the other direction, so the
/// index is built from them the first time a next word is asked for; a
/// model never asked costs nothing.
#[derive(Default)]
pub(crate) struct NextWords(OnceLock<Successors>);

impl NextWords {
    /// The words seen after the last two of `context_words` (most recent
    /// last), then those seen after the last one, each list best first,
    /// without repeats, at most `limit`, by `model`: the one this index is
    /// built from, always the same.
    pub(crate) fn after(
        &self,
        model: &NgramModel,
        context_words: &[&str],
        limit: usize,
    ) -> Vec<String> {
        let Some(&last) = context_words.last() else {
            return Vec::new();
        };
        let s = self.0.get_or_init(|| Successors::build(model));
        let mut out: Vec<String> = Vec::new();
        let mut take = |list: Option<&Vec<(u32, f32)>>| {
            for &(id, _) in list.map_or(&[][..], Vec::as_slice) {
                if out.len() >= limit {
                    return;
                }
                if let Some(word) = s.word(id)
                    && !out.iter().any(|o| o == word)
                {
                    out.push(word.to_string());
                }
            }
        };
        let id = |w: &str| model.word_id(w);
        if let [.., second, _] = context_words
            && let (Some(a), Some(b)) = (id(second), id(last))
        {
            take(s.after_two.get(&(a, b)));
        }
        if let Some(b) = id(last) {
            take(s.after_one.get(&b));
        }
        out
    }
}

/// For each context of one or two words, the words seen after it, best
/// first.
struct Successors {
    /// Word by id. A map, not a table: an id says nothing about how many
    /// there are, and a table sized by a corrupt one could not be
    /// allocated.
    words: HashMap<u32, String>,
    after_one: HashMap<u32, Vec<(u32, f32)>>,
    after_two: HashMap<(u32, u32), Vec<(u32, f32)>>,
}

impl Successors {
    fn build(model: &NgramModel) -> Self {
        let words: HashMap<u32, String> = model
            .words()
            .map(|(word, id)| (id, word.to_string()))
            .collect();
        let mut after_one: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();
        for ((prev, word), lp) in model.bigrams() {
            after_one.entry(prev).or_default().push((word, lp));
        }
        let mut after_two: HashMap<(u32, u32), Vec<(u32, f32)>> = HashMap::new();
        for ((p2, p1, word), lp) in model.trigrams() {
            after_two.entry((p2, p1)).or_default().push((word, lp));
        }
        // Best first; equal scores by id, so the order never depends on
        // the tables' hash order.
        let best_first = |v: &mut Vec<(u32, f32)>| {
            v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            v.truncate(SUCCESSORS_KEPT);
            v.shrink_to_fit();
        };
        after_one.values_mut().for_each(best_first);
        after_two.values_mut().for_each(best_first);
        Self {
            words,
            after_one,
            after_two,
        }
    }

    fn word(&self, id: u32) -> Option<&str> {
        self.words.get(&id).map(String::as_str)
    }
}

impl NgramRescorer {
    /// New rescorer over the given model.
    #[must_use]
    pub fn new(model: NgramModel) -> Self {
        Self {
            model,
            next: NextWords::default(),
            marginals: OnceLock::new(),
        }
    }

    /// Empty rescorer — every candidate scores at the model's
    /// `unk_log_prob`. Useful as a non-`Option`-returning fallback
    /// for callers that always want a rescorer present.
    #[must_use]
    pub fn empty() -> Self {
        Self::new(NgramModel::empty())
    }
}

impl NgramRescorer {
    /// `word`'s share of the text as the bigrams after it hold it (a
    /// natural log): the dictionary's, nearly, for a word it knows; for
    /// the sentence's start, which it does not, the only one there is.
    fn marginal(&self, word: &str) -> Option<f32> {
        let m = self.marginals.get_or_init(|| {
            let mut sums: HashMap<u32, f64> = HashMap::new();
            for ((prev, _), lp) in self.model.bigrams() {
                *sums.entry(prev).or_default() += f64::from(lp).exp();
            }
            #[allow(clippy::cast_possible_truncation)]
            sums.into_iter()
                .map(|(id, sum)| (id, sum.ln() as f32))
                .collect()
        });
        m.get(&self.model.word_id(word)?).copied()
    }
}

impl Rescorer for NgramRescorer {
    fn rescore(
        &self,
        context_words: &[&str],
        _surrounding_text: &str,
        candidates: &[&str],
    ) -> Vec<f32> {
        candidates
            .iter()
            .map(|c| self.model.score(c, context_words))
            .collect()
    }

    /// The tables hold each pair's and triple's share of the text, so a
    /// word's likelihood after its context is that share less the
    /// context's own: the pair's (the words before), or the word before's
    /// (the dictionary's, or the bigrams' for the sentence's start).
    fn conditional(
        &self,
        context_words: &[&str],
        candidates: &[&str],
        unigram: &dyn Fn(&str) -> Option<f32>,
    ) -> Option<Vec<f32>> {
        let unk = self.model.unk_log_prob;
        let known = |lp: f32| lp.total_cmp(&unk).is_ne();
        let last = context_words.last().copied();
        let second = context_words.len().checked_sub(2).map(|i| context_words[i]);
        // The pair before, as the bigrams hold it; the word before alone.
        let pair = match (second, last) {
            (Some(p2), Some(p1)) => Some(self.model.score(p1, &[p2])).filter(|&lp| known(lp)),
            _ => None,
        };
        let before = last.and_then(|p1| unigram(p1).or_else(|| self.marginal(p1)));
        Some(
            candidates
                .iter()
                .map(|&w| {
                    if let Some(p1) = last {
                        let two = self.model.score(w, &[p1]);
                        if let (Some(p2), Some(pair)) = (second, pair) {
                            let three = self.model.score(w, &[p2, p1]);
                            // The model fell back to the pair where it holds
                            // no triple.
                            if three.total_cmp(&two).is_ne() && known(three) {
                                return three - pair;
                            }
                        }
                        if known(two)
                            && let Some(before) = before
                        {
                            return two - before + BACKOFF;
                        }
                        return unigram(w).map_or(unk, |u| u + 2.0 * BACKOFF);
                    }
                    unigram(w).unwrap_or(unk)
                })
                .collect(),
        )
    }

    /// The words seen after the last two context words, then those seen
    /// after the last one, each list best first, without repeats.
    fn next_words(&self, context_words: &[&str], limit: usize) -> Vec<String> {
        self.next.after(&self.model, context_words, limit)
    }
}

/// Weighted-sum composition of multiple rescorers. The
/// `SuggestionEngine` already multiplies the rescorer's output by
/// `weights.context`; this blends `w_a*a + w_b*b + …` *inside* that
/// single rescorer score, so the engine sees one number per candidate.
///
/// Why this lives at the trait layer rather than in the engine: the
/// engine already passes the full candidate batch to `rescore`, so an
/// impl with per-call setup pays it once per refresh, however many
/// other signals get blended on top.
pub struct CompositeRescorer {
    /// `(rescorer, weight)` pairs. Empty composite returns zero per
    /// candidate, which the engine treats as "no context signal."
    /// The boxed trait objects must include `Send + Sync` because
    /// the daemon stores the composite behind a `Box<dyn Rescorer +
    /// Send + Sync>` field on `App`, and trait-object auto-traits
    /// don't propagate from the trait bound alone.
    members: Vec<(Box<dyn Rescorer + Send + Sync>, f32)>,
}

impl CompositeRescorer {
    /// Empty composite — zero score per candidate.
    #[must_use]
    pub fn new() -> Self {
        Self {
            members: Vec::new(),
        }
    }

    /// Append a rescorer with its weight. Builder-style for ergonomic
    /// daemon-side construction.
    #[must_use]
    pub fn with(mut self, rescorer: Box<dyn Rescorer + Send + Sync>, weight: f32) -> Self {
        self.members.push((rescorer, weight));
        self
    }

    /// Number of inner rescorers — handy for diagnostics + tests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether any rescorer is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
}

impl Default for CompositeRescorer {
    fn default() -> Self {
        Self::new()
    }
}

impl Rescorer for CompositeRescorer {
    fn rescore(
        &self,
        context_words: &[&str],
        surrounding_text: &str,
        candidates: &[&str],
    ) -> Vec<f32> {
        let mut total = vec![0.0_f32; candidates.len()];
        for (rescorer, weight) in &self.members {
            let scores = rescorer.rescore(context_words, surrounding_text, candidates);
            // Defensive: an impl that returned the wrong-length vec
            // would corrupt the suggestion strip silently. Truncate
            // to the shorter side and log; never panic on user
            // input paths.
            let len = scores.len().min(total.len());
            if scores.len() != total.len() {
                log::warn!(
                    "rescorer returned {} scores for {} candidates; truncating",
                    scores.len(),
                    total.len(),
                );
            }
            for i in 0..len {
                total[i] += weight * scores[i];
            }
        }
        total
    }

    /// The first member's that says: likelihoods are not summed.
    fn conditional(
        &self,
        context_words: &[&str],
        candidates: &[&str],
        unigram: &dyn Fn(&str) -> Option<f32>,
    ) -> Option<Vec<f32>> {
        self.members
            .iter()
            .find_map(|(r, _)| r.conditional(context_words, candidates, unigram))
    }

    fn expected_latency_us(&self) -> u32 {
        self.members
            .iter()
            .map(|(r, _)| r.expected_latency_us())
            .sum()
    }

    /// Every member's proposals, in member order, without repeats.
    fn next_words(&self, context_words: &[&str], limit: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for (rescorer, _) in &self.members {
            for w in rescorer.next_words(context_words, limit) {
                if out.len() >= limit {
                    return out;
                }
                if !out.contains(&w) {
                    out.push(w);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn successor_model() -> NgramModel {
        let mut m = NgramModel::empty();
        m.add_bigram("of", "the", -0.5);
        m.add_bigram("of", "a", -1.0);
        m.add_bigram("of", "course", -2.0);
        m.add_trigram("one", "of", "them", -0.1);
        m.add_trigram("one", "of", "the", -0.3);
        m
    }

    #[test]
    fn next_words_come_from_two_words_of_context_then_one() {
        let r = NgramRescorer::new(successor_model());
        assert_eq!(
            r.next_words(&["one", "of"], 4),
            ["them", "the", "a", "course"]
        );
        assert_eq!(r.next_words(&["of"], 2), ["the", "a"]);
        assert_eq!(
            r.next_words(&["two", "of"], 2),
            ["the", "a"],
            "an unseen pair falls back to the last word"
        );
        assert_eq!(r.next_words(&["nothing"], 3), Vec::<String>::new());
        assert_eq!(r.next_words(&[], 3), Vec::<String>::new());
    }

    #[test]
    fn equal_successors_come_in_a_fixed_order() {
        // Ties go by word id (insertion order), never by hash order, so
        // the strip does not reshuffle between runs. Each round builds a
        // new model, whose tables get new hash seeds (a clone would keep
        // the old ones, and so the old order).
        for _ in 0..8 {
            let mut m = NgramModel::empty();
            for w in ["b", "c", "a"] {
                m.add_bigram("x", w, -1.0);
            }
            assert_eq!(NgramRescorer::new(m).next_words(&["x"], 3), ["b", "c", "a"]);
        }
    }

    #[test]
    fn a_composite_proposes_every_members_next_words_once() {
        let mut other = NgramModel::empty();
        other.add_bigram("of", "course", -0.1);
        other.add_bigram("of", "mine", -0.2);
        let c = CompositeRescorer::new()
            .with(Box::new(NgramRescorer::new(successor_model())), 1.0)
            .with(Box::new(NgramRescorer::new(other)), 1.0);
        assert_eq!(c.next_words(&["of"], 5), ["the", "a", "course", "mine"]);
        assert_eq!(c.next_words(&["of"], 2), ["the", "a"]);
    }

    #[test]
    fn a_word_after_two_words_outranks_one_after_the_last_alone() {
        // The tables hold shares of the text: "to be" is the commoner pair,
        // but "want to go" is held whole, and "go" is likelier after "want
        // to" than "be" is.
        let mut m = NgramModel::empty();
        m.unk_log_prob = -20.0;
        m.add_bigram("want", "to", -6.0);
        m.add_bigram("to", "be", -5.0);
        m.add_bigram("to", "go", -7.0);
        m.add_trigram("want", "to", "go", -8.0);
        let r = NgramRescorer::new(m);
        let unigram = |w: &str| match w {
            "to" => Some(-3.0),
            "be" => Some(-4.0),
            "go" => Some(-6.0),
            "want" => Some(-7.0),
            _ => None,
        };
        let c = r
            .conditional(&["want", "to"], &["go", "be", "xyz"], &unigram)
            .unwrap();
        assert!((c[0] - -2.0).abs() < 1e-5, "{c:?}"); // -8 - -6
        assert!((c[1] - (-5.0 + 3.0 + BACKOFF)).abs() < 1e-5, "{c:?}");
        assert!(c[0] > c[1]);
        // A word neither table holds after them falls back to itself, or
        // to the floor.
        assert!((c[2] - -20.0).abs() < 1e-5, "{c:?}");
        // The joint shares, weighed directly, rank them the other way.
        let joint = r.rescore(&["want", "to"], "", &["go", "be"]);
        assert!(joint[0] < joint[1]);
    }

    #[test]
    fn ngram_rescorer_returns_one_score_per_candidate() {
        let mut m = NgramModel::empty();
        m.add_bigram("thank", "you", -0.1);
        let r = NgramRescorer::new(m);
        let scores = r.rescore(&["thank"], "", &["you", "yes", "yet"]);
        assert_eq!(scores.len(), 3);
        // "you" matches the bigram → much better than the unk floor.
        assert!(scores[0] > scores[1]);
        assert!(scores[0] > scores[2]);
        // "yes"/"yet" both fall through to unk, so equal.
        assert!((scores[1] - scores[2]).abs() < 1e-6);
    }

    #[test]
    fn empty_rescorer_returns_uniform_unk() {
        let r = NgramRescorer::empty();
        let scores = r.rescore(&["any", "context"], "any text", &["a", "b", "c"]);
        assert!(
            scores
                .iter()
                .all(|&s| (s - r.model.unk_log_prob).abs() < 1e-6)
        );
    }

    #[test]
    fn ngram_rescorer_default_latency_is_zero() {
        let r = NgramRescorer::empty();
        assert_eq!(r.expected_latency_us(), 0);
    }

    /// A rescorer that returns a fixed score regardless of input —
    /// the simplest possible building block for composition tests.
    struct ConstRescorer {
        value: f32,
        latency: u32,
    }

    impl Rescorer for ConstRescorer {
        fn rescore(&self, _: &[&str], _: &str, candidates: &[&str]) -> Vec<f32> {
            vec![self.value; candidates.len()]
        }
        fn expected_latency_us(&self) -> u32 {
            self.latency
        }
    }

    #[test]
    fn composite_empty_returns_zero_per_candidate() {
        let r = CompositeRescorer::new();
        let scores = r.rescore(&[], "", &["a", "b"]);
        assert_eq!(scores, vec![0.0, 0.0]);
        assert!(r.is_empty());
        assert_eq!(r.expected_latency_us(), 0);
    }

    #[test]
    fn composite_sums_weighted_inner_scores() {
        // (1.0)*2.0 + (0.5)*4.0 = 4.0 per candidate
        let r = CompositeRescorer::new()
            .with(
                Box::new(ConstRescorer {
                    value: 2.0,
                    latency: 100,
                }),
                1.0,
            )
            .with(
                Box::new(ConstRescorer {
                    value: 4.0,
                    latency: 200,
                }),
                0.5,
            );
        let scores = r.rescore(&[], "", &["x", "y", "z"]);
        for s in scores {
            assert!((s - 4.0).abs() < 1e-6);
        }
        // Latencies sum across members.
        assert_eq!(r.expected_latency_us(), 300);
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn composite_handles_negative_weights() {
        // Useful if someone wants a "bias against this signal" knob.
        let r = CompositeRescorer::new()
            .with(
                Box::new(ConstRescorer {
                    value: 1.0,
                    latency: 0,
                }),
                1.0,
            )
            .with(
                Box::new(ConstRescorer {
                    value: 0.5,
                    latency: 0,
                }),
                -2.0,
            );
        let scores = r.rescore(&[], "", &["x"]);
        assert!((scores[0] - 0.0).abs() < 1e-6);
    }
}
