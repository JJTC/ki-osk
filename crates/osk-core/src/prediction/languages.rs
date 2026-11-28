//! Typing in several languages at once: how likely each is to be the one
//! being written now, from the words of the sentence so far.
//!
//! The strip draws on every active language ([`crate::suggestion::mix_strips`])
//! and weighs each language's words by these weights. They start from a
//! prior that favours the first language (the layout's), and each word of
//! the sentence typed so far moves them by how likely that word is in each
//! language: one common word of one language that the other does not know
//! settles which language the sentence is in. A new sentence starts from
//! the prior again, so a switch of language at a sentence's start costs
//! one word.

use super::Dictionary;

/// The first language's weight before any word of the sentence says
/// otherwise; the others share the rest.
pub const FIRST_PRIOR: f32 = 0.6;

/// No language's weight falls below this: a word of another language in
/// the middle of a sentence can still be offered.
pub const FLOOR: f32 = 0.01;

/// What a word a language does not know is taken to be in it, as a log
/// probability, or a nat below its rarest word if that is lower: a word
/// one language knows, however rare, is evidence for it.
const UNKNOWN: f32 = -14.0;

/// `word` in `dict`, as a log probability, a word it does not know scoring
/// [`UNKNOWN`].
fn log_prob(dict: &dyn Dictionary, word: &str) -> f32 {
    dict.unigram(word).unwrap_or_else(|| {
        dict.floor_log_prob()
            .map_or(UNKNOWN, |floor| UNKNOWN.min(floor - 1.0))
    })
}

/// How likely each language of `dicts` (the first the layout's) is to be
/// the one being written, given `words`, the words of the sentence so far
/// as the lexicons key them: probabilities, one per language, that sum to
/// 1. A word no language knows says nothing.
#[must_use]
pub fn weights(dicts: &[&dyn Dictionary], words: &[&str]) -> Vec<f32> {
    let k = dicts.len();
    if k < 2 {
        return vec![1.0; k];
    }
    #[allow(clippy::cast_precision_loss)]
    let rest = (1.0 - FIRST_PRIOR) / (k - 1) as f32;
    let mut log_w: Vec<f64> = (0..k)
        .map(|i| f64::from(if i == 0 { FIRST_PRIOR } else { rest }).ln())
        .collect();
    for word in words {
        if dicts.iter().all(|d| d.unigram(word).is_none()) {
            continue;
        }
        for (lw, dict) in log_w.iter_mut().zip(dicts) {
            *lw += f64::from(log_prob(*dict, word));
        }
    }
    let max = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = log_w.iter().map(|lw| (lw - max).exp()).collect();
    let sum: f64 = w.iter().sum();
    let floored: Vec<f64> = w.iter().map(|x| (x / sum).max(f64::from(FLOOR))).collect();
    let sum: f64 = floored.iter().sum();
    #[allow(clippy::cast_possible_truncation)]
    floored.iter().map(|x| (x / sum) as f32).collect()
}

/// The language of `dicts` that `word` is likeliest written in, given their
/// `weights` ([`weights`]): its index, the first of equals. A word no
/// language knows is the likeliest language's.
#[must_use]
pub fn language_of(dicts: &[&dyn Dictionary], weights: &[f32], word: &str) -> usize {
    let known = dicts.iter().any(|d| d.unigram(word).is_some());
    let mut best = (f32::NEG_INFINITY, 0);
    for (i, (dict, w)) in dicts.iter().zip(weights).enumerate() {
        let fit = if known { log_prob(*dict, word) } else { 0.0 };
        let score = w.max(f32::MIN_POSITIVE).ln() + fit;
        if score > best.0 {
            best = (score, i);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::MemoryDictionary;

    fn dict(words: &[(&str, f32)]) -> MemoryDictionary {
        let mut d = MemoryDictionary::new();
        for (w, lp) in words {
            d.insert(*w, *lp);
        }
        d
    }

    #[test]
    fn one_language_weighs_one() {
        let en = dict(&[("the", -3.0)]);
        assert_eq!(weights(&[&en], &["the"]), [1.0]);
        assert_eq!(weights(&[], &["the"]), Vec::<f32>::new());
    }

    #[test]
    fn a_sentence_starts_with_the_layouts_language_favoured() {
        let (en, da) = (dict(&[("the", -3.0)]), dict(&[("og", -3.0)]));
        let w = weights(&[&en, &da], &[]);
        assert!((w[0] - FIRST_PRIOR).abs() < 1e-6, "{w:?}");
        assert!((w[0] + w[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_word_one_language_knows_settles_it() {
        let en = dict(&[("the", -3.0), ("dog", -8.0)]);
        let da = dict(&[("og", -3.0), ("hund", -8.0)]);
        let w = weights(&[&en, &da], &["og"]);
        assert!(w[1] > 0.95, "{w:?}");
        // But never all of it: the other language is still in reach.
        assert!(w[0] >= FLOOR * 0.99, "{w:?}");
        let w = weights(&[&en, &da], &["the", "dog"]);
        assert!(w[0] > 0.95, "{w:?}");
    }

    #[test]
    fn a_word_no_language_knows_says_nothing() {
        let (en, da) = (dict(&[("the", -3.0)]), dict(&[("og", -3.0)]));
        assert_eq!(weights(&[&en, &da], &["xyzzy"]), weights(&[&en, &da], &[]));
    }

    #[test]
    fn a_word_is_learned_in_the_language_it_is_likeliest_in() {
        let en = dict(&[("the", -3.0), ("is", -4.0)]);
        let da = dict(&[("og", -3.0), ("is", -9.0)]);
        let w = weights(&[&en, &da], &[]);
        assert_eq!(language_of(&[&en, &da], &w, "og"), 1);
        assert_eq!(language_of(&[&en, &da], &w, "is"), 0);
        // A word neither knows: the likelier language's.
        assert_eq!(language_of(&[&en, &da], &w, "zyxwq"), 0);
        let w = weights(&[&en, &da], &["og", "og"]);
        assert_eq!(language_of(&[&en, &da], &w, "zyxwq"), 1);
    }
}
