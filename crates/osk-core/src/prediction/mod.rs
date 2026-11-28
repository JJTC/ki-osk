//! Predictive text: a prefix trie plus bigram/trigram scoring.
//!
//! The dictionary is an `fst` set for fast prefix iteration. The n-gram table
//! is a `HashMap<(u32, u32), f32>` in the `asset_codec` format (keys = word IDs,
//! values = log probabilities). The language-content repository's `build-predict`
//! produces both from a licensed corpus.
//!
//! At runtime, on each keystroke, we:
//!   1. Iterate the FST prefixed by the current word-in-progress; collect
//!      the top-K by unigram frequency.
//!   2. Re-rank those K using the bigram P(w | prev), trigram P(w | p2, p1).
//!   3. Commit the user's pick as a space-terminated `commit_string`.

pub mod correct;
pub mod dialects;
pub mod dictionary;
pub mod forms;
pub mod fst_dict;
pub mod languages;
pub mod ngram;
pub mod rescorer;
pub mod spelling;
pub mod user_words;

pub use dialects::{Variety, VarietyDictionary, VarietyRescorer, load_dialects_for_lang};
pub use dictionary::{Dictionary, FilteredDictionary, LexiconEntry, MemoryDictionary};
pub use forms::{UsualForms, load_forms_for_lang};

pub use fst_dict::{FstDictionary, load_fst_for_lang};

pub use ngram::{NgramModel, load_ngram_for_lang};
pub use rescorer::{CompositeRescorer, NgramRescorer, Rescorer};
