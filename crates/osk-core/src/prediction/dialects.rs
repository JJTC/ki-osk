//! A language seen from one of its varieties, through its dialect flags
//! (`predict/<lang>.dialects.bin`, [`osk_data::dialects`]): the lexicon
//! offers each word as the variety usually spells it (`colour` in en-GB,
//! as common as the lexicon's `color` is), words the variety does not use
//! come later, the n-gram tables read a variety's spelling as the one they
//! know, and autocorrect writes the variety's spelling for one it does not
//! accept ([`Variety::correction`]).

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::sync::Arc;

pub use osk_data::dialects::{DialectWord, Dialects, varieties};

use super::{Dictionary, LexiconEntry, Rescorer};

/// How much less likely a word the variety does not use is offered, in
/// log-probability: a word of another variety with no spelling of this
/// one.
const ELSEWHERE: f32 = 3.0;

/// One variety of a language, over its lexicon.
#[derive(Debug, Clone)]
pub struct Variety {
    table: Dialects,
    bit: usize,
    tag: String,
    /// The variety's spellings the lexicon does not hold as its own, each
    /// with the spelling the lexicon holds most of the same word, whose
    /// frequency it takes (`realise` → `realize`), or none for a word of
    /// the variety alone (`lakh`), which takes the lexicon's floor.
    borrows: BTreeMap<String, Option<String>>,
    /// The spelling the variety writes for a word it spells otherwise
    /// (`color` → `colour` in en-GB).
    offered: HashMap<String, String>,
}

impl Variety {
    /// `lang`'s variety `region` (`GB`, `BR`) in its dialect `table`, over
    /// its `lexicon`; `None` when the table has no such variety.
    #[must_use]
    pub fn new(
        lang: &str,
        table: Dialects,
        region: &str,
        lexicon: &dyn Dictionary,
    ) -> Option<Self> {
        let bit = table.variety(region)?;
        let usual = |w: &DialectWord| w.usual & (1 << bit) != 0;
        let lp = |w: &DialectWord| lexicon.unigram(&w.word);
        let mut borrows = BTreeMap::new();
        let mut offered = HashMap::new();
        for group in &table.groups {
            let members: Vec<&DialectWord> = group
                .iter()
                .filter_map(|&i| table.words.get(i as usize))
                .collect();
            // The spelling the lexicon holds most of, and the variety's
            // own, the more common of its own when it has two.
            let most = |ws: &mut dyn Iterator<Item = &&DialectWord>| {
                ws.filter_map(|w| lp(w).map(|p| (w.word.clone(), p)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(w, _)| w)
            };
            let Some(donor) = most(&mut members.iter()) else {
                continue;
            };
            let Some(theirs) = most(&mut members.iter().filter(|w| usual(w)))
                .or_else(|| members.iter().find(|w| usual(w)).map(|w| w.word.clone()))
            else {
                continue;
            };
            if theirs != donor
                && lexicon
                    .unigram(&theirs)
                    .is_none_or(|own| lexicon.unigram(&donor).is_some_and(|d| d > own))
            {
                borrows.insert(theirs.clone(), Some(donor));
            }
            for w in &members {
                if !usual(w) {
                    offered.insert(w.word.clone(), theirs.clone());
                }
            }
        }
        for w in &table.words {
            if w.group.is_none() && usual(w) && lp(w).is_none() {
                borrows.insert(w.word.clone(), None);
            }
        }
        Some(Self {
            tag: format!("{lang}-{}", table.varieties[bit]),
            table,
            bit,
            borrows,
            offered,
        })
    }

    /// The variety's BCP 47 tag (`en-GB`).
    #[must_use]
    pub fn tag(&self) -> &str {
        &self.tag
    }

    /// The spelling the variety writes for `word`, a word it spells
    /// otherwise (`color` → `colour` in en-GB): what the strip offers in
    /// its place.
    #[must_use]
    pub fn offered(&self, word: &str) -> Option<&str> {
        self.offered.get(word).map(String::as_str)
    }

    /// What autocorrect writes for `word` typed: the variety's spelling,
    /// when it does not accept `word` (`color` → `colour` in en-GB; en-CA
    /// accepts `color` and keeps it).
    #[must_use]
    pub fn correction(&self, word: &str) -> Option<&str> {
        if self.accepts(word) {
            None
        } else {
            self.offered(word)
        }
    }

    /// Whether the variety uses `word`: every word its table does not
    /// list.
    #[must_use]
    pub fn accepts(&self, word: &str) -> bool {
        self.table.accepts(word, self.bit)
    }

    /// `word` as the lexicon and the n-gram tables know it: a spelling of
    /// the variety they lack is read as theirs (`realise` → `realize`).
    #[must_use]
    pub fn known_as<'a>(&'a self, word: &'a str) -> &'a str {
        self.borrows
            .get(word)
            .and_then(|d| d.as_deref())
            .unwrap_or(word)
    }

    /// The variety's spellings the lexicon lacks that start with `prefix`.
    fn borrowed_from<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.borrows
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
            .map(|(w, _)| w.as_str())
            .take_while(move |w| w.starts_with(prefix))
    }
}

/// A lexicon as one of its language's varieties reads it ([`Variety`]).
pub struct VarietyDictionary<D> {
    inner: D,
    variety: Arc<Variety>,
}

impl<D: Dictionary> VarietyDictionary<D> {
    /// `inner`, read as `variety`.
    pub fn new(inner: D, variety: Arc<Variety>) -> Self {
        Self { inner, variety }
    }

    /// The log-probability of `word` by `lp`, for the variety: a spelling
    /// of its own the lexicon lacks takes that of the lexicon's spelling
    /// of the word, or the floor for a word of the variety alone.
    fn variety_log_prob(&self, word: &str, lp: impl Fn(&str) -> Option<f32>) -> Option<f32> {
        match self.variety.borrows.get(word) {
            Some(Some(donor)) => match (lp(word), lp(donor)) {
                (Some(own), Some(theirs)) => Some(own.max(theirs)),
                (own, theirs) => own.or(theirs),
            },
            Some(None) => lp(word).or_else(|| self.inner.floor_log_prob()),
            None => lp(word),
        }
    }
}

impl<D: Dictionary> Dictionary for VarietyDictionary<D> {
    /// The lexicon's words as the variety writes them, those it does not
    /// use later, and its own spellings the lexicon lacks, each as common
    /// as the lexicon's spelling of the word.
    fn prefix(&self, prefix: &str, limit: usize) -> Vec<LexiconEntry> {
        let v = &self.variety;
        let mut best: HashMap<String, f32> = HashMap::new();
        let mut put = |w: String, lp: f32| {
            let slot = best.entry(w).or_insert(f32::NEG_INFINITY);
            *slot = slot.max(lp);
        };
        for e in self
            .inner
            .prefix(prefix, limit.saturating_mul(2).max(limit + 4))
        {
            // A word the variety spells otherwise is offered as it spells
            // it, even once the letters typed are the other spelling's
            // (`colour` for `color` typed): space would write it anyway.
            // The other spelling stays, later, where the variety accepts
            // it (`color` in en-CA).
            if let Some(theirs) = v.offered(&e.word) {
                put(theirs.to_string(), e.log_prob);
            }
            match (v.offered(&e.word), v.accepts(&e.word)) {
                (Some(_), false) => {}
                (Some(_), true) | (None, false) => put(e.word, e.log_prob - ELSEWHERE),
                (None, true) => put(e.word, e.log_prob),
            }
        }
        for w in v.borrowed_from(prefix) {
            if let Some(lp) = self.unigram(w) {
                put(w.to_string(), lp);
            }
        }
        let mut out: Vec<LexiconEntry> = best
            .into_iter()
            .map(|(word, log_prob)| LexiconEntry { word, log_prob })
            .collect();
        out.sort_by(|a, b| {
            b.log_prob
                .total_cmp(&a.log_prob)
                .then_with(|| a.word.cmp(&b.word))
        });
        out.truncate(limit);
        out
    }

    fn unigram(&self, word: &str) -> Option<f32> {
        self.variety_log_prob(word, |w| self.inner.unigram(w))
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.inner.has_prefix(prefix) || self.variety.borrowed_from(prefix).next().is_some()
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

    fn typed_log_prob(&self, word: &str) -> Option<f32> {
        self.variety_log_prob(word, |w| self.inner.typed_log_prob(w))
    }

    /// The variety's spelling of a word it does not accept
    /// ([`Variety::correction`]).
    fn respelled(&self, word: &str) -> Option<&str> {
        self.variety.correction(word)
    }
}

/// A rescorer as one of its language's varieties reads it: a spelling of
/// the variety's is scored as the one the n-gram tables know, and the
/// words they expect next are offered in the variety's spelling.
pub struct VarietyRescorer {
    inner: Arc<dyn Rescorer + Send + Sync>,
    variety: Arc<Variety>,
}

impl VarietyRescorer {
    /// `inner`, read as `variety`.
    pub fn new(inner: Arc<dyn Rescorer + Send + Sync>, variety: Arc<Variety>) -> Self {
        Self { inner, variety }
    }
}

impl Rescorer for VarietyRescorer {
    fn rescore(&self, context: &[&str], surrounding_text: &str, candidates: &[&str]) -> Vec<f32> {
        let v = &self.variety;
        let context: Vec<&str> = context.iter().map(|w| v.known_as(w)).collect();
        let candidates: Vec<&str> = candidates.iter().map(|w| v.known_as(w)).collect();
        self.inner.rescore(&context, surrounding_text, &candidates)
    }

    fn conditional(
        &self,
        context: &[&str],
        candidates: &[&str],
        unigram: &dyn Fn(&str) -> Option<f32>,
    ) -> Option<Vec<f32>> {
        let v = &self.variety;
        let context: Vec<&str> = context.iter().map(|w| v.known_as(w)).collect();
        let candidates: Vec<&str> = candidates.iter().map(|w| v.known_as(w)).collect();
        self.inner.conditional(&context, &candidates, unigram)
    }

    fn expected_latency_us(&self) -> u32 {
        self.inner.expected_latency_us()
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    fn next_words(&self, context: &[&str], limit: usize) -> Vec<String> {
        let v = &self.variety;
        let context: Vec<&str> = context.iter().map(|w| v.known_as(w)).collect();
        let mut out: Vec<String> = Vec::new();
        for w in self.inner.next_words(&context, limit) {
            let w = v.offered(&w).map_or(w.clone(), str::to_string);
            if !out.contains(&w) {
                out.push(w);
            }
        }
        out
    }
}

/// `lang`'s dialect flags: the installed `predict/<lang>.dialects.bin`
/// ([`crate::data_paths`]). `None` for a language without any.
#[must_use]
pub fn load_dialects_for_lang(lang: &str) -> Option<Dialects> {
    let paths = crate::data_paths::runtime_data_paths(&format!("predict/{lang}.dialects.bin"));
    if let Some((path, bytes)) = crate::data_paths::read_first(&paths) {
        match Dialects::from_bytes(&bytes) {
            Ok(d) => return Some(d),
            Err(e) => log::warn!("prediction: {} failed to parse: {e}", path.display()),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::{MemoryDictionary, NgramModel, NgramRescorer};

    const US: u32 = 1;
    const GB: u32 = 2;
    const CA: u32 = 4;
    const AU: u32 = 8;
    const IN: u32 = 16;

    fn table() -> Dialects {
        let w = |word: &str, usual: u32, accepted: u32, group: Option<u32>| DialectWord {
            word: word.into(),
            usual,
            accepted,
            group,
        };
        Dialects {
            varieties: varieties("en").iter().map(ToString::to_string).collect(),
            words: vec![
                w("color", US, US | CA | AU, Some(0)),
                w("colour", GB | CA | AU | IN, GB | CA | AU | IN, Some(0)),
                w("lakh", IN, IN, None),
                w("realise", GB | AU | IN, GB | AU | IN, Some(1)),
                w("realize", US | CA, US | CA | GB | IN, Some(1)),
            ],
            groups: vec![vec![0, 1], vec![3, 4]],
        }
    }

    fn lexicon() -> MemoryDictionary {
        let mut d = MemoryDictionary::new();
        for (w, lp) in [
            ("color", -3.0),
            ("colour", -9.0),
            ("realize", -5.0),
            ("the", -1.0),
        ] {
            d.insert(w, lp);
        }
        d.insert("qqqq", -12.0);
        d
    }

    #[test]
    fn the_strip_offers_the_varietys_spelling_as_common_as_the_lexicons() {
        let lex = lexicon();
        let gb = Arc::new(Variety::new("en", table(), "GB", &lex).unwrap());
        assert_eq!(gb.tag(), "en-GB");
        let d = VarietyDictionary::new(lexicon(), Arc::clone(&gb));
        let first = |p: &str| d.prefix(p, 3).first().map(|e| (e.word.clone(), e.log_prob));
        assert_eq!(first("colo"), Some(("colour".to_string(), -3.0)));
        assert_eq!(first("realis"), Some(("realise".to_string(), -5.0)));
        assert!(d.has_prefix("realis"));
        assert_eq!(d.unigram("colour"), Some(-3.0));
        // Typed as an American would, accepted (realize) or not (color).
        assert_eq!(gb.correction("realize"), None);
        assert_eq!(gb.correction("color"), Some("colour"));
        assert_eq!(d.typed_log_prob("color"), Some(-3.0));
        // A word of India alone takes the lexicon's floor there, and is
        // not offered elsewhere.
        let india = Variety::new("en", table(), "IN", &lex).unwrap();
        let d = VarietyDictionary::new(lexicon(), Arc::new(india));
        assert_eq!(d.unigram("lakh"), Some(-12.0));
        assert_eq!(VarietyDictionary::new(lexicon(), gb).unigram("lakh"), None);
        // An American keeps the lexicon's spellings.
        let us = Variety::new("en", table(), "US", &lex).unwrap();
        assert_eq!(us.offered("color"), None);
        assert_eq!(us.correction("colour"), Some("color"));
        assert!(Variety::new("en", table(), "BR", &lex).is_none());
    }

    #[test]
    fn space_writes_the_varietys_spelling_of_a_word_it_does_not_accept() {
        use crate::suggestion::SuggestionEngine;
        let lex = lexicon();
        let rescorer = NgramRescorer::empty();
        let strip = |region: &str, typed: &str| {
            let v = Arc::new(Variety::new("en", table(), region, &lex).unwrap());
            let d = VarietyDictionary::new(lexicon(), v);
            let mut e = SuggestionEngine::new(&d, &rescorer);
            e.set_word_in_progress(typed);
            let s = e.strip(3);
            let words: Vec<String> = s.suggestions.into_iter().map(|s| s.word).collect();
            (words, s.correction)
        };
        // en-GB writes colour, and offers it, for color typed.
        let (words, correction) = strip("GB", "color");
        assert_eq!(correction.as_deref(), Some("colour"));
        assert_eq!(words.first().map(String::as_str), Some("colour"));
        assert!(!words.iter().any(|w| w == "color"), "{words:?}");
        // en-CA accepts color: it stays, and colour is offered first.
        let (words, correction) = strip("CA", "color");
        assert_eq!(correction, None);
        assert_eq!(words, ["colour", "color"]);
        // A word the variety accepts as typed, and one everyone writes.
        assert_eq!(strip("GB", "realize").1, None);
        assert_eq!(strip("GB", "the").1, None);
    }

    /// The `pt` pack's table, over its lexicon, which holds more of
    /// Brazil's spellings: each country writes its own, those of Portugal
    /// as common as Brazil's are.
    #[test]
    fn the_pt_packs_tables_read_portugal_and_brazil_apart() {
        let dir = crate::data_paths::checkout_data_dir().join("predict");
        let lex = crate::prediction::fst_dict::load_fst_from_paths("pt", &[dir.join("pt.fst")])
            .expect("a Portuguese lexicon");
        let table = std::fs::read(dir.join("pt.dialects.bin"))
            .ok()
            .and_then(|b| Dialects::from_bytes(&b).ok())
            .expect("Portuguese dialect flags");
        let pt = Variety::new("pt", table.clone(), "PT", &lex).unwrap();
        let br = Variety::new("pt", table, "BR", &lex).unwrap();
        assert_eq!(pt.correction("contato"), Some("contacto"));
        assert_eq!(br.correction("facto"), Some("fato"));
        // Everyone's word for a suit, as well as Brazil's for a fact.
        assert_eq!(pt.correction("fato"), None);
        let brazils = lex.unigram("econômico").expect("Brazil's spelling");
        assert!(lex.unigram("económico").is_none_or(|own| own < brazils));
        let d = VarietyDictionary::new(lex, Arc::new(pt));
        assert!(d.unigram("económico").is_some_and(|p| p >= brazils));
        assert!(d.prefix("econ", 3).iter().any(|e| e.word == "económico"));
    }

    #[test]
    fn the_ngram_tables_read_the_varietys_spelling_as_theirs() {
        let lex = lexicon();
        let gb = Arc::new(Variety::new("en", table(), "GB", &lex).unwrap());
        let mut m = NgramModel::empty();
        m.add_bigram("i", "realize", -0.5);
        m.add_bigram("the", "color", -0.7);
        m.unk_log_prob = -9.0;
        let r = VarietyRescorer::new(Arc::new(NgramRescorer::new(m)), gb);
        assert_eq!(r.rescore(&["i"], "", &["realise"]), vec![-0.5]);
        assert_eq!(r.next_words(&["the"], 3), vec!["colour".to_string()]);
    }
}
