//! `FstDictionary`: runtime `Dictionary` backed by an `fst::Map`, a
//! language pack's `predict/<lang>.fst`. Produced from a plain-text corpus
//! by the language-content repository's `build-predict`.
//!
//! The map's value is a raw frequency count (`u64`). At query time we
//! turn that into a log-probability so callers can rank candidates
//! uniformly with the older `MemoryDictionary`.

use super::dictionary::{Dictionary, LexiconEntry};
use fst::{Automaton, IntoStreamer, Streamer, automaton::Str};

/// A prefix-queryable dictionary backed by an FST. Cheap to clone
/// (wraps an Arc internally in `fst::Map`<Vec<u8>>); built from the bytes
/// of an installed `.fst`.
pub struct FstDictionary {
    map: fst::Map<Vec<u8>>,
    /// Precomputed `ln(total_count)`. Each unigram's log-prob is
    /// ln(count) - ln(total).
    log_total: f32,
    /// The rarest word's log-prob ([`Dictionary::floor_log_prob`]).
    floor: Option<f32>,
    /// How its language splits words, when known: which of its words
    /// glue the next on ([`Dictionary::glues_on`]).
    splitter: Option<crate::context::Splitter>,
    /// Its language, when known ([`Dictionary::respells`]).
    lang: Option<String>,
}

impl FstDictionary {
    /// Load an FST from raw bytes (typically `include_bytes!`).
    ///
    /// # Errors
    /// Returns `fst::Error` if the bytes aren't a valid FST.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, fst::Error> {
        let map = fst::Map::new(bytes)?;
        // Sum all frequency counts so we can turn them into probs.
        let mut total: u64 = 0;
        let mut rarest: Option<u64> = None;
        let mut stream = map.stream();
        while let Some((_, v)) = stream.next() {
            total = total.saturating_add(v);
            rarest = Some(rarest.map_or(v, |r| r.min(v)));
        }
        #[allow(clippy::cast_precision_loss)]
        let log_total = (total.max(1) as f32).ln();
        #[allow(clippy::cast_precision_loss)]
        let floor = rarest.map(|r| (r.max(1) as f32).ln() - log_total);
        Ok(Self {
            map,
            log_total,
            floor,
            splitter: None,
            lang: None,
        })
    }

    /// The lexicon of `lang`, whose words glue the next on as that
    /// language elides them ([`Dictionary::glues_on`]).
    #[must_use]
    pub fn with_lang(mut self, lang: &str) -> Self {
        self.splitter = Some(crate::context::Splitter::new(lang));
        self.lang = Some(lang.to_string());
        self
    }
}

impl Dictionary for FstDictionary {
    fn prefix(&self, prefix: &str, limit: usize) -> Vec<LexiconEntry> {
        if prefix.is_empty() {
            return Vec::new();
        }
        // Walk only the FST subtree under `prefix` via the
        // `starts_with` automaton: O(matches + descent depth), some
        // 10–30 keys for a typical 2-char prefix, not a full-map scan.
        let aut = Str::new(prefix).starts_with();
        let mut stream = self.map.search(aut).into_stream();
        let mut hits: Vec<LexiconEntry> = Vec::new();
        while let Some((k, v)) = stream.next() {
            if let Ok(word) = std::str::from_utf8(k) {
                #[allow(clippy::cast_precision_loss)]
                let log_prob = (v.max(1) as f32).ln() - self.log_total;
                hits.push(LexiconEntry {
                    word: word.to_string(),
                    log_prob,
                });
            }
        }
        hits.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        hits.truncate(limit);
        hits
    }

    fn unigram(&self, word: &str) -> Option<f32> {
        self.map.get(word.as_bytes()).map(|c| {
            #[allow(clippy::cast_precision_loss)]
            {
                (c.max(1) as f32).ln() - self.log_total
            }
        })
    }

    fn floor_log_prob(&self) -> Option<f32> {
        self.floor
    }

    fn glues_on(&self, word: &str) -> bool {
        self.splitter.as_ref().is_some_and(|s| s.glues_on(word))
    }

    fn respells(&self, typed: &str, other: &str) -> bool {
        self.lang
            .as_deref()
            .is_some_and(|l| crate::prediction::spelling::respells(l, typed, other))
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        // Follow the FST's transitions byte by byte: no stream, no
        // allocation, one node per byte of the prefix.
        let fst = self.map.as_fst();
        let mut node = fst.root();
        for b in prefix.bytes() {
            let Some(i) = node.find_input(b) else {
                return false;
            };
            node = fst.node(node.transition_addr(i));
        }
        node.is_final() || !node.is_empty()
    }
}

// ---------------------------------------------------------------------------
// The installed lexicons — daemons pick these up via the factory below.
// ---------------------------------------------------------------------------

/// Resolve the unigram FST for `lang`: the installed `predict/<lang>.fst`
/// (see [`crate::data_paths`]). `None` → the language has no lexicon, and
/// no suggestions.
#[must_use]
pub fn load_fst_for_lang(lang: &str) -> Option<FstDictionary> {
    let paths = crate::data_paths::runtime_data_paths(&format!("predict/{lang}.fst"));
    if let Some(d) = load_fst_from_paths(lang, &paths) {
        return Some(d);
    }
    None
}

/// Path-explicit variant of [`load_fst_for_lang`] (no env access) so
/// tests can drive it without mutating process-global state.
#[must_use]
pub fn load_fst_from_paths(lang: &str, paths: &[std::path::PathBuf]) -> Option<FstDictionary> {
    let (path, bytes) = crate::data_paths::read_first(paths)?;
    match FstDictionary::from_bytes(bytes) {
        Ok(d) => {
            log::info!(
                "prediction: loaded runtime fst {lang} from {}",
                path.display()
            );
            Some(d.with_lang(lang))
        }
        Err(e) => {
            log::warn!(
                "prediction: runtime fst {} failed to parse: {e}",
                path.display()
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `predict/<lang>.fst` of the packs `make fetch-lang` installs.
    fn installed(lang: &str) -> Option<FstDictionary> {
        let dir = crate::data_paths::checkout_data_dir().join("predict");
        load_fst_from_paths(lang, &[dir.join(format!("{lang}.fst"))])
    }

    #[test]
    fn runtime_fst_loads_from_disk() {
        let d = installed("en").expect("runtime en fst loads");
        assert!(
            !d.prefix("th", 3).is_empty(),
            "en fst must know 'th…' words"
        );
    }

    #[test]
    fn runtime_fst_none_when_missing() {
        let missing = vec![std::path::PathBuf::from("/nonexistent/ki-osk/en.fst")];
        assert!(load_fst_from_paths("en", &missing).is_none());
    }

    #[test]
    fn every_installed_fst_parses() {
        for lang in ["en", "de", "fr", "es", "it", "nl", "pt", "sv", "pl"] {
            assert!(installed(lang).is_some(), "{lang} didn't load");
        }
    }

    #[test]
    fn en_prefix_yields_hits() {
        let d = installed("en").unwrap();
        let hits = d.prefix("he", 5);
        assert!(!hits.is_empty(), "expected completions for 'he' in en");
        for h in &hits {
            assert!(h.word.starts_with("he"));
        }
    }
}
