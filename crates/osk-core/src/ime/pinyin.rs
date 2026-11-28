//! Mandarin Pinyin → Hanzi input method.
//!
//! The parser splits the preedit string into a sequence of **initial + final**
//! tokens. Tone marks are ignored (toneless Pinyin). The candidate dictionary
//! is left pluggable: the composer calls [`PinyinDict::lookup`] for each
//! parsed syllable run. A platform plugs in the CC-CEDICT-derived
//! [`CedictPinyinDict`] of the `zh-Hans` pack ([`load_pinyin`]) and its
//! Pinyin tables ([`load_pinyin_tables`]); without the pack, a
//! [`NoopPinyinDict`] types the letters and offers nothing.
//!
//! Two opt-in front-ends leave this pipeline unchanged:
//!
//! - **Fuzzy Pinyin** ([`super::pinyin_fuzzy`], `--pinyin-fuzzy`) widens
//!   the *lookup*: each parsed syllable is also tried under the spellings
//!   a speaker who merges `zh`/`z` or `-n`/`-ng` would produce.
//! - **Double Pinyin** ([`super::double_pinyin`], `--pinyin-double`)
//!   narrows the *input*: two keys per syllable, expanded back to full
//!   Pinyin before anything here sees it.
//!
//! Both default to off. They compose — double Pinyin expands first, then
//! the expansion is what fuzzy matching widens.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use osk_data::pinyin::Syllables;
use osk_data::pinyin::double::{Scheme, Schemes};

use super::learn::LearnedReadings;
use super::{Ime, ImeResponse, KeyEvent};

/// Abstract dictionary — any source of Pinyin → Hanzi lookups.
pub trait PinyinDict: Send + Sync {
    /// Return up to `limit` candidates for the given Pinyin run, most
    /// frequent first. Empty vec if nothing matches.
    fn lookup(&self, pinyin: &[&str], limit: usize) -> Vec<String>;

    /// Note that the user committed `surface` for the joined lookup `key`,
    /// for user-history learning. Default no-op — only a learning-enabled
    /// `CedictPinyinDict` records (`--learn-user-words`, off by default).
    fn record_selection(&self, _key: &str, _surface: &str) {}
}

/// A dictionary with nothing in it: what a Pinyin composer has where the
/// `zh-Hans` pack is not installed. The letters are typed, nothing offered.
pub struct NoopPinyinDict;

impl PinyinDict for NoopPinyinDict {
    fn lookup(&self, _: &[&str], _: usize) -> Vec<String> {
        Vec::new()
    }
}

/// A tiny handful of common words, for the tests here.
#[cfg(test)]
pub(crate) struct TinyPinyinDict;

#[cfg(test)]
impl PinyinDict for TinyPinyinDict {
    fn lookup(&self, pinyin: &[&str], limit: usize) -> Vec<String> {
        let key: String = pinyin.join("");
        let hits: &[&str] = match key.as_str() {
            "ni" => &["你", "尼", "泥", "呢"],
            "hao" => &["好", "号", "毫"],
            "nihao" => &["你好"],
            "wo" => &["我", "窝", "卧"],
            "zhongguo" => &["中国"],
            "ren" => &["人", "认", "仁"],
            "shi" => &["是", "时", "事"],
            "ma" => &["吗", "妈", "马"],
            "de" => &["的", "得", "地"],
            _ => return Vec::new(),
        };
        hits.iter().take(limit).map(|&s| s.to_string()).collect()
    }
}

/// Bundled CC-CEDICT-derived dictionary. The binary form is produced
/// by the language-content repository's `build-pinyin` (from a full CC-CEDICT file, or
/// from the curated seed kept there).
///
/// Holds a [`BTreeMap`] from tone-stripped Pinyin (e.g. `"nihao"`) to
/// an ordered candidate list. Exact-match lookup — matches how the
/// [`PinyinComposer`] queries.
pub struct CedictPinyinDict {
    table: BTreeMap<String, Vec<String>>,
    /// Optional user-history learning (`--learn-user-words`): the store plus
    /// the file it persists to. Shared by the Pinyin, Zhuyin and Jyutping
    /// IMEs (all `CedictPinyinDict`); each gets its own per-language file.
    learned: Option<(Mutex<LearnedReadings>, PathBuf)>,
}

impl CedictPinyinDict {
    /// Decode from the form emitted by `build-pinyin`.
    ///
    /// # Errors
    /// Returns [`crate::asset_codec::Error`] if the bytes aren't a
    /// valid encoding
    /// of `BTreeMap<String, Vec<String>>`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, crate::asset_codec::Error> {
        let table: BTreeMap<String, Vec<String>> = crate::asset_codec::decode(bytes)?;
        Ok(Self {
            table,
            learned: None,
        })
    }

    /// Enable user-history learning, loading any prior state from `path`
    /// (best-effort). Off unless the daemon passes a path (gated by
    /// `--learn-user-words`).
    #[must_use]
    pub fn with_learning(mut self, path: PathBuf) -> Self {
        let store = LearnedReadings::load(&path);
        self.learned = Some((Mutex::new(store), path));
        self
    }

    /// Number of distinct Pinyin keys in the bundle.
    #[must_use]
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether the dictionary is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

impl PinyinDict for CedictPinyinDict {
    fn lookup(&self, pinyin: &[&str], limit: usize) -> Vec<String> {
        let key: String = pinyin.join("");
        let mut out: Vec<String> = self
            .table
            .get(&key)
            .map_or_default(|v| v.iter().take(limit).cloned().collect());
        // User-history boost: stably raise previously-chosen surfaces for
        // this reading (unlearned ones keep the dictionary's order).
        if let Some((m, _)) = &self.learned {
            let store = m.lock().expect("learned store poisoned");
            if !store.is_empty() {
                out.sort_by_key(|s| std::cmp::Reverse(store.count(&key, s)));
            }
        }
        out
    }

    fn record_selection(&self, key: &str, surface: &str) {
        if let Some((m, path)) = &self.learned {
            let mut store = m.lock().expect("learned store poisoned");
            store.record(key, surface);
            store.save(path);
        }
    }
}

/// The CC-CEDICT table a runtime install holds (`pinyin/cedict.bin`, the
/// `zh-Hans` pack; see [`crate::data_paths`]). `None` → the caller types
/// through a [`NoopPinyinDict`].
#[must_use]
pub fn load_pinyin() -> Option<CedictPinyinDict> {
    load_pinyin_from_paths(&crate::data_paths::runtime_data_paths("pinyin/cedict.bin"))
}

/// The two tables the `zh-Hans` pack holds beside its dictionary: the
/// syllable inventory, which fuzzy Pinyin keeps its variants to, and the
/// double-Pinyin schemes ([`osk_data::pinyin`]).
#[derive(Debug, Clone)]
pub struct PinyinTables {
    /// Every Mandarin syllable (`pinyin/syllables.txt`).
    pub syllables: Syllables,
    /// The double-Pinyin schemes (`pinyin/double-pinyin.json`).
    pub schemes: Schemes,
}

/// The Pinyin tables a runtime install holds. `None` without them: fuzzy
/// and double Pinyin are then off, whatever their flags say.
#[must_use]
pub fn load_pinyin_tables() -> Option<PinyinTables> {
    let syllables = crate::data_paths::runtime_data_paths("pinyin/syllables.txt");
    let schemes = crate::data_paths::runtime_data_paths("pinyin/double-pinyin.json");
    let (sp, s) = crate::data_paths::read_first(&syllables)?;
    let (dp, d) = crate::data_paths::read_first(&schemes)?;
    let tables = parse_tables(&s, &d)
        .map_err(|e| {
            log::warn!("pinyin: tables {} and {}: {e}", sp.display(), dp.display());
        })
        .ok()?;
    log::info!("pinyin: tables from {} and {}", sp.display(), dp.display());
    Some(tables)
}

/// The Pinyin tables of an install tree at `dir` (no env access).
#[must_use]
pub fn load_pinyin_tables_from(dir: &Path) -> Option<PinyinTables> {
    let s = std::fs::read(dir.join("pinyin/syllables.txt")).ok()?;
    let d = std::fs::read(dir.join("pinyin/double-pinyin.json")).ok()?;
    parse_tables(&s, &d)
        .map_err(|e| log::warn!("pinyin: tables in {}: {e}", dir.display()))
        .ok()
}

fn parse_tables(syllables: &[u8], schemes: &[u8]) -> Result<PinyinTables, String> {
    let text = |b: &[u8]| String::from_utf8(b.to_vec()).map_err(|e| e.to_string());
    Ok(PinyinTables {
        syllables: Syllables::parse(&text(syllables)?).map_err(|e| e.to_string())?,
        schemes: Schemes::parse(&text(schemes)?).map_err(|e| e.to_string())?,
    })
}

/// Path-explicit variant of [`load_pinyin`] (no env access) for tests.
#[must_use]
pub fn load_pinyin_from_paths(paths: &[std::path::PathBuf]) -> Option<CedictPinyinDict> {
    let (path, bytes) = crate::data_paths::read_first(paths)?;
    match CedictPinyinDict::from_bytes(&bytes) {
        Ok(d) => {
            log::info!("pinyin: loaded runtime cedict from {}", path.display());
            Some(d)
        }
        Err(e) => {
            log::warn!(
                "pinyin: runtime cedict {} failed to decode: {e}",
                path.display()
            );
            None
        }
    }
}

/// Pinyin composer. Holds buffered letters + the most recent parse result.
pub struct PinyinComposer<D: PinyinDict = NoopPinyinDict> {
    dict: D,
    buffer: String,
    candidates: Vec<String>,
    /// The syllable inventory and the double-Pinyin schemes, from the
    /// pack. Without them fuzzy and double Pinyin do nothing.
    tables: Option<Arc<PinyinTables>>,
    /// Tolerate the distinctions many speakers do not make
    /// (`--pinyin-fuzzy`). Off by default — see [`super::pinyin_fuzzy`].
    fuzzy: bool,
    /// Two keys per syllable (`--pinyin-double`). `None` = full Pinyin.
    double: Option<Scheme>,
}

impl Default for PinyinComposer<NoopPinyinDict> {
    fn default() -> Self {
        Self::new(NoopPinyinDict)
    }
}

impl<D: PinyinDict> PinyinComposer<D> {
    /// Build with a given dictionary.
    pub fn new(dict: D) -> Self {
        Self {
            dict,
            buffer: String::new(),
            candidates: Vec::new(),
            tables: None,
            fuzzy: false,
            double: None,
        }
    }

    /// The Pinyin tables fuzzy and double Pinyin read ([`load_pinyin_tables`]).
    #[must_use]
    pub fn with_tables(mut self, tables: Option<Arc<PinyinTables>>) -> Self {
        self.tables = tables;
        self
    }

    /// Enable fuzzy Pinyin (`--pinyin-fuzzy`).
    #[must_use]
    pub fn with_fuzzy(mut self, on: bool) -> Self {
        self.fuzzy = on;
        self
    }

    /// Type two keys per syllable in the given scheme (`--pinyin-double`).
    #[must_use]
    pub fn with_double(mut self, scheme: Option<Scheme>) -> Self {
        self.double = scheme;
        self
    }

    /// The buffer as full Pinyin.
    ///
    /// Identical to the raw buffer unless double Pinyin is on, in which
    /// case the typed key pairs are expanded. Everything downstream —
    /// the parse, the lookup, the preedit and the learning key — works
    /// on this rather than on the keystrokes, so double Pinyin is a
    /// front-end and nothing else in the pipeline knows about it.
    fn expanded(&self) -> String {
        match (self.double, &self.tables) {
            (Some(scheme), Some(t)) => t.schemes.table(scheme).expand(&t.syllables, &self.buffer),
            _ => self.buffer.clone(),
        }
    }

    fn reparse(&mut self) {
        self.candidates.clear();
        if self.buffer.is_empty() {
            return;
        }
        let expanded = self.expanded();
        let tokens = parse_syllables(&expanded);
        let slices: Vec<&str> = tokens.iter().map(String::as_str).collect();
        if self.fuzzy
            && let Some(t) = &self.tables
        {
            self.candidates = self.fuzzy_lookup(&t.syllables, &slices, 9);
            return;
        }
        // Whole-buffer lookup: a dictionary word (single-char, or a
        // multi-syllable compound like `nihao` → 你好) plus its homophone
        // alternatives. A whole-run min-words *phrase* lattice was tried and
        // dropped: CC-CEDICT is a bilingual dictionary with no language
        // model, so segmenting a free run picks wrong splits and homophones
        // (`woshixuesheng` → 卧室学生, not 我是学生). The kiosk pattern —
        // typing a word, picking it, repeating — converts reliably; a real
        // phrase lattice would need a Chinese word-bigram model we don't ship.
        self.candidates = self.dict.lookup(&slices, 9);
    }

    /// Look the run up under every fuzzy spelling and interleave the
    /// results, exact spelling first at every rank.
    ///
    /// **Round-robin, not concatenation.** Appending each variant's list
    /// in turn looks right and is useless: the strip holds three slots
    /// and a common syllable like `zong` fills all of them by itself, so
    /// the fuzzy variant never gets in and the feature does nothing at
    /// all. Interleaving by rank means the exact spelling still takes
    /// slot 1 — a user who spells correctly is not displaced — while the
    /// merged reading gets slot 2, which is the whole point.
    ///
    /// One lookup per variant, and [`super::pinyin_fuzzy::run_variants`]
    /// caps how many there are. An unambiguous syllable has exactly one,
    /// so it costs what fuzzy-off costs.
    fn fuzzy_lookup(&self, syllables: &Syllables, slices: &[&str], limit: usize) -> Vec<String> {
        let per_variant: Vec<Vec<String>> = super::pinyin_fuzzy::run_variants(slices, syllables)
            .iter()
            .map(|run| {
                let refs: Vec<&str> = run.iter().map(String::as_str).collect();
                self.dict.lookup(&refs, limit)
            })
            .collect();

        let mut out: Vec<String> = Vec::with_capacity(limit);
        for rank in 0..limit {
            for list in &per_variant {
                if let Some(cand) = list.get(rank)
                    && !out.contains(cand)
                {
                    out.push(cand.clone());
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
        }
        out
    }

    /// Return the candidate bar (for UI).
    #[must_use]
    pub fn candidates(&self) -> &[String] {
        &self.candidates
    }

    /// Record the committed `surface` against the current buffer's lookup
    /// key (the joined syllables), for user-history learning. No-op unless
    /// learning is on; call before the buffer is cleared.
    fn learn_pick(&self, surface: &str) {
        if self.buffer.is_empty() {
            return;
        }
        let key: String = parse_syllables(&self.expanded()).concat();
        self.dict.record_selection(&key, surface);
    }
}

impl<D: PinyinDict + 'static> Ime for PinyinComposer<D> {
    fn start(&mut self) {
        self.buffer.clear();
        self.candidates.clear();
    }

    fn feed_key(&mut self, ev: &KeyEvent) -> ImeResponse {
        let Some(c) = ev.text.chars().next() else {
            return ImeResponse::none();
        };
        if ev.text == "\u{0008}" {
            self.buffer.pop();
            self.reparse();
        } else if c.is_ascii_alphabetic() {
            self.buffer.push(c.to_ascii_lowercase());
            self.reparse();
        } else if c == ' ' || c == '\n' {
            // Commit top candidate; if none, commit the raw buffer as Latin.
            let out = if let Some(top) = self.candidates.first().cloned() {
                self.learn_pick(&top);
                top
            } else {
                // No candidate: fall back to the Latin text. Under double
                // Pinyin that must be the expanded syllables, not the key
                // pairs — committing `nihc` where the user meant `nihao`
                // would be gibberish.
                self.expanded()
            };
            self.buffer.clear();
            self.candidates.clear();
            return ImeResponse {
                commit: Some(out),
                preedit: None,
                candidates: Vec::new(),
                grab_keys: false,
            };
        } else if let Some(d) = c.to_digit(10) {
            if (1..=9).contains(&d) && !self.candidates.is_empty() {
                let idx = (d - 1) as usize;
                if let Some(pick) = self.candidates.get(idx).cloned() {
                    self.learn_pick(&pick);
                    self.buffer.clear();
                    self.candidates.clear();
                    return ImeResponse::commit(pick);
                }
            }
        } else {
            // Punctuation — commit buffer (best candidate), pass char.
            let commit = if let Some(best) = self.candidates.first().cloned() {
                self.learn_pick(&best);
                self.buffer.clear();
                self.candidates.clear();
                let mut s = best;
                s.push(c);
                s
            } else {
                let mut s = self.expanded();
                self.buffer.clear();
                s.push(c);
                self.candidates.clear();
                s
            };
            return ImeResponse::commit(commit);
        }

        // The preedit shows full Pinyin even when the user is typing
        // double Pinyin: it is what they are composing, and the key pairs
        // on their own are unreadable.
        let preedit = self.expanded();
        ImeResponse {
            preedit: if preedit.is_empty() {
                None
            } else {
                Some((preedit.clone(), preedit.len(), preedit.len()))
            },
            commit: None,
            candidates: self.candidates.clone(),
            grab_keys: true,
        }
    }

    fn feed_candidate(&mut self, idx: usize) -> ImeResponse {
        let Some(pick) = self.candidates.get(idx).cloned() else {
            return ImeResponse::none();
        };
        self.learn_pick(&pick);
        self.buffer.clear();
        self.candidates.clear();
        ImeResponse::commit(pick)
    }

    fn cancel(&mut self) -> ImeResponse {
        self.buffer.clear();
        self.candidates.clear();
        ImeResponse::none()
    }

    fn finish(&mut self) -> ImeResponse {
        if self.buffer.is_empty() {
            return ImeResponse::none();
        }
        let out = if let Some(top) = self.candidates.first().cloned() {
            self.learn_pick(&top);
            top
        } else {
            self.expanded()
        };
        self.buffer.clear();
        self.candidates.clear();
        ImeResponse::commit(out)
    }

    fn is_composing(&self) -> bool {
        !self.buffer.is_empty()
    }
}

/* --- syllables: Pinyin's structure is osk-data's ---------------------- */

pub use osk_data::pinyin::{FINALS, INITIALS, parse_syllables, split_initial_final};

#[cfg(test)]
mod tests {
    use super::*;

    fn key(s: &str) -> KeyEvent {
        KeyEvent {
            text: s.to_string(),
            shift: false,
            time_ms: 0,
        }
    }
    /// A synthetic dict with private fields (in-module test access).
    fn synth(pairs: &[(&str, &[&str])]) -> CedictPinyinDict {
        let mut table = BTreeMap::new();
        for (k, v) in pairs {
            table.insert(
                (*k).to_string(),
                v.iter().map(|s| (*s).to_string()).collect(),
            );
        }
        CedictPinyinDict {
            table,
            learned: None,
        }
    }
    /// `shi` has three candidates so learning has something to reorder.
    fn synth_shi() -> CedictPinyinDict {
        synth(&[("shi", &["是", "时", "事"])])
    }

    #[test]
    fn learning_boosts_and_persists_the_chosen_surface() {
        let tmp =
            std::env::temp_dir().join(format!("ki-osk-pinyin-learn-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let d = synth_shi().with_learning(tmp.clone());
        assert_eq!(
            d.lookup(&["shi"], 9).first().map(String::as_str),
            Some("是")
        );
        d.record_selection("shi", "事");
        d.record_selection("shi", "事");
        assert_eq!(
            d.lookup(&["shi"], 9).first().map(String::as_str),
            Some("事")
        );
        // Persisted: a fresh dict loading the same file remembers it.
        let d2 = synth_shi().with_learning(tmp.clone());
        assert_eq!(
            d2.lookup(&["shi"], 9).first().map(String::as_str),
            Some("事")
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn composer_records_on_candidate_pick() {
        let tmp = std::env::temp_dir().join(format!(
            "ki-osk-pinyin-composer-learn-{}.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let mut c = PinyinComposer::new(synth_shi().with_learning(tmp.clone()));
        c.start();
        for ch in "shi".chars() {
            c.feed_key(&key(&ch.to_string()));
        }
        // Pick 事 (index 2) — the composer must record it.
        assert_eq!(c.feed_candidate(2).commit.as_deref(), Some("事"));
        // A fresh composer on the same store boosts 事 to the top.
        let mut c2 = PinyinComposer::new(synth_shi().with_learning(tmp.clone()));
        c2.start();
        for ch in "shi".chars() {
            c2.feed_key(&key(&ch.to_string()));
        }
        assert_eq!(c2.candidates().first().map(String::as_str), Some("事"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn parses_nihao() {
        assert_eq!(parse_syllables("nihao"), vec!["ni", "hao"]);
    }
    #[test]
    fn parses_zhongguo() {
        assert_eq!(parse_syllables("zhongguo"), vec!["zhong", "guo"]);
    }
    #[test]
    fn parses_shi() {
        assert_eq!(parse_syllables("shi"), vec!["shi"]);
    }
    #[test]
    fn empty_initial() {
        assert_eq!(parse_syllables("an"), vec!["an"]);
    }
    #[test]
    fn composer_emits_candidates() {
        let mut c = PinyinComposer::new(TinyPinyinDict);
        c.feed_key(&KeyEvent {
            text: "n".into(),
            shift: false,
            time_ms: 0,
        });
        c.feed_key(&KeyEvent {
            text: "i".into(),
            shift: false,
            time_ms: 0,
        });
        c.feed_key(&KeyEvent {
            text: "h".into(),
            shift: false,
            time_ms: 0,
        });
        c.feed_key(&KeyEvent {
            text: "a".into(),
            shift: false,
            time_ms: 0,
        });
        c.feed_key(&KeyEvent {
            text: "o".into(),
            shift: false,
            time_ms: 0,
        });
        assert!(c.candidates().contains(&"你好".to_string()));
    }
    #[test]
    fn digit_selects_candidate() {
        let mut c = PinyinComposer::new(TinyPinyinDict);
        for ch in "ni".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        let r = c.feed_key(&KeyEvent {
            text: "2".into(),
            shift: false,
            time_ms: 0,
        });
        assert_eq!(r.commit.unwrap(), "尼");
    }
    #[test]
    fn space_commits_top() {
        let mut c = PinyinComposer::new(TinyPinyinDict);
        for ch in "hao".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        let r = c.feed_key(&KeyEvent {
            text: " ".into(),
            shift: false,
            time_ms: 0,
        });
        assert_eq!(r.commit.unwrap(), "好");
    }

    #[test]
    fn runtime_cedict_loads_from_disk() {
        let asset = crate::data_paths::checkout_data_dir().join("pinyin/cedict.bin");
        let d = load_pinyin_from_paths(&[asset]).expect("runtime cedict loads");
        assert!(
            !d.lookup(&["ni", "hao"], 3).is_empty(),
            "runtime cedict must cover nihao"
        );
    }

    /* --- fuzzy + double Pinyin ------------------------------------------ */

    fn real_dict() -> CedictPinyinDict {
        let asset = crate::data_paths::checkout_data_dir().join("pinyin/cedict.bin");
        load_pinyin_from_paths(&[asset]).expect("the zh-Hans pack's cedict loads")
    }

    fn tables() -> Arc<PinyinTables> {
        let t = load_pinyin_tables_from(&crate::data_paths::checkout_data_dir());
        Arc::new(t.expect("the zh-Hans pack's Pinyin tables load"))
    }

    fn type_into<D: PinyinDict + 'static>(c: &mut PinyinComposer<D>, s: &str) {
        for ch in s.chars() {
            c.feed_key(&key(&ch.to_string()));
        }
    }

    /// `ei` and `ue` are finals of their own ([`FINALS`]). The joined
    /// lookup key is the same either way, so assert the split itself, not
    /// the join.
    #[test]
    fn ei_and_ue_are_single_finals() {
        assert_eq!(parse_syllables("beijing"), vec!["bei", "jing"]);
        assert_eq!(parse_syllables("xue"), vec!["xue"]);
        assert_eq!(parse_syllables("jueding"), vec!["jue", "ding"]);
        assert_eq!(parse_syllables("meiguo"), vec!["mei", "guo"]);
    }

    /// The point of fuzzy Pinyin: a speaker who does not distinguish
    /// `z` from `zh` types `zong` and still reaches 中.
    #[test]
    fn fuzzy_reaches_the_retroflex_spelling() {
        let mut off = PinyinComposer::new(real_dict());
        type_into(&mut off, "zong");
        assert!(
            !off.candidates().iter().any(|c| c == "中"),
            "fuzzy is off by default and must not reach 中: {:?}",
            off.candidates()
        );

        let mut on = PinyinComposer::new(real_dict())
            .with_tables(Some(tables()))
            .with_fuzzy(true);
        type_into(&mut on, "zong");
        assert!(
            on.candidates().iter().any(|c| c == "中"),
            "fuzzy must reach 中 from `zong`: {:?}",
            on.candidates()
        );
    }

    /// ...and the exact spelling still wins the top slot, so a user who
    /// does distinguish them is not pushed down the bar.
    #[test]
    fn fuzzy_does_not_displace_the_exact_spelling() {
        let mut exact = PinyinComposer::new(real_dict());
        type_into(&mut exact, "zhong");
        let want = exact.candidates().first().cloned().expect("has candidates");

        let mut on = PinyinComposer::new(real_dict())
            .with_tables(Some(tables()))
            .with_fuzzy(true);
        type_into(&mut on, "zhong");
        assert_eq!(
            on.candidates().first(),
            Some(&want),
            "fuzzy changed the top candidate for a correctly spelled syllable"
        );
    }

    /// Double Pinyin must be a pure front-end: the two-key spelling has
    /// to land on exactly what the full spelling lands on.
    #[test]
    fn double_pinyin_matches_full_pinyin_candidates() {
        for (scheme, keys) in [
            (Scheme::Xiaohe, "vsgo"),
            (Scheme::Microsoft, "vsgo"),
            (Scheme::Ziranma, "vsgo"),
        ] {
            let mut full = PinyinComposer::new(real_dict());
            type_into(&mut full, "zhongguo");

            let mut dbl = PinyinComposer::new(real_dict())
                .with_tables(Some(tables()))
                .with_double(Some(scheme));
            type_into(&mut dbl, keys);

            assert_eq!(
                dbl.candidates(),
                full.candidates(),
                "{}: `{keys}` and `zhongguo` disagree",
                scheme.name()
            );
            assert!(
                dbl.candidates().iter().any(|c| c == "中国"),
                "{}: no 中国 in {:?}",
                scheme.name(),
                dbl.candidates()
            );
        }
    }

    /// The preedit shows what is being composed, not the keystrokes —
    /// `vsgo` on its own is unreadable.
    #[test]
    fn double_pinyin_preedit_is_full_pinyin() {
        let mut c = PinyinComposer::new(real_dict())
            .with_tables(Some(tables()))
            .with_double(Some(Scheme::Xiaohe));
        let mut last = None;
        for ch in "vsgo".chars() {
            last = c.feed_key(&key(&ch.to_string())).preedit;
        }
        assert_eq!(last.map(|(t, _, _)| t), Some("zhongguo".to_string()));
    }

    /// A commit with no dictionary hit falls back to Latin text. Under
    /// double Pinyin that must be the Pinyin, not the key pairs.
    #[test]
    fn double_pinyin_falls_back_to_pinyin_not_keystrokes() {
        let mut c = PinyinComposer::new(synth(&[]))
            .with_tables(Some(tables()))
            .with_double(Some(Scheme::Xiaohe));
        type_into(&mut c, "vsgo");
        let out = c.feed_key(&key(" ")).commit;
        assert_eq!(out, Some("zhongguo".to_string()));
    }

    /// The two features compose: double Pinyin expands first, then fuzzy
    /// widens the expansion.
    #[test]
    fn double_pinyin_and_fuzzy_compose() {
        // `zs` is Xiaohe for `zong`; with fuzzy on it must still reach 中.
        let mut c = PinyinComposer::new(real_dict())
            .with_tables(Some(tables()))
            .with_double(Some(Scheme::Xiaohe))
            .with_fuzzy(true);
        type_into(&mut c, "zs");
        assert!(
            c.candidates().iter().any(|cand| cand == "中"),
            "candidates: {:?}",
            c.candidates()
        );
    }

    /// Without its tables a composer types plain Pinyin, whatever its
    /// flags: the double-Pinyin keys are the letters typed.
    #[test]
    fn without_the_tables_double_pinyin_is_plain_pinyin() {
        let mut c = PinyinComposer::new(real_dict()).with_double(Some(Scheme::Xiaohe));
        type_into(&mut c, "nihao");
        assert!(
            c.candidates().iter().any(|x| x == "你好"),
            "{:?}",
            c.candidates()
        );
    }

    #[test]
    fn the_packs_cedict_covers_nihao() {
        let d = real_dict();
        assert!(!d.is_empty());
        let cands = d.lookup(&["ni", "hao"], 9);
        assert!(cands.iter().any(|c| c == "你好"), "cands: {cands:?}");
    }

    #[test]
    fn composer_with_cedict_emits_greetings() {
        let d = real_dict();
        let mut c = PinyinComposer::new(d);
        for ch in "nihao".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        assert!(c.candidates().iter().any(|c| c == "你好"));
    }
}
