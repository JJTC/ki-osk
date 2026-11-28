//! Transliteration: the Latin letters typed for a language written in
//! another script become that script, a word at a time: `namaste` is
//! नमस्ते, `kalimera` καλημέρα.
//!
//! How each letter may be written is the language's table
//! (`translit/<lang>.txt`, read by [`osk_data::translit`]); which of the
//! readings is meant, its lexicon (`predict/<lang>.fst`) says. The strip
//! shows the likeliest reading, the next likeliest or a word the letters
//! typed begin (`namas`: नमस्ते), then the letters as typed, for a word to
//! stay in Latin; Space takes the first and a space, a pick from the
//! strip takes it and a space, and any other key the composer does not
//! read (a digit, punctuation) the first, then itself. A script written
//! with no space between its words (the table says `unspaced`: Nuosu's
//! Yi) has Space and a pick take the word alone, and Space with nothing
//! composing type a space; Nuosu's words are its syllables, and from a
//! syllable's first letter the strip offers the syllables its letters
//! begin (`n`: ꆈ, ꆀ…), the likeliest after the one before first, and what
//! Space takes of several syllables typed at once (`nuosu`, ꆈꌠ) is
//! remembered syllable by syllable, the next offered after its last.
//! Without a lexicon the table's cheapest
//! reading is the word. With a store, a pick comes first the next time
//! the same letters are typed. With the language's
//! n-grams, the readings are ranked after the word the composer wrote
//! last (`osk_data::translit::CONTEXT_WEIGHT`): `hai` is है after वह and
//! हैं after वे. A sentence's end, Enter, and the composer starting again
//! forget it. Where the pack has them beside the table, the English words
//! the language writes in its script (`translit/<lang>.english.txt`) are
//! read too, as people type them, as English spells them: `college` is
//! कॉलेज, and from three letters the strip offers the words of the English
//! words they begin.
//!
//! With the lexicon and the n-grams, once a word is done with a space
//! (Space, or a pick), the strip offers the words likeliest next after the
//! last two written, before a key, as a keyboard without a composer offers
//! them: after मैं, भी and हूँ. A pick types it and a space, and offers
//! again; after a sentence's end and the space after it, the words that
//! start sentences. Nothing is offered glued on (after a comma with no
//! space yet), nor once the text changed behind the composer (Backspace
//! with nothing composed, [`Ime::lose_context`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use osk_data::translit::{Lexicon, Scheme, UNKNOWN_BELOW_RAREST, log_prob_after};

use super::written::Written;
use super::{Ime, ImeResponse, KeyEvent, LearnedReadings};
use crate::prediction::{Dictionary, NgramModel};

/// How many readings the strip shows before the letters as typed.
const READINGS: usize = 2;

/// How many readings are offered in all, for a candidate list longer than
/// the strip, as an input method on a physical keyboard shows.
const OFFERED: usize = 6;

/// How many next words are offered before a key: the strip's three.
const NEXT_WORDS: usize = 3;

/// The likelihood a lexicon without a rarest word is given for it.
const FLOOR: f32 = -15.0;

/// What ends a sentence, and with it what the next word follows: Vai's
/// full stop and question mark too (꘎ ꘏, on its keys' long presses).
const SENTENCE_ENDS: [char; 10] = ['.', '!', '?', '\n', '।', '॥', '۔', '؟', '꘎', '꘏'];

/// A language's lexicon, as a table's readings are checked against it,
/// and its n-grams with the word written before, when known.
struct Words<'a> {
    dict: &'a dyn Dictionary,
    after: Option<(&'a NgramModel, &'a str)>,
}

impl Lexicon for Words<'_> {
    fn has_prefix(&self, prefix: &str) -> bool {
        self.dict.has_prefix(prefix)
    }

    fn log_prob(&self, word: &str) -> Option<f32> {
        self.dict.unigram(word)
    }

    fn unknown_log_prob(&self) -> f32 {
        self.dict.floor_log_prob().unwrap_or(FLOOR) - UNKNOWN_BELOW_RAREST
    }

    fn context_log_prob(&self, word: &str) -> Option<f32> {
        let (model, before) = self.after?;
        let alone = self.dict.unigram(word)?;
        let before_alone = self.dict.unigram(before)?;
        Some(log_prob_after(model, before, word, before_alone, alone))
    }

    fn completions(&self, prefix: &str, limit: usize) -> Vec<(String, f32)> {
        // The prefix itself, when a word, is among the dictionary's.
        self.dict
            .prefix(prefix, limit + 1)
            .into_iter()
            .filter(|e| e.word.len() > prefix.len())
            .take(limit)
            .map(|e| (e.word, e.log_prob))
            .collect()
    }
}

/// Latin letters to a script, word by word ([module docs](self)).
pub struct TranslitComposer {
    scheme: Arc<Scheme>,
    lexicon: Option<Box<dyn Dictionary>>,
    /// The picks, and where they are kept.
    learned: Option<(LearnedReadings, PathBuf)>,
    /// The letters typed.
    buffer: String,
    /// What the strip offers: the readings, the letters as typed third;
    /// with nothing composed, the next words.
    candidates: Vec<String>,
    /// The words written last and the language's n-grams: the readings are
    /// ranked after them, and the next word offered before a key.
    written: Written,
}

impl TranslitComposer {
    /// A composer reading by `scheme`, choosing among its readings with
    /// `lexicon` when there is one.
    #[must_use]
    pub fn new(scheme: Arc<Scheme>, lexicon: Option<Box<dyn Dictionary>>) -> Self {
        Self {
            scheme,
            lexicon,
            learned: None,
            buffer: String::new(),
            candidates: Vec::new(),
            written: Written::default(),
        }
    }

    /// Rank the readings after the word written before them, by the
    /// language's n-grams (`predict/<lang>.ngram.bin`).
    #[must_use]
    pub fn with_ngrams(mut self, ngrams: Arc<NgramModel>) -> Self {
        self.written.set_ngrams(ngrams);
        self
    }

    /// The word just written, and what followed it: the next word follows
    /// it, or the sentence's start where that ended the sentence. Of a
    /// script written without spaces, the words of the lexicon it is made
    /// of, one by one, where it is made of them: Space takes ꆈꌠ, typed
    /// `nuosu`, and the next syllable follows ꌠ.
    fn remember(&mut self, word: &str, tail: &str) {
        let words = match &self.lexicon {
            Some(dict) if self.scheme.unspaced() => known_words(word, dict.as_ref()),
            _ => None,
        };
        let words = words
            .filter(|w| !w.is_empty())
            .unwrap_or_else(|| vec![word]);
        if let Some((last, before)) = words.split_last() {
            for w in before {
                self.written.wrote(w, "", &SENTENCE_ENDS);
            }
            self.written.wrote(last, tail, &SENTENCE_ENDS);
        }
    }

    /// With nothing composed: the next words the strip offers, after the
    /// words written, where there is a lexicon.
    fn offer_next(&mut self) {
        self.candidates = self
            .lexicon
            .as_deref()
            .map_or_default(|dict| self.written.offers(dict, NEXT_WORDS));
    }

    /// `text` committed, the word done: the strip offers the next words.
    fn committed(&mut self, text: String) -> ImeResponse {
        self.offer_next();
        ImeResponse {
            commit: Some(text),
            candidates: self.candidates.clone(),
            ..ImeResponse::default()
        }
    }

    /// Keep the words picked from the strip in `path`, and offer them first
    /// the next time their letters are typed.
    #[must_use]
    pub fn with_learning(mut self, path: PathBuf) -> Self {
        self.learned = Some((LearnedReadings::load(&path), path));
        self
    }

    /// What the strip offers now: with nothing composed, the next words.
    #[must_use]
    pub fn candidates(&self) -> &[String] {
        &self.candidates
    }

    /// The words before the caret, most recent last, `<s>` first at a
    /// sentence's start, which the n-grams rank the readings after and
    /// offer the next word from: what the composer remembers of its own
    /// commits, said by one that knows the text (eval-predict, the
    /// sentence's words). With nothing composed, the strip offers the next
    /// words at once.
    pub fn set_context(&mut self, words: &[&str]) {
        self.written.set(words);
        if self.buffer.is_empty() {
            self.offer_next();
        }
    }

    fn refresh(&mut self) {
        self.candidates.clear();
        if self.buffer.is_empty() {
            return;
        }
        let mut offered: Vec<String> = match &self.lexicon {
            Some(d) => self
                .scheme
                .candidates(
                    &self.buffer,
                    &Words {
                        dict: d.as_ref(),
                        after: self.written.ngrams().zip(self.written.before()),
                    },
                    OFFERED,
                )
                .into_iter()
                .map(|c| c.text)
                .collect(),
            None => vec![self.scheme.literal(&self.buffer)],
        };
        offered.retain(|r| *r != self.buffer);
        offered.insert(READINGS.min(offered.len()), self.buffer.clone());
        if let Some((learned, _)) = &self.learned {
            let key = self.buffer.to_lowercase();
            // Stable: what was never picked keeps its order.
            offered.sort_by_key(|r| std::cmp::Reverse(learned.count(&key, r)));
        }
        self.candidates = offered;
    }

    fn learn(&mut self, pick: &str) {
        if let Some((learned, path)) = &mut self.learned {
            learned.record(&self.buffer.to_lowercase(), pick);
            learned.save(path);
        }
    }

    /// The word so far as the preedit, the strip's offers beside it.
    fn composing(&self) -> ImeResponse {
        let Some(top) = self.candidates.first() else {
            return ImeResponse::none();
        };
        ImeResponse {
            preedit: Some((top.clone(), top.len(), top.len())),
            commit: None,
            candidates: self.candidates.clone(),
            grab_keys: true,
        }
    }

    /// What follows a word Space or a pick from the strip ends: a space,
    /// unless the script writes none between its words.
    fn word_space(&self) -> &'static str {
        if self.scheme.unspaced() { "" } else { " " }
    }

    /// The first reading, then `tail`; the word is done.
    fn commit_with(&mut self, tail: &str) -> ImeResponse {
        let word = self.candidates.first().cloned().unwrap_or_default();
        self.buffer.clear();
        self.candidates.clear();
        self.remember(&word, tail);
        self.committed(format!("{word}{tail}"))
    }

    /// `done`, the composer forgetting what it wrote: nothing offered next.
    fn forgetting(&mut self, mut done: ImeResponse) -> ImeResponse {
        self.written.forget();
        self.candidates.clear();
        done.candidates.clear();
        done
    }
}

impl Ime for TranslitComposer {
    fn start(&mut self) {
        self.buffer.clear();
        self.candidates.clear();
        self.written.forget();
    }

    fn feed_key(&mut self, ev: &KeyEvent) -> ImeResponse {
        let mut chars = ev.text.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            // A key that types several characters types them after the
            // word.
            return self.commit_with(&ev.text);
        };
        match c {
            '\u{8}' => {
                self.buffer.pop();
                self.refresh();
                if self.buffer.is_empty() {
                    // The word gone: the next words again.
                    self.offer_next();
                    return ImeResponse {
                        candidates: self.candidates.clone(),
                        ..ImeResponse::default()
                    };
                }
                self.composing()
            }
            // With nothing composing, Space is a space, words spaced or
            // not.
            ' ' if self.buffer.is_empty() => {
                self.remember("", " ");
                self.committed(" ".to_string())
            }
            ' ' => self.commit_with(self.word_space()),
            // Enter takes the word, as it does in the other composers; a
            // second Enter is the field's.
            '\n' => {
                let done = self.commit_with("");
                self.forgetting(done)
            }
            c if self.scheme.reads(c) || c.is_ascii_alphabetic() => {
                self.buffer.push(c);
                self.refresh();
                self.composing()
            }
            _ => self.commit_with(&ev.text),
        }
    }

    fn feed_candidate(&mut self, idx: usize) -> ImeResponse {
        let Some(pick) = self.candidates.get(idx).cloned() else {
            return ImeResponse::none();
        };
        // A reading is learned for its letters; a word offered next was
        // typed with none.
        if !self.buffer.is_empty() {
            self.learn(&pick);
        }
        self.buffer.clear();
        self.candidates.clear();
        let space = self.word_space();
        self.remember(&pick, space);
        self.committed(format!("{pick}{space}"))
    }

    fn cancel(&mut self) -> ImeResponse {
        self.buffer.clear();
        self.forgetting(ImeResponse::none())
    }

    fn finish(&mut self) -> ImeResponse {
        let done = if self.buffer.is_empty() {
            ImeResponse::none()
        } else {
            self.commit_with("")
        };
        self.forgetting(done)
    }

    fn is_composing(&self) -> bool {
        !self.buffer.is_empty()
    }

    fn offers_next(&self) -> bool {
        self.lexicon.is_some() && self.written.ngrams().is_some()
    }

    fn lose_context(&mut self) {
        self.written.forget();
        if self.buffer.is_empty() {
            self.candidates.clear();
        }
    }
}

/// `text` as the words of `dict` it is made of, the longest first from its
/// start; `None` where some part of it is no word of `dict`.
fn known_words<'a>(text: &'a str, dict: &dyn Dictionary) -> Option<Vec<&'a str>> {
    let mut words = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest
            .char_indices()
            .map(|(at, c)| at + c.len_utf8())
            .filter(|&end| dict.unigram(&rest[..end]).is_some())
            .last()?;
        words.push(&rest[..end]);
        rest = &rest[end..];
    }
    Some(words)
}

/// The transliteration table of `lang` (`translit/<lang>.txt`), from the
/// first data directory that has it; `None`, logged, where none does or it
/// does not parse.
#[must_use]
pub fn load_translit(lang: &str) -> Option<Scheme> {
    load_with(lang, &crate::data_paths::runtime_data_paths)
}

/// [`load_translit`] from an install tree at `dir` (no env access).
#[must_use]
pub fn load_translit_from(dir: &Path, lang: &str) -> Option<Scheme> {
    load_with(lang, &|rel| vec![dir.join(rel)])
}

fn load_with(lang: &str, paths: &dyn Fn(&str) -> Vec<PathBuf>) -> Option<Scheme> {
    let rel = format!("translit/{lang}.txt");
    let Some((path, bytes)) = crate::data_paths::read_first(&paths(&rel)) else {
        log::warn!("no transliteration table for {lang} ({rel})");
        return None;
    };
    let parsed = String::from_utf8(bytes)
        .map_err(|e| e.to_string())
        .and_then(|t| Scheme::parse(&t).map_err(|e| e.to_string()));
    let scheme = parsed
        .map_err(|e| log::warn!("{}: {e}", path.display()))
        .ok()?;
    Some(with_english(
        scheme,
        &path.with_file_name(format!("{lang}.english.txt")),
    ))
}

/// `scheme`, reading the English words its language writes in its script
/// where the pack has them beside the table (`translit/<lang>.english.txt`,
/// [`Scheme::with_english`]); as it is where it has none, or, logged, where
/// they do not read.
fn with_english(scheme: Scheme, path: &Path) -> Scheme {
    let Ok(bytes) = std::fs::read(path) else {
        return scheme;
    };
    let read = String::from_utf8(bytes)
        .map_err(|e| e.to_string())
        .and_then(|t| scheme.clone().with_english(&t).map_err(|e| e.to_string()));
    read.unwrap_or_else(|e| {
        log::warn!("{}: {e}", path.display());
        scheme
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::MemoryDictionary;

    const TABLE: &str = "
        script abugida
        virama ्
        schwa 1.2
        final-virama 4
        [consonants]
        k   क
        m   म
        n   न
        s   स
        t   त  ट:0.6
        h   ह
        y   य
        [vowels]
        a   अ/-  आ/ा:1.2
        a$  आ/ा  अ/-:1.5
        e   ए/े
        ai  ऐ/ै
        i   इ/ि  ई/ी:1
        [other]
        n$  ं:0.8
    ";

    fn key(s: &str) -> KeyEvent {
        KeyEvent {
            text: s.to_string(),
            shift: false,
            time_ms: 0,
        }
    }

    fn composer(words: &[(&str, f32)]) -> TranslitComposer {
        let scheme = Arc::new(Scheme::parse(TABLE).expect("table"));
        let lexicon = (!words.is_empty()).then(|| {
            let mut d = MemoryDictionary::new();
            for (w, lp) in words {
                d.insert(*w, *lp);
            }
            Box::new(d) as Box<dyn Dictionary>
        });
        TranslitComposer::new(scheme, lexicon)
    }

    fn type_in(c: &mut TranslitComposer, s: &str) -> ImeResponse {
        let mut last = ImeResponse::none();
        for ch in s.chars() {
            last = c.feed_key(&key(&ch.to_string()));
        }
        last
    }

    #[test]
    fn the_preedit_is_the_likeliest_reading_and_space_takes_it() {
        let mut c = composer(&[("नमस्ते", -3.0), ("मैं", -2.0)]);
        let r = type_in(&mut c, "namaste");
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("नमस्ते"));
        assert_eq!(c.feed_key(&key(" ")).commit.as_deref(), Some("नमस्ते "));
        assert!(!c.is_composing());
        type_in(&mut c, "main");
        assert_eq!(c.candidates().first().map(String::as_str), Some("मैं"));
    }

    #[test]
    fn the_strip_offers_two_readings_then_the_letters_as_typed() {
        // Both त and ट read as words; the letters typed come third.
        let mut c = composer(&[("तम", -4.0), ("टम", -5.0)]);
        type_in(&mut c, "tam");
        assert_eq!(c.candidates()[..3], ["तम", "टम", "tam"]);
        // A pick takes the word and a space.
        assert_eq!(c.feed_candidate(2).commit.as_deref(), Some("tam "));
    }

    #[test]
    fn the_strip_offers_a_word_the_letters_begin() {
        let mut c = composer(&[("नमस्ते", -3.0)]);
        type_in(&mut c, "namas");
        assert_eq!(c.candidates()[..3], ["नमस", "नमस्ते", "namas"]);
        // Space takes the reading of the letters typed; the strip the word.
        assert_eq!(c.feed_candidate(1).commit.as_deref(), Some("नमस्ते "));
    }

    #[test]
    fn a_script_written_unspaced_ends_a_word_with_no_space() {
        // Nuosu's Yi: a syllable each, typed as its pinyin.
        let scheme = Scheme::parse(
            "script alphabet\nunspaced\n[consonants]\nbi  ꀘ\nbit  ꀖ\nta  ꄣ\n[vowels]\na  ꀊ:0.1\n",
        )
        .expect("table");
        let mut c = TranslitComposer::new(Arc::new(scheme), None);
        type_in(&mut c, "bita");
        assert_eq!(c.candidates(), ["ꀘꄣ", "bita"]);
        assert_eq!(c.feed_key(&key(" ")).commit.as_deref(), Some("ꀘꄣ"));
        // Space with nothing composing is a space.
        assert_eq!(c.feed_key(&key(" ")).commit.as_deref(), Some(" "));
        type_in(&mut c, "bit");
        assert_eq!(c.feed_candidate(0).commit.as_deref(), Some("ꀖ"));
        // Spaced scripts keep theirs.
        let mut spaced = composer(&[]);
        type_in(&mut spaced, "kya");
        assert_eq!(spaced.feed_key(&key(" ")).commit.as_deref(), Some("क्या "));
    }

    #[test]
    fn nuosu_s_syllables_are_offered_from_a_letter_and_remembered_one_by_one() {
        let scheme = Scheme::parse(
            "script alphabet\nunspaced\n[consonants]\nnuo  ꆈ\nnuox  ꆇ\nnip  ꆀ\nsu  ꌠ\nhxop  ꉙ\n\
             [vowels]\na  ꀊ:0.1\n",
        )
        .expect("table");
        let mut d = MemoryDictionary::new();
        for (w, lp) in [
            ("ꆈ", -2.0),
            ("ꆇ", -4.0),
            ("ꆀ", -3.0),
            ("ꌠ", -2.0),
            ("ꉙ", -3.0),
            ("ꀊ", -3.0),
        ] {
            d.insert(w, lp);
        }
        let mut m = NgramModel::empty();
        m.add_bigram("ꌠ", "ꉙ", -0.1);
        m.add_bigram("ꆈꌠ", "ꀊ", -0.1);
        let mut c =
            TranslitComposer::new(Arc::new(scheme), Some(Box::new(d))).with_ngrams(Arc::new(m));
        c.start();
        // n begins ꆈ, ꆀ and ꆇ, the likeliest first; the letter as typed
        // after two.
        type_in(&mut c, "n");
        assert_eq!(c.candidates()[..3], ["ꆈ", "ꆀ", "n"]);
        c.cancel();
        // Two syllables typed at once, then Space: the next follows ꌠ,
        // the last of them, not the two as one word.
        type_in(&mut c, "nuosu");
        assert_eq!(c.feed_key(&key(" ")).commit.as_deref(), Some("ꆈꌠ"));
        assert_eq!(c.candidates().first().map(String::as_str), Some("ꉙ"));
    }

    #[test]
    fn without_a_lexicon_the_cheapest_reading_is_the_word() {
        let mut c = composer(&[]);
        type_in(&mut c, "kya");
        assert_eq!(c.candidates(), ["क्या", "kya"]);
        // Punctuation takes the word, then itself.
        assert_eq!(c.feed_key(&key("?")).commit.as_deref(), Some("क्या?"));
    }

    #[test]
    fn backspace_takes_back_a_letter_and_the_last_ends_the_word() {
        let mut c = composer(&[]);
        type_in(&mut c, "ka");
        let r = c.feed_key(&key("\u{8}"));
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("क"));
        let r = c.feed_key(&key("\u{8}"));
        assert!(r.preedit.is_none() && r.commit.is_none());
        assert!(!c.is_composing());
    }

    #[test]
    fn a_pick_comes_first_next_time() {
        let path =
            std::env::temp_dir().join(format!("ki-osk-translit-learn-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let words = [("तम", -4.0), ("टम", -5.0)];
        let mut c = composer(&words).with_learning(path.clone());
        type_in(&mut c, "tam");
        assert_eq!(c.feed_candidate(1).commit.as_deref(), Some("टम "));
        let mut again = composer(&words).with_learning(path.clone());
        type_in(&mut again, "tam");
        assert_eq!(again.candidates().first().map(String::as_str), Some("टम"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_word_before_chooses_among_readings() {
        // तम is the likelier word alone; after एक, टम (the n-grams keep
        // the pair, and no pair of एक and तम).
        let words = [("एक", -3.0), ("तम", -4.0), ("टम", -5.0)];
        let mut model = NgramModel::empty();
        model.add_bigram("एक", "टम", -3.5);
        model.unk_log_prob = -10.0;
        let mut c = composer(&words).with_ngrams(Arc::new(model));
        type_in(&mut c, "tam");
        assert_eq!(c.candidates().first().map(String::as_str), Some("तम"));
        c.cancel();
        type_in(&mut c, "ek ");
        type_in(&mut c, "tam");
        assert_eq!(c.candidates().first().map(String::as_str), Some("टम"));
        // A sentence's end forgets the word before.
        type_in(&mut c, " ek.");
        type_in(&mut c, "tam");
        assert_eq!(c.candidates().first().map(String::as_str), Some("तम"));
    }

    #[test]
    fn once_a_word_is_done_the_strip_offers_the_next() {
        // After एक the n-grams expect तम, then टम; after एक तम, मैं; and
        // sentences start with मैं.
        let words = [("एक", -3.0), ("तम", -4.0), ("टम", -5.0), ("मैं", -2.0)];
        let mut model = NgramModel::empty();
        model.add_bigram("एक", "तम", -1.0);
        model.add_bigram("एक", "टम", -2.0);
        model.add_trigram("एक", "तम", "मैं", -0.5);
        model.add_bigram("<s>", "मैं", -1.0);
        let model = Arc::new(model);
        let mut c = composer(&words).with_ngrams(Arc::clone(&model));
        assert!(c.offers_next());
        let r = type_in(&mut c, "ek ");
        assert_eq!(r.commit.as_deref(), Some("एक "));
        assert_eq!(r.candidates, ["तम", "टम"]);
        // A pick types it and a space, and offers after the last two.
        let r = c.feed_candidate(0);
        assert_eq!(r.commit.as_deref(), Some("तम "));
        assert_eq!(r.candidates, ["मैं"]);
        // Backspace back to nothing composed offers them again.
        type_in(&mut c, "k");
        assert_eq!(c.feed_key(&key("\u{8}")).candidates, ["मैं"]);
        // Nothing glued onto a stop; after its space, a sentence's first
        // word.
        assert_eq!(type_in(&mut c, "ek.").candidates, Vec::<String>::new());
        assert_eq!(c.feed_key(&key(" ")).candidates, ["मैं"]);
        // Enter forgets, as does the text changing behind the composer.
        type_in(&mut c, "ek");
        assert_eq!(c.feed_key(&key("\n")).candidates, Vec::<String>::new());
        type_in(&mut c, "ek ");
        c.lose_context();
        assert_eq!(c.candidates(), Vec::<String>::new());
        // Without n-grams nothing is offered next.
        let mut plain = composer(&words);
        assert!(!plain.offers_next());
        assert_eq!(type_in(&mut plain, "ek ").candidates, Vec::<String>::new());
        // Vai's full stop ends a sentence too.
        let mut c = composer(&words).with_ngrams(model);
        type_in(&mut c, "ek");
        c.feed_key(&key("꘎"));
        assert_eq!(c.feed_key(&key(" ")).candidates, ["मैं"]);
    }

    #[test]
    fn set_context_offers_the_next_words_at_once() {
        let words = [("एक", -3.0), ("तम", -4.0), ("मैं", -2.0)];
        let mut model = NgramModel::empty();
        model.add_bigram("एक", "तम", -1.0);
        model.add_bigram("<s>", "मैं", -1.0);
        let mut c = composer(&words).with_ngrams(Arc::new(model));
        c.set_context(&["<s>"]);
        assert_eq!(c.candidates(), ["मैं"]);
        c.set_context(&["<s>", "मैं", "एक"]);
        assert_eq!(c.candidates(), ["तम"]);
        // Composing, the strip keeps the readings.
        type_in(&mut c, "ta");
        let readings = c.candidates().to_vec();
        c.set_context(&["एक"]);
        assert_eq!(c.candidates(), readings);
    }

    #[test]
    fn finish_commits_the_word_and_cancel_drops_it() {
        let mut c = composer(&[]);
        type_in(&mut c, "ek");
        assert_eq!(c.finish().commit.as_deref(), Some("एक"));
        type_in(&mut c, "ek");
        assert!(c.cancel().commit.is_none());
        assert!(!c.is_composing());
    }

    #[test]
    fn every_table_of_the_packs_parses() {
        let data = crate::data_paths::checkout_data_dir();
        let Ok(entries) = std::fs::read_dir(data.join("translit")) else {
            return; // the packs are not fetched: nothing to check
        };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(lang) = name
                .strip_suffix(".txt")
                .filter(|l| !l.ends_with(".english"))
            else {
                continue;
            };
            let scheme = load_translit_from(&data, lang)
                .unwrap_or_else(|| panic!("translit/{name} does not read"));
            if data.join(format!("translit/{lang}.english.txt")).is_file() {
                assert!(scheme.english_words() > 0, "translit/{lang}.english.txt");
            }
        }
    }

    #[test]
    fn the_english_words_beside_a_table_are_read() {
        let dir =
            std::env::temp_dir().join(format!("ki-osk-translit-english-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("translit")).unwrap();
        std::fs::write(dir.join("translit/xx.txt"), TABLE).unwrap();
        let plain = load_translit_from(&dir, "xx").expect("the table");
        assert_eq!(plain.english_words(), 0);
        std::fs::write(dir.join("translit/xx.english.txt"), "computer कंप्यूटर\n").unwrap();
        let scheme = load_translit_from(&dir, "xx").expect("the table");
        assert_eq!(scheme.english_words(), 1);
        let mut d = MemoryDictionary::new();
        d.insert("कंप्यूटर", -6.0);
        let mut c = TranslitComposer::new(Arc::new(scheme), Some(Box::new(d)));
        type_in(&mut c, "computer");
        assert_eq!(c.candidates().first().map(String::as_str), Some("कंप्यूटर"));
        // English words that do not read leave the table as it is.
        std::fs::write(dir.join("translit/xx.english.txt"), "Computer\n").unwrap();
        let unread = load_translit_from(&dir, "xx").expect("the table");
        assert_eq!(unread.english_words(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
