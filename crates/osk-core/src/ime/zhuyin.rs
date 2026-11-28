//! Zhuyin (Bopomofo) → **Traditional** Hanzi input method — the Taiwan/HK
//! twin of the Pinyin IME.
//!
//! The candidate dictionary is the same shape as Pinyin's — a
//! string → candidates map — so it reuses [`CedictPinyinDict`]; only the
//! *key alphabet* differs. The Zhuyin keyboard's keys emit Bopomofo
//! symbols (ㄅㄆㄇ…), which accumulate into the preedit; tone marks
//! (ˊˇˋ˙) are shown in the preedit but **stripped for lookup** (toneless
//! matching, exactly like the Pinyin IME ignores tones). The bundled
//! dictionary is built by the language-content repository's `build-zhuyin`, keyed by toneless
//! Zhuyin (`ㄋㄧㄏㄠ`) and valued with Traditional characters (你好, 中國).
//!
//! The dict abstraction is dependency-injected, so tests here run against
//! the bundled seed while the daemon plugs in the runtime `cedict.bin`.

use super::pinyin::{CedictPinyinDict, NoopPinyinDict, PinyinDict};
use super::{Ime, ImeResponse, KeyEvent};

/// A Bopomofo symbol (U+3105..=U+312F — the 37 letters and extensions).
fn is_bopomofo(c: char) -> bool {
    ('\u{3105}'..='\u{312F}').contains(&c)
}

/// A Bopomofo tone mark, shown in the preedit but ignored for lookup:
/// ˊ (2nd), ˇ (3rd), ˋ (4th), ˙ (neutral), ˉ (1st).
fn is_tone_mark(c: char) -> bool {
    matches!(c, 'ˊ' | 'ˇ' | 'ˋ' | '˙' | 'ˉ')
}

/// Zhuyin composer. Buffers Bopomofo symbols + tone marks; looks up the
/// toneless spelling for candidates.
pub struct ZhuyinComposer<D: PinyinDict = NoopPinyinDict> {
    dict: D,
    buffer: String,
    candidates: Vec<String>,
}

impl Default for ZhuyinComposer<NoopPinyinDict> {
    fn default() -> Self {
        Self::new(NoopPinyinDict)
    }
}

impl<D: PinyinDict> ZhuyinComposer<D> {
    /// Build with a given dictionary.
    pub fn new(dict: D) -> Self {
        Self {
            dict,
            buffer: String::new(),
            candidates: Vec::new(),
        }
    }

    /// The lookup key: the buffered Bopomofo with tone marks removed.
    fn lookup_key(&self) -> String {
        self.buffer.chars().filter(|c| !is_tone_mark(*c)).collect()
    }

    fn reparse(&mut self) {
        self.candidates.clear();
        let key = self.lookup_key();
        if key.is_empty() {
            return;
        }
        self.candidates = self.dict.lookup(&[&key], 9);
    }

    /// Candidate bar (for the UI).
    #[must_use]
    pub fn candidates(&self) -> &[String] {
        &self.candidates
    }

    /// Record the committed `surface` against the toneless lookup key, for
    /// user-history learning. No-op unless learning is on; call before the
    /// buffer is cleared.
    fn learn_pick(&self, surface: &str) {
        if self.buffer.is_empty() {
            return;
        }
        self.dict.record_selection(&self.lookup_key(), surface);
    }
}

impl<D: PinyinDict + 'static> Ime for ZhuyinComposer<D> {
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
        } else if is_bopomofo(c) || is_tone_mark(c) {
            self.buffer.push(c);
            self.reparse();
        } else if c == ' ' || c == '\n' {
            // Commit the top candidate; if none, commit the raw Bopomofo.
            let out = if let Some(top) = self.candidates.first().cloned() {
                self.learn_pick(&top);
                top
            } else {
                self.buffer.clone()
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
            if (1..=9).contains(&d)
                && !self.candidates.is_empty()
                && let Some(pick) = self.candidates.get((d - 1) as usize).cloned()
            {
                self.learn_pick(&pick);
                self.buffer.clear();
                self.candidates.clear();
                return ImeResponse::commit(pick);
            }
        } else {
            // Punctuation — commit the best candidate (or buffer), pass char.
            let commit = if let Some(best) = self.candidates.first().cloned() {
                self.learn_pick(&best);
                let mut s = best;
                s.push(c);
                s
            } else {
                let mut s = std::mem::take(&mut self.buffer);
                s.push(c);
                s
            };
            self.buffer.clear();
            self.candidates.clear();
            return ImeResponse::commit(commit);
        }

        let preedit = self.buffer.clone();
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
            self.buffer.clone()
        };
        self.buffer.clear();
        self.candidates.clear();
        ImeResponse::commit(out)
    }

    fn is_composing(&self) -> bool {
        !self.buffer.is_empty()
    }
}

/// The Zhuyin table a runtime install holds (`zhuyin/cedict.bin`, the
/// `zh-Hant` pack). `None` → the caller types through a no-candidate stub.
#[must_use]
pub fn load_zhuyin() -> Option<CedictPinyinDict> {
    let paths = crate::data_paths::runtime_data_paths("zhuyin/cedict.bin");
    let (path, bytes) = crate::data_paths::read_first(&paths)?;
    match CedictPinyinDict::from_bytes(&bytes) {
        Ok(d) => {
            log::info!("zhuyin: loaded runtime cedict from {}", path.display());
            Some(d)
        }
        Err(e) => {
            log::warn!("zhuyin: runtime cedict {} failed: {e}", path.display());
            None
        }
    }
}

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

    /// The `zh-Hant` pack's dictionary, as `make fetch-lang` installs it.
    fn seed_dict() -> CedictPinyinDict {
        let p = crate::data_paths::checkout_data_dir().join("zhuyin/cedict.bin");
        let bytes = std::fs::read(p).expect("seed zhuyin dict present");
        CedictPinyinDict::from_bytes(&bytes).expect("seed decodes")
    }

    #[test]
    fn nihao_yields_traditional() {
        let mut c = ZhuyinComposer::new(seed_dict());
        for s in ["ㄋ", "ㄧ", "ㄏ", "ㄠ"] {
            c.feed_key(&key(s));
        }
        assert!(
            c.candidates().iter().any(|x| x == "你好"),
            "cands: {:?}",
            c.candidates()
        );
    }

    #[test]
    fn zhongguo_is_traditional_not_simplified() {
        let mut c = ZhuyinComposer::new(seed_dict());
        for s in ["ㄓ", "ㄨ", "ㄥ", "ㄍ", "ㄨ", "ㄛ"] {
            c.feed_key(&key(s));
        }
        // Traditional 中國, never simplified 中国.
        assert!(c.candidates().iter().any(|x| x == "中國"));
        assert!(!c.candidates().iter().any(|x| x == "中国"));
    }

    #[test]
    fn tone_marks_are_stripped_for_lookup() {
        let mut c = ZhuyinComposer::new(seed_dict());
        // ㄋㄧ + 3rd-tone mark then ㄏㄠ + 3rd-tone: same key as toneless.
        for s in ["ㄋ", "ㄧ", "ˇ", "ㄏ", "ㄠ", "ˇ"] {
            c.feed_key(&key(s));
        }
        assert!(c.candidates().iter().any(|x| x == "你好"));
    }

    #[test]
    fn space_commits_top_candidate() {
        let mut c = ZhuyinComposer::new(seed_dict());
        for s in ["ㄋ", "ㄧ"] {
            c.feed_key(&key(s));
        }
        let r = c.feed_key(&key(" "));
        let out = r.commit.expect("space commits");
        assert!(
            out.chars()
                .all(|ch| ('\u{4e00}'..='\u{9fff}').contains(&ch))
        );
    }

    #[test]
    fn digit_selects_candidate() {
        let mut c = ZhuyinComposer::new(seed_dict());
        for s in ["ㄋ", "ㄧ"] {
            c.feed_key(&key(s));
        }
        let first = c.candidates().first().cloned();
        if first.is_some() {
            let r = c.feed_key(&key("1"));
            assert_eq!(r.commit, first);
        }
    }

    #[test]
    fn is_composing_tracks_buffer() {
        let mut c = ZhuyinComposer::new(seed_dict());
        assert!(!c.is_composing());
        c.feed_key(&key("ㄋ"));
        assert!(c.is_composing());
        c.feed_key(&key(" "));
        assert!(!c.is_composing());
    }

    #[test]
    fn grab_requested_while_composing() {
        let mut c = ZhuyinComposer::new(seed_dict());
        assert!(c.feed_key(&key("ㄋ")).grab_keys);
    }
}
