//! Cantonese Jyutping → **Traditional** Hanzi input method.
//!
//! Jyutping is a Latin romanisation typed on an ordinary QWERTY grid, so
//! this IME needs *no new composer*: the [`PinyinComposer`] already buffers
//! Latin letters, strips tone digits, and looks the toneless spelling up in
//! a string→candidates [`CedictPinyinDict`]. The only thing that differs
//! from Mandarin is the *dictionary contents* — Cantonese readings cannot
//! be derived from Mandarin Pinyin (你好 is `nei5 hou2`, not `ni3 hao3`),
//! so a separate bundle keyed by toneless Jyutping is built by
//! the language-content repository's `build-jyutping` from CC-Canto and loaded here.
//!
//! [`JyutpingComposer`] is therefore a plain type alias; the daemon builds
//! it exactly like the Pinyin one, just from `jyutping/cedict.bin` (the `yue`
//! pack).

use super::pinyin::{CedictPinyinDict, PinyinComposer};

/// The Cantonese composer: a [`PinyinComposer`] over the Jyutping dictionary.
/// Behaviour (buffering, tone-digit stripping, digit/space selection) is
/// identical to Mandarin Pinyin — only the candidate table is Cantonese.
pub type JyutpingComposer = PinyinComposer<CedictPinyinDict>;

/// The Jyutping table a runtime install holds (`jyutping/cedict.bin`, the
/// `yue` pack). `None` → the caller types through a no-candidate stub.
#[must_use]
pub fn load_jyutping() -> Option<CedictPinyinDict> {
    let paths = crate::data_paths::runtime_data_paths("jyutping/cedict.bin");
    let (path, bytes) = crate::data_paths::read_first(&paths)?;
    match CedictPinyinDict::from_bytes(&bytes) {
        Ok(d) => {
            log::info!("jyutping: loaded runtime cedict from {}", path.display());
            Some(d)
        }
        Err(e) => {
            log::warn!("jyutping: runtime cedict {} failed: {e}", path.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ime::{Ime, KeyEvent};

    fn key(s: &str) -> KeyEvent {
        KeyEvent {
            text: s.to_string(),
            shift: false,
            time_ms: 0,
        }
    }

    /// The `yue` pack's dictionary, as `make fetch-lang` installs it.
    fn seed_dict() -> CedictPinyinDict {
        let p = crate::data_paths::checkout_data_dir().join("jyutping/cedict.bin");
        let bytes = std::fs::read(p).expect("seed jyutping dict present");
        CedictPinyinDict::from_bytes(&bytes).expect("seed decodes")
    }

    #[test]
    fn neihou_yields_traditional_nei_hou() {
        // Cantonese 你好 is nei5 hou2, NOT the Mandarin ni3 hao3.
        let mut c = JyutpingComposer::new(seed_dict());
        for ch in "neihou".chars() {
            c.feed_key(&key(&ch.to_string()));
        }
        assert!(
            c.candidates().iter().any(|x| x == "你好"),
            "cands: {:?}",
            c.candidates()
        );
    }

    #[test]
    fn mandarin_spelling_does_not_match() {
        // The Mandarin key "nihao" must NOT resolve here — proves the
        // bundle is genuinely Cantonese, not a copy of the Pinyin dict.
        let mut c = JyutpingComposer::new(seed_dict());
        for ch in "nihao".chars() {
            c.feed_key(&key(&ch.to_string()));
        }
        assert!(!c.candidates().iter().any(|x| x == "你好"));
    }

    #[test]
    fn zung_gwok_is_traditional() {
        // 中國 is Cantonese zung1 gwok3.
        let mut c = JyutpingComposer::new(seed_dict());
        for ch in "zunggwok".chars() {
            c.feed_key(&key(&ch.to_string()));
        }
        assert!(c.candidates().iter().any(|x| x == "中國"));
        assert!(!c.candidates().iter().any(|x| x == "中国"));
    }
}
