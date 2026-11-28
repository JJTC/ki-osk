//! CJK and other complex-script IMEs, and transliteration (Latin letters
//! to a script).
//!
//! Every IME implements the [`Ime`] trait. `feed_key` returns an
//! [`ImeResponse`] that the caller transforms into `set_preedit_string` /
//! `commit_string` / `done` on the `input-method-v2` object.

pub mod geez;
pub mod hangul;
pub mod jyutping;
pub mod kana;
pub mod learn;
pub mod pinyin;
pub mod pinyin_fuzzy;
pub mod translit;
mod written;
pub mod zhuyin;

pub use learn::LearnedReadings;

pub use geez::{GeezComposer, keys_for as geez_keys_for};
pub use hangul::HangulComposer;
pub use jyutping::{JyutpingComposer, load_jyutping};
pub use kana::{KanaComposer, MozcKanaDict, NoopKanaDict, load_kana};
pub use osk_data::layout::ImeKind;
pub use osk_data::pinyin::double::Scheme as DoublePinyinScheme;
pub use pinyin::{
    CedictPinyinDict, NoopPinyinDict, PinyinComposer, PinyinTables, load_pinyin, load_pinyin_tables,
};
pub use translit::{TranslitComposer, load_translit, load_translit_from};
pub use zhuyin::{ZhuyinComposer, load_zhuyin};

/// A single input key fed to an IME. `kind` is the label from the layout
/// (letter for Latin QWERTY IMEs, jamo for Hangul).
#[derive(Debug, Clone)]
pub struct KeyEvent {
    /// UTF-8 text produced by the key, possibly multibyte.
    pub text: String,
    /// Whether Shift is active.
    pub shift: bool,
    /// Monotonic time in milliseconds.
    pub time_ms: u64,
}

/// What the IME wants the compositor to do next.
#[derive(Debug, Clone, Default)]
pub struct ImeResponse {
    /// `Some((text, cursor_begin, cursor_end))` — set preedit.
    pub preedit: Option<(String, usize, usize)>,
    /// Commit this literal string, then clear preedit.
    pub commit: Option<String>,
    /// Candidate strings for the picker bar: while composing, what a pick
    /// takes; with nothing composed, the next words a composer that offers
    /// them offers ([`Ime::offers_next`]).
    pub candidates: Vec<String>,
    /// Ask the compositor for a keyboard grab for this composition.
    pub grab_keys: bool,
}

impl ImeResponse {
    /// Empty response (no change).
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Convenience: "just commit this string, no preedit".
    #[must_use]
    pub fn commit(s: impl Into<String>) -> Self {
        Self {
            commit: Some(s.into()),
            ..Self::default()
        }
    }

    /// Convenience: "display this as preedit".
    #[must_use]
    pub fn preedit(s: impl Into<String>) -> Self {
        let text: String = s.into();
        let end = text.len();
        Self {
            preedit: Some((text, end, end)),
            ..Self::default()
        }
    }
}

/// Every IME implements this.
pub trait Ime {
    /// Start composition (called when the IME becomes active).
    fn start(&mut self);
    /// Process a key produced by the layout.
    fn feed_key(&mut self, ev: &KeyEvent) -> ImeResponse;
    /// Accept the `idx`th candidate from the bar.
    fn feed_candidate(&mut self, idx: usize) -> ImeResponse;
    /// Abort composition; any pending preedit is discarded.
    fn cancel(&mut self) -> ImeResponse;
    /// End composition normally; commit whatever preedit was showing.
    fn finish(&mut self) -> ImeResponse;
    /// Whether the IME currently has any preedit or buffered state. When
    /// `false`, the caller may skip sending `done` with preedit=empty.
    fn is_composing(&self) -> bool;
    /// Whether the composer offers the next word after it commits one (it
    /// has its language's model): a response that leaves it composing
    /// nothing then carries those words as its candidates, which the strip
    /// shows and a pick ([`Ime::feed_candidate`]) types, with a space. Space
    /// with nothing composed is then the composer's, which types it and
    /// offers again (the sentence's first word, once its stop has its
    /// space), and Backspace, Enter or Tab with nothing composed, which go
    /// to the field, make it forget ([`Ime::lose_context`]). `false` by
    /// default.
    fn offers_next(&self) -> bool {
        false
    }
    /// The text before the caret changed behind the composer while it
    /// composed nothing (Backspace, Enter or Tab went to the field): it
    /// forgets the words it wrote, which it ranks and offers the next one
    /// after. Nothing by default.
    fn lose_context(&mut self) {}
}
