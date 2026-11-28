//! What the engine asks of its platform as it goes, and needs answered
//! there and then: the language data a layout switch loads, a layout's
//! composer, the emoji search, and the store of learned words. Only the
//! platform knows where these are kept (the language packs installed on a
//! kiosk, an APK's), so the engine reads and writes none of them itself.

use osk_core::context::WordList;
use osk_core::emoji::EmojiCatalogue;
use osk_core::ime::Ime;
use osk_core::layout::LayoutDef;
use osk_core::offensive::OffensiveWords;
use osk_core::prediction::dialects::Dialects;
use osk_core::prediction::user_words::UserWords;
use osk_core::prediction::{FstDictionary, NgramModel, UsualForms};
use osk_core::text_rules::Rules;

/// The platform's services ([`crate::Engine::new`]).
pub trait Host {
    /// The lexicon of `lang`, when the platform has one; without it the
    /// language has no suggestions.
    fn lexicon(&mut self, lang: &str) -> Option<FstDictionary>;

    /// The n-gram tables of `lang`.
    fn ngrams(&mut self, lang: &str) -> Option<NgramModel>;

    /// The dialect flags of `lang`: which of its varieties write a word.
    fn dialects(&mut self, lang: &str) -> Option<Dialects>;

    /// How `lang` usually writes its lexicon's words (`Haus`, `I`).
    fn usual_forms(&mut self, lang: &str) -> Option<UsualForms>;

    /// The text rules in force for `lang`: its own, then every
    /// language's (`osk_core::text_rules`). Empty, and keys type what they
    /// say and nothing more, where there are none.
    fn text_rules(&mut self, lang: &str) -> Rules;

    /// The word list of `lang`, where it is written without spaces between
    /// words (Thai: `osk_core::context::word_list`), which cuts its text
    /// into words; `None` where it is not, or the list is not installed,
    /// and a run of its letters is one word.
    fn word_list(&mut self, lang: &str) -> Option<WordList>;

    /// The composer `layout` types through (Pinyin, Kana, Hangul…), with
    /// whatever dictionaries and learning the platform gives it; `None`
    /// for a layout that types its keys.
    fn composer(&mut self, layout: &LayoutDef) -> Option<Box<dyn Ime + Send>>;

    /// The emoji search catalogue (the `emoji` pack); `None` without it,
    /// and the picker's search finds nothing.
    fn emoji(&mut self) -> Option<EmojiCatalogue>;

    /// The words kept off the strip in `lang` under `--filter-offensive`
    /// (the `offensive` pack: `lang`'s and English's); `None` where the
    /// pack is not installed.
    fn offensive(&mut self, lang: &str) -> Option<OffensiveWords>;

    /// The words and pairs learned in `lang`; `None` where none are kept,
    /// and the store in hand stays.
    fn learned_words(&mut self, lang: &str) -> Option<UserWords>;

    /// Keep `words`, learned in `lang`: now, or (`throttled`) when the
    /// platform's write interval next allows. It flushes them itself on
    /// the next unthrottled call.
    fn keep_learned_words(&mut self, lang: &str, words: &mut UserWords, throttled: bool);
}

/// A platform with no language data, composers or store: every layout
/// types its keys, the strip stays empty, no text rule acts, no emoji is
/// found, and nothing learned is kept.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullHost;

impl Host for NullHost {
    fn lexicon(&mut self, _: &str) -> Option<FstDictionary> {
        None
    }
    fn ngrams(&mut self, _: &str) -> Option<NgramModel> {
        None
    }
    fn dialects(&mut self, _: &str) -> Option<Dialects> {
        None
    }
    fn usual_forms(&mut self, _: &str) -> Option<UsualForms> {
        None
    }
    fn text_rules(&mut self, _: &str) -> Rules {
        Rules::default()
    }
    fn word_list(&mut self, _: &str) -> Option<WordList> {
        None
    }
    fn composer(&mut self, _: &LayoutDef) -> Option<Box<dyn Ime + Send>> {
        None
    }
    fn emoji(&mut self) -> Option<EmojiCatalogue> {
        None
    }
    fn offensive(&mut self, _: &str) -> Option<OffensiveWords> {
        None
    }
    fn learned_words(&mut self, _: &str) -> Option<UserWords> {
        None
    }
    fn keep_learned_words(&mut self, _: &str, _: &mut UserWords, _: bool) {}
}
