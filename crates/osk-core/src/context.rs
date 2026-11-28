//! What prediction reads from the text before the caret: the words of
//! its context, the word in progress, and where the caret is.
//!
//! The words are found by the language-data repository's splitter
//! ([`osk_data::words`]), the one its models were trained with and
//! `eval-predict` measures with, so the keyboard, the trainer and the
//! measure never disagree about a word. Kept out of `suggestion.rs` so the
//! daemon can use it without the engine, and testable without Wayland.
//!
//! A language written without spaces between words (Thai) is cut into
//! words with its word list, from its pack ([`word_list`]): the splitter
//! takes it ([`Splitter::with_word_list`]).

use std::path::{Path, PathBuf};

pub use osk_data::wordbreak::WordList;
pub use osk_data::words::{
    Caret, GENERATION, SENTENCE_START, Splitter, Start, Typing, continues_word, ends_sentence,
};

/// The word list of `lang` (`wordbreak/<lang>.txt`, in its pack), where it
/// is written without spaces between words (Thai) and the list is
/// installed; `None` otherwise, and a run of its letters is one word.
#[must_use]
pub fn word_list(lang: &str) -> Option<WordList> {
    word_list_with(lang, &|rel| crate::data_paths::runtime_data_paths(rel))
}

/// [`word_list`] from an install tree at `dir` (no env access).
#[must_use]
pub fn word_list_from(dir: &Path, lang: &str) -> Option<WordList> {
    word_list_with(lang, &|rel| vec![dir.join(rel)])
}

fn word_list_with(lang: &str, paths: &dyn Fn(&str) -> Vec<PathBuf>) -> Option<WordList> {
    if !Splitter::new(lang).wants_word_list() {
        return None;
    }
    let primary = lang.split(['-', '_']).next().unwrap_or(lang);
    let rel = format!("wordbreak/{primary}.txt");
    let Some((path, bytes)) = crate::data_paths::read_first(&paths(&rel)) else {
        log::warn!("no word list for {lang} ({rel}): a run of its letters is one word");
        return None;
    };
    let parsed = String::from_utf8(bytes)
        .map_err(|e| e.to_string())
        .and_then(|t| WordList::parse(&t).map_err(|e| e.to_string()));
    match parsed {
        Ok(list) => Some(list),
        Err(e) => {
            log::warn!("{}: {e}", path.display());
            None
        }
    }
}

/// Read the text before the caret into words the way the models were
/// trained and `eval-predict` measures ([`Splitter::typing`]), with no
/// language's own rules. `n` bounds the context.
///
/// The daemon reads both what it typed and a client's surrounding text
/// through this, so the two never disagree about the words.
#[must_use]
pub fn typing_before_caret(before_caret: &str, n: usize) -> Typing {
    Splitter::new("").typing(before_caret, n)
}

/// [`typing_before_caret`] for text in `lang`, with its own rules: its
/// elisions (`l'homme`), its in-word marks, its sentence ends.
#[must_use]
pub fn typing_before_caret_in(lang: &str, before_caret: &str, n: usize) -> Typing {
    Splitter::new(lang).typing(before_caret, n)
}

/// Whether `c` ends a sentence in `lang`: [`ends_sentence`], and in Greek
/// `;`, its question mark.
#[must_use]
pub fn ends_sentence_in(lang: &str, c: char) -> bool {
    Splitter::new(lang).ends_sentence(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typing(text: &str) -> (Vec<String>, String, Caret) {
        let t = typing_before_caret(text, 2);
        (t.context, t.word, t.caret)
    }

    fn context(text: &str) -> Vec<String> {
        typing_before_caret(text, 2).context
    }

    fn words(w: &[&str]) -> Vec<String> {
        w.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn the_word_at_the_caret_is_in_progress() {
        assert_eq!(
            typing("thank you"),
            (words(&["<s>", "thank"]), "you".into(), Caret::InWord)
        );
        assert_eq!(
            typing("thank You"),
            (words(&["<s>", "thank"]), "You".into(), Caret::InWord)
        );
        assert_eq!(
            typing("thank you "),
            (words(&["thank", "you"]), String::new(), Caret::WordStart)
        );
        assert_eq!(
            typing(""),
            (words(&["<s>"]), String::new(), Caret::WordStart)
        );
        assert_eq!(
            typing("thank (yo"),
            (words(&["<s>", "thank"]), "yo".into(), Caret::InWord)
        );
        assert_eq!(context("Café\u{00A0}ouvert "), ["café", "ouvert"]);
    }

    #[test]
    fn a_word_ended_by_punctuation_is_context() {
        assert_eq!(
            typing("go home,"),
            (words(&["go", "home"]), String::new(), Caret::AfterWord)
        );
        assert_eq!(
            typing("go home, "),
            (words(&["go", "home"]), String::new(), Caret::WordStart)
        );
    }

    #[test]
    fn a_word_with_an_apostrophe_or_a_hyphen_is_one_word() {
        assert_eq!(
            typing("I don'"),
            (words(&["<s>", "i"]), "don'".into(), Caret::InWord)
        );
        assert_eq!(
            typing("I don't"),
            (words(&["<s>", "i"]), "don't".into(), Caret::InWord)
        );
        assert_eq!(
            typing("I don't "),
            (words(&["i", "don't"]), String::new(), Caret::WordStart)
        );
        assert_eq!(context("a well-known "), ["a", "well-known"]);
    }

    #[test]
    fn an_elided_word_is_followed_by_a_word_at_once() {
        let t = typing_before_caret_in("fr", "Je vois l'", 2);
        assert_eq!(
            (t.context, t.word, t.caret),
            (words(&["vois", "l'"]), String::new(), Caret::WordStart)
        );
        let t = typing_before_caret_in("fr", "Je vois l'h", 2);
        assert_eq!(
            (t.context, t.word, t.caret),
            (words(&["vois", "l'"]), "h".into(), Caret::InWord)
        );
    }

    #[test]
    fn before_a_tokens_first_letter_nothing_is_offered() {
        assert_eq!(
            typing("see '"),
            (words(&["<s>", "see"]), String::new(), Caret::BeforeWord)
        );
        assert_eq!(
            typing("see 3"),
            (words(&["<s>", "see"]), String::new(), Caret::BeforeWord)
        );
    }

    #[test]
    fn a_sentence_end_ends_the_context() {
        // The next sentence's first word has the sentence start for its.
        let start = || words(&[SENTENCE_START]);
        assert_eq!(
            typing("I came. "),
            (start(), String::new(), Caret::WordStart)
        );
        assert_eq!(
            typing("I came."),
            (start(), String::new(), Caret::AfterWord)
        );
        assert_eq!(context("I came. You saw "), ["you", "saw"]);
        assert_eq!(context("I came. You"), start());
        assert_eq!(context("Dear Sir,\n"), start());
        assert_eq!(context("name\t"), start());
        // A full stop between two words of a token ends the first's
        // sentence: the second starts one.
        assert_eq!(context("see example.com "), [SENTENCE_START, "com"]);
        // Other scripts' sentence ends end it too.
        assert_eq!(context("আমি ভাত খাই। "), start());
        assert_eq!(context("هل أنت بخير؟ "), start());
        assert_eq!(context("Ես տուն գնացի։ "), start());
        // Greek asks with ';', which ends nothing in other languages.
        assert_eq!(
            typing_before_caret_in("el", "Τι κάνεις; ", 2).context,
            start()
        );
        assert_eq!(typing_before_caret_in("en", "a; b ", 2).context, ["a", "b"]);
        assert_eq!(context("Hello, there "), ["hello", "there"]);
        assert!(ends_sentence_in("el", ';') && !ends_sentence_in("en", ';'));
    }

    #[test]
    fn a_token_with_no_letters_breaks_the_context() {
        assert_eq!(context("I have 2 cats "), ["cats"]);
        assert_eq!(context("I have 2 "), Vec::<String>::new());
    }

    #[test]
    fn a_language_written_without_spaces_has_its_word_list() {
        let dir = crate::data_paths::checkout_data_dir();
        let list = word_list_from(&dir, "th").expect("the th pack (make fetch-lang)");
        assert!(list.contains("ภาษา"), "{list:?}");
        // Only Thai: the others are written with spaces.
        assert!(word_list_from(&dir, "en").is_none());
        let s = Splitter::new("th").with_word_list(std::sync::Arc::new(list));
        let t = s.typing("ผมต้องไปธนาคาร", 2);
        assert_eq!(
            (t.context, t.word, t.caret),
            (words(&["ต้อง", "ไป"]), "ธนาคาร".into(), Caret::InWord)
        );
        // Not installed: a run is one word.
        let none = std::env::temp_dir().join("ki-osk-no-word-lists");
        assert!(word_list_from(&none, "th").is_none());
    }
}
