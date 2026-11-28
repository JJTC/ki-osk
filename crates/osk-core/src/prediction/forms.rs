//! Each word's usual written form: the capitals it is written with where
//! it is not plain lower case (`Haus`, `I`, `E-Mail`, `İstanbul`). The
//! lexicon keys words by their lower-case identity; the language data's
//! `predict/<lang>.forms.fst` says which of them are usually written
//! otherwise, learned from how the corpus writes them after another word
//! (`osk_data::words::Splitter::case_mask`).

use crate::context::Splitter;

/// One language's usual forms.
pub struct UsualForms {
    map: fst::Map<Vec<u8>>,
    splitter: Splitter,
}

impl UsualForms {
    /// Open a `predict/<lang>.forms.fst`.
    ///
    /// # Errors
    /// When the bytes are not an FST map.
    pub fn from_bytes(lang: &str, bytes: Vec<u8>) -> Result<Self, fst::Error> {
        Ok(Self {
            map: fst::Map::new(bytes)?,
            splitter: Splitter::new(lang),
        })
    }

    /// How `identity`, a lexicon word, is usually written, when that is not
    /// in lower case.
    #[must_use]
    pub fn form(&self, identity: &str) -> Option<String> {
        self.map
            .get(identity)
            .filter(|&mask| mask != 0)
            .map(|mask| self.splitter.display(identity, mask))
    }

    /// The capitals `identity` is usually written with
    /// (`osk_data::words::Splitter::case_mask`): 0 for lower case.
    #[must_use]
    pub fn mask(&self, identity: &str) -> u64 {
        self.map.get(identity).unwrap_or(0)
    }

    /// How many words have a usual form.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether no word has one (a script without case).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// The usual forms for `lang`: the installed `predict/<lang>.forms.fst`
/// ([`crate::data_paths`]). `None` when there are none, and words are
/// offered in lower case.
#[must_use]
pub fn load_forms_for_lang(lang: &str) -> Option<UsualForms> {
    let paths = crate::data_paths::runtime_data_paths(&format!("predict/{lang}.forms.fst"));
    if let Some((path, bytes)) = crate::data_paths::read_first(&paths) {
        match UsualForms::from_bytes(lang, bytes) {
            Ok(f) => return Some(f),
            Err(e) => log::warn!("prediction: {} failed to parse: {e}", path.display()),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn committed(lang: &str) -> UsualForms {
        let path = crate::data_paths::checkout_data_dir().join(format!("predict/{lang}.forms.fst"));
        UsualForms::from_bytes(lang, std::fs::read(path).expect("forms")).expect("fst")
    }

    #[test]
    fn a_word_is_offered_as_it_is_usually_written() {
        let en = committed("en");
        assert_eq!(en.form("i").as_deref(), Some("I"));
        assert_eq!(en.form("i'm").as_deref(), Some("I'm"));
        assert_eq!(en.form("monday").as_deref(), Some("Monday"));
        assert_eq!(en.form("the"), None);
        let de = committed("de");
        assert_eq!(de.form("haus").as_deref(), Some("Haus"));
        assert_eq!(de.form("e-mail").as_deref(), Some("E-Mail"));
        assert_eq!(de.form("ich"), None);
        assert_eq!(
            committed("tr").form("ingilizce").as_deref(),
            Some("\u{130}ngilizce")
        );
        // A script without case has none for its own words: the forms of a
        // caseless language's lexicon are those of the Latin words its text
        // writes among its own, alone or joined to one of its own (Arabic's
        // web text, `iPhone`, `لـCNN`; Hindi's and Persian's Wikipedia text
        // and Tatoeba's names, `Tom`).
        let ar = committed("ar");
        assert!(!ar.is_empty());
        let mut words = ar.map.stream();
        while let Some((word, _)) = fst::Streamer::next(&mut words) {
            let word = std::str::from_utf8(word).expect("utf-8");
            assert!(
                word.chars()
                    .any(|c| c.is_alphabetic() && !('\u{0600}'..='\u{06FF}').contains(&c)),
                "{word}"
            );
        }
    }
}
