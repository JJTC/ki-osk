//! Emoji search catalogue: every fully-qualified Unicode emoji with its
//! CLDR short name, CLDR keywords, category, and skin-tone variants — the
//! `emoji` pack's `emoji/catalogue.json` ([`osk_data::emoji`]). Distinct
//! from the picker grid (the same pack's `layouts/emoji.json`): this is
//! the index the search bar queries.

use std::path::Path;

pub use osk_data::emoji::{Emoji, EmojiCategory, EmojiError};

/// The catalogue the search bar queries.
pub struct EmojiCatalogue {
    entries: Vec<Emoji>,
}

impl EmojiCatalogue {
    /// A catalogue from its JSON ([`osk_data::emoji::parse`]).
    ///
    /// # Errors
    /// What [`osk_data::emoji::parse`] refuses.
    pub fn from_json(json: &str) -> Result<Self, EmojiError> {
        Ok(Self {
            entries: osk_data::emoji::parse(json)?,
        })
    }

    /// The installed catalogue (`emoji/catalogue.json`, the `emoji` pack;
    /// see [`crate::data_paths`]). `None` without it, and the picker has no
    /// search.
    #[must_use]
    pub fn load() -> Option<Self> {
        let paths = crate::data_paths::runtime_data_paths("emoji/catalogue.json");
        let (path, bytes) = crate::data_paths::read_first(&paths)?;
        Self::decode(&path, &bytes)
    }

    /// [`Self::load`] from an install tree at `dir` (no env access).
    #[must_use]
    pub fn load_from(dir: &Path) -> Option<Self> {
        let path = dir.join("emoji/catalogue.json");
        let bytes = std::fs::read(&path).ok()?;
        Self::decode(&path, &bytes)
    }

    fn decode(path: &Path, bytes: &[u8]) -> Option<Self> {
        let parsed = std::str::from_utf8(bytes)
            .map_err(|e| e.to_string())
            .and_then(|s| Self::from_json(s).map_err(|e| e.to_string()));
        match parsed {
            Ok(c) => {
                log::info!("emoji: {} entries from {}", c.entries.len(), path.display());
                Some(c)
            }
            Err(e) => {
                log::warn!("emoji: {} is not read: {e}", path.display());
                None
            }
        }
    }

    /// All entries.
    #[must_use]
    pub fn entries(&self) -> &[Emoji] {
        &self.entries
    }

    /// Filter to one category.
    pub fn by_category(&self, cat: EmojiCategory) -> impl Iterator<Item = &Emoji> {
        self.entries.iter().filter(move |e| e.category == cat)
    }

    /// Simple case-insensitive substring search over `name` and `keywords`.
    pub fn search<'a>(&'a self, query: &str) -> impl Iterator<Item = &'a Emoji> + use<'a> {
        let q = query.to_lowercase();
        self.entries.iter().filter(move |e| {
            e.name.to_lowercase().contains(&q) || e.keywords.to_lowercase().contains(&q)
        })
    }

    /// Ranked search for the picker's search bar: up to `limit` matches,
    /// best first — exact full name, then a whole-word match, then a
    /// word-prefix, then a bare substring. Ties keep catalogue order
    /// (roughly Unicode's recommended ordering, so common emoji surface
    /// first). Empty query yields nothing.
    #[must_use]
    pub fn search_ranked(&self, query: &str, limit: usize) -> Vec<&Emoji> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(u8, usize, &Emoji)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| Self::rank(e, &q).map(|r| (r, i, e)))
            .collect();
        scored.sort_by_key(|&(rank, idx, _)| (rank, idx));
        scored.into_iter().take(limit).map(|(_, _, e)| e).collect()
    }

    /// The emoji `word` names, for the suggestion strip: one whose name is
    /// the word, or that has it among the words of its name or its
    /// keywords (`pizza` 🍕, `heart` 💘), the first in the catalogue's
    /// order; `None` where none does. The keywords are CLDR's English ones.
    #[must_use]
    pub fn named_by(&self, word: &str) -> Option<&Emoji> {
        let q = word.trim().to_lowercase();
        if q.is_empty() {
            return None;
        }
        self.entries
            .iter()
            .filter_map(|e| Self::rank(e, &q).filter(|&r| r <= 1).map(|r| (r, e)))
            .min_by_key(|&(r, _)| r)
            .map(|(_, e)| e)
    }

    /// Relevance tier for one entry against a lowercased query, or `None`
    /// when it doesn't match. Lower is better.
    fn rank(e: &Emoji, q: &str) -> Option<u8> {
        let name = e.name.to_lowercase();
        let kw = e.keywords.to_lowercase();
        if name == q {
            Some(0)
        } else if name.split_whitespace().any(|w| w == q) || kw.split_whitespace().any(|w| w == q) {
            Some(1)
        } else if name.split_whitespace().any(|w| w.starts_with(q))
            || kw.split_whitespace().any(|w| w.starts_with(q))
        {
            Some(2)
        } else if name.contains(q) || kw.contains(q) {
            Some(3)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `emoji` pack's catalogue, as `make fetch-lang` installs it.
    fn installed() -> EmojiCatalogue {
        EmojiCatalogue::load_from(&crate::data_paths::checkout_data_dir())
            .expect("the emoji pack's catalogue loads")
    }

    #[test]
    fn a_word_names_an_emoji_by_its_name_or_a_keyword() {
        let c = installed();
        let glyph = |w: &str| c.named_by(w).map(|e| e.glyph.clone());
        assert_eq!(glyph("pizza").as_deref(), Some("\u{1F355}"));
        assert_eq!(glyph("Pizza").as_deref(), Some("\u{1F355}"));
        assert!(glyph("heart").is_some());
        // A prefix or a part of a word is not a name.
        assert_eq!(glyph("piz"), None);
        assert_eq!(glyph("zzqx"), None);
    }

    #[test]
    fn catalogue_loads() {
        let cat = installed();
        assert!(
            !cat.entries().is_empty(),
            "the emoji pack's catalogue is empty"
        );
        assert!(cat.by_category(EmojiCategory::SmileysEmotion).count() > 0);
    }

    #[test]
    fn search_finds_heart() {
        let cat = installed();
        assert!(cat.search("heart").any(|e| e.glyph == "❤️"));
    }

    #[test]
    fn full_catalogue_is_comprehensive() {
        let cat = installed();
        // The full CLDR catalogue.
        assert!(cat.entries().len() > 2000, "got {}", cat.entries().len());
        for c in [
            EmojiCategory::SmileysEmotion,
            EmojiCategory::PeopleBody,
            EmojiCategory::AnimalsNature,
            EmojiCategory::FoodDrink,
            EmojiCategory::TravelPlaces,
            EmojiCategory::Activities,
            EmojiCategory::Objects,
            EmojiCategory::Symbols,
            EmojiCategory::Flags,
        ] {
            assert!(cat.by_category(c).count() > 0, "empty category {c:?}");
        }
    }

    #[test]
    fn ranked_search_prioritises_exact() {
        let cat = installed();
        // Exact full-name match wins — including words only the full
        // catalogue carries, and `cat` (🐈) ahead of `cat face` etc.
        for (q, want) in [("burrito", "🌯"), ("cat", "🐈"), ("rocket", "🚀")] {
            assert_eq!(
                cat.search_ranked(q, 5).first().map(|e| e.glyph.as_str()),
                Some(want),
                "top hit for {q:?}"
            );
        }
        assert!(cat.search_ranked("face", 8).len() <= 8);
        assert_eq!(cat.search_ranked("", 5), Vec::<&Emoji>::new());
    }
}
