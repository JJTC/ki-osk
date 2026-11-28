//! Emoji data model, ZWJ handling, and recents LRU.
//!
//! The on-screen picker is a *layout*, the `emoji` pack's
//! `layouts/emoji.json` (generated from Unicode `emoji-test.txt` —
//! `fully-qualified` entries only, ZWJ sequences kept as single
//! entries, skin-tone long-press). This [`EmojiCatalogue`] is a
//! separate keyword/category index for search, the same pack's
//! `emoji/catalogue.json`; it is not what the picker grid renders.

pub mod data;
pub mod recent;

pub use data::{Emoji, EmojiCatalogue, EmojiCategory, EmojiError};
pub use recent::RecentEmojis;

use unicode_segmentation::UnicodeSegmentation;

/// Split a string into grapheme clusters (emoji-aware). Used by the backspace
/// path so deleting "👨‍👩‍👧" takes one keypress.
#[must_use]
pub fn graphemes(s: &str) -> Vec<&str> {
    s.graphemes(true).collect()
}

/// True if `s` is likely a single emoji ZWJ sequence (at least one U+200D
/// joiner inside a grapheme cluster).
#[must_use]
pub fn is_zwj_sequence(s: &str) -> bool {
    let mut it = s.graphemes(true);
    match (it.next(), it.next()) {
        (Some(g), None) => g.contains('\u{200D}'),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_is_one_grapheme() {
        assert_eq!(graphemes("👨\u{200D}👩\u{200D}👧").len(), 1);
    }
    #[test]
    fn family_is_zwj() {
        assert!(is_zwj_sequence("👨\u{200D}👩\u{200D}👧"));
    }
    #[test]
    fn smile_is_not_zwj() {
        assert!(!is_zwj_sequence("😀"));
    }
}
