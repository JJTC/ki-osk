//! Dead-key composition.
//!
//! A dead key emits nothing on its own: it arms a combining mark, and the
//! next character absorbs it. `´` then `a` gives `á`.
//!
//! Pure text handling, so it lives here rather than in a keyboard: it
//! needs no Wayland, and it can be tested directly.

use unicode_normalization::UnicodeNormalization;

/// The standalone (spacing) character a dead key produces when it is not
/// followed by something it can combine with — pressing it then space, or
/// twice, which is the conventional way to type the accent itself.
///
/// Combining marks (U+03xx) have spacing counterparts scattered across
/// Latin-1 and ASCII with no arithmetic relation, so this is a table. It
/// covers the marks the bundled layouts use plus the rest of the classic
/// us-intl set; anything unlisted falls back to the combining mark, which
/// renders on a dotted circle — visibly odd, but honest, and better than
/// swallowing the keypress.
#[must_use]
pub fn spacing_form(mark: char) -> char {
    match mark {
        '\u{0300}' => '`',       // grave
        '\u{0301}' => '\u{b4}',  // acute
        '\u{0302}' => '^',       // circumflex
        '\u{0303}' => '~',       // tilde
        '\u{0304}' => '\u{af}',  // macron
        '\u{0308}' => '\u{a8}',  // diaeresis
        '\u{030a}' => '\u{b0}',  // ring above
        '\u{0327}' => '\u{b8}',  // cedilla
        '\u{0328}' => '\u{2db}', // ogonek
        other => other,
    }
}

/// Combine `base` with a pending `mark`, NFC-normalised.
///
/// Returns the precomposed character when Unicode has one (`a` + acute →
/// `á`). When it does not (`q` + acute), NFC leaves the two codepoints as
/// they are and the caller commits both — which is what a desktop
/// keyboard does: the accent still renders over the letter, and nothing
/// is silently lost.
#[must_use]
pub fn compose(base: char, mark: char) -> String {
    let mut s = String::with_capacity(base.len_utf8() + mark.len_utf8());
    s.push(base);
    s.push(mark);
    s.nfc().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composes_the_classic_accents() {
        assert_eq!(compose('a', '\u{0301}'), "á");
        assert_eq!(compose('e', '\u{0300}'), "è");
        assert_eq!(compose('o', '\u{0302}'), "ô");
        assert_eq!(compose('n', '\u{0303}'), "ñ");
        assert_eq!(compose('u', '\u{0308}'), "ü");
        assert_eq!(compose('c', '\u{0327}'), "ç");
    }

    #[test]
    fn composition_is_single_char_when_unicode_has_a_precomposed_form() {
        assert_eq!(compose('a', '\u{0301}').chars().count(), 1);
    }

    #[test]
    fn keeps_both_codepoints_when_there_is_no_precomposed_form() {
        // No U+0071 + acute in Unicode, so NFC cannot collapse it. The
        // keypress must still produce something rather than vanish.
        let out = compose('q', '\u{0301}');
        assert_eq!(out.chars().count(), 2);
        assert!(out.starts_with('q'));
    }

    #[test]
    fn uppercase_composes_too() {
        assert_eq!(compose('A', '\u{0301}'), "Á");
    }

    #[test]
    fn spacing_forms_are_the_standalone_accents() {
        assert_eq!(spacing_form('\u{0301}'), '´');
        assert_eq!(spacing_form('\u{0300}'), '`');
        assert_eq!(spacing_form('\u{0308}'), '¨');
    }

    #[test]
    fn unknown_mark_falls_back_to_itself_rather_than_vanishing() {
        // U+0334 (combining tilde overlay) has no spacing form here.
        assert_eq!(spacing_form('\u{0334}'), '\u{0334}');
    }
}
