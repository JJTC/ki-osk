//! Automatic sentence capitalisation: should the next letter be typed
//! shifted, given what is already in the field?
//!
//! The sentence rule, reduced to the part a keyboard actually needs:
//!
//! 1. Nothing before the cursor → capitalise. That is the empty-field
//!    case, and the common one.
//! 2. Whitespace immediately before the cursor, and a sentence
//!    terminator (`.`, `?`, `!`) before that → capitalise.
//! 3. Opening punctuation directly before the cursor is skipped, so
//!    `He said "` still capitalises.
//!
//! …with one guard that matters more than it looks: **a period is not
//! always a sentence end.** `U.S. ` and `e.g. ` are abbreviations, and
//! capitalising after them is the classic auto-caps annoyance. A period
//! preceded by a run of single letters separated by single periods is an
//! abbreviation.
//!
//! Deliberately *not* included: the American-typography rule
//! that swaps a terminator with a following quotation mark. It only
//! applies to English, it only affects text ending in `?"` / `!"`, and
//! getting it wrong is worse than not having it.

/// Characters that end a sentence.
const TERMINATORS: [char; 3] = ['.', '?', '!'];

/// Punctuation that *opens* a span and so is skipped when looking back
/// from the cursor. Quotes are included: they are not opening
/// punctuation in the Unicode sense, but behave like it here.
const OPENING: [char; 8] = ['(', '[', '{', '"', '\'', '«', '\u{201C}', '\u{2018}'];

/// Should the next character be capitalised, given the text before the
/// cursor?
///
/// `text` is the surrounding text up to the caret. An empty string means
/// an empty field — the case this feature exists for.
#[must_use]
pub fn should_capitalise(text: &str) -> bool {
    // 1. Empty (or only opening punctuation / whitespace) → sentence start.
    let trimmed: &str = text.trim_end_matches(|c: char| c.is_whitespace() || OPENING.contains(&c));
    if trimmed.is_empty() {
        return true;
    }

    // 2. There must be whitespace between the cursor and the terminator.
    //    Without this, typing "Hi." then a letter gives "Hi.X" — the
    //    user is still mid-token and has not started a new sentence.
    let after_open = text.trim_end_matches(|c: char| OPENING.contains(&c));
    if !after_open.ends_with(char::is_whitespace) {
        return false;
    }

    // 3. …and a terminator immediately before that whitespace.
    let before_ws = after_open.trim_end_matches(char::is_whitespace);
    let Some(last) = before_ws.chars().next_back() else {
        // Only whitespace before the cursor: still the start of the
        // field as far as a sentence is concerned.
        return true;
    };
    if !TERMINATORS.contains(&last) {
        return false;
    }
    // 4. A period may be an abbreviation rather than a sentence end.
    if last == '.' && is_abbreviation(before_ws) {
        return false;
    }
    true
}

/// Is the period ending `s` part of an abbreviation like `U.S.` or
/// `e.g.` rather than a sentence terminator?
///
/// Walking back from the final period, the text is letters
/// separated by single periods. `U.S.` and `e.g.` match; `end.` does
/// not, because `end` is more than one letter with no interleaved
/// period.
fn is_abbreviation(s: &str) -> bool {
    debug_assert!(s.ends_with('.'));
    let mut chars = s.chars().rev();
    chars.next(); // the final '.'

    let mut saw_any = false;
    loop {
        // A run of letters, which must be exactly one long to count as
        // an abbreviation segment.
        let mut letters = 0usize;
        loop {
            match chars.clone().next() {
                Some(c) if c.is_alphabetic() => {
                    chars.next();
                    letters += 1;
                }
                _ => break,
            }
        }
        if letters == 0 {
            // A period straight after another period, or after
            // punctuation: not the letter/period alternation we want.
            return saw_any;
        }
        if letters > 1 {
            // "end." — a whole word before the period, so a real
            // sentence end.
            return false;
        }
        saw_any = true;
        // Each single letter must itself be preceded by a period for
        // the alternation to continue.
        match chars.next() {
            Some('.') => {}
            _ => return saw_any,
        }
    }
}

/// Whether a sentence can end with `c`, for a full stop after it (the
/// double-space full stop's): a letter or a digit, a mark that ends a
/// letter (Hindi's nukta, a vowel sign), a closing bracket or quotation
/// mark, `%` and `+`, or an emoji. Not whitespace, nor punctuation that
/// ends a sentence already or continues one (`.` `,` `:` `-`).
#[must_use]
pub fn can_end_sentence(c: char) -> bool {
    c.is_alphanumeric()
        || unicode_normalization::char::is_combining_mark(c)
        || matches!(
            c,
            ')' | ']' | '}' | '"' | '\'' | '%' | '+' | '\u{2019}' | '\u{201D}' | '»' | '›'
        )
        // The emoji planes' pictographs.
        || ('\u{1F000}'..='\u{1FAFF}').contains(&c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sentence_ends_with_a_word_not_with_its_punctuation() {
        for c in [
            'a', 'Z', '7', 'é', 'ж', 'ب', 'क', '\u{93C}', '\u{94B}', ')', '"', '”', '’', '%', '😀',
        ] {
            assert!(can_end_sentence(c), "{c:?}");
        }
        for c in [
            ' ', '\n', '.', ',', ':', ';', '?', '!', '-', '(', '\u{964}', '\u{6D4}',
        ] {
            assert!(!can_end_sentence(c), "{c:?}");
        }
    }

    #[test]
    fn an_empty_field_capitalises() {
        assert!(should_capitalise(""));
        assert!(should_capitalise("   "));
    }

    #[test]
    fn mid_sentence_does_not() {
        assert!(!should_capitalise("hello"));
        assert!(!should_capitalise("hello "));
        assert!(!should_capitalise("hello wor"));
    }

    #[test]
    fn after_a_sentence_terminator_and_a_space_it_does() {
        assert!(should_capitalise("Hello. "));
        assert!(should_capitalise("Really? "));
        assert!(should_capitalise("Stop! "));
        assert!(should_capitalise("Hello.  "), "two spaces still counts");
    }

    #[test]
    fn a_terminator_with_no_space_does_not() {
        // Still mid-token: the user typed "Hi." and the next character
        // belongs to the same run, not a new sentence.
        assert!(!should_capitalise("Hi."));
        assert!(!should_capitalise("what?"));
    }

    #[test]
    fn opening_punctuation_is_skipped() {
        // A quote is skipped, but what is *behind* it still decides.
        // After a comma the sentence is still running, so no capital.
        assert!(
            !should_capitalise("He said, \""),
            "a comma is not a sentence end"
        );
        assert!(should_capitalise("He said. \""), "a period is");
        assert!(
            should_capitalise("("),
            "a bare opening paren is still a start"
        );
        assert!(should_capitalise("Hello. ("));
        assert!(!should_capitalise("hello ("), "still mid-sentence");
    }

    #[test]
    fn abbreviations_do_not_capitalise() {
        // The classic auto-caps annoyance: "I live in the U.S. and…"
        assert!(!should_capitalise("I live in the U.S. "));
        assert!(!should_capitalise("e.g. "));
        assert!(!should_capitalise("a.m. "));
    }

    #[test]
    fn a_real_sentence_end_still_capitalises_after_an_abbreviation() {
        // "…in the U.S. It was" — here the period follows a whole word,
        // so it is a sentence end even though an abbreviation appears
        // earlier in the text.
        assert!(should_capitalise("I live in the U.S. It was good. "));
    }

    #[test]
    fn a_word_before_the_period_is_a_sentence_end() {
        assert!(should_capitalise("the end. "));
        assert!(should_capitalise("Mr Smith went home. "));
    }

    #[test]
    fn newlines_count_as_whitespace() {
        assert!(should_capitalise("Done.\n"));
        assert!(should_capitalise("\n"));
    }

    #[test]
    fn non_latin_text_is_left_alone_by_the_abbreviation_rule() {
        // The rule keys off alphabetic runs, so scripts without case
        // still behave sensibly: a terminator plus space capitalises,
        // which for a caseless script is a no-op the caller applies.
        assert!(should_capitalise("こんにちは. "));
        assert!(!should_capitalise("こんにちは"));
    }
}
