//! Languages each writer spells as they choose: Hindi typed in Latin
//! letters (Hinglish, `hi-Latn`), where one word is written `mein` and
//! `men`, `ki` and `kii`, `jahan` and `jahaan`, `bhasha` and `bhasa`. A
//! word typed in one of its spellings is not misspelt, so autocorrect does
//! not change it into another ([`super::Dictionary::respells`]); the strip
//! still offers the commoner one.

/// Whether `other` is only another spelling of `typed` in `lang`.
#[must_use]
pub fn respells(lang: &str, typed: &str, other: &str) -> bool {
    lang == "hi-Latn" && typed != other && skeleton(typed) == skeleton(other)
}

/// A Hinglish spelling's consonants, as its writers all write them: in
/// lower case, without its vowels (a e i o u, and y), without the h after
/// a consonant (bh, kh, th, and sh: aspiration written or not), a letter
/// doubled once, and w as v.
fn skeleton(word: &str) -> String {
    let vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let mut out = String::new();
    let mut prev: Option<char> = None;
    for c in word.chars().flat_map(char::to_lowercase) {
        let before = prev.replace(c);
        if vowel(c) || !c.is_alphabetic() {
            continue;
        }
        if c == 'h' && before.is_some_and(|p| p.is_alphabetic() && !vowel(p)) {
            continue;
        }
        if before == Some(c) {
            continue;
        }
        out.push(if c == 'w' { 'v' } else { c });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hinglish_spellings_of_one_word_are_one() {
        for (a, b) in [
            ("men", "mein"),
            ("kii", "ki"),
            ("jahaan", "jahan"),
            ("bhasa", "bhasha"),
            ("paas", "pass"),
            ("eak", "ek"),
            ("lie", "liye"),
            ("prakruti", "prakriti"),
        ] {
            assert!(respells("hi-Latn", a, b), "{a} {b}");
        }
        // Other words, whose consonants differ, are corrected as before.
        for (a, b) in [("rekha", "dekha"), ("gai", "hai"), ("nahim", "nahin")] {
            assert!(!respells("hi-Latn", a, b), "{a} {b}");
        }
        // Only Hinglish; a word is no respelling of itself.
        assert!(!respells("en", "colour", "color"));
        assert!(!respells("hi-Latn", "ki", "ki"));
    }
}
