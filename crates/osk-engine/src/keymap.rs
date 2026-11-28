//! What the platform's keymap types: which key, with or without Shift,
//! types a character, and what a key types. The keyboard's keys mostly
//! name key codes (`KeyOutput::Keycode`), so the characters they type,
//! the ones a word committed key by key needs, and the ones prediction
//! observes are all read through it.
//!
//! The platform reads its keymap (the daemon through xkb) and hands the
//! engine the tables ([`crate::Engine::set_keymap`]); until it does, a US
//! QWERTY one is assumed.

use std::collections::HashMap;

/// A keymap's characters, both ways.
#[derive(Debug, Default, Clone)]
pub struct Keymap {
    chars: HashMap<(u32, bool), char>,
    keys: HashMap<char, (u32, bool)>,
}

impl Keymap {
    /// The keymap that types `entries`: what each key (evdev code, and
    /// whether with Shift) types, in the order a character typed by
    /// several keys should be typed by: the first of them.
    pub fn from_entries(entries: impl IntoIterator<Item = ((u32, bool), char)>) -> Self {
        let mut out = Self::default();
        for (key, c) in entries {
            out.chars.insert(key, c);
            out.keys.entry(c).or_insert(key);
        }
        out
    }

    /// The key, and whether with Shift, that types `c`.
    #[must_use]
    pub fn key_of(&self, c: char) -> Option<(u32, bool)> {
        self.keys.get(&c).copied()
    }

    /// What the key `code` (evdev, no +8) types, with or without Shift.
    #[must_use]
    pub fn char_of(&self, code: u32, shift: bool) -> Option<char> {
        self.chars.get(&(code, shift)).copied()
    }
}

/// Map a US-xkb evdev keycode (no +8 offset) back to the ASCII char it
/// produces at the given shift state. Used by the prediction strip to
/// observe what the user typed via the virtual-keyboard path, since
/// that's the only channel when no IM-v2 session is active. Non-text
/// keys (backspace, enter, etc.) return None.
#[must_use]
pub fn evdev_to_ascii(code: u32, shift: bool) -> Option<char> {
    let (lo, up) = match code {
        16 => ('q', 'Q'),
        17 => ('w', 'W'),
        18 => ('e', 'E'),
        19 => ('r', 'R'),
        20 => ('t', 'T'),
        21 => ('y', 'Y'),
        22 => ('u', 'U'),
        23 => ('i', 'I'),
        24 => ('o', 'O'),
        25 => ('p', 'P'),
        30 => ('a', 'A'),
        31 => ('s', 'S'),
        32 => ('d', 'D'),
        33 => ('f', 'F'),
        34 => ('g', 'G'),
        35 => ('h', 'H'),
        36 => ('j', 'J'),
        37 => ('k', 'K'),
        38 => ('l', 'L'),
        44 => ('z', 'Z'),
        45 => ('x', 'X'),
        46 => ('c', 'C'),
        47 => ('v', 'V'),
        48 => ('b', 'B'),
        49 => ('n', 'N'),
        50 => ('m', 'M'),
        57 => (' ', ' '),
        _ => return None,
    };
    Some(if shift { up } else { lo })
}

/// Map an ASCII character to an evdev keycode + shift requirement. Covers
/// the characters the e2e scenarios use: letters, digits, space, newline,
/// common punctuation. Returns `None` for anything outside this set — the
/// caller logs a warning and skips.
#[must_use]
pub fn ascii_to_evdev(c: char) -> Option<(u32, bool)> {
    // Lowercase letters a..z → evdev codes, in alphabetical order.
    const LETTERS: [u32; 26] = [
        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17,
        45, 21, 44,
    ];
    match c {
        'a'..='z' => Some((LETTERS[c as usize - 'a' as usize], false)),
        'A'..='Z' => Some((LETTERS[c as usize - 'A' as usize], true)),
        '1'..='9' => Some((1 + (c as u32 - '0' as u32), false)),
        '0' => Some((11, false)),
        ' ' => Some((57, false)),
        '\n' => Some((28, false)),
        '\t' => Some((15, false)),
        '.' => Some((52, false)),
        ',' => Some((51, false)),
        '/' => Some((53, false)),
        ';' => Some((39, false)),
        '\'' => Some((40, false)),
        '-' => Some((12, false)),
        '=' => Some((13, false)),
        '[' => Some((26, false)),
        ']' => Some((27, false)),
        '\\' => Some((43, false)),
        '`' => Some((41, false)),
        '@' => Some((3, true)),  // Shift-2
        '!' => Some((2, true)),  // Shift-1
        '#' => Some((4, true)),  // Shift-3
        '$' => Some((5, true)),  // Shift-4
        '%' => Some((6, true)),  // Shift-5
        '^' => Some((7, true)),  // Shift-6
        '&' => Some((8, true)),  // Shift-7
        '*' => Some((9, true)),  // Shift-8
        '(' => Some((10, true)), // Shift-9
        ')' => Some((11, true)), // Shift-0
        '_' => Some((12, true)), // Shift--
        '+' => Some((13, true)), // Shift-=
        '{' => Some((26, true)), // Shift-[
        '}' => Some((27, true)), // Shift-]
        '|' => Some((43, true)), // Shift-\
        ':' => Some((39, true)), // Shift-;
        '"' => Some((40, true)), // Shift-'
        '<' => Some((51, true)), // Shift-,
        '>' => Some((52, true)), // Shift-.
        '?' => Some((53, true)), // Shift-/
        '~' => Some((41, true)), // Shift-`
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- evdev_to_ascii ------------------------------------------------

    #[test]
    fn evdev_letters_decode_in_both_cases() {
        assert_eq!(evdev_to_ascii(16, false), Some('q'));
        assert_eq!(evdev_to_ascii(16, true), Some('Q'));
        assert_eq!(evdev_to_ascii(30, false), Some('a'));
        assert_eq!(evdev_to_ascii(30, true), Some('A'));
        assert_eq!(evdev_to_ascii(44, false), Some('z'));
        assert_eq!(evdev_to_ascii(44, true), Some('Z'));
    }

    #[test]
    fn space_is_the_same_character_shifted_or_not() {
        assert_eq!(evdev_to_ascii(57, false), Some(' '));
        assert_eq!(evdev_to_ascii(57, true), Some(' '));
    }

    #[test]
    fn keys_outside_the_table_decode_to_nothing() {
        // The table feeds the CJK composer under `physical-keyboard`; a
        // wrong char here is a wrong syllable, so unknown must stay None
        // rather than guessing.
        for code in [
            0, 1,  /* esc */
            15, /* tab */
            28, /* enter */
            9999,
        ] {
            assert_eq!(evdev_to_ascii(code, false), None, "code {code}");
        }
    }

    #[test]
    fn the_letter_table_is_a_bijection() {
        // A duplicated keycode arm is unreachable and a duplicated letter
        // means two keys type the same thing — both are silent.
        let mut seen = std::collections::BTreeSet::new();
        for code in 0..=127 {
            if let Some(c) = evdev_to_ascii(code, false) {
                assert!(seen.insert(c), "{c:?} produced by two keycodes");
            }
        }
        assert_eq!(seen.len(), 27, "26 letters + space");
    }
}
