//! Amharic / Tigrinya Ge'ez (Ethiopic) composer — phonetic Latin → fidel.
//!
//! Ge'ez is an abugida: each of ~30 base consonants has seven vowel
//! "orders", laid out contiguously in the Unicode Ethiopic block as
//! `base + 0..=6`:
//!
//! | offset | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
//! |--------|---|---|---|---|---|---|---|
//! | vowel  | ä | u | i | a | e | ə | o |
//! | `h`    | ሀ | ሁ | ሂ | ሃ | ሄ | ህ | ሆ |
//!
//! Input is the common SERA-style transliteration a phone user already
//! knows: a consonant key sets the pending fidel, a following vowel key
//! picks its order, and a consonant with *no* vowel before the next
//! consonant / space takes the 6th (vowelless, `ə`) order — so `selam`
//! (s·e l·a m) → ሰላም. A vowel with no pending consonant rides the አ
//! carrier (`a` → ኣ). Two-letter consonants (`sh ch ny zh ts`) are matched
//! greedily.
//!
//! **The sixth order.** A capital `I` is the 6th order, as SERA writes it:
//! alone it is the carrier's, እ (`InE` → እኔ), which nothing else types,
//! and after a consonant it keeps the consonant bare before a vowel of its
//! own (`sIIl` → ስእል).
//!
//! **Homophone disambiguation.** Amharic writes several fidel families that
//! sound identical — the "four h's" (ሀ ሐ ኀ), "two s's" (ሰ ሠ), "two ts's"
//! (ጸ ፀ), and the glottal/pharyngeal pair (አ ዐ). A phonetic key can only
//! pick one by default (the most common), so the composer additionally
//! surfaces the family as a **candidate bar**: after a syllable whose
//! consonant has homophones, `candidates` lists the same syllable in each
//! family member, and `feed_candidate(i)` swaps the just-typed syllable for
//! the chosen one — the mechanism Pinyin/Zhuyin use. This is what lets you
//! spell a word with its correct-but-rarer fidel.
//!
//! **Labiovelars.** The `Cʷ` series (ኰ ጐ ቈ …) is reached by `Cw` + vowel:
//! `kwa` → ኳ, `gwi` → ጒ. These rows are irregular (only ä/i/a/e/ə, no
//! u/o), so they use a dedicated offset table.
//!
//! Tigrinya shares this composer and reaches its distinctive letters via
//! digraphs: `hh` → ሐ (pharyngeal ḥ), `qh` → ቐ (ejective q̈), `x` → ኸ
//! (ḵ, Kxa) — each a full seven-order row; `qhw` and `xw` reach their
//! labiovelar rows (ቘ, ዀ) as `kw` does.
//!
//! **Capitals.** A capital letter is the key with Shift, whether or not
//! the platform says Shift is held (an on-screen keyboard's Shift view
//! types capitals): `E` is the 5th order, and as in SERA the ejectives are
//! the capitals of their plain consonants — `T` → ጠ (ṭ), `C` → ጨ (č̣), `P`
//! → ጰ (p̣), `S` → ጸ (ṣ, as `ts`) — and `D` → ዸ (ḍ, Oromo's and Gedeo's).
//! A capital `A` with no consonant before it is ኧ (the glottal wa).
//! Without them Amharic's ጠ ጨ ጰ rows could not be typed at all.
//!
//! **-wa forms.** `Cwa` is the consonant's labialised `a` where its row has
//! one at the eighth place (`lwa` → ሏ, `bwa` → ቧ, `Twa` → ጧ, `swa` → ሷ);
//! with another vowel, or none, it is the consonant and a `w` syllable
//! (`lwi` → ልዊ). A homophone family is offered for it only where each
//! member has the form (ሷ ሧ; not ጿ, whose ፀ row has none).
//!
//! **Sebat Bet Gurage.** Its keyboard has two keys no other Ge'ez keyboard
//! has, IPA's ʷ and ʸ. ʷ after m b f p is the labialised bilabial, Ethiopic
//! Supplement's Sebatbeit row (`mʷe` → ᎀ, `mʷi` → ᎁ, `mʷE` → ᎂ, `mʷ` → ᎃ;
//! `mʷa` is the row's eighth place, ሟ, as `mwa` is), and anywhere else a
//! `w`. ʸ after q k x g is the palatalised velar, Ethiopic Extended's
//! seven-order row (`kʸa` → ⷋ), and anywhere else a `y`. Amharic's `mwe`
//! stays ምወ and its `kya` ክያ.
//!
//! **Words from the lexicon.** Given its language's lexicon
//! (`predict/<lang>.fst`: Amharic's, Tigrinya's), the strip offers the
//! words the syllables typed begin, likeliest first: in whichever of their
//! homophones' rows the lexicon spells them (`sa` offers words in ሳ and in
//! ሣ alike), with the pending consonant at any order of its row (`sel`
//! offers ሰላም), and with the language's n-grams, ranked after the word
//! written before (`osk_data::translit::log_prob_after`). A pick types the
//! word and a space. Where the last syllable has homophones, the strip's
//! last slot is the one it cycles to (ሃ → ሓ → ኃ → ሃ), a tap swapping it in.
//! Space types the word as composed. Without a lexicon the strip is the
//! last syllable's homophones, as above.
//!
//! **The next word.** With its n-grams too, once a word is done with a
//! space (Space, or a pick), the strip offers the words likeliest next
//! after the last two written, before a key, as a keyboard without a
//! composer offers them; a pick types it and a space, and offers again.
//! After a sentence's end and the space after it, it offers the words that
//! start sentences. Nothing is offered glued on (after `፣` with no space
//! yet), nor once the text changed behind the composer (Backspace with
//! nothing composed, [`Ime::lose_context`]).
//!
//! **Backspace** while composing takes the last fidel shown: the pending
//! consonant (with its `w`, ʷ or ʸ), else the last syllable.
//!
//! Remaining scope: the rarer homophone rows beyond the families above,
//! and Bench's Ethiopic Extended rows (ⶠ ⶨ ⶰ ⶸ), are not keyed; the
//! *rendering* they need is already handled by the shaping engine.

use std::collections::HashMap;
use std::sync::Arc;

use osk_data::translit::log_prob_after;

use super::written::Written;
use super::{Ime, ImeResponse, KeyEvent};
use crate::prediction::{Dictionary, NgramModel};

/// How many words the strip shows: three, or two beside the homophone the
/// last syllable cycles to.
const WORDS: usize = 3;
/// How many spellings of the syllables typed are looked up, at most.
const SPELLINGS: usize = 32;
/// How many words each spelling puts forward to be ranked.
const PER_SPELLING: usize = 6;
/// What ends a sentence, and with it what the next word follows.
const SENTENCE_ENDS: [char; 7] = ['.', '!', '?', '\n', '።', '፧', '፨'];

/// `ETHIOPIC SYLLABLE GLOTTAL A` (አ) — the carrier for standalone vowels.
const CARRIER: u32 = 0x12A0;
/// 6th-order offset (`ə`, vowelless) — what a bare consonant commits as.
const BARE_OFFSET: u32 = 5;

// Homophone families — fidels that share a phonetic value. The first entry
// is the default (what composes inline), so it must equal `cons_base`'s
// value for that key. `feed_candidate` swaps among them.
const HOM_H: [u32; 3] = [0x1200, 0x1210, 0x1280]; // ሀ ሐ ኀ  (/h/)
const HOM_HH: [u32; 3] = [0x1210, 0x1200, 0x1280]; // ሐ first (Tigrinya ḥ)
const HOM_S: [u32; 2] = [0x1230, 0x1220]; // ሰ ሠ
const HOM_TS: [u32; 2] = [0x1338, 0x1340]; // ጸ ፀ
const HOM_GLOTTAL: [u32; 2] = [CARRIER, 0x12D0]; // አ ዐ (glottal / pharyngeal)

/// The homophone family for a consonant key, default first, or `None` if it
/// has no homophones (most consonants).
fn homophones(cons: &str) -> Option<&'static [u32]> {
    Some(match cons {
        "h" => &HOM_H,
        "hh" => &HOM_HH,
        "s" => &HOM_S,
        "ts" | "S" => &HOM_TS,
        _ => return None,
    })
}

/// Base (1st-order, `ä`) fidel codepoint for a Latin consonant or the five
/// two-letter consonants. Verified against `unicodedata`.
fn cons_base(s: &str) -> Option<u32> {
    Some(match s {
        "h" => 0x1200,        // ሀ
        "l" => 0x1208,        // ለ
        "m" => 0x1218,        // መ
        "r" => 0x1228,        // ረ
        "s" => 0x1230,        // ሰ
        "q" => 0x1240,        // ቀ
        "b" => 0x1260,        // በ
        "v" => 0x1268,        // ቨ
        "t" => 0x1270,        // ተ
        "c" | "ch" => 0x1278, // ቸ (ča) — `c` and the digraph `ch` share it
        "n" => 0x1290,        // ነ
        "k" => 0x12A8,        // ከ
        "w" => 0x12C8,        // ወ
        "z" => 0x12D8,        // ዘ
        "y" => 0x12E8,        // የ
        "d" => 0x12F0,        // ደ
        "j" => 0x1300,        // ጀ
        "g" => 0x1308,        // ገ
        "f" => 0x1348,        // ፈ
        "p" => 0x1350,        // ፐ
        "x" => 0x12B8,        // ኸ (ḵ/x, Kxa) — distinctively Tigrinya
        // two-letter consonants
        "sh" => 0x1238, // ሸ
        "ny" => 0x1298, // ኘ
        "zh" => 0x12E0, // ዠ
        "ts" => 0x1338, // ጸ
        // Tigrinya-distinctive fidels (valid Amharic ones too), reached via
        // unambiguous digraphs so they don't shadow the base consonants:
        "hh" => 0x1210, // ሐ (pharyngeal ḥ, Ḥäwt)
        "qh" => 0x1250, // ቐ (ejective q̈, Qhäf) — iconic to Tigrinya
        _ => return None,
    })
}

/// Base (1st-order) fidel for a capital letter that names a consonant of
/// its own, as SERA's capitals do: the ejectives, and ḍ.
fn capital_base(c: char) -> Option<u32> {
    Some(match c {
        'T' => 0x1320, // ጠ ṭ
        'C' => 0x1328, // ጨ č̣
        'P' => 0x1330, // ጰ p̣
        'S' => 0x1338, // ጸ ṣ (as `ts`)
        'D' => 0x12F8, // ዸ ḍ
        _ => return None,
    })
}

/// Labiovelar (`Cʷ`) base (`wä`-order) for the consonants that have one.
fn labiovelar_base(cons: &str) -> Option<u32> {
    Some(match cons {
        "q" => 0x1248,  // ቈ  qʷ
        "h" => 0x1288,  // ኈ  hʷ (the ኀ series)
        "k" => 0x12B0,  // ኰ  kʷ
        "g" => 0x1310,  // ጐ  gʷ
        "qh" => 0x1258, // ቘ  q̈ʷ (Tigrinya)
        "x" => 0x12C0,  // ዀ  ḵʷ
        _ => return None,
    })
}

/// The `w` row, whose syllable follows a consonant that has no -wa form
/// for the vowel typed (`lwi` → ልዊ).
const W_BASE: u32 = 0x12C8;
/// The eighth place of a row: its labialised `a` (ሏ), where it has one.
const WA_OFFSET: u32 = 7;

/// Whether the row at `base` has a labialised `a` at its eighth place
/// (ለ → ሏ). Those with a labiovelar row (ቀ ከ ገ, ኀ) and የ ወ ሀ ፀ have an
/// `oa` syllable there instead, and ቐ ኸ ዐ nothing.
fn wa_slot(base: u32) -> bool {
    matches!(
        base,
        0x1208 | 0x1210 | 0x1218 | 0x1220 | 0x1228 | 0x1230 | 0x1238 // ለ ሐ መ ሠ ረ ሰ ሸ
            | 0x1260 | 0x1268 | 0x1270 | 0x1278 | 0x1290 | 0x1298 // በ ቨ ተ ቸ ነ ኘ
            | 0x12A0 | 0x12D8 | 0x12E0 | 0x12F0 | 0x12F8 | 0x1300 // አ ዘ ዠ ደ ዸ ጀ
            | 0x1318 | 0x1320 | 0x1328 | 0x1330 | 0x1338 | 0x1348 | 0x1350 // ጘ ጠ ጨ ጰ ጸ ፈ ፐ
    )
}

/// A homophone family, offered for a -wa syllable only where every member
/// has the form (ሷ ሧ, not ጿ ፇ: ፀ's eighth place is an `oa`).
fn wa_family(family: Option<&'static [u32]>) -> Option<&'static [u32]> {
    family.filter(|f| f.iter().all(|&b| wa_slot(b)))
}

/// The key Sebat Bet Gurage's keyboard types after a consonant it
/// labialises (IPA's ʷ).
const LABIALISED: char = '\u{02B7}';
/// The key it types after a velar it palatalises (IPA's ʸ).
const PALATALISED: char = '\u{02B8}';

/// Ethiopic Supplement's Sebatbeit row for a bilabial typed with ʷ: `wä`,
/// `wi`, `we` and `wə` at `base + 0..=3`.
fn sebatbeit_base(cons: &str) -> Option<u32> {
    Some(match cons {
        "m" => 0x1380, // ᎀ mʷä
        "b" => 0x1384, // ᎄ bʷä
        "f" => 0x1388, // ᎈ fʷä
        "p" => 0x138C, // ᎌ pʷä
        _ => return None,
    })
}

/// Vowel offset within a Sebatbeit row. Its `a` is the plain row's eighth
/// place (ሟ), and it has no `u` or `o`.
fn sebatbeit_offset(c: char, shift: bool) -> Option<u32> {
    Some(match c {
        'e' if shift => 2,              // e (ᎂ)
        'e' => 0,                       // ä (ᎀ)
        'i' if shift => SEBATBEIT_BARE, // ə (ᎃ)
        'i' => 1,                       // i (ᎁ)
        _ => return None,
    })
}

/// A Sebatbeit row's `wə` (ᎃ): what a bilabial with ʷ commits as bare.
const SEBATBEIT_BARE: u32 = 3;

/// Ethiopic Extended's palatalised row for a velar typed with ʸ, its seven
/// orders as a plain row's.
fn palatal_base(cons: &str) -> Option<u32> {
    Some(match cons {
        "q" => 0x2DC0, // ⷀ qʸä
        "k" => 0x2DC8, // ⷈ kʸä
        "x" => 0x2DD0, // ⷐ xʸä
        "g" => 0x2DD8, // ⷘ gʸä
        _ => return None,
    })
}

/// What followed the pending consonant's key, which picks its row.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Mark {
    /// Nothing: the consonant's own row.
    #[default]
    None,
    /// A `w` after a consonant with a labiovelar row (ቈ ኰ ጐ …).
    Labio,
    /// A `w` after a consonant whose row has a -wa form: an `a` next makes
    /// it (ሏ); anything else, the consonant and a `w`.
    Wa,
    /// ʷ after a bilabial: its Sebatbeit row (ᎀ ᎄ ᎈ ᎌ).
    Sebatbeit,
    /// ʸ after a velar: its palatalised row (ⷀ ⷈ ⷐ ⷘ).
    Palatal,
}

/// Vowel key → order offset within a fidel row. Shift picks the 5th order
/// (`e`, as in "bet"), distinguishing it from the 1st order (`ä`).
fn vowel_offset(c: char, shift: bool) -> Option<u32> {
    Some(match c {
        'e' => {
            if shift {
                4 // e (5th)
            } else {
                0 // ä (1st)
            }
        }
        'u' => 1,          // u (2nd)
        'i' if shift => 5, // ə (6th): SERA's I
        'i' => 2,          // i (3rd)
        'a' => 3,          // a (4th)
        'o' => 6,          // o (7th)
        _ => return None,
    })
}

/// Vowel offset within a labiovelar row (irregular: ä/i/a/e/ə only, at
/// `base + {0,2,3,4,5}`; there is no labiovelar `u`/`o`).
fn labiovelar_offset(c: char, shift: bool) -> Option<u32> {
    Some(match c {
        'e' if shift => 4, // e (we)
        'e' => 0,          // ä (wä)
        'i' if shift => 5, // ə (wə)
        'i' => 2,          // i (wi)
        'a' => 3,          // a (waa)
        _ => return None,
    })
}

fn fidel(base: u32, offset: u32) -> char {
    char::from_u32(base + offset).unwrap_or('\u{fffd}')
}

/// The keys of a row's consonant, as the composer reads them (ቸ as `c`, ጸ
/// as `ts`, the ejectives as SERA's capitals), and the taps on the strip's
/// last slot that take its family's first row to it (ሠ: `s` and one, ኀ:
/// `h` and two); the carrier's (አ's) keys are none.
fn row_keys(row: u32) -> Option<(String, usize)> {
    const KEYS: [&str; 27] = [
        "h", "l", "m", "r", "s", "q", "b", "v", "t", "c", "n", "k", "w", "z", "y", "d", "j", "g",
        "f", "p", "x", "sh", "ny", "zh", "ts", "hh", "qh",
    ];
    match row {
        0x1220 => return Some(("s".into(), 1)),
        0x1280 => return Some(("h".into(), 2)),
        0x1340 => return Some(("ts".into(), 1)),
        CARRIER => return Some((String::new(), 0)),
        0x12D0 => return Some((String::new(), 1)),
        _ => {}
    }
    if let Some(k) = KEYS.iter().find(|k| cons_base(k) == Some(row)) {
        return Some(((*k).to_string(), 0));
    }
    ['T', 'C', 'P', 'D']
        .into_iter()
        .find(|&c| capital_base(c) == Some(row))
        .map(|c| (c.to_string(), 0))
}

/// The row a consonant's keys type: its letters' or its capital's.
fn typed_row(cons: &str) -> Option<u32> {
    cons_base(cons).or_else(|| cons.chars().next().and_then(capital_base))
}

/// One syllable's keys: its consonant's (with `w`, ʷ or ʸ after it), its
/// vowel's (none for a bare one), the taps a homophone's row takes, and
/// what follows its consonant, which says what a key after it joins.
struct SyllableKeys {
    cons: String,
    vowel: &'static str,
    cycles: usize,
    mark: Mark,
}

/// The keys that type `syllable` ([`SyllableKeys`]), or `None` for one the
/// composer has none for.
fn syllable_keys(syllable: char) -> Option<SyllableKeys> {
    const VOWELS: [&str; 7] = ["e", "u", "i", "a", "E", "", "o"];
    let keys = |cons: String, vowel, cycles, mark| SyllableKeys {
        cons,
        vowel,
        cycles,
        mark,
    };
    let cp = u32::from(syllable);
    if (0x1380..=0x138F).contains(&cp) {
        let cons = ["m", "b", "f", "p"][((cp - 0x1380) / 4) as usize];
        let vowel = ["e", "i", "E", ""][((cp - 0x1380) % 4) as usize];
        return Some(keys(
            format!("{cons}{LABIALISED}"),
            vowel,
            0,
            Mark::Sebatbeit,
        ));
    }
    if (0x2DC0..=0x2DDE).contains(&cp) && (cp - 0x2DC0) % 8 < 7 {
        let cons = ["q", "k", "x", "g"][((cp - 0x2DC0) / 8) as usize];
        let vowel = VOWELS[((cp - 0x2DC0) % 8) as usize];
        return Some(keys(
            format!("{cons}{PALATALISED}"),
            vowel,
            0,
            Mark::Palatal,
        ));
    }
    if !(0x1200..0x1360).contains(&cp) {
        return None;
    }
    let order = (cp - 0x1200) % 8;
    let row = cp - order;
    // A labiovelar row: its consonant and a w, then ä, i, a, e or bare.
    if let Some(cons) = ["q", "qh", "h", "k", "x", "g"]
        .into_iter()
        .find(|c| labiovelar_base(c) == Some(row))
    {
        let vowel = match order {
            0 => "e",
            2 => "i",
            3 => "a",
            4 => "E",
            5 => "",
            _ => return None,
        };
        return Some(keys(format!("{cons}w"), vowel, 0, Mark::Labio));
    }
    let (cons, cycles) = row_keys(row)?;
    if cons.is_empty() {
        // The carrier: its vowel alone, the 6th order I and ኧ A.
        let vowel = ["e", "u", "i", "a", "E", "I", "o", "A"][order as usize];
        return Some(keys(cons, vowel, cycles, Mark::None));
    }
    if order == WA_OFFSET {
        // The -wa form, where the row the keys type has one, and a tap
        // takes it to its homophone's only where that has one too.
        let cycles_ok =
            cycles == 0 || homophones(&cons).is_some_and(|f| f.iter().all(|&b| wa_slot(b)));
        let has = typed_row(&cons).is_some_and(wa_slot) && cycles_ok;
        return has.then(|| keys(cons, "wa", cycles, Mark::Wa));
    }
    Some(keys(cons, VOWELS[order as usize], cycles, Mark::None))
}

/// Whether `next`, the key after a bare syllable's, would join it (a vowel
/// be its order, `w` make its labiovelar or -wa form, `h` after `s` ሸ), so
/// that the bare syllable is typed with SERA's `I`.
fn joins(bare: &SyllableKeys, next: char) -> bool {
    let lc = next.to_ascii_lowercase();
    if vowel_offset(lc, false).is_some() {
        return true;
    }
    if bare.mark != Mark::None {
        return false;
    }
    let cons = bare.cons.as_str();
    let labialises = labiovelar_base(cons).is_some() || typed_row(cons).is_some_and(wa_slot);
    match next {
        LABIALISED => sebatbeit_base(cons).is_some() || labialises,
        PALATALISED => palatal_base(cons).is_some(),
        'w' | 'W' => labialises,
        _ if lc.is_ascii_alphabetic() => cons_base(&format!("{cons}{lc}")).is_some(),
        _ => false,
    }
}

/// `word` with each syllable of a homophone's row in its family's first
/// row, as the composer types it before a tap on the strip's last slot.
fn plain_spelling(word: &str) -> String {
    word.chars()
        .map(|c| {
            let cp = u32::from(c);
            if !(0x1200..0x1380).contains(&cp) {
                return c;
            }
            let order = (cp - 0x1200) % 8;
            let base = cp - order;
            let family = [&HOM_H[..], &HOM_S[..], &HOM_TS[..], &HOM_GLOTTAL[..]]
                .into_iter()
                .find(|f| f.contains(&base));
            match family {
                Some(f) if order < WA_OFFSET || f.iter().all(|&b| wa_slot(b)) => fidel(f[0], order),
                _ => c,
            }
        })
        .collect()
}

/// The keys that type `word` through the composer, as SERA writes it (a
/// bare syllable with `I` where the next key would join it: `sIIl` ስእል),
/// and the taps on the strip's last slot its syllables in a homophone's
/// row take besides (ሠ one, ኀ two): what eval-predict types a Ge'ez
/// keyboard's held-out words with. `None` for a word the composer has no
/// keys for, or would compose otherwise.
#[must_use]
pub fn keys_for(word: &str) -> Option<(String, usize)> {
    let syllables: Vec<SyllableKeys> = word.chars().map(syllable_keys).collect::<Option<_>>()?;
    if syllables.is_empty() {
        return None;
    }
    let mut keys = String::new();
    let mut cycles = 0;
    for (i, s) in syllables.iter().enumerate() {
        keys.push_str(&s.cons);
        let joined = s.vowel.is_empty()
            && syllables
                .get(i + 1)
                .and_then(|next| next.cons.chars().chain(next.vowel.chars()).next())
                .is_some_and(|first| joins(s, first));
        keys.push_str(if joined { "I" } else { s.vowel });
        cycles += s.cycles;
    }
    let mut composer = GeezComposer::new();
    composer.start();
    let mut typed = String::new();
    for ch in keys.chars() {
        let ev = KeyEvent {
            text: ch.to_string(),
            shift: false,
            time_ms: 0,
        };
        typed.extend(composer.feed_key(&ev).commit);
    }
    typed.extend(composer.finish().commit);
    (plain_spelling(&typed) == plain_spelling(word)).then_some((keys, cycles))
}

/// A resolved syllable, then the same order of its homophones' rows (ሳ:
/// ሳ ሣ), any of which the lexicon may spell a word with. The eighth place
/// is not one order across a family (ሷ, but ፇ), so it stands alone.
fn spellings_of(syllable: char) -> Vec<char> {
    let mut out = vec![syllable];
    let cp = u32::from(syllable);
    if !(0x1200..0x1380).contains(&cp) {
        return out;
    }
    let order = (cp - 0x1200) % 8;
    if order == WA_OFFSET {
        return out;
    }
    let base = cp - order;
    for family in [&HOM_H[..], &HOM_S[..], &HOM_TS[..], &HOM_GLOTTAL[..]] {
        if family.contains(&base) {
            out.extend(
                family
                    .iter()
                    .filter(|&&b| b != base)
                    .map(|&b| fidel(b, order)),
            );
        }
    }
    out
}

/// The last syllable pushed to `out`, if it carries a homophone family — the
/// anchor `feed_candidate` rewrites. All Ethiopic fidels are 3-byte UTF-8,
/// so a swap keeps every following byte offset valid.
#[derive(Debug, Clone, Copy)]
struct LastSyllable {
    /// Byte offset of the syllable's start within `out`.
    byte_start: usize,
    /// Vowel order of the syllable.
    offset: u32,
    /// Homophone bases, default first.
    family: &'static [u32],
}

/// Phonetic Ge'ez composer. See the module docs.
#[derive(Default)]
pub struct GeezComposer {
    /// Fidels resolved so far in the current word.
    out: String,
    /// Pending Latin consonant(s) awaiting a vowel (`""`, `"s"`, `"sh"`, …).
    cons: String,
    /// Base fidel for `cons`, if it names a consonant: of its labiovelar,
    /// Sebatbeit or palatalised row once `mark` says so.
    base: Option<u32>,
    /// What followed the pending consonant: a `w`, ʷ or ʸ.
    mark: Mark,
    /// Homophone anchor for the last resolved syllable (for `feed_candidate`).
    last: Option<LastSyllable>,
    /// What the strip offers: the last syllable's homophones, or, with a
    /// lexicon, its words and the homophone the last syllable cycles to.
    candidates: Vec<String>,
    /// The language's lexicon, whose words the strip offers.
    lexicon: Option<Box<dyn Dictionary>>,
    /// The words written last and the language's n-grams: the next word is
    /// ranked after them, and offered before a key.
    written: Written,
    /// The words among the strip's offers, before its homophone; with
    /// nothing composed, the next words offered.
    words: Vec<String>,
}

impl std::fmt::Debug for GeezComposer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeezComposer")
            .field("out", &self.out)
            .field("cons", &self.cons)
            .field("mark", &self.mark)
            .field("candidates", &self.candidates)
            .field("lexicon", &self.lexicon.is_some())
            .field("written", &self.written)
            .finish_non_exhaustive()
    }
}

impl GeezComposer {
    /// A fresh composer with no pending state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Offer the words of `lexicon`, the language's (`predict/<lang>.fst`),
    /// that the syllables typed begin ([module docs](self)).
    #[must_use]
    pub fn with_lexicon(mut self, lexicon: Box<dyn Dictionary>) -> Self {
        self.lexicon = Some(lexicon);
        self
    }

    /// Rank the words after the word written before them, by the
    /// language's n-grams (`predict/<lang>.ngram.bin`).
    #[must_use]
    pub fn with_ngrams(mut self, ngrams: Arc<NgramModel>) -> Self {
        self.written.set_ngrams(ngrams);
        self
    }

    /// Candidate bar (for the UI / tests).
    #[must_use]
    pub fn candidates(&self) -> &[String] {
        &self.candidates
    }

    /// The words among the strip's offers, which a pick types (the
    /// homophone in its last slot aside); with nothing composed, the next
    /// words offered.
    #[must_use]
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// The words before the caret, most recent last, `<s>` first at a
    /// sentence's start, which the n-grams rank the next word after and
    /// offer it from: what the composer remembers of its own commits, said
    /// by one that knows the text (eval-predict, the sentence's words). With
    /// nothing composed, the strip offers the next words at once.
    pub fn set_context(&mut self, words: &[&str]) {
        self.written.set(words);
        if !self.is_composing() {
            self.offer_next();
        }
    }

    /// Push a resolved syllable to `out`, recording its homophone family (if
    /// any) as the `feed_candidate` anchor. `family` is `None` for
    /// consonants/labiovelars without homophones.
    fn push_syllable(&mut self, default_base: u32, offset: u32, family: Option<&'static [u32]>) {
        let start = self.out.len();
        self.out.push(fidel(default_base, offset));
        self.last = match family {
            Some(f) if f.len() > 1 => Some(LastSyllable {
                byte_start: start,
                offset,
                family: f,
            }),
            _ => None,
        };
    }

    /// The pending consonant's bare (6th / ə) order: ᎃ's place in a
    /// Sebatbeit row, the sixth in any other.
    fn bare_offset(&self) -> u32 {
        if self.mark == Mark::Sebatbeit {
            SEBATBEIT_BARE
        } else {
            BARE_OFFSET
        }
    }

    /// Flush the pending consonant into `out` at its bare (6th / ə) order,
    /// tracking its homophone family so the bare form is selectable too.
    fn flush_pending(&mut self) {
        if let Some(b) = self.base {
            let fam = match self.mark {
                Mark::None | Mark::Wa => homophones(&self.cons),
                Mark::Labio | Mark::Sebatbeit | Mark::Palatal => None,
            };
            self.push_syllable(b, self.bare_offset(), fam);
            if self.mark == Mark::Wa {
                // `lw` and no vowel: ልው.
                self.push_syllable(W_BASE, BARE_OFFSET, None);
            }
        }
        self.cons.clear();
        self.base = None;
        self.mark = Mark::None;
    }

    /// The word as composed: the resolved syllables and the pending
    /// consonant at its bare form, what commits if no vowel follows.
    fn preedit_text(&self) -> String {
        let mut s = self.out.clone();
        if let Some(b) = self.base {
            s.push(fidel(b, self.bare_offset()));
            if self.mark == Mark::Wa {
                s.push(fidel(W_BASE, BARE_OFFSET));
            }
        }
        s
    }

    /// Preedit = the word as composed, plus the strip's offers.
    fn composing(&mut self) -> ImeResponse {
        self.offer();
        let s = self.preedit_text();
        let preedit = if s.is_empty() {
            None
        } else {
            let end = s.len();
            Some((s, end, end))
        };
        ImeResponse {
            preedit,
            commit: None,
            candidates: self.candidates.clone(),
            grab_keys: true,
        }
    }

    /// What the strip offers ([module docs](self)): without a lexicon the
    /// last syllable's homophones; with one its words, and the homophone
    /// the last syllable cycles to.
    fn offer(&mut self) {
        if self.lexicon.is_none() {
            self.words.clear();
            self.candidates = self.last.map_or_default(|ls| {
                ls.family
                    .iter()
                    .map(|&b| fidel(b, ls.offset).to_string())
                    .collect()
            });
            return;
        }
        let cycled = self.cycled().map(|(b, ls)| fidel(b, ls.offset).to_string());
        let mut words = self.lookup_words();
        words.truncate(if cycled.is_some() { WORDS - 1 } else { WORDS });
        self.candidates = words.iter().cloned().chain(cycled).collect();
        self.words = words;
    }

    /// The homophone the last syllable cycles to, the one after it in its
    /// family (ሃ → ሓ → ኃ → ሃ), with the syllable's anchor.
    fn cycled(&self) -> Option<(u32, LastSyllable)> {
        let ls = self.last?;
        let now = self.out.get(ls.byte_start..)?.chars().next()?;
        let base = u32::from(now).checked_sub(ls.offset)?;
        let at = ls.family.iter().position(|&b| b == base)?;
        Some((ls.family[(at + 1) % ls.family.len()], ls))
    }

    /// The lexicon's words the syllables typed begin, likeliest first (after
    /// the word written before, with n-grams), but the word as composed,
    /// which Space types.
    fn lookup_words(&self) -> Vec<String> {
        let Some(dict) = self.lexicon.as_deref() else {
            return Vec::new();
        };
        if self.out.is_empty() && self.base.is_none() {
            return Vec::new();
        }
        let typed = self.preedit_text();
        let mut best: HashMap<String, f32> = HashMap::new();
        for spelling in self.spellings(dict) {
            for e in dict.prefix(&spelling, PER_SPELLING) {
                if e.word == typed {
                    continue;
                }
                let score = self.score(dict, &e.word, e.log_prob);
                let kept = best.entry(e.word).or_insert(f32::NEG_INFINITY);
                *kept = kept.max(score);
            }
        }
        let mut ranked: Vec<(String, f32)> = best.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.into_iter().take(WORDS).map(|(w, _)| w).collect()
    }

    /// How likely `word` is here: after the word written before, by the
    /// n-grams, where the lexicon knows that word; else alone.
    fn score(&self, dict: &dyn Dictionary, word: &str, alone: f32) -> f32 {
        if let (Some(model), Some(before)) = (self.written.ngrams(), self.written.before())
            && let Some(before_alone) = dict.unigram(before)
        {
            return log_prob_after(model, before, word, before_alone, alone);
        }
        alone
    }

    /// The spellings the syllables typed may stand for, each the beginning
    /// of one of the lexicon's words: every resolved syllable in its
    /// homophones' rows too, and the pending consonant at any order of its
    /// row. At most [`SPELLINGS`].
    fn spellings(&self, dict: &dyn Dictionary) -> Vec<String> {
        let extend = |prefixes: Vec<String>, tails: &[String]| -> Vec<String> {
            let mut next = Vec::new();
            for p in &prefixes {
                for t in tails {
                    let spelling = format!("{p}{t}");
                    if next.len() < SPELLINGS && dict.has_prefix(&spelling) {
                        next.push(spelling);
                    }
                }
            }
            next
        };
        let mut prefixes = vec![String::new()];
        for syllable in self.out.chars() {
            let tails: Vec<String> = spellings_of(syllable)
                .into_iter()
                .map(String::from)
                .collect();
            prefixes = extend(prefixes, &tails);
            if prefixes.is_empty() {
                return prefixes;
            }
        }
        if self.base.is_some() {
            prefixes = extend(prefixes, &self.pending_tails());
        }
        prefixes
    }

    /// What the pending consonant may yet become: any order of its row (and
    /// of its homophones' rows), of its labiovelar, Sebatbeit or palatalised
    /// row, or its -wa form.
    fn pending_tails(&self) -> Vec<String> {
        let Some(b) = self.base else {
            return Vec::new();
        };
        let orders = |base: u32, of: &[u32]| -> Vec<String> {
            of.iter().map(|&o| fidel(base, o).to_string()).collect()
        };
        match self.mark {
            Mark::None => {
                let mut bases = vec![b];
                if let Some(family) = homophones(&self.cons) {
                    bases.extend(family.iter().copied().filter(|&f| f != b));
                }
                bases
                    .into_iter()
                    .flat_map(|base| orders(base, &[0, 1, 2, 3, 4, 5, 6]))
                    .collect()
            }
            Mark::Labio => orders(b, &[0, 2, 3, 4, 5]),
            Mark::Wa => {
                let mut tails = orders(b, &[WA_OFFSET]);
                let bare = fidel(b, BARE_OFFSET);
                tails.extend((0..=6).map(|o| format!("{bare}{}", fidel(W_BASE, o))));
                tails
            }
            Mark::Sebatbeit => {
                let mut tails = orders(b, &[0, 1, 2, 3]);
                if let Some(plain) = cons_base(&self.cons) {
                    tails.extend(orders(plain, &[WA_OFFSET]));
                }
                tails
            }
            Mark::Palatal => orders(b, &[0, 1, 2, 3, 4, 5, 6]),
        }
    }

    /// The word just written, and what followed it: the next word follows
    /// it, or the sentence's start where that ended the sentence.
    fn remember(&mut self, word: &str, tail: &str) {
        self.written.wrote(word, tail, &SENTENCE_ENDS);
    }

    /// With nothing composed: the next words the strip offers, after the
    /// words written ([`Written::offers`]), where there is a lexicon.
    fn offer_next(&mut self) {
        self.words = self
            .lexicon
            .as_deref()
            .map_or_default(|dict| self.written.offers(dict, WORDS));
        self.candidates = self.words.clone();
    }

    /// `text` committed, the word done: the strip offers the next words.
    fn committed(&mut self, text: String) -> ImeResponse {
        self.offer_next();
        ImeResponse {
            commit: Some(text),
            candidates: self.candidates.clone(),
            ..ImeResponse::default()
        }
    }

    /// Backspace while composing: the last fidel shown goes, the pending
    /// consonant's (with its `w`, ʷ or ʸ), else the last syllable's. With
    /// the word gone, the strip offers the next words again.
    fn backspace(&mut self) -> ImeResponse {
        if self.base.is_some() || !self.cons.is_empty() {
            self.cons.clear();
            self.base = None;
            self.mark = Mark::None;
        } else if self.out.pop().is_some()
            && self.last.is_some_and(|ls| ls.byte_start >= self.out.len())
        {
            // The homophone anchor goes with its syllable.
            self.last = None;
        }
        if self.is_composing() {
            return self.composing();
        }
        self.last = None;
        self.offer_next();
        ImeResponse {
            candidates: self.candidates.clone(),
            ..ImeResponse::default()
        }
    }

    /// Flush the pending consonant (as bare) into `out`, then take the whole
    /// word and reset.
    fn take_word(&mut self) -> String {
        self.flush_pending();
        self.last = None;
        self.candidates.clear();
        self.words.clear();
        std::mem::take(&mut self.out)
    }

    /// Resolve the pending consonant (or the carrier, with none) at the
    /// vowel `ch` types, its order in a plain row `off`, into `out`.
    fn resolve_vowel(&mut self, ch: char, shift: bool, off: u32) {
        let lc = ch.to_ascii_lowercase();
        match (self.base, self.mark) {
            (Some(b), Mark::Labio) => {
                // Labiovelar row. `u`/`o` have no labiovelar form: fall
                // back to the bare labiovelar, then the vowel rides the
                // carrier.
                if let Some(order) = labiovelar_offset(lc, shift) {
                    self.push_syllable(b, order, None);
                } else {
                    self.push_syllable(b, BARE_OFFSET, None);
                    self.push_syllable(CARRIER, off, Some(&HOM_GLOTTAL));
                }
            }
            (Some(b), Mark::Sebatbeit) => match (lc, cons_base(&self.cons)) {
                // Its a is the plain row's eighth place: ሟ.
                ('a', Some(plain)) => self.push_syllable(plain, WA_OFFSET, None),
                _ => {
                    // No labialised u or o, as a labiovelar row has
                    // none: the bare form, then the vowel on the carrier.
                    if let Some(order) = sebatbeit_offset(lc, shift) {
                        self.push_syllable(b, order, None);
                    } else {
                        self.push_syllable(b, SEBATBEIT_BARE, None);
                        self.push_syllable(CARRIER, off, Some(&HOM_GLOTTAL));
                    }
                }
            },
            (Some(b), Mark::Wa) => {
                let fam = homophones(&self.cons);
                if lc == 'a' {
                    // The row's labialised a: ሏ.
                    self.push_syllable(b, WA_OFFSET, wa_family(fam));
                } else {
                    // No -wa form for this vowel: the consonant, then
                    // the w syllable (ልዊ).
                    self.push_syllable(b, BARE_OFFSET, fam);
                    self.push_syllable(W_BASE, off, None);
                }
            }
            (Some(b), Mark::Palatal) => {
                self.push_syllable(b, off, None);
            }
            (Some(b), Mark::None) => {
                let fam = homophones(&self.cons);
                self.push_syllable(b, off, fam);
            }
            (None, _) if ch == 'A' => {
                // A capital A on its own: ኧ, the glottal wa.
                self.push_syllable(CARRIER, WA_OFFSET, None);
            }
            (None, _) => {
                // Standalone vowel on the glottal carrier — itself a
                // homophone pair (አ / ዐ).
                self.push_syllable(CARRIER, off, Some(&HOM_GLOTTAL));
            }
        }
        self.cons.clear();
        self.base = None;
        self.mark = Mark::None;
    }
}

impl Ime for GeezComposer {
    fn start(&mut self) {
        self.out.clear();
        self.cons.clear();
        self.base = None;
        self.mark = Mark::None;
        self.last = None;
        self.candidates.clear();
        self.words.clear();
        self.written.forget();
    }

    fn feed_key(&mut self, ev: &KeyEvent) -> ImeResponse {
        let Some(ch) = ev.text.chars().next() else {
            return ImeResponse::none();
        };
        if ch == '\u{8}' {
            return self.backspace();
        }
        let lc = ch.to_ascii_lowercase();
        // A capital is the key with Shift: an on-screen keyboard's Shift
        // view types capitals and says nothing of Shift.
        let shift = ev.shift || ch.is_ascii_uppercase();

        // Vowel: resolve the pending consonant's order (labiovelar or plain),
        // or an አ-carrier vowel, append to the word, keep composing.
        if let Some(off) = vowel_offset(lc, shift) {
            self.resolve_vowel(ch, shift, off);
            return self.composing();
        }

        // ʷ and ʸ: Sebat Bet Gurage's labialised bilabials and palatalised
        // velars; anywhere else a `w` and a `y`.
        if ch == LABIALISED || ch == PALATALISED {
            let row = if ch == LABIALISED {
                sebatbeit_base(&self.cons).map(|b| (b, Mark::Sebatbeit))
            } else {
                palatal_base(&self.cons).map(|b| (b, Mark::Palatal))
            };
            if self.mark == Mark::None
                && let Some((b, mark)) = row
            {
                self.base = Some(b);
                self.mark = mark;
                return self.composing();
            }
            let letter = if ch == LABIALISED { "w" } else { "y" };
            return self.feed_key(&KeyEvent {
                text: letter.to_string(),
                shift: false,
                time_ms: ev.time_ms,
            });
        }

        // Consonant letters.
        if lc.is_ascii_alphabetic() {
            if !self.cons.is_empty() {
                // Labiovelar trigger: `Cw` where C has a labiovelar row.
                if lc == 'w'
                    && self.mark == Mark::None
                    && let Some(lb) = labiovelar_base(&self.cons)
                {
                    self.base = Some(lb);
                    self.mark = Mark::Labio;
                    return self.composing();
                }
                // -wa trigger: `Cw` where C's row has a labialised a (ሏ).
                if lc == 'w' && self.mark == Mark::None && self.base.is_some_and(wa_slot) {
                    self.mark = Mark::Wa;
                    return self.composing();
                }
                // Greedy two-letter match (s+h → ሸ) extends the pending one.
                let combined = format!("{}{lc}", self.cons);
                if self.mark == Mark::None
                    && let Some(b) = cons_base(&combined)
                {
                    self.cons = combined;
                    self.base = Some(b);
                    return self.composing();
                }
                // No digraph: flush the pending consonant as bare.
                self.flush_pending();
            }
            // A capital that names a consonant of its own (ጠ ጨ ጰ ጸ ዸ).
            if let Some(b) = capital_base(ch) {
                self.cons.push(ch);
                self.base = Some(b);
                return self.composing();
            }
            if let Some(b) = cons_base(&lc.to_string()) {
                self.cons.push(lc);
                self.base = Some(b);
                return self.composing();
            }
            // Unknown letter: flush the word and pass the letter through.
            let word = self.take_word();
            self.remember(&word, &ev.text);
            return self.committed(format!("{word}{ch}"));
        }

        // Terminator (space, digit, punctuation): commit the word + the char.
        let word = self.take_word();
        self.remember(&word, &ev.text);
        self.committed(format!("{word}{ch}"))
    }

    fn feed_candidate(&mut self, idx: usize) -> ImeResponse {
        if self.lexicon.is_some() {
            if let Some(word) = self.words.get(idx).cloned() {
                // A word from the strip, or one offered next: it and a
                // space, the word done.
                self.take_word();
                self.remember(&word, " ");
                return self.committed(format!("{word} "));
            }
            // The last slot: the homophone the last syllable cycles to.
            if idx == self.words.len()
                && let Some((b, ls)) = self.cycled()
            {
                self.out.truncate(ls.byte_start);
                self.out.push(fidel(b, ls.offset));
                return self.composing();
            }
            return ImeResponse::none();
        }
        if let Some(ls) = self.last
            && let Some(&b) = ls.family.get(idx)
        {
            // Swap the last syllable in place (3-byte fidel → 3-byte fidel,
            // so following offsets stay valid). Keep composing.
            self.out.truncate(ls.byte_start);
            self.out.push(fidel(b, ls.offset));
            return self.composing();
        }
        ImeResponse::none()
    }

    fn cancel(&mut self) -> ImeResponse {
        self.start();
        ImeResponse::none()
    }

    fn finish(&mut self) -> ImeResponse {
        let word = self.take_word();
        self.written.forget();
        if word.is_empty() {
            ImeResponse::none()
        } else {
            ImeResponse::commit(word)
        }
    }

    fn is_composing(&self) -> bool {
        !self.out.is_empty() || !self.cons.is_empty()
    }

    fn offers_next(&self) -> bool {
        self.lexicon.is_some() && self.written.ngrams().is_some()
    }

    fn lose_context(&mut self) {
        self.written.forget();
        if !self.is_composing() {
            self.words.clear();
            self.candidates.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::MemoryDictionary;

    fn key(s: &str) -> KeyEvent {
        KeyEvent {
            text: s.to_string(),
            shift: false,
            time_ms: 0,
        }
    }
    fn shift_key(s: &str) -> KeyEvent {
        KeyEvent {
            text: s.to_string(),
            shift: true,
            time_ms: 0,
        }
    }

    /// Feed each char of `latin`, then `finish()`, returning the commit.
    fn compose(latin: &str) -> String {
        let mut c = GeezComposer::new();
        c.start();
        let mut out = String::new();
        for ch in latin.chars() {
            let r = c.feed_key(&key(&ch.to_string()));
            if let Some(t) = r.commit {
                out.push_str(&t);
            }
        }
        if let Some(t) = c.finish().commit {
            out.push_str(&t);
        }
        out
    }

    #[test]
    fn seven_orders_of_h() {
        // h + each vowel walks ሀ ሁ ሂ ሃ ሄ ሆ; bare h → ህ (6th).
        assert_eq!(compose("he"), "ሀ"); // ä (1st)
        assert_eq!(compose("hu"), "ሁ"); // u
        assert_eq!(compose("hi"), "ሂ"); // i
        assert_eq!(compose("ha"), "ሃ"); // a
        assert_eq!(compose("ho"), "ሆ"); // o
        // 5th order (e as in "bet") is shift+e.
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("h"));
        c.feed_key(&shift_key("e"));
        assert_eq!(c.finish().commit.unwrap(), "ሄ"); // e (5th)
    }

    #[test]
    fn bare_consonant_is_sixth_order() {
        // A consonant with no vowel, then a boundary, is the 6th order.
        assert_eq!(compose("m "), "ም "); // bare m + space
        assert_eq!(compose("s"), "ስ"); // finish() flushes bare s
    }

    #[test]
    fn selam_composes() {
        // The classic: s·e l·a m → ሰላም (Amharic "peace/hello").
        assert_eq!(compose("selam"), "ሰላም");
        // With a trailing space it commits mid-stream, same glyphs.
        assert_eq!(compose("selam "), "ሰላም ");
    }

    #[test]
    fn standalone_vowels_ride_the_carrier() {
        // No preceding consonant → the አ (glottal) carrier series.
        assert_eq!(compose("a"), "ኣ"); // 12A3
        assert_eq!(compose("e"), "አ"); // 12A0 (ä)
        assert_eq!(compose("u"), "ኡ"); // 12A1
        assert_eq!(compose("o"), "ኦ"); // 12A6
    }

    #[test]
    fn two_letter_consonants_match_greedily() {
        assert_eq!(compose("sha"), "ሻ"); // ša
        assert_eq!(compose("cha"), "ቻ"); // ča
        assert_eq!(compose("nya"), "ኛ"); // ña
        assert_eq!(compose("tsa"), "ጻ"); // ṣa
        // `s` then a non-`h` consonant: the s is bare, not a digraph.
        assert_eq!(compose("sk"), "ስክ");
    }

    #[test]
    fn a_real_word_amharic() {
        assert_eq!(compose("ne"), "ነ");
        assert_eq!(compose("neber"), "ነበር"); // "was" — n·e b·e r(bare)
    }

    #[test]
    fn tigrinya_distinctive_fidels() {
        // The three Tigrinya digraphs resolve to their own seven-order rows.
        assert_eq!(compose("hha"), "ሓ"); // ḥ (0x1210 + a)
        assert_eq!(compose("qha"), "ቓ"); // q̈ (0x1250 + a)
        assert_eq!(compose("xa"), "ኻ"); //  ḫ (0x12B8 + a)
        // Bare forms (6th order) at a boundary.
        assert_eq!(compose("hh"), "ሕ");
        assert_eq!(compose("qh"), "ቕ");
        // The digraphs don't shadow the base consonants.
        assert_eq!(compose("ha"), "ሃ");
        assert_eq!(compose("qa"), "ቃ");
    }

    // ---- homophone candidate bar ----

    #[test]
    fn homophones_populate_candidate_bar() {
        // `sa` composes ሳ (ሰ family) and offers ሣ (ሠ family) as candidate 2.
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("s"));
        let r = c.feed_key(&key("a"));
        assert_eq!(r.candidates, vec!["ሳ".to_string(), "ሣ".to_string()]);
        // `ha` offers the three-way /h/ family.
        c.start();
        c.feed_key(&key("h"));
        let r = c.feed_key(&key("a"));
        assert_eq!(
            r.candidates,
            vec!["ሃ".to_string(), "ሓ".to_string(), "ኃ".to_string()]
        );
        // A consonant without homophones shows none.
        c.start();
        c.feed_key(&key("b"));
        let r = c.feed_key(&key("a"));
        assert!(r.candidates.is_empty(), "cands: {:?}", r.candidates);
    }

    #[test]
    fn feed_candidate_swaps_last_syllable() {
        // Type "sa" → ሳ, then pick candidate 1 (ሠ family) → ሣ.
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("s"));
        c.feed_key(&key("a"));
        let r = c.feed_candidate(1);
        assert_eq!(r.preedit.as_ref().unwrap().0, "ሣ");
        assert!(r.commit.is_none(), "selection keeps composing");
        // Finishing commits the chosen fidel.
        assert_eq!(c.finish().commit.unwrap(), "ሣ");
    }

    #[test]
    fn feed_candidate_only_touches_the_last_syllable() {
        // "kesa": k·e (ከ) then s·a (ሳ). Picking swaps only ሳ → ሣ.
        let mut c = GeezComposer::new();
        c.start();
        for k in ["k", "e", "s", "a"] {
            c.feed_key(&key(k));
        }
        c.feed_candidate(1);
        assert_eq!(c.finish().commit.unwrap(), "ከሣ");
    }

    #[test]
    fn glottal_vowel_is_selectable() {
        // Standalone `a` → ኣ, with ዓ (pharyngeal ʿayn) as the alternative.
        let mut c = GeezComposer::new();
        c.start();
        let r = c.feed_key(&key("a"));
        assert_eq!(r.candidates, vec!["ኣ".to_string(), "ዓ".to_string()]);
        let r = c.feed_candidate(1);
        assert_eq!(r.preedit.as_ref().unwrap().0, "ዓ");
    }

    #[test]
    fn feed_candidate_out_of_range_is_noop() {
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("s"));
        c.feed_key(&key("a"));
        let r = c.feed_candidate(9);
        assert!(r.preedit.is_none() && r.commit.is_none());
        assert_eq!(c.finish().commit.unwrap(), "ሳ"); // unchanged
    }

    // ---- labiovelars ----

    #[test]
    fn labiovelars_compose() {
        assert_eq!(compose("kwa"), "ኳ"); // kʷa (0x12B0 + 3)
        assert_eq!(compose("gwi"), "ጒ"); // gʷi (0x1310 + 2)
        assert_eq!(compose("qwa"), "ቋ"); // qʷa (0x1248 + 3)
        // Bare labiovelar (Cw at a boundary) → the ə order.
        assert_eq!(compose("kw"), "ኵ"); // 0x12B0 + 5
        // A word mixing a labiovelar with plain syllables.
        assert_eq!(compose("mekwte"), "መኵተ");
    }

    #[test]
    fn labiovelar_without_a_labiovelar_vowel_falls_back() {
        // `kwo` has no labiovelar `o`: bare kʷ (ኵ) + carrier o (ኦ).
        assert_eq!(compose("kwo"), "ኵኦ");
    }

    #[test]
    fn capitals_type_the_ejectives() {
        // ጤና (health): ṭ and the 5th order, both capitals; ጫማ (shoe);
        // ጳውሎስ (Paul).
        assert_eq!(compose("TEna"), "ጤና");
        assert_eq!(compose("Cama"), "ጫማ");
        assert_eq!(compose("Pawlos"), "ጳውሎስ");
        // Lower case is the plain consonant still.
        assert_eq!(compose("tena"), "ተና");
    }

    #[test]
    fn a_capital_e_is_the_fifth_order_without_shift() {
        // An on-screen Shift view types `E` and does not say Shift is held.
        assert_eq!(compose("hE"), "ሄ");
        assert_eq!(compose("he"), "ሀ");
    }

    #[test]
    fn s_and_d_capitals_are_their_emphatics() {
        assert_eq!(compose("Sa"), "ጻ");
        assert_eq!(compose("Da"), "ዻ");
        // `S` is ጸ's homophone family as `ts` is: ፀ is offered.
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("S"));
        c.feed_key(&key("a"));
        assert_eq!(c.candidates(), ["ጻ", "ፃ"]);
    }

    #[test]
    fn wa_forms_compose() {
        // ሏ, ቧ, and ጧት (morning) with an ejective.
        assert_eq!(compose("lwa"), "ሏ");
        assert_eq!(compose("bwa"), "ቧ");
        assert_eq!(compose("Twat"), "ጧት");
        // Labiovelars keep their own rows.
        assert_eq!(compose("kwa"), "ኳ");
    }

    #[test]
    fn a_w_with_no_wa_form_for_its_vowel_is_its_own_syllable() {
        // No ሏ-like form for i: ል and ዊ; nor before a consonant: ል ው.
        assert_eq!(compose("lwi"), "ልዊ");
        assert_eq!(compose("lwt"), "ልውት");
        assert_eq!(compose("lw"), "ልው");
    }

    #[test]
    fn a_wa_syllable_offers_its_homophone_only_where_it_has_the_form() {
        let mut c = GeezComposer::new();
        c.start();
        for k in ["s", "w", "a"] {
            c.feed_key(&key(k));
        }
        assert_eq!(c.candidates(), ["ሷ", "ሧ"]);
        // ፀ's eighth place is ፇ, an oa: ጿ is offered alone.
        let mut c = GeezComposer::new();
        c.start();
        for k in ["t", "s", "w", "a"] {
            c.feed_key(&key(k));
        }
        assert!(c.candidates().is_empty(), "{:?}", c.candidates());
        assert_eq!(c.finish().commit.as_deref(), Some("ጿ"));
    }

    #[test]
    fn a_capital_i_is_the_sixth_order() {
        // Alone, the carrier's ə: እኔ (I). After a consonant, its bare form
        // before a vowel of its own: ስእል (picture).
        assert_eq!(compose("InE"), "እኔ");
        assert_eq!(compose("sIIl"), "ስእል");
        // In the other rows too: ኵ, ᎃ, ⷍ.
        assert_eq!(compose("kwI"), "ኵ");
        assert_eq!(compose("mʷI"), "ᎃ");
        assert_eq!(compose("kʸI"), "ⷍ");
        // The pharyngeal ዕ is offered beside እ.
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("I"));
        assert_eq!(c.candidates(), ["እ", "ዕ"]);
        // A small i is the 3rd order still.
        assert_eq!(compose("bi"), "ቢ");
    }

    #[test]
    fn a_capital_a_alone_is_the_glottal_wa() {
        // ኧረ (an interjection); after a consonant A is the 4th order.
        assert_eq!(compose("Are"), "ኧረ");
        assert_eq!(compose("lA"), "ላ");
    }

    #[test]
    fn tigrinya_and_kxa_labiovelars_compose() {
        assert_eq!(compose("qhwa"), "ቛ");
        assert_eq!(compose("xwa"), "ዃ");
    }

    // ---- Sebat Bet Gurage's ʷ and ʸ ----

    #[test]
    fn a_labialised_bilabial_is_its_sebatbeit_syllable() {
        assert_eq!(compose("mʷe"), "ᎀ");
        assert_eq!(compose("mʷi"), "ᎁ");
        assert_eq!(compose("mʷE"), "ᎂ");
        assert_eq!(compose("mʷ"), "ᎃ");
        assert_eq!(compose("bʷe"), "ᎄ");
        assert_eq!(compose("fʷi"), "ᎉ");
        assert_eq!(compose("pʷ "), "ᎏ ");
        // Its a is the row's eighth place, as `mwa`'s is.
        assert_eq!(compose("mʷa"), "ሟ");
        assert_eq!(compose("fʷa"), "ፏ");
        // No labialised o: the bare form, then the vowel.
        assert_eq!(compose("bʷo"), "ᎇኦ");
        // The bare form is the preedit until a vowel follows.
        let mut c = GeezComposer::new();
        c.start();
        c.feed_key(&key("m"));
        let r = c.feed_key(&key("ʷ"));
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("ᎃ"));
    }

    #[test]
    fn a_labialised_consonant_elsewhere_is_a_w() {
        assert_eq!(compose("kʷa"), "ኳ"); // a labiovelar, as kwa
        assert_eq!(compose("lʷa"), "ሏ"); // a -wa form, as lwa
        assert_eq!(compose("yʷe"), "ይወ");
        assert_eq!(compose("ʷa"), "ዋ");
        // Amharic's keyboard has no ʷ: its `mw` is ም and a w (ምወደው).
        assert_eq!(compose("mwedew"), "ምወደው");
        assert_eq!(compose("mwi"), "ምዊ");
    }

    #[test]
    fn a_palatalised_velar_is_its_extended_row() {
        assert_eq!(compose("qʸe"), "ⷀ");
        assert_eq!(compose("kʸa"), "ⷋ");
        assert_eq!(compose("kʸE"), "ⷌ");
        assert_eq!(compose("xʸo"), "ⷖ");
        assert_eq!(compose("gʸ"), "ⷝ");
        assert_eq!(compose("gʸun"), "ⷙን");
        // Elsewhere ʸ is a y; Amharic's `kya` is ክ and ያ.
        assert_eq!(compose("tʸa"), "ትያ");
        assert_eq!(compose("kya"), "ክያ");
    }

    // ---- words from the lexicon ----

    fn with_words(words: &[(&str, f32)]) -> GeezComposer {
        let mut d = MemoryDictionary::new();
        for (w, lp) in words {
            d.insert(*w, *lp);
        }
        let mut c = GeezComposer::new().with_lexicon(Box::new(d));
        c.start();
        c
    }

    fn type_in(c: &mut GeezComposer, latin: &str) -> ImeResponse {
        let mut last = ImeResponse::none();
        for ch in latin.chars() {
            last = c.feed_key(&key(&ch.to_string()));
        }
        last
    }

    #[test]
    fn the_strip_offers_the_words_the_syllables_typed_begin() {
        let mut c = with_words(&[("ሰው", -1.5), ("ሰላም", -2.0), ("ሰላምታ", -4.0), ("ሳምንት", -3.0)]);
        // The likeliest words in ሰ, and last ሠ, the homophone ሰ cycles to.
        type_in(&mut c, "se");
        assert_eq!(c.candidates(), ["ሰው", "ሰላም", "ሠ"]);
        // The pending l at any order of its row: ሰላ begins ሰላም.
        type_in(&mut c, "l");
        assert_eq!(c.candidates(), ["ሰላም", "ሰላምታ", "ሠ"]);
        // A pick types the word and a space.
        assert_eq!(c.feed_candidate(0).commit.as_deref(), Some("ሰላም "));
        assert!(!c.is_composing());
    }

    #[test]
    fn a_word_spelled_in_a_homophones_row_is_offered_too() {
        // ሣር (grass) is written in ሠ's row; `sa` composes ሳ.
        let mut c = with_words(&[("ሣር", -2.0)]);
        type_in(&mut c, "sa");
        assert_eq!(c.candidates(), ["ሣር", "ሣ"]);
        assert_eq!(c.feed_candidate(0).commit.as_deref(), Some("ሣር "));
    }

    #[test]
    fn the_last_slot_cycles_the_last_syllable_through_its_homophones() {
        let mut c = with_words(&[]);
        type_in(&mut c, "ha");
        assert_eq!(c.candidates(), ["ሓ"]);
        let r = c.feed_candidate(0);
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("ሓ"));
        assert_eq!(c.candidates(), ["ኃ"]);
        c.feed_candidate(0);
        assert_eq!(c.candidates(), ["ሃ"]);
        c.feed_candidate(0);
        assert_eq!(c.finish().commit.as_deref(), Some("ሃ"));
    }

    #[test]
    fn space_types_the_word_as_composed_and_the_strip_offers_longer_ones() {
        // `sew` composes ሰው, itself a word: the strip offers ሰዎች, and Space
        // types ሰው.
        let mut c = with_words(&[("ሰው", -1.0), ("ሰዎች", -3.0)]);
        type_in(&mut c, "sew");
        assert_eq!(c.candidates(), ["ሰዎች", "ሠ"]);
        assert_eq!(c.feed_key(&key(" ")).commit.as_deref(), Some("ሰው "));
    }

    #[test]
    fn the_word_before_ranks_the_strip() {
        // ሰው is the likelier alone; after ጥሩ (good), ሰላም.
        let mut model = NgramModel::empty();
        model.add_bigram("ጥሩ", "ሰላም", -1.0);
        model.unk_log_prob = -10.0;
        let mut c =
            with_words(&[("ጥሩ", -3.0), ("ሰው", -1.5), ("ሰላም", -2.5)]).with_ngrams(Arc::new(model));
        type_in(&mut c, "se");
        assert_eq!(c.candidates().first().map(String::as_str), Some("ሰው"));
        c.cancel();
        type_in(&mut c, "Tru ");
        type_in(&mut c, "se");
        assert_eq!(c.candidates().first().map(String::as_str), Some("ሰላም"));
        // A sentence's end forgets it.
        type_in(&mut c, " Tru።");
        type_in(&mut c, "se");
        assert_eq!(c.candidates().first().map(String::as_str), Some("ሰው"));
    }

    /// A lexicon and n-grams in which ሰላም (peace) is followed by ነው (is)
    /// and ለ (for), ሰላም ነው by ወይ, and sentences start with ሰላም.
    fn with_next_words() -> GeezComposer {
        let mut model = NgramModel::empty();
        model.add_bigram("ሰላም", "ነው", -1.0);
        model.add_bigram("ሰላም", "ለ", -1.5);
        model.add_bigram("ሰላም", "ሰላም", -2.0);
        model.add_bigram("ነው", "ወይ", -1.0);
        model.add_trigram("ሰላም", "ነው", "ወይ", -0.5);
        model.add_bigram("<s>", "ሰላም", -1.0);
        with_words(&[("ሰላም", -2.0), ("ነው", -1.0), ("ለ", -1.5), ("ወይ", -3.0)])
            .with_ngrams(Arc::new(model))
    }

    #[test]
    fn once_a_word_is_done_the_strip_offers_the_next() {
        let mut c = with_next_words();
        assert!(c.offers_next());
        // Nothing before the first word: nothing known.
        assert_eq!(c.words(), Vec::<String>::new());
        let r = type_in(&mut c, "selam ");
        assert_eq!(r.commit.as_deref(), Some("ሰላም "));
        assert_eq!(r.candidates, ["ነው", "ለ", "ሰላም"]);
        assert_eq!(c.words(), r.candidates);
        assert!(!c.is_composing());
        // A pick types it and a space, and offers after the last two.
        let r = c.feed_candidate(0);
        assert_eq!(r.commit.as_deref(), Some("ነው "));
        assert_eq!(r.candidates, ["ወይ"]);
        // A key starts a word: the words its letters begin.
        type_in(&mut c, "w");
        assert_eq!(c.words(), ["ወይ"]);
    }

    #[test]
    fn after_a_stop_and_its_space_the_strip_offers_a_sentences_first_word() {
        let mut c = with_next_words();
        type_in(&mut c, "selam");
        // Nothing glued onto the stop.
        let r = c.feed_key(&key("።"));
        assert_eq!(r.commit.as_deref(), Some("ሰላም።"));
        assert_eq!(r.candidates, Vec::<String>::new());
        // Space with nothing composed is the composer's: it types it, and
        // offers.
        let r = c.feed_key(&key(" "));
        assert_eq!(r.commit.as_deref(), Some(" "));
        assert_eq!(r.candidates, ["ሰላም"]);
    }

    #[test]
    fn the_next_words_go_once_the_text_changes_behind_the_composer() {
        let mut c = with_next_words();
        type_in(&mut c, "selam ");
        assert_ne!(c.words(), Vec::<String>::new());
        c.lose_context();
        assert!(c.words().is_empty() && c.candidates().is_empty());
        // Nor are they ranked after it any more.
        assert_eq!(c.feed_key(&key(" ")).candidates, Vec::<String>::new());
        // Without n-grams nothing is offered next.
        let mut plain = with_words(&[("ሰላም", -2.0)]);
        assert!(!plain.offers_next());
        assert_eq!(
            type_in(&mut plain, "selam ").candidates,
            Vec::<String>::new()
        );
    }

    #[test]
    fn set_context_offers_the_next_words_at_once() {
        let mut c = with_next_words();
        c.set_context(&["<s>"]);
        assert_eq!(c.words(), ["ሰላም"]);
        c.set_context(&["<s>", "ሰላም", "ነው"]);
        assert_eq!(c.words(), ["ወይ"]);
    }

    #[test]
    fn backspace_takes_the_last_fidel_shown() {
        let mut c = GeezComposer::new();
        // The pending consonant first: ሰል → ሰ.
        type_in(&mut c, "sel");
        let r = c.feed_key(&key("\u{8}"));
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("ሰ"));
        assert_eq!(r.commit, None);
        // Then a resolved syllable: ሰላ → ሰ.
        c.cancel();
        type_in(&mut c, "sela");
        let r = c.feed_key(&key("\u{8}"));
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("ሰ"));
        // The last one: nothing composed, nothing committed.
        let r = c.feed_key(&key("\u{8}"));
        assert_eq!((r.preedit, r.commit), (None, None));
        assert!(!c.is_composing());
        // The pending consonant leaves the syllable before its homophones.
        type_in(&mut c, "hal");
        c.feed_key(&key("\u{8}"));
        assert_eq!(c.candidates(), ["ሃ", "ሓ", "ኃ"]);
        // A syllable takes its homophones with it: ሃሃ → ሃ offers none, and
        // a pick swaps nothing past the word's end.
        c.cancel();
        type_in(&mut c, "haha");
        assert_eq!(c.candidates(), ["ሃ", "ሓ", "ኃ"]);
        let r = c.feed_key(&key("\u{8}"));
        assert_eq!(r.preedit.map(|p| p.0).as_deref(), Some("ሃ"));
        assert_eq!(c.candidates(), Vec::<String>::new());
        assert_eq!(c.feed_candidate(1).preedit, None);
    }

    #[test]
    fn keys_for_types_a_word_as_sera_writes_it() {
        assert_eq!(keys_for("ሰላም"), Some(("selam".into(), 0)));
        // A bare syllable before a vowel, or before an h that would make
        // its s a ሸ, takes I.
        assert_eq!(keys_for("ስእል"), Some(("sIIl".into(), 0)));
        assert_eq!(keys_for("ስህተት"), Some(("sIhtet".into(), 0)));
        assert_eq!(keys_for("እኔ"), Some(("InE".into(), 0)));
        // The ejectives as capitals; a labiovelar; a -wa form.
        assert_eq!(keys_for("ጤና"), Some(("TEna".into(), 0)));
        assert_eq!(keys_for("ኳስ"), Some(("kwas".into(), 0)));
        assert_eq!(keys_for("ሏ"), Some(("lwa".into(), 0)));
        // A homophone's row: its family's first keys, and taps on the
        // strip's last slot (ሠ one, ኀ two).
        assert_eq!(keys_for("ሠላም"), Some(("selam".into(), 1)));
        assert_eq!(keys_for("ኃይል"), Some(("hayl".into(), 2)));
        // Sebat Bet Gurage's ʷ and ʸ.
        assert_eq!(keys_for("ᎀⷋ"), Some(("mʷekʸa".into(), 0)));
        // What the composer has no keys for.
        assert_eq!(keys_for("abc"), None);
        assert_eq!(keys_for("ጘ"), None);
        assert_eq!(keys_for(""), None);
    }

    #[test]
    fn keys_for_round_trips_every_syllable_it_types() {
        // Every syllable of the Ethiopic block it gives keys for composes
        // back from them, in its family's first row; and every one of
        // Amharic's homophone-free rows has keys.
        let mut typed = 0;
        for cp in 0x1200..0x135B_u32 {
            let Some(s) = char::from_u32(cp) else {
                continue;
            };
            if let Some((keys, _)) = keys_for(&s.to_string()) {
                assert_eq!(
                    plain_spelling(&compose(&keys)),
                    plain_spelling(&s.to_string()),
                    "{s}"
                );
                typed += 1;
            }
        }
        assert!(typed > 300, "only {typed} syllables have keys");
    }

    #[test]
    fn is_composing_tracks_state() {
        let mut c = GeezComposer::new();
        c.start();
        assert!(!c.is_composing());
        c.feed_key(&key("s"));
        assert!(c.is_composing());
        c.finish();
        assert!(!c.is_composing());
    }

    #[test]
    fn grab_is_requested_while_composing() {
        let mut c = GeezComposer::new();
        c.start();
        assert!(c.feed_key(&key("s")).grab_keys, "IME must grab keys");
    }
}
