//! `toolbox eval-predict` — how much typing the shipped prediction saves,
//! measured on held-out text.
//!
//! Every word of the held-out sentences is typed one character at a time
//! through osk-core's own `SuggestionEngine`, the way the daemon drives
//! it: a three-slot strip, the word in progress normalised, the last two
//! words of the sentence as context (the sentence start where one starts), the
//! language's lexicon and n-gram table. The strip is read before the
//! first character too, where the daemon offers the next word, unless
//! `--no-next-word` says it does not. The words are those the daemon reads
//! and the models were trained on (`osk_data::words`): a run of letters
//! with the marks, apostrophes and hyphens inside it (`don't`, `что-то`,
//! `क्या`), an elided word apart from the one glued after it (`l'`, then
//! `homme`), and a run of Thai letters cut into the words of Thai's word
//! list, each glued to the one before (`ฉัน`, then `รัก`), as the text has
//! them: the keyboard is taken to read the words before the caret as the
//! whole sentence's cut has them. A word costs the characters typed until it shows in the strip
//! plus one tap to take it, or all its characters and the space after it
//! if it never shows. A tap types the word and a space, or no space after
//! a word the next one is glued on to; a space the text has after the
//! word and the tap did not type costs a key more, and where a tap would
//! type a space the text does not have (`a,b`), the strip is no help and
//! the word costs all its characters. A character costs the taps it takes
//! on the layout: one on the base view, two for a letter on Shift alone
//! or a long press, three for an apostrophe on the first symbol page
//! (there, the key, and back). Punctuation is left out, as it is typed
//! the same either way, but for the space a tap types before it, which
//! the text rules move or keep (`rules/*.weir`), and which costs what
//! putting it right does where they leave it otherwise than the text.
//! Keystroke savings is one minus what the words cost over what typing
//! them out would (their characters, and the spaces after them).
//!
//! Each word is then typed in full twice more, to measure correction. Once
//! exactly: how many words autocorrect would change although nothing was
//! wrong with them. And once with every tap astray: a Gaussian around the
//! centre of the letter's key on the language's layout, `--noise` key
//! widths and heights wide, typing the letter of the key it lands on, and
//! none when it lands on no letter key. Letters the letters' view lacks are
//! tapped on the Shift view, without their position, as the daemon takes
//! them; letters on no key are typed exactly, and their share is reported.
//! `--slips` also misses, doubles or swaps that share of the taps. Then:
//! how many words
//! were typed right as they were, how many space commits right with
//! autocorrect on (the daemon's `--autocorrect`), and how many are typed
//! right or offered in the strip. The taps are the same for the same
//! `--seed`, so two measurements see the same mistakes.
//!
//! A language whose keyboard types through the Ge'ez composer (Amharic's,
//! Tigrinya's: Latin letters composing fidel) is measured through it: each
//! word's keys, as SERA writes it (`osk_core::ime::geez_keys_for`), typed
//! into a composer with the language's lexicon and n-grams, after the words
//! before it, until its strip offers the word, which a tap takes with a
//! space (before the first key too, where the composer offers the next
//! words, unless `--no-next-word`); or else all its keys, a tap on the
//! strip's last slot for each of its syllables in a homophone's row, and
//! Space. A capital costs two taps, Shift and its key. So is a language
//! whose own keyboard types through its transliteration table (Vai's:
//! Latin letters composing its syllables), each word's keys the fewest
//! taps on that layout the table reads back as the word
//! (`osk_data::translit::Scheme::spelling`), the strip its composer's
//! readings. Words with letters it has no keys for are left out
//! (`unkeyed`, of words there), and no correction is measured; `Typed
//! right or in the strip` is the share of words the composer offers or
//! writes as the word once all their keys are typed (a reading the lexicon
//! ranks below two others is neither).
//!
//! The text must be disjoint from what the models were trained on. The
//! language-content repository holds out every 20th Tatoeba sentence for
//! this, and any training sentence with the same text, in `eval/<lang>.txt`.
//!
//! With `--languages`, other languages are typed with each one measured,
//! as the daemon does with its `--languages`: the strip draws on them all,
//! weighed by how likely each is to be the language of the sentence so far
//! (`osk_core::prediction::languages`, `osk_core::suggestion::mix_strips`).
//! With `--mix LANG`, the held-out text is the measured language's
//! sentences and LANG's, every other line, typed on the measured language's
//! layout: how the strip does on text in two languages, and how many of the
//! other language's words autocorrect changes, which typing that language
//! too should spare.
//!
//! ```text
//! eval-predict measure --data DIR --eval DIR [--langs IDS] [--words N] [--json OUT]
//!                      [--no-next-word] [--corrector KIND] [--noise SIGMA] [--slips P] [--seed N]
//!                      [--languages IDS] [--mix LANG]
//! eval-predict compare OLD.json NEW.json [--max-drop POINTS] [--min-words N]
//! ```
//!
//! `measure` reads `DIR/predict/<lang>.fst` and `.ngram.bin` for every
//! `<lang>.txt` in the eval directory, and types it on its layout from
//! `DIR/layouts` (an install tree or the language-content checkout), prints a table and writes the
//! numbers as JSON. `compare` sets two such results side by side and fails
//! when a language's keystroke savings fell by more than `--max-drop`
//! points, so a data refresh that makes prediction worse is refused. Both
//! results must come from the same held-out text (its sha256 is in the
//! JSON), and languages with fewer than `--min-words` held-out words are
//! shown but not judged: too few to tell a change from noise.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use osk_core::context::{GENERATION, SENTENCE_START, Splitter, Start};
use osk_core::ime::{
    GeezComposer, Ime, ImeKind, KeyEvent, TranslitComposer, geez_keys_for, load_translit_from,
};
use osk_core::layout::def::{KeyAction, KeyOutput};
use osk_core::layout::{LayoutCatalog, LayoutDef, ViewId, geometry};
use osk_core::prediction::correct::{self, KeyMap, Pt, Tap};
use osk_core::prediction::dialects::Dialects;
use osk_core::prediction::languages;
use osk_core::prediction::user_words::UserWords;
use osk_core::prediction::{
    Dictionary, FstDictionary, NgramModel, NgramRescorer, Rescorer, UsualForms, Variety,
    VarietyDictionary, VarietyRescorer,
};
use osk_core::suggestion::{Strip, StripParts, SuggestionEngine, mix_strips};
use osk_core::text_rules::{RuleFile, Rules};
use osk_data::pack::sha256_hex;
use osk_data::translit::Scheme;
use serde::{Deserialize, Serialize};

/// Suggestion slots the daemon shows.
const STRIP: usize = 3;

/// The panel the layouts are measured on, in pixels. Taps stray in key
/// sizes, so this sets only the keys' proportions.
const PANEL: (u32, u32) = (1080, 260);

/// Where the engine's corrections come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Corrector {
    /// Where each tap landed on the language's layout, as the daemon does.
    #[default]
    Touch,
    /// The same keys, from the letters alone.
    Letters,
    /// No corrections.
    None,
}

/// How a measurement was made: two are comparable only when made alike.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct How {
    /// Whether the strip is read before the first letter.
    next_word: bool,
    corrector: Corrector,
    /// How far simulated taps stray, in key widths and heights.
    noise: f32,
    /// How often a simulated tap slips: missed, doubled, or swapped.
    slips: f32,
    /// Seed for the simulated taps.
    seed: u64,
    /// Whether the strip learns the words and pairs typed.
    learn: bool,
    /// The varieties the languages are read as (`en-GB`).
    #[serde(default)]
    dialects: Vec<String>,
    /// Other languages typed with each one measured (`--languages`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    languages: Vec<String>,
    /// The language whose held-out sentences alternate with each measured
    /// language's (`--mix`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mix: Option<String>,
}

#[derive(Parser)]
#[command(name = "eval-predict", about = "Keystroke savings on held-out text.")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Measure keystroke savings for each language with held-out text.
    Measure {
        /// The data tree: `predict/<lang>.fst` and `predict/<lang>.ngram.bin`.
        #[arg(long)]
        data: PathBuf,
        /// Held-out text, one `<lang>.txt` per language.
        #[arg(long)]
        eval: PathBuf,
        /// Only these languages (comma- or space-separated); default all.
        #[arg(long, default_value = "all")]
        langs: String,
        /// At most this many words per language.
        #[arg(long, default_value_t = 3000)]
        words: usize,
        /// Write the results here as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Measure as the daemon runs with `--no-next-word`: the strip
        /// stays empty until the first letter.
        #[arg(long)]
        no_next_word: bool,
        /// Where corrections come from, to compare them.
        #[arg(long, value_enum, default_value_t = Corrector::Touch)]
        corrector: Corrector,
        /// How far simulated taps stray from the key meant: the standard
        /// deviation, in key widths and heights. At 0.2, about one letter
        /// in forty lands on another key.
        #[arg(long, default_value_t = 0.2)]
        noise: f32,
        /// The share of letters whose tap slips: missed, doubled, or
        /// swapped with the next letter's.
        #[arg(long, default_value_t = 0.0)]
        slips: f32,
        /// Seed for the simulated taps.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Learn each word and word pair typed, as the daemon does with
        /// `--learn-user-words`, and offer what was learned first: the
        /// held-out text typed as one user's, from an empty store.
        #[arg(long)]
        learn: bool,
        /// Read each language named as this variety of it (`en-GB`), from
        /// the data's dialect flags, as the daemon does with `--dialect`;
        /// comma-separated for several.
        #[arg(long, value_delimiter = ',')]
        dialect: Vec<String>,
        /// Type these languages too, as the daemon does with `--languages`:
        /// the strip draws on each measured language and these, weighed by
        /// how likely each is to be the sentence's; comma-separated.
        #[arg(long, value_delimiter = ',')]
        languages: Vec<String>,
        /// Measure on text in two languages: each measured language's
        /// held-out sentences and this language's, every other line.
        #[arg(long)]
        mix: Option<String>,
    },
    /// Compare two `measure` results, failing on a drop in savings.
    Compare {
        /// The results before (e.g. the released data).
        old: PathBuf,
        /// The results after (e.g. a refresh).
        new: PathBuf,
        /// Fail when a language's keystroke savings fall by more than
        /// this many percentage points.
        #[arg(long, default_value_t = 1.0)]
        max_drop: f64,
        /// Judge only languages with at least this many held-out words.
        #[arg(long, default_value_t = 300)]
        min_words: usize,
    },
}

/// What `measure` writes.
#[derive(Serialize, Deserialize)]
struct Results {
    /// Suggestion slots.
    strip: usize,
    /// The per-language cap on held-out words.
    words_cap: usize,
    /// The generation of the word splitter that read the text
    /// (`osk_data::words::GENERATION`; 0, before it, a token's leading run
    /// of letters). Two measures of another generation read other words.
    #[serde(default)]
    words_generation: u32,
    /// Whether the strip was read before the first letter.
    #[serde(default)]
    next_word: bool,
    /// Where corrections came from.
    #[serde(default)]
    corrector: Corrector,
    /// How far simulated taps strayed, in key widths and heights.
    #[serde(default)]
    noise: f32,
    /// The share of simulated taps that slipped.
    #[serde(default)]
    slips: f32,
    /// Seed for the simulated taps.
    #[serde(default)]
    seed: u64,
    /// Whether the strip learned the words and pairs typed, as the daemon
    /// does with `--learn-user-words`.
    #[serde(default)]
    learn: bool,
    /// The varieties the languages were read as, as the daemon does with
    /// `--dialect` (`en-GB`).
    #[serde(default)]
    dialects: Vec<String>,
    /// Other languages typed with each one measured (`--languages`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    languages: Vec<String>,
    /// The language whose sentences alternated with each one measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mix: Option<String>,
    /// By language.
    langs: BTreeMap<String, LangResult>,
}

#[derive(Serialize, Deserialize, Clone, Default)]
struct LangResult {
    /// Held-out words typed.
    words: usize,
    /// What typing them out costs, and what they cost with the strip,
    /// exactly and with the taps astray, in keystrokes: the counts the
    /// percentages are made of, for setting two measures on one base.
    #[serde(default)]
    base: usize,
    #[serde(default)]
    cost: usize,
    #[serde(default)]
    cost_astray: usize,
    /// sha256 of the held-out file, so results on different text are
    /// never compared.
    eval_sha256: String,
    /// sha256 of the lexicon and of the n-gram table measured.
    lexicon_sha256: String,
    ngram_sha256: String,
    /// sha256 of the text rules measured with: the language's file, then
    /// every language's, one after the other.
    #[serde(default)]
    rules_sha256: String,
    /// sha256 of the dialect flags the language was read with
    /// (`--dialect`); empty without.
    #[serde(default)]
    dialects_sha256: String,
    /// Keystroke savings, percent.
    ksr: f64,
    /// What typing the text out costs per character, its spaces included,
    /// in taps on the layout: 1 where every one is on the base view.
    #[serde(default)]
    taps_per_char: f64,
    /// Share of words in the strip before their first letter, percent,
    /// over the words it is read for (not stems with letters after them,
    /// nor words after opening punctuation).
    #[serde(default)]
    strip_before: f64,
    /// Share of words in the strip after one, two and three letters,
    /// percent, over the words that long.
    strip_after: [f64; 3],
    /// Share of words the lexicon does not know, percent.
    oov: f64,
    /// Of the words after another word in their sentence, the share the
    /// strip writes as the text does (its usual form, or lower case),
    /// percent.
    #[serde(default)]
    cased_right: f64,
    /// Share of words typed exactly on the keys' centres that autocorrect
    /// would change, percent. This and the other correction measures are
    /// over the words, not the stems with letters after them (`don't`),
    /// which are typed out.
    #[serde(default)]
    changed_exact: f64,
    /// Keystroke savings with the taps astray, autocorrect on, a word
    /// committed wrong costing its deletion and retyping, percent.
    #[serde(default)]
    ksr_astray: f64,
    /// With the taps astray: the share of words typed right as they were,
    /// percent.
    #[serde(default)]
    typed_right: f64,
    /// ... that space commits right with autocorrect on, percent.
    #[serde(default)]
    right_after_space: f64,
    /// ... typed right or offered in the strip, percent.
    #[serde(default)]
    right_in_strip: f64,
    /// Of the words whose taps astray all typed them right, the share
    /// autocorrect still changed, percent: its false corrections as typed,
    /// not on the keys' centres (`changed_exact`).
    #[serde(default)]
    changed_astray: f64,
    /// Of the words that hold a character users skip (an apostrophe, the
    /// Persian half-space, a sign the layout has only on Shift; an elided
    /// word and the next, `c'est`), the share autocorrect writes right
    /// typed without it, on the keys' centres, percent; and how many.
    #[serde(default)]
    skipped_right: f64,
    #[serde(default)]
    skipped_words: usize,
    /// The layout the taps were simulated on.
    #[serde(default)]
    layout: String,
    /// Of the simulated taps on a key, the share that typed another letter,
    /// and the share that typed none (on no letter key), percent.
    #[serde(default)]
    stray_wrong: f64,
    #[serde(default)]
    stray_lost: f64,
    /// The share of letters with no key on either view, typed exactly,
    /// percent.
    #[serde(default)]
    unkeyed: f64,
    /// Mean time per suggestion request, milliseconds (informational:
    /// machine-dependent, never compared).
    ms_per_request: f64,
    /// With `--mix`: the words of the other language's sentences, keystroke
    /// savings on them, and the share of them, typed exactly, that
    /// autocorrect would change, percent.
    #[serde(default, skip_serializing_if = "is_zero")]
    other_words: usize,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    ksr_other: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    changed_exact_other: f64,
    /// Typed through a composer, its keys Latin letters that compose its
    /// script (a Ge'ez keyboard's, a transliteration table's): no
    /// correction is measured, `unkeyed` is the share of words with letters
    /// it has no keys for, and `right_in_strip` that of the others it
    /// offers or writes right.
    #[serde(default, skip_serializing_if = "is_false")]
    composer: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's signature
fn is_false(b: &bool) -> bool {
    !*b
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's signature
fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's signature
fn is_zero_f64(x: &f64) -> bool {
    *x == 0.0
}

/// One word to type: the sentence's last two words before it, and it.
struct Item {
    context: Vec<String>,
    target: String,
    /// Other characters come first in its token (`(see`, `«Oui`): the
    /// daemon offers no next word there, since a tap would glue it on.
    lead: bool,
    /// The text has a space after it: it is its token's last word.
    space_after: bool,
    /// A tap types no space after it: the next word is glued on (`l'`).
    glues: bool,
    /// Where it is in the text: its line, its token in the line, and its
    /// place in the token, which its simulated taps are drawn from.
    at: u64,
    /// Its capitals as the text writes them, after another word
    /// (`Splitter::case_mask`); none at a sentence's start, where they say
    /// nothing of the word.
    case: Option<u64>,
    /// What the text has right after it, when it ends its token.
    follows: Follows,
    /// The words of its sentence before it: which language the sentence
    /// is in, as far as they say.
    sentence: Vec<String>,
    /// It is from the other language's sentences (`--mix`).
    other: bool,
}

/// What the text has right after a word that ends its token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Follows {
    /// A space before the next word, or the line's end.
    Space,
    /// Punctuation `c`: right after the word, or after a space (`spaced`:
    /// French `Bonjour ?`, an opening bracket).
    Punct { c: char, spaced: bool },
}

/// A word as a user who skips `skips` types it, and what autocorrect
/// should make of that: the word without them, but its first character
/// (`dont` for `don't`, `मै` for `मैं`); or an elided word and `next`, the
/// word glued on after it, typed as one without the apostrophe (`cest`
/// for `c'est`). `None` when the word holds none, or what is left is
/// shorter than two characters.
fn skipped_typing(it: &Item, next: Option<&Item>, skips: &[char]) -> Option<(String, String)> {
    let (typed, want) = match next {
        Some(n) if it.glues && !it.space_after => {
            let head = it.target.strip_suffix(['\'', '\u{2019}'])?;
            (
                format!("{head}{}", n.target),
                format!("{}{}", it.target, n.target),
            )
        }
        _ if it.glues => return None,
        _ => {
            let typed: String = it
                .target
                .chars()
                .enumerate()
                .filter(|&(j, c)| j == 0 || !skips.contains(&c))
                .map(|(_, c)| c)
                .collect();
            (typed, it.target.clone())
        }
    };
    (typed != want && typed.chars().count() >= 2).then_some((typed, want))
}

/// What `rest`, the line after a word that ends its token, has first.
fn follows(rest: &str) -> Follows {
    let after = rest.trim_start();
    let spaced = after.len() < rest.len();
    match after.chars().next() {
        None => Follows::Space,
        Some(c) if spaced && c.is_alphanumeric() => Follows::Space,
        Some(c) => Follows::Punct { c, spaced },
    }
}

/// Keys it costs to put right the space a strip word typed after `word`,
/// where the text has punctuation `c` right after it (`spaced`: after a
/// space): none when the text rules move it or keep it as the text has it;
/// two when they keep a space the text does not have (Backspace before
/// `c`, then the space after it by hand); three when they take away one
/// it has (Backspace, a space, and the one after `c`).
fn spacing_cost(rules: &Rules, word: &str, c: char, spaced: bool) -> usize {
    let before = format!("{word} ");
    let result: String = match rules.typed(&before, true, &c.to_string()) {
        None => format!("{before}{c}"),
        Some(e) => before
            .chars()
            .take(before.chars().count() - e.delete)
            .chain(e.insert.chars())
            .collect(),
    };
    let kept = result
        .chars()
        .nth(word.chars().count())
        .is_some_and(char::is_whitespace);
    match (kept, spaced) {
        (true, false) => 2,
        (false, true) => 3,
        _ => 0,
    }
}

/// A word's place in the text, as a key for its simulated taps: the same
/// for the same word under any word rule that reads its token whole.
fn place(line: usize, token: usize, piece: usize) -> u64 {
    ((line as u64) << 24) ^ ((token as u64) << 8) ^ piece as u64
}

/// The words of `text`, line by line, as the daemon reads them and the
/// models were trained (`osk_data::words`), each with the last two words
/// of its sentence before it: the context, which a sentence's first word
/// has the sentence start for (`SENTENCE_START`), and a word after a token
/// with no word in it nothing, as in the daemon.
///
/// `max` caps the tokens read (those with a word in them), not the words:
/// a word rule that finds more words in a token measures the same text.
///
/// `mixed`: the text's odd lines are another language's (`--mix`), their
/// words marked [`Item::other`].
fn items_mixed(text: &str, max: usize, splitter: &Splitter, mixed: bool) -> Vec<Item> {
    let mut out = Vec::new();
    let mut tokens = 0usize;
    for (line_no, line) in text.lines().enumerate() {
        let mut context: Vec<String> = Vec::new();
        let mut sentence: Vec<String> = Vec::new();
        let mut token_started = true;
        // The token's place in the line, and the word's in the token.
        let (mut token_no, mut piece_no) = (0usize, 0usize);
        for w in splitter.words(line) {
            if token_started {
                if tokens == max {
                    return out;
                }
                tokens += 1;
                token_no = line[..w.range.start].split_whitespace().count();
                piece_no = 0;
            } else {
                piece_no += 1;
            }
            token_started = w.last_in_token;
            // As the keyboard reads it: a sentence's first word after the
            // sentence start, a word after a break after nothing.
            match w.start {
                Start::Sentence => {
                    context = vec![SENTENCE_START.to_string()];
                    sentence.clear();
                }
                Start::Break => context.clear(),
                Start::Follows => {}
            }
            out.push(Item {
                context: context.clone(),
                target: w.text.clone(),
                lead: w.after_other,
                space_after: w.last_in_token,
                glues: splitter.glues_on(&w.text),
                at: place(line_no, token_no, piece_no),
                case: (w.start == Start::Follows)
                    .then(|| splitter.case_mask(&line[w.range.clone()]))
                    .flatten(),
                follows: if w.last_in_token {
                    follows(&line[w.range.end..])
                } else {
                    Follows::Space
                },
                sentence: sentence.clone(),
                other: mixed && line_no % 2 == 1,
            });
            sentence.push(w.text.clone());
            context.push(w.text);
            if context.len() > 2 {
                context.remove(0);
            }
        }
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn pct(a: usize, b: usize) -> f64 {
    if b == 0 {
        0.0
    } else {
        100.0 * a as f64 / b as f64
    }
}

/// Round to two decimals, so the JSON says what the table says.
fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// The layout a language is measured on: its keys on the letters' view,
/// where taps are measured (and the daemon measures them), and on the
/// Shift view, where the letters that only it has are tapped.
struct Board {
    /// The layout's id.
    layout: String,
    base: KeyMap,
    shift: KeyMap,
    /// Every key of each view, with its letter if it has one: a tap that
    /// lands on no letter key types no letter.
    base_rects: Vec<(geometry::KeyRect, Option<char>)>,
    shift_rects: Vec<(geometry::KeyRect, Option<char>)>,
    /// What each character the layout types costs, in taps ([`tap_costs`]).
    taps: HashMap<char, usize>,
}

/// The character a key, or a long press's alternative, types: its text,
/// or for a key code its label, when that is one character.
fn typed_char(label: &str, output: &KeyOutput) -> Option<char> {
    let one = |s: &str| {
        let mut cs = s.chars();
        cs.next().filter(|_| cs.next().is_none())
    };
    match output {
        KeyOutput::Text { text } => one(text),
        KeyOutput::Keycode { .. } => one(label),
        _ => None,
    }
}

/// What each character costs to type on `layout`, in taps, the cheapest
/// way: 1 on the base view; on another view, the taps that reach it from
/// the base view, the key, and the taps back (Shift is one-shot: 2 for a
/// letter on it alone; 3 for an apostrophe on the first symbol page); a
/// long press 1 more than its key; a dead key then a letter, the two
/// together. The typographic apostrophe and hyphens cost what the plain
/// ones do, as the lexicon spells them so. A character not here costs 1.
fn tap_costs(layout: &LayoutDef) -> HashMap<char, usize> {
    let views = [
        ViewId::Base,
        ViewId::Shift,
        ViewId::Symbol1,
        ViewId::Symbol2,
    ];
    // The views one tap from `from`: its view keys, and Shift.
    let next = |from: ViewId| -> Vec<ViewId> {
        layout.view(from).map_or_else(Vec::new, |v| {
            v.rows
                .iter()
                .flat_map(|r| &r.keys)
                .filter_map(|k| match k.action {
                    Some(KeyAction::SwitchView(to)) => Some(to),
                    Some(KeyAction::Shift) if from == ViewId::Shift => Some(ViewId::Base),
                    Some(KeyAction::Shift) => Some(ViewId::Shift),
                    _ => None,
                })
                .collect()
        })
    };
    // Taps from `from` to every view it reaches.
    let taps_from = |from: ViewId| -> HashMap<ViewId, usize> {
        let mut dist = HashMap::from([(from, 0usize)]);
        let mut queue = std::collections::VecDeque::from([from]);
        while let Some(v) = queue.pop_front() {
            let d = dist[&v];
            for to in next(v) {
                if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(to) {
                    e.insert(d + 1);
                    queue.push_back(to);
                }
            }
        }
        dist
    };
    let reach = taps_from(ViewId::Base);
    let mut out: HashMap<char, usize> = HashMap::new();
    let put = |out: &mut HashMap<char, usize>, c: char, cost: usize| {
        let slot = out.entry(c).or_insert(cost);
        *slot = (*slot).min(cost);
    };
    let mut dead: Vec<(char, usize)> = Vec::new();
    for view in views {
        let (Some(v), Some(&to)) = (layout.view(view), reach.get(&view)) else {
            continue;
        };
        let back = match view {
            ViewId::Base | ViewId::Shift => 0,
            _ => taps_from(view).get(&ViewId::Base).copied().unwrap_or(1),
        };
        let key = to + 1 + back;
        for k in v.rows.iter().flat_map(|r| &r.keys) {
            if let Some(c) = typed_char(&k.label, &k.output) {
                put(&mut out, c, key);
            }
            if let KeyOutput::DeadKey { mark } = k.output {
                dead.push((mark, key));
            }
            for alt in &k.long_press {
                if let Some(c) = typed_char("", alt) {
                    put(&mut out, c, key + 1);
                }
            }
        }
    }
    let letters: Vec<(char, usize)> = out.iter().map(|(&c, &n)| (c, n)).collect();
    for (mark, cost) in dead {
        for &(base, n) in &letters {
            let composed = osk_core::deadkey::compose(base, mark);
            let mut cs = composed.chars();
            if let (Some(c), None) = (cs.next(), cs.next()) {
                put(&mut out, c, cost + n);
            }
        }
    }
    for (plain, others) in [
        ('\'', &['\u{2019}'][..]),
        ('-', &['\u{2010}', '\u{2011}'][..]),
    ] {
        if let Some(&n) = std::iter::once(&plain)
            .chain(others)
            .filter_map(|c| out.get(c))
            .min()
        {
            put(&mut out, plain, n);
        }
    }
    out
}

/// Every key of `view`, with its letter if it is a letter key.
fn view_rects(layout: &LayoutDef, view: ViewId) -> Vec<(geometry::KeyRect, Option<char>)> {
    let Some(v) = layout.view(view) else {
        return Vec::new();
    };
    geometry::key_rects(layout, view, PANEL.0, PANEL.1)
        .into_iter()
        .map(|r| {
            let letter = v
                .rows
                .get(r.row)
                .and_then(|row| row.keys.get(r.col))
                .and_then(|k| correct::key_letter(&k.label))
                .map(correct::lower);
            (r, letter)
        })
        .collect()
}

/// The layout `lang` is measured on, from `catalog`: the one named after
/// it, else the daemon's default (`us`) if it predicts the language, else
/// the first that does. `None` when none does.
fn board_for(lang: &str, catalog: &LayoutCatalog) -> anyhow::Result<Option<Board>> {
    let predicts = |id: &str, l: &LayoutDef| {
        l.prediction_enabled
            && l.ime.is_none()
            && l.prediction_lang.as_deref().unwrap_or(id) == lang
    };
    let found = catalog
        .get(lang)
        .filter(|l| predicts(lang, l))
        .map(|l| (lang, l))
        .or_else(|| {
            catalog
                .get("us")
                .filter(|l| predicts("us", l))
                .map(|l| ("us", l))
        })
        .or_else(|| catalog.iter().find(|(id, l)| predicts(id, l)));
    Ok(found.map(|(id, l)| Board {
        layout: id.to_string(),
        base: KeyMap::from_layout(l, ViewId::Base, PANEL.0, PANEL.1),
        shift: KeyMap::from_layout(l, ViewId::Shift, PANEL.0, PANEL.1),
        base_rects: view_rects(l, ViewId::Base),
        shift_rects: view_rects(l, ViewId::Shift),
        taps: tap_costs(l),
    }))
}

/// splitmix64: a well-mixed hash, for taps that come out the same every run.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Two independent standard normal draws for `key` (Box–Muller).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn normal2(key: u64) -> (f32, f32) {
    let unit = |x: u64| ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let (a, b) = (unit(mix(key)), unit(mix(key ^ 0x5851_F42D_4C95_7F2D)));
    let r = (-2.0 * a.ln()).sqrt();
    let t = std::f64::consts::TAU * b;
    ((r * t.cos()) as f32, (r * t.sin()) as f32)
}

/// What the simulated taps did, for the measure's own error rates.
#[derive(Default)]
struct Strays {
    /// Letters with a key, on either view.
    keyed: usize,
    /// ... that typed another letter.
    wrong: usize,
    /// ... that landed on no letter key, and typed none.
    lost: usize,
    /// Letters with no key on either view, typed exactly.
    unkeyed: usize,
}

/// `word` tapped with each tap `noise` key sizes astray, at random for
/// `key`. A letter on the letters' view is tapped there, and keeps where it
/// landed, as the daemon keeps it; one only on the Shift view is tapped
/// there and, as in the daemon, goes in without its position. A tap types
/// the letter of the key it lands on, and none when it lands on no letter
/// key (Shift, a spacer, the space bar, off the panel). A letter with no
/// key at all (one from a long press, say) is typed exactly. With
/// probability `slips`, a letter slips: its tap is missed, doubled, or
/// swapped with the next one's.
fn taps_astray(
    word: &str,
    board: &Board,
    noise: f32,
    slips: f32,
    key: u64,
    strays: &mut Strays,
) -> Vec<Tap> {
    let mut tap = |c: char, j: u64| -> Option<Tap> {
        let (k, rects, measured) = match (board.base.key(c), board.shift.key(c)) {
            (Some(k), _) => (k, &board.base_rects, true),
            (None, Some(k)) => (k, &board.shift_rects, false),
            (None, None) => {
                strays.unkeyed += 1;
                return Some(Tap {
                    letter: c,
                    at: None,
                });
            }
        };
        strays.keyed += 1;
        let (dx, dy) = normal2(mix(key ^ j));
        let at = Pt {
            x: k.center.x + dx * noise * k.width,
            y: k.center.y + dy * noise * k.height,
        };
        let Some(letter) = rects
            .iter()
            .find(|(r, _)| r.contains(at.x, at.y))
            .and_then(|(_, l)| *l)
        else {
            strays.lost += 1;
            return None;
        };
        strays.wrong += usize::from(letter != correct::lower(c));
        Some(Tap {
            letter,
            at: measured.then_some(at),
        })
    };
    let letters: Vec<char> = word.chars().collect();
    let mut out = Vec::new();
    let mut j = 0;
    while j < letters.len() {
        let n = j as u64;
        #[allow(clippy::cast_precision_loss)]
        let roll = (mix(key ^ n ^ 0xA5A5_0000) >> 11) as f64 / (1u64 << 53) as f64;
        if roll < f64::from(slips) {
            match mix(key ^ n ^ 0x5A5A_0000) % 3 {
                0 => {} // missed
                1 => {
                    out.extend(tap(letters[j], n));
                    out.extend(tap(letters[j], n ^ 0x1000));
                }
                _ if j + 1 < letters.len() => {
                    out.extend(tap(letters[j + 1], n + 1));
                    out.extend(tap(letters[j], n));
                    j += 1;
                }
                _ => out.extend(tap(letters[j], n)),
            }
        } else {
            out.extend(tap(letters[j], n));
        }
        j += 1;
    }
    out
}

/// A word in progress as the strip is asked for it.
enum Input {
    /// Its letters.
    Letters(String),
    /// Its taps: where they landed, for the corrector that reads that.
    Taps(Vec<Tap>),
}

/// The held-out text of two languages, `a`'s lines and `b`'s, every other
/// line, as long as both have lines.
fn interleave(a: &str, b: &str) -> String {
    a.lines()
        .zip(b.lines())
        .flat_map(|(x, y)| [x, y])
        .collect::<Vec<_>>()
        .join("\n")
}

/// What space commits after `typed`, with autocorrect on.
fn on_space(typed: &str, strip: &Strip) -> String {
    strip
        .correction
        .clone()
        .unwrap_or_else(|| typed.to_string())
}

/// A language's models, as measured ([`models`]).
struct Models {
    dict: Box<dyn Dictionary>,
    rescorer: Box<dyn Rescorer + Send + Sync>,
    /// sha256 of the dialect flags read, if any; empty without.
    dialects_sha256: String,
}

/// The language's dictionary and rescorer, read as the variety of it that
/// `dialects` names (`en-GB`), from the data's dialect flags, as the
/// daemon reads them with `--dialect`.
fn models(
    data: &Path,
    lang: &str,
    dialects: &[String],
    lexicon: FstDictionary,
    rescorer: NgramRescorer,
) -> anyhow::Result<Models> {
    let region = dialects
        .iter()
        .filter_map(|tag| tag.split_once('-'))
        .find(|(l, _)| *l == lang)
        .map(|(_, region)| region);
    let Some(region) = region else {
        return Ok(Models {
            dict: Box::new(lexicon),
            rescorer: Box::new(rescorer),
            dialects_sha256: String::new(),
        });
    };
    let path = data.join(format!("predict/{lang}.dialects.bin"));
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let table = Dialects::from_bytes(&bytes)
        .with_context(|| format!("{} does not decode", path.display()))?;
    let variety = Arc::new(
        Variety::new(lang, table, region, &lexicon)
            .with_context(|| format!("`{lang}` has no variety `{region}`"))?,
    );
    Ok(Models {
        dict: Box::new(VarietyDictionary::new(lexicon, Arc::clone(&variety))),
        rescorer: Box::new(VarietyRescorer::new(Arc::new(rescorer), variety)),
        dialects_sha256: sha256_hex(&bytes),
    })
}

/// How `lang`'s text is cut into words, as the daemon cuts it: with its
/// word list from `data` where it is written without spaces between words
/// (Thai), which it cannot be measured without.
fn splitter_for(data: &Path, lang: &str) -> anyhow::Result<Splitter> {
    let splitter = Splitter::new(lang);
    if !splitter.wants_word_list() {
        return Ok(splitter);
    }
    let Some(list) = osk_core::context::word_list_from(data, lang) else {
        bail!(
            "{lang} is written without spaces between words, and its word list is not in {}",
            data.join("wordbreak").display()
        );
    };
    Ok(splitter.with_word_list(Arc::new(list)))
}

fn measure_lang(
    data: &Path,
    catalog: &LayoutCatalog,
    eval_file: &Path,
    lang: &str,
    max: usize,
    how: &How,
) -> anyhow::Result<LangResult> {
    let read = |p: PathBuf| fs::read(&p).with_context(|| format!("reading {}", p.display()));
    let fst_bytes = read(data.join(format!("predict/{lang}.fst")))?;
    let ngram_bytes = read(data.join(format!("predict/{lang}.ngram.bin")))?;
    let eval_bytes = read(eval_file.to_path_buf())?;
    let lexicon = FstDictionary::from_bytes(fst_bytes.clone())
        .with_context(|| format!("predict/{lang}.fst is not an FST"))?
        .with_lang(lang);
    let ngram = NgramModel::from_bytes(&ngram_bytes)
        .with_context(|| format!("predict/{lang}.ngram.bin does not decode"))?;
    let Models {
        dict,
        rescorer,
        dialects_sha256,
    } = models(
        data,
        lang,
        &how.dialects,
        lexicon,
        NgramRescorer::new(ngram),
    )?;
    // The words' usual forms, when the data has them: without, every word
    // is offered in lower case.
    let forms = fs::read(data.join(format!("predict/{lang}.forms.fst")))
        .ok()
        .and_then(|b| UsualForms::from_bytes(lang, b).ok());
    // The text rules, as the keyboard reads them: the language's, then
    // every language's. They say what becomes of the space a strip word
    // typed before punctuation, and where autocorrect acts besides space.
    let mut rule_files = Vec::new();
    let mut rules_bytes = Vec::new();
    for name in [lang, "all"] {
        let path = data.join(format!("rules/{name}.weir"));
        if let Ok(src) = fs::read_to_string(&path) {
            rules_bytes.extend_from_slice(src.as_bytes());
            rule_files.push(
                RuleFile::parse(&format!("rules/{name}.weir"), &src)
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            );
        }
    }
    let rules = Rules::new(rule_files).map_err(|e| anyhow::anyhow!("{e}"))?;
    // The other languages typed with it (`--languages`), as the daemon
    // loads them: read as their varieties.
    let mut others: Vec<Models> = Vec::new();
    for other in how.languages.iter().filter(|l| *l != lang) {
        let fst = read(data.join(format!("predict/{other}.fst")))?;
        let ngram = read(data.join(format!("predict/{other}.ngram.bin")))?;
        let lexicon = FstDictionary::from_bytes(fst)
            .with_context(|| format!("predict/{other}.fst is not an FST"))?
            .with_lang(other);
        let ngram = NgramModel::from_bytes(&ngram)
            .with_context(|| format!("predict/{other}.ngram.bin does not decode"))?;
        others.push(models(
            data,
            other,
            &how.dialects,
            lexicon,
            NgramRescorer::new(ngram),
        )?);
    }
    // With `--mix`, the other language's sentences every other line.
    let mixed_with = how.mix.as_deref().filter(|m| *m != lang);
    let mix_bytes = match mixed_with {
        Some(m) => Some(read(eval_file.with_file_name(format!("{m}.txt")))?),
        None => None,
    };
    let mix_forms = mixed_with.and_then(|m| {
        fs::read(data.join(format!("predict/{m}.forms.fst")))
            .ok()
            .and_then(|b| UsualForms::from_bytes(m, b).ok())
    });
    let text = String::from_utf8_lossy(&eval_bytes);
    let text = match &mix_bytes {
        Some(b) => interleave(&text, &String::from_utf8_lossy(b)),
        None => text.into_owned(),
    };
    let its = items_mixed(&text, max, &splitter_for(data, lang)?, mixed_with.is_some());
    let board = board_for(lang, catalog)?;
    let Some(board) = board.filter(|b| !b.base.is_empty()) else {
        // A language typed through the Ge'ez composer: its words' keys
        // through it, its strip the composer's.
        if let Some(layout) = geez_layout_for(lang, catalog) {
            let mut r = measure_geez(&its, &fst_bytes, &ngram_bytes, lang, how.next_word)?;
            r.layout = layout;
            r.eval_sha256 = sha256_hex(&eval_bytes);
            r.rules_sha256 = sha256_hex(&rules_bytes);
            r.dialects_sha256 = dialects_sha256;
            return Ok(r);
        }
        // One typed through its transliteration table (Vai's): its words'
        // keys on its layout through a composer of the table.
        if let Some((id, layout)) = translit_layout_for(lang, catalog) {
            let scheme = load_translit_from(data, lang)
                .with_context(|| format!("translit/{lang}.txt does not read"))?;
            let taps = tap_costs(layout);
            let mut r = measure_translit(
                &its,
                &fst_bytes,
                &ngram_bytes,
                lang,
                scheme,
                &taps,
                how.next_word,
            )?;
            r.layout = id;
            r.eval_sha256 = sha256_hex(&eval_bytes);
            r.rules_sha256 = sha256_hex(&rules_bytes);
            r.dialects_sha256 = dialects_sha256;
            return Ok(r);
        }
        bail!(
            "no layout in {} with letter keys predicts `{lang}` (its pack's), so its taps \
             cannot be simulated",
            data.join("layouts").display()
        );
    };
    let keys = &board.base;
    // What typing a character costs in taps on the layout.
    let taps = |c: char| board.taps.get(&c).copied().unwrap_or(1);
    let lang_key = lang.bytes().fold(0xCBF2_9CE4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    });
    // The lexicons of the languages typed, the measured one first.
    let dicts: Vec<&dyn Dictionary> = std::iter::once(&*dict)
        .chain(others.iter().map(|m| &*m.dict))
        .collect();
    let rescorers: Vec<&dyn Rescorer> = std::iter::once(&*rescorer as &dyn Rescorer)
        .chain(others.iter().map(|m| &*m.rescorer as &dyn Rescorer))
        .collect();
    let engine_of = |i: usize, it: &Item, input: &Input| {
        let mut e = SuggestionEngine::new(dicts[i], rescorers[i]);
        e.set_context_words(it.context.iter().cloned());
        match how.corrector {
            Corrector::Touch | Corrector::Letters => e.set_keys(keys),
            Corrector::None => {}
        }
        match input {
            Input::Letters(word) => e.set_word_in_progress(word.clone()),
            Input::Taps(taps) if how.corrector == Corrector::Touch => e.set_taps(taps.clone()),
            Input::Taps(taps) => {
                e.set_word_in_progress(taps.iter().map(|t| t.letter).collect::<String>());
            }
        }
        e
    };
    // The strip for `it` as `input` types it: the language's own, or with
    // others typed too, all of theirs, each weighed by `weights`
    // ([`languages::weights`]).
    let strip_for = |it: &Item, input: &Input, weights: &[f32]| -> Strip {
        if dicts.len() == 1 {
            return engine_of(0, it, input).strip(STRIP);
        }
        let parts: Vec<(f32, StripParts)> = (0..dicts.len())
            .map(|i| (weights[i], engine_of(i, it, input).strip_parts(STRIP)))
            .collect();
        mix_strips(&parts, STRIP)
    };
    let (mut changed, mut typed_right, mut after_space, mut in_strip) = (0, 0, 0, 0);
    let mut cost_astray = 0usize;
    // Words the correction measures are over: those a space ends.
    let mut corrected = 0usize;
    let mut strays = Strays::default();
    // Words whose taps all typed them right, and of those, the ones space
    // still changed.
    let mut changed_astray = 0usize;

    let (mut base, mut cost, mut requests) = (0usize, 0usize, 0usize);
    // The characters typed out, for what each costs in taps.
    let mut chars = 0usize;
    let mut at = [0usize; 3];
    let mut long_enough = [0usize; 3];
    let mut before = 0usize;
    // Words whose next-word strip was read: not words a tap could not
    // take, nor words after opening punctuation.
    let mut offered = 0usize;
    let started = Instant::now();
    // Words after another word, and of those the ones the strip offers
    // written as the text writes them.
    let (mut cased, mut cased_right) = (0usize, 0usize);
    // What one user taught the strip so far, with --learn: in each
    // language typed, what was learned in it.
    let mut users: Vec<UserWords> = if how.learn {
        dicts.iter().map(|_| UserWords::new()).collect()
    } else {
        Vec::new()
    };
    // With --mix, the other language's words: their keystrokes, and the
    // ones autocorrect would change.
    let (mut base_other, mut cost_other, mut other_words) = (0usize, 0usize, 0usize);
    let (mut changed_other, mut corrected_other) = (0usize, 0usize);
    for it in &its {
        // How likely each language typed is to be the sentence's.
        let weights = if dicts.len() == 1 {
            vec![1.0]
        } else {
            let words: Vec<&str> = it.sentence.iter().map(String::as_str).collect();
            languages::weights(&dicts, &words)
        };
        other_words += usize::from(it.other);
        // Once typed, the word is learned, in the language it is likeliest
        // in, and the pair it ends; whatever the measures below skip it for.
        let learn_it = |users: &mut Vec<UserWords>| {
            if users.is_empty() {
                return;
            }
            let u = &mut users[languages::language_of(&dicts, &weights, &it.target)];
            u.record(&it.target);
            if let Some(prev) = it.context.last() {
                u.record_pair(prev, &it.target);
            }
        };
        if let Some(mask) = it.case {
            cased += 1;
            let forms = if it.other { &mix_forms } else { &forms };
            cased_right += usize::from(forms.as_ref().map_or(0, |f| f.mask(&it.target)) == mask);
        }
        let letters: Vec<char> = it.target.chars().collect();
        let len = letters.len();
        // What the first k characters cost in taps, for k = 0..=len.
        let pre: Vec<usize> = std::iter::once(0)
            .chain(letters.iter().scan(0, |sum, c| {
                *sum += taps(*c);
                Some(*sum)
            }))
            .collect();
        // Typed out: every character, then the space the text has after it.
        let typed_out = pre[len] + usize::from(it.space_after);
        base += typed_out;
        if it.other {
            base_other += typed_out;
        }
        chars += len + usize::from(it.space_after);
        if !it.space_after && !it.glues {
            // A tap would type a space the text does not have (`a,b`):
            // typed out, exactly and astray alike, and left out of the
            // correction measures.
            cost += typed_out;
            cost_astray += typed_out;
            if it.other {
                cost_other += typed_out;
            }
            learn_it(&mut users);
            continue;
        }
        // A tap, and the space after it when the text has one the tap does
        // not type (an elided word written with a space after it).
        let tap = 1 + usize::from(it.glues && it.space_after);
        // And putting right the space the tap typed, where punctuation
        // comes next and the text rules leave it otherwise than the text.
        let spacing = match it.follows {
            Follows::Punct { c, spaced } if !it.glues => {
                spacing_cost(&rules, &it.target, c, spaced)
            }
            _ => 0,
        };
        let mut word_cost = typed_out;
        let mut found = false;
        // k letters typed; k = 0 is the strip before the first one, where
        // the daemon offers next words only at a word's start.
        let first = usize::from(!how.next_word || it.lead);
        if first == 0 {
            offered += 1;
        }
        for k in first..len {
            let prefix: String = letters[..k].iter().collect();
            let shown: Vec<String> = strip_for(it, &Input::Letters(prefix.clone()), &weights)
                .suggestions
                .into_iter()
                .map(|s| s.word)
                .collect();
            // What was learned first, then the models' words, as the
            // daemon folds them: each language's store in turn, the
            // likeliest language's first.
            let strip: Vec<String> = if users.is_empty() {
                shown
            } else {
                let known = |w: &str| dicts.iter().any(|d| d.unigram(w).is_some());
                let mut order: Vec<usize> = (0..users.len()).collect();
                order.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]));
                let mut s = shown;
                for i in order {
                    s = users[i].fold(it.context.last().map(String::as_str), &prefix, &known, s);
                }
                s.truncate(STRIP);
                s
            };
            let hit = strip.contains(&it.target);
            requests += 1;
            if k == 0 {
                before += usize::from(hit);
            } else if k <= 3 {
                long_enough[k - 1] += 1;
                at[k - 1] += usize::from(hit);
            }
            if hit && !found {
                found = true;
                // k characters, then one tap on the suggestion, unless
                // putting its space right makes typing it out cheaper.
                word_cost = (pre[k] + tap + spacing).min(typed_out);
            }
            if found && k >= 3 {
                break;
            }
        }
        cost += word_cost;
        if it.other {
            cost_other += word_cost;
        }
        // Autocorrect acts on space: a word the next one is glued on to
        // gets none, and is left out of the measures with the taps astray.
        if !it.space_after {
            cost_astray += word_cost;
            learn_it(&mut users);
            continue;
        }
        // And on the punctuation the text rules say it acts on as on space:
        // a word other punctuation ends is committed as its taps typed it,
        // and left out of the correction measures.
        let corrects = match it.follows {
            Follows::Space | Follows::Punct { spaced: true, .. } => true,
            Follows::Punct { c, spaced: false } => rules.corrects(&it.target, &c.to_string()),
        };
        if corrects {
            corrected += 1;
            // The whole word typed exactly: does autocorrect leave it alone?
            let strip = strip_for(it, &Input::Letters(it.target.clone()), &weights);
            let change = usize::from(on_space(&it.target, &strip) != it.target);
            changed += change;
            if it.other {
                corrected_other += 1;
                changed_other += change;
            }
        }
        // And with the taps astray.
        let taps = taps_astray(
            &it.target,
            &board,
            how.noise,
            how.slips,
            mix(mix(how.seed ^ lang_key) ^ it.at),
            &mut strays,
        );
        let typed: String = taps.iter().map(|t| t.letter).collect();
        let tapped = |taps: &[Tap]| strip_for(it, &Input::Taps(taps.to_vec()), &weights);
        let strip = tapped(&taps);
        let committed = if corrects {
            on_space(&typed, &strip)
        } else {
            typed.clone()
        };
        if corrects {
            typed_right += usize::from(typed == it.target);
            after_space += usize::from(committed == it.target);
            changed_astray += usize::from(typed == it.target && committed != it.target);
            in_strip += usize::from(
                typed == it.target || strip.suggestions.iter().any(|s| s.word == it.target),
            );
        }
        // Keystroke savings with the taps astray: the strip is read after
        // each tap as before, and a word space commits wrong costs what it
        // takes to delete it and type it again.
        let mut word_astray = if committed == it.target {
            typed_out
        } else {
            3 * typed_out
        };
        // The strip after every tap, the last one's included (the strip
        // already in hand); a word taken from it never costs more than
        // space would have charged.
        for k in first..=taps.len() {
            let shown = if k == taps.len() {
                strip.suggestions.iter().any(|s| s.word == it.target)
            } else {
                requests += 1;
                tapped(&taps[..k])
                    .suggestions
                    .iter()
                    .any(|s| s.word == it.target)
            };
            if shown {
                word_astray = word_astray.min(pre[k.min(len)] + tap + spacing);
                break;
            }
        }
        cost_astray += word_astray;
        requests += 1 + usize::from(corrects);
        learn_it(&mut users);
    }
    // Words typed without the characters users skip: does autocorrect put
    // them back? Taps on the keys' centres.
    let (mut skipped_words, mut skipped_right) = (0usize, 0usize);
    if how.corrector != Corrector::None {
        for (i, it) in its.iter().enumerate() {
            let skipped = skipped_typing(it, its.get(i + 1), keys.skips());
            if let Some((typed, want)) = skipped {
                let weights = if dicts.len() == 1 {
                    vec![1.0]
                } else {
                    let words: Vec<&str> = it.sentence.iter().map(String::as_str).collect();
                    languages::weights(&dicts, &words)
                };
                let strip = strip_for(it, &Input::Letters(typed.clone()), &weights);
                skipped_words += 1;
                skipped_right += usize::from(on_space(&typed, &strip) == want);
                requests += 1;
            }
        }
    }
    let secs = started.elapsed().as_secs_f64();
    let oov = its
        .iter()
        .filter(|i| dicts.iter().all(|d| d.unigram(&i.target).is_none()))
        .count();
    #[allow(clippy::cast_precision_loss)]
    let ms_per_request = 1000.0 * secs / requests.max(1) as f64;
    Ok(LangResult {
        words: its.len(),
        base,
        cost,
        cost_astray,
        eval_sha256: match &mix_bytes {
            Some(b) => sha256_hex(&[eval_bytes.as_slice(), b.as_slice()].concat()),
            None => sha256_hex(&eval_bytes),
        },
        lexicon_sha256: sha256_hex(&fst_bytes),
        ngram_sha256: sha256_hex(&ngram_bytes),
        rules_sha256: sha256_hex(&rules_bytes),
        dialects_sha256,
        // No words, nothing saved: an empty held-out file must not read
        // as perfect prediction.
        ksr: if base == 0 {
            0.0
        } else {
            r2(100.0 - pct(cost, base))
        },
        #[allow(clippy::cast_precision_loss)]
        taps_per_char: r2(base as f64 / chars.max(1) as f64),
        strip_before: r2(pct(before, offered)),
        strip_after: [0, 1, 2].map(|i| r2(pct(at[i], long_enough[i]))),
        oov: r2(pct(oov, its.len())),
        cased_right: r2(pct(cased_right, cased)),
        changed_exact: r2(pct(changed, corrected)),
        ksr_astray: if base == 0 {
            0.0
        } else {
            r2(100.0 - pct(cost_astray, base))
        },
        typed_right: r2(pct(typed_right, corrected)),
        right_after_space: r2(pct(after_space, corrected)),
        right_in_strip: r2(pct(in_strip, corrected)),
        changed_astray: r2(pct(changed_astray, typed_right)),
        skipped_right: r2(pct(skipped_right, skipped_words)),
        skipped_words,
        layout: board.layout,
        stray_wrong: r2(pct(strays.wrong, strays.keyed)),
        stray_lost: r2(pct(strays.lost, strays.keyed)),
        unkeyed: r2(pct(strays.unkeyed, strays.keyed + strays.unkeyed)),
        ms_per_request: (ms_per_request * 1000.0).round() / 1000.0,
        other_words,
        ksr_other: if base_other == 0 {
            0.0
        } else {
            r2(100.0 - pct(cost_other, base_other))
        },
        changed_exact_other: r2(pct(changed_other, corrected_other)),
        composer: false,
    })
}

/// The Ge'ez keyboard that predicts `lang` (its `prediction_lang`), when
/// one does: Amharic's, Tigrinya's.
fn geez_layout_for(lang: &str, catalog: &LayoutCatalog) -> Option<String> {
    catalog
        .iter()
        .find(|(_, l)| l.ime == Some(ImeKind::Geez) && l.prediction_lang.as_deref() == Some(lang))
        .map(|(id, _)| id.to_string())
}

/// The keyboard that types `lang` through its transliteration table (its
/// id, or its `prediction_lang`), when one does: Vai's.
fn translit_layout_for<'a>(
    lang: &str,
    catalog: &'a LayoutCatalog,
) -> Option<(String, &'a LayoutDef)> {
    catalog
        .iter()
        .find(|(id, l)| {
            l.ime == Some(ImeKind::Translit) && l.prediction_lang.as_deref().unwrap_or(id) == lang
        })
        .map(|(id, l)| (id.to_string(), l))
}

/// What typing a Ge'ez composer's key costs in taps: a capital two, Shift
/// and its key.
fn geez_taps(key: char) -> usize {
    if key.is_ascii_uppercase() { 2 } else { 1 }
}

/// A composer a language is typed through, as eval-predict reads it.
trait Composing: Ime {
    /// The words its strip offers now, which a tap types with a space.
    fn offered(&self) -> &[String];
    /// The words before the caret, said by one that knows the text.
    fn context(&mut self, words: &[&str]);
}

impl Composing for GeezComposer {
    fn offered(&self) -> &[String] {
        self.words()
    }

    fn context(&mut self, words: &[&str]) {
        self.set_context(words);
    }
}

impl Composing for TranslitComposer {
    fn offered(&self) -> &[String] {
        self.candidates()
    }

    fn context(&mut self, words: &[&str]) {
        self.set_context(words);
    }
}

/// The language's lexicon and n-grams, for a composer, and its lexicon
/// again, for the words it does not know.
fn composer_models(
    fst_bytes: &[u8],
    ngram_bytes: &[u8],
    lang: &str,
) -> anyhow::Result<(FstDictionary, FstDictionary, Arc<NgramModel>)> {
    let lexicon = || -> anyhow::Result<FstDictionary> {
        Ok(FstDictionary::from_bytes(fst_bytes.to_vec())
            .with_context(|| format!("predict/{lang}.fst is not an FST"))?
            .with_lang(lang))
    };
    let ngram = NgramModel::from_bytes(ngram_bytes)
        .with_context(|| format!("predict/{lang}.ngram.bin does not decode"))?;
    Ok((lexicon()?, lexicon()?, Arc::new(ngram)))
}

/// Keystroke savings of a language typed through a composer with its
/// lexicon and n-grams (the Ge'ez composer, a transliteration table's):
/// each held-out word's keys (`keys_for`: them and the taps on the strip's
/// last slot the word takes, a homophone's row for each, none for a word
/// the composer has no keys for), each key `taps` taps, typed after the
/// words before it in its sentence until the strip offers the word, which
/// a tap takes with a space; or else all its keys, those taps, and Space.
/// With `next_word`, the strip is read before the first key too, where the
/// composer offers the next words (not after opening punctuation, as on
/// the plain path). A word with no keys is left out, its share `unkeyed`;
/// a word that all its keys leave off the strip and the composer writes
/// otherwise (a reading the lexicon ranks below two others) costs its keys
/// and Space too, and the share the rest are is `right_in_strip`;
/// correction is not measured.
fn measure_composer(
    its: &[Item],
    composer: &mut dyn Composing,
    known: &FstDictionary,
    keys_for: &dyn Fn(&str) -> Option<(String, usize)>,
    taps: &dyn Fn(char) -> usize,
    next_word: bool,
) -> LangResult {
    let key_taps = |keys: &str| keys.chars().map(taps).sum::<usize>();
    let (mut words, mut unkeyed, mut oov, mut unoffered) = (0, 0, 0, 0);
    let (mut base, mut cost, mut chars) = (0, 0, 0);
    let (mut at, mut long_enough) = ([0usize; 3], [0usize; 3]);
    // Words whose strip was read before the first key, and of those the
    // ones it offered.
    let (mut offered, mut before) = (0usize, 0usize);
    let started = Instant::now();
    let mut requests = 0usize;
    for it in its {
        let Some((keys, cycles)) = keys_for(&it.target) else {
            unkeyed += 1;
            continue;
        };
        words += 1;
        oov += usize::from(known.unigram(&it.target).is_none());
        // The word and the space after it, typed out.
        let out = key_taps(&keys) + cycles + 1;
        base += out;
        chars += it.target.chars().count() + 1;
        composer.start();
        let context: Vec<&str> = it.context.iter().map(String::as_str).collect();
        composer.context(&context);
        let mut spent = None;
        if next_word && !it.lead {
            offered += 1;
            if composer
                .offered()
                .iter()
                .take(STRIP)
                .any(|w| *w == it.target)
            {
                before += 1;
                spent = Some(1);
            }
        }
        // As on the plain path, the strip is read on to three keys once the
        // word is found, for the shares after them, which are over the
        // words with keys left to type.
        let n_keys = keys.chars().count();
        let mut written = None;
        for (typed, key) in keys.chars().enumerate() {
            if spent.is_some() && typed >= 3 {
                break;
            }
            let r = composer.feed_key(&KeyEvent {
                text: key.to_string(),
                shift: false,
                time_ms: 0,
            });
            written = r.preedit.map(|(text, _, _)| text);
            requests += 1;
            let shown = composer
                .offered()
                .iter()
                .take(STRIP)
                .any(|w| *w == it.target);
            if typed < 3 && typed + 1 < n_keys {
                long_enough[typed] += 1;
                at[typed] += usize::from(shown);
            }
            if shown && spent.is_none() {
                let so_far: String = keys.chars().take(typed + 1).collect();
                spent = Some(key_taps(&so_far) + 1);
            }
        }
        // All typed, neither offered nor what Space writes (a homophone's
        // row aside, which the taps counted fix).
        if spent.is_none() && cycles == 0 && written.as_deref() != Some(it.target.as_str()) {
            unoffered += 1;
        }
        cost += spent.unwrap_or(out);
    }
    let secs = started.elapsed().as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    let ms_per_request = 1000.0 * secs / requests.max(1) as f64;
    LangResult {
        words,
        base,
        cost,
        cost_astray: cost,
        ksr: if base == 0 {
            0.0
        } else {
            r2(100.0 - pct(cost, base))
        },
        #[allow(clippy::cast_precision_loss)]
        taps_per_char: r2(base as f64 / chars.max(1) as f64),
        strip_before: r2(pct(before, offered)),
        strip_after: [0, 1, 2].map(|i| r2(pct(at[i], long_enough[i]))),
        oov: r2(pct(oov, words)),
        right_in_strip: r2(100.0 - pct(unoffered, words)),
        unkeyed: r2(pct(unkeyed, words + unkeyed)),
        ms_per_request: (ms_per_request * 1000.0).round() / 1000.0,
        composer: true,
        ..LangResult::default()
    }
}

/// Keystroke savings of a language typed through the Ge'ez composer
/// (Amharic's, Tigrinya's): each held-out word's keys as SERA writes them
/// (`osk_core::ime::geez_keys_for`), a capital two taps (Shift, then the
/// key), through [`measure_composer`].
fn measure_geez(
    its: &[Item],
    fst_bytes: &[u8],
    ngram_bytes: &[u8],
    lang: &str,
    next_word: bool,
) -> anyhow::Result<LangResult> {
    let (known, lexicon, ngram) = composer_models(fst_bytes, ngram_bytes, lang)?;
    let mut composer = GeezComposer::new()
        .with_lexicon(Box::new(lexicon))
        .with_ngrams(ngram);
    Ok(LangResult {
        lexicon_sha256: sha256_hex(fst_bytes),
        ngram_sha256: sha256_hex(ngram_bytes),
        ..measure_composer(
            its,
            &mut composer,
            &known,
            &geez_keys_for,
            &geez_taps,
            next_word,
        )
    })
}

/// Keystroke savings of a language typed through its transliteration
/// table (Vai's): each held-out word's keys the fewest taps on its layout
/// (`taps`, [`tap_costs`]) that the table reads back as the word
/// (`osk_data::translit::Scheme::spelling`), through [`measure_composer`],
/// the strip the composer's readings (the letters as typed, on it too,
/// are never the word).
fn measure_translit(
    its: &[Item],
    fst_bytes: &[u8],
    ngram_bytes: &[u8],
    lang: &str,
    scheme: Scheme,
    taps: &HashMap<char, usize>,
    next_word: bool,
) -> anyhow::Result<LangResult> {
    let (known, lexicon, ngram) = composer_models(fst_bytes, ngram_bytes, lang)?;
    let scheme = Arc::new(scheme);
    let mut composer =
        TranslitComposer::new(Arc::clone(&scheme), Some(Box::new(lexicon))).with_ngrams(ngram);
    let key_taps = |c: char| taps.get(&c).and_then(|&t| u32::try_from(t).ok());
    let keys_for = |word: &str| scheme.spelling(word, key_taps).map(|keys| (keys, 0));
    let cost = |c: char| taps.get(&c).copied().unwrap_or(1);
    Ok(LangResult {
        lexicon_sha256: sha256_hex(fst_bytes),
        ngram_sha256: sha256_hex(ngram_bytes),
        ..measure_composer(its, &mut composer, &known, &keys_for, &cost, next_word)
    })
}

fn measure(
    data: &Path,
    eval: &Path,
    langs: &str,
    words: usize,
    how: How,
) -> anyhow::Result<Results> {
    let wanted: Vec<&str> = langs
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty() && *s != "all")
        .collect();
    let mut found: Vec<String> = fs::read_dir(eval)
        .with_context(|| format!("reading {}", eval.display()))?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.strip_suffix(".txt").map(str::to_string)
        })
        .filter(|l| wanted.is_empty() || wanted.contains(&l.as_str()))
        .collect();
    found.sort();
    for w in &wanted {
        ensure!(
            found.iter().any(|l| l == w),
            "no held-out text for `{w}` in {}",
            eval.display()
        );
    }
    ensure!(!found.is_empty(), "no held-out text in {}", eval.display());
    let catalog = LayoutCatalog::from_dirs(&[data.join("layouts")])
        .with_context(|| format!("loading the layouts in {}", data.display()))?;
    let mut out = BTreeMap::new();
    for lang in found {
        let eval_file = eval.join(format!("{lang}.txt"));
        let r = measure_lang(data, &catalog, &eval_file, &lang, words, &how)?;
        out.insert(lang, r);
    }
    Ok(Results {
        strip: STRIP,
        words_cap: words,
        words_generation: GENERATION,
        next_word: how.next_word,
        corrector: how.corrector,
        noise: how.noise,
        slips: how.slips,
        seed: how.seed,
        learn: how.learn,
        dialects: how.dialects,
        languages: how.languages,
        mix: how.mix,
        langs: out,
    })
}

fn print_results(r: &Results) {
    println!(
        "| Language | Words | Taps per character | Keystroke savings | \
         In strip before the first letter | After 1 / 2 / 3 letters | Unknown words | \
         Written right |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (lang, l) in &r.langs {
        let before = if r.next_word {
            format!("{:.1}%", l.strip_before)
        } else {
            "—".to_string()
        };
        // A composer's words are written as the lexicon has them.
        let cased = if l.composer {
            "—".to_string()
        } else {
            format!("{:.1}%", l.cased_right)
        };
        println!(
            "| `{lang}` | {} | {:.2} | {:.1}% | {before} | {:.1}% / {:.1}% / {:.1}% | {:.1}% | \
             {cased} |",
            l.words,
            l.taps_per_char,
            l.ksr,
            l.strip_after[0],
            l.strip_after[1],
            l.strip_after[2],
            l.oov,
        );
    }
    println!();
    println!(
        "Correction (`{:?}`), the whole word typed exactly and with each tap astray by \
         {} key, {}% of them slipping:",
        r.corrector,
        r.noise,
        100.0 * r.slips
    );
    println!();
    println!(
        "| Language | Layout | Taps wrong / lost | Letters with no key | Typed right | \
         Right after space | Typed right or in the strip | Right words changed | \
         Keystroke savings |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    for (lang, l) in &r.langs {
        if l.composer {
            // Typed through a composer: its words with no keys, and those
            // it offers or writes right.
            println!(
                "| `{lang}` | `{}` (composer) | — | {:.1}% of words | — | — | {:.1}% | — | — |",
                l.layout, l.unkeyed, l.right_in_strip
            );
            continue;
        }
        println!(
            "| `{lang}` | `{}` | {:.1}% / {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.2}% | \
             {:.1}% |",
            l.layout,
            l.stray_wrong,
            l.stray_lost,
            l.unkeyed,
            l.typed_right,
            l.right_after_space,
            l.right_in_strip,
            l.changed_astray,
            l.ksr_astray
        );
    }
    if let Some(mix) = &r.mix {
        println!();
        println!(
            "Mixed with `{mix}`, every other sentence{}:",
            if r.languages.is_empty() {
                String::new()
            } else {
                format!(", typed with {}", r.languages.join(", "))
            }
        );
        println!();
        println!(
            "| Language | Its words | Keystroke savings on them | Of them changed when right |"
        );
        println!("|---|---:|---:|---:|");
        for (lang, l) in &r.langs {
            println!(
                "| `{lang}` | {} | {:.1}% | {:.2}% |",
                l.other_words, l.ksr_other, l.changed_exact_other
            );
        }
    }
}

impl Results {
    /// How these results were measured.
    fn how(&self) -> How {
        How {
            next_word: self.next_word,
            corrector: self.corrector,
            noise: self.noise,
            slips: self.slips,
            seed: self.seed,
            learn: self.learn,
            dialects: self.dialects.clone(),
            languages: self.languages.clone(),
            mix: self.mix.clone(),
        }
    }
}

fn load(path: &Path) -> anyhow::Result<Results> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

fn compare(old: &Path, new: &Path, max_drop: f64, min_words: usize) -> anyhow::Result<()> {
    let (old, new) = (load(old)?, load(new)?);
    ensure!(
        old.strip == new.strip
            && old.words_cap == new.words_cap
            && old.words_generation == new.words_generation
            && old.how() == new.how(),
        "the two results were measured differently (strip {} vs {}, word cap {} vs {}, \
         word splitter generation {} vs {}, {:?} vs {:?})",
        old.strip,
        new.strip,
        old.words_cap,
        new.words_cap,
        old.words_generation,
        new.words_generation,
        old.how(),
        new.how()
    );
    let mut failures = Vec::new();
    println!("| Language | Words | Before | After | Change | |");
    println!("|---|---:|---:|---:|---:|---|");
    for (lang, o) in &old.langs {
        let Some(n) = new.langs.get(lang) else {
            println!(
                "| `{lang}` | {} | {:.1}% | — | — | ✗ gone |",
                o.words, o.ksr
            );
            failures.push(format!("{lang}: measured before, missing after"));
            continue;
        };
        if o.eval_sha256 != n.eval_sha256 {
            println!("| `{lang}` | — | — | — | — | ✗ other held-out text |");
            failures.push(format!("{lang}: measured on different held-out text"));
            continue;
        }
        let delta = r2(n.ksr - o.ksr);
        let mark = if n.words < min_words {
            "too few words to judge"
        } else if delta < -max_drop {
            failures.push(format!(
                "{lang}: keystroke savings {:.1}% -> {:.1}% ({delta:+.1} points)",
                o.ksr, n.ksr
            ));
            "✗ dropped"
        } else if o.lexicon_sha256 == n.lexicon_sha256
            && o.ngram_sha256 == n.ngram_sha256
            && o.dialects_sha256 == n.dialects_sha256
        {
            "same data"
        } else {
            ""
        };
        println!(
            "| `{lang}` | {} | {:.1}% | {:.1}% | {delta:+.1} | {mark} |",
            n.words, o.ksr, n.ksr
        );
    }
    for (lang, n) in &new.langs {
        if !old.langs.contains_key(lang) {
            println!("| `{lang}` | {} | — | {:.1}% | — | new |", n.words, n.ksr);
        }
    }
    if !failures.is_empty() {
        bail!(
            "keystroke savings fell by more than {max_drop} points:\n  {}",
            failures.join("\n  ")
        );
    }
    println!();
    println!("No language's keystroke savings fell by more than {max_drop} points.");
    Ok(())
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Cmd::Measure {
            data,
            eval,
            langs,
            words,
            json,
            no_next_word,
            corrector,
            noise,
            slips,
            seed,
            learn,
            dialect,
            languages,
            mix,
        } => {
            let how = How {
                next_word: !no_next_word,
                corrector,
                noise,
                slips,
                seed,
                learn,
                dialects: dialect,
                languages,
                mix,
            };
            let r = measure(&data, &eval, &langs, words, how)?;
            print_results(&r);
            if let Some(path) = json {
                let mut text = serde_json::to_string_pretty(&r)?;
                text.push('\n');
                fs::write(&path, text).with_context(|| format!("writing {}", path.display()))?;
            }
            Ok(())
        }
        Cmd::Compare {
            old,
            new,
            max_drop,
            min_words,
        } => compare(&old, &new, max_drop, min_words),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words of one language's `text` ([`items_mixed`]).
    fn items(text: &str, max: usize, lang: &str) -> Vec<Item> {
        items_mixed(text, max, &Splitter::new(lang), false)
    }

    /// Each item as `target`, with `~` when other characters lead its
    /// token, `+` when it glues the next word on and `_` when the text has
    /// no space after it.
    fn marked(text: &str, lang: &str) -> Vec<String> {
        items(text, 100, lang)
            .iter()
            .map(|i| {
                let mut s = String::new();
                if i.lead {
                    s.push('~');
                }
                s.push_str(&i.target);
                if i.glues {
                    s.push('+');
                }
                if !i.space_after {
                    s.push('_');
                }
                s
            })
            .collect()
    }

    #[test]
    fn words_are_split_as_in_training_and_in_the_daemon() {
        assert_eq!(
            marked("\"Hello,\" said Tom. 42 times!", "en"),
            ["~hello", "said", "tom", "times"]
        );
        // Contractions and hyphenated words are whole words.
        assert_eq!(
            marked("don't (well-known) 3d a,b", "en"),
            ["don't", "~well-known", "~d", "a_", "~b"]
        );
        // An elided word is typed with no space after it, the next word
        // right after.
        assert_eq!(
            marked("Je vois l'homme.", "fr"),
            ["je", "vois", "l'+_", "homme"]
        );
        // An Italian apocope is a whole word, a space after it.
        assert_eq!(marked("un po' di", "it"), ["un", "po'", "di"]);
        // An elided word written with a space after it (a slip): the tap
        // types none, so the space costs a key.
        assert_eq!(marked("l' homme", "fr"), ["l'+", "homme"]);
        let ctx: Vec<String> = items("Je vois l'homme.", 100, "fr")
            .iter()
            .map(|i| i.context.join(" "))
            .collect();
        assert_eq!(ctx, ["<s>", "<s> je", "je vois", "vois l'"]);
        // The cap counts tokens with a word: `l'homme` is one.
        assert_eq!(items("Je vois l'homme. Oui", 3, "fr").len(), 4);
    }

    #[test]
    fn a_character_costs_the_taps_it_takes_on_the_layout() {
        let dir = osk_core::data_paths::checkout_data_dir().join("layouts");
        let cat = LayoutCatalog::from_dirs(&[dir]).unwrap();
        let costs = |id: &str, cs: &str| -> Vec<Option<usize>> {
            let t = tap_costs(cat.get(id).unwrap());
            cs.chars().map(|c| t.get(&c).copied()).collect()
        };
        // On the base view; one-shot Shift; a long press; the first symbol
        // page, there and back.
        assert_eq!(costs("us", "a?é'"), [Some(1), Some(2), Some(2), Some(3)]);
        // Polish letters are long presses on their Latin ones.
        assert_eq!(costs("pl", "ął"), [Some(2), Some(2)]);
        // A dead key on the base view, then a letter: two.
        let intl = tap_costs(cat.get("us-intl").unwrap());
        assert_eq!(intl.get(&'\u{FA}').copied(), Some(2));
    }

    #[test]
    fn a_language_typed_through_its_table_is_measured_through_it() {
        let data = osk_core::data_paths::checkout_data_dir();
        let read = |rel: &str| fs::read(data.join(rel));
        let (Ok(fst), Ok(ngram)) = (read("predict/vai.fst"), read("predict/vai.ngram.bin")) else {
            return; // the packs are not fetched: nothing to measure
        };
        let cat = LayoutCatalog::from_dirs(&[data.join("layouts")]).unwrap();
        let (id, layout) = translit_layout_for("vai", &cat).expect("Vai's keyboard");
        assert_eq!(id, "vai");
        let scheme = load_translit_from(&data, "vai").expect("Vai's table");
        let taps = tap_costs(layout);
        let key_taps = |c: char| taps.get(&c).and_then(|&t| u32::try_from(t).ok());
        // Vai's name, va i; THA, with no Shift for T, its long press þ.
        assert_eq!(scheme.spelling("ꕙꔤ", key_taps).as_deref(), Some("vai"));
        assert_eq!(scheme.spelling("ꕛ", key_taps).as_deref(), Some("þa"));
        // The first words of its Universal Declaration of Human Rights.
        let its = items("ꕉ ꕞ ꗓꔒ ꗪ ꕉꕜꕮ ꔔꘋ ꕞ ꗋꖺꕒꕌ ꕞ.", 100, "vai");
        let r = measure_translit(&its, &fst, &ngram, "vai", scheme, &taps, true).unwrap();
        assert!(r.composer);
        assert_eq!((r.words, r.unkeyed), (its.len(), 0.0));
        assert!(r.ksr > 0.0 && r.ksr < 100.0, "{}", r.ksr);
        assert!(
            (r.right_in_strip - 100.0).abs() < 1e-9,
            "{}",
            r.right_in_strip
        );
    }

    #[test]
    fn mixed_text_alternates_lines_and_knows_the_other_languages_words() {
        let text = interleave("one two\nthree. Four", "un deux\ntrois");
        assert_eq!(text, "one two\nun deux\nthree. Four\ntrois");
        let its = items_mixed(&text, 100, &Splitter::new("en"), true);
        let whose: Vec<(&str, bool)> = its.iter().map(|i| (i.target.as_str(), i.other)).collect();
        assert_eq!(
            whose,
            [
                ("one", false),
                ("two", false),
                ("un", true),
                ("deux", true),
                ("three", false),
                ("four", false),
                ("trois", true)
            ]
        );
        // The sentence's words before each, which say its language: a new
        // line, or a sentence's end, starts them again.
        let sentences: Vec<String> = its.iter().map(|i| i.sentence.join(" ")).collect();
        assert_eq!(sentences, ["", "one", "", "un", "", "", ""]);
        // Unmixed, no word is the other language's.
        assert!(items("un deux", 100, "en").iter().all(|i| !i.other));
    }

    #[test]
    fn context_is_the_last_two_words_and_a_number_breaks_it() {
        // A sentence's first word follows the sentence start; a number
        // breaks the context, and starts no sentence.
        let its = items("one two three 4 five\nsix", 100, "en");
        let ctx: Vec<String> = its.iter().map(|i| i.context.join(" ")).collect();
        assert_eq!(ctx, ["<s>", "<s> one", "one two", "", "<s>"]);
        // A sentence end starts it again, as in the daemon.
        let sentences = items("I came. You saw it", 100, "en");
        let ctx2: Vec<String> = sentences.iter().map(|i| i.context.join(" ")).collect();
        assert_eq!(ctx2, ["<s>", "<s> i", "<s>", "<s> you", "you saw"]);
        let targets: Vec<&str> = its.iter().map(|i| i.target.as_str()).collect();
        assert_eq!(targets, ["one", "two", "three", "five", "six"]);
        assert_eq!(items("a b c d", 2, "en").len(), 2);
    }
}
