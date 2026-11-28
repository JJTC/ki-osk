//! Touch-aware correction: the spellings a word's taps could have meant.
//!
//! A tap lands near a key rather than on a letter, so the letter the
//! keyboard registered is evidence, not a fact. [`decode`] walks the
//! dictionary letter by letter and keeps the likeliest spellings the taps
//! could have meant:
//!
//! - each tap may have meant any key near it, the likelier the nearer: a
//!   Gaussian around each key's centre, measured in that key's own width
//!   and height, so a tap is judged against the keys as drawn;
//! - a tap may be one too many, a letter may have had no tap, and two
//!   neighbouring taps may be the wrong way round, each at a fixed cost;
//! - a character users skip may have had no tap, at a smaller one: an
//!   apostrophe inside a word (`dont` for `don't`, `cest` for `c'est`),
//!   the Persian half-space, a sign the layout has only on another view
//!   (Hindi's chandrabindu on Shift) ([`KeyMap::skips`]).
//!
//! A spelling survives only while some dictionary word starts with it, so
//! the dictionary prunes the search at every letter. The result is
//! corrected prefixes and how well the taps fit each; the suggestion
//! engine completes them and ranks the words with its language models.
//!
//! Nothing here is QWERTY- or Latin-specific: the keys come from the
//! layout being typed on, so Cyrillic, Greek or Georgian is corrected the
//! same way as English.

use std::collections::HashMap;

use crate::layout::{LayoutDef, ViewId, geometry};
pub use crate::swipe::Pt;

/// A letter key: its letter, its centre and its size.
#[derive(Debug, Clone, Copy)]
pub struct LetterKey {
    /// The letter, lower case.
    pub letter: char,
    /// The key's centre.
    pub center: Pt,
    /// The key's width.
    pub width: f32,
    /// The key's height.
    pub height: f32,
}

impl LetterKey {
    /// How far `p` is from the centre, in this key's widths and heights.
    fn distance(&self, p: Pt) -> f32 {
        ((p.x - self.center.x) / self.width).hypot((p.y - self.center.y) / self.height)
    }

    /// Whether `p` falls on the key.
    fn contains(&self, p: Pt) -> bool {
        (p.x - self.center.x).abs() * 2.0 < self.width
            && (p.y - self.center.y).abs() * 2.0 < self.height
    }
}

/// The letter a key labelled `label` types, if it is a letter key: its
/// label is one letter, or one combining mark (an Indic virama or nukta,
/// which belong to words as letters do).
#[must_use]
pub fn key_letter(label: &str) -> Option<char> {
    let mut chars = label.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None)
            if c.is_alphabetic() || unicode_normalization::char::is_combining_mark(c) =>
        {
            Some(c)
        }
        _ => None,
    }
}

/// The lower-case form of a letter, when that is one letter.
#[must_use]
pub fn lower(c: char) -> char {
    let mut l = c.to_lowercase();
    match (l.next(), l.next()) {
        (Some(one), None) => one,
        _ => c,
    }
}

/// What users skip in every language whose words hold it: the apostrophe
/// (as the lexicon spells it) and the zero-width non-joiner, the Persian
/// half-space.
pub const SKIPPED: [char; 2] = ['\'', '\u{200C}'];

/// The letter keys of the layout being typed on.
#[derive(Debug, Clone, Default)]
pub struct KeyMap {
    keys: Vec<LetterKey>,
    /// Characters a word may hold that its taps may not: [`SKIPPED`], and
    /// the signs the layout has only on its Shift view.
    skips: Vec<char>,
}

/// Whether `c` is a vowel point of Arabic or Hebrew script, which a writer
/// adds by choice rather than leaves out: not a sign a word needs.
fn is_vowel_point(c: char) -> bool {
    matches!(
        c,
        '\u{0591}'..='\u{05C7}' | '\u{0610}'..='\u{061A}' | '\u{064B}'..='\u{065F}' | '\u{0670}'
            | '\u{06D6}'..='\u{06ED}'
    )
}

impl KeyMap {
    /// The keys given. Letters are lower-cased; a letter on two keys
    /// keeps the first, and a key with no area is left out. What users
    /// skip is [`SKIPPED`].
    pub fn new(keys: impl IntoIterator<Item = LetterKey>) -> Self {
        let mut out: Vec<LetterKey> = Vec::new();
        for mut k in keys {
            k.letter = lower(k.letter);
            let has_area = k.width > 0.0 && k.height > 0.0;
            if has_area && !out.iter().any(|o| o.letter == k.letter) {
                out.push(k);
            }
        }
        Self {
            keys: out,
            skips: SKIPPED.to_vec(),
        }
    }

    /// What a word may hold that its taps may not, at a small cost: the
    /// characters users skip.
    #[must_use]
    pub fn skips(&self) -> &[char] {
        &self.skips
    }

    /// The letter keys of `view_id` of `layout`, on a `width` × `height`
    /// panel: every key labelled with one letter ([`key_letter`]), where
    /// the daemon draws it.
    ///
    /// What users skip is [`SKIPPED`] and, typing on the base view, the
    /// signs the layout has only on its Shift view (combining marks other
    /// than vowel points): a sign one view away is one users leave out.
    #[must_use]
    pub fn from_layout(layout: &LayoutDef, view_id: ViewId, width: u32, height: u32) -> Self {
        let Some(view) = layout.view(view_id) else {
            return Self::default();
        };
        let mut map = Self::new(
            geometry::key_rects(layout, view_id, width, height)
                .into_iter()
                .filter_map(|r| {
                    let key = view.rows.get(r.row)?.keys.get(r.col)?;
                    let letter = key_letter(&key.label)?;
                    let (x, y) = r.center();
                    Some(LetterKey {
                        letter,
                        center: Pt { x, y },
                        width: r.w,
                        height: r.h,
                    })
                }),
        );
        if view_id == ViewId::Base
            && let Some(shift) = layout.view(ViewId::Shift)
        {
            for key in shift.rows.iter().flat_map(|r| &r.keys) {
                if let Some(c) = key_letter(&key.label)
                    && unicode_normalization::char::is_combining_mark(c)
                    && !is_vowel_point(c)
                    && map.key(c).is_none()
                    && !map.skips.contains(&c)
                {
                    map.skips.push(c);
                }
            }
        }
        map
    }

    /// How many letter keys there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The key that types `letter`.
    #[must_use]
    pub fn key(&self, letter: char) -> Option<&LetterKey> {
        let letter = lower(letter);
        self.keys.iter().find(|k| k.letter == letter)
    }

    /// The letter a tap at `p` types: the key it falls on, or else the
    /// nearest one.
    #[must_use]
    pub fn letter_at(&self, p: Pt) -> Option<char> {
        self.keys
            .iter()
            .find(|k| k.contains(p))
            .or_else(|| {
                self.keys
                    .iter()
                    .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
            })
            .map(|k| k.letter)
    }
}

/// One tap of the word being typed: the letter the keyboard registered,
/// and where the finger landed, when that is known. A physical keyboard,
/// or a letter chosen from a long press, has no position.
#[derive(Debug, Clone, Copy)]
pub struct Tap {
    /// The letter registered.
    pub letter: char,
    /// Where the tap landed, in the coordinates of the [`KeyMap`].
    pub at: Option<Pt>,
}

impl Tap {
    /// Taps for `word` typed with no positions known.
    #[must_use]
    pub fn letters(word: &str) -> Vec<Tap> {
        word.chars()
            .map(|letter| Tap { letter, at: None })
            .collect()
    }
}

/// What the decoder allows, and what each departure from the taps costs,
/// as log-likelihoods.
#[derive(Debug, Clone, Copy)]
pub struct Costs {
    /// A tap's spread around the key it meant, in key widths and heights.
    pub spread: f32,
    /// Keys farther than this from a tap, in key widths and heights, are
    /// not considered for it.
    pub reach: f32,
    /// A tap the spelling has no letter for.
    pub extra_tap: f32,
    /// A letter of the spelling that no tap was made for.
    pub missed_tap: f32,
    /// Two neighbouring taps the wrong way round.
    pub swapped: f32,
    /// A character users skip ([`KeyMap::skips`]) that no tap was made
    /// for.
    pub skipped: f32,
    /// At most this many extra, missed or swapped taps in a spelling.
    pub max_edits: usize,
    /// At most this many skipped characters, apart from those.
    pub max_skipped: usize,
    /// Spellings kept after each tap.
    pub beam: usize,
}

impl Default for Costs {
    fn default() -> Self {
        Self {
            spread: 0.5,
            reach: 1.6,
            // With `Weights::correction` at 4.5: about 10 nats for an extra
            // or missed tap and 7.5 for a swap, in the engine's scores.
            extra_tap: -2.2,
            missed_tap: -2.2,
            swapped: -1.7,
            // About 1.4 nats: words typed without the characters users
            // skip come back right most often for the fewest words typed
            // right changed.
            skipped: -0.3,
            max_edits: 1,
            max_skipped: 2,
            beam: 24,
        }
    }
}

/// A spelling the taps could have meant.
#[derive(Debug, Clone, PartialEq)]
pub struct Spelling {
    /// The letters: the start of at least one dictionary word.
    pub prefix: String,
    /// How well the taps fit it, as a log-likelihood: higher is better,
    /// and taps exactly on the keys of an unedited spelling fit it at 0.
    pub fit: f32,
}

/// What each tap could have meant, likeliest first: the keys within
/// reach of where it landed (or of its letter's key, when where is not
/// known), and always the letter registered.
fn meanings(taps: &[Tap], keys: &KeyMap, costs: &Costs) -> Vec<Vec<(char, f32)>> {
    let two_s2 = 2.0 * costs.spread * costs.spread;
    taps.iter()
        .map(|tap| {
            let letter = lower(tap.letter);
            let at = tap.at.or_else(|| keys.key(letter).map(|k| k.center));
            let mut v: Vec<(char, f32)> = match at {
                Some(p) if two_s2 > 0.0 => keys
                    .keys
                    .iter()
                    .map(|k| (k.letter, k.distance(p)))
                    .filter(|(_, d)| *d <= costs.reach)
                    .map(|(c, d)| (c, -(d * d) / two_s2))
                    .collect(),
                _ => Vec::new(),
            };
            if !v.iter().any(|(c, _)| *c == letter) {
                // Off the map (a long-press letter, say) or out of reach
                // of where the tap landed: the keyboard registered it, so
                // it stays a candidate, as likely as the likeliest key.
                let best = v.iter().map(|(_, l)| *l).fold(f32::NEG_INFINITY, f32::max);
                v.push((letter, if best.is_finite() { best } else { 0.0 }));
            }
            v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            v
        })
        .collect()
}

/// How well the taps fit the letters registered: the fit the suggestion
/// engine measures each correction against.
#[must_use]
pub fn literal_fit(taps: &[Tap], keys: &KeyMap, costs: &Costs) -> f32 {
    own_fits(taps, &meanings(taps, keys, costs)).iter().sum()
}

/// How well each tap fits the letter it registered.
fn own_fits(taps: &[Tap], meant: &[Vec<(char, f32)>]) -> Vec<f32> {
    meant
        .iter()
        .zip(taps)
        .map(|(m, tap)| {
            let letter = lower(tap.letter);
            m.iter()
                .find(|(c, _)| *c == letter)
                .map_or(0.0, |(_, l)| *l)
        })
        .collect()
}

/// Keep the `beam` best of `v`, sorted best first, and every one tied with
/// the last of them: the alphabet must not decide between spellings that
/// fit the taps equally, or `ould` would always become `could`, never
/// `would`. Ties are bounded too, at four beams.
fn keep_best<T>(v: &mut Vec<T>, beam: usize, fit: impl Fn(&T) -> f32) {
    let Some(cut) = beam.checked_sub(1).and_then(|i| v.get(i)).map(&fit) else {
        if beam == 0 {
            v.clear();
        }
        return;
    };
    let kept = v.iter().take_while(|s| fit(s) >= cut).count().min(4 * beam);
    v.truncate(kept);
}

/// One spelling under way: how well the taps so far fit it, by how many
/// edits and how many skipped characters it was reached.
type Layer = HashMap<(String, usize, usize), f32>;

/// Keep the better of two routes to the same spelling with as many edits
/// and skipped characters.
fn offer(layer: &mut Layer, prefix: String, edits: usize, skipped: usize, fit: f32) {
    let slot = layer
        .entry((prefix, edits, skipped))
        .or_insert(f32::NEG_INFINITY);
    if fit > *slot {
        *slot = fit;
    }
}

/// A character users skip, between the letters of `state`'s spelling and
/// this tap's (`meant`), offered to `next`: within a word only, and only
/// before the tap's three likeliest keys. `state` is the spelling, its
/// edits, its skipped characters with this one, and its fit with this
/// one's cost.
fn skip_before(
    next: &mut Layer,
    state: (&str, usize, usize, f32),
    meant: &[(char, f32)],
    keys: &KeyMap,
    has_prefix: &dyn Fn(&str) -> bool,
) {
    let (prefix, edits, skipped, fit) = state;
    if prefix.is_empty() {
        return;
    }
    for &s in &keys.skips {
        let with_skip = format!("{prefix}{s}");
        if !has_prefix(&with_skip) {
            continue;
        }
        for &(c, lik) in meant.iter().take(3) {
            let p = format!("{with_skip}{c}");
            if has_prefix(&p) {
                offer(next, p, edits, skipped, fit + lik);
            }
        }
    }
}

/// A sign users skip at the word's end (Hindi `हा` for `हाँ`), after each
/// spelling of `last`: signs only, since an apostrophe there would make the
/// word typed an elided one (`l` for `l'`).
fn end_with_skipped_signs(
    last: &mut Layer,
    keys: &KeyMap,
    has_prefix: &dyn Fn(&str) -> bool,
    costs: &Costs,
) {
    let finals: Vec<((String, usize, usize), f32)> =
        last.iter().map(|(k, f)| (k.clone(), *f)).collect();
    for ((prefix, edits, skipped), fit) in finals {
        if prefix.is_empty() || skipped >= costs.max_skipped {
            continue;
        }
        for &s in &keys.skips {
            let p = format!("{prefix}{s}");
            if unicode_normalization::char::is_combining_mark(s) && has_prefix(&p) {
                offer(last, p, edits, skipped + 1, fit + costs.skipped);
            }
        }
    }
}

/// The likeliest spellings `taps` could have meant on `keys`, best first:
/// at most `costs.beam` of them, each one `has_prefix` accepts.
///
/// A tap with no position counts as landing on its letter's key, so
/// typing without positions still considers that key's neighbours.
#[must_use]
pub fn decode(
    taps: &[Tap],
    keys: &KeyMap,
    has_prefix: &dyn Fn(&str) -> bool,
    costs: &Costs,
) -> Vec<Spelling> {
    let n = taps.len();
    if n == 0 {
        return Vec::new();
    }
    let meant = meanings(taps, keys, costs);
    let own = own_fits(taps, &meant);
    let mut layers: Vec<Layer> = vec![HashMap::new(); n + 1];
    layers[0].insert((String::new(), 0, 0), 0.0);

    for i in 0..n {
        let mut states: Vec<((String, usize, usize), f32)> = layers[i].drain().collect();
        states.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        keep_best(&mut states, costs.beam, |s| s.1);
        for ((prefix, edits, skipped), fit) in states {
            // The tap meant one of the keys near it.
            for &(c, lik) in &meant[i] {
                let mut p = prefix.clone();
                p.push(c);
                if has_prefix(&p) {
                    offer(&mut layers[i + 1], p, edits, skipped, fit + lik);
                }
            }
            if skipped < costs.max_skipped {
                let state = (prefix.as_str(), edits, skipped + 1, fit + costs.skipped);
                skip_before(&mut layers[i + 1], state, &meant[i], keys, has_prefix);
            }
            if edits >= costs.max_edits {
                continue;
            }
            // One tap too many.
            offer(
                &mut layers[i + 1],
                prefix.clone(),
                edits + 1,
                skipped,
                fit + costs.extra_tap,
            );
            // This tap and the next, the wrong way round: each still landed
            // where it did, and pays for that as an unedited spelling would.
            if i + 1 < n {
                let mut p = prefix.clone();
                p.push(lower(taps[i + 1].letter));
                p.push(lower(taps[i].letter));
                if has_prefix(&p) {
                    let swap = fit + costs.swapped + own[i] + own[i + 1];
                    offer(&mut layers[i + 2], p, edits + 1, skipped, swap);
                }
            }
            // A letter with no tap, before this one: only letters the
            // dictionary continues with, and only this tap's three
            // likeliest keys after it, so the branch stays narrow.
            for k in &keys.keys {
                let mut with_missed = prefix.clone();
                with_missed.push(k.letter);
                if !has_prefix(&with_missed) {
                    continue;
                }
                for &(c, lik) in meant[i].iter().take(3) {
                    let mut p = with_missed.clone();
                    p.push(c);
                    if has_prefix(&p) {
                        offer(
                            &mut layers[i + 1],
                            p,
                            edits + 1,
                            skipped,
                            fit + costs.missed_tap + lik,
                        );
                    }
                }
            }
        }
    }

    end_with_skipped_signs(&mut layers[n], keys, has_prefix, costs);

    let mut best: HashMap<String, f32> = HashMap::new();
    for ((prefix, _, _), fit) in layers[n].drain() {
        if prefix.is_empty() {
            continue;
        }
        let slot = best.entry(prefix).or_insert(f32::NEG_INFINITY);
        if fit > *slot {
            *slot = fit;
        }
    }
    let mut out: Vec<Spelling> = best
        .into_iter()
        .map(|(prefix, fit)| Spelling { prefix, fit })
        .collect();
    out.sort_by(|a, b| {
        b.fit
            .total_cmp(&a.fit)
            .then_with(|| a.prefix.cmp(&b.prefix))
    });
    keep_best(&mut out, costs.beam, |s| s.fit);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_types_a_letter_or_a_mark_and_nothing_longer() {
        assert_eq!(key_letter("a"), Some('a'));
        // A Devanagari vowel sign is a letter; the virama is a mark.
        assert_eq!(key_letter("\u{93F}"), Some('\u{93F}'));
        assert_eq!(key_letter("\u{94D}"), Some('\u{94D}'));
        assert_eq!(key_letter("'"), None);
        assert_eq!(key_letter("ab"), None);
        assert_eq!(key_letter("⇧"), None);
    }

    /// A three-row QWERTY of unit keys, rows offset by half a key.
    fn qwerty() -> KeyMap {
        let rows = [
            ("qwertyuiop", 0.0_f32),
            ("asdfghjkl", 0.5),
            ("zxcvbnm", 1.0),
        ];
        KeyMap::new(rows.iter().enumerate().flat_map(|(r, (keys, shift))| {
            keys.chars().enumerate().map(move |(i, letter)| {
                #[allow(clippy::cast_precision_loss)] // a dozen keys
                let center = Pt {
                    x: i as f32 + shift,
                    y: r as f32,
                };
                LetterKey {
                    letter,
                    center,
                    width: 1.0,
                    height: 1.0,
                }
            })
        }))
    }

    fn words(list: &[&'static str]) -> impl Fn(&str) -> bool {
        let list: Vec<&'static str> = list.to_vec();
        move |p: &str| list.iter().any(|w| w.starts_with(p))
    }

    /// A tap `(dx, dy)` keys away from `c`'s centre.
    fn tap(keys: &KeyMap, c: char, dx: f32, dy: f32) -> Tap {
        let k = keys.key(c).unwrap();
        let at = Pt {
            x: k.center.x + dx,
            y: k.center.y + dy,
        };
        Tap {
            letter: keys.letter_at(at).unwrap(),
            at: Some(at),
        }
    }

    fn fit(v: &[Spelling], p: &str) -> f32 {
        v.iter().find(|s| s.prefix == p).unwrap().fit
    }

    #[test]
    fn an_exact_spelling_comes_first_and_fits_perfectly() {
        let k = qwerty();
        let got = decode(
            &Tap::letters("the"),
            &k,
            &words(&["the", "thr", "rhe"]),
            &Costs::default(),
        );
        assert_eq!(got[0].prefix, "the");
        assert!(got[0].fit.abs() < f32::EPSILON);
        assert!(literal_fit(&Tap::letters("the"), &k, &Costs::default()).abs() < f32::EPSILON);
    }

    #[test]
    fn a_neighbouring_key_is_corrected() {
        // "tge": g is next to h.
        let k = qwerty();
        let got = decode(
            &Tap::letters("tge"),
            &k,
            &words(&["the"]),
            &Costs::default(),
        );
        assert_eq!(got[0].prefix, "the");
    }

    #[test]
    fn a_tap_between_two_keys_weighs_both_by_distance() {
        // A tap just right of g's centre, towards h, makes "the" likelier
        // against "tge" than a tap on g's centre does.
        let k = qwerty();
        let dict = words(&["the", "tge"]);
        let costs = Costs::default();
        let on_g = [
            tap(&k, 't', 0.0, 0.0),
            tap(&k, 'g', 0.0, 0.0),
            tap(&k, 'e', 0.0, 0.0),
        ];
        let toward_h = [
            tap(&k, 't', 0.0, 0.0),
            tap(&k, 'g', 0.45, 0.0),
            tap(&k, 'e', 0.0, 0.0),
        ];
        let a = decode(&on_g, &k, &dict, &costs);
        let b = decode(&toward_h, &k, &dict, &costs);
        assert!(fit(&a, "tge") > fit(&a, "the"));
        assert!(fit(&b, "the") - fit(&b, "tge") > fit(&a, "the") - fit(&a, "tge"));
        // Still on g: the literal fits better, but only just.
        assert!(fit(&b, "tge") > fit(&b, "the"));
        assert!((literal_fit(&toward_h, &k, &costs) - fit(&b, "tge")).abs() < 1e-6);
    }

    #[test]
    fn the_key_size_scales_the_distance() {
        // The same offset in pixels is a smaller miss on a wider key.
        let wide = LetterKey {
            letter: 'a',
            center: Pt { x: 0.0, y: 0.0 },
            width: 4.0,
            height: 1.0,
        };
        assert!((wide.distance(Pt { x: 1.0, y: 0.0 }) - 0.25).abs() < 1e-6);
        assert!((wide.distance(Pt { x: 0.0, y: 1.0 }) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn extra_missed_and_swapped_taps_are_corrected() {
        let k = qwerty();
        let dict = words(&["hello"]);
        // Each edit alone explains its typing: the whole word comes back,
        // not just a prefix that a substitution could also reach.
        for typed in ["helllo", "helo", "hlelo"] {
            let got = decode(&Tap::letters(typed), &k, &dict, &Costs::default());
            assert!(got.iter().any(|s| s.prefix == "hello"), "{typed}: {got:?}");
        }
    }

    #[test]
    fn a_character_users_skip_is_put_back_for_less_than_a_missed_tap() {
        let k = qwerty();
        let dict = words(&["don't", "c'", "hello"]);
        let costs = Costs::default();
        let got = decode(&Tap::letters("dont"), &k, &dict, &costs);
        let fit = |w: &str| got.iter().find(|s| s.prefix == w).map(|s| s.fit);
        assert_eq!(fit("don't"), Some(costs.skipped), "{got:?}");
        assert!(costs.skipped > costs.missed_tap);
        // Not after a word's last letter: `c` is not the elided `c'`.
        let got = decode(&Tap::letters("c"), &k, &dict, &costs);
        assert!(got.iter().all(|s| s.prefix != "c'"), "{got:?}");
    }

    #[test]
    fn signs_only_on_the_shift_view_are_skipped_and_vowel_points_are_not() {
        let cat = crate::layout::loader::test_catalog();
        let at = |id: &str| KeyMap::from_layout(cat.get(id).unwrap(), ViewId::Base, 1000, 400);
        // Hindi's chandrabindu is on Shift; its anusvara, on the base view,
        // is a letter key.
        let hi = at("hi");
        assert!(hi.skips().contains(&'\u{901}'), "{:?}", hi.skips());
        assert!(!hi.skips().contains(&'\u{902}'));
        // Persian's half-space is skipped; its harakat are not.
        let fa = at("fa");
        assert!(fa.skips().contains(&'\u{200C}'));
        assert!(!fa.skips().contains(&'\u{64E}'), "{:?}", fa.skips());
        // A sign at a word's end too: `हा` is `हाँ`.
        let dict = words(&["हाँ"]);
        let got = decode(&Tap::letters("हा"), &hi, &dict, &Costs::default());
        assert!(got.iter().any(|s| s.prefix == "हाँ"), "{got:?}");
    }

    #[test]
    fn spellings_that_fit_equally_survive_the_beam_together() {
        // A missed first letter: c and w both fit "ould" at the cost of one
        // missed tap, and the beam must not keep c for coming first.
        let k = qwerty();
        let dict = words(&["could", "would"]);
        let costs = Costs {
            beam: 1,
            ..Costs::default()
        };
        let got = decode(&Tap::letters("ould"), &k, &dict, &costs);
        for w in ["could", "would"] {
            assert!(got.iter().any(|s| s.prefix == w), "{w}: {got:?}");
        }
    }

    #[test]
    fn a_swap_pays_for_where_its_taps_landed() {
        // Typed "form" with the o and r taps well off centre: the swap
        // "from" must fit worse than with them centred, as the literal does.
        let k = qwerty();
        let dict = words(&["form", "from"]);
        let costs = Costs::default();
        let centred = Tap::letters("form");
        let sloppy = [
            tap(&k, 'f', 0.0, 0.0),
            tap(&k, 'o', 0.45, 0.3),
            tap(&k, 'r', 0.45, 0.3),
            tap(&k, 'm', 0.0, 0.0),
        ];
        let fit_of = |taps: &[Tap]| fit(&decode(taps, &k, &dict, &costs), "from");
        let lit = |taps: &[Tap]| literal_fit(taps, &k, &costs);
        // The gap between the swap and the letters typed stays the swap's
        // cost, however the taps landed.
        let gap_centred = lit(&centred) - fit_of(&centred);
        let gap_sloppy = lit(&sloppy) - fit_of(&sloppy);
        assert!(
            (gap_centred - gap_sloppy).abs() < 1e-4,
            "{gap_centred} vs {gap_sloppy}"
        );
    }

    #[test]
    fn only_dictionary_prefixes_survive() {
        let k = qwerty();
        let got = decode(
            &Tap::letters("xqz"),
            &k,
            &words(&["the"]),
            &Costs::default(),
        );
        assert!(got.iter().all(|s| "the".starts_with(&s.prefix)), "{got:?}");
    }

    #[test]
    fn any_script_on_the_map_is_corrected() {
        // A Cyrillic row: в is next to а.
        let k = KeyMap::new("фывапр".chars().enumerate().map(|(i, letter)| {
            #[allow(clippy::cast_precision_loss)]
            let center = Pt {
                x: i as f32,
                y: 0.0,
            };
            LetterKey {
                letter,
                center,
                width: 1.0,
                height: 1.0,
            }
        }));
        let got = decode(
            &Tap::letters("рвп"),
            &k,
            &words(&["рап"]),
            &Costs::default(),
        );
        assert_eq!(got.first().map(|s| s.prefix.as_str()), Some("рап"));
    }

    #[test]
    fn a_letter_off_the_map_is_still_a_candidate() {
        let k = qwerty();
        let got = decode(
            &Tap::letters("café"),
            &k,
            &words(&["café"]),
            &Costs::default(),
        );
        assert_eq!(got[0].prefix, "café");
    }

    #[test]
    fn a_tap_types_the_key_it_falls_on() {
        let k = qwerty();
        assert_eq!(k.letter_at(Pt { x: 0.4, y: 0.0 }), Some('q'));
        assert_eq!(k.letter_at(Pt { x: 0.6, y: 0.0 }), Some('w'));
        // Off every key: the nearest.
        assert_eq!(k.letter_at(Pt { x: -3.0, y: 0.0 }), Some('q'));
    }

    #[test]
    fn the_letter_keys_come_from_the_layout() {
        let cat = crate::layout::loader::test_catalog();
        let us = KeyMap::from_layout(cat.get("us").unwrap(), ViewId::Base, 1000, 400);
        assert_eq!(us.len(), 26);
        let (q, w, a) = (
            us.key('q').unwrap(),
            us.key('w').unwrap(),
            us.key('a').unwrap(),
        );
        assert!((q.width - 100.0).abs() < 0.01 && (q.height - 100.0).abs() < 0.01);
        assert!((w.center.x - q.center.x - 100.0).abs() < 0.01);
        // The second row starts half a key in.
        assert!((a.center.x - q.center.x - 50.0).abs() < 0.01);
        // The shifted view's capitals are the same letters.
        let shifted = KeyMap::from_layout(cat.get("us").unwrap(), ViewId::Shift, 1000, 400);
        assert_eq!(shifted.len(), 26);
        assert!(shifted.key('q').is_some());
    }
}
