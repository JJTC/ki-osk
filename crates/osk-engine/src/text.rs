//! What the engine knows of the field's text, and the strip it offers:
//! the text before the caret, read as the language's models were trained
//! (the word in progress, its context, where the caret is); what the
//! client reports of it and what is only an echo of the engine's own; the
//! suggestions, the autocorrect undo chip and swipe alternates; learning;
//! and committing a word in place of the one typed. The platform runs the
//! prediction worker; the computation it asks for is [`crate::predict`].

// This module is an extension of `session` rather than a peer: the names
// it needs are exactly the ones the engine is made of.
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::cast_possible_truncation, // surface-pixel coordinate math throughout,
    clippy::cast_possible_wrap,       // bounded by panel dimensions (≤ a few thousand px)
    clippy::cast_sign_loss,           // and clamped before indexing
    clippy::cast_precision_loss
)]

use super::session::*;
use crate::action::{Action, Timer};
use crate::geometry::SUGGEST_HEIGHT;
use crate::predict::{Request, Word};
use crate::{LOG_TARGET, logged};
use osk_core::context::{Caret, Splitter, Start, Typing, continues_word};
use osk_core::layout::ViewId;
use osk_core::prediction::correct::{Pt, Tap};
use osk_core::prediction::{Dictionary, Rescorer};

/// How much of the text before the caret the daemon keeps: far more than
/// the two words of context and the word in progress need.
const BEFORE_CARET_KEPT: usize = 256;

/// Strip slots: what the strip shows, and what is asked of the predictor
/// on the input-method path.
const STRIP_SLOTS: usize = 3;

/// How long a text the daemon produced counts for recognising the
/// client's echo of it: longer than an echo takes on slow kiosk hardware.
pub(crate) const ECHO_LAG_MS: u64 = 500;

/// How much of what was typed since the daemon lost track it keeps for
/// recognising the report that shows it.
const LOST_KEPT: usize = 64;

/// How long the autocorrect undo chip stays offered.
const AUTOCORRECT_UNDO_MS: u64 = 3_000;

/// How long a swipe's runner-up candidates stay on the strip for override.
/// Long enough to notice a wrong top-1 and fix it,
/// short enough that the strip is back to next-word prediction by the
/// time the user starts the following word.
const SWIPE_ALT_MS: u64 = 3_000;

/// How much of `lost`, what was typed since the daemon lost track, ends
/// `report`: all of it, or (while `recent`, the rest still on its way)
/// its longest start that does. In characters; `None` when no start of it
/// ends the report.
pub(crate) fn lost_shown(report: &str, lost: &str, recent: bool) -> Option<usize> {
    let ends: Vec<usize> = lost.char_indices().map(|(i, c)| i + c.len_utf8()).collect();
    let all = ends.len();
    if all > 0 && report.ends_with(lost) {
        return Some(all);
    }
    if !recent {
        return None;
    }
    (1..all)
        .rev()
        .find(|&k| report.ends_with(&lost[..ends[k - 1]]))
}

/// How many of the daemon's recent texts are kept for that.
const OWN_TEXTS_KEPT: usize = 32;

/// A text before the caret the daemon produced itself (by a key, a
/// Backspace or a commit), for telling the client's echo of it from news.
pub(crate) struct OwnText {
    /// When, on the engine's clock.
    at: u64,
    /// Bytes trimming had cut from the front of the client's text by then.
    cut: usize,
    text: String,
    /// The character after the caret the daemon expected then.
    after: Option<char>,
}

/// Whether `report` (the client's whole text before the caret, and the
/// character after it) is `own`. The character after the caret counts:
/// typing over a selection changes it, and that is news.
fn echoes(report: &str, after: Option<char>, own: &OwnText) -> bool {
    after == own.after && report.get(own.cut..) == Some(own.text.as_str())
}

/// Words too common for the strip to offer an emoji for, though the
/// catalogue's keywords hold them (`you` is one of 🥰's).
const NO_EMOJI_WORDS: [&str; 24] = [
    "and", "are", "but", "can", "for", "from", "get", "got", "had", "has", "have", "her", "him",
    "his", "its", "not", "one", "our", "she", "the", "they", "was", "with", "you",
];

/// How much of what a slide from Backspace deleted its undo chip shows,
/// in characters, before an ellipsis.
pub(crate) const UNDO_SHOWN_CHARS: usize = 24;

/// How soon after the space bar's space a second one makes it a full stop
/// ([`Engine::double_space_full_stop`]), in milliseconds.
pub(crate) const DOUBLE_SPACE_MS: u64 = 1100;

/// The full stops of scripts that have their own, on a layout's letters'
/// view in place of `.` or beside it: Devanagari's and Bengali's danda,
/// Urdu's, Armenian's, Myanmar's, Khmer's, Ethiopic's, Canadian
/// syllabics', Lisu's, Kayah Li's and Tibetan's.
const OWN_FULL_STOPS: [char; 10] = [
    '\u{964}', '\u{6D4}', '\u{589}', '\u{104B}', '\u{17D4}', '\u{1362}', '\u{166E}', '\u{A4FF}',
    '\u{A92F}', '\u{F0D}',
];

/// The full stop `layout`'s language ends its sentences with: its script's
/// own, where the letters' view has a key for it (Hindi's `।`), or else
/// `.` where it has that; `None` where it has neither.
pub(crate) fn full_stop(layout: &osk_core::layout::LayoutDef) -> Option<char> {
    let base = layout.views.iter().find(|v| v.id == ViewId::Base)?;
    let mut dot = false;
    for key in base.rows.iter().flat_map(|r| &r.keys) {
        let mut chars = key.label.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if OWN_FULL_STOPS.contains(&c) {
                return Some(c);
            }
            dot |= c == '.';
        }
    }
    dot.then_some('.')
}

/// A tap, as the corrector needs it: where it landed in keyboard
/// coordinates, the view it landed on, and the letter of the key it hit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TapAt {
    pub(crate) at: Pt,
    pub(crate) view: ViewId,
    pub(crate) key: Option<char>,
}

/// The view taps are measured against: the letters' own.
const MEASURED_VIEW: ViewId = ViewId::Base;

/// The tap for `letter`, just typed: its position only when it is the
/// letter of the key tapped, on the view taps are measured against. A
/// letter from another view (the Shift view's, whose keys may sit
/// elsewhere, or hold other letters), from a dead key, or from no tap at
/// all has none, and is corrected from the letter alone.
fn tap_for(letter: char, tap: Option<TapAt>) -> Tap {
    let letter = osk_core::prediction::correct::lower(letter);
    let at = tap
        .filter(|t| t.view == MEASURED_VIEW && t.key == Some(letter))
        .map(|t| t.at);
    Tap { letter, at }
}

/// Keep `taps` one per letter of the word in progress as it goes from
/// `old` to `new`: grown or shortened it keeps its taps; a new word, or
/// another one, starts with none.
fn follow_taps(taps: &mut Vec<Tap>, old: &str, new: &str) {
    let same = !old.is_empty() && (new.starts_with(old) || old.starts_with(new));
    if same {
        taps.truncate(new.chars().count());
    } else {
        taps.clear();
    }
}

/// The end of `text`, cut at whitespace so no word is split, when it has
/// grown past what prediction needs. `None` when what is left is one
/// token too long to read: where the caret is in it is unknown.
/// Where the last token of `text` starts: after its last whitespace.
fn token_start(text: &str) -> usize {
    text.char_indices()
        .rev()
        .find(|&(_, c)| c.is_whitespace())
        .map_or(0, |(i, c)| i + c.len_utf8())
}

fn trim_before_caret(text: String) -> Option<String> {
    if text.len() <= 2 * BEFORE_CARET_KEPT {
        return Some(text);
    }
    let mut from = text.len() - BEFORE_CARET_KEPT;
    while !text.is_char_boundary(from) {
        from += 1;
    }
    let cut = text[..from]
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace())
        .map(|(i, c)| i + c.len_utf8())
        .or_else(|| {
            text[from..]
                .char_indices()
                .find(|(_, c)| c.is_whitespace())
                .map(|(i, c)| from + i + c.len_utf8())
        })?;
    Some(text[cut..].to_string())
}

impl Engine {
    /// Recompute `self.suggestions` from the current buffer + dict,
    /// re-ranked by the active [`Rescorer`]. With nothing typed, the words
    /// likely to come next, where a word starts and there is context to
    /// predict them from; otherwise an empty strip.
    ///
    /// `predict_rescorer` is reloaded on every layout switch so the
    /// per-language n-gram swaps in cleanly. It is a `dyn Rescorer`,
    /// so another context model can sit behind it without changing the
    /// engine.
    pub(crate) fn refresh_suggestions(&mut self) {
        // Nothing is suggested in a password field, nor where prediction
        // is off.
        if !self.layout.prediction_enabled || self.content_sensitive || self.predict_dict.is_none()
        {
            self.clear_strip();
            return;
        }
        if self.current_word.is_empty() {
            // An undo chip or swipe alternates own the strip until they
            // expire or the next key retires them; a next-word answer
            // arriving meanwhile would replace them.
            if self.autocorrect_undo.is_some()
                || self.deletion_undo.is_some()
                || self.clipboard.offer.is_some()
                || self.swipe_alternates.is_some()
            {
                return;
            }
            // Before the first letter the strip offers the next word,
            // given the ones before it, where a word starts: after
            // whitespace or a strip tap. After a comma or an apostrophe a
            // tap would glue the word on. Nothing without context, or with
            // `--no-next-word`.
            if self.config.no_next_word
                || self.context_words.is_empty()
                || self.caret != Caret::WordStart
            {
                self.clear_strip();
                return;
            }
        }
        // A word in progress (Backspace into the corrected word, say) gets
        // completions, which take the strip from an undo chip: the chip
        // goes with it, since a tap on the strip would otherwise still
        // revert the correction, whatever slot it hit.
        if !self.current_word.is_empty() {
            self.drop_autocorrect_undo();
        }
        if self.predict_dict.is_none() {
            return;
        }
        let prefix = self.word_key(&self.current_word);
        // Without IM-v2 the strip keeps only what the keymap can type, so
        // more is asked for, to fill it ([`Engine::settle_strip`]).
        let typed_by_im = self.typed_by_im();
        let n = if typed_by_im {
            STRIP_SLOTS
        } else {
            3 * STRIP_SLOTS
        };

        let word = Word {
            prefix,
            taps: self.current_taps_for_word(),
            keys: self.letter_keys(),
        };
        // Every language typed, the layout's first, weighed by how likely
        // each is to be the sentence's.
        let models = self.models();
        let models: Vec<crate::predict::Models<'_>> = models
            .iter()
            .map(|(d, r)| (&**d as &dyn Dictionary, &**r as &dyn Rescorer))
            .collect();
        if self.predicts_inline() {
            let answer = crate::predict::answer_mixed(
                &models,
                &self.weights,
                word,
                self.context_words.clone(),
                String::new(), // surrounding_text reserved for IM-v2 plumbing
                n,
            );
            self.predicted(answer);
            return;
        }
        // Compute the fast result synchronously and send it with the
        // request. The platform's predictor may rescore within the 16 ms
        // strip-hold window; if not, the platform falls back to this
        // (`Event::PredictedFast`). Either way the strip doesn't redraw
        // inside this function, and keeps the old strip visible until the
        // answer comes.
        let fast = crate::predict::fast_mixed(
            &models,
            &self.weights,
            &word.prefix,
            &self.context_words,
            n,
        );
        self.out.push(Action::Predict(Request {
            word,
            context: self.context_words.clone(),
            weights: self.weights.clone(),
            fast,
            n,
        }));
    }

    /// Read again how likely each language typed is to be the sentence's
    /// ([`osk_core::prediction::languages::weights`]), from its words
    /// before the caret: the word in progress is not one yet.
    pub(crate) fn update_weights(&mut self) {
        if self.others.is_empty() {
            if self.weights.len() != 1 {
                self.weights = vec![1.0];
            }
            return;
        }
        let Some(dict) = self.predict_dict.clone() else {
            self.weights = vec![1.0];
            return;
        };
        let words = self.sentence_words();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let dicts: Vec<&dyn Dictionary> = std::iter::once(&*dict as &dyn Dictionary)
            .chain(self.others.iter().map(|l| &*l.dict as &dyn Dictionary))
            .collect();
        self.weights = osk_core::prediction::languages::weights(&dicts, &words);
    }

    /// The words of the sentence before the caret, as the lexicons key
    /// them, the word in progress left out.
    fn sentence_words(&self) -> Vec<String> {
        let Some(text) = self.before_caret.as_deref() else {
            return Vec::new();
        };
        let words = self.splitter().words(text);
        let from = words
            .iter()
            .rposition(|w| w.start == Start::Sentence)
            .unwrap_or(0);
        let mut out: Vec<String> = words[from..].iter().map(|w| w.text.clone()).collect();
        if self.caret == Caret::InWord {
            out.pop();
        }
        out
    }

    /// The language of the languages typed (0, the layout's; `i`, the
    /// `i - 1`th other) that `word` is likeliest written in.
    fn language_of(&self, word: &str) -> usize {
        let Some(dict) = &self.predict_dict else {
            return 0;
        };
        if self.others.is_empty() {
            return 0;
        }
        let dicts: Vec<&dyn Dictionary> = std::iter::once(&**dict as &dyn Dictionary)
            .chain(self.others.iter().map(|l| &*l.dict as &dyn Dictionary))
            .collect();
        osk_core::prediction::languages::language_of(&dicts, &self.weights, word)
    }

    /// Put the predictor's answer on the strip: cased like the keys,
    /// learned words folded in, and on the virtual-keyboard path only
    /// words the uploaded keymap can type whole, since a word is typed
    /// there key by key and one it cannot type would lose letters.
    pub(crate) fn settle_strip(&mut self) {
        self.fold_user_words();
        self.case_suggestions();
        if !(self.typed_by_im()) {
            let typeable: Vec<bool> = self.suggestions.iter().map(|w| self.can_type(w)).collect();
            let mut keep = typeable.into_iter();
            self.suggestions.retain(|_| keep.next().unwrap_or(false));
        }
        // Never a word the user blocked, from the models or learned.
        let blocked: Vec<bool> = self
            .suggestions
            .iter()
            .map(|w| self.is_blocked(&self.word_key(w)))
            .collect();
        let mut drop = blocked.into_iter();
        self.suggestions.retain(|_| !drop.next().unwrap_or(false));
        self.suggestions.truncate(STRIP_SLOTS);
        self.add_strip_emoji();
    }

    /// The word the strip shows at `x`, `y`, which a long press may block:
    /// not a chip, an emoji, a swipe's alternates or a composer's
    /// candidates, not in a password field, and only where learned words
    /// are kept (`--learn-user-words`), the blocked ones with them.
    pub(crate) fn strip_word_at(&self, x: f32, y: f32) -> Option<String> {
        if !self.config.learn_user_words
            || self.content_sensitive
            || self.swipe_alternates.is_some()
            || self.shows_undo_chip()
            || self.shows_paste_chip()
            || self.composer_strip()
        {
            return None;
        }
        let word = self.suggestions.get(self.suggestion_slot_at(x, y)?)?;
        word.chars().any(char::is_alphabetic).then(|| word.clone())
    }

    /// A long press on the strip, at `x`, `y`: a menu of one entry for the
    /// word there, which blocks it ([`Engine::block_word`]). Whether one
    /// opened.
    pub(crate) fn open_strip_menu(&mut self, x: f32, y: f32) -> bool {
        let Some(word) = self.strip_word_at(x, y) else {
            return false;
        };
        self.mount_popup(
            vec![osk_core::layout::KeyOutput::Text {
                text: format!("\u{1F6AB} Never suggest \u{201C}{word}\u{201D}"),
            }],
            None,
            None,
        );
        self.strip_menu = Some(word);
        self.redraw();
        true
    }

    /// Never offer `word` again: blocked in the learned words of each
    /// language typed, which keep it at once, and gone from the strip.
    pub(crate) fn block_word(&mut self, word: &str) {
        let key = self.word_key(word);
        self.user_words.block(&key);
        self.host
            .keep_learned_words(&self.user_words_lang, &mut self.user_words, false);
        for l in &mut self.others {
            l.user_words.block(&key);
            self.host
                .keep_learned_words(&l.lang, &mut l.user_words, false);
        }
        log::info!(target: LOG_TARGET, "osk_daemon: a word blocked from the strip");
        self.suggestions.retain(|w| *w != word);
        self.refresh_suggestions();
        self.note_strip_dirty();
    }

    /// Whether `key`, a word's identity, is blocked in the language's
    /// learned words or another language's typed with it.
    pub(crate) fn is_blocked(&self, key: &str) -> bool {
        self.user_words.is_blocked(key) || self.others.iter().any(|l| l.user_words.is_blocked(key))
    }

    /// The emoji the word being typed names, in the strip's last slot
    /// (`--emoji-on-strip`): `pizza` 🍕
    /// ([`osk_core::emoji::EmojiCatalogue::named_by`]), where the
    /// catalogue's keywords are the language's (English), for a word of
    /// three letters or more that is not one of English's commonest; a
    /// tap types it in place of the word.
    fn add_strip_emoji(&mut self) {
        if !self.config.emoji_on_strip
            || self.current_word.chars().count() < 3
            || !self.prediction_lang().starts_with("en")
        {
            return;
        }
        let key = self.word_key(&self.current_word);
        if NO_EMOJI_WORDS.contains(&key.as_str()) {
            return;
        }
        let Some(glyph) = self
            .emoji
            .as_ref()
            .and_then(|c| c.named_by(&key))
            .map(|e| e.glyph.clone())
        else {
            return;
        };
        if self.suggestions.contains(&glyph) || (!self.typed_by_im() && !self.can_type(&glyph)) {
            return;
        }
        self.suggestions.truncate(STRIP_SLOTS - 1);
        self.suggestions.push(glyph);
    }

    /// Drop suppressed words from the strip (`--filter-offensive`).
    ///
    /// Only for candidate sources that bypass `predict_dict`; everything
    /// drawn from the dictionary is already filtered by
    /// `FilteredDictionary`.
    pub(crate) fn filter_suggestions(&mut self) {
        if !self.config.filter_offensive {
            return;
        }
        let lang = self.prediction_lang().to_string();
        if self.offensive.as_ref().is_none_or(|(l, _)| *l != lang) {
            // Logged as an error where the models are made (`models_with`).
            let words = self.host.offensive(&lang).unwrap_or_default();
            log::debug!(target: LOG_TARGET,
                "osk_daemon: offensive filter for {lang}: {} words",
                words.len()
            );
            self.offensive = Some((lang, words));
        }
        let Some((_, words)) = self.offensive.as_ref() else {
            return;
        };
        self.suggestions.retain(|w| !words.contains(w));
    }

    /// Hit-test a tap on the suggestion strip. Returns the slot index
    /// (0..3) if the tap landed inside a non-empty slot, else None.
    pub(crate) fn suggestion_slot_at(&self, x: f32, y: f32) -> Option<usize> {
        // Must mirror the strip-render gate in `draw` / `build_gpu_scene`:
        // IME layouts have `prediction_enabled = false` but still show a
        // candidate bar while composing, and the next words after a commit
        // ([`Engine::composer_strip`]), and a tap there must select one.
        // Without the check the Hanzi render but tapping them does nothing.
        if !self.layout.prediction_enabled && !self.composer_strip() {
            return None;
        }
        if y < 0.0 || y >= SUGGEST_HEIGHT as f32 {
            return None;
        }
        crate::geometry::strip_slot_at(x, self.active_width(), 3, self.suggestions.len())
    }

    /// Track a new character committed by the user: it joins the text
    /// before the caret, and the word in progress and its context are read
    /// again from that ([`Engine::set_before_caret`]). A word typed to its end
    /// is learned (under `--learn-user-words`).
    pub(crate) fn prediction_observe(&mut self, c: char) {
        // Typed where prediction does not follow (emoji, an IME, a layout
        // without a model): what is before the caret is no longer known.
        if !self.layout.prediction_enabled {
            self.lose_track();
            return;
        }
        // Never let a password reach the predictor. It would be shown in
        // the suggestion strip, join the n-gram context, and under
        // `--learn-user-words` be written to disk.
        if self.content_sensitive {
            return;
        }
        let in_word = (self.caret == Caret::InWord && self.word_typed)
            .then(|| self.word_key(&self.current_word));
        // The word before it in its sentence, which the pair learned with it
        // starts from.
        let prev_word = self.context_words.last().cloned();
        let was_in_word = self.caret == Caret::InWord;
        if !self.start_known {
            self.record_lost(Some(c));
        }
        let text = match self.before_caret.take() {
            Some(mut t) => {
                t.push(c);
                Some(t)
            }
            // Lost track: nothing until the next whitespace, which starts
            // afresh. What is typed meanwhile is recorded, for the report
            // that shows it.
            None if c.is_whitespace() => Some(c.to_string()),
            None => None,
        };
        self.set_before_caret(text);
        self.remember_own();
        // A letter that starts a word starts one the user typed: only such
        // words are learned, never one read from the client's text (a
        // prefilled field, a password shown by its eye button).
        if !was_in_word && self.caret == Caret::InWord {
            self.word_typed = true;
        }
        // The letter's tap, when it extends the word: the corrector weighs
        // the keys near where it landed, not just the letter.
        let tap = self.tap_at.take();
        if self.caret == Caret::InWord
            && self.current_word.ends_with(c)
            && self.current_word.chars().count() == self.current_taps.len() + 1
        {
            // The tap's letter as the lexicon spells it (Turkish `I` is
            // `ı`), so the taps spell the word's identity.
            let key = self.word_key(&c.to_string());
            let mut one = key.chars();
            let letter = match (one.next(), one.next()) {
                (Some(l), None) => l,
                _ => c,
            };
            self.current_taps.push(tap_for(letter, tap));
        }
        if let Some(word) = in_word
            && self.caret != Caret::InWord
        {
            // The word it finished: the context's last when the character
            // grew it (`l` into `l'`), else the word as it was.
            let finished = self
                .context_words
                .last()
                .filter(|w| w.starts_with(&word))
                .cloned()
                .unwrap_or(word);
            self.learn_word(prev_word.as_deref(), &finished);
        }
        self.refresh_suggestions();
    }

    /// Set the text before the caret, and read the word in progress, its
    /// context and the caret's place from it the way the models were
    /// trained ([`typing_before_caret_in`]). `None`: the daemon lost track,
    /// and there is no word and no context until the next whitespace.
    pub(crate) fn set_before_caret(&mut self, text: Option<String>) {
        // Nothing known before the caret: no space a strip word typed either.
        if text.is_none() {
            self.auto_space = false;
        }
        let full = text.as_ref().map_or(0, String::len);
        self.before_caret = text.and_then(trim_before_caret);
        if let Some(t) = &self.before_caret {
            self.cut += full - t.len();
        } else {
            self.cut = 0;
            self.start_known = false;
            self.after_caret = None;
        }
        let splitter = self.splitter();
        // Where the text before the caret starts: a sentence's start when
        // it is the field's, whose first word has the sentence start for
        // context; else somewhere not known, where nothing is assumed.
        let start = if self.start_known && self.cut == 0 {
            Start::Sentence
        } else {
            Start::Break
        };
        // Where a word the strip typed with no space after it ends (Thai),
        // while the token at the caret still starts with it.
        let word_end = match (&self.word_end, &self.before_caret) {
            (Some(marked), Some(t)) => {
                let token = token_start(t);
                t[token..]
                    .starts_with(marked.as_str())
                    .then_some(token + marked.len())
            }
            _ => None,
        };
        if word_end.is_none() {
            self.word_end = None;
        }
        let mut typing = self.before_caret.as_deref().map_or_else(
            || Typing {
                caret: Caret::AfterWord,
                ..Typing::default()
            },
            |t| match word_end {
                Some(end) => splitter.typing_after_word(t, end, 2, start),
                None => splitter.typing_after(t, 2, start),
            },
        );
        // A word that goes on past the caret is none to complete.
        if typing.caret == Caret::InWord && self.after_caret.is_some_and(continues_word) {
            typing.word.clear();
            typing.caret = Caret::AfterWord;
        }
        let (old_key, new_key) = (
            splitter.normalize(&self.current_word),
            splitter.normalize(&typing.word),
        );
        follow_taps(&mut self.current_taps, &old_key, &new_key);
        self.current_word = typing.word;
        self.context_words = typing.context;
        self.caret = typing.caret;
        self.update_weights();
    }

    /// Remember the text before the caret the daemon just produced, to tell
    /// the client's echo of it from news (`context_from_text`).
    fn remember_own(&mut self) {
        if let Some(text) = &self.before_caret {
            self.own_texts.push_back(OwnText {
                at: self.now,
                cut: self.cut,
                text: text.clone(),
                after: self.after_caret,
            });
            while self.own_texts.len() > OWN_TEXTS_KEPT {
                self.own_texts.pop_front();
            }
        }
    }

    /// A key typed something the daemon cannot read back (a caret
    /// movement, say): what was being predicted is no longer known to be
    /// what the client holds. Nothing more until the next whitespace.
    pub(crate) fn prediction_lost_track(&mut self) {
        self.lose_track();
        self.clear_strip();
    }

    /// The text before the caret is no longer known, nor what was typed
    /// before this: the record of it starts again.
    pub(crate) fn lose_track(&mut self) {
        self.set_before_caret(None);
        self.typed_while_lost.clear();
        self.typed_lost_at = None;
    }

    /// A word committed in place of the one typed (`committed`, and
    /// `space` after it), in the record of what was typed since the daemon
    /// lost track: the typed word gives way to it, or, when the record does
    /// not end with that, the record is no longer what the client holds.
    fn record_lost_commit(&mut self, committed: &str, space: &str) {
        if self.typed_while_lost.ends_with(self.current_word.as_str()) {
            let keep = self.typed_while_lost.len() - self.current_word.len();
            self.typed_while_lost.truncate(keep);
            for c in committed.chars().chain(space.chars()) {
                self.record_lost(Some(c));
            }
        } else {
            self.typed_while_lost.clear();
        }
    }

    /// Record a character typed (`Some`) or erased (`None`) while the
    /// text's start is not known.
    fn record_lost(&mut self, c: Option<char>) {
        match c {
            Some(c) => {
                self.typed_while_lost.push(c);
                let over = self
                    .typed_while_lost
                    .chars()
                    .count()
                    .saturating_sub(LOST_KEPT);
                if over > 0 {
                    let cut = self
                        .typed_while_lost
                        .char_indices()
                        .nth(over)
                        .map_or(0, |(i, _)| i);
                    self.typed_while_lost.drain(..cut);
                }
            }
            None => {
                self.typed_while_lost.pop();
            }
        }
        self.typed_lost_at = Some(self.now);
    }

    /// Take the text before the caret from the client: its surrounding
    /// text, applied at the `done` that ends its batch. Not in a password
    /// field, whose words are never context. When it changes what
    /// prediction knows, the strip is refreshed.
    pub(crate) fn context_from_text(&mut self, before_caret: &str, after_caret: Option<char>) {
        if self.content_sensitive || !self.layout.prediction_enabled {
            return;
        }
        // The client's echo of a text the daemon itself produced lately,
        // the latest or one before it (the echo trails a fast typist): the
        // daemon's text stands, newer or the same. Recognised by the text
        // itself, not by length: a Backspace that deleted a selection, a
        // moved caret or another field give a text the daemon never had.
        let now = self.now;
        self.own_texts
            .retain(|o| now.saturating_sub(o.at) < ECHO_LAG_MS);
        let before = (
            self.current_word.clone(),
            self.context_words.clone(),
            self.caret,
        );
        // What was typed since the daemon lost track: a report that shows
        // it, all of it or its start (the rest still on its way, the report
        // trailing a fast typist), says what came before it. The daemon
        // takes the report, adds the rest itself, and remembers each step,
        // whose echoes are still to come.
        let recent = self
            .typed_lost_at
            .is_some_and(|at| now.saturating_sub(at) < ECHO_LAG_MS);
        if let Some(shown) = lost_shown(before_caret, &self.typed_while_lost, recent) {
            let lost = std::mem::take(&mut self.typed_while_lost);
            self.typed_lost_at = None;
            self.auto_space = false;
            self.adopt_report(before_caret, after_caret);
            self.remember_own();
            for c in lost.chars().skip(shown) {
                let mut text = self.before_caret.clone().unwrap_or_default();
                text.push(c);
                self.set_before_caret(Some(text));
                self.remember_own();
            }
            // Typed here when it lies within what was typed since.
            self.word_typed = self.caret == Caret::InWord && lost.ends_with(&self.current_word);
            return self.after_report(before_caret, &before);
        }
        // The client's echo of a text the daemon itself produced lately,
        // the latest or one before it (the echo trails a fast typist): the
        // daemon's text stands, newer or the same. Recognised by the text
        // itself, not by length: a Backspace that deleted a selection, a
        // moved caret or another field give a text the daemon never had.
        // While the daemon has lost track, the echo of a text from before
        // is stale when something was typed since, and may be the text now
        // when nothing was (a new line the client joined back).
        if let Some(i) = self
            .own_texts
            .iter()
            .position(|o| echoes(before_caret, after_caret, o))
            && (self.before_caret.is_some() || !self.typed_while_lost.is_empty())
        {
            self.own_texts.drain(..i);
            return;
        }
        // The client's echo in its own spelling of the daemon's text (a
        // typographic apostrophe for the typed one, a capital at a sentence
        // start): the same words, so the same state; but the client's bytes
        // are the text now, the ones a commit deletes.
        if self.before_caret.is_some()
            && let Some(i) = self
                .own_texts
                .iter()
                .position(|o| self.respells(before_caret, after_caret, o))
        {
            self.own_texts.drain(..i);
            let typed = self.word_typed;
            let own = std::mem::take(&mut self.own_texts);
            self.adopt_report(before_caret, after_caret);
            self.own_texts = own;
            self.word_typed = typed;
            return self.after_report(before_caret, &before);
        }
        // News: a word read from the client's text was not typed here, nor
        // a space before the caret by a strip word.
        self.typed_while_lost.clear();
        self.typed_lost_at = None;
        self.auto_space = false;
        self.adopt_report(before_caret, after_caret);
        if self.current_word != before.0 {
            self.word_typed = false;
        }
        self.after_report(before_caret, &before);
    }

    /// Whether `report` is `own` in other spellings of the same words.
    fn respells(&self, report: &str, after: Option<char>, own: &OwnText) -> bool {
        after == own.after
            && report
                .get(own.cut..)
                .is_some_and(|r| self.word_key(r) == self.word_key(&own.text))
    }

    /// Whether `text` ends with `word` and `after`, what was typed after it
    /// (its space, or the punctuation autocorrect acted on), in any spelling
    /// of the word (a client may have retyped its apostrophe).
    fn ends_with_committed(&self, text: &str, word: &str, after: &str) -> bool {
        text.strip_suffix(after)
            .and_then(|t| t.rsplit(char::is_whitespace).next())
            .is_some_and(|last| self.word_key(last).ends_with(&self.word_key(word)))
    }

    /// `word` as `text` holds it before `after`: the shortest end of it
    /// that is the same word, which the client may spell otherwise.
    fn committed_in_text<'a>(&self, text: &'a str, word: &str, after: &str) -> Option<&'a str> {
        let t = text.strip_suffix(after)?;
        let want = self.word_key(word);
        t.char_indices()
            .rev()
            .map(|(i, _)| &t[i..])
            .find(|s| self.word_key(s) == want)
    }

    /// Take the client's report as the text before the caret, its start
    /// known.
    fn adopt_report(&mut self, before_caret: &str, after_caret: Option<char>) {
        self.own_texts.clear();
        self.after_caret = after_caret;
        self.cut = 0;
        // Known before it is read: the field's start is a sentence's.
        self.start_known = true;
        self.set_before_caret(Some(before_caret.to_string()));
    }

    /// After a report was taken: retire offers it moved away from, and
    /// refresh the strip when what prediction knows changed.
    fn after_report(&mut self, before_caret: &str, before: &(String, Vec<String>, Caret)) {
        log::trace!(target: LOG_TARGET,
            "osk_daemon: surrounding text: context {:?}, caret {:?}",
            self.context_words,
            self.caret
        );
        // An undo chip or swipe alternates act on the word they committed,
        // so they go once the text before the caret no longer ends with
        // it (the caret moved, another field): only then.
        if let Some(w) = &self.swipe_alternates
            && !self.ends_with_committed(before_caret, w, self.space_after(w))
        {
            self.dismiss_swipe_alternates();
        }
        if let Some(u) = &self.autocorrect_undo
            && !self.ends_with_committed(before_caret, &u.correction, &u.after)
        {
            self.drop_autocorrect_undo();
        }
        // The client's text says something typing did not: the strip
        // follows.
        if (
            self.current_word.clone(),
            self.context_words.clone(),
            self.caret,
        ) != *before
        {
            self.refresh_suggestions();
        }
    }

    /// Keep the word in progress's taps by their letters alone: where they
    /// landed was measured on keys that are gone (another layout's).
    pub(crate) fn forget_tap_positions(&mut self) {
        for t in &mut self.current_taps {
            t.at = None;
        }
        self.tap_at = None;
    }

    /// The taps of the word in progress, when they spell it as the lexicon
    /// does, one per letter;
    /// none otherwise, and the corrector takes the letters as typed on
    /// their keys' centres.
    fn current_taps_for_word(&self) -> Vec<Tap> {
        let key = self.word_key(&self.current_word);
        let spelled = self.current_taps.len() == key.chars().count()
            && self
                .current_taps
                .iter()
                .zip(key.chars())
                .all(|(t, c)| t.letter == c);
        if spelled {
            self.current_taps.clone()
        } else {
            Vec::new()
        }
    }

    /// The letter keys of the view taps are measured against
    /// ([`MEASURED_VIEW`]), where the active panel lays them out: in the
    /// coordinates `handle_tap` records taps in. Not the view on screen,
    /// which may be another by the time a request goes out (Shift is still
    /// up after its letter), and whose keys can sit elsewhere.
    fn letter_keys(&self) -> Option<std::sync::Arc<osk_core::prediction::correct::KeyMap>> {
        let (width, height) = (
            self.surface.0,
            self.surface.1.saturating_sub(SUGGEST_HEIGHT),
        );
        let keys = osk_core::prediction::correct::KeyMap::from_layout(
            &self.layout,
            MEASURED_VIEW,
            width,
            height,
        );
        (!keys.is_empty()).then(|| std::sync::Arc::new(keys))
    }

    /// Empty the strip, and retire any request still in flight, so a late
    /// answer cannot refill it.
    pub(crate) fn clear_strip(&mut self) {
        self.suggestions.clear();
        self.suggestions_for.clear();
        self.correction = None;
        self.out.push(Action::CancelPrediction);
        self.note_strip_dirty();
        // Off the screen and off AT-SPI now, not at the next draw: an
        // emptied strip must not be left drawn and published, and hidden,
        // there may be no draw before the next user.
        self.out.push(Action::StripCleared);
        if self.visible {
            self.redraw();
        }
    }

    /// Retire the undo chip, of a correction or of a deletion, and its
    /// timer, and the paste chip.
    pub(crate) fn drop_autocorrect_undo(&mut self) {
        let deletion = self.deletion_undo.take().is_some();
        if self.autocorrect_undo.take().is_some() || deletion {
            self.out.push(Action::CancelTimer(Timer::AutocorrectUndo));
        }
        self.clipboard.offer = None;
        // And off the strip, if it is there.
        if self.shows_undo_chip() || self.shows_paste_chip() {
            self.clear_strip();
        }
    }

    /// Whether the strip shows an undo chip, of a correction or of a
    /// deletion.
    pub(crate) fn shows_undo_chip(&self) -> bool {
        self.suggestions
            .first()
            .is_some_and(|s| s.starts_with('\u{21a9}'))
    }

    /// Whether the strip shows the paste chip ([`Engine::offer_paste`]).
    pub(crate) fn shows_paste_chip(&self) -> bool {
        self.suggestions
            .first()
            .is_some_and(|s| s.starts_with(crate::clipboard::PASTE_MARK))
    }

    /// Keep only the word in progress: for a hidden keyboard, which at a
    /// kiosk is the end of a session, so the next user's words are not
    /// predicted from the last one's. Mid-token, where no word is in
    /// progress, not even that.
    pub(crate) fn keep_only_word(&mut self) {
        let text = match self.caret {
            Caret::InWord => Some(self.current_word.clone()),
            Caret::WordStart => Some(String::new()),
            Caret::BeforeWord | Caret::AfterWord => None,
        };
        self.set_before_caret(text);
        // An assumed start, and a word that may be finished by someone
        // else: neither learned nor autocorrected as typed.
        self.start_known = false;
        self.word_typed = false;
        self.own_texts.clear();
    }

    /// Forget everything prediction holds about the text: the word in
    /// progress, its context, and whatever the strip offers, the undo
    /// chip and swipe alternates included. For a change of field, a
    /// hidden keyboard (at a kiosk, the next user), and a password field:
    /// what the strip learned from one text must not show in another.
    pub(crate) fn reset_prediction_state(&mut self) {
        self.assume_field_start();
        self.word_typed = false;
        self.typed_while_lost.clear();
        self.own_texts.clear();
        self.pending_surrounding = None;
        self.space_typed_at = None;
        self.last_typed = None;
        self.clear_offers();
    }

    /// A field's start, where nothing says otherwise: the keyboard's
    /// first, and a newly focused field's. Most fields start empty, and a
    /// client that sends its surrounding text sends it with the focus, in
    /// the batch whose `done` comes before any key, which replaces this. A
    /// client that never sends it (a terminal such as foot) would otherwise
    /// have nothing predicted, corrected or learned before its first space:
    /// auto-capitalisation assumes the same of the same fields. Such a
    /// field, prefilled, is read wrongly until a space or a report.
    pub(crate) fn assume_field_start(&mut self) {
        self.adopt_report("", None);
    }

    /// Withdraw everything the strip offers: suggestions, the undo chip and
    /// swipe alternates (their timers too), and the request in flight, from
    /// the screen and from AT-SPI at once. The text before the caret stays:
    /// a keyboard hidden mid-word and shown again completes the same word.
    pub(crate) fn clear_offers(&mut self) {
        self.drop_autocorrect_undo();
        self.dismiss_swipe_alternates();
        self.clear_strip();
    }

    /// Record a finished word under `--learn-user-words`: one typed to its
    /// end (`prediction_observe`), or taken from the strip
    /// (`commit_suggestion`). The context is not kept here: it is read
    /// from the text before the caret.
    pub(crate) fn learn_word(&mut self, prev: Option<&str>, w: &str) {
        // Nothing typed in a password field is learned, nor an emoji from
        // the strip, which is not a word.
        if self.content_sensitive || !w.chars().any(char::is_alphanumeric) {
            return;
        }
        // Learn the committed word (lowercased by the caller) and
        // persist it so a returning user's vocabulary sticks.
        if self.config.learn_user_words && !w.is_empty() {
            // In the language it is likeliest in, with several typed.
            let i = self.language_of(w);
            let (lang, store) = if i == 0 {
                (self.user_words_lang.clone(), &mut self.user_words)
            } else {
                let l = &mut self.others[i - 1];
                (l.lang.clone(), &mut l.user_words)
            };
            store.record(w);
            // And that it followed the word before it in its sentence.
            if let Some(prev) = prev {
                store.record_pair(prev, w);
            }
            // THROTTLED. This runs on every space, and a save serialises
            // the whole map: saving here would rewrite the file per word,
            // wearing a kiosk's flash storage. `flush_user_words` covers
            // the points where losing the tail would show.
            self.host.keep_learned_words(&lang, store, true);
        }
    }

    /// Write out any learning the throttle is still holding.
    ///
    /// Required, not a nicety: `learn_word` only writes every
    /// [`osk_core::prediction::user_words::SAVE_INTERVAL`], so every
    /// path that ends a session has to flush or the tail is lost. Those
    /// paths are a language switch (below) and the keyboard being
    /// hidden (`set_visible`), which at a kiosk is what "the user walked
    /// away" looks like.
    pub(crate) fn flush_user_words(&mut self) {
        if !self.config.learn_user_words {
            return;
        }
        self.host
            .keep_learned_words(&self.user_words_lang, &mut self.user_words, false);
        self.flush_other_words();
    }

    /// Write out what was learned in the languages typed besides the
    /// layout's own, unthrottled.
    pub(crate) fn flush_other_words(&mut self) {
        if !self.config.learn_user_words {
            return;
        }
        for l in &mut self.others {
            self.host
                .keep_learned_words(&l.lang, &mut l.user_words, false);
        }
    }

    /// (Re)load the learned-word store for the current layout's
    /// language. No-op unless `--learn-user-words` is set, or when the
    /// language is unchanged.
    pub(crate) fn reload_user_words(&mut self) {
        if !self.config.learn_user_words {
            return;
        }
        let lang = self.prediction_lang().to_string();
        if lang == self.user_words_lang {
            return;
        }
        // Flush under the OLD language before the store is replaced —
        // the store is kept by `user_words_lang`, so doing this after the
        // swap would write English words into the German file.
        self.flush_user_words();
        if let Some(words) = self.host.learned_words(&lang) {
            self.user_words = words;
            log::info!(target: LOG_TARGET,
                "osk_daemon: {} learned words for {lang}",
                self.user_words.len()
            );
        }
        self.user_words_lang = lang;
    }

    /// Fold what was learned into the current suggestions
    /// (`UserWords::fold`), both still in the lexicon's lower case:
    /// `settle_strip` cases them after, and cuts the strip to its slots.
    /// No-op unless learning is on.
    pub(crate) fn fold_user_words(&mut self) {
        if !self.config.learn_user_words {
            return;
        }
        // Before the first letter only the next words learned after the
        // word before, where the strip offers next words at all.
        if self.current_word.is_empty()
            && (self.config.no_next_word || self.caret != Caret::WordStart)
        {
            return;
        }
        let prefix = self.word_key(&self.current_word);
        // Without a cap: the strip is cut to its slots after the
        // typeability filter (`settle_strip`).
        let dict = self.predict_dict.clone();
        let others: Vec<std::sync::Arc<dyn Dictionary + Send + Sync>> = self
            .others
            .iter()
            .map(|l| std::sync::Arc::clone(&l.dict))
            .collect();
        let known = |w: &str| {
            dict.as_ref().is_some_and(|d| d.unigram(w).is_some())
                || others.iter().any(|d| d.unigram(w).is_some())
        };
        let prev = self.context_words.last().map(String::as_str);
        let model = std::mem::take(&mut self.suggestions);
        let merged = if self.others.is_empty() {
            self.user_words.fold(prev, &prefix, &known, model)
        } else {
            // With several languages typed, each one's store in turn, the
            // likeliest language's first.
            let mut order: Vec<usize> = (0..self.weights.len()).collect();
            order.sort_by(|a, b| self.weights[*b].total_cmp(&self.weights[*a]));
            let mut merged = model;
            for i in order {
                let store = if i == 0 {
                    &self.user_words
                } else {
                    &self.others[i - 1].user_words
                };
                merged = store.fold(prev, &prefix, &known, merged);
            }
            merged
        };
        // Learned words come from the user-word store, not the
        // dictionary, so the `FilteredDictionary` wrapper never sees
        // them. This is the one path that has to filter for itself —
        // and it matters, because a word gets into that store by being
        // typed, which is exactly how a suppressed word would come back.
        self.suggestions = merged;
        self.filter_suggestions();
    }

    /// Autocorrect (opt-in via `--autocorrect`): when the engine found a
    /// whole-word correction of the word typed, from where its taps landed
    /// and what the language models expect, replace the word with it, and
    /// show an undo chip. On space it commits "`<correction>` "; before
    /// punctuation (`end`), only the correction, for the punctuation to
    /// follow ([`Engine::typed_after_correction`]). Returns whether a
    /// replacement happened.
    pub(crate) fn try_autocorrect(&mut self, end: WordEnd) -> bool {
        // Only a word typed here, from its first letter: not one read from
        // the client's text (a prefilled field, the caret put after a
        // word), nor one Backspace went back into, which may be one whose
        // correction was just undone.
        if !self.word_typed {
            return false;
        }
        let typed = self.word_key(&self.current_word);
        // Only ever act on suggestions computed for THIS word. The strip
        // keeps the previous word's entries while a request is in flight,
        // and replacing what the user typed with one of those is how
        // every word ended up autocorrected to an unrelated `STUDENTS`.
        if self.suggestions_for != typed {
            log::debug!(target: LOG_TARGET,
                "osk_daemon: autocorrect skipped; strip holds suggestions for \
                 {:?}, not {typed:?}",
                self.suggestions_for
            );
            return false;
        }
        // The engine's whole-word correction for this word, if it found
        // one that beats the word as typed (`Strip::correction`): never a
        // completion, never a word too rare to trust. eval-predict
        // measures exactly this.
        // With none, the word as typed, written as it usually is when it
        // was typed all in lower case and is usually capitalised (`i` as
        // `I`, German `haus` as `Haus`).
        let top = match self.correction.clone() {
            Some(top) => top,
            None if self.current_word == typed && self.usual(&typed) != typed => typed.clone(),
            None => return false,
        };
        let original = self.current_word.clone();
        // commit_word deletes the typed word and commits "<top> ", or
        // "<top>" before punctuation; a word the keymap cannot type stays
        // as typed, and the key types itself as usual. Cased like the word
        // it replaces, from its usual form.
        let top = self.cased_like(&original, &self.usual(&top));
        let after = match end {
            WordEnd::Space => After::Space,
            WordEnd::Punctuation => After::Nothing,
        };
        if !self.commit_word(&top, after) {
            return false;
        }
        log::info!(target: LOG_TARGET,
            "osk_daemon: autocorrect {} -> {}",
            logged(&original, false),
            logged(&top, false)
        );
        // One-tap undo chip in the strip, for 3 seconds or until the next
        // character, whichever comes first.
        self.suggestions = vec![format!("\u{21a9} {original}")];
        self.suggestions_for.clear();
        self.autocorrect_undo = Some(CorrectionUndo {
            after: match end {
                WordEnd::Space => self.space_after(&top).to_string(),
                WordEnd::Punctuation => String::new(),
            },
            pending: end == WordEnd::Punctuation,
            original,
            correction: top,
        });
        self.arm_autocorrect_undo_expiry();
        true
    }

    /// Retire the undo chip after [`AUTOCORRECT_UNDO_MS`].
    ///
    /// Otherwise the chip would sit in the strip until the next keystroke,
    /// on an idle kiosk forever, in the slot the next word's predictions
    /// want. Cancels any previous timer so two
    /// corrections in a row cannot have the first one's expiry clear the
    /// second one's chip.
    pub(crate) fn arm_autocorrect_undo_expiry(&mut self) {
        self.set_timer(Timer::AutocorrectUndo, AUTOCORRECT_UNDO_MS);
    }

    /// Revert the last autocorrect: delete the correction and what followed
    /// it, and put back the word as typed and the same. Driven by a tap on
    /// the undo chip.
    pub(crate) fn revert_autocorrect(&mut self, undo: &CorrectionUndo) {
        if self.replace_committed_word(&undo.correction, &undo.original, &undo.after) {
            log::info!(target: LOG_TARGET,
                "osk_daemon: autocorrect undo -> {}",
                logged(&undo.original, false)
            );
        }
    }

    /// What a strip word or a glide types after `word`: a space, unless the
    /// next word follows it directly (`l'`).
    pub(crate) fn space_after(&self, word: &str) -> &'static str {
        if self.splitter().glues_on(word) {
            ""
        } else {
            " "
        }
    }

    /// The character a key typed after a correction made before it
    /// (autocorrect on punctuation): the rest of what the undo chip puts
    /// back.
    pub(crate) fn typed_after_correction(&mut self, text: &str) {
        if let Some(u) = self.autocorrect_undo.as_mut().filter(|u| u.pending) {
            u.after = text.to_string();
            u.pending = false;
        }
    }

    /// Type `c` after autocorrect has acted on the word it ends, where the
    /// text rules say it acts on `c` as on space (`teh,` is `the,`), and as
    /// the text rules have it ([`Engine::type_by_rules`]). Whether `c` was
    /// typed; when not, the caller types it as the key says, then calls
    /// [`Engine::typed_after_correction`].
    pub(crate) fn type_character(&mut self, c: char, auto_space: bool) -> bool {
        let key = c.to_string();
        let corrects = self.config.autocorrect
            && self.caret == Caret::InWord
            && !self.current_word.is_empty()
            && self.takes_rules()
            && self
                .before_caret
                .as_deref()
                .is_some_and(|b| self.text_rules.corrects(b, &key));
        // The correction ends with the word: what was before the caret is
        // not there any more.
        let auto_space = auto_space && !(corrects && self.try_autocorrect(WordEnd::Punctuation));
        match self.type_by_rules(c, auto_space) {
            Some(typed) => {
                self.typed_after_correction(&typed);
                true
            }
            None => false,
        }
    }

    /// Where the word before the caret starts in `text`, the text before
    /// it, as a slide from Backspace deletes words: the spaces it ends
    /// with and the run of characters before them, or, in a language
    /// written without spaces between its words (Thai), the last word of
    /// that run, as its word list cuts it.
    pub(crate) fn word_start_before(&self, text: &str) -> usize {
        let end = text.trim_end().len();
        let start = token_start(&text[..end]);
        let splitter = self.splitter();
        if splitter.wants_word_list()
            && let Some(last) = splitter.pieces(&text[start..end]).last()
        {
            return start + last.range.start;
        }
        start
    }

    /// Delete the word before the caret ([`Engine::word_start_before`])
    /// from the client, and from what prediction knows: what was deleted,
    /// or `None` with nothing known before the caret.
    pub(crate) fn delete_word_before(&mut self) -> Option<String> {
        let text = self.before_caret.clone().filter(|t| !t.is_empty())?;
        let word = text[self.word_start_before(&text)..].to_string();
        if self.typed_by_im() && self.im_has_surrounding_text {
            self.out.push(Action::DeleteBefore(word.clone()));
            self.out.push(Action::Commit);
        } else {
            // Without surrounding text, or on the virtual keyboard:
            // Backspace is what deletes, a character at a time.
            for _ in word.chars() {
                self.send_keycode(14, 0);
            }
        }
        log::debug!(target: LOG_TARGET,
            "osk_daemon: backspace slide: {} character(s) deleted",
            word.chars().count()
        );
        self.set_before_caret(Some(text[..text.len() - word.len()].to_string()));
        self.remember_own();
        // Not a word typed here: one deleted into is not learned again.
        self.word_typed = false;
        Some(word)
    }

    /// Type `text` back at the caret, as a slide from Backspace or its undo
    /// chip puts back what the slide deleted. Whether it could: a keyboard
    /// typing through its keymap has keys for only so much.
    pub(crate) fn restore_text(&mut self, text: &str) -> bool {
        if self.typed_by_im() {
            self.out.push(Action::CommitString(text.to_string()));
            self.out.push(Action::Commit);
        } else if self.can_type(text) {
            self.type_text(text, 0);
        } else {
            return false;
        }
        let before = self.before_caret.take().map(|b| b + text);
        self.set_before_caret(before);
        self.remember_own();
        self.word_typed = false;
        true
    }

    /// A slide from Backspace ended having deleted `deleted` (a word at a
    /// time, the last word first): the strip offers it back, an undo chip
    /// as autocorrect's is, for as long, until the next key.
    pub(crate) fn offer_deletion_undo(&mut self, deleted: &[String]) {
        let text: String = deleted.iter().rev().map(String::as_str).collect();
        let shown = text.trim();
        let shown = if shown.chars().count() > UNDO_SHOWN_CHARS {
            let head: String = shown.chars().take(UNDO_SHOWN_CHARS - 1).collect();
            format!("{}\u{2026}", head.trim_end())
        } else {
            shown.to_string()
        };
        log::info!(target: LOG_TARGET,
            "osk_daemon: backspace slide: {} character(s) deleted in all, offered back",
            text.chars().count()
        );
        self.suggestions = vec![format!("\u{21a9} {shown}")];
        self.suggestions_for.clear();
        self.deletion_undo = Some(text);
        self.arm_autocorrect_undo_expiry();
        self.note_strip_dirty();
        self.redraw();
    }

    /// Whether the field's text is read by the text rules and autocorrect
    /// acts on punctuation in it: not in a password, an email address or a
    /// web address, which are taken as typed, nor where prediction does not
    /// follow the text.
    fn takes_rules(&self) -> bool {
        self.layout.prediction_enabled
            && !self.content_sensitive
            && !self.content_email
            && !self.content_url
    }

    /// Type `c` as the text rules have it (`osk_core::text_rules`), when a
    /// rule has more to do than type it: the space a strip word typed
    /// giving way to the punctuation after it, French spacing. `auto_space`:
    /// the space before the caret is one a strip word typed. Returns what
    /// was typed in its place, or `None` when no rule acts (or the keymap
    /// cannot type what it would) and `c` is the caller's to type.
    pub(crate) fn type_by_rules(&mut self, c: char, auto_space: bool) -> Option<String> {
        if !self.takes_rules() {
            return None;
        }
        let before = self.before_caret.as_deref()?;
        let edit = self.text_rules.typed(before, auto_space, &c.to_string())?;
        // Bytes, as the client holds the characters deleted:
        // delete_surrounding_text counts those.
        let bytes: usize = before
            .chars()
            .rev()
            .take(edit.delete)
            .map(char::len_utf8)
            .sum();
        // What that deletes, the client holding the same characters.
        let deleted = before[before.len() - bytes..].to_string();
        let use_im = self.typed_by_im();
        if !use_im && !self.can_type(&edit.insert) {
            // A character the keymap has no key for (a narrow no-break
            // space): the key types itself.
            return None;
        }
        if use_im && self.im_has_surrounding_text {
            if bytes > 0 {
                self.out.push(Action::DeleteBefore(deleted));
            }
            self.out.push(Action::CommitString(edit.insert.clone()));
            self.out.push(Action::Commit);
        } else {
            // Without surrounding text (a terminal), or on the virtual
            // keyboard: Backspace is what deletes.
            for _ in 0..edit.delete {
                self.send_keycode(14, 0);
            }
            if use_im {
                self.out.push(Action::CommitString(edit.insert.clone()));
                self.out.push(Action::Commit);
            } else {
                self.type_text(&edit.insert, 0);
            }
        }
        log::debug!(target: LOG_TARGET,
            "osk_daemon: text rule: {} character(s) deleted, {} typed",
            edit.delete,
            edit.insert.chars().count()
        );
        // What prediction knows follows the text, as if typed by hand.
        for _ in 0..edit.delete {
            self.prediction_backspace();
        }
        for ch in edit.insert.chars() {
            self.prediction_observe(ch);
        }
        self.auto_space = edit.auto_space;
        self.typed_by_rules = true;
        Some(edit.insert)
    }

    /// Whether the space the space bar just typed ends a word: it follows
    /// a character a sentence can end with
    /// ([`osk_core::autocaps::can_end_sentence`]), as the text before the
    /// caret says where it is known, or as `typed_before`, what the key
    /// before it typed, says where it is not.
    pub(crate) fn space_ends_word(&self, typed_before: Option<char>) -> bool {
        let before = match self.before_caret.as_deref() {
            Some(text) => {
                let mut back = text.chars().rev();
                if back.next() != Some(' ') {
                    return false;
                }
                back.next()
            }
            None => typed_before,
        };
        before.is_some_and(osk_core::autocaps::can_end_sentence)
    }

    /// The double-space full stop (`--double-space-full-stop`): a space
    /// typed within [`DOUBLE_SPACE_MS`] of the space bar's space after a
    /// word (`first`), or after the space a strip word or a glide typed
    /// (`auto_space`), makes that space the layout's full stop and types
    /// the space after it: `word. `, Hindi's `शब्द। `. Not in a password,
    /// an email address or a web address, nor in a language written
    /// without spaces between its words (Thai), whose spaces are
    /// punctuation of their own, nor through a composer, which takes the
    /// space bar itself. Whether it did.
    pub(crate) fn double_space_full_stop(
        &mut self,
        first: Option<u64>,
        auto_space: bool,
        time_ms: u64,
    ) -> bool {
        if !self.config.double_space_full_stop
            || self.content_sensitive
            || self.content_email
            || self.content_url
            || self.word_list.is_some()
            || self.ime.is_some()
        {
            return false;
        }
        let quick = first.is_some_and(|at| time_ms.saturating_sub(at) <= DOUBLE_SPACE_MS);
        if !quick && !auto_space {
            return false;
        }
        // Where the text before the caret is known, it says that space is
        // there, after a word.
        if self.before_caret.is_some() && !self.space_ends_word(None) {
            return false;
        }
        let Some(stop) = full_stop(&self.layout) else {
            return false;
        };
        let insert = format!("{stop} ");
        let use_im = self.typed_by_im();
        if !use_im && !self.can_type(&insert) {
            return false;
        }
        if use_im && self.im_has_surrounding_text {
            self.out.push(Action::DeleteBefore(" ".to_string()));
            self.out.push(Action::CommitString(insert.clone()));
            self.out.push(Action::Commit);
        } else {
            // Without surrounding text (a terminal), or on the virtual
            // keyboard: Backspace is what deletes.
            self.send_keycode(14, 0);
            if use_im {
                self.out.push(Action::CommitString(insert.clone()));
                self.out.push(Action::Commit);
            } else {
                self.type_text(&insert, 0);
            }
        }
        log::debug!(target: LOG_TARGET, "osk_daemon: two spaces: the full stop {stop:?}");
        // What prediction knows follows the text, as if typed by hand.
        self.prediction_backspace();
        for ch in insert.chars() {
            self.prediction_observe(ch);
        }
        // A new sentence: its first letter, a capital.
        let before = self
            .before_caret
            .clone()
            .unwrap_or_else(|| format!("{}{insert}", self.caps_tail.trim_end()));
        self.apply_auto_caps(&before);
        true
    }

    /// Replace an already-committed "`<from><after>`" in the client with
    /// "`<to><after>`", `after` what followed the word (its space, or the
    /// punctuation autocorrect acted on). Shared by the autocorrect undo chip and swipe-alternate
    /// picks: both differ from [`commit_suggestion`] in that the word is
    /// already *in* the client, so something has to erase it first.
    ///
    /// Which eraser depends on the client: `delete_surrounding_text` only
    /// means something to a client that
    /// tracks surrounding text and says so by sending
    /// `set_surrounding_text`. A terminal cannot — the shell owns the line
    /// buffer — so it receives the request, correctly ignores it, and the
    /// replacement lands *appended* to the word it was supposed to
    /// replace. Backspaces are what works there.
    pub(crate) fn replace_committed_word(&mut self, from: &str, to: &str, after: &str) -> bool {
        // An input method deletes the text itself (`DeleteBefore`, which
        // IM-v2 counts in BYTES); a backspace erases one CHARACTER. The two
        // are not interchangeable the moment a word is non-ASCII, and this
        // path is reachable with one (predictions and swipe candidates
        // come from per-language dictionaries).
        // The word as the client holds it, which may spell it otherwise (a
        // typographic apostrophe): its characters are the ones to delete.
        let held = self
            .before_caret
            .as_deref()
            .and_then(|t| self.committed_in_text(t, from, after))
            .unwrap_or(from)
            .to_string();
        let del_chars = held.chars().count() + after.chars().count();
        let use_im = self.typed_by_im();
        if use_im && self.im_has_surrounding_text {
            self.out
                .push(Action::DeleteBefore(format!("{held}{after}")));
            self.out.push(Action::CommitString(format!("{to}{after}")));
            self.out.push(Action::Commit);
        } else if use_im {
            log::debug!(target: LOG_TARGET,
                "osk_daemon: client sent no surrounding text; backspacing \
                 {del_chars} char(s) before committing {to:?}"
            );
            for _ in 0..del_chars {
                self.send_keycode(14, 0);
            }
            self.out.push(Action::CommitString(format!("{to}{after}")));
            self.out.push(Action::Commit);
        } else {
            // Key by key through the uploaded keymap; a word it cannot
            // type whole leaves the committed one in place.
            if !self.can_type(&format!("{to}{after}")) {
                log::warn!(target: LOG_TARGET,
                    "osk_daemon: the keymap cannot type {}; {} left in place",
                    logged(&to, false),
                    logged(&from, false)
                );
                return false;
            }
            for _ in 0..del_chars {
                self.send_keycode(14, 0);
            }
            self.type_text(&format!("{to}{after}"), 0);
        }
        // The replaced word is no longer what preceded the cursor, so the
        // n-gram context has to follow it — otherwise the next word is
        // predicted from a word the user just rejected.
        let committed = format!("{held}{after}");
        // The word before the replaced one, which the replaced pair began
        // with.
        let prev = (self.context_words.last() == Some(&self.word_key(from)))
            .then(|| self.context_words.iter().rev().nth(1).cloned())
            .flatten();
        if !self.start_known {
            self.typed_while_lost.clear();
        }
        let text = match self.before_caret.take() {
            Some(t) if t.ends_with(committed.as_str()) => {
                format!("{}{to}{after}", &t[..t.len() - committed.len()])
            }
            _ => format!("{to}{after}"),
        };
        self.set_before_caret(Some(text));
        self.remember_own();
        // And un-learn it. `commit_suggestion` recorded it in the user
        // dictionary on the way in (under --learn-user-words), so without
        // this the word the user explicitly overrode is reinforced by the
        // very act of overriding it, and comes back higher in the strip
        // next time. Persisted immediately, like `learn_word` does,
        // so a kiosk that loses power does not keep the rejection.
        if self.config.learn_user_words {
            let from = self.word_key(from);
            self.user_words.forget(&from);
            if let Some(prev) = &prev {
                self.user_words.forget_pair(prev, &from);
            }
            self.host
                .keep_learned_words(&self.user_words_lang, &mut self.user_words, false);
            // And in the other languages typed, whichever learned it.
            for l in &mut self.others {
                l.user_words.forget(&from);
                if let Some(prev) = &prev {
                    l.user_words.forget_pair(prev, &from);
                }
                self.host
                    .keep_learned_words(&l.lang, &mut l.user_words, false);
            }
        }
        self.learn_word(prev.as_deref(), &self.word_key(to));
        true
    }

    /// A backspace was tapped: the last character before the caret goes.
    pub(crate) fn prediction_backspace(&mut self) {
        if !self.layout.prediction_enabled {
            self.lose_track();
            return;
        }
        if self.content_sensitive {
            return;
        }
        let was_in_word = self.caret == Caret::InWord;
        if !self.start_known {
            self.record_lost(None);
        }
        let text = match self.before_caret.take() {
            // At the field's start, as the client reported it, there is
            // nothing to take back. Past a start only assumed, or what
            // trimming cut, what Backspace took is not known.
            Some(t) if t.is_empty() => (self.start_known && self.cut == 0).then_some(t),
            Some(mut t) => match t.pop() {
                // A new line or a tab, which the client may or may not
                // have joined back (a shell prompt ignores it, an editor
                // joins the lines): not known either.
                Some('\n' | '\t') => None,
                _ => Some(t),
            },
            None => None,
        };
        self.set_before_caret(text);
        self.remember_own();
        // Backspace into a finished word: it is the word in progress again,
        // but it was learned when it was finished.
        if !was_in_word {
            self.word_typed = false;
        }
        self.refresh_suggestions();
    }

    /// Commit `suggestion` via whichever output channel is live, plus a
    /// trailing space (none after an elided word, `l'`, which the next word
    /// follows directly), then reset the word buffer. Called on taps
    /// inside the suggestion strip and for glides: their space is an
    /// automatic one, which the punctuation typed next may move.
    pub(crate) fn commit_suggestion(&mut self, suggestion: &str) -> bool {
        self.commit_word(suggestion, After::AutoSpace)
    }

    /// Commit `suggestion` in place of the word typed, and `after` it.
    pub(crate) fn commit_word(&mut self, suggestion: &str, after: After) -> bool {
        // Under IM-v2 we can atomically delete the typed prefix + commit
        // the full word via delete_surrounding_text. Under plain
        // virtual-keyboard, backspacing and retyping the whole word races
        // the earlier keystrokes (foot: "bbe" for "be"); prefix-matched
        // suggestions start with what the user typed, so append the
        // missing suffix + space instead.
        let space = match after {
            After::Nothing => "",
            After::AutoSpace | After::Space => self.space_after(suggestion),
        };
        // BYTE count, not char count: the text-input-v3 / IM-v2 protocols
        // both spec `delete_surrounding_text` in *bytes*. `String::len()`
        // is bytes; resist the urge to "fix" this to `.chars().count()` —
        // that loses one byte per multibyte char (e.g. typing "café"
        // would only delete the leading 3 chars and leave a stray "é"
        // before the committed suggestion).
        let typed_len = u32::try_from(self.current_word.len())
            .expect("current_word fits in u32; words are bounded by user typing");
        // What of the suggestion the typed word already is: its shortest
        // start that is the same word (`Splitter::covered`), kept as typed,
        // so a typographic apostrophe or a mark the lexicon leaves out
        // stays, and only the rest is typed. A start that differs from what
        // was typed in case alone is retyped, so the word reads as the
        // strip showed it (Dutch `Ij` as `IJ`).
        let kept = self
            .splitter()
            .covered(&self.current_word, suggestion)
            .filter(|&n| {
                let head = &suggestion[..n];
                head == self.current_word || head.to_lowercase() != self.current_word.to_lowercase()
            });
        let continues = kept.is_some();
        let rest = &suggestion[kept.unwrap_or(0)..];
        // The word as it reads once committed.
        let committed = if continues {
            format!("{}{rest}", self.current_word)
        } else {
            suggestion.to_string()
        };
        if self.typed_by_im() {
            // `delete_surrounding_text` only means something to a client
            // that tracks surrounding text, which it advertises by
            // sending `set_surrounding_text`. Terminals don't: the shell
            // owns the line buffer, so there is nothing for the client to
            // delete. foot is the case in point — it receives the event
            // and correctly ignores it, and the typed prefix is left in
            // place with the full word appended after it ("zyxzyxwq").
            // So only ask for a deletion when the client has actually
            // sent us surrounding text; otherwise commit just the part
            // that isn't on screen yet, exactly like the
            // virtual-keyboard path below.
            let text = if continues {
                format!("{rest}{space}")
            } else {
                format!("{suggestion}{space}")
            };
            // Non-prefix suggestion (swipe, autocorrect) on a client with
            // no surrounding text: nothing can erase what was typed, so
            // fall back to backspaces before committing.
            let backspaces = if !self.im_has_surrounding_text && !continues {
                self.current_word.chars().count()
            } else {
                0
            };
            for _ in 0..backspaces {
                self.send_keycode(14, 0);
            }
            if typed_len > 0 && self.im_has_surrounding_text && !continues {
                log::debug!(target: LOG_TARGET,
                    "osk_daemon: IM-v2 delete_surrounding_text({typed_len}, 0) \
                     before committing {suggestion:?}"
                );
                self.out
                    .push(Action::DeleteBefore(self.current_word.clone()));
            } else if typed_len > 0 && !continues {
                log::debug!(target: LOG_TARGET,
                    "osk_daemon: client sent no surrounding text; committing \
                     {text:?} without delete_surrounding_text \
                     (backspaces={backspaces})"
                );
            }
            self.out.push(Action::CommitString(text));
            self.out.push(Action::Commit);
        } else {
            // Append only the suffix that isn't already on screen. If
            // the suggestion doesn't share the user's prefix (shouldn't
            // happen with prefix-matched dicts, but e.g. swipe picks
            // anything), fall back to backspace+retype.
            let suffix: String = if continues {
                rest.to_string()
            } else {
                suggestion.to_string()
            };
            // Key by key through the uploaded keymap. A word it cannot
            // type whole is not typed at all (`settle_strip` keeps such
            // words off the strip).
            if !self.can_type(&suffix) {
                log::warn!(target: LOG_TARGET,
                    "osk_daemon: the keymap cannot type {}; not committed",
                    logged(&suggestion, false)
                );
                return false;
            }
            // One backspace per CHARACTER typed, not per byte.
            if !continues {
                for _ in 0..self.current_word.chars().count() {
                    self.send_keycode(14, 0);
                }
            }
            self.type_text(&format!("{suffix}{space}"), 0);
        }
        // The word typed so far is now the suggestion and a space: the
        // context of the next word, and where it starts. So it is in the
        // record of what was typed since the daemon lost track.
        if !self.start_known {
            self.record_lost_commit(&committed, space);
        }
        // Learned word by word, as the splitter reads them: an elided word
        // and the next (`c'est`, a correction of `cest`) are two.
        let mut prev = self.context_words.last().cloned();
        for w in self.splitter().words(suggestion) {
            self.learn_word(prev.as_deref(), &w.text);
            prev = Some(w.text);
        }
        let text = match self.before_caret.take() {
            Some(mut t) if t.ends_with(self.current_word.as_str()) => {
                t.truncate(t.len() - self.current_word.len());
                t.push_str(&committed);
                t.push_str(space);
                t
            }
            _ => format!("{committed}{space}"),
        };
        // A word typed with no space after it, as Thai is written: the next
        // starts here, whatever a cut of the run would say.
        self.word_end = (space.is_empty() && self.splitter().wants_word_list())
            .then(|| text[token_start(&text)..].to_string());
        self.set_before_caret(Some(text));
        self.remember_own();
        self.suggestions.clear();
        // A space the strip typed is one the punctuation after it may move.
        self.auto_space = after == After::AutoSpace && !space.is_empty();
        self.space_typed_at = None;
        self.last_typed = None;
        true
    }

    /// Apply the live Shift state to a dictionary word (the dictionary is
    /// lower case). The one rule for both what the strip shows and what
    /// gets committed, applied wherever suggestions are assigned (the fast
    /// path, the worker, swipe alternates): a word the user sees in upper
    /// case must arrive in upper case.
    ///
    /// Idempotent, so a caller that cases a suggestion for display and
    /// then commits the same string is not punished for it.
    pub(crate) fn cased(&self, word: &str) -> String {
        if self.shift_locked {
            return self.upper(word);
        }
        if self.current_view == ViewId::Shift {
            // Title case, not upper: a one-shot Shift capitalises the
            // next letter only.
            return self.title(word);
        }
        word.to_string()
    }

    /// `word` with a capital first: in Dutch the digraph IJ is one letter,
    /// capitalised whole (`IJsland`).
    fn title(&self, word: &str) -> String {
        if self.dutch() && word.starts_with("ij") {
            return format!("IJ{}", &word[2..]);
        }
        let mut cs = word.chars();
        cs.next().map_or_else(String::new, |first| {
            self.splitter().upper(first) + cs.as_str()
        })
    }

    /// `word` in capitals, as its language writes them (Turkish `i` is
    /// `İ`).
    fn upper(&self, word: &str) -> String {
        let splitter = self.splitter();
        word.chars().map(|c| splitter.upper(c)).collect()
    }

    fn dutch(&self) -> bool {
        self.prediction_lang() == "nl"
    }

    /// The language prediction reads the text in: the layout's prediction
    /// language, or its own id.
    pub(crate) fn prediction_lang(&self) -> &str {
        self.layout
            .prediction_lang
            .as_deref()
            .unwrap_or(&self.layout.id)
    }

    /// How that language splits text into words: with its word list, where
    /// it is written without spaces between words (Thai).
    pub(crate) fn splitter(&self) -> Splitter {
        let splitter = Splitter::new(self.prediction_lang());
        match &self.word_list {
            Some(list) => splitter.with_word_list(std::sync::Arc::clone(list)),
            None => splitter,
        }
    }

    /// A word's identity, as the lexicon, the n-gram tables and the learned
    /// words key it ([`Splitter::normalize`]).
    pub(crate) fn word_key(&self, word: &str) -> String {
        self.splitter().normalize(word)
    }

    /// `word` cased like `typed`, the word it completes or replaces: all
    /// capitals when that was (two letters or more), a capital first when
    /// that began with one, else as the keys would type it now ([`cased`]).
    /// The Shift that capitalised a sentence's first letter is gone by the
    /// time a correction or a completion of it is committed.
    pub(crate) fn cased_like(&self, typed: &str, word: &str) -> String {
        let mut letters: Vec<char> = typed.chars().filter(|c| c.is_alphabetic()).collect();
        // Dutch capitalises the digraph IJ as one letter (IJsland): it is a
        // capital first, not two capitals.
        if self.dutch() && letters.starts_with(&['I', 'J']) {
            letters.drain(..1);
        }
        if self.shift_locked || (letters.len() > 1 && letters.iter().all(|c| c.is_uppercase())) {
            return self.upper(word);
        }
        if letters.first().is_some_and(|c| c.is_uppercase()) {
            return self.title(word);
        }
        self.cased(word)
    }

    pub(crate) fn case_suggestions(&mut self) {
        for i in 0..self.suggestions.len() {
            let word = self.usual(&self.suggestions[i]);
            self.suggestions[i] = if self.current_word.is_empty() {
                self.cased(&word)
            } else {
                self.cased_like(&self.current_word, &word)
            };
        }
    }

    /// `word`, a lexicon word, as its language usually writes it (`Haus`,
    /// `I`), or as it is when that is in lower case.
    pub(crate) fn usual(&self, word: &str) -> String {
        if self.others.is_empty() {
            return self
                .usual_forms
                .as_ref()
                .and_then(|f| f.form(word))
                .unwrap_or_else(|| word.to_string());
        }
        // With several languages typed: as the likeliest language that
        // knows the word writes it (Danish `i` is lower case, English `I`).
        let mut order: Vec<usize> = (0..self.weights.len()).collect();
        order.sort_by(|a, b| self.weights[*b].total_cmp(&self.weights[*a]));
        for i in order {
            let (knows, forms) = if i == 0 {
                (
                    self.predict_dict
                        .as_ref()
                        .is_some_and(|d| d.unigram(word).is_some()),
                    &self.usual_forms,
                )
            } else {
                let l = &self.others[i - 1];
                (l.dict.unigram(word).is_some(), &l.usual_forms)
            };
            if knows {
                return forms
                    .as_ref()
                    .and_then(|f| f.form(word))
                    .unwrap_or_else(|| word.to_string());
            }
        }
        word.to_string()
    }

    /// Put a swipe's ranked candidates in the strip and remember which one
    /// was committed, so a tap there replaces rather than appends.
    ///
    /// Slot 0 is the committed word itself, kept deliberately: it shows
    /// what the swipe decided, and the runner-ups read as alternatives to
    /// it rather than as a fresh prediction. Tapping it is a no-op.
    pub(crate) fn offer_swipe_alternates(&mut self, committed: String, alts: Vec<String>) {
        if alts.len() < 2 {
            return; // nothing to override with
        }
        log::info!(target: LOG_TARGET,
            "osk_daemon: swipe alternates offered: {} (committed {})",
            logged(&&alts[1..], false),
            logged(&committed, false)
        );
        self.suggestions = alts;
        // Not predictions for a typed prefix — autocorrect must not use them.
        self.suggestions_for.clear();
        self.case_suggestions();
        self.swipe_alternates = Some(committed);
        self.note_strip_dirty();
        self.arm_swipe_alt_expiry();
    }

    /// Arm the [`SWIPE_ALT_MS`] expiry for the alternates strip, cancelling
    /// any previous one so two swipes in a row can't have the first one's
    /// timer clear the second one's offer.
    pub(crate) fn arm_swipe_alt_expiry(&mut self) {
        self.set_timer(Timer::SwipeAlternates, SWIPE_ALT_MS);
    }

    /// Drop a pending alternates offer and its timer. Called from every
    /// path that makes the offer stale — the next character, a backspace,
    /// a layout switch, hide — because the strip must not keep claiming a
    /// tap means "replace the word I committed" once that word is no
    /// longer the last thing in the client.
    pub(crate) fn dismiss_swipe_alternates(&mut self) {
        if self.swipe_alternates.take().is_some() {
            self.clear_strip();
            self.out.push(Action::CancelTimer(Timer::SwipeAlternates));
        }
    }
}

/// What ends the word autocorrect acts on: space, or punctuation the text
/// rules say it acts on as on space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WordEnd {
    Space,
    Punctuation,
}

/// What a committed word is followed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum After {
    /// The space a strip word or a glide types: automatic, so the
    /// punctuation typed next may move it (the text rules' `AUTOSPACE`).
    AutoSpace,
    /// A space the user typed (autocorrect on space).
    Space,
    /// Nothing: punctuation follows (autocorrect on punctuation).
    Nothing,
}

/// What the autocorrect undo chip puts back.
#[derive(Debug, Clone)]
pub(crate) struct CorrectionUndo {
    /// The word as typed.
    pub(crate) original: String,
    /// The correction that replaced it.
    pub(crate) correction: String,
    /// What was typed after the correction: its space, or the punctuation
    /// autocorrect acted on, with what the text rules made of it.
    pub(crate) after: String,
    /// Autocorrect acted before punctuation not typed yet: `after` is
    /// what the same key types next.
    pub(crate) pending: bool,
}

#[cfg(test)]
mod tests {
    use super::{
        BEFORE_CARET_KEPT, MEASURED_VIEW, OwnText, Pt, Tap, TapAt, echoes, follow_taps, lost_shown,
        tap_for, trim_before_caret,
    };
    use osk_core::layout::ViewId;

    fn own(cut: usize, text: &str) -> OwnText {
        OwnText {
            at: 0,
            cut,
            text: text.to_string(),
            after: None,
        }
    }

    #[test]
    fn a_report_shows_what_was_typed_since_or_its_start() {
        assert_eq!(lost_shown("Hi ok then", "ok then", false), Some(7));
        // Its start, the rest on its way: only while it is recent.
        assert_eq!(lost_shown("Hi ok t", "ok then", true), Some(4));
        assert_eq!(lost_shown("Hi ok t", "ok then", false), None);
        assert_eq!(lost_shown("¿Q", "¿Qué", true), Some(2));
        // A stale report, from before: none of it.
        assert_eq!(lost_shown("Hi ", "ok then", true), None);
        assert_eq!(lost_shown("anything", "", true), None);
    }

    #[test]
    fn an_echo_is_the_same_text_not_a_shorter_one() {
        assert!(echoes("I saw hell", None, &own(0, "I saw hell")));
        // A Backspace that deleted a selection: a text the daemon never had.
        assert!(!echoes("I saw ", None, &own(0, "I saw hel")));
        // Another field, empty.
        assert!(!echoes("", None, &own(0, "X")));
        // The same text with another character after the caret (typed over
        // a selection): news too.
        assert!(!echoes("I saw t", Some('w'), &own(0, "I saw t")));
    }

    #[test]
    fn an_echo_of_a_long_text_is_compared_past_what_trimming_cut() {
        let long = format!("{}I saw hel", "word ".repeat(200));
        let kept = trim_before_caret(long.clone()).unwrap();
        let cut = long.len() - kept.len();
        assert!(echoes(&long, None, &own(cut, &kept)));
        assert!(!echoes(&format!("{long}l"), None, &own(cut, &kept)));
        // A cut inside a character never matches, nor panics.
        assert!(!echoes("é", None, &own(1, "")));
    }

    fn taps(word: &str) -> Vec<Tap> {
        Tap::letters(word)
    }

    #[test]
    fn taps_follow_the_word_and_never_another() {
        let mut t = taps("cat");
        follow_taps(&mut t, "cat", "ca");
        assert_eq!(t.len(), 2, "Backspace keeps the first taps");
        follow_taps(&mut t, "ca", "");
        assert!(t.is_empty(), "the word ended");
        let mut t = taps("ca");
        // The caret moved into other text: another word, none of its taps.
        follow_taps(&mut t, "ca", "do");
        assert!(t.is_empty());
        // A word cleared without its taps, then a new one: none carried.
        let mut t = taps("ca");
        follow_taps(&mut t, "", "do");
        assert!(t.is_empty());
    }

    #[test]
    fn only_a_keys_own_letter_on_the_measured_view_keeps_its_position() {
        let at = Pt { x: 1.0, y: 2.0 };
        let on = |view, key| Some(TapAt { at, view, key });
        assert!(tap_for('e', on(MEASURED_VIEW, Some('e'))).at.is_some());
        // Typed on the Shift view: measured against Base, so no position.
        assert!(tap_for('E', on(ViewId::Shift, Some('e'))).at.is_none());
        // A dead key's composition is not the key's own letter.
        assert!(tap_for('é', on(MEASURED_VIEW, Some('e'))).at.is_none());
        assert!(tap_for('e', None).at.is_none());
    }

    #[test]
    fn trimming_never_cuts_a_character() {
        // Two- and three-byte letters, at both parities of the cut.
        for unit in ["я ", "яя ", "字 ", "字字 "] {
            for lead in 0..4 {
                let text = format!("{}{}", "x".repeat(lead), unit.repeat(400));
                let kept = trim_before_caret(text.clone()).expect("cut at a space");
                assert!(text.ends_with(&kept));
                assert!(kept.len() >= BEFORE_CARET_KEPT && kept.len() <= 2 * BEFORE_CARET_KEPT);
            }
        }
    }

    #[test]
    fn one_token_too_long_is_lost_track() {
        assert_eq!(trim_before_caret("я".repeat(600)), None);
        // Words after it are kept.
        let text = format!("{} да нет", "я".repeat(600));
        assert_eq!(trim_before_caret(text).as_deref(), Some("да нет"));
    }
}
