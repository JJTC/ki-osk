//! What a deployment chose about the session: the flags that change what
//! keys type and what the strip offers, as opposed to how and where the
//! keyboard is drawn, which stay the platform's.

/// The session's switches, set once when the engine is made.
#[derive(Debug, Clone, Default)]
#[allow(clippy::struct_excessive_bools)] // independent switches, mirroring the CLI's
pub struct Config {
    /// No glide typing: the gesture recognizer reports no swipes.
    pub no_swipe: bool,
    /// No caret slide: a finger sliding along the space bar is a press of
    /// it like any other, rather than moving the caret.
    pub no_caret_slide: bool,
    /// No delete slide: a finger sliding left from Backspace deletes no
    /// words, rather than the word before the caret and one more for each
    /// step further, sliding back putting them back.
    pub no_delete_slide: bool,
    /// No prediction: no models are loaded and the strip stays empty.
    pub no_prediction: bool,
    /// Leave the strip empty until a word's first letter, rather than
    /// offering the word likely to come next.
    pub no_next_word: bool,
    /// No emoji picker: the ☺ key does nothing and no recents are kept.
    pub no_emoji: bool,
    /// Capitalise the first letter of an empty field and of each sentence.
    pub auto_capitalize: bool,
    /// A Tab key in every layout's bottom row.
    pub tab_key: bool,
    /// No `⌄` key to hide the keyboard.
    pub no_dismiss_key: bool,
    /// Long-press menus of accents and editing commands on every layout.
    pub long_press_alternates: bool,
    /// A row of the digits atop the letters' views (not a composer's, nor
    /// the emoji picker's).
    pub number_row: bool,
    /// Every row split in two, a gap in its middle, for two thumbs on a
    /// wide panel (not the emoji picker's).
    pub split_keys: bool,
    /// The emoji the word being typed names, on the strip's last slot
    /// (`pizza` 🍕), where the emoji catalogue's keywords are the
    /// language's (English).
    pub emoji_on_strip: bool,
    /// Keep what is copied (the platform says, [`crate::Event::Copied`]):
    /// the strip offers to paste a text just copied, and a long press on
    /// the emoji key opens the clipboard panel, its recent texts and those
    /// pinned.
    pub clipboard_history: bool,
    /// The editing panel ([`crate::editing`]): select all, copy, cut and
    /// paste, undo and redo, the arrows, Home and End, by a long press on
    /// the emoji key (or the clipboard panel's ✎ with the clipboard
    /// history on).
    pub editing_panel: bool,
    /// Replace a word typed with its correction on space or punctuation.
    pub autocorrect: bool,
    /// Two spaces typed quickly after a word end its sentence: the first
    /// becomes the layout's full stop (`word. `, Hindi's `शब्द। `), as a
    /// space after the one a strip word typed does.
    pub double_space_full_stop: bool,
    /// How long a key is held before its long press opens (its accents,
    /// the space bar's layouts), in milliseconds; `None` for
    /// [`osk_core::gesture::thresholds::LONG_PRESS_MS`]. Kept within
    /// [`osk_core::gesture::thresholds::LONG_PRESS_RANGE_MS`].
    pub long_press_ms: Option<u64>,
    /// Keep offensive words off the strip.
    pub filter_offensive: bool,
    /// The variety each language is read as (`en-GB`); a language alone
    /// (`en`) names none. A language not named takes its layout's.
    pub dialects: Vec<String>,
    /// Languages typed besides each layout's own (`da`, `en-GB`): the strip
    /// draws on them all, weighed by how likely each is to be the language
    /// of the sentence so far. A region names the variety, as in
    /// `dialects`, which comes first. At most two are typed with a layout's
    /// own, the first two named that are not it and that the platform has
    /// a lexicon for.
    pub languages: Vec<String>,
    /// Learn the words and word pairs typed, kept by the platform.
    pub learn_user_words: bool,
    /// Start hidden.
    pub hidden_on_start: bool,
    /// Who computes the strip ([`Prediction`]).
    pub prediction: Prediction,
    /// Hold the hardware keyboard for the whole of a field's focus while a
    /// composer is active, so a physical keyboard can start composition,
    /// rather than only while composing.
    pub grab_for_physical_keyboard: bool,
    /// Test harness: a tap types this, then Enter, and the session ends.
    pub payload: Option<String>,
    /// Test harness: the session ends after the first key typed.
    pub exit_after_first: bool,
}

/// Who computes the strip's full answer: the corrected, rescored words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Prediction {
    /// The engine, as each request is made. For a platform without
    /// threads, and for measuring.
    #[default]
    Inline,
    /// The platform, from [`crate::Action::Predict`] requests, answering
    /// with [`crate::Event::Predicted`]; meanwhile the strip keeps what it
    /// shows, and [`crate::Event::PredictedFast`] puts up the fast answer
    /// the request carries if the full one is late.
    Platform,
}
