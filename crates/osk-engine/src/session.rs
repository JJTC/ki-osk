//! The engine: the keyboard session's state, what each event does to it,
//! and what the platform reads of it to draw it.
//!
//! Everything here is what the keyboard is and does; nothing here is how a
//! platform shows it or carries out what it says.

use std::collections::VecDeque;
use std::sync::Arc;

use osk_core::emoji::EmojiCatalogue;
use osk_core::gesture::{GestureEngine, TouchPhase};
use osk_core::ime::{Ime, KeyEvent};
use osk_core::layout::{KeyOutput, LayoutCatalog, LayoutDef, ViewId};
use osk_core::prediction::correct::Tap;
use osk_core::prediction::{Dictionary, Rescorer};
use osk_core::suggestion::Suggestion;

use crate::LOG_TARGET;
use crate::action::{Action, Damage, Event, FieldKind, Timer};
use crate::config::{Config, Prediction};
use crate::geometry::{EMOJI_STRIP_SLOTS, KeyHit, KeyboardLayoutCache, Rect, SUGGEST_HEIGHT};
use crate::host::Host;
use crate::keymap::Keymap;
use crate::keys::EmailKeyCell;
use crate::models::{Language, forms_for, models_for, other_languages};
use crate::predict::Answer;
use crate::text::{CorrectionUndo, OwnText, TapAt};
use crate::touch::{CaretSlide, RepeatState};

/// The keyboard session.
// The session's whole state lives here; several independent boolean
// modes (visible, composing, sensitive, …) are exactly what it is.
#[allow(clippy::struct_excessive_bools)]
pub struct Engine {
    /// The platform's services: the data a layout switch loads, composers,
    /// the learned words' store.
    pub(crate) host: Box<dyn Host>,
    /// What the platform is to do, in order, since it last asked
    /// ([`Engine::take_actions`]).
    pub(crate) out: Vec<Action>,
    /// The time, in milliseconds on the platform's clock, of the event being
    /// handled: the engine reads no clock of its own.
    pub(crate) now: u64,
    /// The session's switches.
    pub(crate) config: Config,
    /// The platform has an input method to commit text through
    /// (input-method-v2, `InputConnection`); without one, text is typed key
    /// by key through the keymap.
    pub(crate) im_bound: bool,
    /// The size of the surface being touched, in physical pixels, the strip
    /// included: what taps, glides and popups are measured against.
    pub(crate) surface: (u32, u32),
    /// The keyboard's own state is drawn and published, or none of it is.
    pub(crate) visible: bool,
    /// The languages typed besides the layout's own (`Config::languages`),
    /// with their models and what was learned in each.
    pub(crate) others: Vec<Language>,
    /// How likely each language typed is to be the sentence's, the
    /// layout's first: `[1.0]` with none other. Read from the text before
    /// the caret whenever it changes.
    pub(crate) weights: Vec<f32>,

    pub(crate) catalog: LayoutCatalog,

    pub(crate) enabled_layouts: Vec<String>,

    pub(crate) layout: osk_core::layout::LayoutDef,
    /// Layout to restore when the user exits the emoji picker via Globe
    /// or ABC. Set when entering emoji; cleared after restore.
    pub(crate) prev_layout_id: Option<String>,
    /// Which view is being rendered / hit-tested right now.
    ///
    /// `Shift` toggles Base ↔ Shift. `?123` opens Symbol1 and `ABC`
    /// returns to Base. The second symbol page is reached from Symbol1
    /// by its own `=<` key (`⚙` in a few layouts) — the standard mobile
    /// arrangement — and `?123` on Symbol2 goes *back* to Symbol1. A
    /// visible key beats a hidden long press on a kiosk used by people
    /// who have never seen it before.
    ///
    /// The daemon does not special-case any of this: `KeyAction::
    /// SwitchView(v)` switches to whatever the layout names. The
    /// navigation graph is enforced by
    /// `osk_core::layout::loader::tests::every_declared_view_is_reachable_and_escapable`.
    pub(crate) current_view: ViewId,

    pub(crate) gesture: GestureEngine,
    /// Suppressed words for the candidate sources that do NOT go through
    /// `predict_dict` (`--filter-offensive`). `None` when the flag is
    /// off, which is the default.
    ///
    /// Cached WITH the language it was built for, and rebuilt lazily when
    /// that changes, rather than refreshed alongside `predict_dict`.
    /// There are three layout-switch sites that reassign the dictionary;
    /// a fourth thing to remember at each of them is a thing that will be
    /// forgotten at one of them, and the symptom — the filter quietly
    /// using the previous language's list — is invisible.
    pub(crate) offensive: Option<(String, osk_core::offensive::OffensiveWords)>,
    /// True between Activate and Deactivate events — cage tells us the
    /// focused surface's client has a text-input-v3 object and wants
    /// input. When false, `commit_string` would be dropped, so we fall
    /// back to virtual-keyboard keystroke synthesis for text output.
    pub(crate) im_active: bool,
    /// Whether the focused client has ever sent surrounding text.
    /// Clients that track it (real text fields) support
    /// `delete_surrounding_text`; ones that don't (terminals — the
    /// shell owns the line buffer) silently ignore it, so a
    /// suggestion commit must avoid asking for a deletion there.
    /// Reset on deactivate: the next focus may be a different client.
    pub(crate) im_has_surrounding_text: bool,
    /// A hardware-keyboard grab is held for the composer
    /// ([`Action::GrabKeyboard`]).
    pub(crate) im_grab: bool,
    /// Active IME composer for the current layout (Pinyin / Hangul /
    /// Kana). `None` for plain Latin layouts. Taps on keys while this
    /// is Some go through `feed_key` → `ImeResponse`; preedit and
    /// commits flow via `zwp_input_method_v2::set_preedit_string` /
    /// `commit_string` rather than evdev synthesis.
    pub(crate) ime: Option<Box<dyn Ime + Send>>,
    /// What the platform's keymap types, both ways: how a word committed key
    /// by key is typed, and what a key it sends types. `None` until the
    /// platform says, when US QWERTY is assumed.
    pub(crate) keymap: Option<Keymap>,
    /// Whether the virtual keyboard's Shift is down: set only while a key
    /// that needs it is sent.
    pub(crate) shift_held: bool,
    /// Keys typed, for the exit log line.
    pub(crate) taps_committed: u32,
    /// Combining mark armed by a `KeyOutput::DeadKey`, waiting for the
    /// next character to absorb it. `None` most of the time.
    pub(crate) pending_dead: Option<char>,
    /// Word-in-progress for the prediction strip, read from the text before
    /// the caret ([`Engine::set_before_caret`]).
    pub(crate) current_word: String,
    /// Current top-3 suggestions cached from `predict_dict`. Refreshed
    /// whenever `current_word` changes so the strip's hit-test matches
    /// what's rendered.
    pub(crate) suggestions: Vec<String>,
    /// The next words the composer offered after its last commit, with
    /// nothing composed ([`Ime::offers_next`]): the strip is the composer's
    /// while it shows them.
    pub(crate) ime_offered: Vec<String>,
    /// Learned words for the current language (`--learn-user-words`):
    /// loaded on layout switch, folded into the strip, saved on commit.
    pub(crate) user_words: osk_core::prediction::user_words::UserWords,
    /// Language `user_words` is currently loaded for.
    pub(crate) user_words_lang: String,
    /// Active autocorrect undo: the word as typed, its correction, and
    /// what followed it. Set when a space or punctuation triggers a
    /// replacement; tapping the strip's undo chip reverts it, and the next
    /// character clears it.
    pub(crate) autocorrect_undo: Option<CorrectionUndo>,
    /// What a slide from Backspace deleted, while the strip's undo chip
    /// offers it back ([`Engine::offer_deletion_undo`]); the next key
    /// clears it, as it does the autocorrect undo.
    pub(crate) deletion_undo: Option<String>,
    /// What was copied (`Config::clipboard_history`), the strip's paste
    /// chip and the clipboard panel.
    pub(crate) clipboard: crate::clipboard::Clipboard,
    /// The word a long press on the strip offers to block, while its menu
    /// is open ([`Engine::open_strip_menu`]).
    pub(crate) strip_menu: Option<String>,
    /// The word the last swipe committed, while its runner-up candidates
    /// are still offered in the strip. `Some` changes what a strip
    /// tap means: it REPLACES this word instead of committing a
    /// prediction, which is the whole point — the word is already in the
    /// client by the time the user sees it was wrong.
    pub(crate) swipe_alternates: Option<String>,
    /// Dictionary used by the suggestion strip + swipe matcher: the
    /// language's installed FST (`Host::lexicon`), else an empty one.
    /// Held as a trait-object so the concrete types share one field.
    pub(crate) predict_dict: Option<Arc<dyn Dictionary + Send + Sync>>,
    /// How the language usually writes the lexicon's words, where not in
    /// lower case (`Haus`, `I`): what the strip offers and a glide or a
    /// correction commits, before Shift and caps lock. Loaded with the
    /// dictionary; `None` when the language data has none.
    pub(crate) usual_forms: Option<Arc<osk_core::prediction::UsualForms>>,
    /// Active rescorer for the suggestion strip: the per-language
    /// n-gram tables. Reloaded on every layout switch via
    /// [`models_for`], which is also what keeps `--no-prediction`
    /// from quietly loading one anyway. `Arc` so the prediction worker
    /// can share it without rebuilding.
    pub(crate) predict_rescorer: Arc<dyn Rescorer + Send + Sync>,
    /// Last few committed words (oldest → newest), fed into the
    /// [`SuggestionEngine`] as context so bigram scores kick in. Bounded
    /// to the n-gram model's horizon (2 words).
    pub(crate) context_words: Vec<String>,
    /// The text before the caret, as far as the daemon knows it: what it
    /// typed, or what the client last reported. `current_word`,
    /// `context_words` and `caret` are read from it
    /// ([`osk_core::context::typing_before_caret`]), so typing and a
    /// client's surrounding text can never disagree about the words.
    /// `None` once the daemon has lost track (a caret movement, an
    /// editing command): nothing is predicted until the next whitespace.
    pub(crate) before_caret: Option<String>,
    /// Whether the word in progress was typed here from its first letter:
    /// only such a word is learned or autocorrected, never one read from
    /// the client's text.
    pub(crate) word_typed: bool,
    /// The texts before the caret the daemon itself produced lately, to
    /// tell a client's echo of one of them from a change.
    pub(crate) own_texts: VecDeque<OwnText>,
    /// Bytes trimming has cut from the front of the client's text before
    /// the caret, since `before_caret` last came from the client.
    pub(crate) cut: usize,
    /// Whether `before_caret` starts where the client's text does, as the
    /// client reported it: only then is an empty one the field's start,
    /// where Backspace takes nothing back.
    pub(crate) start_known: bool,
    /// What was typed since the daemon last knew the text's start (it lost
    /// track, or no report came yet), spaces included, at most
    /// `LOST_KEPT` characters: the report that shows it, or its start, says
    /// what came before it ([`prediction::lost_shown`]).
    pub(crate) typed_while_lost: String,
    /// When the last of it was typed, on the engine's clock: the rest of a
    /// report's start is on its way only for an [`ECHO_LAG_MS`] after.
    pub(crate) typed_lost_at: Option<u64>,
    /// The character after the caret, as the client last reported it: a
    /// word that goes on past the caret is none to complete.
    pub(crate) after_caret: Option<char>,
    /// Where the caret is, as read from `before_caret`: next words are
    /// offered only where a word starts.
    pub(crate) caret: osk_core::context::Caret,
    /// The client's surrounding text (before the caret, and the character
    /// after it), applied at the IM-v2 `done` that ends its batch: after
    /// the batch's content type, so a field's sensitivity is known first.
    pub(crate) pending_surrounding: Option<(String, Option<char>)>,
    /// The taps of `current_word`, one per letter: where each landed, for
    /// the corrector. Reset when a word starts.
    pub(crate) current_taps: Vec<Tap>,
    /// The tap being dispatched: where it landed, in keyboard coordinates,
    /// on which view, and the letter of the key it hit. `None` outside a
    /// tap, so a letter typed any other way has no position.
    pub(crate) tap_at: Option<TapAt>,
    /// What space would commit in place of `suggestions_for`, with
    /// autocorrect on: the worker's answer for that word.
    pub(crate) correction: Option<String>,
    /// Recently committed emoji, newest first. LRU capped at 50
    /// and persisted to `recent-emoji.json`; the strip renders the first
    /// [`EMOJI_STRIP_SLOTS`] of them.
    pub(crate) recents: Vec<String>,
    /// Full Unicode 16 emoji search index (CLDR names + keywords).
    /// Queried when the emoji picker is in its `Search` view.
    /// The emoji search (the `emoji` pack); `None` without it.
    pub(crate) emoji: Option<EmojiCatalogue>,
    /// Emoji-search query, `Some` while the picker's `Search` view is
    /// active (letters build this instead of committing). `None`
    /// otherwise. The `🔍 <query>` box + ranked results occupy the top
    /// strip in place of the recents.
    pub(crate) emoji_search: Option<String>,
    /// Ranked result glyphs for the current `emoji_search` query,
    /// recomputed on each edit; tapping one in the strip commits it.
    pub(crate) emoji_hits: Vec<String>,
    /// Long-press variant picker state. Populated on `LongPress` gesture
    /// with the key's `long_press` alternatives; consumed on the next
    /// tap. Displayed in the suggestion strip area while Some.
    pub(crate) variant_popup: Option<Vec<KeyOutput>>,
    /// The finger currently holding Shift down (the two-finger
    /// modifier). The state machine lives in `osk_core::modifier` so it
    /// can be unit-tested — this crate is a binary and its tests cannot
    /// reach in here.
    pub(crate) held_shift: osk_core::modifier::HeldModifier<ViewId>,
    /// Layout ids behind the popup when it is the layout picker
    /// (long-press on the globe key), index-aligned with `variant_popup`.
    /// `None` means the popup is an ordinary variant/accent menu, so the
    /// same rendering and hit-testing serve both and only the tap action
    /// differs.
    pub(crate) layout_popup_ids: Option<Vec<String>>,
    /// Grid cell the open popup belongs to, so it can be drawn floating
    /// above that key. `None` for the layout picker, which is not
    /// anchored to a letter and keeps the full-width strip presentation.
    pub(crate) popup_anchor: Option<(usize, usize)>,
    /// Shift is *locked* (caps lock), set by long-pressing Shift.
    /// Unlike the one-shot latch this survives committing a character
    /// and is cleared only by tapping Shift again.
    pub(crate) shift_locked: bool,
    /// Tail of the text before the caret, for auto-capitalisation.
    ///
    /// Two sources feed it, and the precedence matters: a client that
    /// sends `surrounding_text` REPLACES it (that is the truth), while
    /// one that does not gets the tail built from what we committed.
    /// Without the second, clients that report nothing — which is many
    /// of them for an empty field — would never capitalise after a dot.
    /// Capped, because only the last few characters are ever read.
    pub(crate) caps_tail: String,
    /// The lower-cased word `suggestions` was computed for.
    ///
    /// The strip is deliberately NOT cleared while a new request is in
    /// flight — it keeps the previous word's suggestions so it does not
    /// flicker — which means `suggestions` routinely belongs to a word
    /// the user has already moved on from. Fine for display, but
    /// autocorrect must never act on one: it would replace what was typed
    /// with an unrelated stale entry.
    pub(crate) suggestions_for: String,
    /// The user tapped Shift, overriding what auto-capitalisation wanted
    /// for the CURRENT text context.
    ///
    /// Without this the override does not stick: clients re-send
    /// `surrounding_text` freely, and each would re-run auto-caps against
    /// the same still-empty field and arm Shift again, leaving no way to
    /// start a line in lower case. Cleared as
    /// soon as the context actually changes (a character typed, a new
    /// field focused), because then auto-caps is answering a new question
    /// rather than re-answering the one the user already settled.
    pub(crate) auto_caps_overridden: bool,
    /// The focused field is an email address. Suppresses
    /// auto-capitalisation — an address is lower case — which also keeps
    /// the base view on screen, where the `@` swap lives.
    pub(crate) content_email: bool,
    /// The focused field is a web address. Its text, like an email
    /// address's, is taken as typed: no text rules, and no autocorrect on
    /// punctuation (`www.` is not a word to correct).
    pub(crate) content_url: bool,
    /// The last character before the caret is the space a strip word or a
    /// glide typed after itself, which only the next key may move (the
    /// text rules' `AUTOSPACE`). Every key that changes the text takes it.
    pub(crate) auto_space: bool,
    /// When the space bar typed the last character before the caret, a
    /// space after one a sentence can end with: a second space within
    /// [`crate::text::DOUBLE_SPACE_MS`] makes it the layout's full stop
    /// ([`Config::double_space_full_stop`]). Every key takes it, and
    /// everything else that types or moves the caret.
    pub(crate) space_typed_at: Option<u64>,
    /// The character the last key tapped typed, while nothing else has
    /// been: what a space after it follows, where the text before the
    /// caret is not known (a layout without a model).
    pub(crate) last_typed: Option<char>,
    /// The text rules of the layout's language, then every language's
    /// (`osk_core::text_rules`): what typing a key does to the text before
    /// the caret beyond typing it. Reloaded with the language.
    pub(crate) text_rules: Arc<osk_core::text_rules::Rules>,
    /// The word list of the layout's language, where it is written without
    /// spaces between words (Thai), which its text is cut into words with
    /// ([`osk_core::context::Splitter::with_word_list`]). Reloaded with
    /// the language.
    pub(crate) word_list: Option<Arc<osk_core::context::WordList>>,
    /// The token before the caret up to the end of the word the strip just
    /// typed with no space after it (Thai), while the text before the
    /// caret still starts its last token with it: a word starts there, as
    /// though a space were there ([`osk_core::context::Splitter::typing_after_word`]).
    pub(crate) word_end: Option<String>,
    /// The last key's character was typed as the text rules have it:
    /// auto-capitalisation reads the text before the caret, not the key.
    pub(crate) typed_by_rules: bool,
    /// The focused field is a password / sensitive one, per the
    /// text-input content type.
    ///
    /// Gates prediction, learning and swipe. Without it a typed password
    /// went into `current_word`, was rendered in the suggestion strip for
    /// anyone looking at the panel, joined the n-gram context, and with
    /// `--learn-user-words` was written to the user dictionary on disk.
    pub(crate) content_sensitive: bool,
    /// Layout to go back to when a content-type-driven switch ends —
    /// `Some` only while such a switch is in effect.
    pub(crate) auto_layout_prev: Option<String>,
    /// Keys swapped for `@` on an email field, with what they were.
    /// Recorded so the revert restores exactly the previous key and
    /// cannot turn a layout's own `@` into a comma.
    pub(crate) email_key_cells: Vec<EmailKeyCell>,
    /// Held-key repeat. `Some` while a repeatable key is held.
    pub(crate) repeat: Option<RepeatState>,
    /// A finger on the space bar, which sliding along it moves the caret.
    /// `Some` from its press to its release.
    pub(crate) caret_slide: Option<CaretSlide>,
}

/// Whether the platform's answer to a prediction request may go on the
/// strip now ([`Engine::prediction_gate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// Yes.
    Open,
    /// Not yet: the strip is the undo chip's or the swipe alternates',
    /// and the answer waits.
    Hold,
    /// No: the field turned secret, and requests made for the text before
    /// it are to be forgotten.
    Drop,
}

/// The gesture recognizer `config` asks for: glides unless they are off,
/// and a long press after [`Config::long_press_ms`].
fn gesture_for(config: &Config) -> GestureEngine {
    let mut gesture = GestureEngine::new(!config.no_swipe);
    if let Some(ms) = config.long_press_ms {
        gesture.set_long_press_ms(ms);
    }
    gesture
}

impl Engine {
    /// A session on `layout` (adopted as every layout is: `--tab-key` and
    /// the rest applied), one of `catalog`'s, cycling through
    /// `enabled_layouts`. `recents` are the emoji kept from before,
    /// `keymap` what the platform's keymap types (`None`: US QWERTY), and
    /// `im_bound` whether text can be committed through an input method.
    #[must_use]
    #[allow(clippy::too_many_arguments)] // the session's starting state, each part from elsewhere
    pub fn new(
        config: Config,
        host: Box<dyn Host>,
        catalog: LayoutCatalog,
        enabled_layouts: Vec<String>,
        layout: LayoutDef,
        recents: Vec<String>,
        keymap: Option<Keymap>,
        im_bound: bool,
        now: u64,
    ) -> Self {
        let mut host = host;
        let layout = crate::keys::adopt(layout, &config);
        let ime = host.composer(&layout);
        let lang = layout
            .prediction_lang
            .as_deref()
            .unwrap_or(&layout.id)
            .to_string();
        // Through `models_for`, not `build_dictionary_for`: that is the one
        // place the `--no-prediction` guard, the `--filter-offensive` wrapper
        // and the variety (`--dialect`) are applied, and startup skipping it
        // would have left the FIRST layout unfiltered until the user switched
        // away and back.
        let models = models_for(&mut *host, &lang, layout.dialect.as_deref(), &config);
        let usual_forms = forms_for(&mut *host, &lang, &config);
        let others = if layout.prediction_enabled {
            other_languages(&mut *host, &lang, &config)
        } else {
            Vec::new()
        };
        let text_rules = Arc::new(host.text_rules(&lang));
        let word_list = host.word_list(&lang).map(Arc::new);
        let emoji = if config.no_emoji { None } else { host.emoji() };
        let mut engine = Self {
            host,
            out: Vec::new(),
            now,
            im_bound,
            surface: (0, 0),
            visible: !config.hidden_on_start,
            others,
            weights: vec![1.0],
            catalog,
            enabled_layouts,
            layout,
            prev_layout_id: None,
            current_view: ViewId::Base,
            gesture: gesture_for(&config),
            offensive: None,
            im_active: false,
            im_has_surrounding_text: false,
            im_grab: false,
            ime,
            keymap,
            shift_held: false,
            taps_committed: 0,
            pending_dead: None,
            current_word: String::new(),
            suggestions: Vec::new(),
            ime_offered: Vec::new(),
            user_words: osk_core::prediction::user_words::UserWords::default(),
            user_words_lang: String::new(),
            autocorrect_undo: None,
            deletion_undo: None,
            clipboard: crate::clipboard::Clipboard::default(),
            strip_menu: None,
            swipe_alternates: None,
            predict_dict: models.dict,
            usual_forms,
            predict_rescorer: models.rescorer,
            context_words: Vec::new(),
            before_caret: None,
            word_typed: false,
            own_texts: VecDeque::new(),
            cut: 0,
            start_known: false,
            typed_while_lost: String::new(),
            typed_lost_at: None,
            after_caret: None,
            caret: osk_core::context::Caret::WordStart,
            pending_surrounding: None,
            current_taps: Vec::new(),
            tap_at: None,
            correction: None,
            recents: if config.no_emoji { Vec::new() } else { recents },
            emoji,
            emoji_search: None,
            emoji_hits: Vec::new(),
            variant_popup: None,
            held_shift: osk_core::modifier::HeldModifier::new(),
            layout_popup_ids: None,
            popup_anchor: None,
            shift_locked: false,
            caps_tail: String::new(),
            suggestions_for: String::new(),
            auto_caps_overridden: false,
            content_email: false,
            content_url: false,
            auto_space: false,
            space_typed_at: None,
            last_typed: None,
            text_rules,
            word_list,
            word_end: None,
            typed_by_rules: false,
            content_sensitive: false,
            auto_layout_prev: None,
            email_key_cells: Vec::new(),
            repeat: None,
            caret_slide: None,
            config,
        };
        // No client has said what the text is yet: a field's start.
        engine.assume_field_start();
        // Load any learned words for the starting layout's language.
        engine.reload_user_words();
        engine
    }

    /// Take `event`, at `now` on the platform's clock (milliseconds).
    pub fn handle(&mut self, now: u64, event: Event) {
        self.now = now;
        match event {
            Event::Touch(t) => match t.phase {
                TouchPhase::Down => self.gesture_down(t.id, t.x, t.y, t.time_ms),
                TouchPhase::Motion => self.gesture_motion(t.id, t.x, t.y, t.time_ms),
                TouchPhase::Up => self.gesture_up(t.id, t.time_ms),
                // One touch ended without a gesture (Android's
                // ACTION_CANCEL): its track goes, and a key it held stops
                // repeating. The daemon sends none: `wl_touch.cancel` ends
                // every touch at once ([`Event::TouchCancel`]).
                TouchPhase::Cancel => {
                    self.gesture.feed(t);
                    let _ = self.gesture.take_gestures();
                    self.stop_repeat(t.id);
                    self.drop_caret_slide(t.id);
                }
            },
            Event::TouchCancel => self.touch_cancel(),
            Event::Tap { x, y, time_ms } => {
                self.handle_tap(x, y, time_ms);
            }
            Event::InputScale(scale) => self.gesture.set_coord_scale(scale),
            Event::Surface { width, height } => self.surface = (width, height),
            Event::FieldFocused => self.field_focused(),
            Event::FieldBlurred => self.field_blurred(),
            Event::InputMethodUnavailable => {
                self.im_active = false;
                self.im_has_surrounding_text = false;
            }
            Event::SurroundingText { before, after } => self.surrounding_text(before, after),
            Event::ContentType {
                sensitive,
                numeric,
                kind,
            } => self.content_type(sensitive, numeric, kind),
            Event::Done => {
                // The batch is complete: its content type is applied, so
                // its surrounding text can be read with the field's
                // sensitivity known.
                if let Some((before, after)) = self.pending_surrounding.take() {
                    self.context_from_text(&before, after);
                }
            }
            Event::FieldActivity => self.note_text_input_activity(),
            Event::Timer(timer) => self.timer(timer),
            Event::Predicted(answer) => self.predicted(answer),
            Event::PredictedFast(fast) => self.predicted_fast(fast),
            Event::SetVisible(visible) => self.set_visible(visible),
            Event::SetLayout(id) => self.layout_requested(&id),
            Event::EmojiPicker(open) => self.emoji_picker_requested(open),
            Event::GrabbedKey { text, time_ms } => self.grabbed_key(text, time_ms),
            Event::TypePayload => {
                self.type_payload();
                self.out.push(Action::Exit);
            }
            Event::Copied { text, sensitive } => self.copied(&text, sensitive),
            Event::PinnedClips(pinned) => self.clipboard.set_pinned(pinned),
        }
    }

    /// Keep whatever the learned-word throttle still holds, before the
    /// platform ends the session: hiding the keyboard does it, but a
    /// session stopped with the keyboard up does not hide it first.
    pub fn flush_learned_words(&mut self) {
        self.flush_user_words();
    }

    /// What the platform is to do, in order, since it last asked.
    pub fn take_actions(&mut self) -> Vec<Action> {
        std::mem::take(&mut self.out)
    }

    /// What the platform's keymap types, now that it has given the virtual
    /// keyboard one ([`Action::Keymap`]); `None` when it could not read it
    /// back, and US QWERTY is assumed.
    pub fn set_keymap(&mut self, keymap: Option<Keymap>) {
        self.keymap = keymap;
    }

    // ---- what the platform reads ----------------------------------------

    /// The layout on the keyboard.
    #[must_use]
    pub fn layout(&self) -> &LayoutDef {
        &self.layout
    }

    /// The view of it on screen.
    #[must_use]
    pub fn view(&self) -> ViewId {
        self.current_view
    }

    /// The layout the emoji picker returns to.
    #[must_use]
    pub fn prev_layout_id(&self) -> Option<&str> {
        self.prev_layout_id.as_deref()
    }

    /// What the strip shows: suggestions, an undo chip, swipe alternates,
    /// or a composer's candidates.
    #[must_use]
    pub fn suggestions(&self) -> &[String] {
        &self.suggestions
    }

    /// The long-press popup's entries, while one is open.
    #[must_use]
    pub fn popup(&self) -> Option<&[KeyOutput]> {
        self.variant_popup.as_deref()
    }

    /// The key a popup floats above; `None` for one in the strip (the
    /// layout picker).
    #[must_use]
    pub fn popup_anchor(&self) -> Option<(usize, usize)> {
        self.popup_anchor
    }

    /// The layouts the popup chooses between, when it is the layout
    /// picker.
    #[must_use]
    pub fn popup_layouts(&self) -> Option<&[String]> {
        self.layout_popup_ids.as_deref()
    }

    /// Whether a composer is composing: the strip shows its candidates.
    #[must_use]
    pub fn composing(&self) -> bool {
        self.ime.as_ref().is_some_and(|i| i.is_composing())
    }

    /// Whether the strip is the composer's: its candidates while it
    /// composes, and the next words it offers after a commit while the
    /// strip shows them ([`Ime::offers_next`]). A layout that composes
    /// predicts nothing itself, so this is when a platform draws its strip.
    #[must_use]
    pub fn composer_strip(&self) -> bool {
        self.composing() || (!self.suggestions.is_empty() && self.suggestions == self.ime_offered)
    }

    /// Whether a focused field's keys go to a composer: a physical
    /// keyboard's do too, while the platform holds it
    /// ([`Event::GrabbedKey`]).
    #[must_use]
    pub fn composes(&self) -> bool {
        self.im_active && self.ime.is_some()
    }

    /// Whether the keyboard is shown.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Whether the focused field is a secret one.
    #[must_use]
    pub fn sensitive(&self) -> bool {
        self.content_sensitive
    }

    /// Keys typed so far.
    #[must_use]
    pub fn taps(&self) -> u32 {
        self.taps_committed
    }

    /// Whether a tap types the test payload.
    #[must_use]
    pub fn has_payload(&self) -> bool {
        self.config.payload.is_some()
    }

    /// The models prediction draws on, for a platform that computes the
    /// strip itself ([`Prediction::Platform`]): each language's dictionary
    /// and n-gram rescorer, the layout's language first, in the order of
    /// [`crate::predict::Request::weights`]; none without prediction.
    #[must_use]
    pub fn models(
        &self,
    ) -> Vec<(
        Arc<dyn Dictionary + Send + Sync>,
        Arc<dyn Rescorer + Send + Sync>,
    )> {
        let Some(dict) = &self.predict_dict else {
            return Vec::new();
        };
        std::iter::once((Arc::clone(dict), Arc::clone(&self.predict_rescorer)))
            .chain(
                self.others
                    .iter()
                    .map(|l| (Arc::clone(&l.dict), Arc::clone(&l.rescorer))),
            )
            .collect()
    }

    /// Whether an answer to a prediction request may go on the strip now.
    #[must_use]
    pub fn prediction_gate(&self) -> Gate {
        // A field that turned sensitive while a request was in flight:
        // its answer is for the text before, and not for this field.
        if self.content_sensitive {
            return Gate::Drop;
        }
        // While swipe alternates are on offer the strip belongs to them. A
        // request from before the swipe can still be in flight, and the
        // answer overwrites `suggestions` unconditionally, so without
        // this guard a late worker response would silently replace the
        // alternates with next-word predictions — and a tap would then
        // "replace the committed word" with an unrelated prediction.
        // So is an undo chip's: the request was made for the word it
        // corrected, before the correction.
        if self.swipe_alternates.is_some()
            || self.autocorrect_undo.is_some()
            || self.deletion_undo.is_some()
            || self.clipboard.offer.is_some()
        {
            return Gate::Hold;
        }
        Gate::Open
    }

    // ---- what goes out --------------------------------------------------

    /// Ask the platform to draw what needs it.
    pub(crate) fn redraw(&mut self) {
        self.out.push(Action::Redraw);
    }

    /// Mark the suggestion strip dirty.
    pub(crate) fn note_strip_dirty(&mut self) {
        self.out.push(Action::Damage(Damage::Strip));
    }

    /// Mark the variant popup region dirty.
    pub(crate) fn note_popup_dirty(&mut self) {
        self.out.push(Action::Damage(Damage::Popup));
    }

    /// Promote the next frame's damage to "full repaint".
    pub(crate) fn note_full_repaint(&mut self) {
        self.out.push(Action::Damage(Damage::Full));
    }

    /// Set `timer` to go off once, after `after_ms`.
    pub(crate) fn set_timer(&mut self, timer: Timer, after_ms: u64) {
        self.out.push(Action::SetTimer { timer, after_ms });
    }

    /// Text is committed through an input method, not typed key by key.
    pub(crate) fn typed_by_im(&self) -> bool {
        self.im_active && self.im_bound
    }

    // ---- where the keys are ---------------------------------------------

    /// The keys of the view on screen, laid out on the surface touched.
    pub(crate) fn key_cache(&self) -> KeyboardLayoutCache {
        let mut cache = KeyboardLayoutCache::empty();
        cache.rebuild_with_width(
            &self.layout,
            self.current_view,
            self.surface.0,
            self.surface.1.saturating_sub(SUGGEST_HEIGHT),
        );
        cache
    }

    /// The key under a point in keyboard coordinates (below the strip).
    pub(crate) fn hit_test_active(&self, x: f32, y: f32) -> Option<KeyHit> {
        self.key_cache().hit_test(x, y)
    }

    /// The rect of one key, in keyboard coordinates.
    pub(crate) fn key_rect_active(&self, row: usize, col: usize) -> Option<Rect> {
        self.key_cache()
            .rects()
            .find(|&(r, c, _)| r == row && c == col)
            .map(|(_, _, rect)| rect)
    }

    /// Physical width of the surface touched, for the strip-slot maths.
    pub(crate) fn active_width(&self) -> u32 {
        self.surface.0
    }

    /// Physical height of the surface touched.
    pub(crate) fn active_height(&self) -> u32 {
        self.surface.1
    }

    // ---- the field --------------------------------------------------------

    /// A text field took the focus (input-method-v2 activate).
    fn field_focused(&mut self) {
        self.im_active = true;
        self.out.push(Action::CancelTimer(Timer::DeactivateHide));
        log::info!(target: LOG_TARGET, "osk_daemon: IM-v2 activate (text-input client focused)");
        // A newly focused field starts a sentence. Clients that send
        // `surrounding_text` refine this a moment later; those that do
        // not (an empty field often sends nothing) would otherwise never
        // capitalise at all.
        // A new field is a new sentence, so a Shift override the user set
        // in the PREVIOUS field does not carry over. Cleared explicitly
        // because both fields being empty means the caps context is
        // unchanged, and the change check in `apply_auto_caps` would keep
        // the override alive.
        self.auto_caps_overridden = false;
        // Nor does anything prediction held about it: the new field's own
        // text, if the client sends it, is the context, and until it does
        // the field is taken to start empty.
        self.reset_prediction_state();
        self.apply_auto_caps("");
        // The primary show/hide path: a focused text field pops the
        // keyboard up. `--hidden-on-start` just governs the
        // pre-first-activate state; an activate always shows. set_visible
        // is idempotent.
        self.set_visible(true);
        // physical-keyboard: grab the HW keyboard for the whole session so
        // a plugged-in keyboard can start composition.
        if self.config.grab_for_physical_keyboard {
            self.acquire_grab_for_physical_keyboard();
        }
        // A text copied just before: the strip offers to paste it.
        self.offer_paste();
    }

    /// The field lost the focus (input-method-v2 deactivate).
    fn field_blurred(&mut self) {
        self.im_active = false;
        self.im_has_surrounding_text = false;
        // Drop any held grab — the protocol spec says grabs are bound to
        // an active session.
        if std::mem::take(&mut self.im_grab) {
            self.out.push(Action::GrabKeyboard(false));
        }
        // Field lost focus: drop any half-built IME composition so it
        // can't leak into the next field, then hide. Compute the
        // cancel response first so the `ime` borrow ends before
        // `apply_ime_response` re-borrows `self`.
        if let Some(resp) = self.ime.as_mut().map(|ime| ime.cancel()) {
            self.apply_ime_response(&resp);
        }
        // Clear the AT-SPI privacy gate; the next focused field may be a
        // non-password input where labels should be readable again.
        self.out.push(Action::Sensitive(false));
        // Deliberately NOT resetting the content type here.
        //
        // Moving between fields is a blur then a focus, and the two do not
        // always arrive in that order — so resetting on the blur could undo
        // the state the new field had already set. That is exactly what
        // happened: the `@` swap logged twice and the key still drew as a
        // comma, because a late deactivate reverted it after the email
        // field's content_type had applied it.
        //
        // `content_type` always describes the CURRENTLY focused field and
        // arrives on every enable, so it is authoritative on its own. The
        // worst case is a stale `@` on an already hidden panel, corrected
        // the moment anything is focused.
        self.content_sensitive = false;
        // The field's words go with it: next words for it must not be
        // offered in the next one.
        self.reset_prediction_state();
        log::info!(target: LOG_TARGET, "osk_daemon: IM-v2 deactivate");
        // Deferred: an immediately following activate cancels it.
        self.arm_deactivate_hide();
    }

    /// The field's text around the caret, applied at the `done` that ends
    /// its batch.
    fn surrounding_text(&mut self, before: String, after: Option<char>) {
        self.note_text_input_activity();
        // Receiving this at all is the signal that the client tracks
        // surrounding text and can honour a delete_surrounding_text.
        self.im_has_surrounding_text = true;
        // Applied at `done`, after the batch's content type: see
        // `pending_surrounding`, below. Held whatever the field was before
        // the batch, since its content type may still change that; a
        // password field's is dropped at `done`.
        // Same text answers "should the next letter be a capital?" — an
        // empty field, or a sentence that just ended, arms Shift
        // (`--no-auto-capitalize`).
        self.apply_auto_caps(&before);
        self.pending_surrounding = Some((before, after));
    }

    /// The field's content type.
    fn content_type(&mut self, sensitive: bool, numeric: bool, kind: FieldKind) {
        self.note_text_input_activity();
        self.out.push(Action::Sensitive(sensitive));
        if sensitive {
            log::info!(
                target: LOG_TARGET,
                "osk_daemon: IM-v2 content_type sensitive — \
                 AT-SPI label privacy engaged"
            );
        }
        self.apply_content_type(sensitive, numeric, kind);
    }

    /// A text-input state update arrived, meaning the user is interacting
    /// with a field. Re-show if a manual hide put us away.
    ///
    /// This is what lets tapping the field re-show the keyboard after the
    /// dismiss key. There is no activate to key off: a client moving the
    /// caret between two inputs on the same page keeps its text-input
    /// enabled throughout (cog sends no disable/enable pair).
    ///
    /// What it does send is the field's state: `content_type`,
    /// `surrounding_text`, `text_change_cause`. Any of those while the
    /// input method is active means a field is being used, so that is the
    /// signal to come back on.
    fn note_text_input_activity(&mut self) {
        if self.im_active && !self.visible {
            log::info!(target: LOG_TARGET, "osk_daemon: field interaction while hidden — re-showing");
            self.set_visible(true);
        }
    }

    /// Hide shortly after a deactivate rather than immediately.
    ///
    /// Moving between fields is a blur followed by a focus, and clients do
    /// not promise the two arrive in the same dispatch. Hiding on the blur
    /// means the panel drops and comes straight back — a flash at best,
    /// and if the focus event is lost or reordered the keyboard is left
    /// hidden over a focused field with nothing to bring it back but a
    /// second tap on the field. On a kiosk that reads as "the keyboard
    /// vanished".
    ///
    /// So the deactivate sets a timer and an activate cancels it. A real
    /// focus-out still hides, [`DEACTIVATE_HIDE_MS`] later, which is far
    /// below noticing.
    fn arm_deactivate_hide(&mut self) {
        self.set_timer(Timer::DeactivateHide, DEACTIVATE_HIDE_MS);
    }

    // ---- timers -------------------------------------------------------------

    /// A timer the engine set went off.
    fn timer(&mut self, timer: Timer) {
        match timer {
            Timer::AutocorrectUndo => {
                // The undo chip, of a correction or of a deletion, goes.
                let deletion = self.deletion_undo.take().is_some();
                if self.autocorrect_undo.take().is_some() || deletion {
                    log::debug!(target: LOG_TARGET, "osk_daemon: undo chip expired");
                    self.suggestions.clear();
                    // The strip is free again: what comes next.
                    self.refresh_suggestions();
                    self.note_strip_dirty();
                    self.redraw();
                }
            }
            Timer::SwipeAlternates => {
                if self.swipe_alternates.take().is_some() {
                    log::debug!(target: LOG_TARGET, "osk_daemon: swipe alternates expired");
                    self.suggestions.clear();
                    // The strip is free again: what comes next.
                    self.refresh_suggestions();
                    self.note_strip_dirty();
                    self.redraw();
                }
            }
            Timer::Repeat => self.poll_repeat(),
            Timer::LongPress { at } => {
                self.gesture.tick(at);
                self.dispatch_gestures(false);
            }
            Timer::DeactivateHide => {
                if !self.im_active {
                    log::info!(target: LOG_TARGET, "osk_daemon: focus stayed out; hiding");
                    self.set_visible(false);
                }
            }
        }
    }

    // ---- visibility -----------------------------------------------------------

    /// Show or hide the keyboard. Hiding abandons whatever was half-typed,
    /// including an armed dead key and any swipe-alternate offer — the
    /// next show starts clean.
    pub(crate) fn set_visible(&mut self, visible: bool) {
        if self.visible == visible {
            return;
        }
        self.clear_pending_dead();
        self.dismiss_swipe_alternates();
        // Clear any IME preedit rather than abandoning it. An
        // abandoned preedit is left rendered in the focused field with
        // nothing left to commit or clear it — the keyboard is gone. The
        // IM-deactivate path already cancels the composer; this covers the
        // other two mechanisms, DBus Hide()/Toggle() and SIGUSR1.
        if !visible {
            self.clear_ime_preedit();
            // The keyboard going away is the end of a session at a kiosk,
            // and the learned-word writes are throttled — so this is where
            // the tail gets persisted. No-op when learning is off, which is
            // the default.
            self.flush_user_words();
            // And nothing offered in this session may show in the next one:
            // not on the strip, not over AT-SPI; nor may its words be the
            // next one's context. The word in progress stays, for the same
            // field shown again.
            self.clear_offers();
            self.keep_only_word();
        }
        // A visibility flip invalidates any held key — never let a repeat
        // timer fire into a hidden or freshly-shown surface.
        self.cancel_repeat();
        log::info!(target: LOG_TARGET, "osk_daemon: visibility {} → {}", self.visible, visible);
        self.visible = visible;
        self.out.push(Action::Visible(visible));
    }

    // ---- requests from outside --------------------------------------------

    /// Switch to the named layout, subject to the same rule as every other
    /// way of changing layout: it must be in `--enabled-layouts`. The globe
    /// key cycles that set, the layout picker lists that set, and a
    /// persisted layout outside it is ignored at startup; accepting
    /// anything in the catalog here made `DBus` the one path with a different
    /// policy, so a deployer who deliberately excluded a layout could still
    /// be switched onto it.
    fn layout_requested(&mut self, id: &str) {
        if !self.enabled_layouts.iter().any(|e| e == id) {
            log::warn!(
                target: LOG_TARGET,
                "osk_daemon: DBus SetLayout {id:?} is not in --enabled-layouts {:?}; ignoring",
                self.enabled_layouts
            );
        } else if let Some(def) = self.catalog.get(id).cloned() {
            log::info!(target: LOG_TARGET, "osk_daemon: DBus SetLayout → {id}");
            self.switch_layout_to(def);
        } else {
            log::warn!(target: LOG_TARGET, "osk_daemon: DBus SetLayout: unknown layout {id:?}");
        }
    }

    /// Open the emoji layout (remembering where to return) or close it
    /// back to the previous layout.
    fn emoji_picker_requested(&mut self, open: bool) {
        let target = if open {
            self.prev_layout_id = Some(self.layout.id.clone());
            "emoji".to_string()
        } else {
            self.prev_layout_id
                .take()
                .or_else(|| self.enabled_layouts.first().cloned())
                .unwrap_or_else(|| "us".to_string())
        };
        if let Some(def) = self.catalog.get(&target).cloned() {
            log::info!(target: LOG_TARGET, "osk_daemon: DBus SetEmojiPicker({open}) → {target}");
            self.switch_layout_to(def);
        } else {
            log::warn!(target: LOG_TARGET, "osk_daemon: SetEmojiPicker: layout {target:?} unavailable");
        }
    }

    /// Every touch ended at once (`wl_touch.cancel`): no gesture of them
    /// resolves.
    fn touch_cancel(&mut self) {
        // Without telling the gesture engine, an in-progress swipe's
        // `SwipePath` and `Track` state stays alive; the next Down would
        // interleave with stale state and could emit a phantom `Swipe` on
        // the following Up.
        self.gesture.cancel_all();
        // Drop any variant popup the cancellation implies — same rationale
        // as a focus-out.
        self.variant_popup = None;
        // A key held by a cancelled touch stops repeating, as one released
        // does: no up follows a cancellation, so a held Backspace would
        // otherwise go on deleting until the next touch. A slide ends too,
        // what a slide from Backspace deleted offered back on the strip.
        self.cancel_repeat();
        if let Some(slide) = self.caret_slide.take() {
            self.end_slide(&slide);
        }
    }

    /// A physical keyboard's key, while the platform holds it for the
    /// composer: decoded through the layout's keymap and fed to the
    /// composer, so a plugged-in keyboard drives composition.
    fn grabbed_key(&mut self, text: String, time_ms: u64) {
        if !self.composes() || text.is_empty() {
            return;
        }
        let ev = KeyEvent {
            text,
            shift: false,
            time_ms,
        };
        if let Some(resp) = self.ime.as_mut().map(|ime| ime.feed_key(&ev)) {
            self.apply_ime_response(&resp);
            self.redraw();
        }
    }

    // ---- the strip from the platform's predictor ---------------------------

    /// The full answer to the latest request.
    pub(crate) fn predicted(&mut self, answer: Answer) {
        self.suggestions = answer.suggestions.into_iter().map(|s| s.word).collect();
        self.suggestions_for = self.word_key(&self.current_word);
        self.correction = answer.correction;
        self.settle_strip();
        // Only the strip region changed.
        self.note_strip_dirty();
    }

    /// The fast answer, the full one being late.
    fn predicted_fast(&mut self, fast: Vec<Suggestion>) {
        self.suggestions = fast.into_iter().map(|s| s.word).collect();
        self.suggestions_for = self.word_key(&self.current_word);
        // The fast path corrects nothing.
        self.correction = None;
        self.settle_strip();
        self.note_strip_dirty();
    }

    /// Whether the strip's full answers are computed here, as each request
    /// is made, rather than by the platform.
    pub(crate) fn predicts_inline(&self) -> bool {
        self.config.prediction == Prediction::Inline
    }

    // ---- the emoji picker's strip ---------------------------------------------

    /// The emoji picker's top-strip content. In the `Search` view it is a
    /// `🔍 <query>` box followed by the ranked result glyphs; otherwise
    /// the recents. Render and hit-test (`handle_tap`) both go through
    /// this so their slot geometry stays in lock-step. Empty outside the
    /// emoji layout.
    #[must_use]
    pub fn emoji_strip_items(&self) -> Vec<String> {
        emoji_strip_items_for(
            &self.layout.id,
            self.emoji_search.as_deref(),
            &self.emoji_hits,
            &self.recents,
        )
    }

    /// Recompute `emoji_hits` from the current search query — ranked, and
    /// capped to what fits in the strip beside the query box.
    pub(crate) fn update_emoji_hits(&mut self) {
        self.emoji_hits = match &self.emoji_search {
            Some(q) => self.emoji.as_ref().map_or_else(Vec::new, |e| {
                e.search_ranked(q, EMOJI_STRIP_SLOTS - 1)
                    .into_iter()
                    .map(|e| e.glyph.clone())
                    .collect()
            }),
            None => Vec::new(),
        };
        self.note_strip_dirty();
    }

    /// Mount a strip popup — the accent/variant menu or the layout picker.
    ///
    /// Truncates to [`EMOJI_STRIP_SLOTS`], because the renderer does
    /// (`draw_recents_strip` lays out `min(EMOJI_STRIP_SLOTS)` slots across
    /// the full width) while the hit-test divides by the popup's own
    /// length. Above ten entries those two disagree and taps select the
    /// wrong item — reachable today through the layout picker on a kiosk
    /// with many `--enabled-layouts`. Truncating at the source makes the
    /// two agree by construction rather than by both remembering a cap.
    ///
    /// A silent cap would be worse than the bug, so a dropped entry is
    /// logged.
    pub(crate) fn mount_popup(
        &mut self,
        mut alts: Vec<KeyOutput>,
        mut ids: Option<Vec<String>>,
        anchor: Option<(usize, usize)>,
    ) {
        self.strip_menu = None;
        if alts.len() > EMOJI_STRIP_SLOTS {
            log::warn!(
                target: LOG_TARGET,
                "osk_daemon: popup has {} entries; showing the first {EMOJI_STRIP_SLOTS}",
                alts.len()
            );
            alts.truncate(EMOJI_STRIP_SLOTS);
            if let Some(ids) = ids.as_mut() {
                ids.truncate(EMOJI_STRIP_SLOTS);
            }
        }
        self.variant_popup = Some(alts);
        self.layout_popup_ids = ids;
        self.popup_anchor = anchor;
        self.note_popup_dirty();
    }
}

/// How long after a deactivate the keyboard hides, unless a field takes
/// the focus again. Long enough to absorb the blur/focus pair a
/// field-to-field move produces, short enough that a real focus-out still
/// feels immediate.
pub(crate) const DEACTIVATE_HIDE_MS: u64 = 150;

/// What the emoji picker's top strip shows: the search box plus its
/// ranked hits while a query is live, otherwise the recents.
///
/// Split out of [`Engine::emoji_strip_items`] so the three-way choice can
/// be tested on its own. The `id != "emoji"` guard is load-bearing rather
/// than defensive: this strip and the *suggestion* strip occupy the same
/// pixels and the same tap coordinates, so returning items on a language
/// layout would put emoji under a tap meant for a predicted word.
pub(crate) fn emoji_strip_items_for(
    layout_id: &str,
    search: Option<&str>,
    hits: &[String],
    recents: &[String],
) -> Vec<String> {
    if layout_id != "emoji" {
        return Vec::new();
    }
    match search {
        // The query box occupies slot 0, which is why `update_emoji_hits`
        // ranks only `EMOJI_STRIP_SLOTS - 1` results — one more and the
        // last would be drawn off the end of the strip.
        Some(q) => std::iter::once(format!("\u{1f50d} {q}"))
            .chain(hits.iter().cloned())
            .collect(),
        None => recents.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NullHost;
    use osk_core::gesture::TouchEvent;

    /// A platform with the language data the tests read: the lexicons,
    /// n-gram tables, emoji and offensive-word lists of the packs `make
    /// fetch-lang` installs.
    struct DataHost;

    impl Host for DataHost {
        fn lexicon(&mut self, lang: &str) -> Option<osk_core::prediction::FstDictionary> {
            let bytes = std::fs::read(data(&format!("predict/{lang}.fst"))).ok()?;
            osk_core::prediction::FstDictionary::from_bytes(bytes)
                .ok()
                .map(|d| d.with_lang(lang))
        }
        fn ngrams(&mut self, lang: &str) -> Option<osk_core::prediction::NgramModel> {
            let bytes = std::fs::read(data(&format!("predict/{lang}.ngram.bin"))).ok()?;
            osk_core::prediction::NgramModel::from_bytes(&bytes).ok()
        }
        fn dialects(&mut self, _: &str) -> Option<osk_core::prediction::dialects::Dialects> {
            None
        }
        fn usual_forms(&mut self, _: &str) -> Option<osk_core::prediction::UsualForms> {
            None
        }
        fn text_rules(&mut self, _: &str) -> osk_core::text_rules::Rules {
            osk_core::text_rules::Rules::default()
        }
        fn word_list(&mut self, lang: &str) -> Option<osk_core::context::WordList> {
            osk_core::context::word_list_from(&osk_core::data_paths::checkout_data_dir(), lang)
        }
        fn composer(&mut self, _: &LayoutDef) -> Option<Box<dyn Ime + Send>> {
            None
        }
        fn emoji(&mut self) -> Option<EmojiCatalogue> {
            EmojiCatalogue::load_from(&osk_core::data_paths::checkout_data_dir())
        }
        fn offensive(&mut self, lang: &str) -> Option<osk_core::offensive::OffensiveWords> {
            osk_core::offensive::OffensiveWords::load_from(
                &osk_core::data_paths::checkout_data_dir(),
                lang,
            )
        }
        fn learned_words(
            &mut self,
            _: &str,
        ) -> Option<osk_core::prediction::user_words::UserWords> {
            None
        }
        fn keep_learned_words(
            &mut self,
            _: &str,
            _: &mut osk_core::prediction::user_words::UserWords,
            _: bool,
        ) {
        }
    }

    fn data(rel: &str) -> std::path::PathBuf {
        osk_core::data_paths::checkout_data_dir().join(rel)
    }

    /// A session on `us`, as a platform with an input method and a field
    /// focused would have it: a 1280×304 surface, the strip on top.
    fn session(prediction: Prediction) -> Engine {
        session_with(
            Config {
                auto_capitalize: true,
                prediction,
                ..Config::default()
            },
            Box::new(NullHost),
        )
    }

    /// [`session`], on the packs' language data ([`DataHost`]).
    fn data_session(prediction: Prediction) -> Engine {
        session_with(
            Config {
                auto_capitalize: true,
                prediction,
                ..Config::default()
            },
            Box::new(DataHost),
        )
    }

    fn session_with(config: Config, host: Box<dyn Host>) -> Engine {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        let us = catalog.get("us").expect("us layout").clone();
        let mut engine = Engine::new(
            config,
            host,
            catalog,
            vec!["us".into()],
            us,
            Vec::new(),
            None,
            true,
            0,
        );
        engine.handle(
            0,
            Event::Surface {
                width: 1280,
                height: 304,
            },
        );
        engine.handle(0, Event::FieldFocused);
        engine.take_actions();
        engine
    }

    /// A finger down and up at the centre of the key labelled `label` on
    /// the view on screen.
    fn tap(engine: &mut Engine, label: &str, at: u64) {
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == label)
            .unwrap_or_else(|| panic!("no key {label:?}"));
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        for (phase, t) in [(TouchPhase::Down, at), (TouchPhase::Up, at + 50)] {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x,
                    y,
                    time_ms: t,
                }),
            );
        }
    }

    fn keys(actions: &[Action]) -> Vec<u32> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Key { code, .. } => Some(*code),
                _ => None,
            })
            .collect()
    }

    /// A finger down at the centre of the key labelled `label`, moved to
    /// each of `moves` (px across, px down from there) in turn, 10 ms
    /// apart, and lifted.
    fn drag(engine: &mut Engine, label: &str, moves: &[(f32, f32)], at: u64) {
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == label)
            .unwrap_or_else(|| panic!("no key {label:?}"));
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        let touch = |engine: &mut Engine, phase, (dx, dy): (f32, f32), t| {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x: x + dx,
                    y: y + dy,
                    time_ms: t,
                }),
            );
        };
        touch(engine, TouchPhase::Down, (0.0, 0.0), at);
        let mut t = at;
        for &m in moves {
            t += 10;
            touch(engine, TouchPhase::Motion, m, t);
        }
        touch(engine, TouchPhase::Up, (0.0, 0.0), t + 10);
    }

    /// Sideways along the space bar, by `px`: 30 to start, 12 a character.
    fn slide_moves(px: f32) -> Vec<(f32, f32)> {
        let mut moves = Vec::new();
        let mut at: f32 = 0.0;
        while at.abs() < px.abs() {
            at += 6.0 * px.signum();
            moves.push((at, 0.0));
        }
        moves
    }

    /// A finger slid along the space bar moves the caret, a character for
    /// its first 30 px and one for every 12 after, and types no space.
    #[test]
    fn a_slide_along_the_space_bar_moves_the_caret_and_types_no_space() {
        let mut engine = session(Prediction::Inline);
        engine.take_actions();
        drag(&mut engine, "space", &slide_moves(66.0), 1_000);
        let out = engine.take_actions();
        assert_eq!(keys(&out), [106, 106, 106, 106], "{out:?}");
        assert!(
            !out.iter()
                .any(|a| matches!(a, Action::CommitString(s) if s.contains(' '))),
            "{out:?}"
        );
        assert!(
            !out.iter().any(|a| matches!(a, Action::SwipeTrail(_))),
            "a slide draws no glide: {out:?}"
        );
        drag(&mut engine, "space", &slide_moves(-42.0), 2_000);
        assert_eq!(keys(&engine.take_actions()), [105, 105]);
    }

    /// A press of the space bar that wobbles less than a slide's start is a
    /// press: it types its space and moves no caret.
    #[test]
    fn a_wobble_on_the_space_bar_types_a_space() {
        let mut engine = session(Prediction::Inline);
        engine.take_actions();
        drag(
            &mut engine,
            "space",
            &[(8.0, 2.0), (20.0, -4.0), (-6.0, 0.0)],
            1_000,
        );
        let out = engine.take_actions();
        assert_eq!(keys(&out), [57], "{out:?}");
    }

    /// A session on `layout` with the double-space full stop on, as
    /// [`session_with`] makes one on `us`.
    fn full_stop_session_on(layout: &str) -> Engine {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        let def = catalog.get(layout).expect("layout").clone();
        let config = Config {
            auto_capitalize: true,
            double_space_full_stop: true,
            ..Config::default()
        };
        let mut engine = Engine::new(
            config,
            Box::new(NullHost),
            catalog,
            vec![layout.into()],
            def,
            Vec::new(),
            None,
            true,
            0,
        );
        engine.handle(
            0,
            Event::Surface {
                width: 1280,
                height: 304,
            },
        );
        engine.handle(0, Event::FieldFocused);
        engine.take_actions();
        engine
    }

    /// Two spaces typed quickly after a word: the first becomes a full
    /// stop with the space after it (Backspace takes it back, the client
    /// sending no text), the next letter is a capital, and a third space
    /// is a space.
    #[test]
    fn two_quick_spaces_after_a_word_end_its_sentence() {
        let mut engine = full_stop_session_on("us");
        tap(&mut engine, "H", 1_000);
        tap(&mut engine, "i", 1_200);
        engine.take_actions();
        tap(&mut engine, "space", 1_400);
        assert_eq!(keys(&engine.take_actions()), [57]);
        tap(&mut engine, "space", 1_800);
        let out = engine.take_actions();
        assert_eq!(keys(&out), [14], "{out:?}");
        assert_eq!(commits(&out), ". ", "{out:?}");
        assert_eq!(engine.view(), ViewId::Shift, "a capital next");
        assert_eq!(engine.before_caret.as_deref(), Some("Hi. "));
        tap(&mut engine, "space", 2_000);
        let out = engine.take_actions();
        assert_eq!(keys(&out), [57], "{out:?}");
        assert!(commits(&out).is_empty(), "{out:?}");
    }

    /// A second space later than [`crate::text::DOUBLE_SPACE_MS`] after the
    /// first is a space, as are two after a full stop, and two with the
    /// switch off.
    #[test]
    fn a_slow_space_or_one_after_punctuation_is_a_space() {
        let mut engine = full_stop_session_on("us");
        tap(&mut engine, "H", 1_000);
        tap(&mut engine, "i", 1_200);
        tap(&mut engine, "space", 1_400);
        engine.take_actions();
        tap(
            &mut engine,
            "space",
            1_400 + crate::text::DOUBLE_SPACE_MS + 100,
        );
        let out = engine.take_actions();
        assert_eq!(
            (keys(&out), commits(&out)),
            (vec![57], String::new()),
            "{out:?}"
        );

        let mut engine = full_stop_session_on("us");
        tap(&mut engine, "H", 1_000);
        tap(&mut engine, "i", 1_200);
        tap(&mut engine, ".", 1_400);
        tap(&mut engine, "space", 1_600);
        engine.take_actions();
        tap(&mut engine, "space", 1_800);
        let out = engine.take_actions();
        assert_eq!(
            (keys(&out), commits(&out)),
            (vec![57], String::new()),
            "{out:?}"
        );

        let mut engine = session(Prediction::Inline);
        tap(&mut engine, "H", 1_000);
        tap(&mut engine, "i", 1_200);
        tap(&mut engine, "space", 1_400);
        engine.take_actions();
        tap(&mut engine, "space", 1_800);
        let out = engine.take_actions();
        assert_eq!(
            (keys(&out), commits(&out)),
            (vec![57], String::new()),
            "{out:?}"
        );
    }

    /// A space after the one a strip word typed ends the sentence, however
    /// long after; the caret slid away between two spaces keeps them two.
    #[test]
    fn a_space_after_a_strip_words_ends_its_sentence() {
        let mut engine = full_stop_session_on("us");
        tap(&mut engine, "H", 1_000);
        tap(&mut engine, "i", 1_200);
        tap(&mut engine, "space", 1_400);
        // As though the strip had typed the word and its space.
        engine.space_typed_at = None;
        engine.auto_space = true;
        engine.take_actions();
        tap(&mut engine, "space", 9_000);
        assert_eq!(commits(&engine.take_actions()), ". ");

        let mut engine = full_stop_session_on("us");
        tap(&mut engine, "H", 1_000);
        tap(&mut engine, "i", 1_200);
        tap(&mut engine, "space", 1_400);
        drag(&mut engine, "space", &slide_moves(-30.0), 1_500);
        engine.take_actions();
        tap(&mut engine, "space", 1_700);
        assert_eq!(keys(&engine.take_actions()), [57]);
    }

    /// A keyboard with no model, whose text the engine does not follow,
    /// ends a sentence on two spaces after a letter, as the keys typed
    /// them; Hindi's with its danda.
    #[test]
    fn a_keyboard_without_a_model_and_hindis_end_their_sentences() {
        let mut engine = full_stop_session_on("aa");
        tap(&mut engine, "Q", 1_000);
        tap(&mut engine, "a", 1_200);
        tap(&mut engine, "space", 1_400);
        assert!(engine.before_caret.is_none(), "no model follows the text");
        engine.take_actions();
        tap(&mut engine, "space", 1_800);
        assert_eq!(commits(&engine.take_actions()), ". ");

        let mut engine = full_stop_session_on("hi");
        tap(&mut engine, "ब", 1_000);
        tap(&mut engine, "space", 1_200);
        engine.take_actions();
        tap(&mut engine, "space", 1_500);
        assert_eq!(commits(&engine.take_actions()), "\u{964} ");
    }

    /// The full stop a layout ends its sentences with: its script's own,
    /// where its letters' view has it, or `.`.
    #[test]
    fn a_layouts_full_stop_is_its_scripts() {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        for (id, stop) in [
            ("us", Some('.')),
            ("hi", Some('\u{964}')),
            ("ur", Some('\u{6D4}')),
            ("am", Some('\u{1362}')),
            ("bo", Some('\u{F0D}')),
            ("emoji", None),
        ] {
            let def = catalog.get(id).unwrap_or_else(|| panic!("{id}"));
            assert_eq!(crate::text::full_stop(def), stop, "{id}");
        }
    }

    /// A key held as long as `long_press_ms` says opens its long press,
    /// not sooner.
    #[test]
    fn a_long_press_takes_as_long_as_it_is_set_to() {
        let mut engine = session_with(
            Config {
                long_press_ms: Some(650),
                long_press_alternates: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == "e")
            .expect("e");
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        let down = 1_000;
        engine.handle(
            down,
            Event::Touch(TouchEvent {
                id: 0,
                phase: TouchPhase::Down,
                x,
                y,
                time_ms: down,
            }),
        );
        let armed: Vec<(u64, u64)> = engine
            .take_actions()
            .into_iter()
            .filter_map(|a| match a {
                Action::SetTimer {
                    timer: Timer::LongPress { at },
                    after_ms,
                } => Some((at, after_ms)),
                _ => None,
            })
            .collect();
        assert_eq!(armed, [(down + 650, 650)]);
        // The default's time is not enough.
        let early = down + osk_core::gesture::thresholds::LONG_PRESS_MS;
        engine.handle(early, Event::Timer(Timer::LongPress { at: early }));
        assert!(engine.popup().is_none(), "open at the default's 400 ms");
        engine.handle(
            down + 650,
            Event::Timer(Timer::LongPress { at: down + 650 }),
        );
        assert!(engine.popup().is_some(), "not open at 650 ms");
    }

    /// The client's report of the text before the caret, taken.
    fn report(engine: &mut Engine, before: &str, at: u64) {
        engine.handle(
            at,
            Event::SurroundingText {
                before: before.to_string(),
                after: None,
            },
        );
        engine.handle(at, Event::Done);
        engine.take_actions();
    }

    fn deleted(actions: &[Action]) -> Vec<String> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::DeleteBefore(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    /// A finger slid left from Backspace deletes the word before the caret
    /// once it has gone 30 px, and one more for every 24 px after; lifted,
    /// the strip offers them back, and a tap on it types them back.
    #[test]
    fn a_slide_from_backspace_deletes_words_the_strip_offers_back() {
        let mut engine = session(Prediction::Inline);
        report(&mut engine, "Hi you all ", 1_000);
        drag(&mut engine, "⌫", &slide_moves(-54.0), 2_000);
        let out = engine.take_actions();
        assert_eq!(deleted(&out), ["all ", "you "], "{out:?}");
        assert!(keys(&out).is_empty(), "no Backspace pressed: {out:?}");
        assert_eq!(engine.before_caret.as_deref(), Some("Hi "));
        assert_eq!(engine.suggestions, ["\u{21a9} you all"]);
        // The chip, the strip's one entry, in its first slot.
        engine.handle(
            3_000,
            Event::Tap {
                x: 10.0,
                y: 20.0,
                time_ms: 3_000,
            },
        );
        let out = engine.take_actions();
        assert_eq!(commits(&out), "you all ", "{out:?}");
        assert_eq!(engine.before_caret.as_deref(), Some("Hi you all "));
        assert!(
            engine.suggestions.is_empty(),
            "the chip went: {:?}",
            engine.suggestions
        );
    }

    /// Sliding back right puts the last word deleted back; the strip offers
    /// what stayed deleted, until a key is typed.
    #[test]
    fn sliding_back_from_backspace_puts_words_back() {
        let mut engine = session(Prediction::Inline);
        report(&mut engine, "Hi you all ", 1_000);
        let mut moves = slide_moves(-54.0);
        moves.push((-30.0, 0.0));
        drag(&mut engine, "⌫", &moves, 2_000);
        let out = engine.take_actions();
        assert_eq!(deleted(&out), ["all ", "you "], "{out:?}");
        assert_eq!(commits(&out), "you ", "{out:?}");
        assert_eq!(engine.before_caret.as_deref(), Some("Hi you "));
        assert_eq!(engine.suggestions, ["\u{21a9} all"]);
        tap(&mut engine, "a", 3_000);
        assert!(engine.deletion_undo.is_none(), "a key takes the offer");
        assert!(!engine.shows_undo_chip());
    }

    /// Where the engine does not know the text before the caret (a layout
    /// without a model follows none), or the switch is off, Backspace does
    /// not slide.
    #[test]
    fn backspace_slides_only_over_text_known_and_with_the_switch_on() {
        let mut engine = full_stop_session_on("aa");
        tap(&mut engine, "Q", 1_000);
        tap(&mut engine, "a", 1_200);
        engine.take_actions();
        drag(&mut engine, "⌫", &slide_moves(-54.0), 2_000);
        let out = engine.take_actions();
        assert!(deleted(&out).is_empty(), "{out:?}");

        let mut engine = session_with(
            Config {
                no_delete_slide: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        report(&mut engine, "Hi you all ", 1_000);
        drag(&mut engine, "⌫", &slide_moves(-54.0), 2_000);
        let out = engine.take_actions();
        assert!(deleted(&out).is_empty(), "{out:?}");
        assert!(engine.deletion_undo.is_none());
    }

    /// Thai, written without spaces between its words: a slide from
    /// Backspace deletes the last word its word list finds, not the run.
    #[test]
    fn a_slide_from_backspace_deletes_a_thai_word() {
        let mut engine = data_session_on("th");
        report(&mut engine, "สวัสดีครับ", 1_000);
        drag(&mut engine, "⌫", &slide_moves(-30.0), 2_000);
        let out = engine.take_actions();
        assert_eq!(deleted(&out), ["ครับ"], "{out:?}");
        assert_eq!(engine.before_caret.as_deref(), Some("สวัสดี"));
    }

    /// [`session`] keeping what is copied.
    fn clipboard_session() -> Engine {
        session_with(
            Config {
                clipboard_history: true,
                ..Config::default()
            },
            Box::new(NullHost),
        )
    }

    /// A finger held on the key labelled `label` until its long press.
    fn hold(engine: &mut Engine, label: &str, down: u64) {
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == label)
            .unwrap_or_else(|| panic!("no key {label:?}"));
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        let touch = |phase, t| {
            Event::Touch(TouchEvent {
                id: 0,
                phase,
                x,
                y,
                time_ms: t,
            })
        };
        engine.handle(down, touch(TouchPhase::Down, down));
        let at = engine
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                Action::SetTimer {
                    timer: Timer::LongPress { at },
                    ..
                } => Some(at),
                _ => None,
            })
            .unwrap_or_else(|| panic!("holding {label:?} arms no long press"));
        engine.handle(at, Event::Timer(Timer::LongPress { at }));
        engine.handle(at + 50, touch(TouchPhase::Up, at + 50));
    }

    /// The labels of the keys on screen, row by row.
    fn key_labels(engine: &Engine) -> Vec<Vec<String>> {
        engine
            .layout()
            .view(engine.view())
            .expect("view")
            .rows
            .iter()
            .map(|r| r.keys.iter().map(|k| k.label.clone()).collect())
            .collect()
    }

    fn copy(engine: &mut Engine, text: &str, sensitive: bool, at: u64) {
        engine.handle(
            at,
            Event::Copied {
                text: text.to_string(),
                sensitive,
            },
        );
    }

    /// A text copied while a field is focused: the strip offers to paste
    /// it, and a tap on the chip does; nothing without the setting.
    #[test]
    fn a_text_copied_is_offered_on_the_strip_and_a_tap_pastes_it() {
        let mut engine = clipboard_session();
        copy(&mut engine, "see you\nat noon", false, 1_000);
        assert_eq!(engine.suggestions, ["\u{1F4CB} see you at noon"]);
        engine.take_actions();
        engine.handle(
            2_000,
            Event::Tap {
                x: 10.0,
                y: 20.0,
                time_ms: 2_000,
            },
        );
        let out = engine.take_actions();
        assert_eq!(commits(&out), "see you\nat noon", "{out:?}");
        assert_eq!(engine.suggestions, Vec::<String>::new());

        let mut engine = session(Prediction::Inline);
        copy(&mut engine, "see you", false, 1_000);
        assert!(engine.suggestions.is_empty(), "{:?}", engine.suggestions);
    }

    /// The chip goes with the next key; a sensitive text is offered
    /// masked; one copied with no field focused is offered when one is,
    /// within three minutes, in each field focused until it is pasted.
    #[test]
    fn the_paste_chip_goes_with_a_key_and_waits_for_a_field() {
        let mut engine = clipboard_session();
        copy(&mut engine, "one", false, 1_000);
        tap(&mut engine, "a", 2_000);
        assert!(engine.clipboard.offer.is_none());
        assert!(!engine.shows_paste_chip());
        // Nor is one offered in the middle of a word.
        copy(&mut engine, "four", false, 2_500);
        assert!(engine.clipboard.offer.is_none());

        let mut engine = clipboard_session();
        copy(&mut engine, "hunter2", true, 3_000);
        assert_eq!(
            engine.suggestions,
            ["\u{1F4CB} \u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}"]
        );

        let mut engine = clipboard_session();
        engine.handle(1_000, Event::FieldBlurred);
        copy(&mut engine, "two", false, 1_000);
        assert!(engine.clipboard.offer.is_none(), "no field: not yet");
        engine.handle(61_000, Event::FieldFocused);
        assert_eq!(engine.clipboard.offer.as_deref(), Some("two"));
        // Another field: offered there too (a copy may land before the
        // field it is for has the focus).
        engine.handle(62_000, Event::FieldFocused);
        assert_eq!(engine.clipboard.offer.as_deref(), Some("two"));
        engine.handle(
            62_500,
            Event::Tap {
                x: 10.0,
                y: 20.0,
                time_ms: 62_500,
            },
        );
        engine.handle(63_000, Event::FieldFocused);
        assert!(
            engine.clipboard.offer.is_none(),
            "pasted, not offered again"
        );

        let mut engine = clipboard_session();
        engine.handle(1_000, Event::FieldBlurred);
        copy(&mut engine, "three", false, 1_000);
        engine.handle(1_000 + 181_000, Event::FieldFocused);
        assert!(engine.clipboard.offer.is_none(), "too old");
    }

    /// A long press on the emoji key opens the clipboard panel: the clips,
    /// the latest first, two to a row, as many rows as the letters', and
    /// ABC and Clear; a tap on a clip pastes it and the letters come back.
    #[test]
    fn the_clipboard_panel_lists_the_clips_and_pastes_one() {
        let mut engine = clipboard_session();
        copy(&mut engine, "one", false, 1_000);
        copy(&mut engine, "two", false, 1_100);
        copy(&mut engine, "secret", true, 1_200);
        let rows = key_labels(&engine).len();
        hold(&mut engine, "\u{263A}", 2_000);
        assert_eq!(engine.layout().id, "clipboard");
        let labels = key_labels(&engine);
        assert_eq!(labels.len(), rows, "the keyboard keeps its height");
        assert_eq!(labels[0], ["two", "one"]);
        assert_eq!(labels[rows - 1], ["ABC", "Clear"]);
        engine.take_actions();
        tap(&mut engine, "one", 3_000);
        let out = engine.take_actions();
        assert_eq!(commits(&out), "one", "{out:?}");
        assert_eq!(engine.layout().id, "us");
        assert!(
            !out.iter()
                .any(|a| matches!(a, Action::SaveLayout(id) if id == "clipboard")),
            "the panel is not a layout to start on"
        );
    }

    /// A long press on a clip pins it, first in the panel from then on, and
    /// the platform keeps the pins; Clear forgets the rest; the pins the
    /// platform kept come back.
    #[test]
    fn a_long_press_pins_a_clip_and_clear_keeps_the_pinned() {
        let mut engine = clipboard_session();
        copy(&mut engine, "one", false, 1_000);
        copy(&mut engine, "two", false, 1_100);
        hold(&mut engine, "\u{263A}", 2_000);
        engine.take_actions();
        hold(&mut engine, "one", 3_000);
        let out = engine.take_actions();
        assert!(
            out.iter().any(
                |a| matches!(a, Action::SavePinnedClips(p) if p.as_slice() == ["one".to_string()])
            ),
            "{out:?}"
        );
        assert_eq!(key_labels(&engine)[0], ["\u{1F4CC} one", "two"]);
        tap(&mut engine, "Clear", 4_000);
        assert_eq!(key_labels(&engine)[0], ["\u{1F4CC} one"]);
        tap(&mut engine, "ABC", 5_000);
        assert_eq!(engine.layout().id, "us");

        let mut engine = clipboard_session();
        engine.handle(1_000, Event::PinnedClips(vec!["kept".into()]));
        hold(&mut engine, "\u{263A}", 2_000);
        assert_eq!(key_labels(&engine)[0], ["\u{1F4CC} kept"]);
    }

    /// Without the setting the emoji key's long press opens no panel.
    #[test]
    fn without_the_setting_there_is_no_clipboard_panel() {
        let mut engine = session(Prediction::Inline);
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == "\u{263A}")
            .expect("the emoji key");
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        engine.handle(
            1_000,
            Event::Touch(TouchEvent {
                id: 0,
                phase: TouchPhase::Down,
                x,
                y,
                time_ms: 1_000,
            }),
        );
        assert!(
            !engine.take_actions().iter().any(|a| matches!(
                a,
                Action::SetTimer {
                    timer: Timer::LongPress { .. },
                    ..
                }
            )),
            "no long press armed"
        );
    }

    /// A session on the packs' data with `config`'s switches, Shift not
    /// armed by itself.
    fn data_session_with(config: Config) -> Engine {
        session_with(
            Config {
                prediction: Prediction::Inline,
                ..config
            },
            Box::new(DataHost),
        )
    }

    /// The word being typed names an emoji: it is on the strip's last
    /// slot, and a tap there types it in place of the word; not for a
    /// prefix of a name, nor a word as common as `the`.
    #[test]
    fn a_word_naming_an_emoji_puts_it_on_the_strip() {
        let mut engine = data_session_with(Config {
            emoji_on_strip: true,
            ..Config::default()
        });
        for (i, c) in ["p", "i", "z", "z", "a"].iter().enumerate() {
            tap(&mut engine, c, 1_000 + 200 * i as u64);
        }
        assert_eq!(
            engine.suggestions.last().map(String::as_str),
            Some("\u{1F355}"),
            "{:?}",
            engine.suggestions
        );
        engine.take_actions();
        let slot = engine.suggestions.len() - 1;
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 * (slot as f32 + 0.5) / 3.0;
        engine.handle(
            3_000,
            Event::Tap {
                x,
                y: 20.0,
                time_ms: 3_000,
            },
        );
        let out = engine.take_actions();
        assert!(commits(&out).contains('\u{1F355}'), "{out:?}");

        for word in [["p", "i", "z"], ["t", "h", "e"]] {
            let mut engine = data_session_with(Config {
                emoji_on_strip: true,
                ..Config::default()
            });
            for (i, c) in word.iter().enumerate() {
                tap(&mut engine, c, 1_000 + 200 * i as u64);
            }
            assert!(
                !engine
                    .suggestions
                    .iter()
                    .any(|s| !s.chars().any(char::is_alphanumeric)),
                "{word:?}: {:?}",
                engine.suggestions
            );
        }
    }

    /// A long press on a word on the strip opens a menu of one entry, which
    /// blocks the word: off the strip, and never offered again.
    #[test]
    fn a_long_press_on_the_strip_blocks_a_word() {
        let mut engine = data_session_with(Config {
            learn_user_words: true,
            ..Config::default()
        });
        for (i, c) in ["h", "e", "l"].iter().enumerate() {
            tap(&mut engine, c, 1_000 + 200 * i as u64);
        }
        let word = engine
            .suggestions
            .first()
            .cloned()
            .expect("a word on the strip");
        engine.take_actions();
        let down = 2_000;
        engine.handle(
            down,
            Event::Touch(TouchEvent {
                id: 0,
                phase: TouchPhase::Down,
                x: 10.0,
                y: 20.0,
                time_ms: down,
            }),
        );
        let at = engine
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                Action::SetTimer {
                    timer: Timer::LongPress { at },
                    ..
                } => Some(at),
                _ => None,
            })
            .expect("a word on the strip arms the long press");
        engine.handle(at, Event::Timer(Timer::LongPress { at }));
        assert_eq!(engine.strip_menu.as_deref(), Some(word.as_str()));
        engine.handle(
            at + 50,
            Event::Touch(TouchEvent {
                id: 0,
                phase: TouchPhase::Up,
                x: 10.0,
                y: 20.0,
                time_ms: at + 50,
            }),
        );
        engine.handle(
            at + 500,
            Event::Tap {
                x: 640.0,
                y: 20.0,
                time_ms: at + 500,
            },
        );
        assert!(engine.is_blocked(&engine.word_key(&word)));
        assert!(
            !engine.suggestions.contains(&word),
            "{:?}",
            engine.suggestions
        );
        tap(&mut engine, "⌫", at + 1_000);
        tap(&mut engine, "l", at + 1_200);
        assert!(
            !engine.suggestions.contains(&word),
            "{:?}",
            engine.suggestions
        );
    }

    /// A number row: the digits atop the letters, a tap typing one; not on
    /// the clipboard panel, which keeps its rows.
    #[test]
    fn a_number_row_tops_the_letters_and_types_its_digits() {
        let mut engine = session_with(
            Config {
                number_row: true,
                clipboard_history: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        let rows = key_labels(&engine);
        assert_eq!(rows[0], ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]);
        engine.take_actions();
        tap(&mut engine, "7", 1_000);
        assert_eq!(commits(&engine.take_actions()), "7");
        hold(&mut engine, "\u{263A}", 2_000);
        let panel = key_labels(&engine);
        assert_eq!(panel.len(), rows.len(), "the panel as tall as the keys");
        assert!(!panel[0].contains(&"1".to_string()), "{panel:?}");
    }

    /// Split keys: a gap in each row's middle, the keys either side as
    /// they were, a tap on one typing it.
    #[test]
    fn split_keys_leave_a_gap_and_keep_typing() {
        let mut engine = session_with(
            Config {
                split_keys: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        let rows = key_labels(&engine);
        assert!(rows.iter().all(|r| r.contains(&String::new())), "{rows:?}");
        assert_eq!(rows[0][..6], ["q", "w", "e", "r", "t", ""]);
        engine.take_actions();
        tap(&mut engine, "y", 1_000);
        assert_eq!(keys(&engine.take_actions()), [21]);
    }

    /// What a sequence of actions presses: each modifier mask set (`m4`)
    /// and each key (`k44`), in order.
    fn presses(actions: &[Action]) -> Vec<String> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Modifiers(m) => Some(format!("m{m}")),
                Action::Key { code, .. } => Some(format!("k{code}")),
                _ => None,
            })
            .collect()
    }

    /// The editing panel, by a long press on the emoji key: its rows as
    /// many as the letters', undo pressed as Ctrl+Z and redo as
    /// Ctrl+Shift+Z, the arrows with Shift while Select is on (Select lit),
    /// and ABC back to the letters.
    #[test]
    fn the_editing_panel_presses_the_fields_own_chords() {
        let mut engine = session_with(
            Config {
                editing_panel: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        let rows = key_labels(&engine).len();
        hold(&mut engine, "\u{263A}", 1_000);
        assert_eq!(engine.layout().id, "editing");
        let labels = key_labels(&engine);
        assert_eq!(labels.len(), rows);
        assert_eq!(labels[0], ["Select all", "Copy", "Cut", "Paste"]);
        assert_eq!(labels[rows - 1], ["ABC", "\u{232B}"]);
        engine.take_actions();
        tap(&mut engine, "\u{21B6} Undo", 2_000);
        assert_eq!(presses(&engine.take_actions()), ["m4", "k44", "m0"]);
        tap(&mut engine, "\u{21B7} Redo", 2_200);
        assert_eq!(presses(&engine.take_actions()), ["m5", "k44", "m0"]);
        tap(&mut engine, "Paste", 2_400);
        assert_eq!(presses(&engine.take_actions()), ["m4", "k47", "m0"]);
        tap(&mut engine, "Select", 2_600);
        assert_eq!(engine.armed_cells().len(), 1, "Select lit");
        tap(&mut engine, "\u{25C0}", 2_800);
        assert_eq!(presses(&engine.take_actions()), ["m1", "k105", "m0"]);
        tap(&mut engine, "Select", 3_000);
        assert_eq!(engine.armed_cells(), Vec::<(usize, usize)>::new());
        tap(&mut engine, "\u{25B6}", 3_200);
        assert_eq!(presses(&engine.take_actions()), ["k106"]);
        tap(&mut engine, "ABC", 3_400);
        assert_eq!(engine.layout().id, "us");
    }

    /// With the clipboard history too, the emoji key's long press opens the
    /// clipboard panel, whose ✎ goes to the editing panel and whose 📋
    /// comes back; ABC goes to the letters from either.
    #[test]
    fn the_clipboard_and_editing_panels_lead_to_each_other() {
        let mut engine = session_with(
            Config {
                editing_panel: true,
                clipboard_history: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        let rows = key_labels(&engine).len();
        hold(&mut engine, "\u{263A}", 1_000);
        assert_eq!(engine.layout().id, "clipboard");
        assert_eq!(
            key_labels(&engine)[rows - 1],
            ["ABC", "\u{270E} Edit", "Clear"]
        );
        tap(&mut engine, "\u{270E} Edit", 2_000);
        assert_eq!(engine.layout().id, "editing");
        assert_eq!(
            key_labels(&engine)[rows - 1],
            ["ABC", "\u{1F4CB}", "\u{232B}"]
        );
        tap(&mut engine, "\u{1F4CB}", 2_200);
        assert_eq!(engine.layout().id, "clipboard");
        tap(&mut engine, "\u{270E} Edit", 2_400);
        tap(&mut engine, "ABC", 2_600);
        assert_eq!(engine.layout().id, "us");
    }

    /// A finger that leaves the space bar's row upwards is not a slide,
    /// however far it then goes sideways.
    #[test]
    fn a_finger_off_the_space_bars_row_slides_no_caret() {
        let mut engine = session(Prediction::Inline);
        engine.take_actions();
        drag(
            &mut engine,
            "space",
            &[(0.0, -20.0), (0.0, -36.0), (60.0, -36.0)],
            1_000,
        );
        let out = engine.take_actions();
        assert!(
            !keys(&out).iter().any(|c| matches!(c, 105 | 106)),
            "{out:?}"
        );
    }

    /// On a layout with glides and a model, a slide that crosses the whole
    /// bar still types no word: it is never a glide.
    #[test]
    fn a_long_slide_is_no_glide_and_forgets_the_word_typed() {
        let mut engine = data_session(Prediction::Inline);
        tap(&mut engine, "T", 1_000);
        tap(&mut engine, "h", 2_000);
        engine.take_actions();
        assert_eq!(
            engine.suggestions().first().map(String::as_str),
            Some("The")
        );
        drag(&mut engine, "space", &slide_moves(-200.0), 3_000);
        let out = engine.take_actions();
        let lefts = keys(&out).iter().filter(|&&c| c == 105).count();
        assert_eq!(lefts, 15, "{out:?}");
        assert!(
            !out.iter()
                .any(|a| matches!(a, Action::CommitString(_) | Action::DeleteBefore(_))),
            "{out:?}"
        );
        // "Th" is not the word at the caret now: the strip offers nothing
        // for it until the client says what is there.
        assert!(
            engine.suggestions().is_empty(),
            "{:?}",
            engine.suggestions()
        );
    }

    /// With the slide off, a drag along the space bar moves no caret.
    #[test]
    fn with_the_slide_off_the_space_bar_moves_no_caret() {
        let mut engine = session_with(
            Config {
                no_caret_slide: true,
                ..Config::default()
            },
            Box::new(NullHost),
        );
        drag(&mut engine, "space", &slide_moves(80.0), 1_000);
        let out = engine.take_actions();
        assert!(
            !keys(&out).iter().any(|c| matches!(c, 105 | 106)),
            "{out:?}"
        );
    }

    /// A space bar held until it repeats typed spaces: sliding it after
    /// moves no caret.
    #[test]
    fn a_space_bar_that_repeated_slides_no_caret() {
        let mut engine = session(Prediction::Inline);
        engine.take_actions();
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == "space")
            .expect("space");
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        let touch = |engine: &mut Engine, phase, x: f32, t| {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x,
                    y,
                    time_ms: t,
                }),
            );
        };
        touch(&mut engine, TouchPhase::Down, x, 1_000);
        engine.handle(1_500, Event::Timer(Timer::Repeat));
        assert_eq!(keys(&engine.take_actions()), [57]);
        for (i, dx) in [10.0, 20.0, 30.0, 45.0, 60.0].into_iter().enumerate() {
            touch(
                &mut engine,
                TouchPhase::Motion,
                x + dx,
                1_510 + 10 * i as u64,
            );
        }
        touch(&mut engine, TouchPhase::Up, x, 1_600);
        let out = engine.take_actions();
        assert!(
            !keys(&out).iter().any(|c| matches!(c, 105 | 106)),
            "{out:?}"
        );
    }

    /// Every touch cancelled at once (`wl_touch.cancel`) stops a held key's
    /// repeat: no release follows, and a held Backspace went on deleting.
    #[test]
    fn a_cancelled_touch_stops_its_keys_repeat() {
        let mut engine = session(Prediction::Inline);
        tap(&mut engine, "T", 500);
        engine.take_actions();
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| {
                view.rows[r].keys[c].action == Some(osk_core::layout::KeyAction::Backspace)
            })
            .expect("Backspace");
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        engine.handle(
            1_000,
            Event::Touch(TouchEvent {
                id: 0,
                phase: TouchPhase::Down,
                x,
                y,
                time_ms: 1_000,
            }),
        );
        engine.handle(1_500, Event::Timer(Timer::Repeat));
        assert_eq!(keys(&engine.take_actions()), [14]);
        engine.handle(1_510, Event::TouchCancel);
        engine.take_actions();
        engine.handle(1_530, Event::Timer(Timer::Repeat));
        assert_eq!(keys(&engine.take_actions()), Vec::<u32>::new());
    }

    #[test]
    fn a_tap_types_its_key_and_a_capital_first_on_an_empty_field() {
        let mut engine = session(Prediction::Inline);
        // Auto-capitalisation armed Shift for the field's first letter.
        assert_eq!(engine.view(), ViewId::Shift);
        tap(&mut engine, "T", 1_000);
        let out = engine.take_actions();
        assert_eq!(keys(&out), [20], "T is the key US QWERTY calls 20");
        assert!(
            out.iter().any(|a| matches!(a, Action::Modifiers(1))),
            "typed with Shift: {out:?}"
        );
        // A one-shot Shift: the next letter is lower case.
        assert_eq!(engine.view(), ViewId::Base);
        tap(&mut engine, "h", 2_000);
        assert_eq!(keys(&engine.take_actions()), [35]);
    }

    #[test]
    fn a_strip_word_commits_the_rest_of_the_word_typed() {
        let mut engine = data_session(Prediction::Inline);
        tap(&mut engine, "T", 1_000);
        tap(&mut engine, "h", 2_000);
        engine.take_actions();
        // The en pack's words, cased like the letters typed.
        assert_eq!(
            engine.suggestions().first().map(String::as_str),
            Some("The")
        );
        // A tap on the strip's first slot.
        engine.handle(
            3_000,
            Event::Tap {
                x: 10.0,
                y: 10.0,
                time_ms: 3_000,
            },
        );
        let out = engine.take_actions();
        let commits: Vec<&str> = out
            .iter()
            .filter_map(|a| match a {
                Action::CommitString(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        // The client holds "Th" and sent no text to delete it from: only
        // the rest, and the space after a word.
        assert_eq!(commits, ["e "]);
        assert!(matches!(out.last(), Some(Action::Redraw)), "{out:?}");
    }

    /// A session on `layout`, as [`data_session`] is on `us`, with the
    /// keymap its keys' labels say (as the Android keyboard has it; the
    /// daemon reads xkb's).
    fn data_session_on(layout: &str) -> Engine {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        let def = catalog.get(layout).expect("layout").clone();
        let config = Config {
            auto_capitalize: true,
            prediction: Prediction::Inline,
            ..Config::default()
        };
        let mut engine = Engine::new(
            config,
            Box::new(DataHost),
            catalog,
            vec![layout.into()],
            def,
            Vec::new(),
            None,
            true,
            0,
        );
        engine.handle(
            0,
            Event::Surface {
                width: 1280,
                height: 304,
            },
        );
        let mut entries = Vec::new();
        for (id, shift) in [(ViewId::Base, false), (ViewId::Shift, true)] {
            for key in engine
                .layout()
                .view(id)
                .into_iter()
                .flat_map(|v| v.rows.iter().flat_map(|r| &r.keys))
            {
                let mut chars = key.label.chars();
                if let (osk_core::layout::KeyOutput::Keycode { code }, Some(c), None) =
                    (&key.output, chars.next(), chars.next())
                {
                    entries.push(((*code, shift), c));
                }
            }
        }
        engine.set_keymap(Some(crate::keymap::Keymap::from_entries(entries)));
        engine.handle(0, Event::FieldFocused);
        engine.take_actions();
        engine
    }

    /// Thai, written without spaces: the word at the caret is the last of
    /// the run, as its word list cuts it; a strip word is typed with no
    /// space after it, and the next word starts right there.
    #[test]
    fn thai_strip_words_are_typed_with_no_space_and_the_next_starts_after_them() {
        let mut engine = data_session_on("th");
        assert!(engine.word_list.is_some(), "the th pack's word list");
        // Thai has no capitals: its Shift view holds other letters.
        assert_eq!(engine.view(), ViewId::Base);
        let mut at = 1_000;
        for c in ["ต", "\u{0E49}", "อ"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "ต้อ");
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w == "ต้อง")
            .unwrap_or_else(|| panic!("ต้อง not on the strip: {:?}", engine.suggestions()));
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 / 3.0 * (slot as f32 + 0.5);
        engine.handle(
            at,
            Event::Tap {
                x,
                y: 10.0,
                time_ms: at,
            },
        );
        at += 1_000;
        // The rest of the word, and no space.
        assert_eq!(commits(&engine.take_actions()), "ง");
        assert_eq!(engine.caret, osk_core::context::Caret::WordStart);
        assert_eq!(engine.context_words.last().map(String::as_str), Some("ต้อง"));
        assert!(
            !engine.suggestions().is_empty(),
            "no word offered after ต้อง"
        );
        // The next letter starts the next word, though a cut of the run
        // could read it otherwise.
        tap(&mut engine, "ไ", at);
        engine.take_actions();
        assert_eq!(engine.current_word, "ไ");
        assert_eq!(engine.context_words.last().map(String::as_str), Some("ต้อง"));
    }

    /// Tibetan, written without spaces between words: a syllable from the
    /// strip is typed with its tsheg and no space, the next starts right
    /// after it, and a shad typed then takes the tsheg's place.
    #[test]
    fn tibetan_strip_syllables_end_in_a_tsheg_that_a_shad_takes_the_place_of() {
        let mut engine = data_session_on("bo");
        // The test host reads no text rules: Tibetan's, as a platform's does.
        engine.text_rules = Arc::new(osk_core::text_rules::rules_for_lang_from(
            &osk_core::data_paths::checkout_data_dir(),
            Some("bo"),
        ));
        let mut at = 1_000;
        for c in ["བ", "\u{0F7C}"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "བོ");
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w == "བོད་")
            .unwrap_or_else(|| panic!("བོད་ not on the strip: {:?}", engine.suggestions()));
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 / 3.0 * (slot as f32 + 0.5);
        engine.handle(
            at,
            Event::Tap {
                x,
                y: 10.0,
                time_ms: at,
            },
        );
        at += 1_000;
        // The rest of the syllable and its tsheg, and no space.
        assert_eq!(commits(&engine.take_actions()), "ད་");
        assert_eq!(engine.caret, osk_core::context::Caret::WordStart);
        assert_eq!(engine.context_words.last().map(String::as_str), Some("བོད་"));
        assert!(
            !engine.suggestions().is_empty(),
            "no syllable offered after བོད་"
        );
        // The field holds it; a shad typed now takes the tsheg's place.
        engine.handle(
            at,
            Event::SurroundingText {
                before: "བོད་".into(),
                after: None,
            },
        );
        engine.handle(at, Event::Done);
        engine.take_actions();
        tap(&mut engine, "།", at + 1_000);
        let actions = engine.take_actions();
        let deleted: String = actions
            .iter()
            .filter_map(|a| match a {
                Action::DeleteBefore(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(deleted, "་", "{actions:?}");
        assert_eq!(commits(&actions), "།");
    }

    /// Shan, written without spaces between words and cut into syllables
    /// (its pack's word list is them): a syllable from the strip is typed
    /// with no space, and the next is offered right after it.
    #[test]
    fn shan_strip_syllables_are_typed_with_no_space_after_them() {
        let mut engine = data_session_on("shn");
        let mut at = 1_000;
        for c in ["မ", "\u{102D}"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "မိ");
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w == "မိူင်း")
            .unwrap_or_else(|| panic!("မိူင်း not on the strip: {:?}", engine.suggestions()));
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 / 3.0 * (slot as f32 + 0.5);
        engine.handle(
            at,
            Event::Tap {
                x,
                y: 10.0,
                time_ms: at,
            },
        );
        // The rest of the syllable, and no space.
        assert_eq!(commits(&engine.take_actions()), "ူင်း");
        assert_eq!(engine.caret, osk_core::context::Caret::WordStart);
        assert_eq!(engine.context_words.last().map(String::as_str), Some("မိူင်း"));
        assert!(
            !engine.suggestions().is_empty(),
            "no syllable offered after မိူင်း"
        );
    }

    /// Eastern Pwo Karen, cut into syllables as Shan is but with the asat
    /// its initials write before their vowel (လ်ု, its commonest syllable):
    /// after လ and the asat the strip offers လ်ု, typed with no space, and
    /// the next syllable follows it.
    #[test]
    fn eastern_pwo_karen_strip_offers_a_syllable_its_initial_s_asat_begins() {
        if !data("predict/kjp.fst").is_file() {
            return; // the packs are not fetched
        }
        let mut engine = data_session_on("kjp");
        let mut at = 1_000;
        for c in ["လ", "\u{103A}"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "လ်");
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w == "လ်ု")
            .unwrap_or_else(|| panic!("လ်ု not on the strip: {:?}", engine.suggestions()));
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 / 3.0 * (slot as f32 + 0.5);
        engine.handle(
            at,
            Event::Tap {
                x,
                y: 10.0,
                time_ms: at,
            },
        );
        // The rest of the syllable, and no space.
        assert_eq!(commits(&engine.take_actions()), "ု");
        assert_eq!(engine.context_words.last().map(String::as_str), Some("လ်ု"));
        assert!(
            !engine.suggestions().is_empty(),
            "no syllable offered after လ်ု"
        );
    }

    /// Southern Min in Pe̍h-ōe-jī joins a word's syllables with hyphens, and
    /// is cut at them: a syllable from the strip that ends in one is typed
    /// with no space after it, and the next is offered right after it.
    #[test]
    fn southern_min_strip_syllables_before_a_hyphen_glue_the_next_on() {
        let mut engine = data_session_on("nan");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["C", "h", "h", "i", "n"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w.to_lowercase() == "chhin-")
            .unwrap_or_else(|| panic!("chhin- not on the strip: {:?}", engine.suggestions()));
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 / 3.0 * (slot as f32 + 0.5);
        engine.handle(
            at,
            Event::Tap {
                x,
                y: 10.0,
                time_ms: at,
            },
        );
        // The hyphen, and no space.
        assert_eq!(commits(&engine.take_actions()), "-");
        assert_eq!(engine.caret, osk_core::context::Caret::WordStart);
        assert!(
            engine.suggestions().iter().any(|w| w == "chhiūⁿ"),
            "chhiūⁿ not offered after chhin-: {:?}",
            engine.suggestions()
        );
    }

    /// Coptic's jinkim, the grave over a letter that is a syllable of its
    /// own, is typed on a key of its own after the letter (ⲛ̀ⲧⲉ): a mark of
    /// the word, which goes on, and the strip offers the words it starts.
    #[test]
    fn a_coptic_jinkim_typed_on_its_key_stays_in_the_word() {
        let mut engine = data_session_on("cop");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["Ⲛ", "\u{300}", "ⲧ"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "Ⲛ\u{300}ⲧ");
        // Words that go on from the letters and their jinkim (Ⲛ̀ⲧⲟⲧϥ, Ⲛ̀ⲧⲉⲛ).
        assert!(
            engine
                .suggestions()
                .iter()
                .any(|w| w.starts_with("Ⲛ\u{300}ⲧ") && w.chars().count() > 3),
            "nothing on the strip goes on from Ⲛ̀ⲧ: {:?}",
            engine.suggestions()
        );
    }

    /// Lahu writes a syllable's tone after it, a letter of its word (awˬ),
    /// typed on a key of its own: the letters typed, the strip offers the
    /// word with its tone, and the tone's key goes on with the word.
    #[test]
    fn a_lahu_word_is_offered_with_its_tone() {
        let mut engine = data_session_on("lhu");
        let mut at = 1_000;
        for c in ["A", "w"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert!(
            engine
                .suggestions()
                .iter()
                .any(|w| w.to_lowercase() == "awˬ"),
            "awˬ not on the strip: {:?}",
            engine.suggestions()
        );
        tap(&mut engine, "ˬ", at);
        engine.take_actions();
        assert_eq!(engine.current_word, "Awˬ");
    }

    /// Nenets writes its two glottal stops after a word's letters, ʼ and ˮ
    /// (ненэцяˮ), each on a key of its own at the home row's end: the
    /// strip offers the word with its stop, and ˮ, a letter, goes on with
    /// the word.
    #[test]
    fn a_nenets_word_is_offered_with_its_glottal_stop() {
        let mut engine = data_session_on("yrk");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["Н", "е", "н", "э", "ц", "я"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert!(
            engine
                .suggestions()
                .iter()
                .any(|w| w.to_lowercase() == "ненэцяˮ"),
            "ненэцяˮ not on the strip: {:?}",
            engine.suggestions()
        );
        tap(&mut engine, "ˮ", at);
        engine.take_actions();
        assert_eq!(engine.current_word, "Ненэцяˮ");
    }

    /// A letter's key at the home row's end types its capital on the Shift
    /// view, as a field starts: Dungan's Җ.
    #[test]
    fn a_letter_at_the_home_rows_end_is_a_capital_on_shift() {
        let mut engine = data_session_on("dng");
        let mut at = 1_000;
        for c in ["Җ", "ы"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "Җы");
        assert!(
            engine
                .suggestions()
                .iter()
                .any(|w| w.to_lowercase() == "җыгә"),
            "җыгә not on the strip: {:?}",
            engine.suggestions()
        );
    }

    /// Northwestern Ojibwe is typed a syllable a key, its e and o
    /// syllables on the Shift view, which holds no capitals: a field starts
    /// on the letters' view, and the strip offers the word the syllables
    /// start (ᑭᔐᒪᓂᑑ).
    #[test]
    fn an_ojibwe_word_is_offered_from_its_syllables() {
        let mut engine = data_session_on("ojb");
        assert_eq!(engine.view(), ViewId::Base);
        let mut at = 1_000;
        for c in ["ᑭ", "⇧", "ᔐ"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "ᑭᔐ");
        assert!(
            engine.suggestions().iter().any(|w| w == "ᑭᔐᒪᓂᑑ"),
            "ᑭᔐᒪᓂᑑ not on the strip: {:?}",
            engine.suggestions()
        );
    }

    /// A letter a language hardly writes gives its key to one it writes
    /// often: Kabiye's ʊ is typed on q's key, its ɛ at the home row's end.
    #[test]
    fn a_letter_hardly_written_gives_its_key_to_one_written_often() {
        let mut engine = data_session_on("kbp");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["Ɛ", "y", "ʊ"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "Ɛyʊ");
    }

    /// Balkan Romani is typed on Serbian's Latin keys, its š a key of its
    /// own: the strip offers šaj.
    #[test]
    fn a_balkan_romani_word_is_typed_on_serbian_latin_keys() {
        let mut engine = data_session_on("rmn");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["Š", "a"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert!(
            engine
                .suggestions()
                .iter()
                .any(|w| w.to_lowercase() == "šaj"),
            "šaj not on the strip: {:?}",
            engine.suggestions()
        );
    }

    /// Montenegrin, which learns from its Incubator wiki, is typed on
    /// Serbian's Latin keys: the strip offers Podgorica.
    #[test]
    fn a_montenegrin_word_is_offered_on_serbian_latin_keys() {
        let mut engine = data_session_on("cnr");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["P", "o", "d", "g"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert!(
            engine.suggestions().iter().any(|w| w == "Podgorica"),
            "Podgorica not on the strip: {:?}",
            engine.suggestions()
        );
    }

    /// Navajo, whose keyboard's letters are CLDR's, has no model: its keys
    /// type its letters and the strip stays empty. Its glottal stop ʼ is a
    /// key at the home row's end, and á and é, in a quarter and a sixth of
    /// its words, are on q's and x's keys (Yáʼátʼééh: the US keys' Y, t
    /// and h, and those).
    #[test]
    fn a_navajo_word_is_typed_on_its_own_keys_with_no_strip() {
        let mut engine = data_session_on("nv");
        let mut at = 1_000;
        let mut out = Vec::new();
        // A field starts on the Shift view, its first letter a capital.
        for c in ["Y", "á", "ʼ", "á", "t", "ʼ", "é", "é", "h"] {
            tap(&mut engine, c, at);
            at += 1_000;
            out.extend(engine.take_actions());
        }
        assert_eq!(
            keys(&out),
            [21, 20, 35],
            "Y, t and h are US QWERTY's 21, 20 and 35"
        );
        assert_eq!(commits(&out), "áʼáʼéé");
        assert!(
            engine.suggestions().is_empty(),
            "a strip with no model: {:?}",
            engine.suggestions()
        );
    }

    /// Jambi Malay, which learns from its Incubator wiki, has words of its
    /// own beside Indonesian's: a sentence begun Pad is offered its pado
    /// (Indonesian's pada).
    #[test]
    fn a_jambi_malay_word_is_offered_where_indonesian_writes_another() {
        let mut engine = data_session_on("jax");
        let mut at = 1_000;
        // A field starts on the Shift view, its first letter a capital.
        for c in ["P", "a", "d"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert!(
            engine.suggestions().iter().any(|w| w == "Pado"),
            "Pado not on the strip: {:?}",
            engine.suggestions()
        );
    }

    /// Southern Kurdish is typed on Sorani's keys, which have no capitals
    /// (a field starts on the letters' view; ێ is on the Shift view), and
    /// the strip offers its own یەکێگ, where Sorani writes یەکێک.
    #[test]
    fn a_southern_kurdish_word_is_offered_on_sorani_keys() {
        let mut engine = data_session_on("sdh");
        assert_eq!(engine.view(), ViewId::Base);
        let mut at = 1_000;
        for c in ["ی", "ە", "ک", "⇧", "ێ"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        assert_eq!(engine.current_word, "یەکێ");
        assert!(
            engine.suggestions().iter().any(|w| w == "یەکێگ"),
            "یەکێگ not on the strip: {:?}",
            engine.suggestions()
        );
    }

    /// Balti, whose keyboard is Urdu's keys with the letters CLDR lists
    /// for it, has no model: right to left, a field starts on the letters'
    /// view, each letter of بلتی is a key of Urdu's keymap, and the strip
    /// stays empty.
    #[test]
    fn a_balti_word_is_typed_on_urdu_keys_with_no_strip() {
        let mut engine = data_session_on("bft");
        assert!(matches!(
            engine.layout().direction,
            osk_core::layout::Direction::Rtl
        ));
        assert_eq!(engine.view(), ViewId::Base);
        let mut at = 1_000;
        let mut out = Vec::new();
        for c in ["ب", "ل", "ت", "ی"] {
            tap(&mut engine, c, at);
            at += 1_000;
            out.extend(engine.take_actions());
        }
        assert_eq!(keys(&out).len(), 4, "a key of Urdu's keymap each: {out:?}");
        assert!(
            engine.suggestions().is_empty(),
            "a strip with no model: {:?}",
            engine.suggestions()
        );
    }

    /// Ukrainian's ґ is on the long press of г alone (Ґ on Г's). With a
    /// kiosk's defaults, long-press menus off (`--long-press-alternates`),
    /// a layout opens its menus only if it says its letters are on them
    /// (`long_press_letters`), as Ukrainian's does. An empty field starts a sentence, on the
    /// capitals' view: holding Г arms the long press, which offers Ґ.
    #[test]
    fn a_ukrainian_ghe_with_upturn_is_a_long_press_away_on_a_kiosk() {
        let mut engine = data_session_on("uk");
        assert!(!engine.config.long_press_alternates);
        assert_eq!(engine.view(), ViewId::Shift);
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == "Г")
            .expect("Г");
        let x = rect.x() + rect.width() / 2.0;
        #[allow(clippy::cast_precision_loss)]
        let y = rect.y() + rect.height() / 2.0 + SUGGEST_HEIGHT as f32;
        let down = 1_000;
        engine.handle(
            down,
            Event::Touch(TouchEvent {
                id: 0,
                phase: TouchPhase::Down,
                x,
                y,
                time_ms: down,
            }),
        );
        let at = engine
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                Action::SetTimer {
                    timer: Timer::LongPress { at },
                    ..
                } => Some(at),
                _ => None,
            })
            .expect("holding Г arms the long press");
        engine.handle(at, Event::Timer(Timer::LongPress { at }));
        let offered: Vec<&str> = engine
            .popup()
            .unwrap_or_default()
            .iter()
            .filter_map(|o| match o {
                KeyOutput::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(offered, ["Ґ"]);
    }

    /// Chakma's keyboard, Keyman's, types its letters, which are outside
    /// the Basic Multilingual Plane, one key each, and has no model: the
    /// strip stays empty.
    #[test]
    fn a_chakma_word_is_typed_on_its_own_keys_with_no_strip() {
        let mut engine = data_session_on("ccp");
        let mut at = 1_000;
        let mut out = Vec::new();
        for c in ["𑄌", "𑄋", "𑄴", "𑄟", "𑄳", "𑄦"] {
            tap(&mut engine, c, at);
            at += 1_000;
            out.extend(engine.take_actions());
        }
        assert_eq!(commits(&out), "𑄌𑄋𑄴𑄟𑄳𑄦");
        assert!(
            engine.suggestions().is_empty(),
            "a strip with no model: {:?}",
            engine.suggestions()
        );
    }

    /// The packs' language data, and the composer for a layout that types
    /// through one (a transliteration's, Ge'ez's), as the platforms build
    /// them.
    struct TranslitHost;

    impl Host for TranslitHost {
        fn lexicon(&mut self, lang: &str) -> Option<osk_core::prediction::FstDictionary> {
            DataHost.lexicon(lang)
        }
        fn ngrams(&mut self, lang: &str) -> Option<osk_core::prediction::NgramModel> {
            DataHost.ngrams(lang)
        }
        fn dialects(&mut self, _: &str) -> Option<osk_core::prediction::dialects::Dialects> {
            None
        }
        fn usual_forms(&mut self, _: &str) -> Option<osk_core::prediction::UsualForms> {
            None
        }
        fn text_rules(&mut self, _: &str) -> osk_core::text_rules::Rules {
            osk_core::text_rules::Rules::default()
        }
        fn word_list(&mut self, _: &str) -> Option<osk_core::context::WordList> {
            None
        }
        fn composer(&mut self, layout: &LayoutDef) -> Option<Box<dyn Ime + Send>> {
            if matches!(layout.ime, Some(osk_core::ime::ImeKind::Geez)) {
                // With its language's words, where the layout names a
                // model (Amharic's, Tigrinya's).
                let mut composer = osk_core::ime::GeezComposer::new();
                if let Some(lang) = layout.prediction_lang.as_deref() {
                    if let Some(d) = self.lexicon(lang) {
                        composer = composer.with_lexicon(Box::new(d));
                    }
                    if let Some(n) = self.ngrams(lang) {
                        composer = composer.with_ngrams(Arc::new(n));
                    }
                }
                return Some(Box::new(composer));
            }
            // The layout's language, or its id where no model predicts it
            // (Vai's, Nuosu's), as the platforms find the table.
            let lang = layout
                .prediction_lang
                .clone()
                .unwrap_or_else(|| layout.id.clone());
            let scheme = osk_core::ime::load_translit_from(&data(""), &lang)?;
            let lexicon = self
                .lexicon(&lang)
                .map(|d| Box::new(d) as Box<dyn Dictionary>);
            let composer = osk_core::ime::TranslitComposer::new(Arc::new(scheme), lexicon);
            Some(Box::new(match self.ngrams(&lang) {
                Some(n) => composer.with_ngrams(Arc::new(n)),
                None => composer,
            }))
        }
        fn emoji(&mut self) -> Option<EmojiCatalogue> {
            None
        }
        fn offensive(&mut self, _: &str) -> Option<osk_core::offensive::OffensiveWords> {
            None
        }
        fn learned_words(
            &mut self,
            _: &str,
        ) -> Option<osk_core::prediction::user_words::UserWords> {
            None
        }
        fn keep_learned_words(
            &mut self,
            _: &str,
            _: &mut osk_core::prediction::user_words::UserWords,
            _: bool,
        ) {
        }
    }

    /// Amharic's keys type through the Ge'ez composer, its ejectives and
    /// 5th order the Shift view's capitals: ⇧ T, ⇧ E, n, a and ። give ጤና።
    /// (health). Shift is one-shot here as on any layout: after T the
    /// letters' view is back.
    #[test]
    fn an_amharic_ejective_is_typed_from_the_shift_view() {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        let layout = catalog.get("am").expect("the am pack's layout").clone();
        let mut engine = Engine::new(
            Config::default(),
            Box::new(TranslitHost),
            catalog,
            vec!["am".into()],
            layout,
            Vec::new(),
            None,
            true,
            0,
        );
        engine.handle(
            0,
            Event::Surface {
                width: 1280,
                height: 304,
            },
        );
        engine.handle(0, Event::FieldFocused);
        engine.take_actions();
        let mut at = 1_000;
        for c in ["⇧", "T"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(engine.view(), ViewId::Base, "Shift is one-shot");
        for c in ["⇧", "E", "n", "a", "።"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(commits(&engine.take_actions()), "ጤና።");
    }

    #[test]
    fn a_transliteration_layout_types_the_script_a_word_at_a_time() {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        let layout = catalog.get("hi-abc").expect("the hi pack's hi-abc").clone();
        let mut engine = Engine::new(
            Config::default(),
            Box::new(TranslitHost),
            catalog,
            vec!["hi-abc".into()],
            layout,
            Vec::new(),
            None,
            true,
            0,
        );
        engine.handle(
            0,
            Event::Surface {
                width: 1280,
                height: 304,
            },
        );
        engine.handle(0, Event::FieldFocused);
        engine.take_actions();
        let mut at = 1_000;
        for c in "namaste".chars() {
            tap(&mut engine, &c.to_string(), at);
            at += 1_000;
        }
        // The word so far is the preedit, the strip its readings and the
        // letters as typed.
        let preedits: Vec<String> = engine
            .take_actions()
            .into_iter()
            .filter_map(|a| match a {
                Action::SetPreedit { text, .. } => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(preedits.last().map(String::as_str), Some("नमस्ते"));
        assert_eq!(
            engine.suggestions().first().map(String::as_str),
            Some("नमस्ते")
        );
        assert!(engine.suggestions().iter().any(|s| s == "namaste"));
        tap(&mut engine, "space", at);
        at += 1_000;
        assert_eq!(commits(&engine.take_actions()), "नमस्ते ");
        // A word kept in Latin: the letters as typed, picked from the strip.
        for c in "kya".chars() {
            tap(&mut engine, &c.to_string(), at);
            at += 1_000;
        }
        let slot = engine
            .suggestions()
            .iter()
            .position(|s| s == "kya")
            .expect("the letters as typed");
        engine.take_actions();
        #[allow(clippy::cast_precision_loss)]
        let x = 1280.0 * (slot as f32 + 0.5) / 3.0;
        for (phase, t) in [(TouchPhase::Down, at), (TouchPhase::Up, at + 50)] {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x,
                    y: 10.0,
                    time_ms: t,
                }),
            );
        }
        assert_eq!(commits(&engine.take_actions()), "kya ");
        assert!(!engine.composing());
        // An abbreviation typed letter by letter: its letters' names, as
        // the table names them ([letters]).
        let mut at = at + 1_000;
        type_word(&mut engine, "tv", &mut at);
        assert_eq!(commits(&engine.take_actions()), "टीवी ");
        // The word before chooses among the readings: hai is है alone, and
        // हैं after वे (the language's n-grams).
        type_word(&mut engine, "ve", &mut at);
        engine.take_actions();
        for c in "hai".chars() {
            tap(&mut engine, &c.to_string(), at);
            at += 1_000;
        }
        assert_eq!(engine.suggestions().first().map(String::as_str), Some("हैं"));
    }

    /// The tables read their languages' own letters:
    /// Nimadi's avagraha for a word's last spoken a, and Kurukh's
    /// apostrophe, typed from the symbols' view in the middle of a word.
    #[test]
    fn nimadi_and_kurukh_typed_in_latin_letters() {
        let mut engine = translit_session_on("noe-abc");
        let mut at = 1_000;
        type_word(&mut engine, "karna", &mut at);
        assert_eq!(commits(&engine.take_actions()), "करनऽ ");

        let mut engine = translit_session_on("kru-abc");
        let mut at = 1_000;
        for c in ["r", "a", "?123", "'", "ABC", "i"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(
            engine.suggestions().first().map(String::as_str),
            Some("र'ई")
        );
        tap(&mut engine, "space", at);
        assert_eq!(commits(&engine.take_actions()), "र'ई ");
    }

    /// Lao typed in Latin letters: a vowel's first part
    /// written before its consonant and a tone nothing typed says, as the
    /// lexicon writes the word (chao: ເຈົ້າ), and Space adds no space, as
    /// Lao writes none between its words.
    #[test]
    fn lao_typed_in_latin_letters_writes_its_vowels_before_their_consonant() {
        let mut engine = translit_session_on("lo-abc");
        let mut at = 1_000;
        type_word(&mut engine, "sabaidee", &mut at);
        assert_eq!(commits(&engine.take_actions()), "ສະບາຍດີ");
        type_word(&mut engine, "chao", &mut at);
        assert_eq!(commits(&engine.take_actions()), "ເຈົ້າ");
    }

    /// Garo typed in its Latin alphabet into the Bengali script: k at a word's start খ, the raka typed ' from the symbols'
    /// view (ka'sa: খা·সা), ng ং and the vowel after it a letter (anga:
    /// আংআ).
    #[test]
    fn garo_typed_in_its_latin_alphabet_is_written_in_the_bengali_script() {
        let mut engine = translit_session_on("grt-beng-abc");
        let mut at = 1_000;
        for c in ["k", "a", "?123", "'", "ABC", "s", "a"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        tap(&mut engine, "space", at);
        at += 1_000;
        assert_eq!(commits(&engine.take_actions()), "খা·সা ");
        type_word(&mut engine, "anga", &mut at);
        assert_eq!(commits(&engine.take_actions()), "আংআ ");
    }

    /// A session on `layout`, from the packs' layouts, with the composers
    /// the platforms build.
    fn translit_session_on(layout: &str) -> Engine {
        let catalog = LayoutCatalog::from_dirs(&[data("layouts")]).expect("layouts");
        let def = catalog.get(layout).expect("layout").clone();
        let mut engine = Engine::new(
            Config::default(),
            Box::new(TranslitHost),
            catalog,
            vec![layout.into()],
            def,
            Vec::new(),
            None,
            true,
            0,
        );
        engine.handle(
            0,
            Event::Surface {
                width: 1280,
                height: 304,
            },
        );
        engine.handle(0, Event::FieldFocused);
        engine.take_actions();
        engine
    }

    /// Hold the key labelled `label` until its long press opens, lift,
    /// and tap `pick` in the popup; the time after.
    fn hold_and_pick(engine: &mut Engine, label: &str, pick: &str, at: u64) -> u64 {
        let view = engine.layout().view(engine.view()).expect("view");
        let (_, _, rect) = engine
            .key_cache()
            .rects()
            .find(|&(r, c, _)| view.rows[r].keys[c].label == label)
            .unwrap_or_else(|| panic!("no key {label:?}"));
        #[allow(clippy::cast_precision_loss)]
        let top = SUGGEST_HEIGHT as f32;
        let (x, y) = (
            rect.x() + rect.width() / 2.0,
            rect.y() + rect.height() / 2.0 + top,
        );
        let touch = |engine: &mut Engine, phase, x, y, t| {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x,
                    y,
                    time_ms: t,
                }),
            );
        };
        touch(engine, TouchPhase::Down, x, y, at);
        let fire = engine
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                Action::SetTimer {
                    timer: Timer::LongPress { at },
                    ..
                } => Some(at),
                _ => None,
            })
            .unwrap_or_else(|| panic!("holding {label} arms no long press"));
        engine.handle(fire, Event::Timer(Timer::LongPress { at: fire }));
        touch(engine, TouchPhase::Up, x, y, fire + 50);
        let offered = engine.popup().unwrap_or_default().to_vec();
        let slot = offered
            .iter()
            .position(|o| matches!(o, KeyOutput::Text { text } if text == pick))
            .unwrap_or_else(|| panic!("{label}'s long press offers no {pick}: {offered:?}"));
        #[allow(clippy::cast_precision_loss)]
        let popup = crate::geometry::popup_geometry(
            (rect.x(), rect.y() + top, rect.width(), rect.height()),
            offered.len(),
            engine.active_width() as f32,
            engine.active_height() as f32,
        )
        .expect("the popup's cells");
        let (cx, cy, cw, ch) = popup.cell_rect(slot);
        let t = fire + 1_000;
        touch(engine, TouchPhase::Down, cx + cw / 2.0, cy + ch / 2.0, t);
        touch(engine, TouchPhase::Up, cx + cw / 2.0, cy + ch / 2.0, t + 50);
        t + 1_000
    }

    fn last_preedit(actions: &[Action]) -> Option<String> {
        actions.iter().rev().find_map(|a| match a {
            Action::SetPreedit { text, .. } => Some(text.clone()),
            _ => None,
        })
    }

    /// Vai's keys type its Latin letters through its table, Keyman's
    /// keyboard's: k a is ꕪ and a ~ after it the nasal ꕫ, v a i ꕙꔤ (Vai).
    /// A letter on a long press goes on composing the word, ŋ a ꕋ, rather
    /// than going past the word and landing before it.
    #[test]
    fn a_vai_word_is_typed_as_latin_letters_a_long_press_too() {
        let mut engine = translit_session_on("vai");
        let mut at = 1_000;
        for c in ["k", "a", "~"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(last_preedit(&engine.take_actions()).as_deref(), Some("ꕫ"));
        tap(&mut engine, "space", at);
        at += 1_000;
        assert_eq!(commits(&engine.take_actions()), "ꕫ ");
        type_word(&mut engine, "vai", &mut at);
        assert_eq!(commits(&engine.take_actions()), "ꕙꔤ ");
        for c in ["k", "a"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        at = hold_and_pick(&mut engine, "n", "ŋ", at);
        tap(&mut engine, "a", at);
        at += 1_000;
        let typed = engine.take_actions();
        assert_eq!(commits(&typed), "", "the pick went past the word");
        assert_eq!(last_preedit(&typed).as_deref(), Some("ꕪꕋ"));
        tap(&mut engine, "space", at);
        assert_eq!(commits(&engine.take_actions()), "ꕪꕋ ");
    }

    /// Nuosu's keys type Yi pinyin through its table, Keyman's keyboard's:
    /// nuo su hxop is ꆈꌠꉙ (Nuosu), and Space ends the word with no space,
    /// as Nuosu writes none between its words; its full stop ends one too.
    #[test]
    fn a_nuosu_word_is_typed_in_yi_pinyin_and_space_adds_no_space() {
        let mut engine = translit_session_on("ii");
        let mut at = 1_000;
        for c in "nuosuhxop".chars() {
            tap(&mut engine, &c.to_string(), at);
            at += 1_000;
        }
        assert_eq!(
            last_preedit(&engine.take_actions()).as_deref(),
            Some("ꆈꌠꉙ")
        );
        tap(&mut engine, "space", at);
        at += 1_000;
        assert_eq!(commits(&engine.take_actions()), "ꆈꌠꉙ");
        assert!(!engine.composing());
        for c in ["b", "i", "t", "。"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(commits(&engine.take_actions()), "ꀖ。");
    }

    /// Amharic's keys type through the Ge'ez composer, whose strip offers
    /// the words of its model (`sel`: ሰላም); a tap on one types it and a
    /// space.
    #[test]
    fn an_amharic_word_is_offered_on_the_strip_through_the_geez_composer() {
        let mut engine = translit_session_on("am");
        let mut at = 1_000;
        for c in ["s", "e", "l"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(last_preedit(&engine.take_actions()).as_deref(), Some("ሰል"));
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w == "ሰላም")
            .unwrap_or_else(|| panic!("ሰላም not on the strip: {:?}", engine.suggestions()));
        // The strip's slots split its width in three.
        #[allow(clippy::cast_precision_loss)]
        let x = (slot as f32 + 0.5) * 1280.0 / 3.0;
        #[allow(clippy::cast_precision_loss)]
        let y = SUGGEST_HEIGHT as f32 / 2.0;
        for (phase, t) in [(TouchPhase::Down, at), (TouchPhase::Up, at + 50)] {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x,
                    y,
                    time_ms: t,
                }),
            );
        }
        assert_eq!(commits(&engine.take_actions()), "ሰላም ");
        assert!(!engine.composing());
    }

    /// Vai's keyboard types through its transliteration table, and with
    /// its model the strip offers the words its syllables begin (`va`:
    /// ꕙꗐꔻ, the Vai alphabet), then the words likeliest next.
    #[test]
    fn a_vai_word_is_offered_on_the_strip_through_its_table() {
        if !data("predict/vai.fst").is_file() {
            return; // the packs are not fetched
        }
        let mut engine = translit_session_on("vai");
        let mut at = 1_000;
        for c in ["v", "a"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        assert_eq!(last_preedit(&engine.take_actions()).as_deref(), Some("ꕙ"));
        let slot = engine
            .suggestions()
            .iter()
            .position(|w| w == "ꕙꗐꔻ")
            .unwrap_or_else(|| panic!("ꕙꗐꔻ not on the strip: {:?}", engine.suggestions()));
        tap_slot(&mut engine, slot, at);
        assert_eq!(commits(&engine.take_actions()), "ꕙꗐꔻ ");
        assert!(!engine.composing());
        assert!(!engine.suggestions().is_empty(), "no word offered next");
    }

    /// Nuosu's keyboard types through its table too, each Yi syllable a
    /// word of its model: from a syllable's first letter the strip offers
    /// the syllables its letters begin, a tap types one with no space after
    /// it, and the syllables likeliest next follow.
    #[test]
    fn a_nuosu_syllable_is_offered_from_its_first_letter() {
        if !data("predict/ii.fst").is_file() {
            return; // the packs are not fetched
        }
        let mut engine = translit_session_on("ii");
        let mut at = 1_000;
        tap(&mut engine, "n", at);
        at += 1_000;
        engine.take_actions();
        let offered = engine.suggestions();
        let syllable = |w: &str| {
            let mut cs = w.chars();
            matches!((cs.next(), cs.next()), (Some(c), None) if ('\u{A000}'..='\u{A48C}').contains(&c))
        };
        let slot = offered
            .iter()
            .position(|w| syllable(w))
            .unwrap_or_else(|| panic!("no syllable on the strip after n: {offered:?}"));
        let pick = offered[slot].clone();
        tap_slot(&mut engine, slot, at);
        assert_eq!(commits(&engine.take_actions()), pick);
        assert!(!engine.composing());
        let next = engine.suggestions();
        assert!(
            next.first().is_some_and(|w| syllable(w)),
            "no syllable offered after {pick}: {next:?}"
        );
    }

    /// A tap on the strip's `slot`.
    fn tap_slot(engine: &mut Engine, slot: usize, at: u64) {
        // The strip's slots split its width in three.
        #[allow(clippy::cast_precision_loss)]
        let x = (slot as f32 + 0.5) * 1280.0 / 3.0;
        #[allow(clippy::cast_precision_loss)]
        let y = SUGGEST_HEIGHT as f32 / 2.0;
        for (phase, t) in [(TouchPhase::Down, at), (TouchPhase::Up, at + 50)] {
            engine.handle(
                t,
                Event::Touch(TouchEvent {
                    id: 0,
                    phase,
                    x,
                    y,
                    time_ms: t,
                }),
            );
        }
    }

    /// Once a word is in, the Amharic keyboard's strip offers the words
    /// likeliest next, before a key; a tap types one and a space, and
    /// offers again. Backspace with nothing composed is the field's, and
    /// takes the offers away; while composing it takes the last fidel
    /// shown, where it once committed the word and a U+0008.
    #[test]
    fn the_amharic_strip_offers_the_next_word_once_one_is_in() {
        let mut engine = translit_session_on("am");
        let mut at = 1_000;
        type_word(&mut engine, "selam", &mut at);
        assert_eq!(commits(&engine.take_actions()), "ሰላም ");
        assert!(!engine.composing());
        assert!(engine.composer_strip(), "nothing offered after ሰላም");
        let next = engine.suggestions()[0].clone();
        tap_slot(&mut engine, 0, at);
        at += 1_000;
        assert_eq!(commits(&engine.take_actions()), format!("{next} "));
        assert!(engine.composer_strip(), "nothing offered after ሰላም {next}");
        tap(&mut engine, "⌫", at);
        at += 1_000;
        assert_eq!(keys(&engine.take_actions()), [14]);
        assert!(!engine.composer_strip());
        assert_eq!(engine.suggestions(), Vec::<String>::new());
        for c in ["s", "e", "l"] {
            tap(&mut engine, c, at);
            at += 1_000;
        }
        engine.take_actions();
        tap(&mut engine, "⌫", at);
        let actions = engine.take_actions();
        assert_eq!(last_preedit(&actions).as_deref(), Some("ሰ"));
        assert_eq!(commits(&actions), "");
    }

    /// A transliteration keyboard offers the next word too: after में
    /// (`main`, in), Hindi's strip offers the words likeliest next, and a
    /// tap types one and a space.
    #[test]
    fn a_transliteration_strip_offers_the_next_word_once_one_is_in() {
        let mut engine = translit_session_on("hi-abc");
        let mut at = 1_000;
        type_word(&mut engine, "main", &mut at);
        assert_eq!(commits(&engine.take_actions()), "में ");
        assert!(engine.composer_strip(), "nothing offered after में");
        let next = engine.suggestions()[0].clone();
        tap_slot(&mut engine, 0, at);
        assert_eq!(commits(&engine.take_actions()), format!("{next} "));
        assert!(engine.composer_strip(), "nothing offered after में {next}");
    }

    /// Type `word` and a space on the session's letter keys.
    fn type_word(engine: &mut Engine, word: &str, at: &mut u64) {
        for c in word.chars() {
            tap(engine, &c.to_string(), *at);
            *at += 1_000;
        }
        tap(engine, "space", *at);
        *at += 1_000;
    }

    fn commits(actions: &[Action]) -> String {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::CommitString(s) => Some(s.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_language_typed_too_is_offered_and_its_words_are_left_alone() {
        let config = |languages: &[&str]| Config {
            autocorrect: true,
            languages: languages.iter().map(|l| (*l).to_string()).collect(),
            ..Config::default()
        };
        // English alone, then with Danish typed too.
        for (languages, others) in [(&[][..], 0), (&["da"][..], 1)] {
            let mut engine = session_with(config(languages), Box::new(DataHost));
            assert_eq!(engine.others.len(), others);
            let mut at = 1_000;
            // A Danish sentence: after `jeg har en`, the weights are Danish's.
            for w in ["jeg", "har", "en"] {
                type_word(&mut engine, w, &mut at);
            }
            if others == 1 {
                assert!(engine.weights[1] > 0.9, "{:?}", engine.weights);
            }
            engine.take_actions();
            for c in "hund".chars() {
                tap(&mut engine, &c.to_string(), at);
                at += 1_000;
            }
            let offered = engine.suggestions().iter().any(|s| s == "hund");
            tap(&mut engine, "space", at);
            let out = commits(&engine.take_actions());
            if others == 1 {
                assert!(offered, "{:?}", engine.suggestions());
                // Typed as it is, and kept: the space only.
                assert_eq!(out, "", "{out:?}");
            }
        }
    }

    #[test]
    fn a_language_without_a_lexicon_is_not_typed() {
        // Its seed words would be English's: nothing is added, and the
        // session is the one-language one.
        let engine = session_with(
            Config {
                languages: vec!["xx".into()],
                ..Config::default()
            },
            Box::new(DataHost),
        );
        assert!(engine.others.is_empty());
        assert_eq!(engine.weights, [1.0]);
    }

    #[test]
    fn a_platform_predictor_is_asked_and_the_strip_waits_for_it() {
        let mut engine = data_session(Prediction::Platform);
        tap(&mut engine, "T", 1_000);
        let out = engine.take_actions();
        let request = out
            .iter()
            .find_map(|a| match a {
                Action::Predict(r) => Some(r.clone()),
                _ => None,
            })
            .expect("a request for the word typed");
        assert_eq!(request.word.prefix, "t");
        assert!(engine.suggestions().is_empty(), "nothing until the answer");
        engine.handle(1_100, Event::PredictedFast(request.fast));
        assert_eq!(
            engine.suggestions().first().map(String::as_str),
            Some("The")
        );
    }

    // ---- emoji_strip_items_for ----------------------------------------

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn a_language_layout_puts_nothing_in_the_emoji_strip() {
        // The emoji strip and the suggestion strip are the same pixels
        // and the same tap coordinates: leaking recents onto a language
        // layout would commit an emoji where a predicted word was meant.
        let items = emoji_strip_items_for("us", None, &[], &strings(&["😀", "🎉"]));
        assert_eq!(items, Vec::<String>::new());
        // …even mid-search, which is the state a layout switch can leave
        // behind if the query is not cleared.
        let items = emoji_strip_items_for("us", Some("smi"), &strings(&["😀"]), &[]);
        assert_eq!(items, Vec::<String>::new());
    }

    #[test]
    fn without_a_query_the_strip_shows_recents() {
        let recents = strings(&["😀", "🎉", "❤"]);
        assert_eq!(emoji_strip_items_for("emoji", None, &[], &recents), recents);
    }

    #[test]
    fn a_query_puts_the_search_box_in_slot_zero() {
        // Slot 0 is the query box, which is why `update_emoji_hits` ranks
        // only EMOJI_STRIP_SLOTS - 1 results: one more and the last would
        // be drawn past the end of the strip.
        let hits = strings(&["😀", "😃"]);
        let items = emoji_strip_items_for("emoji", Some("smi"), &hits, &strings(&["🎉"]));
        assert_eq!(items.len(), 3);
        assert!(items[0].starts_with('\u{1f50d}'), "slot 0 is the query box");
        assert!(items[0].contains("smi"), "the query is shown back");
        assert_eq!(&items[1..], &hits[..], "hits follow, recents are hidden");
    }

    #[test]
    fn an_empty_query_still_shows_the_box_not_the_recents() {
        // Tapping 🔍 opens an empty query. Falling back to recents here
        // would make the search box vanish the moment it was opened.
        let items = emoji_strip_items_for("emoji", Some(""), &[], &strings(&["🎉"]));
        assert_eq!(items.len(), 1);
        assert!(items[0].starts_with('\u{1f50d}'));
    }

    #[test]
    fn the_strip_never_exceeds_what_the_renderer_draws() {
        // `mount_popup` truncates and `update_emoji_hits` caps at
        // EMOJI_STRIP_SLOTS - 1; the invariant both exist to preserve is
        // that the strip's contents fit the slots it is drawn with.
        let hits: Vec<String> = (0..EMOJI_STRIP_SLOTS - 1).map(|i| i.to_string()).collect();
        let items = emoji_strip_items_for("emoji", Some("q"), &hits, &[]);
        assert_eq!(items.len(), EMOJI_STRIP_SLOTS);
    }
}
