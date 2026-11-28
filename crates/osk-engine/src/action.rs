//! What goes in and out of the engine: the platform's [`Event`]s, and the
//! [`Action`]s it is asked to carry out, in the order asked.
//!
//! The text actions are the ones Wayland's input-method-v2 and Android's
//! `InputConnection` share: delete around the caret, commit a string, set
//! a preedit, apply them together. A keyboard without an input method
//! (Wayland's virtual-keyboard path) gets keystrokes instead.

use osk_core::gesture::TouchEvent;
use osk_core::suggestion::Suggestion;

use crate::predict::{Answer, Request};

/// Something that happened to the keyboard or its field.
#[derive(Debug, Clone)]
pub enum Event {
    /// A touch began, moved or ended (the pointer is touch id -1), in the
    /// physical pixels of the surface touched, the strip at its top, and
    /// at the time of the platform's input clock. An end's position is
    /// not read: a gesture ends where its last move was.
    Touch(TouchEvent),
    /// Every touch ended at once, none of them a gesture.
    TouchCancel,
    /// A tap the platform recognised itself, as for an assistive
    /// technology's press of a key: at a point, as a touch is.
    Tap {
        /// Across the surface.
        x: f32,
        /// Down the surface, the strip included.
        y: f32,
        /// On the input clock.
        time_ms: u64,
    },
    /// Touches arrive at this many physical pixels to the logical one: the
    /// gesture thresholds (a swipe's length, a long press's slop) describe
    /// finger travel, so they are logical distances, scaled to match.
    InputScale(f32),
    /// The surface being touched is this big, in physical pixels: what
    /// taps are measured against.
    Surface {
        /// Width.
        width: u32,
        /// Height, the strip included.
        height: u32,
    },
    /// A text field took the focus.
    FieldFocused,
    /// The text field lost it.
    FieldBlurred,
    /// Another input method took the seat.
    InputMethodUnavailable,
    /// The field's text before the caret, and the character after it.
    /// Read at the next [`Event::Done`], once the batch's content type is.
    SurroundingText {
        /// The text before the caret.
        before: String,
        /// The character after it.
        after: Option<char>,
    },
    /// What the field takes.
    ContentType {
        /// A password or other secret: nothing predicted, learned or shown.
        sensitive: bool,
        /// Numbers: the keypad.
        numeric: bool,
        /// An email or web address, or text.
        kind: FieldKind,
    },
    /// The end of a batch of the field's state.
    Done,
    /// The field is being used (its caret moved, say) without having been
    /// focused again: a keyboard hidden by its own key comes back.
    FieldActivity,
    /// A timer the engine set went off.
    Timer(Timer),
    /// The platform's answer to the latest [`Action::Predict`].
    Predicted(Answer),
    /// The fast answer of the latest [`Action::Predict`], the full one
    /// being late.
    PredictedFast(Vec<Suggestion>),
    /// Show (`true`) or hide the keyboard: a signal, a bus call.
    SetVisible(bool),
    /// Switch to this layout, if it is one of those enabled.
    SetLayout(String),
    /// Open (`true`) or close the emoji picker.
    EmojiPicker(bool),
    /// A key of a physical keyboard, as the text it types, while the
    /// keyboard is held for a composer.
    GrabbedKey {
        /// What the key types.
        text: String,
        /// On the input clock.
        time_ms: u64,
    },
    /// Test harness: type the payload, then Enter, and end.
    TypePayload,
    /// The platform's clipboard took this text (`Config::clipboard_history`).
    Copied {
        /// What was copied.
        text: String,
        /// A password or the like, as the platform marks it: offered
        /// masked, and never listed or pinned.
        sensitive: bool,
    },
    /// The clipboard texts pinned, as the platform kept them
    /// ([`Action::SavePinnedClips`]).
    PinnedClips(Vec<String>),
}

/// What a field takes, where that changes typing in it: an email or a web
/// address is taken as typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    /// Text.
    Text,
    /// An email address.
    Email,
    /// A web address.
    Url,
}

/// Something the platform is asked to do.
#[derive(Debug, Clone)]
pub enum Action {
    /// Delete this text, which ends at the caret: input-method-v2's
    /// `delete_surrounding_text` counts it in bytes, `InputConnection`'s
    /// `deleteSurroundingText` in UTF-16 units.
    DeleteBefore(String),
    /// Insert this at the caret (`commit_string`).
    CommitString(String),
    /// Show this as the text being composed, the cursor over these bytes
    /// of it (`set_preedit_string`); empty clears it.
    SetPreedit {
        /// The preedit.
        text: String,
        /// Where the cursor starts in it.
        cursor_begin: i32,
        /// Where it ends.
        cursor_end: i32,
    },
    /// Apply the text actions before this one, together (`commit` with
    /// the latest serial).
    Commit,
    /// Hold (`true`) or release the hardware keyboard: its keys come here
    /// while a composer wants them.
    GrabKeyboard(bool),
    /// Press and release this key (evdev code) on the virtual keyboard,
    /// at this time and 2 ms after.
    Key {
        /// The key.
        code: u32,
        /// When.
        time_ms: u64,
    },
    /// Set the virtual keyboard's depressed modifiers (an xkb mask).
    Modifiers(u32),
    /// The layout changed: give the virtual keyboard its keymap, and say
    /// what it types ([`crate::Engine::set_keymap`]).
    Keymap,
    /// The layout changed: what it draws with (its script's font).
    LayoutChanged,
    /// Remember this layout for the next start.
    SaveLayout(String),
    /// Keep the emoji recents.
    SaveRecents(Vec<String>),
    /// Keep the clipboard texts pinned ([`Event::PinnedClips`]).
    SavePinnedClips(Vec<String>),
    /// This part of the keyboard needs drawing again.
    Damage(Damage),
    /// Draw what needs it.
    Redraw,
    /// This key was hit (for a press flash).
    KeyPressed {
        /// Its row.
        row: usize,
        /// Its column.
        col: usize,
    },
    /// The glide in progress, its points so far.
    SwipeTrail(Vec<(f32, f32)>),
    /// The glide ended.
    SwipeEnded,
    /// Show (`true`) or hide the keyboard.
    Visible(bool),
    /// The field is (`true`) or is not a secret one: keep the keys' labels
    /// from assistive technologies.
    Sensitive(bool),
    /// A key with this label was tapped (for assistive technologies).
    KeyTapped(String),
    /// The strip was emptied: off the screen and off assistive
    /// technologies at once.
    StripCleared,
    /// Forget a press an assistive technology asked for: the keys it
    /// counted are gone.
    DropAccessibleTap,
    /// Set this timer to go off once, after this long; one already set is
    /// replaced.
    SetTimer {
        /// Which.
        timer: Timer,
        /// After how long.
        after_ms: u64,
    },
    /// Unset this timer.
    CancelTimer(Timer),
    /// Compute the strip for this ([`crate::Prediction::Platform`]).
    Predict(Request),
    /// Forget the requests made: answers on their way are stale.
    CancelPrediction,
    /// The models changed ([`crate::Engine::models`]).
    ModelsChanged,
    /// The session is over.
    Exit,
}

/// A part of the keyboard to draw again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Damage {
    /// One key.
    Key {
        /// Its row.
        row: usize,
        /// Its column.
        col: usize,
    },
    /// The strip.
    Strip,
    /// The long-press popup.
    Popup,
    /// All of it.
    Full,
}

/// A timer the engine sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Timer {
    /// The autocorrect undo chip leaves the strip.
    AutocorrectUndo,
    /// Swipe alternates leave the strip.
    SwipeAlternates,
    /// A held key types again.
    Repeat,
    /// A finger may have been held long enough for a long press: the
    /// gestures are looked at as of this time on the input clock.
    LongPress {
        /// When.
        at: u64,
    },
    /// The field stayed unfocused: hide.
    DeactivateHide,
}
