//! The keyboard session of ki-osk, apart from any platform.
//!
//! What a keyboard does between a finger landing and text reaching the
//! focused field — which key was hit, what it types, what the strip offers
//! and what a tap on it commits — depends on no display server, file or
//! thread. This crate is that part: the [`Engine`]. A platform feeds it
//! [`Event`]s (touches, the field's text, focus, its timers going off) and
//! carries out the [`Action`]s it asks for, in order (commit this text,
//! press this key, draw again, set this timer). What only the platform can
//! do there and then, loading a language's data or keeping learned words,
//! it does through [`Host`]. The Wayland daemon (`osk`) is the first
//! platform; an Android IME the next.
//!
//! It reads no clock either: every event comes with the time.
//!
//! It builds for `wasm32-unknown-unknown`, which CI checks.

#![forbid(unsafe_code)]
#![warn(missing_docs, clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

pub mod action;
mod clipboard;
pub mod config;
mod editing;
pub mod geometry;
pub mod host;
mod ime;
pub mod keymap;
mod keys;
mod models;
pub mod predict;
mod session;
mod text;
mod touch;

pub use action::{Action, Damage, Event, FieldKind, Timer};
pub use config::{Config, Prediction};
pub use host::{Host, NullHost};
pub use keymap::Keymap;
pub use keys::layout_code;
pub use session::{Engine, Gate};

/// The target of the session's log lines: the daemon's, which
/// deployments' `RUST_LOG` (`ki_osk=…`), the verifier scripts and the
/// end-to-end suites select and read.
pub const LOG_TARGET: &str = "ki_osk::osk_daemon";

/// What a user typed (a key, a word, a correction), as a log line shows
/// it: in full only when debug logging is on (`-v`, `RUST_LOG=ki_osk=debug`),
/// which a user asks for, and never from a password field; else
/// `<typed>`. The default log, a kiosk's journal, holds no one's text.
#[must_use]
pub fn logged(value: &dyn std::fmt::Debug, sensitive: bool) -> String {
    if !sensitive && log::log_enabled!(target: LOG_TARGET, log::Level::Debug) {
        format!("{value:?}")
    } else {
        "<typed>".to_string()
    }
}
