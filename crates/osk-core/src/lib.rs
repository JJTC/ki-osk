//! Algorithmic core of ki-osk.
//!
//! No platform code: every module here can be unit-tested on a host
//! without a Wayland server. The keyboards (ki-osk-wayland,
//! ki-osk-android, ki-osk-wasm) bring their own plumbing and rendering.

#![forbid(unsafe_code)]
#![warn(missing_docs, clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

pub mod asset_codec;
pub mod autocaps;
pub mod context;
pub mod data_paths;
pub mod deadkey;
pub mod emoji;
pub mod gesture;
pub mod ime;
pub mod layout;
pub mod modifier;
pub mod offensive;
pub mod prediction;
pub mod suggestion;
pub mod swipe;
pub mod text_rules;
pub mod time;

/// Re-exports of the most commonly used types.
pub mod prelude {
    pub use crate::gesture::{Gesture, GestureEngine, TouchEvent, TouchPhase};
    pub use crate::ime::{Ime, ImeKind, ImeResponse};
    pub use crate::layout::{
        Direction, Key, KeyAction, KeyOutput, LayoutDef, LayoutExt, View, ViewId,
    };
    pub use crate::modifier::{HeldModifier, ModifierState};
}
