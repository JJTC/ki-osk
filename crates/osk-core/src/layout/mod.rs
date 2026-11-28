//! Keyboard layouts.
//!
//! A layout is a deserialized JSON blob that describes rows of keys for each
//! "view" (base, shift, symbol pages). The layouts are language data, in
//! ki-osk-lang-content's packs, installed beside the keyboard; only the
//! numeric keypad is built in. The binary loads layouts once at start and
//! caches hit-test rectangles on first draw. This module holds what the
//! keyboard adds to a layout ([`def`]), the loader, and the key grid's
//! geometry ([`geometry`]); rendering lives in the platforms.

pub mod def;
pub mod geometry;
pub mod loader;

pub use def::{
    Direction, EditAction, Key, KeyAction, KeyOutput, LayoutDef, LayoutError, LayoutExt, LayoutId,
    Row, View, ViewId,
};
pub use loader::{LayoutCatalog, LoadError};
