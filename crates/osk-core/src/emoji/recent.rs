//! Most-recently-used emoji tracker. Persisted to
//! `$XDG_STATE_HOME/ki-osk/recent-emoji.json` by the binary; this module
//! only concerns itself with the data structure.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

/// An LRU of emoji glyphs. Capped at `cap`.
#[derive(Debug, Serialize, Deserialize)]
pub struct RecentEmojis {
    /// Most recent first.
    glyphs: VecDeque<String>,
    cap: usize,
}

impl RecentEmojis {
    /// New empty recents with `cap` entries retained.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            glyphs: VecDeque::with_capacity(cap),
            cap,
        }
    }

    /// Record a use. If already present, moves it to the front.
    pub fn record(&mut self, glyph: impl Into<String>) {
        let g = glyph.into();
        if let Some(pos) = self.glyphs.iter().position(|e| *e == g) {
            self.glyphs.remove(pos);
        }
        self.glyphs.push_front(g);
        while self.glyphs.len() > self.cap {
            self.glyphs.pop_back();
        }
    }

    /// Iterate in MRU order.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.glyphs.iter().map(String::as_str)
    }

    /// Number of currently-held entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.glyphs.len()
    }

    /// True if no entries are held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }
}

impl Default for RecentEmojis {
    fn default() -> Self {
        Self::new(50)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn most_recent_first() {
        let mut r = RecentEmojis::new(3);
        r.record("🎉");
        r.record("👍");
        r.record("❤️");
        let v: Vec<_> = r.iter().collect();
        assert_eq!(v, vec!["❤️", "👍", "🎉"]);
    }
    #[test]
    fn repeat_moves_to_front() {
        let mut r = RecentEmojis::new(5);
        r.record("🎉");
        r.record("👍");
        r.record("🎉");
        let v: Vec<_> = r.iter().collect();
        assert_eq!(v, vec!["🎉", "👍"]);
    }
    #[test]
    fn cap_drops_oldest() {
        let mut r = RecentEmojis::new(2);
        r.record("a");
        r.record("b");
        r.record("c");
        assert_eq!(r.len(), 2);
        let v: Vec<_> = r.iter().collect();
        assert_eq!(v, vec!["c", "b"]);
    }
}
