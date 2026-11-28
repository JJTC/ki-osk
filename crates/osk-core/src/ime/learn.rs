//! Per-reading user history for the CJK IMEs — remember which surface the
//! user picks for a reading and rank it up next time.
//!
//! Opt-in via `--learn-user-words` (the same flag and privacy stance as the
//! Latin word learner): **off by default** in a kiosk, where users are
//! transient. When on, it persists per language to `$XDG_STATE_HOME`.
//!
//! The store is a plain `reading → surface → count` map; the dict reorders
//! its candidate list so higher-count surfaces come first (a stable sort, so
//! unlearned candidates keep the dictionary's frequency/context order).
//! Serialised as one `reading\tsurface\tcount` line each — trivially
//! inspectable and forward-compatible.

use std::collections::BTreeMap;
use std::path::Path;

/// A learned `reading → (surface → pick count)` table.
#[derive(Debug, Default)]
pub struct LearnedReadings {
    map: BTreeMap<String, BTreeMap<String, u32>>,
}

impl LearnedReadings {
    /// Empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Load from `path`. Any I/O or parse error yields an empty store
    /// (learning starts fresh); malformed lines are skipped.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let mut s = Self::new();
        let Ok(text) = std::fs::read_to_string(path) else {
            return s;
        };
        for line in text.lines() {
            let mut it = line.split('\t');
            if let (Some(r), Some(surface), Some(c)) = (it.next(), it.next(), it.next())
                && let Ok(n) = c.parse::<u32>()
                && !r.is_empty()
                && !surface.is_empty()
            {
                s.map
                    .entry(r.to_string())
                    .or_default()
                    .insert(surface.to_string(), n);
            }
        }
        s
    }

    /// Record that the user chose `surface` for `reading` (increments its
    /// count). Empty strings are ignored.
    pub fn record(&mut self, reading: &str, surface: &str) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        *self
            .map
            .entry(reading.to_string())
            .or_default()
            .entry(surface.to_string())
            .or_insert(0) += 1;
    }

    /// Learned pick count for `(reading, surface)`, 0 if never chosen.
    #[must_use]
    pub fn count(&self, reading: &str, surface: &str) -> u32 {
        self.map
            .get(reading)
            .and_then(|s| s.get(surface))
            .copied()
            .unwrap_or(0)
    }

    /// Whether nothing has been learned yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Persist to `path`, creating parent dirs. Best-effort (errors ignored,
    /// like the recents/user-words stores — the OSK never fails on this).
    pub fn save(&self, path: &Path) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut out = String::new();
        for (r, surfaces) in &self.map {
            for (surface, c) in surfaces {
                out.push_str(r);
                out.push('\t');
                out.push_str(surface);
                out.push('\t');
                out.push_str(&c.to_string());
                out.push('\n');
            }
        }
        let _ = std::fs::write(path, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_and_counts() {
        let mut l = LearnedReadings::new();
        assert!(l.is_empty());
        l.record("はし", "橋");
        l.record("はし", "橋");
        l.record("はし", "箸");
        assert_eq!(l.count("はし", "橋"), 2);
        assert_eq!(l.count("はし", "箸"), 1);
        assert_eq!(l.count("はし", "端"), 0);
        assert_eq!(l.count("かみ", "神"), 0);
    }

    #[test]
    fn round_trips_through_disk() {
        let tmp = std::env::temp_dir().join(format!("ki-osk-learn-{}.txt", std::process::id()));
        let mut l = LearnedReadings::new();
        l.record("きょう", "今日");
        l.record("きょう", "今日");
        l.save(&tmp);
        let back = LearnedReadings::load(&tmp);
        assert_eq!(back.count("きょう", "今日"), 2);
        let _ = std::fs::remove_file(&tmp);
    }
}
