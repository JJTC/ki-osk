//! Learned user words and word pairs, persisted per language.
//!
//! Enabled by `--learn-user-words` (off by default — transient kiosk
//! users, privacy). Records each committed word's use count, and how often
//! it followed the word before it in its sentence, and folds them into the
//! suggestion strip so a user's own vocabulary and phrases surface
//! alongside the bundled models: the words they use, completed from a
//! prefix, and the words they use after a word, offered as the next one.
//! Persisted under `$XDG_STATE_HOME/ki-osk/user-words-<lang>.db` as plain
//! `word<TAB>count` lines and `<TAB>word<TAB>next<TAB>count` lines for the
//! pairs, which a reader of words alone skips as a word with no name, and
//! `<TAB><TAB>word` lines for the words blocked (never offered, never
//! learned: a long press on the strip, the words' editor), which a reader
//! of pairs skips as a pair of two fields.
//!
//! Two properties this file exists to guarantee, both of them about a
//! daemon that runs for years rather than for a session:
//!
//! 1. **The store is bounded** ([`MAX_WORDS`]). It is a frequency table,
//!    so when it is full the least-used words go — which is also the
//!    right answer for quality, not just for memory.
//! 2. **Writes are throttled** ([`SAVE_INTERVAL`]). The caller finishes
//!    a word on every space, and `save` serialises the whole map, so
//!    saving on each would rewrite the file per word: needless wear on a
//!    kiosk's flash storage. Use [`UserWords::save_throttled`] on the hot
//!    path and [`UserWords::save`] at the points where losing the tail
//!    would be visible (language switch, keyboard hidden).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::time::{Duration, Instant};

/// Most distinct words the store will hold.
///
/// One person's working vocabulary at a kiosk is tens of words; a shared
/// terminal over a year is maybe thousands. 4096 is well clear of both:
/// at roughly 40 bytes an entry, a ceiling of ~160 kB.
pub const MAX_WORDS: usize = 4096;

/// Most distinct word pairs the store will hold: what one person's
/// phrases need, bounded like the words.
pub const MAX_PAIRS: usize = 8192;

/// How many times a word the lexicon does not know must have been typed
/// before the strip offers it as learned: twice, so a slip typed once is
/// never offered. A word after another is offered once typed after it.
pub const MIN_UNKNOWN_USES: u32 = 2;

/// How many of the models' own words keep their places ahead of anything
/// learned: words the letters typed start, not corrections, which read the
/// taps as other letters.
pub const MODEL_FIRST: usize = 2;

/// Most words that may be blocked.
pub const MAX_BLOCKED: usize = 1024;

/// How far the pairs are trimmed when they reach [`MAX_PAIRS`].
const PAIRS_TRIM_TO: usize = MAX_PAIRS - MAX_PAIRS / 8;

/// How far the store is trimmed when it reaches [`MAX_WORDS`].
///
/// Trimming to 7/8 rather than to exactly the cap means the sort that
/// does it runs once per 512 new words instead of once per word.
const TRIM_TO: usize = MAX_WORDS - MAX_WORDS / 8;

/// Shortest gap between two writes of the file on the throttled path.
pub const SAVE_INTERVAL: Duration = Duration::from_secs(10);

/// Records that force a write even inside [`SAVE_INTERVAL`]. A safety
/// valve for a fast typist: it bounds how much learning an unclean exit
/// can lose, without putting the write back on every word.
const SAVE_BURST: u32 = 64;

/// A small learned-word store: word → use count, and (word, next word) →
/// how often the second followed the first.
#[derive(Default, Debug)]
pub struct UserWords {
    counts: HashMap<String, u32>,
    pairs: HashMap<(String, String), u32>,
    /// Words never offered and never learned, until unblocked.
    blocked: BTreeSet<String>,
    dirty: bool,
    /// Records since the last successful write — see [`SAVE_BURST`].
    unsaved: u32,
    /// When the file was last written. `None` means never, which always
    /// writes: the first word a user teaches the kiosk should survive
    /// them walking away, and `make e2e-full-learn` types exactly one.
    last_saved: Option<Instant>,
}

impl UserWords {
    /// Empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Load from `path`. A missing or unreadable file yields an empty
    /// store (learning starts fresh); malformed lines are skipped.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let mut w = Self::new();
        if let Ok(s) = std::fs::read_to_string(path) {
            for line in s.lines() {
                if let Some(word) = line.strip_prefix("\t\t") {
                    if !word.is_empty() && !word.contains('\t') && w.blocked.len() < MAX_BLOCKED {
                        w.blocked.insert(word.to_string());
                    }
                } else if let Some(pair) = line.strip_prefix('\t') {
                    let mut f = pair.split('\t');
                    if let (Some(a), Some(b), Some(cnt), None) =
                        (f.next(), f.next(), f.next(), f.next())
                        && !a.is_empty()
                        && !b.is_empty()
                        && let Ok(n) = cnt.trim().parse::<u32>()
                    {
                        w.pairs.insert((a.to_string(), b.to_string()), n);
                    }
                } else if let Some((word, cnt)) = line.split_once('\t')
                    && !word.is_empty()
                    && let Ok(n) = cnt.trim().parse::<u32>()
                {
                    w.counts.insert(word.to_string(), n);
                }
            }
        }
        // A store written before `MAX_WORDS` existed, or by hand, can
        // arrive over the cap. Trim on the way in rather than waiting
        // for the next `record`, so loading cannot be the thing that
        // exceeds the bound.
        if w.counts.len() > MAX_WORDS {
            w.trim();
            w.dirty = true;
        }
        if w.pairs.len() > MAX_PAIRS {
            w.trim_pairs();
            w.dirty = true;
        }
        w
    }

    /// Number of distinct learned words.
    #[must_use]
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    /// Whether nothing has been learned yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Record one use of `word` (the caller lowercases). No-ops on the
    /// empty string. Marks the store dirty for the next `save`.
    pub fn record(&mut self, word: &str) {
        if word.is_empty() || self.blocked.contains(word) {
            return;
        }
        // `saturating_add`, not `+= 1`: this runs once per committed
        // word for the life of the process, and a kiosk's life is years.
        let c = self.counts.entry(word.to_string()).or_insert(0);
        *c = c.saturating_add(1);
        if self.counts.len() > MAX_WORDS {
            self.trim();
        }
        self.dirty = true;
        self.unsaved = self.unsaved.saturating_add(1);
    }

    /// Record that `next` followed `word` in a sentence (both as the caller
    /// keys words). No-ops when either is empty.
    pub fn record_pair(&mut self, word: &str, next: &str) {
        if word.is_empty()
            || next.is_empty()
            || self.blocked.contains(word)
            || self.blocked.contains(next)
        {
            return;
        }
        let c = self
            .pairs
            .entry((word.to_string(), next.to_string()))
            .or_insert(0);
        *c = c.saturating_add(1);
        if self.pairs.len() > MAX_PAIRS {
            self.trim_pairs();
        }
        self.dirty = true;
        self.unsaved = self.unsaved.saturating_add(1);
    }

    /// Undo one record of the pair, dropping it at zero ([`Self::forget`]
    /// for words).
    pub fn forget_pair(&mut self, word: &str, next: &str) {
        let key = (word.to_string(), next.to_string());
        let Some(n) = self.pairs.get_mut(&key) else {
            return;
        };
        *n = n.saturating_sub(1);
        if *n == 0 {
            self.pairs.remove(&key);
        }
        self.dirty = true;
        self.unsaved = self.unsaved.saturating_add(1);
    }

    /// The words that followed `word`, starting with `prefix` (excluding an
    /// exact-equal one), most often first, up to `limit`.
    #[must_use]
    pub fn next_words(&self, word: &str, prefix: &str, limit: usize) -> Vec<String> {
        let mut v: Vec<(&String, &u32)> = self
            .pairs
            .iter()
            .filter(|((a, b), _)| a == word && b.as_str() != prefix && b.starts_with(prefix))
            .map(|((_, b), n)| (b, n))
            .collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        v.into_iter().take(limit).map(|(w, _)| w.clone()).collect()
    }

    /// The strip with what was learned folded into `model`'s words, the
    /// models' ranking for the word in progress (`prefix`, empty before its
    /// first letter) after `prev`, the word before in its sentence.
    ///
    /// The models' first [`MODEL_FIRST`] words keep their places, up to the
    /// first that `prefix` does not start: a correction, which reads the
    /// taps as other letters (`sydney` for `zyx`), goes after a word the
    /// user typed whose letters were typed; then come
    /// the words typed after `prev` that start with `prefix`, then, with a
    /// prefix, the words typed at least [`MIN_UNKNOWN_USES`] times that
    /// start with it which the lexicon does not know (`known` says which it
    /// does), each most-used first; then the rest of `model`. None twice.
    /// On text no one typed before, anything learned pushed ahead of the
    /// models' best costs keystrokes; this is what measured best against
    /// that cost (`toolbox eval-predict --learn`).
    #[must_use]
    pub fn fold(
        &self,
        prev: Option<&str>,
        prefix: &str,
        known: &dyn Fn(&str) -> bool,
        model: Vec<String>,
    ) -> Vec<String> {
        let mut learned = prev.map_or_else(Vec::new, |p| self.next_words(p, prefix, 3));
        if !prefix.is_empty() {
            learned.extend(
                self.matches(prefix, 3)
                    .into_iter()
                    .filter(|w| self.counts.get(w).copied() >= Some(MIN_UNKNOWN_USES) && !known(w)),
            );
        }
        let split = model
            .iter()
            .take(MODEL_FIRST)
            .take_while(|w| w.starts_with(prefix))
            .count();
        let mut out: Vec<String> = Vec::with_capacity(model.len() + learned.len());
        let mut rest = model;
        let tail = rest.split_off(split);
        for w in rest.into_iter().chain(learned).chain(tail) {
            if !out.contains(&w) && !self.blocked.contains(&w) {
                out.push(w);
            }
        }
        out
    }

    /// Drop the least-used pairs down to [`PAIRS_TRIM_TO`], as [`Self::trim`].
    fn trim_pairs(&mut self) {
        let mut entries: Vec<((String, String), u32)> = self.pairs.drain().collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entries.truncate(PAIRS_TRIM_TO);
        self.pairs = entries.into_iter().collect();
    }

    /// Drop the least-used words down to [`TRIM_TO`].
    ///
    /// Least-used first, ties broken alphabetically — the same order
    /// `matches` and `save` rank by, so what survives is exactly what
    /// the strip would have offered, and the choice is deterministic
    /// rather than dependent on hash order.
    fn trim(&mut self) {
        let mut entries: Vec<(String, u32)> = self.counts.drain().collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entries.truncate(TRIM_TO);
        self.counts = entries.into_iter().collect();
    }

    /// Never offer `word` again, nor learn it: it is forgotten, with the
    /// pairs it is in, until [`Self::unblock`]ed. At most [`MAX_BLOCKED`].
    pub fn block(&mut self, word: &str) {
        if word.is_empty() || (self.blocked.len() >= MAX_BLOCKED && !self.blocked.contains(word)) {
            return;
        }
        self.counts.remove(word);
        self.pairs.retain(|(a, b), _| a != word && b != word);
        self.blocked.insert(word.to_string());
        self.dirty = true;
        self.unsaved = self.unsaved.saturating_add(1);
    }

    /// Offer `word` again, if it was blocked.
    pub fn unblock(&mut self, word: &str) {
        if self.blocked.remove(word) {
            self.dirty = true;
            self.unsaved = self.unsaved.saturating_add(1);
        }
    }

    /// Whether `word` is blocked.
    #[must_use]
    pub fn is_blocked(&self, word: &str) -> bool {
        self.blocked.contains(word)
    }

    /// The words blocked, in order.
    #[must_use]
    pub fn blocked(&self) -> Vec<String> {
        self.blocked.iter().cloned().collect()
    }

    /// Add `word` as one the user writes: offered from its first letters as
    /// though typed often enough ([`MIN_UNKNOWN_USES`]), and unblocked.
    pub fn add(&mut self, word: &str) {
        if word.is_empty() || word.contains(['\t', '\n']) {
            return;
        }
        self.blocked.remove(word);
        let n = self.counts.entry(word.to_string()).or_insert(0);
        *n = (*n).max(MIN_UNKNOWN_USES);
        self.dirty = true;
        self.unsaved = self.unsaved.saturating_add(1);
        if self.counts.len() > MAX_WORDS {
            self.trim();
        }
    }

    /// Forget `word` altogether, and the pairs it is in (not blocking it:
    /// typed again, it is learned again).
    pub fn remove(&mut self, word: &str) {
        let had = self.counts.remove(word).is_some();
        let before = self.pairs.len();
        self.pairs.retain(|(a, b), _| a != word && b != word);
        if had || self.pairs.len() != before {
            self.dirty = true;
            self.unsaved = self.unsaved.saturating_add(1);
        }
    }

    /// The words learned, with how often each was used, the most used
    /// first (ties in order).
    #[must_use]
    pub fn words(&self) -> Vec<(String, u32)> {
        let mut out: Vec<(String, u32)> =
            self.counts.iter().map(|(w, n)| (w.clone(), *n)).collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Undo one use of `word`, dropping it entirely when the count reaches
    /// zero. No-ops when the word was never recorded.
    ///
    /// Exists because a word can be committed and then *overridden* — a
    /// swipe commits its top candidate, the user taps a runner-up, and the
    /// autocorrect undo chip does the same thing. Without this the rejected
    /// word stays in the user's dictionary and is reinforced by exactly the
    /// action that rejected it, so it comes back higher in the strip next
    /// time.
    pub fn forget(&mut self, word: &str) {
        let Some(n) = self.counts.get_mut(word) else {
            return;
        };
        *n = n.saturating_sub(1);
        if *n == 0 {
            self.counts.remove(word);
        }
        self.dirty = true;
        self.unsaved = self.unsaved.saturating_add(1);
    }

    /// Prefix matches (excluding an exact-equal `prefix`), most-used
    /// first, up to `limit`.
    #[must_use]
    pub fn matches(&self, prefix: &str, limit: usize) -> Vec<String> {
        let mut v: Vec<(&String, &u32)> = self
            .counts
            .iter()
            .filter(|(w, _)| w.as_str() != prefix && w.starts_with(prefix))
            .collect();
        // Highest count first; ties broken alphabetically for stability.
        v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        v.into_iter().take(limit).map(|(w, _)| w.clone()).collect()
    }

    /// Persist to `path` **only if enough has changed or enough time has
    /// passed** — the hot path, called once per committed word.
    ///
    /// Writes when the file has never been written (so the first word
    /// learned is never lost), when [`SAVE_INTERVAL`] has elapsed since
    /// the last write, or when [`SAVE_BURST`] records have piled up.
    /// Otherwise it is free: no serialisation, no syscall.
    ///
    /// What this gives up, deliberately: an unclean exit can lose up to
    /// `SAVE_INTERVAL` of learning. That is why [`Self::save`] exists
    /// and is called where the tail matters — on a language switch and
    /// when the keyboard is hidden, which is the natural end of a
    /// session at a kiosk.
    pub fn save_throttled(&mut self, path: &Path) {
        if !self.dirty {
            return;
        }
        let due = match self.last_saved {
            None => true,
            Some(t) => t.elapsed() >= SAVE_INTERVAL || self.unsaved >= SAVE_BURST,
        };
        if due {
            self.save(path);
        }
    }

    /// Persist to `path` if changed (creates parent dirs). Best-effort:
    /// a write failure just leaves the store dirty for a later retry.
    ///
    /// Unconditional, so this is the flush. On the per-word path use
    /// [`Self::save_throttled`].
    pub fn save(&mut self, path: &Path) {
        if !self.dirty {
            return;
        }
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut entries: Vec<(&String, &u32)> = self.counts.iter().collect();
        entries.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let mut out = String::new();
        for (w, c) in entries {
            out.push_str(w);
            out.push('\t');
            out.push_str(&c.to_string());
            out.push('\n');
        }
        let mut pairs: Vec<(&(String, String), &u32)> = self.pairs.iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        for ((a, b), c) in pairs {
            out.push('\t');
            out.push_str(a);
            out.push('\t');
            out.push_str(b);
            out.push('\t');
            out.push_str(&c.to_string());
            out.push('\n');
        }
        for w in &self.blocked {
            out.push_str("\t\t");
            out.push_str(w);
            out.push('\n');
        }
        if std::fs::write(path, out).is_ok() {
            self.dirty = false;
            self.unsaved = 0;
            self.last_saved = Some(Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A word blocked is never offered, from the models or as learned, nor
    /// learned again; it is kept with the store, which an old reader of
    /// it skips; unblocked, it is offered again.
    #[test]
    fn a_blocked_word_is_neither_offered_nor_learned_and_is_kept() {
        let dir = std::env::temp_dir().join(format!("ki-osk-blocked-{}", std::process::id()));
        let path = dir.join("user-words-en.db");
        let mut w = UserWords::new();
        for _ in 0..3 {
            w.record("hullo");
        }
        w.record_pair("say", "hullo");
        w.block("hullo");
        w.record("hullo");
        w.record_pair("say", "hullo");
        assert!(w.is_blocked("hullo"));
        assert_eq!(w.words(), Vec::<(String, u32)>::new());
        let model = vec!["hullo".to_string(), "hull".to_string()];
        assert_eq!(w.fold(Some("say"), "hul", &|_| false, model), ["hull"]);
        w.save(&path);
        let text = std::fs::read_to_string(&path).expect("saved");
        assert!(text.contains("\t\thullo\n"), "{text:?}");
        let mut back = UserWords::load(&path);
        assert_eq!(back.blocked(), ["hullo"]);
        back.unblock("hullo");
        assert!(!back.is_blocked("hullo"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A word added is offered from its first letters, as one typed often
    /// enough; one removed goes with its pairs, and can be learned again.
    #[test]
    fn a_word_added_is_offered_and_one_removed_goes() {
        let mut w = UserWords::new();
        w.add("ki-osk");
        assert_eq!(w.words(), [("ki-osk".to_string(), MIN_UNKNOWN_USES)]);
        assert_eq!(w.fold(None, "ki", &|_| false, Vec::new()), ["ki-osk"]);
        w.record_pair("use", "ki-osk");
        w.remove("ki-osk");
        assert_eq!(w.words(), Vec::<(String, u32)>::new());
        assert_eq!(w.next_words("use", "", 3), Vec::<String>::new());
        w.record("ki-osk");
        assert_eq!(w.words(), [("ki-osk".to_string(), 1)]);
    }

    /// The store is bounded, and what it keeps when it fills is the
    /// most-used words rather than whatever the hash order happened to
    /// put last. Unbounded, `--learn-user-words` on a shared kiosk would
    /// grow for as long as the daemon runs.
    #[test]
    fn the_store_is_bounded_and_keeps_the_most_used() {
        let mut w = UserWords::new();
        // A word that is used a lot, recorded first so it cannot be
        // surviving by luck of insertion order.
        for _ in 0..50 {
            w.record("keeper");
        }
        // Then far more single-use words than the cap can hold.
        for i in 0..(MAX_WORDS * 2) {
            w.record(&format!("w{i}"));
        }
        assert!(
            w.len() <= MAX_WORDS,
            "{} words held, cap is {MAX_WORDS}",
            w.len()
        );
        // And it really filled up — otherwise the assertion above is
        // true for an empty store and proves nothing.
        assert!(w.len() > MAX_WORDS / 2, "only {} words held", w.len());
        assert_eq!(
            w.matches("keep", 3),
            vec!["keeper"],
            "the most-used word was evicted in favour of single-use ones"
        );
    }

    /// `load` cannot be the thing that breaks the bound — a store
    /// written by an older build, or by hand, can arrive over the cap.
    #[test]
    fn loading_an_oversized_store_trims_it() {
        let dir = std::env::temp_dir().join(format!("ki-osk-uw-big-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("user-words-en.db");
        let mut out = String::new();
        for i in 0..(MAX_WORDS * 2) {
            use std::fmt::Write as _;
            let _ = writeln!(out, "word{i}\t1");
        }
        std::fs::write(&path, out).expect("write oversized store");
        let w = UserWords::load(&path);
        assert!(
            w.len() <= MAX_WORDS,
            "loaded {} words, cap is {MAX_WORDS}",
            w.len()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The throttle writes the FIRST word immediately and then holds.
    ///
    /// Both halves matter. Writing the first one is what keeps
    /// `make e2e-full-learn` honest — it types one word, kills the
    /// daemon and expects the store on disk — and holding the rest is
    /// the point of the throttle: `save` serialises the whole map, and
    /// the caller runs on every space.
    #[test]
    fn the_throttle_writes_the_first_word_then_holds() {
        let dir = std::env::temp_dir().join(format!("ki-osk-uw-thr-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("user-words-en.db");

        let mut w = UserWords::new();
        w.record("alpha");
        w.save_throttled(&path);
        let after_first = std::fs::read_to_string(&path).expect("first word was written");
        assert!(after_first.contains("alpha"));

        // Inside SAVE_INTERVAL and under SAVE_BURST: the file must not
        // move, even though the store knows about the new word.
        w.record("beta");
        w.save_throttled(&path);
        assert_eq!(
            std::fs::read_to_string(&path).expect("still there"),
            after_first,
            "the throttle wrote inside its interval"
        );
        assert_eq!(w.matches("bet", 3), vec!["beta"], "but it was learned");

        // The burst valve: enough records and it writes regardless.
        for i in 0..SAVE_BURST {
            w.record(&format!("burst{i}"));
        }
        w.save_throttled(&path);
        let after_burst = std::fs::read_to_string(&path).expect("burst flushed");
        assert!(
            after_burst.contains("beta"),
            "the burst valve did not flush the held word"
        );

        // And an explicit `save` always writes what is pending.
        w.record("gamma");
        w.save_throttled(&path);
        w.save(&path);
        assert!(
            std::fs::read_to_string(&path)
                .expect("flushed")
                .contains("gamma"),
            "an explicit save did not flush"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn records_and_matches_by_count() {
        let mut w = UserWords::new();
        w.record("hello");
        w.record("help");
        w.record("help");
        // "help" used twice → ranks above "hello".
        assert_eq!(w.matches("hel", 5), vec!["help", "hello"]);
        // Exact-equal prefix is excluded.
        assert_eq!(w.matches("help", 5), Vec::<String>::new());
        // Unrelated prefix → nothing.
        assert_eq!(w.matches("xyz", 5), Vec::<String>::new());
    }

    #[test]
    fn pairs_are_learned_and_kept_apart_from_words() {
        let mut w = UserWords::new();
        for _ in 0..3 {
            w.record_pair("see", "you");
        }
        w.record_pair("see", "yesterday");
        w.record_pair("saw", "you");
        assert_eq!(w.next_words("see", "", 5), ["you", "yesterday"]);
        assert_eq!(w.next_words("see", "ye", 5), ["yesterday"]);
        assert_eq!(w.next_words("look", "", 5), Vec::<String>::new());
        // Learning pairs teaches no words, and the reverse.
        assert!(w.is_empty());
        w.forget_pair("see", "yesterday");
        assert_eq!(w.next_words("see", "", 5), ["you"]);

        let dir = std::env::temp_dir().join(format!("ki-osk-pairs-{}", std::process::id()));
        let path = dir.join("user-words-en.db");
        w.record("hello");
        w.save(&path);
        let text = std::fs::read_to_string(&path).unwrap();
        // A reader of words alone takes a pair's line for a word with no
        // name, and skips it.
        assert!(text.lines().any(|l| l == "\tsee\tyou\t3"));
        let back = UserWords::load(&path);
        assert_eq!(back.next_words("see", "", 5), ["you"]);
        assert_eq!(back.matches("he", 5), ["hello"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_was_learned_comes_after_the_models_best_two() {
        let mut u = UserWords::new();
        let model = || vec!["the".to_string(), "this".into(), "that".into()];
        let known = |w: &str| w != "thorvald";
        u.record_pair("see", "thorvald");
        u.record("thorvald");
        // After the word it followed, once is enough.
        assert_eq!(
            u.fold(Some("see"), "th", &known, model()),
            ["the", "this", "thorvald", "that"]
        );
        // Without it, a word the lexicon does not know needs two uses.
        assert_eq!(u.fold(None, "th", &known, model()), model());
        u.record("thorvald");
        assert_eq!(
            u.fold(None, "th", &known, model()),
            ["the", "this", "thorvald", "that"]
        );
        // One it knows the models rank already.
        u.record("those");
        u.record("those");
        assert_eq!(
            u.fold(None, "th", &|_| true, model()),
            ["the", "this", "that"]
        );
    }

    #[test]
    fn a_word_typed_before_comes_ahead_of_corrections_of_its_letters() {
        // `zyx` typed, which no word of the lexicon starts: the models
        // offer corrections, the taps read as other letters.
        let start = crate::context::SENTENCE_START;
        let known = |w: &str| w != "zyxwq";
        let mut u = UserWords::new();
        u.record_pair(start, "zyxwq");
        u.record("zyxwq");
        let model = || vec!["sydney".to_string(), "system".into()];
        assert_eq!(
            u.fold(Some(start), "zyx", &known, model()),
            ["zyxwq", "sydney", "system"]
        );
        // A word the letters start keeps its place, a correction after it
        // does not.
        let mixed = vec!["zyxa".to_string(), "sydney".into(), "zyxb".into()];
        assert_eq!(
            u.fold(Some(start), "zyx", &known, mixed),
            ["zyxa", "zyxwq", "sydney", "zyxb"]
        );
        // With nothing learned, the models' order stands.
        assert_eq!(
            UserWords::new().fold(Some(start), "zyx", &known, model()),
            model()
        );
    }

    #[test]
    fn round_trips_through_disk() {
        let dir = std::env::temp_dir().join(format!("ki-osk-uw-{}", std::process::id()));
        let path = dir.join("user-words-en.db");
        let mut w = UserWords::new();
        w.record("kubernetes");
        w.record("kubernetes");
        w.save(&path);
        let loaded = UserWords::load(&path);
        assert_eq!(loaded.matches("kube", 3), vec!["kubernetes"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
