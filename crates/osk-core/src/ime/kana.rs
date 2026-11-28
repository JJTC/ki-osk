//! Japanese Romaji → Hiragana FSM with an optional kana → kanji candidate
//! lookup. The romaji table covers some 120 transitions, including:
//!
//!  - Plain gojūon (`ka` → か, `shi` → し)
//!  - Y-palatals (`kya` → きゃ)
//!  - Small vowels (`xa` → ぁ, `la` → ぁ)
//!  - `n` handling: `na` → な, `n'` → ん, standalone `n` + consonant → ん+...
//!  - Sokuon: double consonant → っ + base (`tta` → った, `ssa` → っさ)
//!
//! The kana→kanji side is split into a trait so the production binary can
//! plug in a large FST while tests stay small and fast.

use std::collections::{BTreeMap, HashMap};
use std::io::Read as _;
use std::path::PathBuf;
use std::sync::Mutex;

use super::learn::LearnedReadings;
use super::{Ime, ImeResponse, KeyEvent};

/// Plugin point for the kanji lookup. `lookup` returns candidates for the
/// longest kana prefix it recognises; the composer uses this to populate the
/// candidate bar without the IME needing to know the FST format.
pub trait KanaDict: Send + Sync {
    /// Candidates for a kana prefix, most common first.
    fn lookup(&self, kana: &str, limit: usize) -> Vec<String>;

    /// Note that the user committed `surface` for `reading`, for user-history
    /// learning. Default: no-op (only `MozcKanaDict` with learning enabled
    /// records; `--learn-user-words` gates it, off by default in a kiosk).
    fn record_selection(&self, _reading: &str, _surface: &str) {}
}

/// No-op dictionary — commits the raw kana. Used in tests and as a
/// fallback where no dict has been bundled.
pub struct NoopKanaDict;
impl KanaDict for NoopKanaDict {
    fn lookup(&self, _kana: &str, _limit: usize) -> Vec<String> {
        Vec::new()
    }
}

/// The serialized kana types, defined in `osk-data` with the builders
/// that write them: one kanji candidate with its mozc cost and POS ids,
/// and the deflated POS-bigram connection matrix.
pub use osk_data::kana::{ConnectionBlob, KanjiEntry};

/// Decompressed connection matrix, resident in RAM (~14 MB) after load.
struct ConnectionMatrix {
    n: usize,
    costs: Vec<i16>,
}

impl ConnectionMatrix {
    /// Inflate a [`ConnectionBlob`]. `None` on a corrupt/size-mismatched blob.
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let blob: ConnectionBlob = crate::asset_codec::decode(bytes).ok()?;
        let n = blob.n as usize;
        let mut raw = Vec::with_capacity(n * n * 2);
        flate2::read::ZlibDecoder::new(&blob.deflated[..])
            .read_to_end(&mut raw)
            .ok()?;
        if raw.len() != n * n * 2 {
            return None;
        }
        let costs = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect();
        Some(Self { n, costs })
    }

    /// Transition cost from a left word's `rid` to a right word's `lid`.
    fn cost(&self, rid: u16, lid: u16) -> i32 {
        let (r, l) = (rid as usize, lid as usize);
        if r < self.n && l < self.n {
            i32::from(self.costs[r * self.n + l])
        } else {
            0
        }
    }
}

/// Bundled mozc-derived dictionary: a `BTreeMap` from reading (joined kana)
/// to cost/POS-tagged [`KanjiEntry`] candidates, plus an optional mozc
/// **connection-cost matrix**.
///
/// Conversion is a **candidate-level Viterbi** — the real mozc model, minus
/// its runtime. Each dictionary reading spanning the input contributes one
/// lattice node per candidate `(surface, cost, lid, rid)`; the path cost is
/// `Σ word_cost + Σ connection(prev.rid, cur.lid)` (plus BOS/EOS), so the
/// chosen segmentation *and* the chosen kanji per segment are the ones the
/// grammar (POS bigram) and frequency prefer — `きょうはいしゃ` splits by
/// context, particles stay kana, etc. With no matrix loaded it degrades to
/// a word-cost-only lattice; unconvertible kana rides a high-cost fallback
/// node so a path always exists.
pub struct MozcKanaDict {
    table: BTreeMap<String, Vec<KanjiEntry>>,
    conn: Option<ConnectionMatrix>,
    /// Optional user-history learning (`--learn-user-words`): the store plus
    /// the file it persists to. `Mutex` because `lookup`/`record_selection`
    /// take `&self` but mutate, and `KanaDict` requires `Sync`.
    learned: Option<(Mutex<LearnedReadings>, PathBuf)>,
}

impl MozcKanaDict {
    /// Decode the reading table from the form `build-kana` emits.
    ///
    /// # Errors
    /// Returns [`crate::asset_codec::Error`] if `bytes` is not a
    /// valid encoding of
    /// `BTreeMap<String, Vec<KanjiEntry>>`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, crate::asset_codec::Error> {
        let table: BTreeMap<String, Vec<KanjiEntry>> = crate::asset_codec::decode(bytes)?;
        Ok(Self {
            table,
            conn: None,
            learned: None,
        })
    }

    /// Enable user-history learning, loading any prior state from `path`
    /// (best-effort). Off unless the daemon passes a path (gated by
    /// `--learn-user-words`).
    #[must_use]
    pub fn with_learning(mut self, path: PathBuf) -> Self {
        let store = LearnedReadings::load(&path);
        self.learned = Some((Mutex::new(store), path));
        self
    }

    /// Attach a mozc connection matrix (from `build-connection`). A bad blob
    /// is ignored — the dict keeps working as a word-cost-only lattice.
    #[must_use]
    pub fn with_connection_bytes(mut self, bytes: &[u8]) -> Self {
        match ConnectionMatrix::from_bytes(bytes) {
            Some(m) => {
                log::info!("kana: loaded connection matrix ({0}×{0})", m.n);
                self.conn = Some(m);
            }
            None => log::warn!("kana: connection matrix failed to decode; word-cost-only"),
        }
        self
    }

    /// Whether a connection matrix is attached (context-aware conversion).
    #[must_use]
    pub fn has_connection(&self) -> bool {
        self.conn.is_some()
    }

    /// Number of distinct readings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether the dictionary is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

/// Longest dictionary word (in chars) considered at each lattice position.
const MAX_WORD_CHARS: usize = 12;
/// Per-node insertion cost — a mild "fewer/longer words" bias and the sole
/// signal when word costs tie (e.g. the seed dict, whose costs are all 0).
const WORD_BASE: i64 = 800;
/// Word cost of an unconvertible single-kana fallback node — above almost
/// every real word cost, so the lattice covers the run with dictionary
/// words whenever it can.
const FALLBACK_COST: i64 = 8000;
/// POS id for the fallback node — connection is treated as neutral (0) on
/// either side of it. `u16::MAX` never collides with a real mozc id.
const UNKNOWN_ID: u16 = u16::MAX;
/// BOS/EOS POS id in mozc's `id.def`.
const BOS_EOS_ID: u16 = 0;

/// A lattice node: a candidate (or fallback) covering `start..end` chars.
struct Node {
    end: usize,
    surface: String,
    cost: i16,
    lid: u16,
    rid: u16,
}

/// Backpointer for the k-best Viterbi: the predecessor state `(pos, rid)`
/// and which of *its* ranked partial paths (`prev_rank`) this node extended,
/// plus the node's surface (collected on backtrack).
struct Bp {
    prev_pos: usize,
    prev_rid: u16,
    prev_rank: usize,
    surface: String,
}

impl MozcKanaDict {
    /// Connection cost between two POS ids, 0 when either is the fallback or
    /// no matrix is loaded (word-cost-only mode).
    fn connect(&self, rid: u16, lid: u16) -> i64 {
        if rid == UNKNOWN_ID || lid == UNKNOWN_ID {
            return 0;
        }
        self.conn
            .as_ref()
            .map_or(0, |m| i64::from(m.cost(rid, lid)))
    }

    /// Up to `k` distinct best full-run conversions via a parallel **list
    /// (k-best) Viterbi**. Index 0 is the 1-best (the exact path the plain
    /// Viterbi finds); the rest are the next-best whole-run conversions for
    /// the candidate bar. Empty for empty input. Fallback nodes keep raw kana.
    fn best_conversions(&self, kana: &str, k: usize) -> Vec<String> {
        let starts: Vec<usize> = kana.char_indices().map(|(i, _)| i).collect();
        let n = starts.len();
        if n == 0 || k == 0 {
            return Vec::new();
        }
        let byte = |c: usize| if c < n { starts[c] } else { kana.len() };

        // Nodes grouped by start char index (candidates + a single-char fallback).
        let mut nodes_at: Vec<Vec<Node>> = (0..n).map(|_| Vec::new()).collect();
        for i in 0..n {
            let jmax = (i + MAX_WORD_CHARS).min(n);
            for j in (i + 1)..=jmax {
                if let Some(cands) = self.table.get(&kana[byte(i)..byte(j)]) {
                    for c in cands {
                        nodes_at[i].push(Node {
                            end: j,
                            surface: c.surface.clone(),
                            cost: c.cost,
                            lid: c.lid,
                            rid: c.rid,
                        });
                    }
                }
            }
            nodes_at[i].push(Node {
                end: i + 1,
                surface: kana[byte(i)..byte(i + 1)].to_string(),
                cost: i16::try_from(FALLBACK_COST).unwrap_or(i16::MAX),
                lid: UNKNOWN_ID,
                rid: UNKNOWN_ID,
            });
        }

        // best[pos][rid] : the top-≤k `(cost, bp)` partial paths reaching
        // (pos, rid), sorted ascending. best[p] is finalised before p is
        // processed (all nodes ending at p start earlier), so `prev_rank`
        // into it is stable at backtrack.
        let mut best: Vec<HashMap<u16, Vec<(i64, usize)>>> =
            (0..=n).map(|_| HashMap::new()).collect();
        let mut bps: Vec<Bp> = Vec::new();
        best[0].insert(BOS_EOS_ID, vec![(0, usize::MAX)]); // BOS
        for p in 0..n {
            if best[p].is_empty() {
                continue;
            }
            let states: Vec<(u16, Vec<i64>)> = best[p]
                .iter()
                .map(|(&r, v)| (r, v.iter().map(|&(c, _)| c).collect()))
                .collect();
            for node in &nodes_at[p] {
                let word = if node.lid == UNKNOWN_ID {
                    FALLBACK_COST
                } else {
                    WORD_BASE + i64::from(node.cost)
                };
                for (prev_rid, prev_costs) in &states {
                    let conn = self.connect(*prev_rid, node.lid);
                    for (rank, &pc) in prev_costs.iter().enumerate() {
                        let nc = pc + word + conn;
                        let list = best[node.end].entry(node.rid).or_default();
                        let at = list.partition_point(|&(c, _)| c <= nc);
                        if at < k {
                            let bp = bps.len();
                            bps.push(Bp {
                                prev_pos: p,
                                prev_rid: *prev_rid,
                                prev_rank: rank,
                                surface: node.surface.clone(),
                            });
                            list.insert(at, (nc, bp));
                            list.truncate(k);
                        }
                    }
                }
            }
        }

        // Gather all end states' partial paths + the EOS connection, globally
        // rank, then backtrack each into a surface string (dedup, cap at k).
        let mut ends: Vec<(i64, usize)> = Vec::new();
        for (&rid, list) in &best[n] {
            let conn = self.connect(rid, BOS_EOS_ID);
            ends.extend(list.iter().map(|&(cost, bp)| (cost + conn, bp)));
        }
        ends.sort_by_key(|&(c, _)| c);

        let mut out: Vec<String> = Vec::new();
        for &(_, mut bp) in &ends {
            let mut surfaces = Vec::new();
            while bp != usize::MAX {
                let b = &bps[bp];
                surfaces.push(b.surface.clone());
                bp = best[b.prev_pos]
                    .get(&b.prev_rid)
                    .and_then(|l| l.get(b.prev_rank))
                    .map_or(usize::MAX, |&(_, i)| i);
            }
            surfaces.reverse();
            let s = surfaces.concat();
            if !out.contains(&s) {
                out.push(s);
                if out.len() >= k {
                    break;
                }
            }
        }
        out
    }
}

impl KanaDict for MozcKanaDict {
    fn lookup(&self, kana: &str, limit: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        // A whole-run dictionary entry wins first, keeping its alternatives
        // (日本 vs 二本, the katakana/kana renderings mozc ships) — the common
        // single-word case, where there's no context for the lattice to use.
        if let Some(v) = self.table.get(kana) {
            out.extend(v.iter().take(limit).map(|e| e.surface.clone()));
        }
        // Then the k-best full-run conversions (N-best). Each is surfaced
        // only when it's a real conversion (differs from the raw kana) not
        // already listed — an all-kana run with no dictionary word yields
        // the raw kana, which the composer already commits as-is.
        for conv in self.best_conversions(kana, limit) {
            if conv != kana && !out.contains(&conv) {
                out.push(conv);
            }
        }
        // User-history boost: stably raise surfaces the user has chosen for
        // this reading before (unlearned ones keep their frequency/context
        // order). Off unless `--learn-user-words` attached a store.
        if let Some((m, _)) = &self.learned {
            let store = m.lock().expect("learned store poisoned");
            if !store.is_empty() {
                out.sort_by_key(|s| std::cmp::Reverse(store.count(kana, s)));
            }
        }
        out.truncate(limit);
        out
    }

    fn record_selection(&self, reading: &str, surface: &str) {
        if let Some((m, path)) = &self.learned {
            let mut store = m.lock().expect("learned store poisoned");
            store.record(reading, surface);
            store.save(path);
        }
    }
}

/// The kana→kanji table a runtime install holds (`kana/mozc-kanji.bin`,
/// the `ja` pack; see [`crate::data_paths`]), with the mozc **connection
/// matrix** beside it (`kana/mozc-connection.bin`) attached; without the
/// matrix the dict converts by word cost alone. `None` → the caller types
/// kana through a [`NoopKanaDict`], with no kanji offered.
#[must_use]
pub fn load_kana() -> Option<MozcKanaDict> {
    let dict = load_kana_from_paths(&crate::data_paths::runtime_data_paths(
        "kana/mozc-kanji.bin",
    ))?;
    let cpaths = crate::data_paths::runtime_data_paths("kana/mozc-connection.bin");
    if let Some((path, c)) = crate::data_paths::read_first(&cpaths) {
        log::info!("kana: connection matrix from {}", path.display());
        return Some(dict.with_connection_bytes(&c));
    }
    Some(dict)
}

/// Path-explicit variant of [`load_kana`] (no env access) for tests.
#[must_use]
pub fn load_kana_from_paths(paths: &[std::path::PathBuf]) -> Option<MozcKanaDict> {
    let (path, bytes) = crate::data_paths::read_first(paths)?;
    match MozcKanaDict::from_bytes(&bytes) {
        Ok(d) => {
            log::info!("kana: loaded runtime mozc dict from {}", path.display());
            Some(d)
        }
        Err(e) => {
            log::warn!(
                "kana: runtime mozc dict {} failed to decode: {e}",
                path.display()
            );
            None
        }
    }
}

/// Romaji → kana composer.
pub struct KanaComposer<D: KanaDict = NoopKanaDict> {
    dict: D,
    /// Not-yet-matched romaji input.
    pending: String,
    /// Kana committed so far this composition (not yet sent to input-method).
    kana: String,
    candidates: Vec<String>,
}

impl Default for KanaComposer<NoopKanaDict> {
    fn default() -> Self {
        Self::new(NoopKanaDict)
    }
}

impl<D: KanaDict> KanaComposer<D> {
    /// Build with the given dict.
    pub fn new(dict: D) -> Self {
        Self {
            dict,
            pending: String::new(),
            kana: String::new(),
            candidates: Vec::new(),
        }
    }

    fn flush_table(&mut self) {
        while !self.pending.is_empty() {
            // `pending` is filtered at the call site to only contain ASCII
            // letters / `'` / `-`, so byte-indexing below is safe; an assert
            // guards a future maintainer who relaxes that filter without
            // thinking about UTF-8 boundaries.
            debug_assert!(
                self.pending.is_ascii(),
                "pending must be ASCII for byte indexing"
            );

            // "nn" disambiguation. The bare "nn"→ん entry in TABLE is too
            // greedy: after typing "konn" we'd commit ん immediately, then
            // "ya" → や, giving こんやく for "konnyaku" (user wanted
            // こんにゃく). Real IMEs (Mozc, Google Japanese) defer the
            // "nn" reduction by one keystroke so they can re-split as
            // ん + n[vowel]/ny[aiueo] when a palatal continuation arrives.
            //
            // Three cases here:
            //   (a) "nn" alone — defer; wait for next keystroke.
            //   (b) "nn" + [aiueo] / "nn" + y + [auo] — split as
            //       ん + n[…], so the second n joins the next syllable.
            //   (c) "nny" alone (3 chars, vowel hasn't arrived yet) —
            //       defer so we don't lock in the wrong split.
            //   anything else falls through to the table's "nn"→ん.
            if self.pending.starts_with("nn") {
                let after_nn = &self.pending[2..];
                let len_after = after_nn.len();
                if len_after == 0 {
                    // (a): defer. Finalised via finalize_n() on commit.
                    break;
                }
                if matches!(after_nn.as_bytes()[0], b'a' | b'i' | b'u' | b'e' | b'o') {
                    // (b1): "nn" + vowel — split.
                    self.kana.push('ん');
                    self.pending.drain(..1);
                    continue;
                }
                if after_nn.starts_with('y') {
                    if len_after >= 2 && matches!(after_nn.as_bytes()[1], b'a' | b'u' | b'o') {
                        // (b2): "nn" + y + vowel — split as ん + ny[auo].
                        self.kana.push('ん');
                        self.pending.drain(..1);
                        continue;
                    }
                    if len_after == 1 {
                        // (c): "nny" — wait for the vowel to disambiguate.
                        break;
                    }
                }
                // Fall through: e.g. "nnk", "nnt", "nn'", "nnn".
                // For "nnk"/"nnt"/"nn'", the table's "nn"→ん match is
                // correct. For "nnn" we eat the first "nn" and the
                // surviving "n" stays in pending for the next iteration.
            }

            // Direct longest match.
            if let Some((matched_len, kana)) = match_prefix(&self.pending) {
                self.kana.push_str(kana);
                self.pending.drain(..matched_len);
                continue;
            }
            // Sokuon: leading doubled consonant. "nn" is excluded both by
            // the n-in-vowel-list and by the disambiguation block above.
            if let Some(b) = self.pending.as_bytes().get(1).copied() {
                let a = self.pending.as_bytes()[0];
                if a == b
                    && a.is_ascii_alphabetic()
                    && !matches!(a, b'a' | b'i' | b'u' | b'e' | b'o' | b'n')
                {
                    self.kana.push('っ');
                    self.pending.drain(..1);
                    continue;
                }
            }
            // Lone n followed by a non-vowel, non-y, non-n consonant → ん.
            if self.pending.starts_with('n') && self.pending.len() >= 2 {
                let next = self.pending.as_bytes()[1];
                if !matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y' | b'n' | b'\'') {
                    self.kana.push('ん');
                    self.pending.drain(..1);
                    continue;
                }
            }
            // n' escape: emit ん, drop the apostrophe.
            if self.pending.starts_with("n'") {
                self.kana.push('ん');
                self.pending.drain(..2);
                continue;
            }
            // Could still be a prefix — wait for more input.
            if is_prefix(&self.pending) {
                break;
            }
            // Genuinely unmatched char — pass it through.
            let c = self.pending.remove(0);
            self.kana.push(c);
        }
    }

    /// Convert any leftover "n*" pending into ん at commit time. Pairs
    /// with the deferral in `flush_table`: while typing, "nn" / "nny" /
    /// "n" stay in pending so a palatal continuation can re-split them
    /// (`konnyaku` → こんにゃく); on space/enter the user has signalled
    /// no more chars are coming, so the deferred form collapses to ん.
    fn finalize_n(&mut self) {
        match self.pending.as_str() {
            "n" | "nn" => {
                self.kana.push('ん');
                self.pending.clear();
            }
            "nny" => {
                self.kana.push('ん');
                self.pending = "y".to_string();
            }
            _ => {}
        }
    }

    fn refresh_candidates(&mut self) {
        self.candidates = self.dict.lookup(&self.kana, 9);
    }

    fn preedit(&self) -> String {
        let mut s = self.kana.clone();
        s.push_str(&self.pending);
        s
    }
}

impl<D: KanaDict + 'static> Ime for KanaComposer<D> {
    fn start(&mut self) {
        self.pending.clear();
        self.kana.clear();
        self.candidates.clear();
    }
    fn feed_key(&mut self, ev: &KeyEvent) -> ImeResponse {
        if ev.text == "\u{0008}" {
            // Backspace: drop one unit from whichever side has data.
            if self.pending.is_empty() {
                self.kana.pop();
            } else {
                self.pending.pop();
            }
            self.refresh_candidates();
        } else if ev.text == " " || ev.text == "\n" {
            // Space/enter finalize; commit best candidate or raw kana.
            self.flush_table();
            // Deferred "n*" pending now resolves: no more keystrokes
            // are coming, so "nn" → ん etc.
            self.finalize_n();
            self.flush_table();
            if self.kana.is_empty() && self.pending.is_empty() {
                return ImeResponse::commit(ev.text.clone());
            }
            let out = if let Some(c) = self.candidates.first().cloned() {
                self.dict.record_selection(&self.kana, &c);
                c
            } else {
                let mut s = std::mem::take(&mut self.kana);
                s.push_str(&self.pending);
                s
            };
            self.pending.clear();
            self.kana.clear();
            self.candidates.clear();
            return ImeResponse::commit(out);
        } else if ev
            .text
            .chars()
            .all(|c| c.is_ascii_alphabetic() || c == '\'' || c == '-')
        {
            self.pending.push_str(&ev.text.to_lowercase());
            self.flush_table();
            self.refresh_candidates();
        } else {
            // Non-latin char — commit pending kana, then commit this char.
            self.flush_table();
            let mut out = std::mem::take(&mut self.kana);
            out.push_str(&self.pending);
            out.push_str(&ev.text);
            self.pending.clear();
            self.candidates.clear();
            return ImeResponse::commit(out);
        }
        let pre = self.preedit();
        ImeResponse {
            preedit: if pre.is_empty() {
                None
            } else {
                Some((pre.clone(), pre.len(), pre.len()))
            },
            commit: None,
            candidates: self.candidates.clone(),
            grab_keys: true,
        }
    }
    fn feed_candidate(&mut self, idx: usize) -> ImeResponse {
        let Some(c) = self.candidates.get(idx).cloned() else {
            return ImeResponse::none();
        };
        // Learn this reading → surface pick (no-op unless learning is on).
        self.dict.record_selection(&self.kana, &c);
        self.start();
        ImeResponse::commit(c)
    }
    fn cancel(&mut self) -> ImeResponse {
        self.start();
        ImeResponse::none()
    }
    fn finish(&mut self) -> ImeResponse {
        self.flush_table();
        if self.kana.is_empty() && self.pending.is_empty() {
            return ImeResponse::none();
        }
        let out = if let Some(c) = self.candidates.first().cloned() {
            self.dict.record_selection(&self.kana, &c);
            c
        } else {
            let mut s = std::mem::take(&mut self.kana);
            s.push_str(&self.pending);
            s
        };
        self.start();
        ImeResponse::commit(out)
    }
    fn is_composing(&self) -> bool {
        !self.pending.is_empty() || !self.kana.is_empty()
    }
}

/* --- romaji table ------------------------------------------------------- */

/// Exhaustive-but-compact table. Longest entries first so linear scan works.
/// Feel free to extend — this is the v0.1 MVP table (plain + y-palatals +
/// small vowels + standard sokuon-agnostic mappings). Dakuten/handakuten are
/// included (`ga`, `pa`, etc.). Tsu variants, small kana via `x*`/`l*`.
const TABLE: &[(&str, &str)] = &[
    // 4-char (longest sokuon-sensitive entries handled by duplicate-consonant rule, not here)
    ("kya", "きゃ"),
    ("kyu", "きゅ"),
    ("kyo", "きょ"),
    ("gya", "ぎゃ"),
    ("gyu", "ぎゅ"),
    ("gyo", "ぎょ"),
    ("sha", "しゃ"),
    ("shu", "しゅ"),
    ("sho", "しょ"),
    ("shi", "し"),
    ("cha", "ちゃ"),
    ("chu", "ちゅ"),
    ("cho", "ちょ"),
    ("chi", "ち"),
    ("nya", "にゃ"),
    ("nyu", "にゅ"),
    ("nyo", "にょ"),
    ("hya", "ひゃ"),
    ("hyu", "ひゅ"),
    ("hyo", "ひょ"),
    ("bya", "びゃ"),
    ("byu", "びゅ"),
    ("byo", "びょ"),
    ("pya", "ぴゃ"),
    ("pyu", "ぴゅ"),
    ("pyo", "ぴょ"),
    ("mya", "みゃ"),
    ("myu", "みゅ"),
    ("myo", "みょ"),
    ("rya", "りゃ"),
    ("ryu", "りゅ"),
    ("ryo", "りょ"),
    ("jya", "じゃ"),
    ("jyu", "じゅ"),
    ("jyo", "じょ"),
    ("tsu", "つ"),
    ("tsa", "つぁ"),
    ("tsi", "つぃ"),
    ("tse", "つぇ"),
    ("tso", "つぉ"),
    ("dzu", "づ"),
    ("ja", "じゃ"),
    ("ju", "じゅ"),
    ("jo", "じょ"),
    ("ji", "じ"),
    ("fa", "ふぁ"),
    ("fi", "ふぃ"),
    ("fu", "ふ"),
    ("fe", "ふぇ"),
    ("fo", "ふぉ"),
    ("va", "ゔぁ"),
    ("vi", "ゔぃ"),
    ("vu", "ゔ"),
    ("ve", "ゔぇ"),
    ("vo", "ゔぉ"),
    // 2-char
    ("ka", "か"),
    ("ki", "き"),
    ("ku", "く"),
    ("ke", "け"),
    ("ko", "こ"),
    ("ga", "が"),
    ("gi", "ぎ"),
    ("gu", "ぐ"),
    ("ge", "げ"),
    ("go", "ご"),
    ("sa", "さ"),
    ("si", "し"),
    ("su", "す"),
    ("se", "せ"),
    ("so", "そ"),
    ("za", "ざ"),
    ("zi", "じ"),
    ("zu", "ず"),
    ("ze", "ぜ"),
    ("zo", "ぞ"),
    ("ta", "た"),
    ("ti", "ち"),
    ("tu", "つ"),
    ("te", "て"),
    ("to", "と"),
    ("da", "だ"),
    ("di", "ぢ"),
    ("du", "づ"),
    ("de", "で"),
    ("do", "ど"),
    ("na", "な"),
    ("ni", "に"),
    ("nu", "ぬ"),
    ("ne", "ね"),
    ("no", "の"),
    ("ha", "は"),
    ("hi", "ひ"),
    ("hu", "ふ"),
    ("he", "へ"),
    ("ho", "ほ"),
    ("ba", "ば"),
    ("bi", "び"),
    ("bu", "ぶ"),
    ("be", "べ"),
    ("bo", "ぼ"),
    ("pa", "ぱ"),
    ("pi", "ぴ"),
    ("pu", "ぷ"),
    ("pe", "ぺ"),
    ("po", "ぽ"),
    ("ma", "ま"),
    ("mi", "み"),
    ("mu", "む"),
    ("me", "め"),
    ("mo", "も"),
    ("ya", "や"),
    ("yu", "ゆ"),
    ("yo", "よ"),
    ("ra", "ら"),
    ("ri", "り"),
    ("ru", "る"),
    ("re", "れ"),
    ("ro", "ろ"),
    ("wa", "わ"),
    ("wi", "ゐ"),
    ("we", "ゑ"),
    ("wo", "を"),
    ("xa", "ぁ"),
    ("xi", "ぃ"),
    ("xu", "ぅ"),
    ("xe", "ぇ"),
    ("xo", "ぉ"),
    ("la", "ぁ"),
    ("li", "ぃ"),
    ("lu", "ぅ"),
    ("le", "ぇ"),
    ("lo", "ぉ"),
    ("xy", "ゃ"),
    ("ly", "ゃ"),
    ("nn", "ん"),
    // 1-char vowels
    ("a", "あ"),
    ("i", "い"),
    ("u", "う"),
    ("e", "え"),
    ("o", "お"),
    // Long vowel marker
    ("-", "ー"),
];

/// Returns (consumed bytes, kana) for the longest romaji prefix of `s` that
/// matches the table. `None` when no entry fits.
fn match_prefix(s: &str) -> Option<(usize, &'static str)> {
    // Linear scan — TABLE is sorted roughly longest-first for correctness.
    let mut best: Option<(usize, &'static str)> = None;
    for (romaji, kana) in TABLE {
        if s.starts_with(romaji) {
            match best {
                Some((best_len, _)) if best_len >= romaji.len() => {}
                _ => best = Some((romaji.len(), kana)),
            }
        }
    }
    best
}

/// Is `s` a strict prefix of some romaji entry (meaning we should wait for
/// more input)?
fn is_prefix(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    TABLE.iter().any(|(r, _)| r.starts_with(s) && *r != s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type_in(seq: &str) -> String {
        let mut c = KanaComposer::default();
        for ch in seq.chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        c.preedit()
    }

    #[test]
    fn plain_vowels() {
        assert_eq!(type_in("aiueo"), "あいうえお");
    }
    #[test]
    fn palatal() {
        assert_eq!(type_in("kya"), "きゃ");
    }
    #[test]
    fn shi_chi() {
        assert_eq!(type_in("shichi"), "しち");
    }
    #[test]
    fn sokuon() {
        assert_eq!(type_in("tta"), "った");
    }
    #[test]
    fn sokuon_in_word() {
        assert_eq!(type_in("kitte"), "きって");
    }
    #[test]
    fn n_before_consonant() {
        assert_eq!(type_in("hon"), "ほn"); /* pending n */
    }
    /// `nn` is deferred during typing so a palatal continuation can
    /// re-split it (see `konnyaku_splits_nn_for_palatal`). The
    /// preedit therefore shows raw `nn` mid-typing; on space/enter
    /// `finalize_n` collapses it to ん, which is what the user sees
    /// in the committed text.
    #[test]
    fn n_finalizes_with_nn_via_space() {
        let mut c = KanaComposer::default();
        for ch in "honn".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        // Mid-typing preedit shows the deferred "nn" verbatim.
        assert_eq!(c.preedit(), "ほnn");
        let r = c.feed_key(&KeyEvent {
            text: " ".into(),
            shift: false,
            time_ms: 0,
        });
        assert_eq!(r.commit.as_deref(), Some("ほん"));
    }
    /// Eager "nn" followed by another consonant — collapses without
    /// deferral because there's no palatal continuation possible.
    #[test]
    fn nn_before_consonant_eagerly_collapses() {
        // "ginnsui" → "ぎん" + "sui" partial. Preedit shows ぎんs at
        // 4 chars and ぎんすい at 6.
        let mut c = KanaComposer::default();
        for ch in "ginnsui".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        assert_eq!(c.preedit(), "ぎんすい");
    }
    #[test]
    fn n_apostrophe() {
        assert_eq!(type_in("kon'ya"), "こんや");
    }
    /// "konnyaku" → こんにゃく. Without the nn-deferral rule, the
    /// "nn"→ん entry consumes the second n before "ny+a" arrives,
    /// producing the wrong こんやく. Tests both the mid-typing
    /// disambiguation and the final commit.
    #[test]
    fn konnyaku_splits_nn_for_palatal() {
        let mut c = KanaComposer::default();
        for ch in "konnyaku".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        assert_eq!(c.preedit(), "こんにゃく");
    }
    /// "anna" → あんな. The second n must combine with the next
    /// vowel rather than getting eaten by the eager "nn" reduction.
    #[test]
    fn anna_splits_nn_for_vowel() {
        let mut c = KanaComposer::default();
        for ch in "anna".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        assert_eq!(c.preedit(), "あんな");
    }

    #[test]
    fn space_commits_kana() {
        let mut c = KanaComposer::default();
        for ch in "kitte".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        let r = c.feed_key(&KeyEvent {
            text: " ".into(),
            shift: false,
            time_ms: 0,
        });
        assert_eq!(r.commit.unwrap(), "きって");
    }

    /// The `ja` pack's dictionary with its connection matrix, as
    /// `make fetch-lang` installs it.
    fn real_dict() -> MozcKanaDict {
        let dir = crate::data_paths::checkout_data_dir();
        let d = load_kana_from_paths(&[dir.join("kana/mozc-kanji.bin")])
            .expect("the ja pack's mozc dict loads");
        let conn =
            std::fs::read(dir.join("kana/mozc-connection.bin")).expect("the connection matrix");
        d.with_connection_bytes(&conn)
    }

    #[test]
    fn runtime_mozc_loads_from_disk() {
        let asset = crate::data_paths::checkout_data_dir().join("kana/mozc-kanji.bin");
        let d = load_kana_from_paths(&[asset]).expect("runtime mozc dict loads");
        assert!(
            !d.lookup("にほん", 3).is_empty(),
            "runtime mozc dict must cover にほん"
        );
    }

    #[test]
    fn the_packs_mozc_covers_nihon() {
        let d = real_dict();
        assert!(!d.is_empty());
        let cands = d.lookup("にほん", 9);
        assert!(cands.iter().any(|c| c == "日本"), "cands: {cands:?}");
    }

    #[test]
    fn the_packs_mozc_covers_konnichiwa() {
        // Real mozc data prefers the kana / katakana renderings of
        // konnichiwa over the kanji `今日は`; both are valid IME
        // outputs. Accept any non-self candidate so the test is
        // robust across mozc dataset upgrades.
        let d = real_dict();
        let cands = d.lookup("こんにちは", 9);
        assert!(!cands.is_empty(), "no candidates for こんにちは");
        assert!(
            cands.iter().any(|c| c == "今日は" || c == "コンニチハ"),
            "expected kanji (今日は) or katakana (コンニチハ); got {cands:?}",
        );
    }

    #[test]
    fn composer_with_mozc_dict_proposes_kanji() {
        // Type one extra char after "nihonn" to force the deferred
        // "nn" → ん to resolve mid-typing (since nn-disambiguation
        // looks at the next char). A non-letter does the trick by
        // landing in the "passthrough" path of feed_key, but a
        // simpler approach is the user's normal IME flow: typing the
        // word then hitting space, which finalises pending and looks
        // up candidates against the resulting kana.
        let d = real_dict();
        let mut c = KanaComposer::new(d);
        for ch in "nihonn".chars() {
            c.feed_key(&KeyEvent {
                text: ch.to_string(),
                shift: false,
                time_ms: 0,
            });
        }
        // Force resolution by querying candidates for the kana the
        // composer would commit on space. flush+finalize is what the
        // space path does internally; mirror it here without
        // actually committing so we can inspect candidates.
        c.flush_table();
        c.finalize_n();
        c.flush_table();
        c.refresh_candidates();
        assert!(
            c.candidates.iter().any(|cand| cand == "日本"),
            "candidates after nihonn (post-finalize): {:?}",
            c.candidates,
        );
    }

    /// A synthetic dict entry (cost 0, generic POS) for the lattice tests.
    fn ke(surface: &str) -> KanjiEntry {
        KanjiEntry {
            surface: surface.to_string(),
            cost: 0,
            lid: 0,
            rid: 0,
        }
    }
    fn dict(pairs: &[(&str, &[&str])]) -> MozcKanaDict {
        let mut table = BTreeMap::new();
        for (r, surfaces) in pairs {
            table.insert((*r).to_string(), surfaces.iter().map(|s| ke(s)).collect());
        }
        MozcKanaDict {
            table,
            conn: None,
            learned: None,
        }
    }

    #[test]
    fn kana_dict_viterbi_segments_full_run() {
        let d = dict(&[("にほん", &["日本"]), ("ご", &["語"])]);
        assert_eq!(d.lookup("にほん", 9), vec!["日本".to_string()]);
        // The phrase is segmented AND *every* segment converted — the win
        // over greedy longest-prefix, which stranded ご as kana (日本ご).
        assert!(
            d.lookup("にほんご", 9).contains(&"日本語".to_string()),
            "got {:?}",
            d.lookup("にほんご", 9)
        );
        // A convertible head + unconvertible tail keeps the tail as kana.
        let d2 = dict(&[("にほん", &["日本"])]);
        assert_eq!(d2.lookup("にほんこ", 9), vec!["日本こ".to_string()]);
        // An all-kana run with no dictionary word stays unconverted (→ the
        // composer commits the raw kana).
        assert_eq!(d2.lookup("あいう", 9), Vec::<String>::new());
    }

    #[test]
    fn learning_boosts_and_persists_the_chosen_surface() {
        let tmp =
            std::env::temp_dir().join(format!("ki-osk-kana-learn-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let mut table = BTreeMap::new();
        // はし: 箸 ranks first by default (synthetic order).
        table.insert("はし".to_string(), vec![ke("箸"), ke("端"), ke("橋")]);
        let d = MozcKanaDict {
            table: table.clone(),
            conn: None,
            learned: None,
        }
        .with_learning(tmp.clone());
        assert_eq!(d.lookup("はし", 3).first().map(String::as_str), Some("箸"));
        // The user picks 橋 twice (what the composer does on commit).
        d.record_selection("はし", "橋");
        d.record_selection("はし", "橋");
        assert_eq!(d.lookup("はし", 3).first().map(String::as_str), Some("橋"));
        // It persisted: a fresh dict loading the same file remembers it.
        let d2 = MozcKanaDict {
            table,
            conn: None,
            learned: None,
        }
        .with_learning(tmp.clone());
        assert_eq!(d2.lookup("はし", 3).first().map(String::as_str), Some("橋"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn nbest_returns_multiple_conversions() {
        // きょう has two kanji, so a phrase offers both full conversions in
        // ranked order (the candidate bar the user picks from).
        let d = dict(&[("きょう", &["今日", "京"]), ("は", &["は"])]);
        let got = d.lookup("きょうは", 5);
        assert!(got.contains(&"今日は".to_string()), "got {got:?}");
        assert!(got.contains(&"京は".to_string()), "got {got:?}");
        // 1-best (lowest cost / first-listed candidate) leads.
        assert_eq!(got.first().map(String::as_str), Some("今日は"));
    }

    #[test]
    fn viterbi_prefers_full_coverage_over_a_long_stranding_prefix() {
        // {あい, あいう, うえ}: greedy takes あいう then strands え. The
        // lattice picks あい+うえ — both words, whole run covered.
        let d = dict(&[("あい", &["愛"]), ("あいう", &["藍宇"]), ("うえ", &["上"])]);
        assert!(
            d.lookup("あいうえ", 9).contains(&"愛上".to_string()),
            "got {:?}",
            d.lookup("あいうえ", 9)
        );
    }

    #[test]
    fn connection_cost_changes_the_chosen_candidate() {
        // Two readings; the second reading わ has two candidates 和/は with
        // equal word cost. A connection matrix that makes 名詞(id 2)→助詞(id 3)
        // cheap but 名詞→名詞 expensive should pick the particle は after a
        // noun. Build a 4×4 matrix (ids 0..3) favouring rid=2 → lid=3.
        use crate::ime::kana::ConnectionBlob;
        let mut table = BTreeMap::new();
        // これ: a noun, rid=2.
        table.insert(
            "これ".to_string(),
            vec![KanjiEntry {
                surface: "此".to_string(),
                cost: 100,
                lid: 2,
                rid: 2,
            }],
        );
        // は: 和 (noun, lid=2) vs は (particle, lid=3), equal cost.
        table.insert(
            "は".to_string(),
            vec![
                KanjiEntry {
                    surface: "和".to_string(),
                    cost: 100,
                    lid: 2,
                    rid: 2,
                },
                KanjiEntry {
                    surface: "は".to_string(),
                    cost: 100,
                    lid: 3,
                    rid: 3,
                },
            ],
        );
        // 4×4 connection: cost[rid*4 + lid]. Make 2→3 cheap (0), 2→2 dear (900).
        let n = 4u16;
        let mut m = [500i16; 16];
        m[2 * 4 + 3] = 0; // noun → particle: natural
        m[2 * 4 + 2] = 900; // noun → noun: unlikely
        let flat: Vec<u8> = m.iter().flat_map(|c| c.to_le_bytes()).collect();
        let deflated = {
            use flate2::{Compression, write::ZlibEncoder};
            use std::io::Write as _;
            let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
            e.write_all(&flat).unwrap();
            e.finish().unwrap()
        };
        let blob = crate::asset_codec::encode(&ConnectionBlob { n, deflated }).unwrap();
        let d = MozcKanaDict {
            table,
            conn: None,
            learned: None,
        }
        .with_connection_bytes(&blob);
        assert!(d.has_connection());
        // これは → 此は ranks FIRST (particle chosen by the connection cost);
        // 此和 may still appear as a lower-ranked N-best alternative.
        let got = d.lookup("これは", 9);
        assert_eq!(got.first().map(String::as_str), Some("此は"), "got {got:?}");
    }
}
