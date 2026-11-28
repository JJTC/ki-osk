//! Swipe (glide) typing: turn a gesture path into a word candidate.
//!
//! Approach (avoiding the patent-encumbered SHARK2):
//!
//!   1. Reduce the path to a **visited-keys** sequence: start + end key, plus
//!      corners (sharp direction changes) in between.
//!   2. From the dictionary, enumerate words whose letter sequence contains
//!      the visited keys as an **ordered subsequence** (with the first and
//!      last letters pinned to start/end).
//!   3. Score each candidate by `dictionary log-probability × geometry
//!      fit`, where geometry fit sums, over the candidate's letters, the
//!      min distance from each letter's on-screen centre to any sampled
//!      point on the path. Lower fit-distance → higher score.
//!   4. Return top-K.
//!
//! This is the only swipe-aware code in the crate. Key positions come from a
//! caller-supplied `KeyGrid`; letters come from the dictionary's `prefix`
//! (with an empty prefix iterator we walk the whole lexicon — or, more
//! practically, only short-list candidates whose first letter matches the
//! start key).

use crate::gesture::swipe::SwipePath;
use crate::prediction::{Dictionary, LexiconEntry};

/// A 2-D point in surface coordinates.
#[derive(Debug, Copy, Clone)]
pub struct Pt {
    /// x
    pub x: f32,
    /// y
    pub y: f32,
}

impl Pt {
    /// Euclidean distance to another point.
    #[must_use]
    pub fn dist(self, other: Pt) -> f32 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

/// Maps a letter (`'a'..='z'`) to the key centre on the currently-drawn
/// keyboard. Provided by the renderer or tests.
pub trait KeyGrid {
    /// Return centre of the key whose label is `letter`, or `None` if the
    /// layout doesn't include it.
    fn center(&self, letter: char) -> Option<Pt>;
}

/// Scored word returned by the matcher.
#[derive(Debug, Clone)]
pub struct SwipeCandidate {
    /// The word.
    pub word: String,
    /// Combined log-probability + geometry score (higher = better).
    pub score: f32,
}

/// Minimum direction change (degrees) for a path vertex to count as a
/// deliberately-visited key. Tuned against `tests/swipe_accuracy.rs`: 45°
/// let glide wobble register as corners and hurt robustness; 65° keeps
/// the intended keys while ignoring the noise.
const CORNER_ANGLE_DEG: f32 = 65.0;

/// Match the path to the top-N words.
pub fn match_swipe<D, G>(path: &SwipePath, grid: &G, dict: &D, limit: usize) -> Vec<SwipeCandidate>
where
    D: Dictionary + ?Sized,
    G: KeyGrid + ?Sized,
{
    let (Some(first), Some(last)) = (path.points.first(), path.points.last()) else {
        return Vec::new();
    };
    if path.points.len() < 2 {
        return Vec::new();
    }

    let start_letter = nearest_letter(
        grid,
        Pt {
            x: first.x,
            y: first.y,
        },
    );
    let end_letter = nearest_letter(
        grid,
        Pt {
            x: last.x,
            y: last.y,
        },
    );
    let Some(start_letter) = start_letter else {
        return Vec::new();
    };
    let Some(end_letter) = end_letter else {
        return Vec::new();
    };

    let mut visited: Vec<char> = vec![start_letter];
    // Only count fairly sharp direction changes as "visited" keys. A low
    // threshold turns the natural wobble of a fast glide into spurious
    // corners, which then poison the ordered-subsequence filter and drop
    // the intended word entirely (measured in tests/swipe_accuracy.rs).
    for idx in path.corners(CORNER_ANGLE_DEG) {
        let p = path.points[idx];
        if let Some(l) = nearest_letter(grid, Pt { x: p.x, y: p.y })
            && Some(&l) != visited.last()
        {
            visited.push(l);
        }
    }
    if visited.last() != Some(&end_letter) {
        visited.push(end_letter);
    }

    let prefix: String = visited
        .first()
        .map_or_default(std::string::ToString::to_string);
    let pool = dict.prefix(&prefix, 500);
    let mut scored: Vec<SwipeCandidate> = pool
        .into_iter()
        .filter(|LexiconEntry { word, .. }| {
            word.ends_with(end_letter) && contains_subseq(word, &visited)
        })
        .map(|LexiconEntry { word, log_prob }| {
            let fit = fit_distance(&word, grid, path);
            let score = log_prob - 0.01 * fit;
            SwipeCandidate { word, score }
        })
        .collect();
    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    scored.truncate(limit);
    scored
}

fn nearest_letter<G: KeyGrid + ?Sized>(grid: &G, p: Pt) -> Option<char> {
    let mut best: Option<(char, f32)> = None;
    for c in b'a'..=b'z' {
        let ch = c as char;
        if let Some(centre) = grid.center(ch) {
            let d = centre.dist(p);
            if best.is_none_or(|(_, best_d)| d < best_d) {
                best = Some((ch, d));
            }
        }
    }
    best.map(|(c, _)| c)
}

/// Does `s` contain `seq` as an ordered subsequence?
fn contains_subseq(s: &str, seq: &[char]) -> bool {
    let mut it = s.chars();
    for &c in seq {
        let mut found = false;
        for sc in it.by_ref() {
            if sc == c {
                found = true;
                break;
            }
        }
        if !found {
            return false;
        }
    }
    true
}

fn fit_distance<G: KeyGrid + ?Sized>(word: &str, grid: &G, path: &SwipePath) -> f32 {
    let mut total = 0.0_f32;
    for c in word.chars() {
        let Some(centre) = grid.center(c) else {
            continue;
        };
        let min = path
            .points
            .iter()
            .map(|p| (p.x - centre.x).hypot(p.y - centre.y))
            .fold(f32::INFINITY, f32::min);
        if min.is_finite() {
            total += min;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gesture::swipe::SwipePoint;
    use crate::prediction::MemoryDictionary;

    struct FakeGrid;
    impl KeyGrid for FakeGrid {
        #[allow(clippy::cast_precision_loss)] // toy 6-wide grid; coords are tiny
        fn center(&self, letter: char) -> Option<Pt> {
            // Very small cartoon keyboard: 'a'..'z' placed on a 6-wide grid.
            let idx = (letter as u32).checked_sub('a' as u32)? as usize;
            let (row, col) = (idx / 6, idx % 6);
            Some(Pt {
                x: col as f32 * 40.0,
                y: row as f32 * 40.0,
            })
        }
    }

    #[test]
    fn subseq_matches_contain_visited() {
        assert!(contains_subseq("hello", &['h', 'l', 'o']));
        assert!(!contains_subseq("hello", &['o', 'l']));
    }

    #[test]
    fn simple_swipe_produces_candidate() {
        let mut d = MemoryDictionary::new();
        d.insert("hello", -0.5);
        d.insert("help", -1.0);

        // Pretend the user swiped from 'h' through 'e','l','l' to 'o'.
        let mut path = SwipePath::new(0);
        for c in ['h', 'e', 'l', 'l', 'o'] {
            let Pt { x, y } = FakeGrid.center(c).unwrap();
            path.push(SwipePoint { x, y, t_ms: 0 });
        }
        let out = match_swipe(&path, &FakeGrid, &d, 3);
        assert!(!out.is_empty());
        assert_eq!(out[0].word, "hello");
    }
}
