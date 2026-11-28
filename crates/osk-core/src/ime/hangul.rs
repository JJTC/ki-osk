//! Korean 2-set (두벌식) Hangul composer.
//!
//! Implements the Unicode Hangul syllable algorithm (precomposed syllables at
//! U+AC00..U+D7A3, with L/V/T decomposition) directly — no libhangul.
//!
//! The layout feeds us compatibility-jamo codepoints (U+3131..U+318E). We
//! track up to one pending syllable, and commit it as soon as composition
//! cannot continue (vowel after L+V+T splits; consonant after L+V+T commits;
//! space / punctuation / finish commits immediately).
//!
//! Compound rules implemented:
//!   - Compound vowels: ㅘ ㅙ ㅚ ㅝ ㅞ ㅟ ㅢ
//!   - Compound finals: ㄳ ㄵ ㄶ ㄺ ㄻ ㄼ ㄽ ㄾ ㄿ ㅀ ㅄ
//!
//! Backspace decomposes: T-compound → T-base; L+V+T → L+V; L+V → L; L → ∅.

use super::{Ime, ImeResponse, KeyEvent};

/// Per-syllable state. Indices reference the L/V/T tables defined below.
#[derive(Debug, Default, Copy, Clone)]
struct Syllable {
    l: Option<u8>,
    v: Option<u8>,
    t: Option<u8>,
}

impl Syllable {
    fn is_empty(self) -> bool {
        self.l.is_none() && self.v.is_none() && self.t.is_none()
    }

    /// Render the current state as a string — either a precomposed syllable
    /// (when L+V present) or a bare compatibility jamo (L only).
    fn render(self) -> String {
        if let (Some(l), Some(v)) = (self.l, self.v) {
            let t = self.t.unwrap_or(0);
            let code = 0xAC00 + u32::from(l) * 588 + u32::from(v) * 28 + u32::from(t);
            char::from_u32(code).map_or_else(String::new, |c| c.to_string())
        } else if let Some(l) = self.l {
            char::from_u32(0x1100 + u32::from(l))
                .and_then(|_| COMPAT_CHOSEONG.get(l as usize).copied())
                .map_or_else(String::new, |c| c.to_string())
        } else {
            String::new()
        }
    }
}

/// The composer. Holds at most one in-progress syllable.
#[derive(Debug, Default)]
pub struct HangulComposer {
    cur: Syllable,
}

impl HangulComposer {
    /// Fresh composer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one compatibility-jamo codepoint. Returns (committed text to
    /// emit, new preedit). `committed` is the text that should flow out via
    /// `commit_string`; `preedit` is the new preedit display.
    fn feed_jamo(&mut self, jamo: char) -> (String, String) {
        let mut committed = String::new();

        if let Some(v_idx) = compat_to_v(jamo) {
            match (self.cur.l, self.cur.v, self.cur.t) {
                (None, None, None) => {
                    // Bare vowel — commit as-is, skip composition.
                    return (jamo.to_string(), String::new());
                }
                (Some(_), None, None) => {
                    self.cur.v = Some(v_idx);
                }
                (Some(_), Some(v0), None) => {
                    if let Some(combined) = combine_v(v0, v_idx) {
                        self.cur.v = Some(combined);
                    } else {
                        // Commit current L+V, start new syllable with
                        // standalone vowel.
                        committed.push_str(&self.cur.render());
                        self.cur = Syllable::default();
                        return (committed + &jamo.to_string(), String::new());
                    }
                }
                (Some(_), Some(_), Some(t)) => {
                    // The final consonant detaches and becomes the L of the
                    // new syllable with the incoming vowel.
                    if let Some((split, new_l)) = split_t_for_new_syllable(t) {
                        let old_t_kept = split;
                        let mut committed_syl = self.cur;
                        committed_syl.t = old_t_kept; // keep compound head if any
                        committed.push_str(&committed_syl.render());
                        self.cur = Syllable {
                            l: Some(new_l),
                            v: Some(v_idx),
                            t: None,
                        };
                    } else {
                        committed.push_str(&self.cur.render());
                        self.cur = Syllable {
                            l: None,
                            v: Some(v_idx),
                            t: None,
                        };
                    }
                }
                (None, Some(_), _) | (None | Some(_), None, Some(_)) => {
                    committed.push_str(&self.cur.render());
                    self.cur = Syllable::default();
                    return (committed + &jamo.to_string(), String::new());
                }
            }
        } else if let Some(l_idx) = compat_to_l(jamo) {
            match (self.cur.l, self.cur.v, self.cur.t) {
                (None, None, None) => {
                    self.cur.l = Some(l_idx);
                }
                (Some(_), None, None) => {
                    // Consonant before vowel — commit the first, start again.
                    committed.push_str(&self.cur.render());
                    self.cur = Syllable {
                        l: Some(l_idx),
                        v: None,
                        t: None,
                    };
                }
                (Some(_), Some(_), None) => {
                    if let Some(t_idx) = l_to_t(l_idx) {
                        self.cur.t = Some(t_idx);
                    } else {
                        committed.push_str(&self.cur.render());
                        self.cur = Syllable {
                            l: Some(l_idx),
                            v: None,
                            t: None,
                        };
                    }
                }
                (Some(_), Some(_), Some(t0)) => {
                    if let Some(t_combined) = l_to_t(l_idx).and_then(|t1| combine_t(t0, t1)) {
                        self.cur.t = Some(t_combined);
                    } else {
                        committed.push_str(&self.cur.render());
                        self.cur = Syllable {
                            l: Some(l_idx),
                            v: None,
                            t: None,
                        };
                    }
                }
                (None, Some(_), _) | (None | Some(_), None, Some(_)) => {
                    committed.push_str(&self.cur.render());
                    self.cur = Syllable {
                        l: Some(l_idx),
                        v: None,
                        t: None,
                    };
                }
            }
        } else {
            // Non-jamo (punctuation, space, digit). Commit pending, pass char
            // through.
            committed.push_str(&self.cur.render());
            self.cur = Syllable::default();
            return (committed + &jamo.to_string(), String::new());
        }

        (committed, self.cur.render())
    }

    /// Drop the last added jamo from the current syllable. Returns the new
    /// preedit; does not emit a commit. Returns `None` if nothing to pop.
    fn backspace(&mut self) -> Option<String> {
        if self.cur.is_empty() {
            return None;
        }
        if let Some(t) = self.cur.t {
            if let Some(base) = decompose_t(t) {
                self.cur.t = Some(base);
            } else {
                self.cur.t = None;
            }
        } else if self.cur.v.is_some() {
            if let Some(v) = self.cur.v
                && let Some(base) = decompose_v(v)
            {
                self.cur.v = Some(base);
                return Some(self.cur.render());
            }
            self.cur.v = None;
        } else {
            self.cur.l = None;
        }
        Some(self.cur.render())
    }
}

impl Ime for HangulComposer {
    fn start(&mut self) {
        self.cur = Syllable::default();
    }

    fn feed_key(&mut self, ev: &KeyEvent) -> ImeResponse {
        // We accept single-char compat-jamo inputs, or multi-char sequences
        // (take the last char — layouts sometimes emit jamo with markers).
        let Some(c) = ev.text.chars().next_back() else {
            return ImeResponse::none();
        };
        if c == '\u{0008}'
        /* backspace sentinel */
        {
            return match self.backspace() {
                Some(pre) if pre.is_empty() => ImeResponse::none(),
                Some(pre) => ImeResponse::preedit(pre),
                None => ImeResponse::none(),
            };
        }
        let (committed, preedit) = self.feed_jamo(c);
        ImeResponse {
            commit: if committed.is_empty() {
                None
            } else {
                Some(committed)
            },
            preedit: if preedit.is_empty() {
                None
            } else {
                Some((preedit.clone(), preedit.len(), preedit.len()))
            },
            candidates: Vec::new(),
            grab_keys: true,
        }
    }

    fn feed_candidate(&mut self, _idx: usize) -> ImeResponse {
        // Hangul doesn't have a candidate bar — committing directly is the
        // whole model.
        self.finish()
    }

    fn cancel(&mut self) -> ImeResponse {
        self.cur = Syllable::default();
        ImeResponse::none()
    }

    fn finish(&mut self) -> ImeResponse {
        let text = self.cur.render();
        self.cur = Syllable::default();
        if text.is_empty() {
            ImeResponse::none()
        } else {
            ImeResponse::commit(text)
        }
    }

    fn is_composing(&self) -> bool {
        !self.cur.is_empty()
    }
}

/* --- tables ------------------------------------------------------------- */

/// Modern choseong in order (matches Unicode syllable L index).
const CHOSEONG_COUNT: usize = 19;
const COMPAT_CHOSEONG: [char; CHOSEONG_COUNT] = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ',
    'ㅌ', 'ㅍ', 'ㅎ',
];
const COMPAT_JUNGSEONG: [char; 21] = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ',
    'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ',
];
const COMPAT_JONGSEONG: [char; 27] = [
    'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ',
    'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

fn compat_to_l(c: char) -> Option<u8> {
    COMPAT_CHOSEONG
        .iter()
        .position(|&x| x == c)
        .and_then(|i| u8::try_from(i).ok())
}
fn compat_to_v(c: char) -> Option<u8> {
    COMPAT_JUNGSEONG
        .iter()
        .position(|&x| x == c)
        .and_then(|i| u8::try_from(i).ok())
}
/// Map compat-jamo consonant to jongseong index (1-based, 0 reserved for none).
fn l_to_t(l: u8) -> Option<u8> {
    let ch = *COMPAT_CHOSEONG.get(l as usize)?;
    COMPAT_JONGSEONG
        .iter()
        .position(|&x| x == ch)
        .and_then(|i| u8::try_from(i + 1).ok())
}

/// Compound vowels: (first, second) → combined jungseong index.
fn combine_v(a: u8, b: u8) -> Option<u8> {
    let pair = (
        *COMPAT_JUNGSEONG.get(a as usize)?,
        *COMPAT_JUNGSEONG.get(b as usize)?,
    );
    let out = match pair {
        ('ㅗ', 'ㅏ') => 'ㅘ',
        ('ㅗ', 'ㅐ') => 'ㅙ',
        ('ㅗ', 'ㅣ') => 'ㅚ',
        ('ㅜ', 'ㅓ') => 'ㅝ',
        ('ㅜ', 'ㅔ') => 'ㅞ',
        ('ㅜ', 'ㅣ') => 'ㅟ',
        ('ㅡ', 'ㅣ') => 'ㅢ',
        _ => return None,
    };
    COMPAT_JUNGSEONG
        .iter()
        .position(|&x| x == out)
        .and_then(|i| u8::try_from(i).ok())
}

/// Compound finals. `a` and `b` are 1-based jongseong indices (0 means
/// "no final"); `checked_sub` guards against ever indexing the table at
/// an invalid slot. Returning None on bad input falls back to "no
/// composition" — the caller commits the syllable as-is.
fn combine_t(a: u8, b: u8) -> Option<u8> {
    let ai = a.checked_sub(1)? as usize;
    let bi = b.checked_sub(1)? as usize;
    let pair = (*COMPAT_JONGSEONG.get(ai)?, *COMPAT_JONGSEONG.get(bi)?);
    let out = match pair {
        ('ㄱ', 'ㅅ') => 'ㄳ',
        ('ㄴ', 'ㅈ') => 'ㄵ',
        ('ㄴ', 'ㅎ') => 'ㄶ',
        ('ㄹ', 'ㄱ') => 'ㄺ',
        ('ㄹ', 'ㅁ') => 'ㄻ',
        ('ㄹ', 'ㅂ') => 'ㄼ',
        ('ㄹ', 'ㅅ') => 'ㄽ',
        ('ㄹ', 'ㅌ') => 'ㄾ',
        ('ㄹ', 'ㅍ') => 'ㄿ',
        ('ㄹ', 'ㅎ') => 'ㅀ',
        ('ㅂ', 'ㅅ') => 'ㅄ',
        _ => return None,
    };
    COMPAT_JONGSEONG
        .iter()
        .position(|&x| x == out)
        .and_then(|i| u8::try_from(i + 1).ok())
}

/// When a vowel comes after L+V+T, the jongseong splits: its tail becomes the
/// initial of the new syllable. For compound finals, the head stays with the
/// old syllable; for simple finals, the full letter moves.
/// Returns (`kept_T_for_old_syllable`, `L_of_new_syllable`).
fn split_t_for_new_syllable(t: u8) -> Option<(Option<u8>, u8)> {
    let ti = t.checked_sub(1)? as usize;
    let jong = COMPAT_JONGSEONG.get(ti)?;
    // Compound finals — keep head, move tail.
    let (head, tail) = match jong {
        'ㄳ' => ('ㄱ', 'ㅅ'),
        'ㄵ' => ('ㄴ', 'ㅈ'),
        'ㄶ' => ('ㄴ', 'ㅎ'),
        'ㄺ' => ('ㄹ', 'ㄱ'),
        'ㄻ' => ('ㄹ', 'ㅁ'),
        'ㄼ' => ('ㄹ', 'ㅂ'),
        'ㄽ' => ('ㄹ', 'ㅅ'),
        'ㄾ' => ('ㄹ', 'ㅌ'),
        'ㄿ' => ('ㄹ', 'ㅍ'),
        'ㅀ' => ('ㄹ', 'ㅎ'),
        'ㅄ' => ('ㅂ', 'ㅅ'),
        _ => {
            let new_l = u8::try_from(COMPAT_CHOSEONG.iter().position(|&x| x == *jong)?).ok()?;
            return Some((None, new_l));
        }
    };
    let kept_t = Some(u8::try_from(COMPAT_JONGSEONG.iter().position(|&x| x == head)? + 1).ok()?);
    let new_l = u8::try_from(COMPAT_CHOSEONG.iter().position(|&x| x == tail)?).ok()?;
    Some((kept_t, new_l))
}

fn decompose_v(v: u8) -> Option<u8> {
    let vowel = *COMPAT_JUNGSEONG.get(v as usize)?;
    let base = match vowel {
        'ㅘ' | 'ㅙ' | 'ㅚ' => 'ㅗ',
        'ㅝ' | 'ㅞ' | 'ㅟ' => 'ㅜ',
        'ㅢ' => 'ㅡ',
        _ => return None,
    };
    COMPAT_JUNGSEONG
        .iter()
        .position(|&x| x == base)
        .and_then(|i| u8::try_from(i).ok())
}

fn decompose_t(t: u8) -> Option<u8> {
    let ti = t.checked_sub(1)? as usize;
    let jong = *COMPAT_JONGSEONG.get(ti)?;
    let base = match jong {
        'ㄳ' => 'ㄱ',
        'ㄵ' | 'ㄶ' => 'ㄴ',
        'ㄺ' | 'ㄻ' | 'ㄼ' | 'ㄽ' | 'ㄾ' | 'ㄿ' | 'ㅀ' => 'ㄹ',
        'ㅄ' => 'ㅂ',
        _ => return None,
    };
    COMPAT_JONGSEONG
        .iter()
        .position(|&x| x == base)
        .and_then(|i| u8::try_from(i + 1).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(s: &str) -> KeyEvent {
        KeyEvent {
            text: s.into(),
            shift: false,
            time_ms: 0,
        }
    }

    fn type_seq(seq: &[&str]) -> (String, String) {
        let mut h = HangulComposer::new();
        let mut committed = String::new();
        let mut preedit = String::new();
        for s in seq {
            let r = h.feed_key(&key(s));
            if let Some(c) = r.commit {
                committed.push_str(&c);
            }
            preedit = r.preedit.map_or_default(|(t, _, _)| t);
        }
        let fin = h.finish();
        if let Some(c) = fin.commit {
            committed.push_str(&c);
            preedit.clear();
        }
        (committed, preedit)
    }

    #[test]
    fn gaga() {
        assert_eq!(type_seq(&["ㄱ", "ㅏ"]).0, "가");
    }
    #[test]
    fn gag_then_a_splits() {
        // 가ㅂ then 아 → 갑 + 아? Actually in 2-set: ㄱㅏㅂㅏ → 가 + 바. Standard algorithm.
        assert_eq!(type_seq(&["ㄱ", "ㅏ", "ㅂ", "ㅏ"]).0, "가바");
    }
    #[test]
    fn double_final_then_vowel_splits_tail() {
        // ㅇㅏㄴㅎㅏ → 안하 (ㄶ splits: head ㄴ stays, tail ㅎ moves)
        assert_eq!(type_seq(&["ㅇ", "ㅏ", "ㄴ", "ㅎ", "ㅏ"]).0, "안하");
    }
    #[test]
    fn compound_vowel() {
        // ㄱ ㅗ ㅏ ㅈ ㅏ → 과자 (ㅗ+ㅏ=ㅘ)
        assert_eq!(type_seq(&["ㄱ", "ㅗ", "ㅏ", "ㅈ", "ㅏ"]).0, "과자");
    }
    #[test]
    fn backspace_shrinks_syllable() {
        let mut h = HangulComposer::new();
        h.feed_key(&key("ㅇ"));
        h.feed_key(&key("ㅏ"));
        h.feed_key(&key("ㄴ"));
        // Now preedit is 안
        let r = h.feed_key(&KeyEvent {
            text: "\u{0008}".into(),
            shift: false,
            time_ms: 0,
        });
        assert_eq!(r.preedit.unwrap().0, "아");
    }
    #[test]
    fn bare_vowel_commits_standalone() {
        let (c, _p) = type_seq(&["ㅏ"]);
        assert_eq!(c, "ㅏ");
    }
    #[test]
    fn non_jamo_passthrough() {
        let (c, _p) = type_seq(&["ㄱ", "ㅏ", " "]);
        assert_eq!(c, "가 ");
    }
}
