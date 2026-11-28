//! The shipped CC-CEDICT bundle must put the characters people actually
//! type in the slots the panel actually shows.
//!
//! Candidates are ranked by frequency (`build-pinyin --freq`), not by
//! CC-CEDICT's order, which is close to Unicode codepoint order and puts
//! archaic variants ahead of everyday characters (`ni` would offer 伱 伲
//! before 你). The panel shows three candidates, so the everyday character
//! must be among them. The tests ask for single syllables, where the
//! ranking is the whole answer.

use osk_core::ime::pinyin::{PinyinDict as _, load_pinyin_from_paths};

/// Load the committed bundle. **Panics if it is missing**, deliberately.
///
/// The bundle is fetched (`make fetch-lang`), not committed, so "not
/// there" is a state that actually happens, and a skip would turn this
/// test into a silent pass. Fail loudly instead; the message says the fix.
fn dict() -> osk_core::ime::pinyin::CedictPinyinDict {
    let path = osk_core::data_paths::checkout_data_dir().join("pinyin/cedict.bin");
    load_pinyin_from_paths(std::slice::from_ref(&path)).unwrap_or_else(|| {
        panic!(
            "{} is missing or failed to decode.\n\
             The language data is probably not fetched: make fetch-lang",
            path.display()
        )
    })
}

/// How many candidates the panel actually renders.
const VISIBLE: usize = 3;

#[test]
fn the_commonest_characters_are_reachable_in_the_visible_slots() {
    let d = dict();
    // The top of any Chinese frequency list. If these are not reachable,
    // single-character Pinyin input does not work.
    for (syllable, want) in [
        ("de", "的"),
        ("shi", "是"),
        ("wo", "我"),
        ("ni", "你"),
        ("hao", "好"),
        ("bu", "不"),
        ("le", "了"),
        ("zai", "在"),
        ("you", "有"),
        ("ta", "他"),
        ("zhong", "中"),
        ("ren", "人"),
    ] {
        let cands = d.lookup(&[syllable], VISIBLE);
        assert!(
            cands.iter().any(|c| c == want),
            "{syllable:?} -> {cands:?} does not offer {want:?} in the {VISIBLE} visible slots"
        );
    }
}

#[test]
fn candidates_are_not_repeated() {
    let d = dict();
    // CC-CEDICT lists a surface once per sense, so 好 appeared twice and
    // 中 three times — repeats that spend the panel's three slots saying
    // the same thing.
    for syllable in ["de", "shi", "wo", "ni", "hao", "zhong", "yi", "li"] {
        let cands = d.lookup(&[syllable], 9);
        let mut uniq = cands.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(
            uniq.len(),
            cands.len(),
            "{syllable:?} has duplicate candidates: {cands:?}"
        );
    }
}

#[test]
fn multi_syllable_words_still_resolve() {
    let d = dict();
    // The full dictionary, not the ~200-entry curated seed: these are
    // ordinary words that a seed bundle would not carry. Guards against
    // someone "fixing" the ranking by shipping the seed instead.
    for (syllables, want) in [
        (vec!["ni", "hao"], "你好"),
        (vec!["tu", "shu", "guan"], "图书馆"),
        (vec!["ji", "suan", "ji"], "计算机"),
        (vec!["dian", "zi", "you", "jian"], "电子邮件"),
    ] {
        let cands = d.lookup(&syllables, VISIBLE);
        assert!(
            cands.iter().any(|c| c == want),
            "{syllables:?} -> {cands:?} does not offer {want:?}"
        );
    }
}

/* --- Zhuyin and Jyutping ------------------------------------------------ */

/// The same claim for the two Traditional-Chinese IMEs.
///
/// Both bundles are built with `--freq` (see the module docs). Without it the order is
/// length-then-input — roughly codepoint order — and these assertions
/// fail, which is the point: a big dictionary ranked badly is no more
/// typeable than a small one.
#[test]
fn the_traditional_imes_rank_the_commonest_characters_first() {
    for (rel, cases) in [
        (
            "zhuyin/cedict.bin",
            &[
                ("ㄉㄜ", "的"),
                ("ㄕ", "是"),
                ("ㄅㄨ", "不"),
                ("ㄨㄛ", "我"),
                ("ㄋㄧ", "你"),
            ][..],
        ),
        (
            "jyutping/cedict.bin",
            &[
                ("dik", "的"),
                ("si", "是"),
                ("bat", "不"),
                ("ngo", "我"),
                ("nei", "你"),
            ][..],
        ),
    ] {
        let p = osk_core::data_paths::checkout_data_dir().join(rel);
        let d = load_pinyin_from_paths(std::slice::from_ref(&p))
            .unwrap_or_else(|| panic!("{rel} missing — run `make fetch-lang`"));
        for (key, want) in cases {
            let got = d.lookup(&[key], VISIBLE);
            assert!(
                got.iter().any(|c| c == want),
                "{rel}: `{key}` does not offer {want} in the {VISIBLE} visible slots: {got:?}"
            );
        }
    }
}

/// Traditional, not Simplified — these two IMEs exist for Taiwan and
/// Hong Kong. A builder pointed at CC-CEDICT's Simplified column would
/// still produce a large, plausible-looking bundle.
#[test]
fn the_traditional_imes_return_traditional_forms() {
    for (rel, key, want) in [
        ("zhuyin/cedict.bin", "ㄓㄨㄥㄍㄨㄛ", "中國"),
        ("jyutping/cedict.bin", "gwongdungwaa", "廣東話"),
    ] {
        let p = osk_core::data_paths::checkout_data_dir().join(rel);
        let d = load_pinyin_from_paths(std::slice::from_ref(&p)).expect("bundle loads");
        let got = d.lookup(&[key], VISIBLE);
        assert!(
            got.iter().any(|c| c == want),
            "{rel}: `{key}` should offer the Traditional {want}, got {got:?}"
        );
    }
}
