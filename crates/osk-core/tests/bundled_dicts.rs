//! The committed CJK dictionaries must be the FULL bundles, not the
//! tiny curated seeds.
//!
//! `make cjk-assets-seed` (in the language-content repository) rebuilds
//! `pinyin/cedict.bin` and `kana/mozc-kanji.bin` from ~150-headword
//! seeds embedded in that repository's builders. It exists so a machine with no network
//! can still produce a working dictionary, and it **overwrites the full
//! bundles in place** — 86 400 Pinyin keys become ~150, and 80 000 kana
//! readings become 191.
//!
//! Committing that would gut CJK input while looking like an ordinary
//! two-file diff, and little else catches it: `pinyin_ranking.rs` passes
//! on the seed, which holds the commonest characters. The target asks for
//! `CONFIRM=yes`; this test guards the commit.

use osk_core::ime::kana::load_kana_from_paths;
use osk_core::ime::pinyin::load_pinyin_from_paths;

/// Well above any seed (~150–200 entries) and well below the real
/// bundles (86 400 / 80 000). A downgrade lands orders of magnitude
/// below this; a legitimate re-build with different filters stays orders
/// of magnitude above. If this ever fires, the fix is to rebuild the
/// bundle — **not** to lower the number.
const FULL_BUNDLE_FLOOR: usize = 10_000;

/// `rel` in the pinned release, as `make fetch-lang` installs it.
fn path(rel: &str) -> std::path::PathBuf {
    osk_core::data_paths::checkout_data_dir().join(rel)
}

#[test]
fn the_committed_pinyin_bundle_is_the_full_one() {
    let d = load_pinyin_from_paths(&[path("pinyin/cedict.bin")])
        .unwrap_or_else(|| panic!("pinyin/cedict.bin missing — run `make fetch-lang`"));
    assert!(
        d.len() >= FULL_BUNDLE_FLOOR,
        "pinyin/cedict.bin has only {} keys. The full CC-CEDICT bundle has ~86 400; \
         the curated seed has ~150. This looks like `make cjk-assets-seed` output \
         committed by accident — rebuild with `make cjk-assets`.",
        d.len()
    );
}

#[test]
fn the_committed_kana_bundle_is_the_full_one() {
    let d = load_kana_from_paths(&[path("kana/mozc-kanji.bin")])
        .unwrap_or_else(|| panic!("kana/mozc-kanji.bin missing — run `make fetch-lang`"));
    assert!(
        d.len() >= FULL_BUNDLE_FLOOR,
        "kana/mozc-kanji.bin has only {} readings. The full mozc bundle has 80 000; \
         the curated seed has 191. This looks like `make cjk-assets-seed` output \
         committed by accident — rebuild with `make cjk-assets`.",
        d.len()
    );
}

/// Zhuyin and Jyutping are full bundles too.
#[test]
fn the_committed_traditional_bundles_are_the_full_ones() {
    for (rel, source) in [
        ("zhuyin/cedict.bin", "`build-zhuyin --cedict <CC-CEDICT>`"),
        (
            "jyutping/cedict.bin",
            "`build-jyutping --canto <CC-Canto readings>`",
        ),
    ] {
        let d = load_pinyin_from_paths(&[path(rel)])
            .unwrap_or_else(|| panic!("{rel} missing or failed to decode"));
        assert!(
            d.len() >= FULL_BUNDLE_FLOOR,
            "{rel} has only {} keys — that is the ~150-key seed. Rebuild with {source}.",
            d.len()
        );
    }
}
