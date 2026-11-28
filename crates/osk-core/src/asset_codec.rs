//! The binary-asset encoding, re-exported from `osk-data`.
//!
//! The format — the `KIOS` header, the postcard body and the asset types
//! — is owned by the `osk-data` crate in the language-content repository.
//! Its builders write the files through it and this crate reads them
//! through it, so a decoder cannot quietly disagree with its encoder.
//! See `osk_data::codec` for the encoding and its rationale.

pub use osk_data::codec::{Error, MAGIC, VERSION, decode, encode};

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode **every `.bin` of the pinned release** with the shipping
    /// configuration.
    ///
    /// A decoder configured
    /// differently from the encoder does not crash: `load_pinyin` and
    /// friends return `None`, the keyboard degrades — the language has no
    /// suggestions — and nothing else in the suite would notice. So every
    /// file `make fetch-lang` installs is decoded here, not a sample.
    #[test]
    fn every_committed_asset_decodes() {
        use std::collections::BTreeMap;

        let root = crate::data_paths::checkout_data_dir();
        let mut checked = 0;
        let mut dirs = vec![root.clone()];
        while let Some(dir) = dirs.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    // A language-content checkout linked here (the data
                    // repository's refresh does that to test new data) is
                    // a cargo workspace; its build output and git
                    // metadata are not assets.
                    let skip = matches!(
                        path.file_name().and_then(|n| n.to_str()),
                        Some("target" | ".git" | "dist")
                    );
                    if !skip {
                        dirs.push(path);
                    }
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("bin") {
                    continue;
                }
                let bytes = std::fs::read(&path).expect("asset readable");
                let name = path.strip_prefix(&root).unwrap_or(&path).to_owned();
                let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let parent = path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("");

                // Decode as the type its loader expects. An unrecognised
                // asset fails rather than being skipped, so a new kind of
                // `.bin` cannot slip past this guard unnoticed.
                match (parent, stem) {
                    (_, s) if s.ends_with(".ngram.bin") => {
                        let m = crate::prediction::ngram::NgramModel::from_bytes(&bytes)
                            .unwrap_or_else(|e| panic!("{}: {e}", name.display()));
                        assert!(
                            m.bigram_len() > 0 || m.trigram_len() > 0,
                            "{}: decoded but empty — a wrong config can yield a plausible \
                             empty model rather than an error",
                            name.display()
                        );
                    }
                    (_, s) if s.ends_with(".dialects.bin") => {
                        let lang = s.trim_end_matches(".dialects.bin");
                        let d = crate::prediction::dialects::Dialects::from_bytes(&bytes)
                            .unwrap_or_else(|e| panic!("{}: {e}", name.display()));
                        let problems = d.problems(lang);
                        assert!(problems.is_empty(), "{}: {problems:?}", name.display());
                        assert!(
                            !d.groups.is_empty(),
                            "{}: decoded to a table of no spellings",
                            name.display()
                        );
                    }
                    ("pinyin" | "zhuyin" | "jyutping", _) => {
                        let t: BTreeMap<String, Vec<String>> =
                            decode(&bytes).unwrap_or_else(|e| panic!("{}: {e}", name.display()));
                        assert!(
                            !t.is_empty(),
                            "{}: decoded to an empty table",
                            name.display()
                        );
                    }
                    ("kana", "mozc-kanji.bin") => {
                        let d = crate::ime::kana::MozcKanaDict::from_bytes(&bytes)
                            .unwrap_or_else(|e| panic!("{}: {e}", name.display()));
                        assert!(
                            !d.is_empty(),
                            "{}: decoded to an empty dict",
                            name.display()
                        );
                    }
                    ("kana", "mozc-connection.bin") => {
                        // The connection matrix decodes to a deflated
                        // blob; its own loader inflates it.
                        let _: crate::ime::kana::ConnectionBlob =
                            decode(&bytes).unwrap_or_else(|e| panic!("{}: {e}", name.display()));
                    }
                    _ => panic!(
                        "{}: no decode rule for this asset — add one rather than \
                         letting it go unchecked",
                        name.display()
                    ),
                }
                checked += 1;
            }
        }
        assert!(
            checked >= 50,
            "expected the full committed asset set, decoded {checked}"
        );
    }
}
