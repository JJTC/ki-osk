//! Bigram + trigram re-ranking.
//!
//! At runtime we hold:
//!   - `vocab`: word → id (u32)
//!   - `bigram`: (w_{-1}, w) → log P(w | w_{-1})
//!   - `trigram`: (w_{-2}, w_{-1}, w) → log P(w | w_{-2}, w_{-1})
//!
//! The rescorer ranks with these by stupid backoff
//! ([`super::rescorer::Rescorer::conditional`]).

/// The n-gram model. Its definition and encoding live in `osk-data`,
/// shared with the builder that writes the tables.
pub use osk_data::ngram::NgramModel;

/// Where the installed `.ngram.bin` table for `lang` is looked for: the
/// installed `predict/<lang>.ngram.bin` ([`crate::data_paths`]), as the
/// lexicon is. First hit wins; a miss leaves the language with its
/// lexicon alone. Missing files don't warn — absence is the default.
/// Malformed files log at `warn` and fall through.
fn runtime_ngram_paths(lang: &str) -> Vec<std::path::PathBuf> {
    crate::data_paths::runtime_data_paths(&format!("predict/{lang}.ngram.bin"))
}

/// Resolve the n-gram model for `lang` from the installed packs (see
/// `runtime_ngram_paths`). Returns `None` when none is installed or it
/// does not decode.
#[must_use]
pub fn load_ngram_for_lang(lang: &str) -> Option<NgramModel> {
    load_ngram_from_paths(lang, &runtime_ngram_paths(lang))
}

/// Same behaviour as [`load_ngram_for_lang`] but takes the search
/// paths explicitly. The public entry point derives paths from env
/// vars; tests wire this directly so they don't need to mutate
/// process-global state (which is `unsafe` in edition 2024 and
/// forbidden by this crate's `forbid(unsafe_code)`).
#[must_use]
pub fn load_ngram_from_paths(lang: &str, paths: &[std::path::PathBuf]) -> Option<NgramModel> {
    for path in paths {
        match std::fs::read(path) {
            Ok(bytes) => match NgramModel::from_bytes(&bytes) {
                Ok(m) => {
                    log::info!(
                        "prediction: loaded runtime ngram {lang} from {} ({} bigrams, {} trigrams)",
                        path.display(),
                        m.bigram_len(),
                        m.trigram_len(),
                    );
                    return Some(m);
                }
                Err(e) => {
                    log::warn!(
                        "prediction: runtime ngram {} failed to decode: {e}",
                        path.display(),
                    );
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Default case; not worth a log line.
            }
            Err(e) => {
                log::warn!("prediction: read {} failed: {e}", path.display());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `predict/<lang>.ngram.bin` of the packs `make fetch-lang`
    /// installs.
    fn installed(lang: &str) -> Option<NgramModel> {
        let dir = crate::data_paths::checkout_data_dir().join("predict");
        load_ngram_from_paths(lang, &[dir.join(format!("{lang}.ngram.bin"))])
    }

    #[test]
    fn every_installed_ngram_loads() {
        for lang in ["en", "de", "fr", "es", "it", "nl", "pt", "sv", "pl"] {
            let m = installed(lang).unwrap_or_else(|| panic!("{lang} ngram failed to decode"));
            assert!(m.bigram_len() > 0, "{lang}: no bigrams");
            assert!(m.trigram_len() > 0, "{lang}: no trigrams");
        }
    }

    #[test]
    fn runtime_loader_reads_the_file_it_is_given() {
        // Write a distinctive NgramModel to a scratch dir and point
        // the path-aware loader at it. It should return OUR model.
        let mut custom = NgramModel::empty();
        custom.add_bigram("marker", "unique", -0.42);
        let bytes = custom.to_bytes().unwrap();

        let tmp = std::env::temp_dir().join(format!("ki-osk-ngram-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("en.ngram.bin");
        std::fs::write(&path, &bytes).unwrap();

        let loaded = load_ngram_from_paths("en", &[path]).expect("runtime model loads");
        let score = loaded.score("unique", &["marker"]);
        assert!(
            (score - -0.42).abs() < 1e-5,
            "expected our custom bigram score, got {score}",
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn runtime_loader_has_nothing_when_nothing_is_installed() {
        // Nothing is built in: no file, no table.
        let fake = vec![std::path::PathBuf::from(
            "/nonexistent/ki-osk-test-xyz/en.ngram.bin",
        )];
        assert!(load_ngram_from_paths("en", &fake).is_none());
    }

    #[test]
    fn en_ngram_captures_common_bigram() {
        // "thank you" is overwhelmingly common in the English corpus,
        // so its bigram score should beat the unknown-word floor by a
        // wide margin.
        let m = installed("en").expect("en ngram loads");
        let s = m.score("you", &["thank"]);
        assert!(s > m.unk_log_prob, "thank→you should beat unk (got {s})");
    }
}
