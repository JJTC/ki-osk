//! The text rules: what typing a key does to the text before the caret
//! beyond typing it (the space a strip word left giving way to the
//! punctuation typed next, French spacing), and where autocorrect acts
//! besides space. They are the language data's `rules/all.weir` and
//! `rules/<lang>.weir`, Weir-style ([`osk_data::rules`]), the `rules`
//! pack, read where the language packs are installed
//! ([`crate::data_paths`]).

use std::path::{Path, PathBuf};

pub use osk_data::rules::{AUTO_SPACE, Edit, RuleFile, Rules};

/// The rules in force for `lang` (a layout's prediction language, if it
/// has one): its own file first, then every language's. Empty, so that
/// keys type what they say and nothing more, when there are none or they
/// do not parse.
#[must_use]
pub fn rules_for_lang(lang: Option<&str>) -> Rules {
    rules(lang, &|rel| crate::data_paths::runtime_data_paths(rel))
}

/// [`rules_for_lang`] from an install tree at `dir` (no env access).
#[must_use]
pub fn rules_for_lang_from(dir: &Path, lang: Option<&str>) -> Rules {
    rules(lang, &|rel| vec![dir.join(rel)])
}

fn rules(lang: Option<&str>, paths: &dyn Fn(&str) -> Vec<PathBuf>) -> Rules {
    let files: Vec<RuleFile> = lang
        .filter(|l| *l != "all")
        .and_then(|l| read_file(l, paths))
        .into_iter()
        .chain(read_file("all", paths))
        .collect();
    Rules::new(files).unwrap_or_else(|e| {
        log::warn!("text rules: {e}");
        Rules::default()
    })
}

/// `rules/<name>.weir`, where it is installed.
fn read_file(name: &str, paths: &dyn Fn(&str) -> Vec<PathBuf>) -> Option<RuleFile> {
    let rel = format!("rules/{name}.weir");
    let (path, bytes) = crate::data_paths::read_first(&paths(&rel))?;
    let parsed = String::from_utf8(bytes)
        .map_err(|e| e.to_string())
        .and_then(|s| RuleFile::parse(&rel, &s).map_err(|e| e.to_string()));
    parsed
        .map_err(|e| log::warn!("text rules: {} is not read: {e}", path.display()))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `rules` pack, as `make fetch-lang` installs it.
    fn rules_for(lang: Option<&str>) -> Rules {
        rules_for_lang_from(&crate::data_paths::checkout_data_dir(), lang)
    }

    #[test]
    fn a_languages_rules_come_before_every_languages() {
        // French keeps the space before `?`, as a narrow no-break one.
        let fr = rules_for(Some("fr"));
        let e = fr.typed("Bonjour ", true, "?").expect("a rule");
        assert_eq!((e.delete, e.insert.as_str()), (1, "\u{202F}? "));
        // Elsewhere it gives way.
        let en = rules_for(Some("en"));
        let e = en.typed("Hello ", true, "?").expect("a rule");
        assert_eq!((e.delete, e.insert.as_str(), e.auto_space), (1, "? ", true));
        assert!(en.corrects("teh", ","));
        // A layout without a language has every language's.
        assert_eq!(rules_for(None).len(), rules_for(Some("xx")).len());
    }
}
