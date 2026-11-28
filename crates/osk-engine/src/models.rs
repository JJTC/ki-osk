//! A language's models, as a layout uses them: its lexicon, or the seed
//! words without one; its n-gram tables; read as the variety the layout's
//! users write; with offensive words kept off the strip where asked. The
//! platform loads the files ([`Host`]); what is made of them is here.

use std::sync::Arc;

use osk_core::prediction::user_words::UserWords;
use osk_core::prediction::{
    Dictionary, MemoryDictionary, NgramModel, NgramRescorer, Rescorer, UsualForms, Variety,
    VarietyDictionary, VarietyRescorer,
};

use crate::LOG_TARGET;
use crate::config::Config;
use crate::host::Host;

/// Newtype so an `Arc<dyn Dictionary>` can be wrapped by
/// `FilteredDictionary`, which takes an owned `D: Dictionary`.
struct DictArc(Arc<dyn Dictionary + Send + Sync>);

impl Dictionary for DictArc {
    fn prefix(&self, prefix: &str, limit: usize) -> Vec<osk_core::prediction::LexiconEntry> {
        self.0.prefix(prefix, limit)
    }
    fn unigram(&self, word: &str) -> Option<f32> {
        self.0.unigram(word)
    }
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
    fn has_prefix(&self, prefix: &str) -> bool {
        self.0.has_prefix(prefix)
    }
    fn floor_log_prob(&self) -> Option<f32> {
        self.0.floor_log_prob()
    }
    fn typed_log_prob(&self, word: &str) -> Option<f32> {
        self.0.typed_log_prob(word)
    }
    fn glues_on(&self, word: &str) -> bool {
        self.0.glues_on(word)
    }
    fn respells(&self, typed: &str, other: &str) -> bool {
        self.0.respells(typed, other)
    }
    fn respelled(&self, word: &str) -> Option<&str> {
        self.0.respelled(word)
    }
}

/// How `lang` usually writes its words (`osk_core::prediction::forms`),
/// when prediction is on and its data has them.
pub(crate) fn forms_for(
    host: &mut dyn Host,
    lang: &str,
    config: &Config,
) -> Option<Arc<osk_core::prediction::UsualForms>> {
    if config.no_prediction {
        return None;
    }
    let forms = host.usual_forms(lang)?;
    log::info!(target: LOG_TARGET, "osk_daemon: {} usual forms for {lang}", forms.len());
    Some(Arc::new(forms))
}

/// A language's models, as a layout uses them ([`models_for`]).
pub(crate) struct Models {
    /// The dictionary; `None` under `--no-prediction`.
    pub(crate) dict: Option<Arc<dyn Dictionary + Send + Sync>>,
    /// The n-gram tables; empty under `--no-prediction`.
    pub(crate) rescorer: Arc<dyn Rescorer + Send + Sync>,
}

/// The dictionary and rescorer a layout should use: its language's, read
/// as the variety of it the layout's users write ([`variety_for`]),
/// honouring `--no-prediction` and `--filter-offensive`.
///
/// Every layout switch (the globe key, `DBus` `SetLayout`, the emoji
/// picker) assigns both through here, so that `--no-prediction` holds for
/// the dictionary and the rescorer alike at every call site. An empty rescorer costs nothing
/// and keeps the type non-optional for callers.
///
/// `dialect` is the layout's ([`osk_core::layout::LayoutDef::dialect`]).
pub(crate) fn models_for(
    host: &mut dyn Host,
    lang: &str,
    dialect: Option<&str>,
    config: &Config,
) -> Models {
    if config.no_prediction {
        return Models {
            dict: None,
            rescorer: Arc::new(NgramRescorer::empty()) as Arc<dyn Rescorer + Send + Sync>,
        };
    }
    let dict = build_dictionary_for(host, lang);
    models_with(host, lang, dialect, config, dict)
}

/// [`models_for`], the lexicon in hand: the rescorer beside it, both read
/// as the language's variety, and offensive words filtered.
fn models_with(
    host: &mut dyn Host,
    lang: &str,
    dialect: Option<&str>,
    config: &Config,
    dict: Arc<dyn Dictionary + Send + Sync>,
) -> Models {
    let mut dict = dict;
    let mut rescorer = build_rescorer_for(host, lang);
    if let Some(variety) = variety_for(host, lang, dialect, config, &*dict) {
        dict = Arc::new(VarietyDictionary::new(DictArc(dict), Arc::clone(&variety)))
            as Arc<dyn Dictionary + Send + Sync>;
        rescorer =
            Arc::new(VarietyRescorer::new(rescorer, variety)) as Arc<dyn Rescorer + Send + Sync>;
    }
    if !config.filter_offensive {
        return Models {
            dict: Some(dict),
            rescorer,
        };
    }
    // Wrap the DICTIONARY, not each display site. The strip is assigned
    // from seven places, and a glide and an autocorrection commit text
    // without going through any of them — but all of them ultimately ask
    // a `Dictionary` for words, so one wrapper covers every path and
    // covers a path added later without anyone remembering to. Outside
    // the variety's, so that a spelling it offers is filtered too.
    let Some(words) = host.offensive(lang) else {
        // Not quietly: an operator who passed the flag believes it is on.
        log::error!(target: LOG_TARGET,
            "osk_daemon: --filter-offensive is on, but no offensive-word list is \
             installed (the `offensive` pack): {lang} goes unfiltered"
        );
        return Models {
            dict: Some(dict),
            rescorer,
        };
    };
    log::info!(target: LOG_TARGET,
        "osk_daemon: --filter-offensive on; {} suppressed words for {lang}",
        words.len()
    );
    Models {
        dict: Some(Arc::new(osk_core::prediction::FilteredDictionary::new(
            DictArc(dict),
            words,
        )) as Arc<dyn Dictionary + Send + Sync>),
        rescorer,
    }
}

/// The region of the variety of `lang` that its models are read as: the
/// one `--dialect` names for the language, else the layout's `dialect`.
/// `--dialect en` names none: English as its lexicon has it.
pub(crate) fn dialect_region<'a>(
    lang: &str,
    dialect: Option<&'a str>,
    config: &'a Config,
) -> Option<&'a str> {
    match config
        .dialects
        .iter()
        .find(|tag| tag.split('-').next() == Some(lang))
    {
        Some(tag) => tag.split_once('-').map(|(_, region)| region),
        // A language typed too (`--languages en-GB`) names its variety
        // there, when it names one.
        None => config
            .languages
            .iter()
            .filter_map(|tag| tag.split_once('-'))
            .find(|(l, _)| *l == lang)
            .map(|(_, region)| region)
            .or(dialect),
    }
}

/// The variety of `lang` that its models are read as
/// ([`dialect_region`]), over its dialect flags and its `lexicon`, whose
/// spelling of a word the variety's borrows how common it is from. `None`
/// when no variety is named, or the language has no dialect flags.
fn variety_for(
    host: &mut dyn Host,
    lang: &str,
    dialect: Option<&str>,
    config: &Config,
    lexicon: &dyn Dictionary,
) -> Option<Arc<Variety>> {
    let region = dialect_region(lang, dialect, config)?;
    let Some(table) = host.dialects(lang) else {
        log::info!(target: LOG_TARGET, "osk_daemon: no dialect flags for {lang}; its words as its lexicon has them");
        return None;
    };
    let Some(variety) = Variety::new(lang, table, region, lexicon) else {
        log::warn!(target: LOG_TARGET, "osk_daemon: {lang} has no variety {region}; its words as its lexicon has them");
        return None;
    };
    log::info!(target: LOG_TARGET,
        "osk_daemon: prediction for {lang} reads as {}",
        variety.tag()
    );
    Some(Arc::new(variety))
}

/// How many languages are typed at once: a layout's own, and two more.
pub(crate) const MAX_LANGUAGES: usize = 3;

/// A language typed besides the layout's own ([`Config::languages`]).
pub(crate) struct Language {
    /// Its code (`da`).
    pub(crate) lang: String,
    /// Its lexicon, read as its variety, offensive words filtered.
    pub(crate) dict: Arc<dyn Dictionary + Send + Sync>,
    /// Its n-gram tables.
    pub(crate) rescorer: Arc<dyn Rescorer + Send + Sync>,
    /// How it usually writes its words.
    pub(crate) usual_forms: Option<Arc<UsualForms>>,
    /// What was learned in it.
    pub(crate) user_words: UserWords,
}

/// The languages typed besides `primary`, the layout's own: the first that
/// `config` names (`--languages`) that are not it, up to
/// [`MAX_LANGUAGES`] in all, and only those the platform has a lexicon
/// for, since without one the strip would offer another language's seed
/// words as theirs.
pub(crate) fn other_languages(
    host: &mut dyn Host,
    primary: &str,
    config: &Config,
) -> Vec<Language> {
    let mut out: Vec<Language> = Vec::new();
    if config.no_prediction {
        return out;
    }
    for tag in &config.languages {
        let lang = tag
            .split(['-', '_'])
            .next()
            .unwrap_or(tag)
            .to_ascii_lowercase();
        if lang == primary || out.iter().any(|l| l.lang == lang) {
            continue;
        }
        if out.len() + 1 >= MAX_LANGUAGES {
            log::warn!(
                target: LOG_TARGET,
                "osk_daemon: {lang} not typed: {MAX_LANGUAGES} languages already are"
            );
            continue;
        }
        let Some(lexicon) = host.lexicon(&lang) else {
            log::warn!(target: LOG_TARGET, "osk_daemon: no lexicon for {lang}; not typed");
            continue;
        };
        log::info!(target: LOG_TARGET, "osk_daemon: {lang} typed too");
        let dict = Arc::new(lexicon) as Arc<dyn Dictionary + Send + Sync>;
        let Models { dict, rescorer } = models_with(host, &lang, None, config, dict);
        let Some(dict) = dict else { continue };
        let usual_forms = forms_for(host, &lang, config);
        let user_words = if config.learn_user_words {
            host.learned_words(&lang).unwrap_or_default()
        } else {
            UserWords::default()
        };
        out.push(Language {
            lang,
            dict,
            rescorer,
            usual_forms,
            user_words,
        });
    }
    out
}

/// The dictionary for `lang`: its pack's lexicon, the FST the
/// language-content repository's `build-predict` produced. A language with
/// none installed has an empty one, and no suggestions — not another
/// language's words.
pub(crate) fn build_dictionary_for(
    host: &mut dyn Host,
    lang: &str,
) -> Arc<dyn Dictionary + Send + Sync> {
    if let Some(fst) = host.lexicon(lang) {
        log::info!(target: LOG_TARGET, "osk_daemon: prediction dict for {lang} = installed FST");
        Arc::new(fst) as Arc<dyn Dictionary + Send + Sync>
    } else {
        log::info!(target: LOG_TARGET, "osk_daemon: prediction dict for {lang} = none installed");
        Arc::new(MemoryDictionary::new()) as Arc<dyn Dictionary + Send + Sync>
    }
}

/// N-gram model for `lang`, from the host ([`Host::ngrams`]: an installed
/// table). Falls back to an empty model, which degrades cleanly to
/// unigram-only ranking.
pub(crate) fn build_ngram_for(host: &mut dyn Host, lang: &str) -> NgramModel {
    if let Some(m) = host.ngrams(lang) {
        log::info!(target: LOG_TARGET,
            "osk_daemon: ngram model for {lang} ready ({} bigrams, {} trigrams)",
            m.bigram_len(),
            m.trigram_len(),
        );
        m
    } else {
        log::debug!(target: LOG_TARGET, "osk_daemon: ngram model for {lang} not available; using empty");
        NgramModel::empty()
    }
}

/// Per-language rescorer used by `refresh_suggestions`: the n-gram
/// tables for `lang`. The rescorer this returns is wrapped by
/// `SuggestionEngine`, which multiplies its output by
/// `weights.context`.
pub(crate) fn build_rescorer_for(
    host: &mut dyn Host,
    lang: &str,
) -> Arc<dyn Rescorer + Send + Sync> {
    Arc::new(NgramRescorer::new(build_ngram_for(host, lang))) as Arc<dyn Rescorer + Send + Sync>
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NullHost;

    // ---- models_for: the --no-prediction gate and the variety ----------

    #[test]
    fn no_prediction_drops_the_dictionary_and_empties_the_rescorer() {
        // These two sit side by side and were NOT both guarded: the
        // dictionary honoured `--no-prediction` while the rescorer beside
        // it did not, so every layout switch still loaded a full n-gram
        // model under a flag that is supposed to turn prediction off.
        // Asserted as a pair on purpose.
        let config = Config {
            no_prediction: true,
            ..Config::default()
        };
        let models = models_for(&mut NullHost, "en", None, &config);
        assert!(models.dict.is_none());
        // The rescorer stays non-optional for callers, so "off" means an
        // empty one rather than `None`. "Empty" has to mean *expresses no
        // preference*: `rescore` returns one score per candidate, so a
        // loaded model would separate these three and reorder the strip.
        let r = models.rescorer;
        let scores = r.rescore(&["the"], "the ", &["quick", "quiet", "zzzz"]);
        assert_eq!(scores.len(), 3, "one score per candidate");
        assert!(
            scores
                .windows(2)
                .all(|w| (w[0] - w[1]).abs() < f32::EPSILON),
            "an empty rescorer must rank nothing above anything: {scores:?}"
        );
    }

    #[test]
    fn the_gate_does_not_depend_on_the_language() {
        // `--no-prediction` is global; a per-language escape
        // would reintroduce the load it exists to prevent.
        let config = Config {
            no_prediction: true,
            ..Config::default()
        };
        for lang in ["en", "de", "zh", "xx-nonexistent"] {
            assert!(
                models_for(&mut NullHost, lang, None, &config)
                    .dict
                    .is_none(),
                "{lang}"
            );
        }
    }

    #[test]
    fn dialect_names_each_languages_variety_over_the_layouts() {
        let config = Config {
            dialects: vec!["en-AU".into(), "pt".into()],
            ..Config::default()
        };
        // The flag's, over the layout's; the layout's for a language the
        // flag does not name; none for one it names alone.
        assert_eq!(dialect_region("en", Some("GB"), &config), Some("AU"));
        assert_eq!(dialect_region("es", Some("ES"), &config), Some("ES"));
        assert_eq!(dialect_region("pt", Some("BR"), &config), None);
        assert_eq!(
            dialect_region("en", Some("GB"), &Config::default()),
            Some("GB")
        );
        assert_eq!(dialect_region("en", None, &Config::default()), None);
    }
}
