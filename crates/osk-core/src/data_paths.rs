//! Runtime search paths for installed data files: everything a language
//! needs — its layouts, its dictionaries and prediction tables, its
//! composer's tables, the emoji and offensive-word data. All of it is
//! ki-osk-lang-content's, released as language packs and installed beside
//! the keyboard (in `/usr/share/ki-osk/` on a kiosk); none is compiled
//! in. A language with nothing installed has no suggestions, and a layout
//! that is not installed is not in the catalog.
//!
//! Search order, first hit wins:
//!
//! 1. `$KI_OSK_DATA_DIR/<subpath>` — admin / test override; several
//!    directories, separated as `PATH`'s are, the first winning: a
//!    platform's own packs over the ones it ships (the Android keyboard's
//!    downloads over its APK's).
//! 2. `$XDG_DATA_HOME/ki-osk/<subpath>` — per-user
//!    (`~/.local/share/ki-osk/` when `XDG_DATA_HOME` is unset).
//! 3. Each entry of `$XDG_DATA_DIRS/ki-osk/<subpath>`.
//! 4. `/usr/share/ki-osk/<subpath>` — system-wide install.
//!
//! Install layout (a pack's files at their paths, `toolbox lang install`;
//! ki-osk-wayland's `make dist-data` and DEPLOY.md):
//!
//! ```text
//! /usr/share/ki-osk/
//! ├── layouts/<id>.json           # keyboard layouts (layout::loader)
//! ├── predict/<lang>.fst          # unigram FSTs
//! ├── predict/<lang>.ngram.bin    # bigram/trigram tables
//! ├── pinyin/cedict.bin           # CC-CEDICT, and the Pinyin tables
//! ├── kana/mozc-kanji.bin         # mozc-derived kana→kanji
//! ├── rules/<lang>.weir           # text rules
//! ├── emoji/catalogue.json        # the emoji search
//! ├── offensive/<lang>.txt        # for --filter-offensive
//! └── packs/<id>.json, NOTICES.md # what is installed, and its licences
//! ```

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// The directories `$KI_OSK_DATA_DIR` names, the first the most important.
#[must_use]
pub fn override_dirs() -> Vec<PathBuf> {
    std::env::var_os("KI_OSK_DATA_DIR").map_or_else(Vec::new, |v| split_dirs(&v))
}

/// One directory, or several separated as `PATH`'s are; none empty.
fn split_dirs(value: &OsStr) -> Vec<PathBuf> {
    std::env::split_paths(value)
        .filter(|p| !p.as_os_str().is_empty())
        .collect()
}

/// Build the search list for `subpath` (e.g. `"pinyin/cedict.bin"`).
/// Missing files are the normal case — callers try each in order and
/// fall through silently on `NotFound`.
#[must_use]
pub fn runtime_data_paths(subpath: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = override_dirs()
        .into_iter()
        .map(|dir| dir.join(subpath))
        .collect();
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        paths.push(PathBuf::from(xdg).join("ki-osk").join(subpath));
    } else if let Ok(home) = std::env::var("HOME") {
        paths.push(
            PathBuf::from(home)
                .join(".local/share/ki-osk")
                .join(subpath),
        );
    }
    if let Ok(dirs) = std::env::var("XDG_DATA_DIRS") {
        for dir in dirs.split(':').filter(|d| !d.is_empty()) {
            paths.push(PathBuf::from(dir).join("ki-osk").join(subpath));
        }
    }
    let usr = PathBuf::from("/usr/share/ki-osk").join(subpath);
    if !paths.contains(&usr) {
        paths.push(usr);
    }
    paths
}

/// The data a checkout's tests and tools read: `$KI_OSK_DATA_DIR` when set
/// (its first directory), else the packs `make fetch-lang` installs into
/// the workspace's `lang/`
/// (the release `lang.lock` pins). Not a runtime path: a keyboard finds
/// its data through [`runtime_data_paths`].
#[must_use]
pub fn checkout_data_dir() -> PathBuf {
    override_dirs()
        .into_iter()
        .next()
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lang"))
}

/// Read the first existing file from `paths`. `NotFound` entries are
/// skipped silently (absence is the default); other IO errors log at
/// `warn` and are skipped too. Returns the winning path alongside the
/// bytes so callers can log their source.
#[must_use]
pub fn read_first(paths: &[PathBuf]) -> Option<(PathBuf, Vec<u8>)> {
    for path in paths {
        match std::fs::read(path) {
            Ok(bytes) => return Some((path.clone(), bytes)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                log::warn!("data_paths: read {} failed: {e}", path.display());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_override_names_one_directory_or_several() {
        assert_eq!(split_dirs(OsStr::new("/a")), [PathBuf::from("/a")]);
        assert_eq!(
            split_dirs(OsStr::new("/added:/shipped")),
            [PathBuf::from("/added"), PathBuf::from("/shipped")]
        );
        assert_eq!(split_dirs(OsStr::new("::/a:")), [PathBuf::from("/a")]);
    }

    #[test]
    fn usr_share_is_always_last_resort() {
        let paths = runtime_data_paths("pinyin/cedict.bin");
        assert_eq!(
            paths.last().unwrap(),
            &PathBuf::from("/usr/share/ki-osk/pinyin/cedict.bin")
        );
    }

    #[test]
    fn read_first_picks_earliest_existing() {
        let dir = std::env::temp_dir().join("ki-osk-data-paths-test");
        std::fs::create_dir_all(&dir).unwrap();
        let hit = dir.join("hit.bin");
        std::fs::write(&hit, b"payload").unwrap();
        let paths = vec![dir.join("missing.bin"), hit.clone(), dir.join("later.bin")];
        let (path, bytes) = read_first(&paths).expect("must find the middle entry");
        assert_eq!(path, hit);
        assert_eq!(bytes, b"payload");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn read_first_none_when_all_missing() {
        let paths = vec![PathBuf::from("/nonexistent/ki-osk-xyz/a.bin")];
        assert!(read_first(&paths).is_none());
    }
}
