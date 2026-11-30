//! `toolbox lang` — the language data this tree is pinned to.
//!
//! ki-osk builds, tests and ships one release of the language-content
//! repository's packs, pinned in `lang.lock`: that release's `packs.json`
//! (an [`osk_data::pack::Index`]) kept verbatim, so every file's checksum
//! lives in this repository and a data bump is a reviewable diff.
//!
//! ```text
//! lang check   [--tree DIR [--packs IDS]]   the pin is sound and is the release
//!                                           this build's osk-data belongs to;
//!                                           with --tree, DIR holds the pinned files
//! lang list                                 the pinned packs
//! lang install --into DIR (--tree DIR | --release DIR|URL | --upstream)
//!              [--packs IDS]                install packs, verified against the pin
//! lang pin     (--release DIR|URL | --upstream VERSION)
//!                                           pin a release: keep its packs.json
//! ```
//!
//! `--lock` (default `lang.lock`) names the pin. `IDS` is `all` or pack ids
//! separated by commas or spaces. A release is a directory or an http(s)
//! URL holding its assets, one archive a pack (`pack.<id>.tar.gz`);
//! downloads go through `curl`, capped at the size the pin gives each
//! asset, and a pack is downloaded only when a file of it here is missing
//! or not the pinned one.
//!
//! Nothing is written that the pin does not describe: a file from a tree
//! must match its manifest, and a pack's archive must match the index
//! before it is decompressed and hold exactly its manifest's files after
//! ([`osk_data::pack::Download::open_pack`]).

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context as _, bail, ensure};
use clap::{Args, Parser, Subcommand};
use osk_data::RELEASE_VERSION;
use osk_data::pack::{Component, Index, Manifest, NOTICES_PATH, install_file};

/// Where the language-content repository publishes its releases.
const UPSTREAM: &str = "https://github.com/jjtc/ki-osk-lang-content/releases/download";

/// The index's asset name in a release.
const INDEX_ASSET: &str = "packs.json";

/// The most a release's index may weigh; it is ~80 KB.
const INDEX_LIMIT: u64 = 16 << 20;

#[derive(Parser)]
#[command(name = "lang", about = "The language data this tree is pinned to.")]
struct Cli {
    /// The pin: one release's packs.json, kept verbatim.
    #[arg(long, global = true, default_value = "lang.lock")]
    lock: PathBuf,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check the pin, and with --tree a data tree against it.
    Check {
        /// A data tree that must hold the pinned files: the fetched data
        /// (lang/), or an install.
        #[arg(long)]
        tree: Option<PathBuf>,
        /// The packs the tree must hold: `all`, or ids.
        #[arg(long, default_value = "all")]
        packs: String,
    },
    /// List the pinned packs.
    List,
    /// Install packs into a directory, verified against the pin.
    Install {
        /// Where to install: a data root such as dist/usr/share/ki-osk.
        #[arg(long)]
        into: PathBuf,
        #[command(flatten)]
        from: InstallFrom,
        /// The packs to install: `all`, or ids.
        #[arg(long, default_value = "all")]
        packs: String,
    },
    /// Pin a release: keep its packs.json as the lock.
    Pin {
        #[command(flatten)]
        from: PinFrom,
    },
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct InstallFrom {
    /// Copy from a data tree holding the files at their paths.
    #[arg(long)]
    tree: Option<PathBuf>,
    /// Download from a release: a directory or http(s) URL of its assets.
    #[arg(long)]
    release: Option<String>,
    /// Download the pinned release from where upstream publishes it.
    #[arg(long)]
    upstream: bool,
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct PinFrom {
    /// A release: a directory or http(s) URL holding its packs.json.
    #[arg(long)]
    release: Option<String>,
    /// A published release, by version.
    #[arg(long, value_name = "VERSION")]
    upstream: Option<String>,
}

/// Where a release's assets are.
enum Release {
    Dir(PathBuf),
    /// Ends with `/`.
    Url(String),
}

impl Release {
    fn new(location: &str) -> Self {
        if location.starts_with("https://") || location.starts_with("http://") {
            let base = location.trim_end_matches('/');
            Self::Url(format!("{base}/"))
        } else {
            Self::Dir(PathBuf::from(location))
        }
    }

    fn upstream(version: &str) -> Self {
        Self::Url(format!("{UPSTREAM}/v{version}/"))
    }

    /// One asset, no larger than `limit`. Asset names are plain file
    /// names ([`Index::problems`] refuses others), so joining them onto
    /// the location cannot leave it.
    fn get(&self, asset: &str, limit: u64) -> anyhow::Result<Vec<u8>> {
        match self {
            Self::Dir(dir) => {
                let path = dir.join(asset);
                fs::read(&path).with_context(|| format!("reading {}", path.display()))
            }
            Self::Url(base) => {
                let got = curl(&format!("{base}{asset}"), limit);
                if base.starts_with(UPSTREAM) {
                    got.context(
                        "is this release published upstream? A copy of it can be installed \
                         from a directory or another URL (--release)",
                    )
                } else {
                    got
                }
            }
        }
    }
}

/// A URL is shown in angle brackets, so that the punctuation a message
/// puts after it is not read as part of it.
impl fmt::Display for Release {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dir(dir) => write!(f, "{}", dir.display()),
            Self::Url(url) => write!(f, "<{url}>"),
        }
    }
}

/// Download `url`, refusing more than `limit` bytes. curl retries a
/// transient failure (a timeout, or an HTTP 408, 429 or 5xx answer) six
/// times, waiting 1, 2, 4 … 32 seconds between tries, so a release host
/// that fails for under a minute does not fail a fetch of hundreds of
/// packs.
fn curl(url: &str, limit: u64) -> anyhow::Result<Vec<u8>> {
    let out = Command::new("curl")
        .args(["--fail", "--silent", "--show-error", "--location"])
        .args(["--retry", "6", "--proto", "=https,http"])
        .args(["--proto-redir", "=https,http", "--max-filesize"])
        .arg(limit.to_string())
        .arg(url)
        .output()
        .context("running curl, which downloads releases")?;
    if !out.status.success() {
        // The URL in angle brackets, curl's own words on the next line.
        bail!(
            "downloading <{url}>\n{}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(out.stdout)
}

/// Refuse an index this build cannot use: unsound, or in a data format
/// this build's osk-data does not read.
fn sound(index: &Index, what: &str) -> anyhow::Result<()> {
    let problems = index.problems();
    if !problems.is_empty() {
        let list: Vec<String> = problems.iter().map(ToString::to_string).collect();
        bail!("{what} is unsound:\n  {}", list.join("\n  "));
    }
    for m in &index.packs {
        ensure!(
            m.format == osk_data::codec::VERSION,
            "{what}: pack `{}` is data format {}, and this build reads {}",
            m.id,
            m.format,
            osk_data::codec::VERSION
        );
    }
    Ok(())
}

fn load_pin(lock: &Path) -> anyhow::Result<Index> {
    let text = fs::read_to_string(lock).with_context(|| format!("reading {}", lock.display()))?;
    let index = Index::parse(&text).with_context(|| format!("parsing {}", lock.display()))?;
    sound(&index, &lock.display().to_string())?;
    Ok(index)
}

/// The packs `ids` names: `all`, or ids separated by commas or spaces.
fn select<'a>(index: &'a Index, ids: &str) -> anyhow::Result<Vec<&'a Manifest>> {
    let wanted: Vec<&str> = ids
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if wanted.is_empty() || wanted == ["all"] {
        return Ok(index.packs.iter().collect());
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for id in wanted {
        let m = index.pack(id).with_context(|| {
            format!(
                "release {} has no pack `{id}` (`toolbox lang list` shows them)",
                index.version
            )
        })?;
        if seen.insert(id) {
            out.push(m);
        }
    }
    Ok(out)
}

#[allow(clippy::cast_precision_loss)]
fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1_048_576.0
}

fn check(lock: &Path, tree: Option<&Path>, packs: &str) -> anyhow::Result<()> {
    let index = load_pin(lock)?;
    ensure!(
        index.version == RELEASE_VERSION,
        "{} pins release {}, but this build reads osk-data {RELEASE_VERSION}. The pin and \
         the format crate are one release: move both (`make bump-lang LANG_VERSION=x.y.z`).",
        lock.display(),
        index.version
    );
    let files: usize = index.packs.iter().map(|m| m.components.len()).sum();
    println!(
        "{}: release {}, {} packs, {files} files, sound",
        lock.display(),
        index.version,
        index.packs.len()
    );
    let Some(tree) = tree else {
        return Ok(());
    };
    let selected = select(&index, packs)?;
    let mut wrong = Vec::new();
    for m in &selected {
        wrong.extend(m.verify(tree).iter().map(|p| format!("{}: {p}", m.id)));
    }
    match fs::read(tree.join(NOTICES_PATH)) {
        Ok(bytes) if index.notices.matches(&bytes) => {}
        Ok(_) => wrong.push(format!("{NOTICES_PATH} is not the pinned release's")),
        Err(e) => wrong.push(format!("{NOTICES_PATH}: {e}")),
    }
    if !wrong.is_empty() {
        bail!(
            "{} does not hold release {} as pinned:\n  {}\nFetch it again (`make fetch-lang`), \
             or move the pin (`make bump-lang`).",
            tree.display(),
            index.version,
            wrong.join("\n  ")
        );
    }
    println!(
        "{}: holds the {} pinned packs it should, intact",
        tree.display(),
        selected.len()
    );
    Ok(())
}

fn list(lock: &Path) -> anyhow::Result<()> {
    let index = load_pin(lock)?;
    let served = |m: &Manifest| -> u64 { index.assets.get(&m.id).map_or(0, |d| d.size) };
    let (size, download): (u64, u64) = index
        .packs
        .iter()
        .fold((0, 0), |(s, d), m| (s + m.size(), d + served(m)));
    println!(
        "release {}: {} packs, {:.1} MiB installed, {:.1} MiB to download",
        index.version,
        index.packs.len(),
        mib(size),
        mib(download)
    );
    println!(
        "{:<8} {:<40} {:>9} {:>9}  licences",
        "id", "name", "installed", "download"
    );
    for m in &index.packs {
        let licences: Vec<String> = m
            .licenses
            .iter()
            .map(|l| {
                if l.share_alike {
                    format!("{} (share-alike)", l.name)
                } else {
                    l.name.clone()
                }
            })
            .collect();
        println!(
            "{:<8} {:<40} {:>5.1} MiB {:>5.1} MiB  {}",
            m.id,
            m.name,
            mib(m.size()),
            mib(served(m)),
            licences.join(", ")
        );
    }
    Ok(())
}

/// Where `install` takes files from.
enum Source {
    Tree(PathBuf),
    Release(Release),
}

/// Install `bytes` at `path` under `into`, readable by everyone whatever
/// the umask: the file 0644, and 0755 for any directory this creates, as
/// `install -m644` and `install -d` did. The data is public and the daemon
/// reading it is usually another user; a tree it could not read would
/// only show as missing layouts and no suggestions. Directories that
/// already exist keep their modes.
fn place(into: &Path, path: &str, bytes: &[u8]) -> anyhow::Result<()> {
    let mut created = Vec::new();
    let mut dir = into.join(path);
    while dir.pop() && !dir.as_os_str().is_empty() && !dir.exists() {
        created.push(dir.clone());
    }
    install_file(into, path, bytes)
        .with_context(|| format!("writing {}", into.join(path).display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let set = |p: &Path, mode| {
            fs::set_permissions(p, fs::Permissions::from_mode(mode))
                .with_context(|| format!("setting the mode of {}", p.display()))
        };
        set(&into.join(path), 0o644)?;
        for d in &created {
            set(d, 0o755)?;
        }
    }
    Ok(())
}

fn install(lock: &Path, into: &Path, from: &InstallFrom, packs: &str) -> anyhow::Result<()> {
    let index = load_pin(lock)?;
    let selected = select(&index, packs)?;
    let from = match (&from.tree, &from.release, from.upstream) {
        (Some(tree), _, _) => Source::Tree(tree.clone()),
        (_, Some(release), _) => Source::Release(Release::new(release)),
        _ => Source::Release(Release::upstream(&index.version)),
    };
    let (mut written, mut intact, mut bytes) = (0usize, 0usize, 0u64);
    for m in &selected {
        let wanted: Vec<&Component> = m
            .components
            .iter()
            .filter(|c| !fs::read(into.join(&c.path)).is_ok_and(|b| c.matches(&b)))
            .collect();
        intact += m.components.len() - wanted.len();
        if !wanted.is_empty() {
            let files: Vec<(String, Vec<u8>)> = match &from {
                Source::Tree(tree) => wanted
                    .iter()
                    .map(|c| {
                        let path = tree.join(&c.path);
                        let file = fs::read(&path)
                            .with_context(|| format!("reading {}", path.display()))?;
                        ensure!(
                            c.matches(&file),
                            "{} is not the file release {} pins — fetch the pinned data \
                             (`make fetch-lang`) or install from the release it came from",
                            path.display(),
                            index.version
                        );
                        Ok((c.path.clone(), file))
                    })
                    .collect::<anyhow::Result<_>>()?,
                // The pack's archive, once: every file of it checked, the
                // ones not here kept.
                Source::Release(release) => {
                    let d = &index.assets[&m.id];
                    let asset = release.get(&d.asset, d.size).with_context(|| {
                        format!("fetching release {} from {release}", index.version)
                    })?;
                    d.open_pack(&asset, m)?
                        .into_iter()
                        .filter(|(path, _)| wanted.iter().any(|c| &c.path == path))
                        .collect()
                }
            };
            for (path, file) in &files {
                place(into, path, file)?;
                written += 1;
                bytes += file.len() as u64;
            }
        }
        place(into, &m.install_path(), m.to_json()?.as_bytes())?;
    }
    // Like every file, the notices are fetched only when the copy here is
    // not already the pinned one, so an intact tree needs no network.
    if !fs::read(into.join(NOTICES_PATH)).is_ok_and(|b| index.notices.matches(&b)) {
        let notices = match &from {
            Source::Tree(tree) => fs::read(tree.join(NOTICES_PATH))
                .with_context(|| format!("reading {}", tree.join(NOTICES_PATH).display()))?,
            Source::Release(release) => release.get(&index.notices.asset, index.notices.size)?,
        };
        ensure!(
            index.notices.matches(&notices),
            "{NOTICES_PATH} is not the one release {} pins",
            index.version
        );
        place(into, NOTICES_PATH, &notices)?;
    }
    println!(
        "installed {} of {} packs (release {}) into {}: {written} files written \
         ({:.1} MiB), {intact} already intact",
        selected.len(),
        index.packs.len(),
        index.version,
        into.display(),
        mib(bytes)
    );
    Ok(())
}

fn pin(lock: &Path, from: &PinFrom) -> anyhow::Result<()> {
    let release = match (&from.release, &from.upstream) {
        (Some(release), _) => Release::new(release),
        (_, Some(version)) => Release::upstream(version),
        _ => unreachable!("clap requires one source"),
    };
    let text = String::from_utf8(release.get(INDEX_ASSET, INDEX_LIMIT)?)
        .with_context(|| format!("{INDEX_ASSET} from {release} is not UTF-8"))?;
    let index =
        Index::parse(&text).with_context(|| format!("parsing {INDEX_ASSET} from {release}"))?;
    sound(&index, &format!("{INDEX_ASSET} from {release}"))?;
    if let Some(version) = &from.upstream {
        ensure!(
            index.version == *version,
            "release v{version} serves the index of release {}",
            index.version
        );
    }
    // The pin it replaces, when there is one this build reads.
    let old = fs::read_to_string(lock)
        .ok()
        .and_then(|t| Index::parse(&t).ok());

    // Verbatim, not re-serialised: the lock is the release's own file.
    let dir = lock
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = lock
        .file_name()
        .and_then(|n| n.to_str())
        .context("--lock names no file")?;
    install_file(dir, name, text.as_bytes())
        .with_context(|| format!("writing {}", lock.display()))?;

    // The same notion of a change as the release notes: a pack whose files
    // differ, i.e. what an install would download again.
    let changes: Vec<String> = old
        .as_ref()
        .map(|old| index.changes_since(old))
        .unwrap_or_default()
        .into_iter()
        .map(|c| match (c.before, c.after) {
            (None, _) => format!("+{}", c.id),
            (_, None) => format!("-{}", c.id),
            _ => format!("~{}", c.id),
        })
        .collect();
    let was = match &old {
        None => String::new(),
        Some(o) if changes.is_empty() => format!("; was release {}, same data", o.version),
        Some(o) => format!(
            "; was release {}, data changed in {} (+added ~changed -removed): {}",
            o.version,
            changes.len(),
            changes.join(" ")
        ),
    };
    println!(
        "{} now pins release {} ({} packs){was}",
        lock.display(),
        index.version,
        index.packs.len()
    );
    if index.version != RELEASE_VERSION {
        println!(
            "note: this build reads osk-data {RELEASE_VERSION}; move osk-data to {} as \
             well, or `toolbox lang check` refuses the pin",
            index.version
        );
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Cmd::Check { tree, packs } => check(&cli.lock, tree.as_deref(), packs),
        Cmd::List => list(&cli.lock),
        Cmd::Install { into, from, packs } => install(&cli.lock, into, from, packs),
        Cmd::Pin { from } => pin(&cli.lock, from),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_release_location_is_a_url_or_a_directory() {
        assert!(
            matches!(Release::new("https://example.org/r"), Release::Url(u) if u == "https://example.org/r/")
        );
        assert!(
            matches!(Release::new("http://localhost:8000/"), Release::Url(u) if u == "http://localhost:8000/")
        );
        assert!(matches!(Release::new("dist/packs"), Release::Dir(_)));
        assert!(
            matches!(Release::upstream("0.1.0"), Release::Url(u) if u.ends_with("/releases/download/v0.1.0/"))
        );
    }
}
