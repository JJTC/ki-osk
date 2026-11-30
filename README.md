# ki-osk

The core of an on-screen keyboard: layouts, prediction and autocorrect,
swipe, the CJK and transliteration composers, emoji search, and the
keyboard session that drives them (touches, keys and the field's text
in; text, key presses and what to draw out). It is code only, MIT
licensed: each language's layouts, dictionaries and models come from the
[ki-osk-lang-content](https://github.com/jjtc/ki-osk-lang-content)
packs, read where they are installed.

`osk-core` and `osk-engine` are on crates.io, released together under
one version. Keyboards built on them, each in its own repository:

- [**ki-osk-wayland**](https://github.com/jjtc/ki-osk-wayland): the Wayland keyboard for kiosks.
- [**ki-osk-android**](https://github.com/jjtc/ki-osk-android): an Android input method.
- [**ki-osk-wasm**](https://github.com/jjtc/ki-osk-wasm): the keyboard in a web page.

## Layout

```
crates/
  osk-core/     layouts, composers, prediction, swipe, emoji search
  osk-engine/   the keyboard session: events in, actions out; builds for wasm32
  toolbox/      bench, lang (fetch and check the pinned data), eval-predict
lang.lock       the pinned release of the language data
lang/           its packs, fetched (gitignored)
```

## Build

```sh
make fetch-lang            # the pinned language data the tests read
cargo test --workspace
cargo check -p osk-engine --target wasm32-unknown-unknown
```

## Language data

The tree pins one data release in two places that name the same
version: `Cargo.toml` takes `osk-data` from crates.io at that version,
and `lang.lock` is that release's `packs.json`, holding every file's
sha256.

| | |
|---|---|
| `make fetch-lang` | download the pinned packs into `lang/`, each file checked against `lang.lock` |
| `make check-lang` | `lang.lock` is sound, matches the `osk-data` compiled in, and the fetched data is intact |
| `make list-langs` | the packs, their sizes and licences |
| `make dist-data PACKS="en de emoji"` | stage those packs (default: all), with the data's `NOTICES.md` |
| `make dist-data LANG_RELEASE=<dir or URL>` | stage from a copy of the release, still checked against `lang.lock` |
| `make bump-lang LANG_VERSION=X.Y.Z` | move to another release: the `osk-data` version, `lang.lock` and the fetched data |
| `make eval-predict EVAL=<dir>` | keystroke savings on held-out text, through the suggestion engine |

The keyboards move to a data release with the ki-osk release that pins
it.

Without the data, `cargo build` still works and a keyboard offers the
numeric keypad alone; `cargo test`, `make dist-data` and `make bench`
fail, saying to run `make fetch-lang`.

## CI

`.github/workflows/ci.yml` runs on every push and pull request, in the
`rust:1.100-alpine` container: rustfmt, clippy (`-D warnings`), the
tests over the pinned packs, the wasm32 check of `osk-engine`, a check
that `rust-version`, `rust-toolchain.toml` and the image name the same
release, that `osk-core` and `osk-engine` package for crates.io, and
`cargo deny check` (`deny.toml`).

## Releases

Pushing a tag `v<version>`, the workspace's version, runs
`.github/workflows/release.yml`: it publishes `osk-core`, then
`osk-engine`, to crates.io. The toolbox is not published.

## Licence

MIT (`LICENSE`). The language data keeps its own licences, listed in
ki-osk-lang-content's `NOTICES.md` (see [`NOTICES.md`](./NOTICES.md)).
