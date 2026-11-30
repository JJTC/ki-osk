# Convenience wrappers for ki-osk's core: osk-core, osk-engine and the
# toolbox. Every target is a thin shell-out to cargo.
#
# The keyboards built on it are repositories of their own, each taking
# osk-core and osk-engine from crates.io: ki-osk-wayland (the Wayland
# daemon, the cage patch, the test VM), ki-osk-android and ki-osk-wasm.

.PHONY: help
help:
	@echo "targets:"
	@echo "  test             run all Rust tests (core, engine, toolbox)"
	@echo "  check-core       cargo check the core crate"
	@echo "  clippy           cargo clippy --workspace -- -D warnings"
	@echo "  clippy-all       the CI lint gate (as clippy)"
	@echo "  audit            cargo-deny: advisories + licenses + sources"
	@echo "  fmt              cargo fmt --all"
	@echo "  fmt-check        cargo fmt --all --check (what CI gates on)"
	@echo ""
	@echo "  bench            toolbox bench: prediction, swipe, CJK timings"
	@echo ""
	@echo "  fetch-lang       download the packs lang.lock pins into lang/ (tests, bench)"
	@echo "  check-lang       lang.lock is sound and the fetched data is intact"
	@echo "  list-langs       the packs lang.lock pins"
	@echo "  eval-predict     keystroke savings on held-out text (EVAL=<dir>)"
	@echo "  bump-lang        move to release LANG_VERSION=x.y.z (osk-data + lang.lock)"
	@echo "  dist-data        stage the language packs under DESTDIR=dist"
	@echo "                   (PACKS=\"en de zh-Hans\" for some; LANG_RELEASE=<dir|url>"
	@echo "                   to take them from a copy of the release)"
	@echo ""
	@echo "  language data is built in the ki-osk-lang-content repository"
	@echo "  (make help in a clone of it); this tree only pins and fetches it"
	@echo ""
	@echo "  clean            remove target/"

.PHONY: test
test: fetch-lang
	cargo test --workspace

.PHONY: check-core
check-core:
	cargo check -p osk-core

# The core's benchmark. It needs `--release` to mean anything: a debug
# build measures the debug FST, which is several times slower than what
# ships. (The draw path's is ki-osk-wayland's `make bench-render`.)
#
# `bench` covers osk-core (prediction, swipe, the CJK composers) and
# needs the shipped data, so KI_OSK_DATA_DIR points at it; without it the
# dictionary cases skip.
.PHONY: bench
bench: require-lang
	KI_OSK_DATA_DIR=$(abspath $(LANG)) \
		cargo run --release -q -p toolbox --bin bench

.PHONY: clippy
clippy:
	cargo clippy --workspace --all-targets -- -D warnings

.PHONY: fmt
fmt:
	cargo fmt --all

# What CI's rustfmt job runs; `fmt` above applies the formatting.
.PHONY: fmt-check
fmt-check:
	cargo fmt --all --check

.PHONY: audit
# The supply-chain gate CI runs (job `supply-chain`), configured in
# deny.toml. Needs cargo-deny on PATH:
#   cargo binstall cargo-deny   (or cargo install --locked cargo-deny)
#
# Worth running on a tree you have not touched in a while: this is the
# only check here that can go red without a line of code changing.
audit:
	cargo deny check

# The lint gate CI runs.
.PHONY: clippy-all
clippy-all:
	cargo clippy --workspace --all-targets -- -D warnings

# The language data -- layouts, dictionaries, prediction models, IME
# tables, the emoji and offensive-word data -- is built and released by the
# ki-osk-lang-content repository, with its recipes and builders (`make
# help` in a clone of it). This tree holds none of it: it pins one release
# and fetches that, for its tests; a keyboard reads it where it is
# installed.
#
# The pin is in two places that name the same release: Cargo.toml takes
# the osk-data format crate from crates.io at that version, and lang.lock
# is its packs.json -- every pack's manifest and every file's sha256 -- kept
# verbatim, so a data bump is a reviewable diff. `toolbox lang` checks the
# pin, installs packs from it and re-pins, through osk-data's own install
# code; it writes nothing the pin does not describe.
DESTDIR ?= dist
# Where the tests, the benchmark and dist-data find the fetched data
# (gitignored; osk_core::data_paths::checkout_data_dir).
LANG     = lang
LANG_TOOL     = cargo run --quiet --locked -p toolbox --bin lang --
# The packs dist-data stages: all, or ids (`make list-langs`).
PACKS        ?= all
# A copy of the pinned release to take files from instead of upstream: a
# directory or an http(s) URL holding its assets -- a mirror, or a
# directory for builds without network. Its files are checked against
# lang.lock, not against its own index. dist-data installs from it
# directly, without $(LANG).
LANG_RELEASE ?=

# Every target that reads language data depends on this. Without it an
# unfetched tree stages an empty /usr/share/ki-osk and the daemon has no
# layout to show at runtime -- a keyboard that does not work rather than a
# build error, which is exactly the failure this project keeps having to
# design against.
.PHONY: require-lang
require-lang:
	@test -f $(LANG)/layouts/us.json || { \
	  echo "$(LANG) is empty -- the language data is not fetched."; \
	  echo "run: make fetch-lang"; exit 1; }

# Every pinned pack into $(LANG), each file checked against lang.lock.
# Files already intact are kept, so with the data in place this needs no
# network.
.PHONY: fetch-lang
fetch-lang:
	$(LANG_TOOL) install --into $(LANG) \
		$(if $(LANG_RELEASE),--release $(LANG_RELEASE),--upstream)

.PHONY: check-lang
check-lang: require-lang
	$(LANG_TOOL) check --tree $(LANG)

.PHONY: list-langs
list-langs:
	$(LANG_TOOL) list

# Keystroke savings of the data, measured through osk-core's own
# SuggestionEngine on held-out text: EVAL=<dir of <lang>.txt>, the
# language-content repository's eval/ (text its models never saw).
# EVAL_DATA picks another data tree (its layouts and its models);
# EVAL_JSON keeps the numbers, and
# `toolbox eval-predict compare OLD.json NEW.json` fails on a drop.
EVAL      ?=
EVAL_DATA ?= $(LANG)
EVAL_JSON ?=
.PHONY: eval-predict
eval-predict: $(if $(filter $(LANG),$(EVAL_DATA)),require-lang)
	@test -n "$(EVAL)" || { echo "usage: make eval-predict EVAL=<dir of held-out <lang>.txt>"; exit 1; }
	cargo run --release --quiet --locked -p toolbox --bin eval-predict -- measure \
		--data $(EVAL_DATA) --eval $(EVAL) $(if $(EVAL_JSON),--json $(EVAL_JSON))

# Move to another release, LANG_VERSION=x.y.z: osk-data's version,
# lang.lock (that release's packs.json) and the fetched data, then check
# they agree. The keyboards take the new osk-data with the osk-core
# release that requires it.
.PHONY: bump-lang
bump-lang:
	@test -n "$(LANG_VERSION)" || { echo "usage: make bump-lang LANG_VERSION=x.y.z"; exit 1; }
	sed -i -E 's|^(osk-data +=[[:space:]]*")[^"]+"|\1$(LANG_VERSION)"|' Cargo.toml
	cargo update --quiet -p osk-data --precise $(LANG_VERSION)
	$(LANG_TOOL) pin --upstream $(LANG_VERSION)
	$(MAKE) --no-print-directory fetch-lang check-lang

# Staging goes by the packs, so no file can be left out by forgetting a
# line here: zhuyin and jyutping once were, and reached devices with
# nothing to look up -- the composer fell back to its nine-word stub.
# Each pack's manifest lands in packs/<id>.json and the licence notices
# in NOTICES.md (share-alike terms travel with the data). ki-osk-wayland's
# dist-data runs this one and adds the daemon's colour-emoji font.
.PHONY: dist-data
dist-data: $(if $(LANG_RELEASE),,require-lang)
	$(LANG_TOOL) install --into $(DESTDIR)/usr/share/ki-osk --packs "$(PACKS)" \
		$(if $(LANG_RELEASE),--release $(LANG_RELEASE),--tree $(LANG))

.PHONY: clean
clean:
	rm -rf target target-alpine*
