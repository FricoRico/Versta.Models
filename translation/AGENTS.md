# translation/

Firefox (Bergamot/Marian) translation models for the Versta app. Read the
root `/AGENTS.md` first; it defines the shared Python, typing and CLI
conventions this module follows.

## Module purpose

This module downloads translation models published by
[Mozilla's Firefox Translations project](https://github.com/mozilla/translations)
from Mozilla's public Google Cloud Storage bucket and bundles them into the
tarballs the Versta app side-loads at runtime.

- Models are already in the native on-device Bergamot format (`.bin` model, `.spm` vocabulary, lexical shortlist). There is **no conversion step** — download, verify, bundle.
- Models are single-direction (e.g. `en` → `es`). The app treats a language pair as one bundle containing both directions.
- Dependency footprint is deliberately tiny: only `requests` (plus stdlib `urllib`/gzip/hashlib for the actual download path). Keep it that way.

## Tools

All tools run from within this directory after `uv sync` (dependencies are declared in `pyproject.toml`).

### `versta.download`

Downloads one language direction from the Mozilla registry and writes it with
a `metadata.json` into `output/<src>-<tgt>/`:

```bash
uv run python -m versta.download --source en --target es --architecture tiny --output_dir ./output
```

- `--source`/`--target` (required): language codes. Inputs are normalized before registry lookup (`normalize_language`): region subtags are stripped (`en-US` → `en`) and Chinese script tags map to `zh` (simplified) / `zh_hant` (traditional). Never normalize `no`/`nb`/`nn`/`hbs`.
- `--architecture`: one of `tiny` (default), `base`, `base-memory`. When omitted in batch entries, the best available architecture is picked with preference `tiny` → `base-memory` → `base`.
- `--registry_url`: defaults to Mozilla's production `models.json` registry; the registry's `baseUrl` is used as the download base.
- Downloads are gzip-decompressed on the fly and verified against the registry's `uncompressedHash` (SHA-256); a hash mismatch aborts with an error.

### `versta.bundle`

Bundles one or more downloaded directions into a single tarball plus a
`.sha256` checksum:

```bash
uv run python -m versta.bundle --version v2.0.0 --input_dir ./output/en-es ./output/es-en --output_dir ./output
```

- `--version` (required): deployment version of the form `vX.Y.Z`, stamped into the bundle metadata. There is no default; the release tag supplies it.
- `--input_dir` (one or more): directories produced by `versta.download`.
- `--bidirectional` (`str2bool`, default `True`): validates that the inputs form a proper two-direction pair. Set to `False` for a single-direction bundle.
- `--keep_intermediates` / `--keep_input` (`store_true`, default off): keep the staging directory and the input downloads, respectively.
- Output: `<languages>-bundle.tar.gz` and `<languages>-bundle.tar.sha256`, where `<languages>` is the joined unique language codes (e.g. `en-es`). Bundle metadata comes from `bundle/metadata.py` (`generate_metadata`) and is stamped with the required `--version`.

### `versta.batch`

Batch download + bundle for many pairs at once from a JSON input file:

```bash
uv run python -m versta.batch --version v2.0.0 --input_file models.json --output_dir ./output/export
```

- `--version` (required): deployment version of the form `vX.Y.Z`, stamped into every generated catalog entry and bundle. There is no default; the release tag supplies it.
- `--input_file`: JSON list of pairs, each pair a list of `{"source_language", "target_language", "architecture"}` entries.
- `--link_prefix`: URL prefix written into the generated catalog (default `https://models.versta.app/translation/`); the deployment version is appended as a path segment, matching the served `<prefix><version>/<name>` layout.
- `--scorecards_dir` / `--bands_file`: pack-acceptance scorecards + pinned golden bands (NEU-60); defaults `scorecards/` and `pack-acceptance/bands.json`.
- `--skip_publish_gate`: development/dry-run exports only — never for artifacts meant for models.versta.app, except the approved CI deploy exception: `.github/workflows/deploy.yml` exports with this flag and then probes every freshly exported tarball in the same run, refusing to upload any bundle without a passing v1 acceptance scorecard.
- **Publish gate (NEU-60)**: before any catalog write, every produced bundle must have a passing scorecard for its exact bytes inside the pinned golden bands (loads, direction/chrF sanity, digit preservation 100%, chrF ≥ golden − `chrf_max_drop`); any failure refuses the run without touching catalogs. Implementation: `versta/batch/publish_gate.py`; ops: `PACK-ACCEPTANCE-RUNBOOK.md`. The gate's data shapes are manifest-adjacent and owned jointly with the pipeline pair (NEU-38).
- **Catalog refresh**: every catalog entry must have a matching fresh export (normalized lookup, with the reverse lookup for bidirectional entries); otherwise the run fails before writing the catalog or its `.bak`, so a same-version overwrite can never leave an entry carrying its old URL, size and score.
- Output: one tarball per pair plus a deployable `models.json` catalog; the input file is updated in place (with `.bak` backup) so the checked-in `models.json` stays in sync with what was actually exported. Deployment to models.versta.app is the `deploy` workflow (see `PIPELINE.md`).

### `versta.eval.corpora`

Builds and fetches the hash-pinned evaluation reference corpora
(`evals/corpora/` holds the checked-in manifests; full provenance and the
update procedure live in `evals/corpora/README.md`):

```bash
uv run python -m versta.eval.corpora fetch             # download + verify into output/corpora/
uv run python -m versta.eval.corpora verify --corpus_dir output/corpora/flores200-dev-r1
uv run python -m versta.eval.corpora build --upstream_tarball ... --revision 2
```

- `fetch` is the reproducibility boundary: the artifact hash from the manifest
  is verified before extraction, and every extracted file is re-hashed and
  line-counted after; any mismatch aborts. Mirrors are tried in order.
- `build` derives the covered directions from the checked-in `models.json`
  (bidirectional groups from their mirrored fields; single-direction entries
  from `base_model` — the legacy `en-lv` group's fields are unreliable) and
  packs the snapshot deterministically: same inputs, same artifact SHA-256.
- Manifests are fail-fast validated on load (`versta/eval/corpora/manifest.py`);
  schema is `versta/corpus-manifest@1`. Extend additively.

### `versta.eval`

The quality harness (NEU-44/NEU-51): translates the pinned FLORES-200
snapshot for one direction through the reference runtime and scores
sacreBLEU + chrF, writing a versioned result JSON:

```bash
uv run python -m versta.eval.corpora fetch   # once per machine (or --check to re-verify)
uv run python -m versta.eval --source en --target es --bundle output/en-es-bundle.tar.gz
# or, before bundling:
uv run python -m versta.eval --source en --target es --direction_dir output/en-es
```

- One command, one direction, one result JSON (schema `versta.eval-result/1`): scores, corpus revision, engine version + fixed decode settings, artifact checksums. The release gate and the `evals/` ledger (NEU-52) consume it; both contracts are documented in `evals/README.md`.
- The corpus is the checked-in manifest in `evals/corpora/` plus the fetched snapshot under `output/corpora/` (`--corpus_manifest` / `--corpus_dir` override both locations). Payload hashes are re-verified before any engine time is spent.
- The engine is a black-box CLI — no engine code lands in this repo. v1 runtime is upstream `bergamot-translator` via `--bergamot_bin` or `--bergamot_image` (env: `VERSTA_BERGAMOT_BIN` / `VERSTA_BERGAMOT_IMAGE`), with decode settings fixed to the production Firefox values in `versta/eval/config.py`. `--engine leanmt` is reserved for the LeanMT batch CLI (NEU-50).
- Output must stay line-aligned with input; misalignment fails the run instead of scoring garbage.
- `--comet` adds release-tier COMET-22 (optional `unbabel-comet` dependency, cached weights — never required on the PR path).
- `sacrebleu` is the harness's one runtime dependency; the rest of the module keeps its zero-dependency footprint.

### `versta.eval.gate`

The release gate (NEU-44/NEU-52): decides whether a model refresh may ship
by comparing its eval result against the direction's checked-in ledger, and
generates the release eval-summary markdown:

```bash
uv run python -m versta.eval.gate --result output/evals/en-es.json                 # check only
uv run python -m versta.eval.gate --result output/evals/en-es.json --record        # record a shipping decision
uv run python -m versta.eval.gate --result output/evals/en-es.json --reason "..."  # override a regression
```

- Hermetic: reads only the candidate result JSON and `evals/ledger/<direction>.json`; decisions `baseline` / `pass` / `fail` / `override` / `rebaseline` per the semantics table in `evals/README.md`.
- A refresh fails on chrF regression > threshold (default 1.0 in `versta/eval/config.py`; `--threshold` tunes per run). A failed gate exits 1 and is never recorded. Overrides and corpus rebaselines need a written `--reason`, recorded in the ledger entry and the summary.
- `--record` appends to the checked-in ledger (`--ledger_dir`, default `evals/ledger`). The ledger is append-only: re-recording a shipped version is an error.
- The generated summary (default `output/evals/<direction>-<version>-eval-summary.md`) is what gets posted with a release — never handwrite it.

### `versta.probe` (pack acceptance, NEU-58)

Headless acceptance runner for produced bundles: installs a bundle artifact
through the same checksum + metadata/parse gates the app uses
(`versta/schema.py`), loads every declared direction via the pinned
`leanmt-probe` binary (app JNI `LeanmtPackage`/`LeanmtModelConfig` mapping,
app-default decode: beam 4, max-seq 256, cache off for measurement), runs
the packaged traveler probe corpus (40 sentences/direction, NEU-30 harm
class) and writes one scorecard JSON per bundle (`load / chrF + direction
floor / digit preservation / p50+p95 latency / peak RSS`). Runs green on
every commit on `ubuntu-24.04-arm` (`.github/workflows/pack-acceptance.yml`).

```bash
uv run python -m versta.probe --bundle output/en-es-bundle.tar.gz --probe_bin <leanmt-probe> --expect pass
uv run python -m versta.probe.adversarial --model_dir output/en-es      # direction-mislabeled control pack
uv run python -m versta.probe.pins --downloads_dir output               # verify downloads vs pack-acceptance/pins.json
```

- Corpus lives as package data in `versta/probe/corpora/traveler-v1` files (`<src>-<tgt>.json`); the name bumps deliberately when the probe set changes — never mix chrF across corpus versions. As of the NEU-61 full sweep the corpus covers all 63 published directions (40 sentences each; en-lv is one-way, lv-en only).
- v1 acceptance gates: load + chrF direction floor (per-direction floor travels in the corpus file as `chrf_floor`). Digit preservation / latency / RSS are measured and published from the first sweep; the **publish gate** (NEU-60, `versta/batch/publish_gate.py`) adds digit 100% and the golden band on top for publishability. Floors are **not static guesses**: `versta.probe.calibrate` re-derives every floor from a measured sweep summary (`floor = max(15.0, min(0.45 * chrf, chrf - 20))`); re-calibration is a dedicated commit with the sweep summary attached.
- chrF is re-implemented in stdlib (`versta/probe/metrics.py`), behavior-identical to sacreBLEU defaults (pinned-value vectors plus a live parity check against the installed sacrebleu in `tests/test_probe.py`); do not change the formula without re-deriving the vectors. Every scorecard records the installed library's verbatim `CHRF.get_signature()` + version under `metrics`.
- The full-catalog sweep is `versta.probe.sweep`: it downloads every published bundle, verifies it against `pack-acceptance/pins.json` (`published` section — served tar checksums plus per-file payload pins), re-packs payloads through the production `versta.bundle` path (the v2.0.0 manifests predate the NEU-25 `leanmt_binary_version` handshake), and probes every direction, writing one scorecard per bundle plus a `sweep-summary.json` (schema `versta.pack-sweep/1`). Single-bundle failures are collected, never fatal to the sweep — "no bundle ships unproven" needs the full failure list, and the epic escalation threshold is counted from the summary.
- NEU-60 adds: `versta.probe.bands` (derive/verify the pinned golden bands, `pack-acceptance/bands.json`, schema `versta.pack-bands/1` — re-pin only in dedicated commits with git notes, the bench-baseline discipline), `versta.probe.regress` (weekly-sweep defect census, schema `versta.pack-defects/1`, filed by `.github/workflows/pack-sweep-weekly.yml`), `versta.probe.fetch` (retry/backoff fetch of the pinned published bundles — a single transient 503 must not kill a 90-minute sweep), and the publish gate in `versta.batch` (above). See `PACK-ACCEPTANCE-RUNBOOK.md` for thresholds, the re-pin procedure, the failure taxonomy and paging.
- Scorecards commit to `scorecards/` (schema `versta.pack-scorecard/1`, documented in `scorecards/README.md`; the pinned baseline is the full 32-bundle sweep, one card per bundle plus `es-en.adversarial.json` and `sweep-summary.json`); re-generation happens via the CI workflow and moves pins/scorecards/bands only in dedicated commits. The scorecard and bands schemas are manifest-adjacent: reviewed with the pipeline pair (Nikhil), and the JNI-surface parity of `versta/probe/bridge.py` with the app pair (Maya Lindqvist).
## Conventions specific to this module

- Language codes are the registry's bare ISO-639 keys; bundle names, metadata fields and directory names all use the `<src>-<tgt>` form. The checked-in catalog (`models.json`) is the one place BCP-47-style display codes appear (`zh-Hans`); the catalog↔bundle join always goes through `normalize_language` in `versta/language_codes.py`, and the bundler refuses non-normalized direction codes (NEU-133 — see PIPELINE.md "Language codes at the bundle boundary").
- This module keeps no version file: the deployment version is injected by the caller (the release tag) through `--version` / the `main()` `version` argument, and validated as `vX.Y.Z` before any download or bundling. It is stamped into the bundle metadata and the generated catalog; the app uses it to distinguish bundle generations. The `versta.probe.sweep` re-pack reuses the version found in the published bundle's own manifest, so re-packed served bundles keep their generation; the adversarial control pack uses a fixed explicit version.
- The per-direction `metadata.json` (written by `versta/download/download.py`) records: `directory`, `source_language`, `target_language`, `architecture`, `base_model`, `score` (COMET-22 from flores200-plus metrics — fail-fast when the upstream metric is absent or malformed; never a silent `0.0`, NEU-52), `version`, `files` (model/vocabulary/shortlist filenames) and `config` (encoder/decoder layers, ffn depth, heads, split mode = `sentence`). These fields are consumed by the app and by `versta.bundle`; extend additively, never rename or drop.
- `versta/schema.py` is the runtime contract gate: it mirrors the app's Kotlin loader shapes (`LanguageModelMetadata`, `LanguageBundleMetadata`, `ExternalLanguageModelDefinition`) and is enforced fail-fast in download, bundle and batch. When the app contract changes, update `versta/schema.py` and its tests in the same change.
- `versta/leanmt.py` is the format handshake with the leanmt loader (NEU-25): `LEANMT_BINARY_VERSION` mirrors `kBinaryFileVersion` in Versta.Leanmt (`src/Io.hh`). Bundles declare `leanmt_binary_version` in the bundle-level `metadata.json` so the app can pre-flight before JNI, and the pipeline fails closed — download, bundle and archive validation all reject embedded/declared versions other than 1. Never hard-code the number elsewhere; import the constant. Format bumps are negotiated with Elin Sørensen. The same module pins `LEANMT_CLI_SPEC` (`versta.engine-cli/1`, NEU-50) — the versioned contract of `leanmt-bench translate`, the batch file→file CLI the eval harness drives; see PIPELINE.md "leanmt translate CLI". The module also walks the binary's tensor table exactly like the loader's `load_items` (bounds-checked, fail-closed on foreign versions): models with split `encoder_Wemb`/`decoder_Wemb` embeddings (two-vocabulary pairs like ja/zh) must declare `files.target_vocabulary` — leanmt fails fast without it (NEU-26). See PIPELINE.md "Two-vocabulary models".
- `versta/batch/typing.py` defines the `ModelFile`/`ExportedModel`/`ExportedBundle` TypedDicts crossing the batch boundary — keep them fully typed and in sync with what `versta.bundle.main()` actually returns.
- Never fetch models from anywhere other than the Mozilla registry/bucket.

## Verification

The test suite lives in `tests/` and runs in CI (`.github/workflows/ci.yml`)
alongside ruff and mypy:

```bash
uv sync
uv run pytest -v                    # includes a hermetic smoke export (mocked registry)
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

For changes touching produced artifacts, additionally smoke-check the real
path end-to-end against Mozilla's bucket (small pair, architecture `tiny`) and
confirm the tarball, checksum and `metadata.json` content:

```bash
uv run python -m versta.download --source en --target es --architecture tiny
uv run python -m versta.download --source es --target en --architecture tiny
uv run python -m versta.bundle --version v2.0.0 --input_dir output/en-es output/es-en --keep_intermediates --keep_input
# reproducibility: rerun from a clean tree and compare the .sha256 outputs
```

See `PIPELINE.md` for the pipeline architecture and the app contract enforced
by `versta/schema.py`.
