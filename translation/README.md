# Translation Models
The Versta mobile app uses translation models based on [Mozilla's Firefox Translations](https://github.com/mozilla/translations) models, powered by the [Bergamot](https://browser.mt/) (Marian) engine. These models are already shipped in the native on-device format (`.bin` / `.spm` files) and are conveniently split up in single direction language pairs (ie. English to Japanese). They are hosted on Mozilla's public Google Cloud Storage bucket and described by a [model registry](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/models.json).

Follow this guide to download the models and bundle them, which makes them compatible with the app.

## Downloading Firefox models
The models are downloaded directly from Mozilla's storage bucket. No conversion step is required, as the
models are already in the format expected by the Bergamot engine.

1. Install the required packages (requires [uv](https://docs.astral.sh/uv/)):
```bash
uv sync
```
2. Run the download using the CLI:
```bash
uv run python -m versta.download --source en --target es --architecture tiny --output_dir ./output
```

Replace `--source` and `--target` with the source and target language codes of choice (eg. `en` and `es`),
and `--architecture` with one of `tiny`, `base` or `base-memory` (defaults to `tiny`). Codes are
normalized before registry lookup — you may pass `zh-Hans`, but the model directory and metadata
always carry the registry code (`zh`); see PIPELINE.md "Language codes at the bundle boundary".
After downloading, you will have the model files in the `./output/en-es` directory, together with
a `metadata.json` file.

## Bundling Models
After downloading the models, we need to bundle them to be used in the Android application. The models are side-loaded by the user during runtime. To make it convenient for the user to do so, we bundle the assets required for the models into a tarball. This can conveniently be done using the custom CLI tool.

1. Install the required packages:
```bash
uv sync
```
2. Run the bundling using the CLI:
```bash
uv run python -m versta.bundle --version v2.0.0 --input_dir [$INPUT_DIR] --output_dir $OUTPUT_DIR
```

Replace `[$INPUT_DIR]` with each directory containing the downloaded models, separated by a space (eg. `en-es es-en`). The required `--version` (`vX.Y.Z`, e.g. the release tag) is stamped into the bundle metadata. After bundling, you will have a tarball in the same directory as the input directory. If no output directory is specified, the tarball will be saved in the `./output` directory.

By default we expect to deliver languages in pairs, so usually two or more input directories are expected. If you only want to support a single direction translation model, you can pass the optional argument `--bidirectional False` to the CLI.

## Example workflow
This is an example workflow to download the models and bundle them for the Android application. The models we will download are the English-Spanish pair in both directions.

1. Download the models:
```bash
uv run python -m versta.download --source en --target es --architecture tiny --output_dir ./output
uv run python -m versta.download --source es --target en --architecture tiny --output_dir ./output
```
2. Bundle the models:
```bash
uv run python -m versta.bundle --version v2.0.0 --input_dir ./output/en-es ./output/es-en --output_dir ./output
```

After running these commands, you will have a tarball in the `./output/en-es-bundle` directory containing the models.

## Batch workflow
To download and bundle many language pairs at once, provide a JSON file describing the pairs to the batch CLI:

```json
[
  [
    { "source_language": "en", "target_language": "es", "architecture": "tiny" },
    { "source_language": "es", "target_language": "en", "architecture": "tiny" }
  ]
]
```

```bash
uv run python -m versta.batch --version v2.0.0 --input_file pairs.json --output_dir ./output
```

This generates one tarball per language pair and a refreshed `models.json`
catalog. The deployment version (`vX.Y.Z`, usually the release tag) is
required and stamped into every generated catalog entry and bundle. The input
catalog is updated in place; a catalog entry with no fresh export fails the
run before anything is written.

## Deploying to models.versta.app

`.github/workflows/deploy.yml` deploys the translation, speech-recognition
and text-to-speech bundles to the Scaleway bucket behind
`https://models.versta.app`. It starts on any pushed tag (the tag name is the
version) or a manual run; branch pushes and pull requests never start it. A
tag or manual `version` that is not exactly `vX.Y.Z` fails the version check
before the export instead of being silently skipped.

`.github/workflows/deploy-modules.yml` runs all three module deploys in
parallel. Each module publishes independently: a failing module turns the run
red and leaves its own live catalog untouched without rolling back the
others. They share one deploy concurrency group and the same `overwrite`
input.

For translation, it exports with `versta.batch --skip_publish_gate`, probes
every exported tarball in the same run (`versta.probe --expect pass`) and
verifies the refreshed app-facing catalog before any upload. Tarballs and
`.sha256` files go under `translation/<version>/`; `translation/models.json`
is published last, only after every bundle upload succeeded.
Digit-preservation and golden-band results are reported in the run summary and
never block.

Speech-recognition deploys through
`.github/workflows/deploy-speech-recognition.yml`: it exports the catalog's
four bundles (Whisper Small and Medium, each regular and Q4_K) at the same
version, publishes the tarballs and their `.sha256` files under
`speech-recognition/<version>/`, and uploads
`speech-recognition/models.json` last. The deployment version is stamped into
each bundle's metadata, every catalog entry and the URL path segment.

Text-to-speech deploys through
`.github/workflows/deploy-text-to-speech.yml`. Its keyless `build` job runs on
`ubuntu-24.04`, reads the single repository pin `UPSTREAM_REVISION` from
`text-to-speech/versta/sources.py` (it accepts no revision input), converts
that commit, and needs the MNN 3.6-series Python bindings the numerics gate
imports (`mnn>=3.6,<3.7; sys_platform == 'linux'`; building the bindings
from the `vendor/mnn` submodule remains the fallback). Passthrough hashes,
the numerics gate, bundle lint and the 120 MB cap fail closed. The build job
produces `text-to-speech/<version>/supertonic3-bundle.tar.gz` and its
`.sha256`; a separate publish job uploads the bundle, the checksum and then
`text-to-speech/models.json` through the shared `publish-bundles.sh`. The
deploy does not run `versta.record` or change any repository file; the build
job keeps `conversion-record.json` and `verification.json` as run artifacts
for a later `versta.record`.

The Scaleway keys never share a runner with third-party build code: the
keyless `build` job in `.github/workflows/deploy-translation.yml` runs `uv`,
PyPI and the Versta.Leanmt build, then hands the exact probed bytes to a
separate `publish` job. `publish` runs no checkout or build tooling and
executes nothing from the artifact; it fetches the shared
`.github/scripts/publish-bundles.sh` at the commit SHA (no checkout), which
re-checks the catalog and checksums (`jq`/`sha256sum`), refuses an existing
prefix, and uploads. It can therefore be re-run on its own for one day if
nothing was uploaded. The speech-recognition workflow applies the same split
and the same shared script: its keyless build downloads from Hugging Face and
its publish job re-verifies the bytes before uploading.

Prerequisites (repository settings, not code):

- Secrets `SCW_ACCESS_KEY` and `SCW_SECRET_KEY`: an API key with object list,
  read and write on this bucket only; write must include `s3:PutObjectAcl`
  (Scaleway's `ObjectStorageObjectsWrite` already grants it, so no extra
  permission is normally needed). If the bucket has a bucket policy, it must
  allow that action and anonymous reads.
- Variables `SCW_BUCKET=translation-models` and `SCW_REGION=nl-ams`.
- The bucket is the site root. The workflow uploads every bundle, checksum and
  the catalog as `public-read`; no manual visibility step is needed.
- Manual runs must be dispatched from `main`.

An existing `translation/<version>/`, `speech-recognition/<version>/` or
`text-to-speech/<version>/` prefix is refused unless it is a manual run with
`overwrite`; a tag run never overwrites. That prefix check runs in `publish`,
late, so a publish-only re-run cannot skip it. Deploy runs share one
concurrency group and never run in parallel. Missing `SCW_*` values, a listing
error, a failed probe or a failed upload fails closed and leaves the live
module catalog unchanged.

The single `overwrite` input reaches text-to-speech too. If a manual
`overwrite` run targets a version whose `text-to-speech/<version>/` prefix
already exists, those files are replaced with freshly built bytes, whose
sha256 would differ from any ledger entry recorded earlier for that version.
A tag run never takes that path.

Accepted limitations (owner decisions, not fixed here):

- One `overwrite` input reaches every module, so a manual `overwrite` run
  rebuilds and replaces each module's files at that version, not only the
  module whose upload failed; a half-finished run leaves a mix of old and new
  bundles under that module's prefix while its `models.json` stays the old
  one, so re-run to converge. A tag run that fails mid-upload likewise needs a
  manual `overwrite` run. Because that recovery rewrites the modules that were
  already healthy, prefer a new patch tag: it publishes a fresh version without
  touching the existing one.
- After the first `v2.0.0` overwrite, `pack-acceptance` goes red until pins,
  scorecards and bands are re-pinned in a follow-up commit.

## Quality evaluation

Shipped quality is measured, gated and recorded by two CLIs (see
`PIPELINE.md` and `evals/README.md` for the full contract):

```bash
# Score one direction against the pinned FLORES-200 snapshot:
uv run python -m versta.eval --source en --target es --bundle output/en-es-bundle.tar.gz
# Gate the result against the direction's evals/ ledger history and record it:
uv run python -m versta.eval.gate --result output/evals/en-es.json --record
```

A refresh fails the gate on chrF regression > 1.0 vs. its predecessor;
overrides require a written reason that lands in the checked-in ledger and
the generated release eval-summary markdown.

## Verification

Evaluation corpora used by the quality gates are hash-pinned snapshots fetched
via `versta.eval.corpora` — see `evals/corpora/README.md` and the section in
`PIPELINE.md`.

Bundles are produced deterministically: identical inputs yield byte-identical
`.tar.gz` output, so exports can be verified by comparing SHA-256 checksums
between runs or machines (set `SOURCE_DATE_EPOCH` to pin a non-default
timestamp; see `PIPELINE.md`).

Produced artifacts are validated fail-fast against the app's loader schema
(`versta/schema.py`): per-direction `metadata.json`, the bundle-level
metadata, the archive contents and the generated catalog.

The test suite (including a hermetic smoke export against a mocked registry)
and the linters run in CI (`.github/workflows/ci.yml`):

```bash
uv sync
uv run pytest -v
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

See `PIPELINE.md` for the pipeline architecture, the app contract and the
reproducibility guarantees.

## Pack acceptance probing (NEU-58)

A bundle is not proven by passing the shape gates above — it is proven when
it *loads and translates*. `versta.probe` is the pack acceptance runner:
checksum → the same metadata/parse gate the app goes through
(`versta/schema.py`) → loads each declared direction through `leanmt-probe`
(the pinned Versta.Leanmt host binary, built with the exact
`leanmt::Package`/`Model::Config` mapping the app's JNI bridge uses, with
app-default decode) → translates the packaged traveler probe corpus
(`versta/probe/corpora/`, 40 sentences per direction covering numbers, times,
prices, addresses, directions, emergencies) → writes one scorecard JSON per
bundle to `scorecards/`.

```bash
uv run python -m versta.probe \
    --bundle output/en-es-bundle.tar.gz \
    --probe_bin <path-to-leanmt-probe> \
    --output_dir output/probe \
    --expect pass            # '--expect direction-fail' for the adversarial control
```

Exit 0 iff the outcome matches `--expect`. The v1 gates are load and the
chrF direction floor (the NEU-19 mislabeled-direction class); digit
preservation (NEU-30), p50/p95 latency and peak RSS are measured and
published on every scorecard and become publish gates in NEU-60 once bands
are calibrated from the first full sweep.

## Full-catalog sweep (NEU-61)

`versta.probe.sweep` probes every bundle the published catalog serves: it
downloads each `<slug>-bundle.tar.gz` from `models.versta.app`, verifies the
served checksums against `pack-acceptance/pins.json` (`published` section),
re-packs each payload through the production `versta.bundle` path (published
v2.0.0 manifests predate the NEU-25 `leanmt_binary_version` handshake; payload
bytes are unchanged by re-packing), and probes every declared direction —
63 directions across 32 bundles. One scorecard per bundle plus an aggregate
`sweep-summary.json` (schema `versta.pack-sweep/1`) are written; a single
bundle's failure never aborts the sweep, because "no bundle ships unproven"
needs the whole defect list in one pass.

```bash
uv run python -m versta.probe.sweep \
    --bundles_dir output/published \
    --probe_bin <path-to-leanmt-probe> \
    --output_dir output/sweep
```

The per-direction chrF floors in the corpora are calibrated from the measured
sweep — not static guesses (language distance varies): `versta.probe.calibrate`
sets each floor from the sweep summary with
`floor = max(15.0, min(0.45 * chrf, chrf - 20))`. Floors therefore separate a
healthy pack from a direction-mislabeled one (the adversarial control
collapses to chrF ~22, below every calibrated floor) without flapping on
honest engine jitter. Re-calibration is a dedicated re-baseline commit with
the sweep summary attached, same discipline as the bench baselines.

The adversarial negative control is built from a real payload with swapped
direction claims:

```bash
uv run python -m versta.probe.adversarial --model_dir output/en-es --output_dir output/adversarial
```

on the `ubuntu-24.04-arm` CI runner this all runs end to end on every commit
(`.github/workflows/pack-acceptance.yml`), against served-artifact contents
pinned in `pack-acceptance/pins.json` (content SHA-256s, bench-baseline
re-pinning discipline). The committed first-sweep baseline lives in
`scorecards/`: one card per published bundle (32 pairs) plus the
`es-en.adversarial` negative control and the `sweep-summary.json` aggregate;
the card schema is `versta.pack-scorecard/1` (field guide:
`scorecards/README.md`), dispatching on the named schema string and joining
the eval ledger on `bundle.sha256`.
