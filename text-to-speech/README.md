# text-to-speech

Supertonic 3 voice-model conversion and bundling for the Versta app. The
`supertonic3` bundle (v2.0.0) is the current ship: Supertonic 3 converted to
MNN int8.

## Supertonic 3 → MNN

Pipeline: pinned upstream download → sha256-verified passthroughs →
MNNConvert per stage (fp32 control, fp16 gate reference, int8 shipped) →
seeded numerics verification → lint → deterministic tarball + sha256 →
feed entry → ledger append.

```bash
uv sync
git submodule update --init vendor/mnn   # MNN 3.6.1, provides MNNConvert

# 1. Convert (fails closed on any upstream content drift). The repository pin
#    lives at UPSTREAM_REVISION in versta/sources.py; the deploy reads it and
#    accepts no revision input.
uv run python -m versta.convert --upstream_revision <commit-sha>

# 2. Verify numerics vs the ONNX fp32 reference (seeded; int8 must gate-pass)
uv run python -m versta.verify \
  --snapshot <snapshot dir from step 1> --converted output/supertonic3 \
  --upstream_revision <commit-sha> --output output/supertonic3/verification.json

# 3. Build the shippable bundle (int8-only; ≤120 MB cap enforced). The
#    tarball uses the two-level STT layout: a root metadata.json manifest
#    plus the model tree under supertonic3/.
uv run python -m versta.bundle --converted output/supertonic3 --version v2.0.0

# 4. Record the release in the checked-in conversion ledger (refuses a
#    failed gate without an explicit --override_reason)
uv run python -m versta.record --converted output/supertonic3 \
  --bundle output/supertonic3-bundle.tar.gz --version v2.0.0

# 5. Merge the feed entry (models.json) with the measured tarball size
uv run python -m versta.feed --version v2.0.0 \
  --bundle output/supertonic3-bundle.tar.gz
```

- **Precisions:** int8 ships. fp16/fp32 exist only as quality-gate
  references (NEU-64 decision 4; the fp16 set is 191 MB and breaks the
  120 MB budget, and per-language precision is impossible with shared
  weights).
- **Determinism:** probe inputs are seeded (`--seed`, default 42) and every
  MNN run is repeated bit-exact; the conversion/engine RNG split is a
  contract item with the native engine (seeded `std::mt19937` on the device
  side, 3/6).
- **Verification gates** live in `versta/config.py`,
  calibrated to the NEU-64 spike table (int8 LSD vs fp32 ≈ 7.5–15 dB is
  expected divergence, not failure; fp16 rows are informational only).
- **OpenRAIL:** the bundle carries the upstream BigScience Open RAIL-M
  `LICENSE`, a generated README with the §III.4 modification notice, and
  attribution; the bundler lints these into existence.
- **Ledger:** each shipped version appends one entry to
  `evals/ledger/supertonic3.json` (schema `versta.tts-conversion-ledger/1`)
  with source revision, toolchain, artifact hashes and the verification
  report — append-only, atomic writes, same conventions as the
  versta.eval ledger.

## Deploying to models.versta.app

The `deploy` workflow (a pushed `vX.Y.Z` tag or a manual run from `main`)
publishes the `supertonic3` bundle at that version through
`.github/workflows/deploy-text-to-speech.yml`, alongside the other modules.
There is no revision input: the keyless build reads `UPSTREAM_REVISION` from
`versta/sources.py`, converts that pinned commit, and never reads a branch or
tag name. Bump the revision and its passthrough hashes in one reviewed diff.

The keyless `build` job (`ubuntu-24.04`) needs the MNN 3.6-series Python
bindings that `versta.verify` imports; `pyproject.toml` declares them as
`mnn>=3.6,<3.7; sys_platform == 'linux'`. The job imports the bindings,
prints the version and refuses anything outside the vendored 3.6 series. If
the wheel's executable stack needs the remedy OCR documents (clearing the
X bit of `PT_GNU_STACK` on `_mnncengine*.so`, as
`versta.train.glyphmatte.fix_mnn_execstack` does there), apply it in that
build job only; if the bindings still cannot load, the deploy fails rather
than skipping the numerics gate. Building from the `vendor/mnn` submodule
remains the fallback.

Every gate fails closed: passthrough sha256 checks, the numerics gate, bundle
lint and the 120 MB cap. The build then merges `models.json` in a copy and
passes the tarball, `.sha256` and catalog to a separate publish job. The
publish job runs no checkout or build tooling, re-verifies the bytes with the
shared `.github/scripts/publish-bundles.sh` (`flat` shape), uploads
`text-to-speech/<version>/supertonic3-bundle.tar.gz` and its `.sha256` as
`public-read`, and uploads `text-to-speech/models.json` last. Bundle metadata,
the catalog entry version and the URL path all carry the tag version. A tag
run never overwrites; a manual run may set `overwrite`.

The deploy does not run `versta.record` and changes no file in the repository.
It keeps `conversion-record.json` and `verification.json` as run artifacts
(with an artifact name that includes the run attempt), so a later
`versta.record` run needs those two files plus the published tarball.

`overwrite` reaches this module too. Conditionally: if a manual `overwrite`
run targets a version whose `text-to-speech/<version>/` prefix already exists,
those files are replaced with freshly built bytes, whose sha256 would differ
from any ledger entry recorded earlier for that version. A tag run never
reaches that path.

## Tests

```bash
uv run pytest tests/
```

The MNN bindings (`mnn>=3.6,<3.7`) are declared only on Linux. Only
`test_supertonic3_verify.py::test_real_mnn_bindings_match_the_vendored_series`
imports them; it runs where they are declared and fails rather than skips when
they are missing. The rest of the suite runs on any platform.
