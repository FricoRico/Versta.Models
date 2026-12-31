# speech-recognition

Exports TinyASR INT4 speech models plus the Silero VAD model from the pinned
`TelegramMessenger/TinyASR` Hugging Face revision and bundles them for the
Versta app. Run every command from this directory after `uv sync`.

```bash
# Download one speech model plus the VAD model.
uv run python -m versta.export --model fr-de

# Bundle the exported model into a tarball plus SHA-256 sidecar.
uv run python -m versta.bundle --input_dir output/fr-de

# Export every catalogued model and write the refreshed catalog.
uv run python -m versta.batch --version v1.2.3 --input_file models.json --output_dir output/export
```

Upstream already publishes runtime-format INT4 models, so export is download,
unpack and package; nothing is converted or re-quantised. The source is pinned
to `TelegramMessenger/TinyASR` at the full commit SHA
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, and the published `tinyasr` 0.1.0
`include/tinyasr.h` documents the uncompressed `.tzf` plus `silero_vad.onnx`
load form. Each bundle carries the uncompressed `<model>.tzf`,
`silero_vad.onnx`, the model and bundle metadata, and the upstream Apache-2.0
`LICENSE` with a `NOTICE` covering the TinyASR, kotib.ai and Silero VAD
attribution.

`versta.batch --version` is required and stamps that version into every bundle
metadata and catalog entry. The checked-in catalog holds one bundle per
upstream model (38 at the pinned revision), with `architectures: ["TinyASR"]`
and each entry's languages taken from the model name, e.g. `fr-de` is
`["fr", "de"]`.

## Deploying

The `deploy` workflow (a pushed `vX.Y.Z` tag or a manual run from `main`)
publishes the catalog's bundles and their `.sha256` sidecars under
`speech-recognition/<version>/`, then uploads `speech-recognition/models.json`
last. The injected version is stamped into each bundle's metadata and into every
catalog entry and URL path, so all bundles release together. When a new catalog
introduces a new architecture, sequence the deploy after the app knows it:
Android release builds fail the strict catalog gate until then. The keyless
build job never sees the Scaleway keys; a separate publish job fetches the
shared `.github/scripts/publish-bundles.sh` at the commit SHA, re-verifies the
exact bytes and uploads them. A tag run refuses an existing
`speech-recognition/<version>/` prefix; only a manual run with `overwrite` may
replace it. Nothing is committed back. See `AGENTS.md` for module conventions.
