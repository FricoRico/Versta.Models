# speech-recognition

Exports whisper.cpp (ggml) speech recognition models plus the Silero-VAD model
from Hugging Face and bundles them for the Versta app. Run every command from
this directory after `uv sync`.

```bash
# Download one model variant plus the VAD model.
uv run python -m versta.export --model ggerganov/whisper.cpp --model-type small-q8_0

# Bundle the exported model into a tarball plus SHA-256 sidecar.
uv run python -m versta.bundle --input_dir output/small-q8_0

# Export every catalogued bundle and write the refreshed catalog.
uv run python -m versta.batch --version v1.2.3 --input_file models.json --output_dir output/export
```

`versta.batch --version` is required and stamps that version into every bundle
metadata and catalog entry. The checked-in catalog holds four bundles — the
Whisper Small and Medium models, each in the regular and Q4_K quantisation —
exported from their catalogued `base_model` and `id`.

## Deploying

The `deploy` workflow (a pushed `vX.Y.Z` tag or a manual run from `main`)
publishes the catalog's four bundles and their `.sha256` sidecars under
`speech-recognition/<version>/`, then uploads `speech-recognition/models.json`
last. The injected version is stamped into each bundle's metadata and into every
catalog entry and URL path, so all four release together. The keyless build job
never sees the Scaleway keys; a separate publish job fetches the shared
`.github/scripts/publish-bundles.sh` at the commit SHA, re-verifies the exact
bytes and uploads them. A tag run refuses an existing
`speech-recognition/<version>/` prefix; only a manual run with `overwrite` may
replace it. Nothing is committed back. See `AGENTS.md` for module conventions.
