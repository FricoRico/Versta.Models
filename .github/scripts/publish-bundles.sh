#!/usr/bin/env bash
# Shared publish step for Versta.Models deploy workflows.
#
# Usage: publish-bundles.sh <module> <catalog> <export_dir> <flat|nested>
#
# The deploy workflows fetch this file at the commit SHA into $RUNNER_TEMP and
# run it in the key-holding publish job, which never checks out or builds. It
# re-verifies the downloaded artifact against the catalog (version, exact
# URLs/files, checksum sidecars and sizes) before contacting the bucket,
# refuses an existing <module>/<version>/ prefix unless OVERWRITE is exactly
# "true", uploads every bundle and sidecar as public-read, and uploads the
# catalog last. Verification failures and upload failures exit non-zero, so a
# failed run never replaces the live catalog.
#
# Inputs (environment): VERSION, OVERWRITE (optional, default false),
# SCW_ACCESS_KEY, SCW_SECRET_KEY, SCW_BUCKET, SCW_REGION.
# The catalog shape is "flat" (an array of entries) or "nested" (an array of
# groups of entries, where entries in a group may share one bundle URL).
set -euo pipefail
export LC_ALL=C

fail() {
  echo "::error::$1" >&2
  exit 1
}

module="${1:-}"
catalog="${2:-}"
export_dir="${3:-}"
shape="${4:-}"

if [ -z "$module" ] || [ -z "$catalog" ] || [ -z "$export_dir" ] || [ -z "$shape" ]; then
  fail "usage: publish-bundles.sh <module> <catalog> <export_dir> <flat|nested>"
fi
[ -n "${VERSION:-}" ] || fail "VERSION is not set"
[ -n "${SCW_ACCESS_KEY:-}" ] || fail "SCW_ACCESS_KEY is not set"
[ -n "${SCW_SECRET_KEY:-}" ] || fail "SCW_SECRET_KEY is not set"
[ -n "${SCW_BUCKET:-}" ] || fail "SCW_BUCKET is not set"
[ -n "${SCW_REGION:-}" ] || fail "SCW_REGION is not set"

case "$shape" in
  flat | nested) ;;
  *) fail "catalog shape must be 'flat' or 'nested', got '$shape'" ;;
esac

[ -f "$catalog" ] || fail "catalog '$catalog' is missing"
[ -d "$export_dir" ] || fail "export directory '$export_dir' is missing"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

rows_file="$tmpdir/rows.tsv"
referenced_file="$tmpdir/referenced.txt"
referenced_sorted="$tmpdir/referenced.sorted"
found_file="$tmpdir/found.txt"

# ---- Verify the artifact before any call to the bucket ----------------------

jq -e . "$catalog" >/dev/null 2>&1 || fail "catalog '$catalog' is not valid JSON"
[ "$(jq -r 'type' "$catalog")" = "array" ] \
  || fail "catalog '$catalog' is not a top-level array"

if [ "$shape" = "flat" ]; then
  jq -e 'length > 0 and all(.[]; type == "object")' "$catalog" >/dev/null 2>&1 \
    || fail "flat catalog must be a non-empty array of entries"
else
  jq -e 'length > 0 and all(.[]; type == "array" and length > 0)' "$catalog" \
    >/dev/null 2>&1 \
    || fail "nested catalog must be a non-empty array of non-empty groups"
  jq -e 'all(.[][]; type == "object")' "$catalog" >/dev/null 2>&1 \
    || fail "nested catalog entries must be objects"
fi

required='(.version | type == "string") and (.size | type == "number") and (.bundle | type == "string") and (.checksum | type == "string")'
if [ "$shape" = "flat" ]; then
  jq -e "all(.[]; $required)" "$catalog" >/dev/null 2>&1 \
    || fail "each catalog entry needs a string version, numeric size, string bundle and string checksum"
  jq -r '.[] | [.version, (.size | tostring), .bundle, .checksum] | @tsv' \
    "$catalog" >"$rows_file" || fail "could not read the catalog entries"
else
  jq -e "all(.[][]; $required)" "$catalog" >/dev/null 2>&1 \
    || fail "each catalog entry needs a string version, numeric size, string bundle and string checksum"
  jq -r '.[][] | [.version, (.size | tostring), .bundle, .checksum] | @tsv' \
    "$catalog" >"$rows_file" || fail "could not read the catalog entries"
fi

base="https://models.versta.app/$module/$VERSION/"
declare -A seen_bundles=()
declare -A seen_checksums=()
: >"$referenced_file"
entry=0

while IFS=$'\t' read -r version size bundle checksum; do
  entry=$((entry + 1))
  where="$module entry $entry"

  [ "$version" = "$VERSION" ] \
    || fail "$where: catalog version '$version' does not equal '$VERSION'"

  bundle_name="${bundle#"$base"}"
  [ "$bundle_name" != "$bundle" ] \
    || fail "$where: bundle URL '$bundle' is not under $base"
  case "$bundle_name" in
    "" | */*) fail "$where: bundle URL '$bundle' must name one file under $base" ;;
    *.tar.gz) ;;
    *) fail "$where: bundle file '$bundle_name' is not a .tar.gz" ;;
  esac

  checksum_name="${bundle_name%.gz}.sha256"
  [ "$checksum" = "$base$checksum_name" ] \
    || fail "$where: checksum URL '$checksum' must be '$base$checksum_name'"

  if [ "$shape" = "flat" ]; then
    [ -z "${seen_bundles[$bundle_name]:-}" ] \
      || fail "$where: bundle filename '$bundle_name' is used by more than one entry"
    [ -z "${seen_checksums[$checksum_name]:-}" ] \
      || fail "$where: checksum filename '$checksum_name' is used by more than one entry"
    seen_bundles["$bundle_name"]=1
    seen_checksums["$checksum_name"]=1
  fi

  bundle_path="$export_dir/$bundle_name"
  sidecar_path="$export_dir/$checksum_name"
  [ -f "$bundle_path" ] || fail "$where: bundle '$bundle_name' is missing"
  [ -f "$sidecar_path" ] || fail "$where: checksum '$checksum_name' is missing"

  [[ "$size" =~ ^[0-9]+$ ]] \
    || fail "$where: catalog size '$size' is not a non-negative integer"
  actual_size="$(stat -c '%s' "$bundle_path")"
  [ "$actual_size" = "$size" ] \
    || fail "$where: catalog size $size does not match $bundle_name ($actual_size bytes)"

  expected_digest="$(tr -d '[:space:]' <"$sidecar_path")"
  [[ "$expected_digest" =~ ^[0-9a-f]{64}$ ]] \
    || fail "$where: checksum '$checksum_name' is not a bare SHA-256"
  actual_digest="$(sha256sum "$bundle_path" | awk '{print $1}')"
  [ "$expected_digest" = "$actual_digest" ] \
    || fail "$where: $bundle_name does not match its checksum '$checksum_name'"

  printf '%s\n%s\n' "$bundle_name" "$checksum_name" >>"$referenced_file"
done <"$rows_file"

find "$export_dir" -maxdepth 1 -type f \
  \( -name '*.tar.gz' -o -name '*.tar.sha256' \) \
  -printf '%f\n' | sort >"$found_file" || fail "could not list '$export_dir'"
sort -u "$referenced_file" >"$referenced_sorted"

if ! diff -u "$referenced_sorted" "$found_file" >"$tmpdir/diff.txt" 2>&1; then
  cat "$tmpdir/diff.txt" >&2
  fail "export files do not exactly match the catalog references"
fi

# ---- Contact the bucket only after the artifact fully verifies -------------

endpoint="https://s3.$SCW_REGION.scw.cloud"
export AWS_ACCESS_KEY_ID="$SCW_ACCESS_KEY"
export AWS_SECRET_ACCESS_KEY="$SCW_SECRET_KEY"
export AWS_DEFAULT_REGION="$SCW_REGION"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required
export AWS_RESPONSE_CHECKSUM_VALIDATION=when_required

set +e
count="$(aws s3api list-objects-v2 \
  --endpoint-url "$endpoint" \
  --bucket "$SCW_BUCKET" \
  --prefix "$module/$VERSION/" \
  --max-keys 1 \
  --no-paginate \
  --query KeyCount \
  --output text)"
status=$?
set -e

[ "$status" -eq 0 ] \
  || fail "could not list s3://$SCW_BUCKET/$module/$VERSION/ (refusing to deploy)"
[[ "$count" =~ ^[0-9]+$ ]] \
  || fail "unexpected prefix listing result '$count' (refusing to deploy)"
if [ "$count" -ne 0 ]; then
  if [ "${OVERWRITE:-}" != "true" ]; then
    fail "s3://$SCW_BUCKET/$module/$VERSION/ already exists; only a manual run with overwrite may replace it"
  fi
  echo "manual overwrite run: allowing existing $module/$VERSION/ prefix"
fi

while IFS= read -r name; do
  aws s3 cp "$export_dir/$name" \
    "s3://$SCW_BUCKET/$module/$VERSION/$name" \
    --acl public-read \
    --endpoint-url "$endpoint"
done <"$found_file"

aws s3 cp "$catalog" \
  "s3://$SCW_BUCKET/$module/models.json" \
  --acl public-read \
  --endpoint-url "$endpoint"
