#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
  echo "Usage: $0 --repo URL --ref BRANCH_OR_TAG_OR_SHA [--profile demo|quick|paper] [--dest DIR]"
}

repo=""
ref=""
profile="demo"
dest="${HOME}/indicscribe"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) repo="$2"; shift 2 ;;
    --ref) ref="$2"; shift 2 ;;
    --profile) profile="$2"; shift 2 ;;
    --dest) dest="$2"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done

[[ -n "$repo" && -n "$ref" ]] || { usage; exit 2; }
[[ "$profile" =~ ^(demo|quick|paper)$ ]] || { echo "Unsupported profile: $profile"; exit 2; }

if [[ -e "$dest" && ! -d "$dest/.git" ]]; then
  echo "Refusing non-repository destination: $dest"
  exit 2
fi
if [[ ! -d "$dest/.git" ]]; then
  git clone --filter=blob:none "$repo" "$dest"
fi
cd "$dest"

actual_origin="$(git remote get-url origin)"
[[ "$actual_origin" == "$repo" ]] || {
  echo "Origin mismatch: expected $repo, found $actual_origin"
  exit 2
}
[[ -z "$(git status --porcelain)" ]] || {
  echo "Refusing to update a dirty repository."
  exit 2
}

git fetch --tags --prune origin
git rev-parse --verify "${ref}^{commit}" >/dev/null 2>&1 || {
  git rev-parse --verify "origin/${ref}^{commit}" >/dev/null
  ref="origin/${ref}"
}
target="$(git rev-parse "${ref}^{commit}")"
head="$(git rev-parse HEAD)"
if [[ "$target" != "$head" ]]; then
  git merge-base --is-ancestor "$head" "$target" || {
    echo "Refusing non-fast-forward update from $head to $target"
    exit 2
  }
  git checkout --detach "$target"
fi

case "$profile" in
  demo) extras="report" ;;
  quick) extras="ml,report" ;;
  paper) extras="all" ;;
esac
python -m pip install -e ".[${extras}]"
indicscribe doctor --json

if [[ "$profile" == "demo" ]]; then
  indicscribe demo --output outputs/colab-demo
else
  config="configs/${profile}.yaml"
  [[ "$profile" != "paper" || -f data/paper/canonical_manifest.parquet ]] || {
    echo "Paper data are absent. Prepare licensed local data before continuing."
    exit 3
  }
  indicscribe run --config "$config"
fi

python scripts/validate_run.py --latest "outputs/colab-${profile}" 2>/dev/null \
  || python scripts/validate_run.py --latest outputs
echo "Bootstrap complete. The pipeline-created run ZIP is safe to download."

