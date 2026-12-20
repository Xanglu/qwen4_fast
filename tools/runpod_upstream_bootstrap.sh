#!/usr/bin/env bash
# Runpod A5000 bootstrap for upstream chenwainuo/qwen4_fast (v0.4.1, sm_86).
# Uses the prebuilt Linux release binary and the upstream UD-IQ4_XS weights.
set -Eeuo pipefail

ROOT="/workspace"
REPO="$ROOT/qwen4_fast"
MODELS="$ROOT/models"
UPSTREAM_URL="https://github.com/chenwainuo/qwen4_fast.git"
UPSTREAM_TAG="v0.4.1"
RELEASE_URL="https://github.com/chenwainuo/qwen4_fast/releases/download/v0.4.1/qwen4_fast-linux-x86_64.tar.gz"
RELEASE_SHA="6edbe2825a135fcc62895f2e76011927bc668a300cb62dd3a8638415e9aa1637"
mkdir -p "$ROOT" "$MODELS"
exec > >(tee -a "$ROOT/bootstrap.log") 2>&1

say() { printf '[bootstrap-upstream] %s\n' "$*" >&2; }
on_err() {
  local rc=$?
  say "FAILED rc=$rc; keeping container alive for inspection (log: $ROOT/bootstrap.log)"
  exec sleep 86400
}
trap on_err ERR

if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y --no-install-recommends git curl ca-certificates
fi

if [ -z "${QWEN4_API_KEY:-}" ]; then
  if [ -f "$ROOT/.qwen4_api_key" ]; then
    QWEN4_API_KEY="$(cat "$ROOT/.qwen4_api_key")"
  else
    umask 077
    QWEN4_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
    printf '%s\n' "$QWEN4_API_KEY" > "$ROOT/.qwen4_api_key"
    chmod 600 "$ROOT/.qwen4_api_key"
  fi
fi
export QWEN4_API_KEY

say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1 2>/dev/null || echo unknown)"

if ! python3 -c 'import tokenizers, jinja2; assert hasattr(tokenizers.Tokenizer, "token_to_id")' >/dev/null 2>&1; then
  python3 -m pip install --no-cache-dir 'tokenizers<1' jinja2
fi

if [ ! -d "$REPO/.git" ]; then
  say "cloning upstream $UPSTREAM_TAG"
  git clone --depth 1 --branch "$UPSTREAM_TAG" "$UPSTREAM_URL" "$REPO"
fi
cd "$REPO"

if [ ! -x ./qwen4_fast_iq ]; then
  say "downloading prebuilt Linux release $UPSTREAM_TAG"
  TMP_TGZ="/tmp/qwen4_fast-linux-x86_64.tar.gz"
  curl -fL --retry 5 --retry-delay 3 -o "$TMP_TGZ" "$RELEASE_URL"
  printf '%s  %s\n' "$RELEASE_SHA" "$TMP_TGZ" | sha256sum -c -
  tar -xzf "$TMP_TGZ" -C "$REPO"
  chmod +x ./qwen4_fast_iq ./qwen4_fast
  rm -f "$TMP_TGZ"
fi
say "engine binary: $(ls -l ./qwen4_fast_iq | awk '{print $5, $9}')"

say "downloading upstream UD-IQ4_XS weights"
python3 tools/download_weights.py --track ud_iq4_xs --models-dir "$MODELS" --workers 8

for f in "$MODELS/ud_iq4_xs/qwen4_ud_iq4xs.q4iq" \
         "$MODELS/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
         "$MODELS/iq3_xxs/dflash2_q4.q4iq" \
         "$MODELS/tokenizer-compat/tokenizer.json"; do
  if [ ! -s "$f" ]; then
    say "missing expected file: $f"
    false
  fi
done
say "weights verified"

export PYTHONUNBUFFERED=1
say "starting upstream qwen4_fast server on 0.0.0.0:8080"
exec python3 tools/serve.py \
  --host 0.0.0.0 --port 8080 \
  --models-dir "$MODELS" \
  --track ud_iq4_xs \
  --api-key "$QWEN4_API_KEY" \
  --prefix-cache-slots 8 --vram-reserve-mb 768 \
  --ple-io direct --tree-stop-p 0
