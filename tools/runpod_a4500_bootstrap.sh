#!/usr/bin/env bash
# Runpod A4500 (SM86, 20 GB) bootstrap for qwen4_fast_iq.
# Downloads public weights, packs the abliterated IQ2_S q4iq, compiles the
# Linux sm_86 engine, and starts the OpenAI-compatible server on port 8080.
set -Eeuo pipefail

REPO_URL="${QWEN4_REPO_URL:-https://github.com/Xanglu/qwen4_fast.git}"
REPO_REF="${QWEN4_REPO_REF:-rtx3070-win-opt}"
ROOT="/workspace"
REPO="$ROOT/qwen4_fast"
MODELS="$ROOT/models"
SRC="$ROOT/src"

mkdir -p "$ROOT" "$MODELS/iq2s_abl" "$MODELS/iq3_xxs" "$MODELS/tokenizer-compat" "$SRC"
exec > >(tee -a "$ROOT/bootstrap.log") 2>&1

say() { printf '[bootstrap] %s\n' "$*" >&2; }

on_err() {
  local rc=$?
  say "FAILED rc=$rc; keeping container alive for inspection (log: $ROOT/bootstrap.log)"
  exec sleep 86400
}
trap on_err ERR

if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  say "installing git/curl"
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
if ! command -v nvcc >/dev/null 2>&1; then
  say "nvcc not found in image"
  false
fi
python3 -c 'import numpy' >/dev/null 2>&1 || python3 -m pip install --no-cache-dir numpy
if ! python3 -c 'import tokenizers, jinja2; assert hasattr(tokenizers.Tokenizer, "token_to_id")' >/dev/null 2>&1; then
  python3 -m pip install --no-cache-dir 'tokenizers<1' jinja2
fi

if [ ! -d "$REPO/.git" ]; then
  say "cloning $REPO_URL ($REPO_REF)"
  git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$REPO"
fi
cd "$REPO"

sha_ok() {
  local f="$1" want="$2"
  [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$want" ]
}

download() {
  local url="$1" out="$2"
  if [ -s "$out" ]; then
    say "resuming download: $(basename "$out")"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$out" "$url"
  else
    say "downloading: $(basename "$out")"
    curl -fL --retry 5 --retry-delay 3 -o "$out" "$url"
  fi
}

Q4IQ="$MODELS/iq2s_abl/qwen4_iq.q4iq"
Q4IQ_SHA="47ce53e1676f71854238c3a70d16f7e6c7dc33f217065721973d46ac84afa81b"
if ! sha_ok "$Q4IQ" "$Q4IQ_SHA"; then
  SRC_GGUF="$SRC/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf"
  if [ ! -f "$SRC_GGUF" ] || [ "$(stat -c%s "$SRC_GGUF")" != "13386391840" ]; then
    download "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf" "$SRC_GGUF"
  fi
  say "packing abliterated IQ2_S q4iq"
  python3 tools/pack_gguf_iq.py --gguf "$SRC_GGUF" --out "$Q4IQ"
  if ! sha_ok "$Q4IQ" "$Q4IQ_SHA"; then
    say "q4iq SHA256 mismatch: $(sha256sum "$Q4IQ")"
    false
  fi
  rm -f "$SRC_GGUF"
fi
say "q4iq verified"

PLE="$MODELS/iq2s_abl/ple_q6kxl.gguf"
PLE_SHA="537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
if ! sha_ok "$PLE" "$PLE_SHA"; then
  download "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" "$PLE"
  if ! sha_ok "$PLE" "$PLE_SHA"; then
    say "PLE SHA256 mismatch: $(sha256sum "$PLE")"
    false
  fi
fi
say "PLE verified"

DF="$MODELS/iq3_xxs/dflash2_q4.q4iq"
DF_SHA="315ed661c82d1be9ca05885bb631689ac075f2e732137939a26d355168d4d208"
if ! sha_ok "$DF" "$DF_SHA"; then
  download "https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/resolve/main/iq3_xxs/dflash2_q4.q4iq" "$DF"
  if ! sha_ok "$DF" "$DF_SHA"; then
    say "dflash SHA256 mismatch: $(sha256sum "$DF")"
    false
  fi
fi
say "dflash verified"

TOKDIR="$MODELS/tokenizer-compat"
for f in tokenizer.json tokenizer_config.json chat_template.jinja vocab.json merges.txt; do
  if [ ! -s "$TOKDIR/$f" ]; then
    download "https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/resolve/main/tokenizer-compat/$f" "$TOKDIR/$f"
  fi
done
if ! sha_ok "$TOKDIR/tokenizer.json" "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"; then
  say "tokenizer.json SHA256 mismatch"
  false
fi
say "tokenizer verified"

if [ ! -x ./qwen4_fast_iq ] || [ -n "$(find csrc -type f -newer ./qwen4_fast_iq -print -quit)" ]; then
  say "compiling qwen4_fast_iq for sm_86"
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc \
    -gencode arch=compute_86,code=sm_86 \
    csrc/engine_iq.cu csrc/kernels_moe.cu csrc/host_wait.cpp \
    -lcublas -lcublasLt -o qwen4_fast_iq.new
  mv -f qwen4_fast_iq.new qwen4_fast_iq
fi

say "starting qwen4_fast_iq server on 0.0.0.0:8080"
export PYTHONUNBUFFERED=1
exec python3 tools/serve.py \
  --host 0.0.0.0 --port 8080 \
  --models-dir "$MODELS" \
  --iq-model "$Q4IQ" \
  --ple-gguf "$PLE" \
  --tokenizer "$TOKDIR" \
  --kv int4 --mode hybrid --max-seq 262144 \
  --no-expert-profile --prefix-cache-slots 8 \
  --pf-chunk 4096 --vram-reserve-mb 768 --ple-io direct --tree-stop-p 0 \
  --model-id qwen4-35b-a3b-iq2s-abl \
  --api-key "$QWEN4_API_KEY"
