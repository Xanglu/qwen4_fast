#!/usr/bin/env bash
# Runpod A5000 bootstrap for upstream chenwainuo/qwen4_fast (v0.4.1, sm_86)
# using the GSQ-RCO abliterated Q4_K_S trunk packed into the upstream ud_iq4_xs slot.
set -Eeuo pipefail

ROOT="/workspace"
REPO="$ROOT/qwen4_fast"
MODELS="$ROOT/models"
SRC="$ROOT/src"
UPSTREAM_URL="https://github.com/chenwainuo/qwen4_fast.git"
UPSTREAM_TAG="v0.4.1"
RELEASE_URL="https://github.com/chenwainuo/qwen4_fast/releases/download/v0.4.1/qwen4_fast-linux-x86_64.tar.gz"
RELEASE_SHA="6edbe2825a135fcc62895f2e76011927bc668a300cb62dd3a8638415e9aa1637"
HF_W="https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/resolve/main"
HF_ABL="https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main"
mkdir -p "$ROOT" "$MODELS" "$SRC"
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

fetch() {
  local url="$1" out="$2" size="$3"
  python3 - "$url" "$out" "$size" <<'PY'
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
url, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
if os.path.exists(out) and os.path.getsize(out) == size:
    print(f"cached {out}", flush=True)
    raise SystemExit(0)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
tmp = out + ".part"
with open(tmp, "wb") as f:
    f.truncate(size)
seg = 32 << 20
nseg = (size + seg - 1) // seg

def work(i):
    start = i * seg
    end = min(size, (i + 1) * seg) - 1
    want = end - start + 1
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Range": f"bytes={start}-{end}",
            })
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) != want:
                raise IOError(f"short read {len(data)} != {want}")
            with open(tmp, "r+b") as f:
                f.seek(start)
                f.write(data)
            return want
        except Exception as e:
            last = e
            time.sleep(2 + attempt)
    raise RuntimeError(f"range {start}-{end} failed: {last}")

t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    done = 0
    for n in ex.map(work, range(nseg)):
        done += n
os.replace(tmp, out)
print(f"downloaded {out}: {done/1048576:.1f} MiB in {time.time()-t0:.1f}s", flush=True)
PY
}

say "downloading tokenizer / PLE / drafter"
fetch "$HF_W/tokenizer-compat/tokenizer.json" "$MODELS/tokenizer-compat/tokenizer.json" 13305274
fetch "$HF_W/tokenizer-compat/tokenizer_config.json" "$MODELS/tokenizer-compat/tokenizer_config.json" 8645
fetch "$HF_W/tokenizer-compat/chat_template.jinja" "$MODELS/tokenizer-compat/chat_template.jinja" 11897
fetch "$HF_W/tokenizer-compat/vocab.json" "$MODELS/tokenizer-compat/vocab.json" 6970804
fetch "$HF_W/tokenizer-compat/merges.txt" "$MODELS/tokenizer-compat/merges.txt" 3600846
fetch "$HF_W/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" "$MODELS/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" 11520258240
fetch "$HF_W/iq3_xxs/dflash2_q4.q4iq" "$MODELS/iq3_xxs/dflash2_q4.q4iq" 421546496

ABL_Q4="$SRC/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
Q4IQ="$MODELS/ud_iq4_xs/qwen4_ud_iq4xs.q4iq"
if [ ! -s "$Q4IQ" ] || [ "$(stat -c%s "$Q4IQ")" -lt 18000000000 ]; then
  rm -f "$Q4IQ"
  say "downloading abliterated UD-IQ4_XS GGUF"
  fetch "$HF_ABL/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf" "$ABL_Q4" 20516282464
  say "packing abliterated UD-IQ4_XS -> q4iq"
  mkdir -p "$MODELS/ud_iq4_xs"
  python3 tools/pack_gguf_iq.py --gguf "$ABL_Q4" --out "$Q4IQ"
  rm -f "$ABL_Q4"
  if [ "$(stat -c%s "$Q4IQ")" -lt 18000000000 ]; then
    say "packed q4iq unexpectedly small"
    false
  fi
fi

for f in "$Q4IQ" \
         "$MODELS/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
         "$MODELS/iq3_xxs/dflash2_q4.q4iq" \
         "$MODELS/tokenizer-compat/tokenizer.json"; do
  if [ ! -s "$f" ]; then
    say "missing expected file: $f"
    false
  fi
done
say "weights verified: $(du -sh "$MODELS" | cut -f1)"

export PYTHONUNBUFFERED=1
say "starting upstream qwen4_fast server (abliterated UD-IQ4_XS) on 0.0.0.0:8080"
python3 tools/serve.py \
  --host 0.0.0.0 --port 8080 \
  --models-dir "$MODELS" \
  --track ud_iq4_xs \
  --max-seq 262144 --kv int4 \
  --api-key "$QWEN4_API_KEY"
