#!/usr/bin/env bash
# Phase 16: start a free local LLM on the Actions runner (llama.cpp server,
# CPU, OpenAI-style /v1/chat/completions on 127.0.0.1:8080) for the event
# flag labeller (configs/meta_events.yaml llm:). GitHub Models was retired
# on 2026-07-30 (its endpoint now answers every request with a plain "OK"),
# so the model runs on the runner itself: no key, no cost.
# Binary and model are pinned and sha256-checked; LLM_DIR is cached by the
# workflow. Usage: scripts/llm_server.sh   (returns once /health is ok)
set -euo pipefail
TAG=b12287                                   # llama.cpp release, 2026-11-11
TAR_SHA=c0f668e710010e273d75634af937500aef4d19834edfed2d8b2608233c3a991a
# Qwen2.5-7B-Instruct Q4_K_M (Apache-2.0), two shards, pinned revision
REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
BASE=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/$REV
SHARDS=("qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db"
        "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf 539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a")
DIR="${LLM_DIR:-$HOME/.cache/qr-llm}"
mkdir -p "$DIR"
if [ ! -x "$DIR/llama-$TAG/llama-server" ]; then
  curl -fsSL -o "$DIR/llama.tgz" "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/llama-$TAG-bin-ubuntu-x64.tar.gz"
  echo "$TAR_SHA  $DIR/llama.tgz" | sha256sum -c -
  tar -xzf "$DIR/llama.tgz" -C "$DIR" && rm "$DIR/llama.tgz"
fi
for row in "${SHARDS[@]}"; do
  read -r f sha <<< "$row"
  if [ ! -f "$DIR/$f" ] || ! echo "$sha  $DIR/$f" | sha256sum -c - >/dev/null 2>&1; then
    curl -fsSL -o "$DIR/$f" "$BASE/$f"
    echo "$sha  $DIR/$f" | sha256sum -c -
  fi
done
BIN="$DIR/llama-$TAG"
LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}" nohup "$BIN/llama-server" -m "$DIR/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" \
  --host 127.0.0.1 --port 8080 -c 4096 -t "$(nproc)" --alias qwen2.5-7b-instruct-q4_k_m \
  > "$DIR/server.log" 2>&1 &
for _ in $(seq 1 300); do
  if curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1; then echo "llm server up ($TAG)"; exit 0; fi
  sleep 1
done
echo "::error::llm server did not come up"; tail -30 "$DIR/server.log"; exit 1
