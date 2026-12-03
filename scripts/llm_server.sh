#!/usr/bin/env bash
# Phase 16: start a free local LLM on the Actions runner (llama.cpp server,
# CPU, OpenAI-style /v1/chat/completions on 127.0.0.1:8080) for the event
# flag labeller (configs/meta_events.yaml llm:). GitHub Models was retired
# on 2026-07-30, so the model runs on the runner itself: no key, no cost.
# Binary and model are pinned and sha256-checked; LLM_DIR is cached by the
# workflow. Usage: scripts/llm_server.sh   (returns once /health is ok)
set -euo pipefail
TAG=b12287                                   # llama.cpp release, 2026-11-11
TAR_SHA=c0f668e710010e273d75634af937500aef4d19834edfed2d8b2608233c3a991a
MODEL_URL=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_SHA=6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e   # Qwen2.5-1.5B-Instruct Q4_K_M, Apache-2.0
DIR="${LLM_DIR:-$HOME/.cache/qr-llm}"
mkdir -p "$DIR"
if [ ! -x "$DIR/llama-$TAG/llama-server" ]; then
  curl -fsSL -o "$DIR/llama.tgz" "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/llama-$TAG-bin-ubuntu-x64.tar.gz"
  echo "$TAR_SHA  $DIR/llama.tgz" | sha256sum -c -
  tar -xzf "$DIR/llama.tgz" -C "$DIR" && rm "$DIR/llama.tgz"
fi
if [ ! -f "$DIR/model.gguf" ] || ! echo "$MODEL_SHA  $DIR/model.gguf" | sha256sum -c - >/dev/null 2>&1; then
  curl -fsSL -o "$DIR/model.gguf" "$MODEL_URL"
  echo "$MODEL_SHA  $DIR/model.gguf" | sha256sum -c -
fi
BIN="$DIR/llama-$TAG"
LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}" nohup "$BIN/llama-server" -m "$DIR/model.gguf" \
  --host 127.0.0.1 --port 8080 -c 4096 -t "$(nproc)" --alias qwen2.5-1.5b-instruct-q4_k_m \
  > "$DIR/server.log" 2>&1 &
for _ in $(seq 1 120); do
  if curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1; then echo "llm server up ($TAG)"; exit 0; fi
  sleep 1
done
echo "::error::llm server did not come up"; tail -30 "$DIR/server.log"; exit 1
