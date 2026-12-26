#!/bin/sh
# Chat with the pinned model in the terminal. Type q to quit, r to reset.
# Extra arguments go to mlx_lm.chat, for example: ./chat.sh --system-prompt "Be brief."
set -e
cd "$(dirname "$0")"
MODEL=models/LFM2.5-350M
# Download only if the weights are missing, for example after a fresh clone.
if [ ! -f "$MODEL/model.safetensors" ]; then
  uv run --frozen hf download LiquidAI/LFM2.5-350M \
    --revision 9921cd4d82c0e3986887aa4b376f9446729ef8a3 --local-dir "$MODEL"
fi
exec uv run --frozen mlx_lm.chat --model "$MODEL" --temp 0.1 --max-tokens 1024 "$@"
