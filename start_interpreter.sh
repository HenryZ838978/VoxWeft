#!/bin/bash
# Start VoxWeft runtime (bridge :8133 + serve :3100) using LM Studio as the translation LLM.
# Usage: ./start_interpreter.sh [lmstudio-model-identifier]   (default: hy-mt3)
# Prereq: the Hy-MT3 model is loaded in LM Studio under that identifier and its server is on :1234:
#   ~/.lmstudio/bin/lms server start --port 1234
#   ~/.lmstudio/bin/lms load <model-key from `lms ls`> --identifier hy-mt3
cd ~/VoxWeft && source .venv/bin/activate
M=~/.voxweft/models
export VOXWEFT_MODEL_DIR=$M VOXWEFT_ASR_MODEL=$M/Qwen3-ASR-1.7B-8bit
export VOXWEFT_LLM_URL=http://localhost:1234/v1 VOXWEFT_LLM_MODEL=${1:-hy-mt3} VOXWEFT_LLM_PROMPT_STYLE=hymt
export VOXWEFT_USE_LLM_ZH_TO_SEA=1   # Hy-MT3 translates lo/km/my too; no NLLB installed
export VOXWEFT_LLM_DIR=remote:lmstudio VOXWEFT_BRIDGE_URL=http://127.0.0.1:8133
pkill -f "voxweft bridge"; pkill -f "voxweft serve"; sleep 1
nohup voxweft bridge --port 8133 > out/bridge.log 2>&1 &
nohup voxweft serve  --port 3100 > out/serve.log  2>&1 &
for i in $(seq 1 60); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8133/ready)" = 200 ] && break; sleep 3; done
echo "ready: $(curl -s localhost:8133/ready)"
echo "WebSocket: ws://127.0.0.1:3100/ws/voice/v2   test: python scripts/mock_interpret.py --src zh --tgt en --save-wav out/zh2en"
