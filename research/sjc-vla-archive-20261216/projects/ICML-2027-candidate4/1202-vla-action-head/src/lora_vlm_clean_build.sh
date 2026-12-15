#!/usr/bin/env bash
set -euo pipefail
src/lora_vlm.sh prepare --output runtime/lora_vlm_data4096 --train-pairs 2048 --dev-scenes 512
