#!/usr/bin/env bash
set -euo pipefail
src/lora_vlm.sh freeze --data runtime/lora_vlm_16gate_data --root runtime/lora_vlm_16gate --actor runs/raw-mechanism-v1/reversal-s1/weights.pt --recipe config/lora-vlm-gate.json --mode within --gpus 16
src/lora_vlm.sh launch --root runtime/lora_vlm_16gate
