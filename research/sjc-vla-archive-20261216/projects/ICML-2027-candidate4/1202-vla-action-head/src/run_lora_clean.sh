#!/usr/bin/env bash
set -euo pipefail
arm="$1"
if [[ "$arm" != head && "$arm" != adapter ]]; then exit 2; fi
root="runtime/lora_vlm_clean_${arm}"
src/lora_vlm.sh freeze --data runtime/lora_vlm_data4096 --root "$root" --actor runs/raw-mechanism-v1/reversal-s1/weights.pt --recipe "config/lora-vlm-clean-${arm}.json" --mode within --gpus 16
exec src/lora_vlm.sh launch --root "$root"
