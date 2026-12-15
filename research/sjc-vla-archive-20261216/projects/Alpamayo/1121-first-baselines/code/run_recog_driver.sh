#!/usr/bin/env bash
set -euo pipefail

task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$task/../env.sh"
case "$1" in
    recog-il) checkpoint=IL ;;
    recog-rl) checkpoint=RL ;;
    *) printf 'Expected recog-il or recog-rl\n' >&2; exit 2 ;;
esac

config=$(realpath -e -- "$2")
dir=$(dirname -- "$config")
shift 2
recog="$task/work/recogdrive"
export PYTHONPATH="$task/recogdrive:$task/recogdrive/vendor"
export HF_HOME="$dir/cache/hf" HF_MODULES_CACHE="$dir/cache/hf/modules"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 _CHECK_PEFT=0 PYGAME_HIDE_SUPPORT_PROMPT=1
mkdir -p "$HF_MODULES_CACHE"
exec "$recog/env/bin/python" -B -m alpasim_driver.main \
    --config-path "$dir" --config-name "$(basename -- "$config")" \
    "host=127.0.0.1" "port=6005" "model.model_type=recogdrive" \
    "model.checkpoint_path=$recog/models/$checkpoint.ckpt" \
    "++model.tokenizer_path=$recog/models/ReCogDrive-VLM-2B" \
    'inference.use_cameras=[camera_front_wide_120fov]' 'inference.context_length=1' \
    '++inference.output_frequency_hz=2' 'route.use_waypoint_commands=true' \
    'model.image_decode_device=cpu' "output_dir=$dir/driver" "hydra.run.dir=$dir/hydra-driver" "$@"
