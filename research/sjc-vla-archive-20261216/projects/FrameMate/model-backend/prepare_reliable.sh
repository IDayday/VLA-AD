#!/usr/bin/env bash
# Resolve the pinned DINOv2-S/14 register weights for B10. Runtime is offline.
set -euo pipefail
backend=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py="$backend/.venv/bin/python"
if ! "$py" -B -c 'from importlib.metadata import version; assert version("timm") == "1.0.16"' 2>/dev/null; then
    "$py" -B -m pip --isolated install --disable-pip-version-check --no-cache-dir --no-deps \
        --index-url https://pypi.org/simple timm==1.0.16
fi
dest="$backend/artifacts/reliable"
mkdir -p "$dest"
exec 9>"$dest/.prepare.lock"
flock 9
checksum=dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d
revision=c04b5193082a8d5b0c4856c7937384a48136c5de
name=model.safetensors
file="$dest/$name"
check() { printf '%s  %s\n' "$checksum" "$1" | sha256sum -c -; }
if [[ -f "$file" ]]; then check "$file"; exit; fi
shared=${FRAMEMATE_DINO_SOURCE:-/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m}
if [[ -r "$shared/$name" ]]; then
    cp --reflink=auto "$shared/$name" "$file.part"
else
    route=()
    if [[ -x /mnt/workspace/net-run ]]; then route=(/mnt/workspace/net-run DMIT-HY2 --); fi
    "${route[@]}" curl -fLsS --retry 2 --connect-timeout 15 --max-time 600 --max-filesize 95000000 \
        --output "$file.part" "https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m/resolve/$revision/$name"
fi
check "$file.part"
mv -T "$file.part" "$file"
