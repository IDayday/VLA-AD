#!/usr/bin/env bash
# Resolve the pinned CLIP checkpoint once. The service always loads local files.
set -euo pipefail
backend=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dest="$backend/artifacts/scene"
shared=${FRAMEMATE_CLIP_SOURCE:-/mnt/LLM_weight/openai/clip-vit-base-patch16}
revision=57c216476eefef5ab752ec549e440a49ae4ae5f3
mkdir -p "$dest"
exec 9>"$dest/.prepare.lock"
flock 9

prepare_file() {
    local name=$1 sha=$2 bytes=$3
    local path="$dest/$name" part="$dest/$name.part"
    if [[ -f "$path" ]]; then
        printf '%s  %s\n' "$sha" "$path" | sha256sum -c -
        return
    fi
    if [[ -r "$shared/$name" ]]; then
        cp --reflink=auto "$shared/$name" "$part"
    else
        local route=()
        if [[ "$name" == pytorch_model.bin && -x /mnt/workspace/net-run ]]; then
            route=(/mnt/workspace/net-run DMIT-HY2 --)
        fi
        "${route[@]}" curl -fLsS --retry 2 --connect-timeout 15 --max-time 900 \
            --max-filesize "$bytes" --output "$part" \
            "https://huggingface.co/openai/clip-vit-base-patch16/resolve/$revision/$name"
    fi
    printf '%s  %s\n' "$sha" "$part" | sha256sum -c -
    mv -T "$part" "$path"
}

prepare_file config.json eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad 4104
prepare_file tokenizer.json a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4 2224003
prepare_file pytorch_model.bin ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0 598641023
