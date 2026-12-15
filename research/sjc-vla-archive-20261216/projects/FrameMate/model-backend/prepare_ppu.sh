#!/usr/bin/env bash
set -euo pipefail
umask 077

backend=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv="$backend/.venv"
assets="$backend/artifacts/unic"
upstream="$assets/upstream"
revision=d7ffa6147322d28d2e7acff18bea03bca5c9131b
patch="$backend/unic-pytorch2.patch"

mkdir -p "$assets" "$backend/.cache"
exec 9>"$backend/.cache/prepare-ppu.lock"
flock 9
export TMPDIR="$backend/.cache" PYTHONNOUSERSITE=1

if [[ ! -x "$venv/bin/python" ]]; then
    /usr/local/bin/python3.12 -B -m venv --system-site-packages "$venv"
fi
"$venv/bin/python" -B -m pip --isolated install --disable-pip-version-check \
    --index-url https://pypi.org/simple --no-cache-dir --no-deps \
    --only-binary=:all: --require-hashes -r /dev/stdin <<'REQUIREMENTS'
opencv-python-headless==4.11.0.86 --hash=sha256:0e0a27c19dd1f40ddff94976cfe43066fbbe9dfbb2ec1907d66c19caef42a57b
REQUIREMENTS

if [[ ! -d "$upstream/.git" ]]; then
    git init --quiet "$upstream"
fi
if ! git -C "$upstream" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$upstream" fetch --quiet --depth=1 https://github.com/liuxiaoyu1104/UNIC.git "$revision"
fi
if [[ $(git -C "$upstream" rev-parse --verify HEAD 2>/dev/null || true) != "$revision" ]]; then
    git -C "$upstream" checkout --quiet --detach "$revision"
fi
if ! git -C "$upstream" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$upstream" apply "$patch"
fi

download_asset() {
    local output=$1 url=$2 size=$3 checksum=$4
    shift 4
    local partial="$output.part"

    if [[ -f "$output" ]]; then
        printf '%s  %s\n' "$checksum" "$output" | sha256sum -c -
        return
    fi

    if [[ ! -f "$partial" || $(stat -c %s "$partial") != "$size" ]]; then
        printf 'Downloading %s\n' "$output"
        "$@" curl -fLsS --connect-timeout 15 --max-time 900 \
            --continue-at - --max-filesize "$size" --output "$partial" "$url"
    fi
    test "$(stat -c %s "$partial")" = "$size"
    printf '%s  %s\n' "$checksum" "$partial" | sha256sum -c -
    mv -nT -- "$partial" "$output"
    test ! -e "$partial"
}

weight_route=()
if [[ -x /mnt/workspace/net-run ]]; then
    weight_route=(/mnt/workspace/net-run DMIT-HY2 --)
fi
download_asset "$assets/checkpoint.pth" \
    'https://drive.usercontent.google.com/download?id=1owvtFQBCC4uxd5f6tRsh7Fgktuj8MzZy&export=download&confirm=t' \
    925663011 8f9f4cc5f4b7663f1f47f4c955492b408b1c2deeeaddee2f4fac71da764d913e \
    "${weight_route[@]}"
download_asset "$assets/sample.jpg" \
    'https://raw.githubusercontent.com/pytorch/hub/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg' \
    661378 f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a
