#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
uv="$shared/public/tools/uv"
site="$shared/public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages"
export UV_CACHE_DIR="$task/work/cache/uv" UV_LINK_MODE=copy
if [[ ! -x "$task/work/env/bin/python" ]]; then
    "$uv" venv --system-site-packages --python /usr/local/bin/python3.12 "$task/work/env"
fi
"$uv" pip install --no-deps --python "$task/work/env/bin/python" -r "$task/code/requirements.txt"
# The carrier environment owns Torch and its PPU libraries. Reuse the pinned
# task-independent simulator packages after it through a read-only reference.
printf 'import sys; sys.path.append(%s)\n' "$(python -c 'import sys; print(repr(sys.argv[1]))' "$site")" \
    > "$task/work/env/lib/python3.12/site-packages/alpasim-services.pth"
