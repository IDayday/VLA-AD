#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORLD_VIEW_ENTRY=world_motion_render.py exec bash "$src/world_view_render.sh" "$@"
