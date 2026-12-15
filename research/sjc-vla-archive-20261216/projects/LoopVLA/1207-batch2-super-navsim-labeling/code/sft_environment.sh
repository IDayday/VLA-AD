#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
export SFT_ROOT="$SUPER_TASK/work/sft"
export PYTHONPATH="$SFT_ROOT/deps:$SFT_ROOT/source/alpamayo2/src:$SFT_ROOT/source/alpamayo-recipes/recipes:$SFT_ROOT/source/alpamayo-recipes/src:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$SFT_ROOT/cache/extensions"
export TMPDIR="$SFT_ROOT/tmp"
