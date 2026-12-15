#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source /mnt/workspace/latex-tools/env.sh
export TEXINPUTS="$PWD/style:$PWD:"
export BSTINPUTS="$PWD/style:"
export TEXMFVAR="$PWD/build/texmfvar" TEXMFCONFIG="$PWD/build/texmfconfig" TEXMFCACHE="$PWD/build/texmfvar" TMPDIR="$PWD/build/tmp" XDG_CACHE_HOME="$PWD/build/cache"
mkdir -p "$TEXMFVAR" "$TEXMFCONFIG" "$TMPDIR" "$XDG_CACHE_HOME"
latexmk -g -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build manuscript.tex
