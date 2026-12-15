#!/usr/bin/env bash
set -euo pipefail
paper_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$paper_dir"
source /mnt/workspace/latex-tools/env.sh
export TEXMFVAR="$paper_dir/../cache/tex-local" TEXMFCACHE="$paper_dir/../cache/tex-local"
export TEXINPUTS="$paper_dir/../cache/tex-deps//:"
mkdir -p build "$TEXMFVAR"
/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux/latexmk -g -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex > build/compile.log 2>&1
