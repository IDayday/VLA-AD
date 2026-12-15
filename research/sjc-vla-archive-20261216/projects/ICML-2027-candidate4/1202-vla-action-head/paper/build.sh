#!/usr/bin/env bash
set -euo pipefail
paper_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$paper_dir"
mkdir -p build
export TEXINPUTS="$paper_dir/style:${TEXINPUTS:-}:"
export BSTINPUTS="$paper_dir/style:${BSTINPUTS:-}:"
/mnt/workspace/latex-tools/bin/latexmk -g -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir="$paper_dir/build" manuscript.tex
