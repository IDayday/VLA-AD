#!/usr/bin/env bash
set -euo pipefail
d=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$d"
source /mnt/workspace/latex-tools/env.sh
export TEXMFVAR="$d/../../cache/tex-local" TEXMFCACHE="$d/../../cache/tex-local"
export TEXINPUTS=".:$d/../:$d/../../cache/tex-deps//:" BSTINPUTS="$d/../:" BIBINPUTS="$d/../:"
mkdir -p build "$TEXMFVAR"
/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux/pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build main.tex >build/first-pass.log 2>&1
/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux/latexmk -g -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex >build/compile.log 2>&1
