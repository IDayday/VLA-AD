#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/paper/replanning"
export TEXINPUTS=".:../:../../cache/tex-deps//:" BIBINPUTS=".:../:" BSTINPUTS=".:../:"
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex
