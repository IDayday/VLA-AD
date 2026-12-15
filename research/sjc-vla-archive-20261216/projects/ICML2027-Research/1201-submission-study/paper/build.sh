#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
pkg=$(cd -- "$here/.." && pwd)
cd "$here"
builder=latexmk
if [[ -d /mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux ]]; then
  export PATH="/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux:$PATH"
  builder=/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux/latexmk
fi
export TEXINPUTS="$here/style:$here:"
export BSTINPUTS="$here/style:"
export BIBINPUTS="$here:"
export TEXMFVAR="$pkg/tmp/tex/var" TEXMFCONFIG="$pkg/tmp/tex/config" TEXMFCACHE="$pkg/tmp/tex/var"
export TMPDIR="$pkg/tmp/tex/tmp" XDG_CACHE_HOME="$pkg/tmp/tex/cache"
mkdir -p "$TEXMFVAR" "$TEXMFCONFIG" "$TMPDIR" "$XDG_CACHE_HOME" "$here/build"
"$builder" -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir="$here/build" study.tex
