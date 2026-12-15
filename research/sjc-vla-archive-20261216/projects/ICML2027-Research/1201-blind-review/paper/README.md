# Anonymous ICML 2027 manuscript

From this directory, run a LaTeX distribution with latexmk and pdfLaTeX.

```sh
TEXINPUTS=./style: BSTINPUTS=./style: latexmk -pdf -halt-on-error study.tex
```
