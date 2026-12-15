"""Typeset the complete, common-reference v1 grid from the same nine actual actors."""
from pathlib import Path
import json

TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-target-explore/human-same-anchor-ab'
PAPER=TASK/'runtime/edge-closed-paper/source'
def main():
    doc=json.loads((ROOT/'v1-accepted.json').read_bytes())
    target=ROOT/'initial/NAVHARD/navhard/complete.json'
    hard=json.loads(target.read_bytes())['models'] if target.is_file() else {}
    if hard and set(hard)!=set(doc['tested']):
        raise ValueError('Nine fixed actors require the same full NavHard roster')
    desc='Full PDMS / native two-stage NavHard, using the same fixed role in each cell.' if hard else 'Full PDMS on the same 12,146 observations in every cell.'
    rows=[]
    for k,v in [('e10','0.001'),('e25','0.0025'),('e40','0.004')]:
        cells=[]
        for a in ('a00','a08','a17'):
            tag=k+'-'+a;entry=doc['tested'][tag]
            cell=f"{entry['value']:.3f}"
            if tag in hard:cell+=f" / {hard[tag]['value']:.3f}"
            cells.append(cell)
        rows.append(' & '.join([v,*cells])+' '+r'\\')
    text=r"""\begin{table}[!htbp]\centering\small
\caption{All nine v1 settings with the human-supervised reference, holding every numerical model weight fixed. XCAP}\label{tab:actual_human_readouts}
\begin{tabular}{lrrr}\toprule
v1 eligibility tolerance & Hard choice & One-twelfth interpolation & One-sixth interpolation\\\midrule
XROWS
\bottomrule\end{tabular}\end{table}
"""
    (PAPER/'human-only-grid.tex').write_text(text.replace('XROWS','\n'.join(rows)).replace('XCAP',desc))
if __name__=='__main__':main()

