"""Typeset all physically bounded v2 policies and their same-weights score-only control."""
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-target-explore/human-b-bounded-interpolation'
PAPER=TASK/'runtime/edge-closed-paper/source'


def main():
    study=json.loads((ROOT/'accepted.json').read_bytes())
    d=study['all_signed_native']
    base=json.loads((ROOT/'fair-score-only.json').read_bytes())
    assert base['trained_reference_still_evaluated_in_control'] and base['NAVTEST_recordings']==44 and base['NavHard_recordings']==34
    assert set(study['same_B_both_native_qualified'])=={'human-v2-e40-a08','human-v2-e40-r25'}
    contrast=base['reference_selection_compare_vs_same_six_heads_v2_argmax']
    n=contrast['navhard']['v2-e40-a00']['overall'];v=contrast['v2']['v2-e40-a00']
    def point(e):
        return rf"${e['value']:+.3f}$ $[{e['ci95'][0]:.3f},{e['ci95'][1]:.3f}]$"
    frames=[('v2-score-only-six-mean','Six separate v2 argmaxes'),
            ('v2-e40-a00','Human selection, zero interpolation'),
            ('human-v2-e40-a08','Fixed one-twelfth'),
            ('human-v2-e40-r25','One-third, capped at 0.25 m'),
            ('human-v2-e40-r75','One-third, capped at 0.75 m'),
            ('human-v2-e40-a33','Fixed one-third')]
    rows=[]
    for arm,label in frames:
        score=d[arm];assert score['v1']['forecast_sha256']==score['v2']['forecast_sha256']
        for key,item in score.items():
            native=json.loads((TASK/item['native']['path']).read_bytes())
            assert native['full_split_covered'] and native['scenes']==(5912 if key=='navhard' else 12146)
        values=[score['v1']['value'],score['v2']['value'],score['navhard']['value'],score['navhard']['stage1'],score['navhard']['stage2']]
        rows.append(label+' & '+' & '.join(f'{x:.3f}' for x in values)+r'\\')
    detail='\n'.join(rows)
    text=rf"""\paragraph{{How much can the human reference move the scored trajectory?}}
We evaluated a six-proposer control that computes the same three human reference heads but chooses the original v2 argmax independently in each bank. With the common hard readout and $\epsilon=.004$, allowing the reference to choose among near-best proposals changes full ePDMS by {point(v)} and NavHard by {point(n)}. Each protocol compares its own complete, matched population. The weakly positive reactive point estimate has substantial recording uncertainty.
    
We also bounded the final geometric change while keeping the same v2-only eligibility and every learned weight fixed. Let $h_t$ be the planar mean of the six selected proposals and $r_t$ the common human reference. Set $D=\max_t\|r_t-h_t\|_2$ and replace the one-third coefficient by $\min(1/3,\rho/D)$, taking $1/3$ when $D=0$. One scalar applies to all eight times in all six banks. Positions commute with this common scalar and averaging, so the displacement of each issued planar waypoint from its hard counterpart is at most $\rho$, up to rounding. We fixed $\rho=.25,.75$ m and constant $1/12$ before scoring those three settings on the target. The design followed earlier NavHard results.
\begin{{table}}[!htbp]\centering\small
\caption{{v2-only settings with the same six learned banks of 64 proposals each, the same three human references and identical numerical weights.}}\label{{tab:bounded_human_b}}
\begin{{tabular}}{{lrrrrr}}\toprule
Rule & PDMS & Full ePDMS & Linked ePDMS & Stage 1 & Stage 2\\\midrule
{detail}
\bottomrule\end{{tabular}}\end{{table}}
The 0.25 m bound and the one-twelfth constant both clear 92 full ePDMS and 45 linked ePDMS. The 0.75 m version falls below 45. These outcomes concern complete fixed policies. A closed-loop score for one is attributable only to that policy's own rollouts.
"""
    (PAPER/'bounded-human-controls.tex').write_text(text)
    (PAPER/'bounded-score-comparison.tex').write_text('With v2 alone and zero interpolation, reference selection gains '+point(v)+' full ePDMS over the same six independent v2 argmaxes. Its linked ePDMS difference is '+point(n)+r'. Two-frame comfort contributes $+0.389$ full ePDMS and progress $-0.115$ (Appendix~\ref{app:six_reference_gain}).'+'\n')

if __name__=='__main__':
    main()
