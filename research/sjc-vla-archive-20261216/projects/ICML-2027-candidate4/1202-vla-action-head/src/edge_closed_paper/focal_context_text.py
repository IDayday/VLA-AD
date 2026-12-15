"""Typeset the two independent held-source panels from the completed frozen scorer replay."""
from pathlib import Path
from qualified_pair_paper import BASE, T, check, read

root=T/'runtime/edge-world-focal-companion'
d=read(root/'paired-effects.json')
trace=read(check(d['native_teacher_inference']))
assert d['complete_diagonal_physical_identity'] and trace['both_complete_original_diagonals_exact']
q=d['by_independent_panels']
lines=[]
for tag,n,logs in [('confirm',92,23),('development',128,32)]:
    panel=q[tag]
    assert (panel['scenes'],panel['source_recordings'],panel['fixed_unchanged_slots_per_experiment'])==(n,logs,63)
    for bone,lbl in [('release','Release'),('sft-g2','G2')]:
        for code,protocol in [('soft W4S-v1','v1'),('soft W4S-v2 author comfort 2.1','v2 proxy')]:
            measured=panel['result_by_backbone_mean_two_seeds_and_four_focal_slots'][bone][code]
            m=measured['score_effects_in_soft_points']
            v=[m[k]['mean_absolute']['value'] for k in ('focal_main','companion_main','interaction')]
            lo,hi=m['absolute_companion_main_minus_absolute_focal_main']['recording_CI95']
            lines.append(f'{logs} recordings & {lbl} & {protocol} & {v[0]:.2f} & {v[1]:.2f} & {v[2]:.2f} & [{lo:.2f},{hi:.2f}]'+r'\\')
text=r"""\paragraph{Changing one focal trajectory at fixed companion trajectories.}\label{app:focal_companions}
The soft teacher attends jointly to all 64 commands. To separate two changes that occur in a full bank replacement, we scored four banks for every focal slot: teacher or student geometry for the focal command, independently crossed with teacher or student geometry for the same ordered set of 63 other slots. We fixed four focal indices per scene before scoring, four scenes per original recording, two student fits per backbone and the same four real camera observations. The first panel contains 92 observations from all 23 confirmation recordings of the original 1,536-scene study. The second contains 128 from all 32 further recordings of the separate development check. Each bank's two original diagonal conditions reproduced its separately scored complete-bank output.

Let $s_{ca}$ be the soft score of the focal command with companion source $c$ and focal source $a$, each teacher (0) or student (1). The focal contribution is $[(s_{01}-s_{00})+(s_{11}-s_{10})]/2$. The companion contribution is $[(s_{10}-s_{00})+(s_{11}-s_{01})]/2$. They sum to the full-bank change $s_{11}-s_{00}$. We also report the difference of the two marginal focal changes. The table averages the absolute magnitudes across focal slots, fits and scenes. The last column resamples original recordings for the paired difference of absolute companion and focal effects.

\begin{table}[htbp]\centering\small
\caption{Sensitivity of a focal soft score on a 100-point scale. The v2 column of the teacher uses its published component proxy.}\label{tab:fixed_companions}
\begin{tabular}{lllrrrr}\toprule
Source panel & Backbone & Score & Focal & Companions & Interaction & 95\% interval for difference\\\midrule
"""+'\n'.join(lines)+r"""
\bottomrule\end{tabular}\end{table}
Changing the other 63 commands changes the focal score even when its own geometry stays fixed. In both panels the focal geometry has the larger mean absolute effect for either backbone and either score. The cells identify direct sensitivity of the frozen scoring function. A separate training intervention is required to attribute a change in downstream driving to these effects.
"""
(BASE/'focal-companion-evidence.tex').write_text(text)
p=BASE/'edge_protocol.tex';s=p.read_text()
if r'\input{focal-companion-evidence}' not in s:
    p.write_text(s+'\n'+r'\input{focal-companion-evidence}'+'\n')
p=BASE/'support_transfer.tex';s=p.read_text()
old='The independently executed simulator labels assess each focal command at its own state.'
new=old+r' In a fixed-companion replay, changing focal geometry has the larger mean absolute soft-score effect on both held panels (Appendix~\ref{app:focal_companions}).'
if new not in s:
    assert s.count(old)==1;p.write_text(s.replace(old,new))
