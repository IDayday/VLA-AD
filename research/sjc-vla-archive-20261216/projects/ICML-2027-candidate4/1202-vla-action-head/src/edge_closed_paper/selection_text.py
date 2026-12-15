"""Write the bounded, retrospective benchmark-selection sensitivity for the paper."""
from pathlib import Path
import json
from six_components import T, OUT

def main():
    panel=json.loads(OUT.with_name('target-family-sensitivity.json').read_bytes())
    ledger=json.loads((T/'results/evening-scorecard/target-selection/summary.json').read_bytes())
    assert ledger['table_sha256']==panel['table_sha256']
    doc=T/'runtime/edge-closed-paper/source/closed-updates.tex'
    body=doc.read_text();label=r'\paragraph{Extent of target feedback.}'
    body=body[:body.index(label)] if label in body else body
    v1,v2=[panel['protocols'][v] for v in ('v1','v2')]
    l1,l2=[v['highest']['simultaneous_ci_against_pre_target_source_gate'] for v in (v1,v2)]
    tail=rf"""\paragraph{{Extent of target feedback.}}
At this snapshot the enumerated post-authorization studies contained {v1['enrolled_arm_evaluations']} complete v1 and {v2['enrolled_arm_evaluations']} complete v2 arm evaluations, corresponding to {v1['distinct_predictions']} and {v2['distinct_predictions']} distinct serialized predictions. They include ablations and repeated controls. Explicit service-parity replays of previously fixed policies are tracked separately. The observed maxima are {v1['highest']['score']:.3f} and {v2['highest']['score']:.3f}. This collection includes controls with different references and a v1 score-only chooser. The reported human-reference pair uses only the settings in Table~\ref{{tab:edgefull}}. Choosing the best rule on each set of 43 original recordings, and then pooling the scores on the omitted recording, gives {v1['leave_one_recording_out_score']:.3f} and {v2['leave_one_recording_out_score']:.3f}. This is a diagnostic of selection stability, whereas each row in Table~\ref{{tab:edgefull}} deploys one fixed policy.

We compared every enumerated prediction with the earlier source-designed DrivoR gate, using the same 10,000 bootstrap draws of all 44 original recordings across both protocols and every prediction. For a fixed candidate collection, the 95th percentile of the largest absolute centered score change gives simultaneous difference intervals of $[{l1[0]:.3f},{l1[1]:.3f}]$ for the v1 maximum and $[{l2[0]:.3f},{l2[1]:.3f}]$ for the v2 maximum. Both span zero. Readouts were added adaptively after earlier benchmark results. This finite-family calculation cannot restore the independence of a fresh test set.
"""
    scope=T/'runtime/edge-closed-paper/source/method-scope.tex'
    table=scope.read_text()
    start=table.index(r'\caption{')
    end=table.index('\n',start)
    family=json.loads(OUT.with_name('complete-hug-family.json').read_bytes())
    caption=(r'\caption{Comparison scope. New heads used only their fitting data. G2 had upstream exposure to NAVTRAIN design and confirmation images. '
             +f"Target feedback spans {v1['enrolled_arm_evaluations']} v1 and {v2['enrolled_arm_evaluations']} v2 evaluations and {family['executions']} full HUGSIM runs of {family['policies']} policies. EC denotes two-frame extended comfort."+'}')
    scope.write_text(table[:start]+caption+table[end:])
    doc.write_text(body+tail)
if __name__=='__main__':
    main()

