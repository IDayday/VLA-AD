"""Compare the actual ePDMS deployment on the official category-balanced Waymo validation score."""
from pathlib import Path
import json
import sys

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_target_explore'))
from waymo_ab import FREEZE,HEADS,OUT,RUNTIME,bind,combine,extension,paired_intervals,read

models=read(TASK/'delivery/edge-g2-ab-human-v2hard/shared-models.json')['roles']
a,b=models['A'],models['B']
pure='anchor-bc-mean-pure-control'
joint='proposal-ensemble-se2-mean'
dirs={k:HEADS/k/'dlc' for k in (a,b,pure)}
dirs[joint]=TASK/'runtime/edge-external/proposal-ensemble-exact-cpu/WOD/heads'/joint/'dlc'
base=OUT/'dlc/accepted.json';features=OUT/'extensions/dlc/features-complete.json'
proof={k:extension(v,k,base,features) for k,v in dirs.items()}
frozen=read(FREEZE); labels=read(RUNTIME/'labels.json')
effects={}
for cohort,expected in [('paired',479),('complete_history_only',478)]:
    tokens=[t for t in frozen['targets'] if cohort=='paired' or t not in frozen['padding_targets']]
    categories={}
    for token in tokens:
        categories.setdefault(labels[token]['category'],[]).append(token)
    assert len(tokens)==expected and len(categories)==10
    means={key:combine(rows,categories)['rfs_overall'] for key,(_,rows) in proof.items()}
    for key,(receipt,_) in proof.items():
        assert abs(means[key]-receipt['results'][cohort]['rfs_overall'])<1e-9
    paired={}
    for other in (a,pure,joint):
        comparison=paired_intervals({'native-soft-mix':proof[b][1],'original':proof[other][1]},categories,True)['original']
        assert abs(means[b]-means[other]-comparison['main_minus_comparator'])<1e-9
        paired[other]={'difference':comparison['main_minus_comparator'],'ci95':comparison['ci95']}
    effects[cohort]={'size':len(tokens),'RFS':means,'B_minus':paired}
out=TASK/'results/evening-scorecard/closed-deployment/epdms-role-waymo.json'
out.write_text(json.dumps({'B':b,'roster':bind(features),'deployment':bind(TASK/'delivery/edge-g2-ab-human-v2hard/shared-models.json'),
              'native':{k:bind(v/'accepted.json') for k,v in dirs.items()},'subsets':effects},indent=2)+'\n')
print(effects['paired']['B_minus'])
