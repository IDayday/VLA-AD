"""One compact performance table for executed optimizers and strong controls."""
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
res=root/"results"
def get(folder,key):
    p=folder/"acceptance.json"
    if not p.exists():return {}
    j=json.loads(p.read_text());assert j['status']=='accepted'
    return {k:v['value'] for k,v in j[key].items()}
qwen=[]
for split,version in [('test',1),('test',2),('navhard',2)]:
    methods={}
    for stem in ('clock','projection'):
        methods.update(get(res/f"projection/{stem}-v{version}-{split}",'arm_metrics'))
    cal=get(res/f"calibration/calibration-v{version}-{split}",'arm_metrics')
    if 'low' in cal:methods['phase_rl']=cal['low']
    qwen.append(methods)
v1_summary=json.loads((res/"analysis-main/summary.json").read_text())["session_cluster"]
for arm in ("ba","bba"):
    qwen[0][arm]=100*v1_summary["score."+arm]["mean"]
qwen[1].update(get(res/"v2/dlc-qwen-test-20261122","cells"))
qwen[1].update(get(res/"v2/dlc-qwen-pace-20261122","cells"))
qwen[2].update(get(res/"v2/dlc-qwen-navhard-20261122","cells"))
rec=[get(res/f'public_recog/dlc-raw-score-v{v}','cells') for v in (1,2)]
for v,methods in enumerate(rec,start=1):
    methods.update(get(res/f"public_recog/dlc-raw-native-pace-v{v}","cells"))
    if 'own_phase' in methods: methods['phase_rl']=methods['own_phase']
hd={};jerk={}
for run in ['h81-a1','projection81-a1','clock81-a1','calibrated81-a1','pace81-a1']:
    folder=root/'logs/hug'/run
    if (folder/'acceptance.json').exists():
        rows=json.loads((folder/'acceptance.json').read_text())
        assert rows['complete']
        names=set(r['case']['arm'] for r in rows['receipts'])
        for k in names:
            vals=[r['score']['hdscore'] for r in rows['receipts'] if r['case']['arm']==k]
            assert len(vals)==81
            hd[k]=np.mean(vals)
    if (folder/'executed-motion.json').exists():
        for k,row in json.loads((folder/'executed-motion.json').read_text())['arms'].items():
            jerk[k]=row['full_episode']['p95_abs_jerk_mps3']['arm_mean']
choices=[('Supervised','aa'),('Reinforced','bb'),('Supervised clock on RL route','ba'),('Supervised pace at RL distance','bba'),('Local speed smoothing','retime'),('Projected two-head update','low'),('Endpoint-only two-head update','endpoint'),
         ('Direct whole-pose cubic','rlsmooth'),('Free cubic clock','free_clock'),('Measured-speed cubic clock','anchored'),('Fitted horizon bias','phase_rl')]
data=[r'\begin{tabular}{lrrrrrrr}\toprule',
      r'& \multicolumn{3}{c}{Qwen-Drive} & \multicolumn{2}{c}{ReCogDrive} & \multicolumn{2}{c}{Qwen in HUGSIM}\\',
      r'Policy & PDMS & ePDMS & Hard & PDMS & ePDMS & HD & Jerk $\downarrow$ \\ \midrule']
for label,k in choices:
    if k=='anchored':label=r'\textbf{Measured-speed cubic clock}'
    vals=[f'{x[k]:.2f}' if k in x else '--' for x in qwen+rec]
    vals+=[f'{x[k]:.3f}' if k in x else '--' for x in (hd,jerk)]
    data.append(' & '.join([label,*vals])+r' \\')
data.append(r'\bottomrule\end{tabular}')
(root/'paper/sections/benchmarks-table.tex').write_text('\n'.join(data))
