"""All six predeclared panel evaluations before selecting one learning rate."""
from b22_common_v1 import *
import argparse,subprocess

def main(group):
    bundle=read(ROOT/'evaluation'/group/'LR_PANEL_PREDICTIONS_V1.json');rows=[]
    assert len(bundle['rows'])==6
    for source in bundle['rows']:
        name=source['name'];path=ROOT/'evaluation'/group/name/'official_v2/COMPLETE.json'
        if not path.exists():subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_score_v2.py'),'--group',group,'--name',name],check=True)
        d=read(path);spec=read(source['spec']['path'])
        assert d['status']=='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['scenes']==len(read(ROOT/'manifests/LR_TUNE_PANEL_V1.json')['indices'])
        assert d['population']=='TUNE_LR_PANEL'
        rows.append(dict(name=name,LR=spec['LR'],trial=spec['trial'],update=spec['update'],ePDMS=d['mean_ePDMS'],score=ref(path)))
    selected=min(rows,key=lambda v:(-v['ePDMS'],v['LR'],v['update']))
    save(ROOT/'selection'/group/'LR_SELECTION_V1.json',dict(status='FROZEN_B22_LR_BY_WHOLE_LOG_TUNE_PANEL',time=stamp(),
        group=group,rows=rows,selected=selected,selection_reads_TEST=False,formal_initialization='original public IL, new optimizer and RNG',
        pilot_weight_not_formal_initialization=True,search_cost_not_part_of_199_94_GPUh_budget=True,
        rule='highest panel five-noise ePDMS; ties lower LR then earlier update; all six candidates included'))
    print('B22_LEARNING_RATE_FROZEN',group,selected['LR'],selected['ePDMS'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);a=p.parse_args();main(a.group)
