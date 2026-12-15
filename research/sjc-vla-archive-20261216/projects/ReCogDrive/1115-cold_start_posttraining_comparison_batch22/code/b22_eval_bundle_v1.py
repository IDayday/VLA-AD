"""One route's six predeclared pilot checkpoints, fixed whole-log TUNE panel."""
from b22_common_v1 import *
import argparse,subprocess

def main(group):
    chosen=read(ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json')['selected_processes']
    panel=read(ROOT/'manifests/LR_TUNE_PANEL_V1.json');rows=[]
    for k in [1,2,3]:
        trial=f'LR{k}_R8';cfg=read(ROOT/'configs'/group/(trial+'.json'))
        for update in cfg['checkpoints']:
            sources=list((ROOT/'runs'/group/trial/'pilot/checkpoints').glob(f'U{update:08d}_*.json'))
            assert len(sources)==1,(group,trial,update,sources)
            receipt=read(sources[0]);assert receipt['completed_updates']==update
            name=f'LR{k}_U{update:08d}_PANEL';spec=ROOT/'configs/evaluation'/group/(name+'.json')
            if not spec.exists():save(spec,dict(population='TUNE_LR_PANEL',indices=panel['indices'],weights=receipt['weights'],
                LR=cfg['initial_lr'],trial=trial,update=update,selection_panel=ref(ROOT/'manifests/LR_TUNE_PANEL_V1.json')))
            if not (ROOT/'evaluation'/group/name/'COMPLETE.json').exists():
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_evaluate_v1.py'),'pool','--group',group,'--name',name,
                    '--spec',str(spec),'--processes',str(chosen)],check=True)
            rows.append(dict(name=name,spec=ref(spec),prediction=ref(ROOT/'evaluation'/group/name/'COMPLETE.json')))
    save(ROOT/'evaluation'/group/'LR_PANEL_PREDICTIONS_V1.json',dict(status='COMPLETE_B22_SIX_LR_PANEL_PREDICTIONS',time=stamp(),group=group,rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);a=p.parse_args();main(a.group)
