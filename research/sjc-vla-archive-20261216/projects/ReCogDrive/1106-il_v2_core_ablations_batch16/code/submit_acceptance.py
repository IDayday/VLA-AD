"""Register finite acceptance tasks only after the finite computation graph exists."""
from pathlib import Path
import json,subprocess
R=Path(__file__).resolve().parents[1];P='/mnt/workspace/compute-pool/bin/pool'
def main():
 graph=json.loads((R/'resources/LIBRARY_TASK_GRAPH.json').read_text());tasks=[]
 for m in graph['models']+[dict(slug='A6',config=dict(path=str(R/'configs/NEW/A6_DIRECT.json')))]:
  slug=m['slug'];up='b16_NEW_A6_scorer_v1' if slug=='A6' else 'b16_NEW_'+slug+'_scorer_v1';ident='b16_NEW_'+slug+'_independent_accept_v1';d=json.loads(subprocess.check_output([P,'submit','--id',ident,'--group','b16_NEW_acceptance_v1','--gpus','0','--cpus','8','--mem-gb','48','--priority','90','--after',up,'--','{python}','-u','-B',str(R/'code/accept_one_ablation.py'),'--config',m['config']['path']],text=True));tasks.append(ident);p=R/'resources/tasks'/(ident+'.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
 (R/'resources/ACCEPTANCE_TASKS.json').write_text(json.dumps(dict(tasks=tasks),indent=2)+'\n');print('B16_INDEPENDENT_ACCEPTANCE_TASKS_REGISTERED',len(tasks),flush=True)
if __name__=='__main__':main()
