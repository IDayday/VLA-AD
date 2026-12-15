"""Replace three unstarted serial CPU aggregators with six disjoint scoring jobs each."""
from b22_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main');CLI='/mnt/workspace/compute-pool/bin/pool'

def submit(ident,args,deps,files):
    cmd=[CLI,'submit','--id',ident,'--group','b22_parallel_LRscore_v3','--gpus','0','--cpus','8','--mem-gb','64',
        '--priority','-30','--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--stall-seconds','1800']
    for dep in deps:cmd+=['--after',dep]
    for f in files:cmd+=['--code',str(f)]
    d=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True));save(ROOT/'resources/submissions'/(ident+'.json'),d)

def main():
    previous=read(ROOT/'resources/SUPERSEDED_TASKS_V2.json');mapping=dict(previous['mapping']);records=list(previous['records']);new={};specs=[]
    for group in ['B22-GRPO-NAT','B22-SFT-BAL','B22-GRPO-BAL']:
        slug=group.lower().replace('-','_');old=slug+'_six_LR_panel_scores_and_freeze_v2'
        task=read(POOL/'tasks'/(old+'.json'));assert task['resources']['gpus']==0
        assert not (POOL/'claims'/old).exists()
        assert any(not (POOL/'results'/(dep+'.json')).exists() for dep in task['after'])
        new[old]=slug+'_six_LR_panel_scores_and_freeze_v3';specs.append((group,task,old))
    archive=POOL/'archive/b22_superseded_unstarted_serial_CPU_v3';archive.mkdir(parents=True,exist_ok=True)
    for group,task,old in specs:
        original=POOL/'tasks'/(old+'.json');destination=archive/original.name;before=sha(original)
        os.rename(original,destination);assert sha(destination)==before
        records.append(dict(old=old,new=new[old],archive=ref(destination),old_started=False,old_result=None))
    mapping={k:new.get(v,v) for k,v in mapping.items()};mapping.update(new)
    save(ROOT/'resources/SUPERSEDED_TASKS_V3.json',dict(status='OWN_UNSTARTED_CPU_SCORING_PARALLELIZED_SCIENCE_UNCHANGED',time=stamp(),
        mapping=mapping,records=records,previous=ref(ROOT/'resources/SUPERSEDED_TASKS_V2.json'),
        no_inflight_task_stopped=True,public_facility_unchanged=True,NAT_SFT_running_serial_scores_unchanged=True))
    submitted=[]
    for group,task,old in specs:
        slug=group.lower().replace('-','_');dependencies=[]
        for k in [1,2,3]:
            cfg=read(ROOT/'configs'/group/f'LR{k}_R8.json')
            for update in cfg['checkpoints']:
                name=f'LR{k}_U{update:08d}_PANEL';ident=slug+f'_LR{k}_U{update:08d}_CPU_score_v3'
                files=[ROOT/'code'/f for f in ['b22_score_v2.py','b22_common_v1.py','b22_v2_cpu_v1.py']]
                files += [ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json']
                submit(ident,['{python}','-u','-B',ROOT/'code/b22_score_v2.py','--group',group,'--name',name],task['after'],files)
                dependencies.append(ident);submitted.append(ident)
        ident=new[old]
        submit(ident,['{python}','-u','-B',ROOT/'code/b22_lr_select_v2.py','--group',group],dependencies,
            [ROOT/'code'/f for f in ['b22_lr_select_v2.py','b22_score_v2.py','b22_common_v1.py','b22_v2_cpu_v1.py']])
        submitted.append(ident)
    save(ROOT/'resources/PARALLEL_LR_CPU_SCORING_V3.json',dict(status='SUBMITTED_SAME_CPU_SCORER_DISJOINT_CANDIDATES_PARALLEL',time=stamp(),
        tasks=submitted,groups=[v[0] for v in specs],same_candidate_labels_and_selection=True,no_new_hyperparameters=True))
    print('B22_PARALLEL_CPU_SCORING_SUBMITTED',len(submitted),flush=True)

if __name__=='__main__':main()
