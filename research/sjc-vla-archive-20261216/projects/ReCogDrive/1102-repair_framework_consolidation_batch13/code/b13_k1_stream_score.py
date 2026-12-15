"""Same K1 scorer training, released per ready family instead of waiting for15."""
from b13_common import *
from b13_k1_workflow import BASE,WF,FAMILIES,DOSES,SEEDS,config,name,check
import argparse


def pack(a):
    check_code();paths=[config(a.family,d,SEEDS[0]) for d in DOSES]
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==3
    numeric=ROOT/'frozen_code/r126/b13_v1_score.py';assert sha(numeric)==sha(Path(__file__).parent/'b13_v1_score.py')
    folder=WF/'score_packs/first_by_family'/a.family;folder.mkdir(parents=True,exist_ok=True);jobs=[]
    for j,path in enumerate(paths):
        cfg=read(path);assert read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
        log=(folder/(cfg['name']+'.log')).open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(numeric),'--config',str(path)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);jobs.append((child,log,path))
    failures=[]
    for child,log,path in jobs:
        rc=child.wait();log.close()
        if rc:failures.append(dict(config=str(path),returncode=rc))
    assert not failures,failures
    models=[check(read(p)) for p in paths]
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_K1_FIRST_FAMILY_SCORE_PACK',time=stamp(),family=a.family,
        models=models,same_original_scorer_code=ref(numeric),one_training_process_per_GPU=True,
        original_configuration_initialization_data_and_budget_unchanged=True),True)
    print('K1_FIRST_FAMILY_SCORES_READY',a.family,[(m['dose'],next(r['PDMS'] for r in m['rows'] if r['main'] and r['population']=='TEST')) for m in models],flush=True)


def join(a):
    check_code();models=[];sources=[]
    for family in FAMILIES:
        path=WF/'score_packs/first_by_family'/family/'COMPLETE.json';proof=read(path)
        assert proof['status']=='COMPLETE_B13_K1_FIRST_FAMILY_SCORE_PACK';sources.append(ref(path))
        models += [check(read(config(family,d,SEEDS[0]))) for d in DOSES]
    assert len(models)==15 and len({m['name'] for m in models})==15
    atomic(WF/'score_packs/first/COMPLETE.json',dict(status='COMPLETE_B13_K1_NATIVE_SCORE_PACK',time=stamp(),
        phase='first',models=models,one_training_process_per_card=True,family_packs=sources,
        numerical_protocol_unchanged=True),True)


def dispatch(a):
    check_code();old='b13_k1_first_FH';assert not (POOL/f'results/{old}.json').exists()
    claim=POOL/'claims'/old;claim.mkdir(parents=True,exist_ok=False)
    owner=dict(status='B13_SUPERSEDED_ENGINEERING_HOLD',time=stamp(),task=old,
        reason='Stream same first15 independent scorer trainings as five ready family packs; no model/data/budget change')
    tmp=claim/('OWNER.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(owner,indent=2)+'\n');os.link(tmp,claim/'OWNER.json');tmp.unlink()
    file=ROOT/'resources/ENGINEERING_REPLACEMENTS.json';before=read(file);atomic(BASE/'engineering/BEFORE_STREAM_SCORE_HOLDS.json',before,True)
    tasks=[];needs=[];p=Path(__file__).resolve()
    for family in FAMILIES:
        ident='b13_r137_k1_first_FH_'+family
        dependencies=[need(WF/'predictions'/name(family,d,SEEDS[0])/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS') for d in DOSES]
        tasks.append(submit(ident,p,['pack','--family',family],gpu=3,cpu=48,needs=dependencies,priority=60))
        needs.append(need(WF/'score_packs/first_by_family'/family/'COMPLETE.json','COMPLETE_B13_K1_FIRST_FAMILY_SCORE_PACK'))
    tasks.append(submit('b13_r137_k1_first_FH_join',p,['join'],cpu=32,needs=needs,priority=55))
    before['held_tasks'].append(dict(task=old,replacement='b13_r137_k1_first_FH_join',reason=owner['reason']));atomic(file,before)
    atomic(ROOT/'resources/submissions/r137_k1_stream_first_scorers.json',dict(time=stamp(),tasks=tasks,
        held_task=old,unchanged_first_model_count=15,unchanged_total_model_count=25,no_inflight_task_interrupted=True),True)
    print('K1_FIRST_SCORERS_STREAMED_BY_FAMILY',len(tasks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pack','join','dispatch']);p.add_argument('--family',choices=FAMILIES);a=p.parse_args();globals()[a.action](a)
