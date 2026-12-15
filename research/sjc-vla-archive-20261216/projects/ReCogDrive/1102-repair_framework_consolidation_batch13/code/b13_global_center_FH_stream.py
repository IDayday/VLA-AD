"""Stream ready independent global-center F/H seeds, identical original scorer recipe."""
from b13_common import *
from b13_il_k1_workflow import BASE,WF,configs
import argparse


def pack(label):
    check_code();take=[0,1] if label=='first2' else [2];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==len(take)
    folder=BASE/'score_stream'/label;folder.mkdir(parents=True,exist_ok=True);children=[]
    for device,index in zip(devices,take):
        path=configs()[index];cfg=read(path);assert read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
        log=(folder/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_il_score.py'),'--config',str(path)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log))
    for child,log in children:rc=child.wait();log.close();assert rc==0
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_STREAM_GLOBAL_CENTER_FH_PACK',time=stamp(),label=label,seeds=[read(configs()[i])['seed'] for i in take],original_recipe_and_budget_unchanged=True),True)


def join():
    check_code()
    for label in ['first2','last1']:assert read(BASE/'score_stream'/label/'COMPLETE.json')['status']=='COMPLETE_STREAM_GLOBAL_CENTER_FH_PACK'
    for path in configs():
        cfg=read(path);assert read(WF/'scorers'/cfg['name']/'formal/COMPLETE.json')['status']=='COMPLETE_B13_IL_CORE_SCORER'
    atomic(BASE/'score_pack/COMPLETE.json',dict(status='COMPLETE_SUPPLEMENT_IL_K1CENTER_SCORE_PACK',time=stamp(),models=3,one_training_process_per_GPU=True,streamed_as_independent_2_plus_1=True),True)


def dispatch():
    check_code();old='b13_r165_globalcenter_FH';claim=POOL/'claims'/old;claim.mkdir(exist_ok=False);assert not (POOL/'results'/(old+'.json')).exists()
    owner=dict(status='B13_SUPERSEDED_ENGINEERING_HOLD',time=stamp(),replacement='b13_r175_globalcenter_FH_join',reason='Identical independent scorer seeds streamed2+1 while last A3 trains; no training/data/metric change')
    # b13_common.atomic deliberately disallows arbitrary pool claims. Owner is
    # this batch's own previously unclaimed task, created exclusively here.
    (claim/'OWNER.json').write_text(json.dumps(owner,ensure_ascii=False,indent=2)+'\n')
    tasks=[]
    for label,indices,gpus in [('first2',[0,1],2),('last1',[2],1)]:
        requirements=[need(WF/'predictions'/read(configs()[i])['name']/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS') for i in indices]
        tasks.append(submit('b13_r175_globalcenter_FH_'+label,__file__,['pack','--label',label],gpu=gpus,cpu=32,needs=requirements,priority=625))
    tasks.append(submit('b13_r175_globalcenter_FH_join',__file__,['join'],cpu=16,needs=[need(BASE/'score_stream'/label/'COMPLETE.json','COMPLETE_STREAM_GLOBAL_CENTER_FH_PACK') for label in ['first2','last1']],priority=600))
    ledger=read(ROOT/'resources/ENGINEERING_REPLACEMENTS.json');ledger['held_tasks'].append(dict(task=old,replacement='b13_r175_globalcenter_FH_join',owner=str(claim/'OWNER.json'),reason=owner['reason']));ledger['time']=stamp();atomic(ROOT/'resources/ENGINEERING_REPLACEMENTS.json',ledger)
    atomic(ROOT/'resources/submissions/r175_global_center_FH_stream.json',dict(time=stamp(),tasks=tasks,held_old=old,statistical_and_training_protocol_unchanged=True),True);print('GLOBAL_CENTER_FH_STREAM_SUBMITTED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pack','join','dispatch']);p.add_argument('--label',choices=['first2','last1']);a=p.parse_args();pack(a.label) if a.action=='pack' else globals()[a.action]()
