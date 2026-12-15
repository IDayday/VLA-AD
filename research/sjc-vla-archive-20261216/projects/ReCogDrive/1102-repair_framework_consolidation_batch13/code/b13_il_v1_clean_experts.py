"""Current IL + actual PDMS qualified same-scene pairs, unchanged IL/v2 fit kernel."""
from b13_common import *
import argparse
BASE=ROOT/'stage4_il_v1_clean';FIT=BASE/'expert_fitting'

def fit(a):
    check_code();import b13_il_experts_v2 as kernel
    assert read(FIT/'PAIRS.json')['all_qualified_actual_v1_PDMS']
    kernel.FIT=FIT;kernel.fit(a)

def packed():
    check_code();folder=FIT/'launches';folder.mkdir(parents=True,exist_ok=True);children=[]
    for K in [7,8,9,10]:
        for fold in [-1,0,1,2,3,4]:
            log=(folder/f'K{K}_fold{fold}.log').open('x')
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--K',str(K),'--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((child,log,K,fold))
    errors=[]
    for child,log,K,fold in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(K=K,fold=fold,returncode=rc))
    assert not errors,errors
    atomic(FIT/'COMPLETE.json',dict(status='FITTED_B13_CLEAN_IL_V1_K7_TO10_SIX_FOLD_PROPOSALS',time=stamp(),source=ref(FIT/'PAIRS.json'),K_menu=[7,8,9,10],strength_menu=[1.,1.5,2.],same_numeric_kernel_as_IL_v2=True,only_current_IL_PDMS_pairs=True),True)

def dispatch():
    check_code();code=Path(__file__).parent;tasks=[]
    tasks.append(submit('b13_r080_clean_IL_v1_experts',code/'b13_il_v1_clean_experts.py',['packed'],cpu=48,needs=[need(BASE/'pairs/FINAL_ACCEPTANCE.json','PASS_B13_CLEAN_IL_PDMS_PAIRING_FULL_WORKFLOW')],priority=80))
    tasks.append(submit('b13_r080_clean_IL_v1_library_prepare',code/'b13_il_v1_clean_library.py',['prepare'],cpu=24,needs=[need(FIT/'COMPLETE.json','FITTED_B13_CLEAN_IL_V1_K7_TO10_SIX_FOLD_PROPOSALS')],priority=80))
    tasks.append(submit('b13_r080_clean_IL_v1_library_dispatch',code/'b13_il_v1_clean_library.py',['dispatch'],cpu=8,needs=[need(BASE/'DATA.json','READY_B13_IL_V1_METHOD_DATA')],priority=80))
    tasks.append(submit('b13_r081_clean_IL_v1_workflow_dispatch',code/'b13_il_v1_clean_workflow.py',['dispatch'],cpu=8,needs=[need(BASE/'DATA.json','READY_B13_IL_V1_METHOD_DATA')],priority=80))
    atomic(ROOT/'resources/submissions/r080_clean_IL_v1_successors.json',dict(time=stamp(),tasks=tasks,scope='Clean IL/PDMS full K7..10 x3dose workflow; no reused RL or v2 endpoint'),True)
    print('CLEAN_IL_SUCCESSOR_GRAPH_SUBMITTED',len(tasks),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','packed','dispatch']);p.add_argument('--K',type=int,default=8);p.add_argument('--fold',type=int,default=-1);a=p.parse_args()
    {'fit':lambda:fit(a),'packed':packed,'dispatch':dispatch}[a.action]()
