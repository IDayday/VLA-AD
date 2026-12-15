"""Complete unchanged v2 evaluation for the user-promoted K8/1x single model."""
from b13_common import *
import shutil,argparse

PACK=RUN/'user_primary_k8_v1'
BASE=RUN/'navhard_transfer_user_K8_v1'

def prepare():
    selection=read(RUN/'workflow/USER_PRIMARY_K8_SELECTION.json')
    assert selection['K']==8 and selection['dose']==1 and selection['seed']==20261026 and selection['epoch']==4
    code=PACK/'code';code.mkdir(parents=True,exist_ok=False)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,code/p.name)
    shutil.copy2(Path(__file__).parent/'PLAN_SNAPSHOT.md',code/'PLAN_SNAPSHOT.md')
    for name in ['b13_il_navhard.py','b13_il_navhard_score.py']:
        path=code/name;text=path.read_text().replace("BASE=RUN/'navhard_transfer'","BASE=RUN/'navhard_transfer_user_K8_v1'")
        assert 'USER_PRIMARY_K8_SELECTION.json' not in text
        text=text.replace("'workflow/MAIN_SELECTION.json'","'workflow/USER_PRIMARY_K8_SELECTION.json'")
        compile(text,str(path),'exec');path.write_text(text)
    path=code/'b13_il_official_replay.py';text=path.read_text()
    text=text.replace("DEST = RUN / 'workflow/official_aggregation_replay'","DEST = RUN / 'workflow/official_aggregation_replay_user_K8_v1'")
    text=text.replace("'workflow/MAIN_SELECTION.json'","'workflow/USER_PRIMARY_K8_SELECTION.json'")
    text=text.replace("K10/merged/v1/previous.npy","K8/merged/v1/previous.npy").replace('np.arange(len(ids))%11','np.arange(len(ids))%9').replace('checks=compare(10,1.5,ids,choice)','checks=compare(8,1.,ids,choice)')
    compile(text,str(path),'exec');path.write_text(text)
    BASE.mkdir(parents=True,exist_ok=True);(BASE/'assets').symlink_to(RUN/'navhard_transfer/assets',target_is_directory=True)
    atomic(PACK/'CODE_BUILD.json',dict(status='SEALED_USER_PRIMARY_K8_TRANSFER_SAME_EVALUATION',time=stamp(),
        files={p.name:sha(p) for p in code.glob('*.py')},source_selection=ref(RUN/'workflow/USER_PRIMARY_K8_SELECTION.json'),
        copied_current_code_only_explicit_K8_paths_changed=True,only_shared_frozen_input_assets_reused=True),True)

def dispatch():
    code=PACK/'code';script=code/'b13_il_navhard.py';score=code/'b13_il_navhard_score.py';tasks=[];prefix='b13_r103_user_primary_K8';gates=[]
    for scope in ['DSW','real16','formal']:
        if scope=='DSW':
            first=read(NV/'resources/NAVHARD_CASES.json')['cases'][0]['token']
            tasks.append(submit(prefix+'_DSW_A',script,['auxiliary','--scope',scope],gpu=1,cpu=12,priority=12))
            before=need(BASE/'auxiliary'/first/'COMPLETE.json','COMPLETE_B13_IL_NAVHARD_AUXILIARY')
        else:
            prior='DSW' if scope=='real16' else 'real16'
            tasks.append(submit(prefix+'_'+scope+'_A',script,['pool','--kind','auxiliary','--scope',scope],gpu=16,cpu=48,
                needs=[need(BASE/f'{prior}_generate_GATE.json','PASS_B13_IL_NAVHARD_CHAIN_GATE')],priority=14))
            before=need(BASE/f'launches/auxiliary/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_GPU_POOL')
        tasks.append(submit(prefix+'_'+scope+'_choose',script,['choose','--scope',scope],gpu=1,cpu=16,needs=[before],priority=13))
        chosen=need(BASE/f'choices/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_ALL_CHOICES')
        if scope=='DSW':
            tasks.append(submit(prefix+'_DSW_G',script,['generate','--scope',scope],gpu=1,cpu=12,needs=[chosen],priority=12))
            before=need(BASE/'predictions'/first/'COMPLETE.json','COMPLETE_B13_IL_NAVHARD_SELECTED_ORIGINAL_G')
        else:
            tasks.append(submit(prefix+'_'+scope+'_G',script,['pool','--kind','generate','--scope',scope],gpu=16,cpu=48,needs=[chosen],priority=14))
            before=need(BASE/f'launches/generate/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_GPU_POOL')
        tasks.append(submit(prefix+'_'+scope+'_gate',script,['full_gate','--kind','generate','--scope',scope],cpu=16,needs=[before],priority=12))
    tasks.append(submit(prefix+'_score',score,['evaluate','--workers','80'],cpu=88,needs=[need(BASE/'formal_generate_GATE.json','PASS_B13_IL_NAVHARD_CHAIN_GATE')],priority=15))
    tasks.append(submit(prefix+'_merge',score,['merge'],cpu=40,needs=[need(BASE/'scores/formal/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_METRIC_POOL')],priority=12))
    script=code/'b13_il_official_replay.py';dest=RUN/'workflow/official_aggregation_replay_user_K8_v1'
    tasks.append(submit(prefix+'_official_gate',script,['gate'],cpu=24,priority=12))
    tasks.append(submit(prefix+'_official_full',script,['full'],cpu=48,needs=[need(dest/'DSW_GATE.json','PASS_B13_IL_STOCK_POLICY_REPLAY_GATE')],priority=13))
    atomic(ROOT/'resources/submissions/r103_user_primary_K8_transfer.json',dict(time=stamp(),tasks=tasks,
        source_selection=ref(RUN/'workflow/USER_PRIMARY_K8_SELECTION.json'),same_official_evaluation_kernels=True,
        no_NAVHARD_training_or_selection=True),True)
    print('USER_PRIMARY_K8_TRANSFER_TASKS_SUBMITTED',len(tasks),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','dispatch']);globals()[parser.parse_args().action]()
