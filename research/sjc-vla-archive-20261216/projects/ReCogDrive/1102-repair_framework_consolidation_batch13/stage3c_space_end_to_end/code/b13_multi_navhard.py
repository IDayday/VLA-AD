"""Independent two-stage transfer of the TUNE-frozen IL/v2 large-K representative."""
from b13_common import *
import argparse
MULTI=ROOT/'stage8_multi_experts/IL_v2/run_v1'
BASE=MULTI/'navhard_transfer'


def prepare():
    check_code();final=read(MULTI/'workflow/FINAL_ACCEPTANCE.json')
    assert final['status']=='PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS'
    group=next(g for g in final['groups'] if g['K']==final['main'])
    representative=max(group['models'],key=lambda m:m['TUNE_ePDMS'])
    atomic(MULTI/'workflow/MAIN_SELECTION.json',dict(status='FROZEN_B13_MULTIK_IL_V2_TRANSFER_BY_TUNE',time=stamp(),representative_config=representative['config'],K=group['K'],dose=group['dose'],statistics=group['statistics'],uses_TEST=False,uses_NAVHARD=False,source=ref(MULTI/'workflow/FINAL_ACCEPTANCE.json')),True)
    assets=ROOT/'stage4_v2/navhard_transfer/assets'
    assert read(ROOT/'stage4_v2/navhard_transfer/ACCEPTANCE.json')['observations']==5912
    BASE.mkdir(parents=True,exist_ok=True);(BASE/'assets').symlink_to(assets,target_is_directory=True)
    atomic(BASE/'INPUT_READY.json',dict(status='READY_B13_MULTIK_NAVHARD_IDENTICAL_IL_INPUTS',time=stamp(),scene_assets=str(assets),original_IL_base_unchanged=True,scene_input_only_no_old_choices_or_predictions=True),True)


def run(a):
    check_code();build=read(MULTI/'CODE_BUILD.json');code=MULTI/'code'
    for filename,expected in build['files'].items():assert sha(code/filename)==expected,filename
    script='b13_il_navhard_score.py' if a.metric else 'b13_il_navhard.py'
    command=[sys.executable,'-u','-B',str(code/script),a.operation,*a.arguments]
    result=subprocess.run(command,cwd=W,env=os.environ.copy())
    assert result.returncode==0,(script,a.operation,result.returncode)


def dispatch():
    check_code();code=Path(__file__).parent;tasks=[];prefix='b13_r086_multi_IL_v2_navhard';p=code/'b13_multi_navhard.py'
    tasks.append(submit(prefix+'_prepare',p,['prepare'],cpu=16,needs=[need(MULTI/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')],priority=84))
    gate=need(BASE/'INPUT_READY.json','READY_B13_MULTIK_NAVHARD_IDENTICAL_IL_INPUTS')
    for scope in ['DSW','real16','formal']:
        if scope=='DSW':
            tasks.append(submit(prefix+'_DSW_A',p,['run','--operation','auxiliary','--','--scope',scope],gpu=1,cpu=12,needs=[gate],priority=85))
            first=read(NV/'resources/NAVHARD_CASES.json')['cases'][0]['token'];before=need(BASE/'auxiliary'/first/'COMPLETE.json','COMPLETE_B13_IL_NAVHARD_AUXILIARY')
        else:
            previous='DSW' if scope=='real16' else 'real16'
            tasks.append(submit(prefix+'_'+scope+'_A',p,['run','--operation','pool','--','--kind','auxiliary','--scope',scope],gpu=16,cpu=48,needs=[need(BASE/f'{previous}_generate_GATE.json','PASS_B13_IL_NAVHARD_CHAIN_GATE')],priority=87));before=need(BASE/f'launches/auxiliary/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_GPU_POOL')
        tasks.append(submit(prefix+'_'+scope+'_choose',p,['run','--operation','choose','--','--scope',scope],gpu=1,cpu=16,needs=[before],priority=86))
        choose=need(BASE/f'choices/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_ALL_CHOICES')
        if scope=='DSW':
            tasks.append(submit(prefix+'_DSW_G',p,['run','--operation','generate','--','--scope',scope],gpu=1,cpu=12,needs=[choose],priority=85));before=need(BASE/'predictions'/first/'COMPLETE.json','COMPLETE_B13_IL_NAVHARD_SELECTED_ORIGINAL_G')
        else:
            tasks.append(submit(prefix+'_'+scope+'_G',p,['run','--operation','pool','--','--kind','generate','--scope',scope],gpu=16,cpu=48,needs=[choose],priority=87));before=need(BASE/f'launches/generate/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_GPU_POOL')
        tasks.append(submit(prefix+'_'+scope+'_gate',p,['run','--operation','full_gate','--','--kind','generate','--scope',scope],cpu=16,needs=[before],priority=84))
    tasks.append(submit(prefix+'_score',p,['run','--metric','--operation','evaluate','--','--workers','80'],cpu=88,needs=[need(BASE/'formal_generate_GATE.json','PASS_B13_IL_NAVHARD_CHAIN_GATE')],priority=88))
    tasks.append(submit(prefix+'_acceptance',p,['run','--metric','--operation','merge'],cpu=40,needs=[need(BASE/'scores/formal/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_METRIC_POOL')],priority=84))
    atomic(ROOT/'resources/submissions/r086_multi_IL_v2_navhard.json',dict(time=stamp(),tasks=tasks,only_single_stage_TUNE_winner_transferred=True,no_navhard_training_or_selection=True),True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','dispatch']);parser.add_argument('--operation');parser.add_argument('--metric',action='store_true')
    argv=sys.argv[1:];split=argv.index('--') if '--' in argv else len(argv);args=parser.parse_args(argv[:split]);args.arguments=argv[split+1:]
    {'prepare':prepare,'run':lambda:run(args),'dispatch':dispatch}[args.action]()
