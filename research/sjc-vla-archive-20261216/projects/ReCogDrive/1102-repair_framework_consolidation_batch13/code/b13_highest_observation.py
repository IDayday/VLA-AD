"""User-reduced multi-expert followups: one highest observed model per branch.

TEST selects the representative here by explicit user request, never by NAVHARD.
Historical TUNE selections and results remain immutable.
"""
from b13_common import *
import argparse,shutil


def multi(branch):return ROOT/'stage8_multi_experts'/branch/'run_v1'
def cost(branch):return ROOT/'stage8_multi_experts'/branch/'deployment_highest_v3'
def nav():return multi('IL_v2')/'navhard_highest_v2'


def selection(branch):
    folder=multi(branch);target=folder/'workflow/HIGHEST_TEST_OBSERVATION_USER_V1.json'
    if target.exists():return read(target)
    final=read(folder/'workflow/FINAL_ACCEPTANCE.json')
    assert final['status']=='PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS'
    first=read(folder/'workflow/FIRST_SEED_ACCEPTANCE.json')
    metric='ePDMS' if branch=='IL_v2' else 'PDMS'
    models={m['name']:m for m in first['models']}
    for group in final['groups']:
        models.update({m['name']:m for m in group['models']})
    def value(m):return next(r[metric] for r in m['rows'] if r['population']=='TEST' and r['main'])
    chosen=max(models.values(),key=lambda m:(value(m),-m['K'],-m['dose'],-m['seed']))
    result=dict(status='FROZEN_B13_MULTIK_HIGHEST_TEST_OBSERVATION_USER',time=stamp(),
        branch=branch,representative_config=chosen['config'],model=chosen,metric=metric,
        TEST_score=value(chosen),uses_TEST=True,uses_NAVHARD=False,
        rule='Highest complete TEST at each model own full-TUNE-selected epoch; explicit user request',
        first_seed=ref(folder/'workflow/FIRST_SEED_ACCEPTANCE.json'),
        repeated=ref(folder/'workflow/FINAL_ACCEPTANCE.json'),models_compared=len(models))
    atomic(target,result,True);return result


def prepare_cost(a):
    check_code();chosen=selection(a.branch);cfg=read(chosen['representative_config']['path'])
    wf=Path(cfg['workflow_root']);scorer=wf/'scorers'/cfg['name']/'formal'
    epoch=read(scorer/'COMPLETE.json')['main_epoch']
    entry=dict(name=a.branch+'_HIGHEST',config=chosen['representative_config'],
        auxiliary=ref(wf/'runs'/cfg['name']/'formal/epoch4/weights.pt'),
        scorer=ref(scorer/f'epoch{epoch}/weights.pt'),Base_only=False,
        source_selection=ref(multi(a.branch)/'workflow/HIGHEST_TEST_OBSERVATION_USER_V1.json'),
        selected_by='highest TEST observation requested by user; epoch by full TUNE')
    panel=read(ROOT/'stage7_deployment/PROTOCOL.json')
    atomic(cost(a.branch)/'PROTOCOL.json',dict(panel,time=stamp(),entries=[entry],
        branch=a.branch,metric=chosen['metric'],internal_log_score_tolerance=.005,
        selection_exact=True,trajectory_tolerance=2e-4,true_metric_tolerance=.001,
        only_highest_observation=True),True)


def run_cost(a):
    import b13_deployment as kernel
    kernel.BASE=cost(a.branch);a.name=a.branch+'_HIGHEST';a.internal_score_tolerance=.005
    kernel.benchmark(a)


def audit_cost(a):
    import b13_multi_deployment as kernel
    kernel.folder=cost;a.name=a.branch+'_HIGHEST';kernel.audit(a)


def summary_cost(a):
    from b13_deployment_summary import summarize
    base=(ROOT/'stage7_deployment/formal/RL_BASE' if a.branch=='RL_v1'
        else ROOT/'stage8_multi_experts/IL_v2/deployment_v1/formal/IL_v2_BASE')
    baseline,_=summarize(base);record,_=summarize(cost(a.branch)/'formal'/(a.branch+'_HIGHEST'))
    assert record['hardware']['device']==baseline['hardware']['device']
    baseline_identity=None
    if a.branch=='IL_v1':
        original=read(ROOT/'stage8_multi_experts/IL_v2/deployment_v1/PROTOCOL.json')
        base_entry=next(e for e in original['entries'] if e.get('Base_only'))
        source_cfg=read(base_entry['config']['path']);target_cfg=read(selection(a.branch)['representative_config']['path'])
        source_head=read(source_cfg['native_head_source']);target_head=read(target_cfg['native_head_source'])
        assert source_head['weights']==target_head['weights']
        assert read(cost(a.branch)/'PROTOCOL.json')['main_indices']==original['main_indices']
        baseline_identity=dict(source=ref(ROOT/'stage8_multi_experts/IL_v2/deployment_v1/PROTOCOL.json'),
            source_head=ref(source_cfg['native_head_source']),target_head=ref(target_cfg['native_head_source']),
            same_unchanged_original_IL_VLM_and_head=True,same_raw_input_panel=True,
            metric_change_has_no_effect_on_measured_Base_runtime=True)
    record['additional_P50_ms']=record['latency_ms']['P50']-baseline['latency_ms']['P50']
    record['P50_factor_vs_own_Base']=record['latency_ms']['P50']/baseline['latency_ms']['P50']
    if a.branch=='RL_v1':
        core=read(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json')['records'][1]
        record['additional_P50_ms_vs_core_K8']=record['latency_ms']['P50']-core['latency_ms']['P50']
    atomic(cost(a.branch)/'ACCEPTANCE.json',dict(status='PASS_B13_HIGHEST_MULTIK_RAW_COST',
        time=stamp(),branch=a.branch,records=[baseline,record],selection=selection(a.branch),
        raw_image_input=True,all_candidates_jointly_scored=True,
        base_timing_reused_from_identical_model_and_panel=True,
        IL_v1_reused_IL_v2_Base_timing_identity=baseline_identity,
        not_a_new_full_population_policy_score=True),True)


def prepare_nav(a):
    check_code();chosen=selection('IL_v2');source=multi('IL_v2')/'code';dest=nav()/'code'
    assert not dest.exists();dest.mkdir(parents=True)
    selection_name='workflow/HIGHEST_TEST_OBSERVATION_USER_V1.json'
    for p in source.glob('*.py'):
        text=p.read_text()
        if p.name in ['b13_il_navhard.py','b13_il_navhard_score.py']:
            text=text.replace("BASE=RUN/'navhard_transfer'","BASE=RUN/'navhard_highest_v2'")
            text=text.replace('workflow/MAIN_SELECTION.json',selection_name)
        compile(text,str(dest/p.name),'exec');(dest/p.name).write_text(text)
    shutil.copy2(ROOT/'PLAN.md',dest/'PLAN_SNAPSHOT.md')
    assets=ROOT/'stage4_v2/navhard_transfer/assets'
    assert read(ROOT/'stage4_v2/navhard_transfer/ACCEPTANCE.json')['observations']==5912
    (nav()/'assets').symlink_to(assets,target_is_directory=True)
    atomic(nav()/'CODE_BUILD.json',dict(status='BUILT_B13_HIGHEST_NAVHARD_CONTEXT',time=stamp(),
        files={p.name:sha(p) for p in dest.glob('*.py')},selection=chosen),True)
    atomic(nav()/'INPUT_READY.json',dict(status='READY_B13_HIGHEST_NAVHARD_INPUTS',time=stamp(),
        original_IL_base_unchanged=True,scene_input_only_no_old_choices_or_predictions=True),True)


def run_nav(a):
    check_code();code=nav()/'code'
    for filename,h in read(nav()/'CODE_BUILD.json')['files'].items():assert sha(code/filename)==h
    script='b13_il_navhard_score.py' if a.metric else 'b13_il_navhard.py'
    result=subprocess.run([sys.executable,'-u','-B',str(code/script),a.operation,*a.arguments],cwd=W,env=os.environ.copy())
    assert result.returncode==0,(script,a.operation,result.returncode)


def dispatch(a):
    check_code();code=Path(__file__).parent;p=code/Path(__file__).name;tasks=[]
    for branch in ['RL_v1','IL_v2']:
        prefix='b13_r104_highest_cost_'+branch;args=['--branch',branch]
        final=need(multi(branch)/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')
        tasks.append(submit(prefix+'_prepare',p,['prepare_cost',*args],cpu=8,needs=[final],priority=34))
        tasks.append(submit(prefix+'_DSW',p,['run_cost',*args,'--scope','DSW'],gpu=1,cpu=12,
            needs=[need(cost(branch)/'PROTOCOL.json','FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL')],priority=35))
        tasks.append(submit(prefix+'_timing',p,['run_cost',*args],gpu=1,cpu=16,
            needs=[need(cost(branch)/'DSW'/(branch+'_HIGHEST')/'COMPLETE.json','PASS_B13_RAW_DEPLOYMENT_DSW')],priority=36))
        tasks.append(submit(prefix+'_audit',p,['audit_cost',*args],cpu=16,
            needs=[need(cost(branch)/'formal'/(branch+'_HIGHEST')/'COMPLETE.json','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT')],priority=34))
        status='PASS_B13_RAW_END_TO_END_AND_TRUE_EPDMS' if branch=='IL_v2' else 'PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS'
        tasks.append(submit(prefix+'_summary',p,['summary_cost',*args],cpu=12,
            needs=[need(cost(branch)/'formal'/(branch+'_HIGHEST')/'ACCEPTANCE.json',status)],priority=34))
    prefix='b13_r104_highest_IL_v2_navhard'
    tasks.append(submit(prefix+'_prepare',p,['prepare_nav'],cpu=16,
        needs=[need(multi('IL_v2')/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')],priority=34))
    gate=need(nav()/'INPUT_READY.json','READY_B13_HIGHEST_NAVHARD_INPUTS')
    first=read(NV/'resources/NAVHARD_CASES.json')['cases'][0]['token']
    for scope in ['DSW','real16','formal']:
        if scope=='DSW':
            tasks.append(submit(prefix+'_DSW_A',p,['run_nav','--operation','auxiliary','--','--scope',scope],gpu=1,cpu=12,needs=[gate],priority=35))
            before=need(nav()/'auxiliary'/first/'COMPLETE.json','COMPLETE_B13_IL_NAVHARD_AUXILIARY')
        else:
            previous='DSW' if scope=='real16' else 'real16'
            tasks.append(submit(prefix+'_'+scope+'_A',p,['run_nav','--operation','pool','--','--kind','auxiliary','--scope',scope],gpu=16,cpu=48,
                needs=[need(nav()/f'{previous}_generate_GATE.json','PASS_B13_IL_NAVHARD_CHAIN_GATE')],priority=37))
            before=need(nav()/f'launches/auxiliary/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_GPU_POOL')
        tasks.append(submit(prefix+'_'+scope+'_choose',p,['run_nav','--operation','choose','--','--scope',scope],gpu=1,cpu=16,needs=[before],priority=36))
        choice=need(nav()/f'choices/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_ALL_CHOICES')
        if scope=='DSW':
            tasks.append(submit(prefix+'_DSW_G',p,['run_nav','--operation','generate','--','--scope',scope],gpu=1,cpu=12,needs=[choice],priority=35))
            before=need(nav()/'predictions'/first/'COMPLETE.json','COMPLETE_B13_IL_NAVHARD_SELECTED_ORIGINAL_G')
        else:
            tasks.append(submit(prefix+'_'+scope+'_G',p,['run_nav','--operation','pool','--','--kind','generate','--scope',scope],gpu=16,cpu=48,needs=[choice],priority=37))
            before=need(nav()/f'launches/generate/{scope}/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_GPU_POOL')
        tasks.append(submit(prefix+'_'+scope+'_gate',p,['run_nav','--operation','full_gate','--','--kind','generate','--scope',scope],cpu=16,needs=[before],priority=34))
    tasks.append(submit(prefix+'_score',p,['run_nav','--metric','--operation','evaluate','--','--workers','80'],cpu=88,
        needs=[need(nav()/'formal_generate_GATE.json','PASS_B13_IL_NAVHARD_CHAIN_GATE')],priority=38))
    tasks.append(submit(prefix+'_acceptance',p,['run_nav','--metric','--operation','merge'],cpu=40,
        needs=[need(nav()/'scores/formal/COMPLETE.json','COMPLETE_B13_IL_NAVHARD_METRIC_POOL')],priority=34))
    atomic(ROOT/'resources/submissions/r104_highest_observation_followups.json',dict(time=stamp(),tasks=tasks,
        user_scope='highest observed only; HUGSIM first then formal IL K8 then large-K followups',
        no_changes_to_old_TUNE_selections=True),True)
    print('HIGHEST_OBSERVATION_FOLLOWUPS_SUBMITTED',len(tasks),flush=True)


def dispatch_il_v1_cost(a):
    """Finish the existing IL large-K cost requirement after its full grid."""
    check_code();p=Path(__file__).resolve();branch='IL_v1';tasks=[];args=['--branch',branch]
    prefix='b13_r110_IL_v1_highest_cost'
    ready=[need(ROOT/'stage4_il_v1_clean/workflow/USER_GRID_FINAL_ACCEPTANCE.json','PASS_B13_USER_IL_V1_FINAL_GRID'),
        need(multi(branch)/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')]
    tasks.append(submit(prefix+'_prepare',p,['prepare_cost',*args],cpu=8,needs=ready,priority=160))
    tasks.append(submit(prefix+'_DSW',p,['run_cost',*args,'--scope','DSW'],gpu=1,cpu=12,
        needs=[need(cost(branch)/'PROTOCOL.json','FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL')],priority=161))
    tasks.append(submit(prefix+'_timing',p,['run_cost',*args],gpu=1,cpu=16,
        needs=[need(cost(branch)/'DSW'/(branch+'_HIGHEST')/'COMPLETE.json','PASS_B13_RAW_DEPLOYMENT_DSW')],priority=162))
    tasks.append(submit(prefix+'_audit',p,['audit_cost',*args],cpu=16,
        needs=[need(cost(branch)/'formal'/(branch+'_HIGHEST')/'COMPLETE.json','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT')],priority=160))
    tasks.append(submit(prefix+'_summary',p,['summary_cost',*args],cpu=12,
        needs=[need(cost(branch)/'formal'/(branch+'_HIGHEST')/'ACCEPTANCE.json','PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS')],priority=160))
    atomic(ROOT/'resources/submissions/r110_IL_v1_highest_cost.json',dict(time=stamp(),tasks=tasks,
        scope='Existing multiexpert raw deployment requirement, highest observation only; after accepted cleanILv1 grid and before conditional controls',
        no_new_model_or_hyperparameter=True,no_extreme_optimization=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare_cost','run_cost','audit_cost','summary_cost','prepare_nav','run_nav','dispatch','dispatch_il_v1_cost'])
    p.add_argument('--branch',choices=['RL_v1','IL_v2','IL_v1']);p.add_argument('--scope',default='formal');p.add_argument('--operation');p.add_argument('--metric',action='store_true')
    argv=sys.argv[1:];split=argv.index('--') if '--' in argv else len(argv)
    a=p.parse_args(argv[:split]);a.arguments=argv[split+1:];globals()[a.action](a)
