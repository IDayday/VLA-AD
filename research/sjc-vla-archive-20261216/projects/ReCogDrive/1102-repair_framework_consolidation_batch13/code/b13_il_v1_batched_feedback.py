"""Versioned feedback-only engineering; keep the clean IL/PDMS method unchanged."""
from b13_common import *
import shutil, ast

BASE=ROOT/'stage4_il_v1_clean'
ENGINEERING=BASE/'engineering_batch_feedback_v1'


def build():
    assert read(ENGINEERING/'DSW_GATE.json')['status']=='PASS_B13_IL_CANDIDATE_BATCHING_DSW_TRAJECTORY_AND_REAL_PDMS'
    assert read(BASE/'DATA.json')['all_GT_pairs_from_current_IL_and_actual_PDMS']
    assert read(BASE/'expert_fitting/PAIRS.json')['all_qualified_actual_v1_PDMS']
    assert not list((ROOT/'configs/IL_v1_clean').glob('*.json'))
    code=ENGINEERING/'code';code.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).parent
    for p in source.glob('*.py'):
        text=p.read_text()
        if p.name=='b13_mixed_library.py':
            start="     for k in range(1,count):\n"
            stop="    jobs.append((j,scoring.submit(score,"
            first=text.index(start,text.index('def worker(a):'));last=text.index(stop,first)
            old=text[first:last]
            assert 'sample_chain(model,edited' in old and 'targets[j,k]=states[2]' in old
            replacement=("     from b13_feedback_batch_kernel import candidate_chains\n"
                "     batch_states,batch_plans=candidate_chains(model,z,aux,mask,torch.tensor(delta[j,1:],device='cuda'),case['token'])\n"
                "     plans[j,1:]=batch_plans.cpu().numpy()\n"
                "     if i in teacher:targets[j,1:]=batch_states[:,0].cpu().numpy()\n")
            text=text[:first]+replacement+text[last:]
            text=text.replace('separate_domain_evaluator=True','separate_domain_evaluator=True,candidate_batching=True,original_five_noise_streams=True')
        if p.name=='b13_il_v1_clean_library.py':
            old="BASE/'library'/f'K{K}'";assert text.count(old)==1
            text=text.replace(old,"BASE/'library_batched_v1'/f'K{K}'")
            text=text.replace('b13_r080_clean_IL_v1','b13_r099_batched_IL_v1_library')
            text=text.replace('r080_clean_IL_v1_library_dispatched.json','r099_batched_IL_v1_library_dispatched.json')
            # Canonical aliases contain only selected-family metadata. Configs,
            # actual feedback, and expert-source refs retain versioned locations.
            alias="""
_versioned_publish=publish
def publish(a):
 _versioned_publish(a)
 source=location(a.K)/'BANK_SELECTION.json'
 atomic(BASE/f'library/K{a.K}/screen/BANK_SELECTION.json',dict(read(source),metadata_only_alias=True,versioned_source=ref(source),no_old_feedback_reused=True),True)

"""
            text=text.replace("if __name__=='__main__':",alias+"if __name__=='__main__':")
        if p.name=='b13_il_v1_clean_workflow.py':
            text=text.replace('b13_r081_clean_IL_v1','b13_r099_batched_IL_v1_workflow')
            text=text.replace('b13_r081_clean_','b13_r099_batched_')
            text=text.replace('r081_clean_IL_v1_workflow.json','r099_batched_IL_v1_workflow.json')
            text=text.replace('r081_clean_IL_v1_repeats.json','r099_batched_IL_v1_repeats.json')
        compile(text,str(code/p.name),'exec');(code/p.name).write_text(text)
    shutil.copy2(ROOT/'PLAN.md',code/'PLAN_SNAPSHOT.md')
    manifest=BASE/'library/CASES.json'
    assert manifest.exists()
    for K in [7,8,9,10]:
        for dose in ['screen','L1','L15','L2']:
            folder=BASE/f'library_batched_v1/K{K}/{dose}';folder.mkdir(parents=True,exist_ok=False)
            (folder/'CASES.json').symlink_to(manifest)
    atomic(ENGINEERING/'CODE_BUILD.json',dict(status='BUILT_B13_IMMUTABLE_BATCHED_IL_V1_FEEDBACK_CONTEXT',time=stamp(),
        files={p.name:sha(p) for p in code.glob('*.py')},source=str(source),
        scientific_pairs=ref(BASE/'expert_fitting/PAIRS.json'),same_fitted_proposals=ref(BASE/'expert_fitting/COMPLETE.json'),
        same_data=ref(BASE/'DATA.json'),same_native_IL_head=ref(RUN/'behavior_teacher/COMPLETE.json'),
        only_generation_worker_and_feedback_path_changed=True,
        A_and_FH_numerical_kernels_unchanged=True,
        no_prior_RL_or_IL_v2_optimized_states_used_for_construction=True),True)
    print('VERSIONED_BATCHED_IL_V1_CONTEXT_BUILT',flush=True)


def dispatch():
    check_code();code=ENGINEERING/'code'
    build=read(ENGINEERING/'CODE_BUILD.json')
    assert all(sha(code/k)==v for k,v in build['files'].items())
    tasks=[]
    for suffix,old,module in [
        ('library_dispatch','b13_r090_user_order_r089_stream_r080_clean_IL_v1_library_dispatch','b13_il_v1_clean_library.py'),
        ('workflow_dispatch','b13_r090_user_order_r089_stream_r081_clean_IL_v1_workflow_dispatch','b13_il_v1_clean_workflow.py')]:
        original=read(ROOT/'resources/tasks'/(old+'.json'))
        owner=read(POOL/'claims'/old/'OWNER.json');assert owner['status']=='B13_SUPERSEDED_ENGINEERING_HOLD'
        prerequisites=original['requires']+[need(ENGINEERING/'ROOT_REVIEW.json','PASS_B13_IL_BATCHED_FEEDBACK_ENGINEERING_REVIEW')]
        tasks.append(submit('b13_r099_IL_v1_batched_'+suffix,code/module,original['arguments'],
            gpu=original['resources']['gpu_count'],cpu=original['resources']['cpu_count'],needs=prerequisites,priority=original['priority']))
    atomic(ROOT/'resources/submissions/r099_IL_v1_batched_feedback_parents.json',dict(time=stamp(),tasks=tasks,
        source=ref(ENGINEERING/'CODE_BUILD.json'),versioned_feedback_not_overwriting_serial=True,
        all_original_mainline_and_light_barriers_preserved=True,
        formal_feedback_waits_for_true16_and_root_semantic_review=True),True)
    print('BATCHED_IL_V1_PARENTS_QUEUED_WITH_ORIGINAL_BARRIERS',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','dispatch']);a=p.parse_args()
    build() if a.action=='build' else dispatch()
