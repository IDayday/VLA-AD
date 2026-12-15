"""Incremental independent scientific acceptance; no scheduling or model changes."""
from vp_common_v2 import *
import argparse


def test_selection_provenance(exp,segment,evaluation):
    destination=ROOT/'acceptance/test_selection_provenance'/f'{exp}_s{segment:02d}_V1.json'
    if destination.exists():
        proof=read(destination);assert proof['evaluation']==ref(evaluation)
        assert proof['status']=='PASS_TUNE_SELECTION_FROZEN_BEFORE_OWN_TEST_GENERATION';return ref(destination)
    import math
    p=ROOT/'selection'/exp/'BEST_TUNE.json';selection=read(p)
    assert selection['status']=='COMPLETE_TUNE_SELECTED' and selection['TEST_not_read'] and selection['best']['segment']==segment
    assert [x['segment'] for x in selection['rows']]==list(range(len(selection['rows'])))
    audits=[]
    for row in selection['rows']:
        pp=ROOT/'evaluation'/exp/f"segment{row['segment']:02d}"/'TUNE/COMPLETE.json'
        assert row['source']==ref(pp);tune=read(pp)
        assert tune['population']=='TUNE' and tune['scenes']==17475 and tune['exact_actual_policy_joint_EC']
        assert math.isfinite(row['ePDMS']) and abs(row['ePDMS']-tune['ePDMS'])<1e-10
        audit=ROOT/'acceptance/segments'/f"{exp}_s{row['segment']:02d}_V1.json";aa=read(audit)
        assert aa['status']=='PASS_VLM_COMPLETED_SEGMENT_UPDATE_EXPOSURE_AND_SCOPE' and aa['no_TUNE_or_TEST_used'];audits.append(ref(audit))
    assert max(selection['rows'],key=lambda x:(x['ePDMS'],-x['segment']))==selection['best']
    immutable=[x for x in p.parent.glob('REVIEW*.json') if sha(x)==sha(p)];assert immutable
    ident=f'b16_vlm_{exp.lower()}_s{segment:02d}_test_plans_v1';pool=Path('/mnt/workspace/compute-pool/pools/main')
    submission=ROOT/'resources/submissions'/(ident+'.json');submitted=read(submission)
    args=submitted['arguments'];assert args[0]=='gpu_pool'
    assert args[args.index('--experiment')+1]==exp and int(args[args.index('--segment')+1])==segment and args[args.index('--population')+1]=='TEST'
    started=pool/'claims'/ident/'STARTED.json';start=read(started);assert start['task']==ident
    parse=datetime.datetime.fromisoformat
    assert parse(selection['time'])<=parse(submitted['time'])<=parse(start['time'])
    script=Path(submitted['script']['path']);assert ref(script)==submitted['script']
    ev=read(evaluation);expected_model=ROOT/'runs'/exp/'formal'/f'segment{segment:02d}/COMPLETE.json'
    assert ev['source_model']==ref(expected_model) and ev['population']=='TEST'
    legacy="test_not_for_training_selection=a.population!='TEST'" in script.read_text()
    if legacy:assert ev['test_not_for_training_selection'] is False
    else:assert ev['test_not_for_training_selection'] is True
    save(destination,dict(status='PASS_TUNE_SELECTION_FROZEN_BEFORE_OWN_TEST_GENERATION',experiment=exp,segment=segment,
        evaluation=ref(evaluation),original_boolean=ev.get('test_not_for_training_selection'),legacy_boolean_expression_reversed=legacy,
        not_used_for_this_checkpoint_selection=True,not_a_claim_of_new_blind_TEST=True,
        immutable_selection=ref(sorted(immutable)[0]),selected_model=ref(expected_model),completed_course_TRAIN_exposure_audits=audits,
        TEST_submission=ref(submission),TEST_started=ref(started),evaluator_source=ref(script),
        selection_time=selection['time'],TEST_submission_time=submitted['time'],TEST_start_time=start['time'],
        numerical_outputs_and_original_metadata_not_modified=True,time=stamp()))
    return ref(destination)

def final_test_provenance_aggregate():
    experiments=[f'S{i}' for i in range(226,244)]
    for cp in sorted((ROOT/'resources/conditional_models').glob('*_ACTIVATED.json')):
        extra=read(cp)['experiment']
        if extra not in experiments:experiments.append(extra)
    dest=ROOT/'acceptance/TEST_SELECTION_METADATA_AUDIT_V1.json'
    if dest.exists():return None
    rows=[]
    for exp in experiments:
        full=ROOT/'acceptance'/f'{exp}_FULL_V1.json'
        if not full.exists():return None
        selected=read(ROOT/'selection'/exp/'BEST_TUNE.json')['best']['segment']
        pp=ROOT/'acceptance/test_selection_provenance'/f'{exp}_s{selected:02d}_V1.json'
        accepted=ROOT/'acceptance/independent_populations'/f'{exp}_s{selected:02d}_TEST_V1.json'
        if not pp.exists() or not accepted.exists():return None
        rows.append(dict(experiment=exp,proof=ref(pp),independent_TEST_array_CSV_acceptance=ref(accepted),full_model_acceptance=ref(full)))
    save(dest,dict(status='PASS_ALL_ACTIVATED_MODELS_TUNE_SELECTION_AND_TEST_METADATA_ERRATUM',count=len(rows),rows=rows,
        no_numerical_output_or_original_record_changes=True,no_new_blind_test_claim=True,time=stamp()))
    return dict(kind='TEST_SELECTION_PROVENANCE_ALL_ACCEPTED',models=len(rows))


def scan():
    import numpy as np,pandas as pd
    from vp_segment_audit_v1 import main as segment_audit
    events=[]
    for p in sorted((ROOT/'runs').glob('S*/formal/segment*/COMPLETE.json')):
        exp=p.parents[2].name;s=int(p.parent.name[-2:])
        target=ROOT/'acceptance/segments'/f'{exp}_s{s:02d}_V1.json'
        if not target.exists():
            segment_audit(exp,s);events.append(dict(kind='SEGMENT_ACCEPTED',experiment=exp,segment=s))
    meta=None
    for p in sorted((ROOT/'evaluation').glob('S*/segment*/*/COMPLETE.json')):
        exp=p.parents[2].name;pop=p.parent.name;s=int(p.parents[1].name[-2:])
        target=ROOT/'acceptance/independent_populations'/f'{exp}_s{s:02d}_{pop}_V1.json'
        if target.exists():continue
        d=read(p);count={'TRAIN':85813,'TUNE':17475,'TEST':12146}[pop]
        assert d['status']=='PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION'
        assert d['scenes']==count and d['exact_actual_policy_joint_EC']
        provenance=test_selection_provenance(exp,s,p) if pop=='TEST' else None
        if pop!='TEST':assert d['test_not_for_training_selection'] is True
        if meta is None:meta=read(NV/'resources/DATA.json')
        ids=np.array(sorted(meta['indices'][pop]));values=np.load(d['result']['path'])
        assert values.shape==(count,5) and np.isfinite(values).all() and sha(d['result']['path'])==d['result']['sha256']
        assert abs(float(values.mean())-d['ePDMS'])<1e-10
        assert np.max(abs(values.mean(0)-np.asarray(d['per_noise'])))<1e-10
        assert sha(d['source_model']['path'])==d['source_model']['sha256']
        for noise,csv in enumerate(d['CSVs']):
            assert sha(csv['path'])==csv['sha256']
            frame=pd.read_csv(csv['path'],float_precision='round_trip').sort_values('index')
            assert len(frame)==count and frame['index'].is_unique and np.array_equal(frame['index'],ids)
            assert np.max(abs(frame['score'].to_numpy()*100-values[:,noise]))<1e-10
            assert np.isfinite(frame['score']).all() and frame['score'].between(0,1).all()
        save(target,dict(status='PASS_INDEPENDENT_FULL_POPULATION_ARRAY_CSV_IDENTITY',experiment=exp,population=pop,segment=s,
             scenes=count,noises=5,ePDMS=d['ePDMS'],source=ref(p),actual_policy_joint_EC=True,TUNE_only_for_selection=True,selection_provenance=provenance,time=stamp()))
        events.append(dict(kind='FULL_POPULATION_ACCEPTED',experiment=exp,segment=s,population=pop,ePDMS=d['ePDMS']))
    aggregate=final_test_provenance_aggregate()
    if aggregate:events.append(aggregate)
    return events

def main(a):
    while True:
        events=scan()
        save(ROOT/'resources/independent_observer_v2/LIVE.json',dict(status='ACTIVE_INDEPENDENT_SEGMENT_AND_POPULATION_ACCEPTANCE',time=stamp(),pid=os.getpid(),events=events),replace=True)
        for event in events:print(json.dumps(event,ensure_ascii=False),flush=True)
        if a.once or (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
        time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');main(p.parse_args())
