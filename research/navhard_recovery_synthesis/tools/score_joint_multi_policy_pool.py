"""Interleave already-qualified policy comparisons through the same CPU scorer."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import concurrent.futures
import json
from pathlib import Path

from score_joint_policy_pool import one


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluation-root',type=Path,required=True)
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8,choices=[4,8])
    args=parser.parse_args()
    cohort=json.loads(args.cohort.read_text())
    inputs=json.loads((args.evaluation_root/'policy_inputs.json').read_text())
    assert inputs['test_data_used'] is False
    observations={row['observation'] for row in inputs['rows']}
    heldout={row['entry']['observation'] for row in cohort['qualified_evaluation_pool']}
    assert len(observations)==33 and len(heldout)==15 and heldout<=observations
    policy_rows={};provenance={}
    arms=['real_only','random_synthesis','model_selected_synthesis']
    for arm in arms:
        path=args.evaluation_root/arm/'predictions/summary.json'
        report=json.loads(path.read_text())
        assert report['status']=='passed' and report['test_data_used'] is False
        assert report['policy_total_training_updates']==50 and report['trained_policy_checkpoint']
        records={}
        for row in report['records']:
            prediction=json.loads(Path(row['prediction_summary']).read_text())
            obs=prediction['source_observation']
            assert obs not in records and obs in observations
            assert prediction['policy_total_training_updates']==50 and prediction['optimizer_updates']==0
            records[obs]=dict(row,observation=obs,
                             output=str(args.output/arm/row['key']))
        assert records.keys()==observations
        policy_rows[arm]=records;provenance[arm]=str(path.resolve())
    args.output.mkdir(parents=True,exist_ok=False)
    # Holdout cases first, with all policies interleaved for each identical input.
    order=sorted(observations,key=lambda p:(p not in heldout,p))
    tasks=[(arm,policy_rows[arm][obs]) for obs in order for arm in arms]
    result={'status':'running','test_data_used':False,'GPU_hours':0,'training_accepted':False,
            'source_predictions':provenance,'expected_case_count':len(tasks),
            'heldout_state_count':15,'workers':args.workers,'records':[]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(one,task):(arm,task) for arm,task in tasks}
        for future in concurrent.futures.as_completed(pending):
            arm,task=pending[future];record=future.result()
            record['arm']=arm
            record['analysis_partition']='optimization_holdout' if task['observation'] in heldout else 'TRAIN_diagnostic'
            result['records'].append(record)
            (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({k:record.get(k) for k in ['arm','key','status','feasible_candidate_count','raw_protocol_category','analysis_partition']}),flush=True)
    result['status']='completed_candidate_physics' if all(row['status']=='completed_candidate_physics' for row in result['records']) else 'completed_with_failures'
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
