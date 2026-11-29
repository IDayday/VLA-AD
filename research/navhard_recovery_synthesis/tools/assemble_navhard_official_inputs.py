"""Validate complete outputs and build local-only official v2 scorer inputs."""
import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repos/navsim'))
sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
from navsim.common.dataclasses import Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

def main():
    p=argparse.ArgumentParser();p.add_argument('--observations',type=Path,required=True);p.add_argument('--predictions',type=Path,nargs='+',required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-variant',default='public ChainFlow with UNKNOWN navigation prompt compatibility fix',choices=['public ChainFlow with UNKNOWN navigation prompt compatibility fix','DriveVLA-M0 Base with native trajectory output compatibility adapter']);a=p.parse_args()
    source=json.loads(a.observations.read_text());assert source['status']=='passed'
    expected={(x['stage'],x['token']) for x in source['records']};assert len(expected)==5912
    assert sum(stage=='stage_one' for stage,_ in expected)==450
    selected={};duplicate=[]
    for path in a.predictions:
        d=json.loads(path.read_text());assert d['status']=='passed' and d['uses_test_for_training'] is False
        assert d.get('optimizer_updates')==0
        assert d.get('model_variant')==a.model_variant
        if a.model_variant.startswith('DriveVLA-M0'):
            assert d.get('source_commit')=='7fabe160fc9bb41f9278845b36d457bf871f697a'
            assert d.get('checkpoint_sha256')=='7f7ce61b9492936d9af15c7bb68dc57d53c6629fccd23ac5ae530058286a807d'
        prediction_source=Path(d['source']).resolve()
        if prediction_source != a.observations.resolve():
            subset=json.loads(prediction_source.read_text())
            assert subset.get('parent_source')==str(a.observations.resolve())
            assert subset.get('parent_source_sha256')==hashlib.sha256(a.observations.read_bytes()).hexdigest()
        for item in d['records']:
            key=(item['stage'],item['token'])
            with np.load(item['path']) as z:poses=z['trajectory']
            assert poses.shape==(8,3) and np.isfinite(poses).all()
            if key in selected:
                assert np.array_equal(selected[key].poses,poses), f'conflicting duplicate {key}'
                duplicate.append(key);continue
            selected[key]=Trajectory(poses=poses,trajectory_sampling=TrajectorySampling(num_poses=8,interval_length=0.5))
    assert set(selected)==expected, f'missing={len(expected-set(selected))} extra={len(set(selected)-expected)}'
    summary=json.loads((a.cache/'summary.json').read_text());assert summary['status']=='passed' and summary['count']==5912
    cache_records=[json.loads(x) for x in (a.cache/'records.jsonl').read_text().splitlines()]
    assert len(cache_records)==5912 and all(x['status']=='passed' for x in cache_records)
    assert {(x['stage'],x['token']) for x in cache_records}==expected
    assert all(Path(x['path']).is_file() for x in cache_records)
    metadata=a.cache/'metadata';metadata.mkdir(exist_ok=True)
    target=metadata/'navhard_complete.csv'
    if target.exists():
        with target.open(newline='') as f:
            existing=list(csv.reader(f))
        assert existing==[['file_name']]+[[x['path']] for x in cache_records]
    else:
        with target.open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['file_name']);w.writerows([[x['path']] for x in cache_records])
    a.output.mkdir(parents=True,exist_ok=False)
    submission={'team_name':'local_research','authors':'local_research','email':'not-submitted',
      'institution':'local_research','country / region':'not-submitted',
      'first_stage_predictions':[{t:v for (s,t),v in selected.items() if s=='stage_one'}],
      'second_stage_predictions':[{t:v for (s,t),v in selected.items() if s=='stage_two'}]}
    with (a.output/'predictions.pkl').open('xb') as f:pickle.dump(submission,f)
    receipt={'status':'passed','stage_one':450,'stage_two':5462,'duplicates_ignored':len(duplicate),
      'cache_metadata':str(target.resolve()),'submission':str((a.output/'predictions.pkl').resolve()),
      'model_variant':a.model_variant,'scope':'local scorer input only; no leaderboard submission','uses_test_for_training':False}
    (a.output/'summary.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
