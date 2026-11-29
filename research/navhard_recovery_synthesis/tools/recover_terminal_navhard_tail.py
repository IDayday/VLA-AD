"""Recover only validated predictions left by one quiescent timed-out shard."""
import argparse
import hashlib
import json
import zipfile
import zlib
from pathlib import Path
import numpy as np
from wait_recover_score_chainflow import terminal_quiescent

VARIANT='public ChainFlow with UNKNOWN navigation prompt compatibility fix'


def main():
    parser=argparse.ArgumentParser()
    for name in ('partial','job-status','source-pins','exclude-summary','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    job=json.loads(args.job_status.read_text())
    assert job['state']=='failed' and job.get('alive') is False and job.get('returncode')==124
    assert terminal_quiescent(job['pid'],args.partial.parent.resolve()), 'shard still running'
    for name,digest in json.loads(args.source_pins.read_text()).items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, f'changed code pin: {name}'
    partial=json.loads(args.partial.read_text());source_path=Path(partial['source']).resolve()
    source=json.loads(source_path.read_text());prior=json.loads(args.exclude_summary.read_text())
    assert source['schema']=='navhard_observation_only_v1' and source['status']=='passed'
    for report in (partial,prior):
        assert report['source']==str(source_path) and report['model_variant']==VARIANT
        assert report['uses_test_for_training'] is False and report['optimizer_updates']==0
    assert partial['status']=='running' and not partial['errors'] and prior['status']=='passed'
    assert partial['shard_index']==1 and partial['shard_count']==2
    prior_keys={(r['stage'],r['token']) for r in prior['records']}
    assert len(prior_keys)==len(prior['records'])
    all_keys={(r['stage'],r['token']) for r in source['records']}
    assert len(all_keys)==len(source['records']) and prior_keys<=all_keys
    eligible={(r['stage'],r['token']):r for r in source['records'][1::2] if (r['stage'],r['token']) not in prior_keys}
    assert len(eligible)==partial['expected_records']
    directory=args.partial.parent.resolve()
    expected_paths={key:directory/(key[0]+'_'+key[1]+'.npz') for key in eligible}
    assert len(set(expected_paths.values()))==len(expected_paths)
    assert set(directory.glob('*.npz'))<=set(expected_paths.values()),'unexpected shard output'
    def valid(path):
        with np.load(path,allow_pickle=False) as data:
            traj=data['trajectory']
            assert traj.shape==(8,3) and np.isfinite(traj).all()
    seen=set();records=[]
    for item in partial['records']:
        key=(item['stage'],item['token'])
        assert key in eligible and key not in seen and Path(item['path']).resolve()==expected_paths[key]
        valid(expected_paths[key]);seen.add(key);records.append(item)
    recovered=0;corrupt=[]
    for key,row in eligible.items():
        path=expected_paths[key]
        if key in seen or not path.exists():continue
        try:valid(path)
        except (ValueError,KeyError,AssertionError,EOFError,OSError,zipfile.BadZipFile,zlib.error) as error:
            corrupt.append({'path':str(path),'error':repr(error)});continue
        records.append({'stage':key[0],'token':key[1],'path':str(path),
                        'unknown_command':bool(row['ego_statuses'][-1]['driving_command'][3])})
        seen.add(key);recovered+=1
    assert seen
    result=dict(partial)
    result.update(status='passed',scope='validated durable terminal subset; not a complete shard',
                  records=records,original_expected_records=partial['expected_records'],expected_records=len(seen),
                  original_job_state=job['state'],original_returncode=job['returncode'],
                  unlisted_valid_records=recovered,corrupt_files=corrupt,
                  partial_source=str(args.partial.resolve()),job_status=str(args.job_status.resolve()),
                  source_pins=str(args.source_pins.resolve()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({'status':'passed','validated_records':len(seen),'unlisted_valid_records':recovered,'corrupt_files':len(corrupt)}))


if __name__=='__main__':main()
