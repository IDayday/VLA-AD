"""Inventory a verified TRAIN asset part and extract overlap with the bounded scenario pool."""
import argparse
import json
import shutil
import tarfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--part',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--index',type=Path,default=None)
    parser.add_argument('--all-scenes',action='store_true',help='Extract every actual scene in this verified TRAIN part')
    args=parser.parse_args()
    assert 1<=args.part<=129
    archive=ROOT/f'data/worldengine/downloads/data__sim_engine__assets__navtrain__assets__part{args.part:03d}.tar.gz'
    receipt=json.loads(archive.with_name(archive.name+'.download.json').read_text())
    assert receipt['state']=='complete' and receipt['actual_sha256']==receipt['sha256']
    assert not (args.all_scenes and args.index is not None)
    if args.all_scenes:
        wanted=None
    elif args.index is None:
        wanted=set(json.loads((ROOT/'data/worldengine/scenarios/index.json').read_text()))
    else:
        wanted={row['scene_id'] for row in json.loads(args.index.read_text())}
    output=args.output
    output.mkdir(exist_ok=False)
    start=time.monotonic()
    seen,extracted,files=set(),set(),[]
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            parts=Path(member.name).parts
            if len(parts)<3 or parts[:2]!=('navtrain','assets'):
                continue
            scene=parts[2]
            if scene not in seen:
                seen.add(scene)
                if len(seen)%20==0:
                    print(json.dumps({'asset_scenes':len(seen),'matched':len(extracted)}),flush=True)
            if (wanted is not None and scene not in wanted) or not member.isfile():
                continue
            path=output.joinpath(*parts[2:])
            assert output in path.resolve().parents
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('wb') as dst:
                shutil.copyfileobj(tar.extractfile(member),dst,16*1024*1024)
            assert path.stat().st_size==member.size
            files.append({'path':str(path),'size':member.size})
            extracted.add(scene)
    report={'status':'complete','source_kind':f'WorldEngine_TRAIN_part{args.part:03d}',
            'source_sha256':receipt['sha256'],'asset_scene_ids':sorted(seen),
            'matching_scenario_ids':sorted(extracted),'files':files,
            'extracted_bytes':sum(f['size'] for f in files),'gpu_hours':0,
            'wall_seconds':time.monotonic()-start,'test_data_used':False}
    args.report.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['asset_scene_ids','files']}),flush=True)

if __name__=='__main__':
    main()
