"""Inspect real sixteen-rank courses, not just successful queue exits."""
from pathlib import Path
import argparse,json,datetime
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def main(a):
    cfg=read(a.config);kind='runs' if a.part=='A3' else 'scorers';run=Path(cfg['workflow_root'])/kind/cfg['name']/'real16'
    done=read(run/'COMPLETE.json');assert done['engineering_only'];rows=[]
    for e in range(1,5):
        d=read(run/f'epoch{e}/COMPLETE.json')
        if a.part=='A3':
            ranks=[read(run/f'epoch{e}/rank{j:02d}_FINAL.json') for j in range(16)]
            assert len({r['weights_sha256'] for r in ranks})==1
            assert d['calls']==3 and d['exposed']==64
        else:assert d['distributed_world']==16 and d['all_rank_weights_equal'] and d['exposed']==64
        rows.append(dict(epoch=e,exposed=d['exposed'],rank_weights_equal=True))
    p=ROOT/'acceptance'/f'c{[2026111601,2026111602,2026111603].index(cfg["construction_seed"])+1}'/(a.part+'_REAL16_V1.json');p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(dict(status='PASS_RANDOM_GROUP_FREE_OWN_LABELS_ACTUAL16_TRAINING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),part=a.part,config=a.config,rows=rows),f,indent=2);f.write('\n')
    print('B16_RANDOM_GROUP_FREE_ACTUAL16_TRAINING_ACCEPTED',a.part,cfg['construction_seed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--part',choices=['A3','F'],required=True);main(p.parse_args())
