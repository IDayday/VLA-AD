"""Score only paired exported development commands through the official evaluators."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from backbone_data import DEV,ROOT
from pack_labels import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def main(args):
    policies=read(args.predictions)['policies']
    names=[row['name'] for row in policies]
    arms=('front','multi') if args.design=='a' else ('front','multi','qwen')
    grouped={arm:{name.split('--',1)[1] for name in names if name.startswith(arm+'--')} for arm in arms}
    if len(set(names))!=len(names) or any(rows!=grouped['front'] for rows in grouped.values()):
        raise ValueError('Each development candidate must have a paired counterpart')
    subprocess.run([sys.executable,'-B','-u',str(ROOT/'src/eval_run.py'),'--split','TUNE',
                    '--panel',str(DEV),'--predictions',str(args.predictions),'--out',str(args.out),
                    '--shards','2','--workers',str(args.workers)],check=True)
    details={}
    for version in ('v1.1','v2.2'):
        value=read(args.out/version/'summary.json')
        scores=value['policies']
        if value['tokens']!=1577 or set(scores)!=set(names):
            raise ValueError(f'Incomplete official scores {version}')
        details[version]={}
        for condition in sorted(grouped['front']):
            levels={arm:scores[f'{arm}--{condition}']['score'] for arm in arms}
            details[version][condition]={'score':levels,'difference_from_front':{
                arm:levels[arm]-levels['front'] for arm in arms[1:]}}
    atomic_json(args.out/'paired.json',{'status':'PASS','design':args.design,'development_rows':1577,
                                      'policies':len(names),'paired':details})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design',choices=('a','b'),required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=32)
    main(p.parse_args())
