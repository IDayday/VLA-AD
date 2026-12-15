"""Publish the final acceptance only after category counts, training inputs and visual QA agree."""

import argparse
from collections import Counter
import json
from pathlib import Path

from geometry import save_json, session
from package_edge import SLOTS
from source_spacing import audit_spacing, audit_training_exposures


TASK=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def check_source_index(manifest):
    missing={row['scene_token']:(row['log'],row['t0_us'],row['source_origin'],row['map']) for row in manifest}
    for index in sorted((TASK/'inputs').glob('source-windows*.jsonl')):
        with index.open() as stream:
            for line in stream:
                row=json.loads(line)
                key=row['token']
                if key not in missing:
                    continue
                if missing[key]!=(row['log'],row['t0_us'],row['origin'],row['map']):
                    raise ValueError(f'Training source metadata disagrees with {index}: {key}')
                del missing[key]
                if not missing:
                    return
    if missing:
        raise ValueError(f'{len(missing)} training decisions are absent from the approved source indexes')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('index',type=Path)
    parser.add_argument('loader_receipt',type=Path)
    parser.add_argument('visual_receipt',type=Path)
    parser.add_argument('edge_receipt',type=Path)
    args=parser.parse_args()
    ranking=read(TASK/'inputs/navsafe-ranking-7000.json')
    required={row['category']:row['planned_samples'] for row in ranking['ranking'] if row['planned_samples']}
    source=read(TASK/'records/source-inventory.json')
    forbidden=set().union(*map(set,source['forbidden_sessions'].values()))
    manifest=read(args.index/'manifest.json')
    index=read(args.index/'TRAIN.json')
    if index!=[r['row'] for r in manifest]:
        raise ValueError('Training rows differ from the audited corpus')
    if (Counter(row['category'] for row in manifest)!=required or
            len({row['sample_id'] for row in manifest})!=len(manifest) or
            len({row['scene_token'] for row in manifest})!=len(manifest)):
        raise ValueError('Expected 300 unique decisions per lower-ranked class and 125 per remaining class')
    check_source_index(manifest)
    by_id={row['sample_id']:row for row in manifest}
    rejection_ledger=TASK/'records/rejected-source-tokens.txt'
    if rejection_ledger.is_file():
        rejected=set(rejection_ledger.read_text().split())
        if rejected.intersection(row['scene_token'] for row in manifest):
            raise ValueError('A visually rejected source decision remains in the training index')
    for row in manifest:
        log_session=session(row['log'])
        if (log_session in forbidden or row['label_count']!=64 or row['history_input_count']!=22 or
                row['source_origin'] not in {'navsim_train','nuplan_train_raw'} or
                not any(view['model_generated'] and view['audit'] for view in row['views'].values())):
            raise ValueError(f'Leaked scene or incomplete training contract: {row["sample_id"]}')
        streams=(Path(row['video_dir'])/(name+'.mp4') for name,_,_ in SLOTS)
        if not all(path.is_file() and path.stat().st_size>0 for path in streams):
            raise ValueError(f'Missing a full camera stream: {row["sample_id"]}')
    exceptions=audit_spacing((session(row['log']),row['category'],row['t0_us'],row['sample_id'],
                              row.get('allocation_spacing_us')) for row in manifest)
    bounds={}
    for key in {key for pair in exceptions for key in pair['sample_ids']}:
        captures=[t for view in by_id[key]['views'].values() for t in view['actual_us']]
        bounds[key]=min(captures),max(captures)
    exceptions=audit_training_exposures(exceptions,bounds)
    loader=read(args.loader_receipt)
    if loader['status']!='PASS' or set(loader['ids'])!=set(by_id) or loader['checkpoint']!=ranking['checkpoint']:
        raise ValueError('Some published episodes did not pass the exact nCoC loader validation')
    visual=read(args.visual_receipt)
    audited=Counter()
    reviewed=set()
    for example in visual:
        key=example['sample_id']
        montage=TASK/Path(example['montage'])
        if key not in by_id or key in reviewed or example['status']!='PASS' or not montage.is_file():
            raise ValueError(f'Unresolved visual review: {key}')
        reviewed.add(key)
        audited[by_id[key]['category']]+=1
    if any(audited[code]<1 for code in required):
        raise ValueError('Expected a resolved visual spot check in each class')
    edge=read(args.edge_receipt)
    if (edge['status']!='PASS' or edge['checkpoint']!=ranking['checkpoint'] or
            any(example['sample_id'] not in by_id or
                example['token']!=by_id[example['sample_id']]['scene_token'] for example in edge['examples']) or
            {by_id[example['sample_id']]['category'] for example in edge['examples']}!=required.keys()):
        raise ValueError('Missing actual checkpoint forward/backprop evidence')
    spacing_path=TASK/'records/final-source-spacing.json'
    save_json(spacing_path,exceptions)
    save_json(TASK/'records/final-acceptance.json',dict(status='PASS',samples=len(manifest),by_category=required,
        index=str(args.index.resolve()),loader_receipt=str(args.loader_receipt.resolve()),
        edge_receipt=str(args.edge_receipt.resolve()),visual_review_by_category=audited,
        visual_review_path=str(args.visual_receipt.resolve()),checkpoint=ranking['checkpoint'],
        pairs_under_4s=len(exceptions),source_spacing_path=str(spacing_path)))
    print(f'PASS {len(manifest)} usable nCoC episodes',flush=True)


if __name__=='__main__':
    main()
