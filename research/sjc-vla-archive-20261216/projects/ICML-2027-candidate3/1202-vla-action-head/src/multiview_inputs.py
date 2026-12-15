"""Bind three synchronized camera paths to the frozen NAVSIM identities."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

from vlm_extract import SOURCES, SPLITS, checked_document, digest, raw_log, read_json

TASK=Path(__file__).resolve().parents[1]
VIEWS=('CAM_L0','CAM_F0','CAM_R0')
ROWS=TASK/'cache/vlm-manifests'
OUTPUT=TASK/'cache/multiview-manifests'


def camera_paths(row,hard):
    if row['split']!='NAVHARD':
        index=row['frame_index']
        frame=raw_log(row['raw_path'])[index]
        root=Path(row['sensor_root'])
    else:
        original=hard[row['token']]
        front=Path(row['image'])
        root=front.parents[2]
        if original['synthetic']:
            log=raw_log(original['source_metadata'])
            matches=[i for i,frame in enumerate(log) if frame['token']==row['token']]
            if len(matches)!=1:
                raise ValueError('Synthetic metadata lacks a unique current frame')
            index,=matches
            if index<3 or [r['token'] for r in log[index-3:index+1]]!=row['history_frame_tokens']:
                raise ValueError('Synthetic left and right must share the front current frame and causal history')
            frame=log[index]
        else:
            index=original['frame_index']
            frame=raw_log(original['raw_path'])[index]
    if index<3 or frame['token']!=row['token']:
        raise ValueError(f'Wrong current frame for {row["token"]}')
    images=[str(root/frame['cams'][view]['data_path']) for view in VIEWS]
    if (row['split']=='NAVHARD' and Path(images[1])!=Path(row['image'])) or len(set(images))!=3:
        raise ValueError('Multi-view cameras do not contain the same unique original front frame')
    return images


def inspect(row,hard):
    try:
        paths=camera_paths(row,hard)
        for view,path in zip(VIEWS,paths,strict=True):
            if os.stat(path).st_size<=0:
                raise FileNotFoundError(path)
        return paths,None
    except (OSError,KeyError,ValueError) as error:
        return None,f'{type(error).__name__}: {error}'


def prepare(output,splits,jobs):
    all_cases=read_json(SOURCES['hard'])
    hard={r['token']:r for r in all_cases['cases']}
    output.mkdir(parents=True,exist_ok=True)
    summary={}
    for split in splits:
        raw=(ROWS/f'{split}.json').read_bytes()
        rows=read_json(ROWS/f'{split}.json')['rows']
        # The original row order is preserved even while independent camera
        # path checks are distributed across CPU threads.
        failures={}
        images=[None]*len(rows)
        by_file=defaultdict(list)
        for i,row in enumerate(rows):
            if split=='NAVHARD':
                source=hard[row['token']]
                file=source['source_metadata'] if source['synthetic'] else source['raw_path']
            else:
                file=row['raw_path']
            by_file[file].append(i)

        def inspect_file(indices):
            return [(i,*inspect(rows[i],hard)) for i in indices]

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for outcomes in pool.map(inspect_file,by_file.values()):
                for i,paths,error in outcomes:
                    images[i]=paths
                    if error is not None:
                        failures[rows[i]['token']]=error
        groups=Counter('synthetic' if row.get('synthetic') else 'original' for row in rows)
        found=Counter('synthetic' if row.get('synthetic') else 'original' for row in rows if row['token'] not in failures)
        note={'rows':len(rows),'complete':len(rows)-len(failures),'views':list(VIEWS),
              'reference_manifest_sha256':digest(raw),'split':split,'missing':failures,
              'population_by_source':dict(groups),'complete_by_source':dict(found)}
        if not failures:
            note['views_sha256']=checked_document(output/f'{split}.json',
                 {'images':images,'reference_manifest_sha256':digest(raw),'split':split,'views':list(VIEWS)})
        checked_document(output/f'{split}-coverage.json',note)
        summary[split]=note
        print(f'{split} complete camera triplets {note["complete"]}/{len(rows)}',flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=SPLITS)
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    result=prepare(a.output,a.splits,a.jobs)
    if any(r['missing'] for r in result.values()):
        raise SystemExit(2)
