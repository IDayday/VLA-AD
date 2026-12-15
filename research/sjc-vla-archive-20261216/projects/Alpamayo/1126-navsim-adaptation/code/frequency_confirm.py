"""Confirm the 1.5 cadence effect on additional TUNE logs with identical current pixels."""
import json
from collections import defaultdict
from pathlib import Path
import pickle
from frequency_data import match
from cohorts import TASK,make

work=TASK/'work'
root=work/'frequency'
prior={c['log_name'] for c in json.loads((root/'dev.json').read_text())}
folders={}
for src in [Path('/mnt/data/nuplan'),Path('/mnt/data/nuplan-full/unzip')]:
    for d in src.glob('*train_camera_*'):
        if d.is_dir():folders.update((p.name,p) for p in d.iterdir() if p.is_dir())
logs=defaultdict(list)
for c in make('TUNE',10000):
    if c['log_name'] not in prior and c['log_name'] in folders:
        logs[c['log_name']].append(c)
rows=[]
reasons={}
for log,cases in logs.items():
    matched=[]
    try:
        for c in cases:
            row=match(c,folders[log])
            if not row:break
            raw=pickle.loads(Path(c['raw_path']).read_bytes())[c['frame_index']]
            if any(Path(row['dense'][camera]['0'][1]).name!=Path(raw['cams'][camera]['data_path']).name
                   for camera in ['CAM_F0','CAM_L0','CAM_R0']):break
            matched.append(row)
    except FileNotFoundError:
        pass
    if len(matched)==len(cases):
        rows.extend(matched)
    else:
        reasons[log]='incomplete raw coverage or current front exposure differs'
    if sum(c['endpoint'] for c in rows)>=96:break
assert not prior.intersection(c['log_name'] for c in rows)
assert len(rows)>=16
(root/'confirm.json').write_text(json.dumps(rows,indent=1))
(root/'confirm-exclusions.json').write_text(json.dumps(reasons))
print('independent logs',sum(c['endpoint'] for c in rows),'all inputs',len(rows))
