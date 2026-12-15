"""Use all target devices and compare overlapping DSW and DLC multi-view encodings."""
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
from vlm_extract import json_bytes,digest
from vlm_loader import VLMFeatureStore
from pack_labels import atomic_json
ROOT=Path(__file__).resolve().parents[1]

def main():
    split='NAVHARD'; source=ROOT/'cache/vlm-manifests';views=ROOT/'cache/multiview-manifests'
    original=json.loads((source/f'{split}.json').read_text());images=json.loads((views/f'{split}.json').read_text())
    # Include the DSW fixture, then fill with distinct logs to exercise all 32 lanes.
    selected=[0,1];seen={original['rows'][i]['log_name'] for i in selected}
    for i,row in enumerate(original['rows']):
        if row['log_name'] not in seen:
            selected.append(i);seen.add(row['log_name'])
        if len(selected)>=64:break
    if len(seen)<32:raise ValueError('Too few logs for full device exercise')
    gate=ROOT/'runs/multi-gate';(gate/'source').mkdir(parents=True,exist_ok=True);(gate/'views').mkdir(exist_ok=True)
    original['rows']=[original['rows'][i] for i in selected];raw=json_bytes(original)
    (gate/'source'/f'{split}.json').write_bytes(raw)
    images['images']=[images['images'][i] for i in selected];images['reference_manifest_sha256']=digest(raw)
    (gate/'views'/f'{split}.json').write_bytes(json_bytes(images))
    out=gate/split;out.mkdir(exist_ok=True)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devices))==16
    env={**os.environ,'PYTHONPATH':str(ROOT/'cache/vlm-deps')+':'+os.environ.get('PYTHONPATH','')}
    args=['--output',str(out),'--split',split,'--manifests',str(gate/'source'),'--views',str(gate/'views')]
    script=[sys.executable,'-B','-u',str(ROOT/'src/multiview_extract.py')];jobs=[]
    for rank in range(32):
        local={**env,'CUDA_VISIBLE_DEVICES':devices[rank%16]};log=(gate/f'rank-{rank}.log').open('a')
        job=subprocess.Popen([*script,'extract',*args,'--rank',str(rank),'--world','32','--chunk-size','4'],env=local,stdout=log,stderr=subprocess.STDOUT);jobs.append((job,log))
    errors=[]
    for i,(job,log) in enumerate(jobs):
        if job.wait():errors.append(i)
        log.close()
    if errors:raise RuntimeError(f'Failed multi-view gate ranks {errors}')
    subprocess.run([*script,'verify',*args],env=env,check=True)
    store=VLMFeatureStore(out);prevdir=next(p.parent for p in (ROOT/'cache/multiview-fixture').rglob('INDEX.json') if p.parent.name==split)
    dsw=VLMFeatureStore(prevdir,allow_partial=True);checks=[]
    for key in dsw.tokens:
        first=dsw[key];second=store[key];a=first['prefix'].astype(np.float32);b=second['prefix'].astype(np.float32)
        error=float(np.linalg.norm(a-b)/np.linalg.norm(a));assert np.array_equal(first['aux'],second['aux']) and error<.015
        checks.append({'token':key,'relative_l2':error,'max_abs':float(np.abs(a-b).max())})
    atomic_json(gate/'PASS.json',{'status':'PASS','tokens':len(store),'ranks':32,'comparisons':checks})
if __name__=='__main__':main()
