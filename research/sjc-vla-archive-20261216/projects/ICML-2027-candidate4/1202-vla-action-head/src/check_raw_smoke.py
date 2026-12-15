"""Validate the raw VLM output across fresh DSW and DLC executions."""
from pathlib import Path
import json
import numpy as np


def read_rows(root):
    rows={}
    for split in ('TRAIN','TUNE'):
        path=root/split
        for mark in path.glob('chunk*/complete.json'):
            folder=mark.parent
            docs={k:np.load(folder/(k+'.npy'),allow_pickle=False) for k in ('token','z','mask','aux','gt')}
            for i,t in enumerate(docs['token']):
                key=(split,t.decode() if isinstance(t,bytes) else str(t))
                if key in rows:raise ValueError('Duplicate token')
                z=docs['z'][i].astype(np.uint32)<<16
                rows[key]=(z.view(np.float32),docs['mask'][i],docs['aux'][i],docs['gt'][i])
    return rows


def main():
    ra=read_rows(Path('runtime/raw_vlm_causal_smoke'));rb=read_rows(Path('runtime/raw_vlm_dlc_smoke16'))
    if len(rb)!=128:raise ValueError('Incomplete sixteen-card raw VLM cohort')
    common=ra.keys() & rb.keys();diff=[]
    if len(common)<4:raise ValueError(f'Expected four independent cross-hardware scenes, got {len(common)}')
    for key in sorted(common):
        a,m,e,g=ra[key];b,mb,eb,gb=rb[key]
        if a.shape!=(64,1536) or not all(np.array_equal(x,y) for x,y in [(m,mb),(e,eb),(g,gb)]):raise ValueError('Input or side information mismatch')
        err=(a-b)[m];diff.append(dict(split=key[0],token=key[1],max_abs=float(np.abs(err).max()),rms=float(np.sqrt((err**2).mean())),reference_rms=float(np.sqrt((a[m]**2).mean()))))
    out=dict(dlc_scenes=len(rb),shared_scenes=len(common),comparisons=diff,pass_gate=all(row['rms']<.02 for row in diff))
    Path('records/raw-gpu16-parity.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
    if not out['pass_gate']:raise SystemExit('Investigate raw VLM numerical parity')

if __name__=='__main__':main()
