"""Translate the offline control parameters into concrete before/after kinematics for review."""
from pathlib import Path
from collections import Counter
import numpy as np
from state import DATA,SEEDS,read,write
from controls import adjust
def snapshots(plan):
    a=np.vstack((np.zeros((1,3)),plan));d=np.diff(a[:,:2],axis=0)
    return {'at_seconds_1_2_3_4':{'speed_mps':np.round(np.linalg.norm(d,axis=1)[1::2]*2,2).tolist(),
                                  'heading_deg':np.round(np.degrees(a[2::2,2]),1).tolist(),'xy_m':np.round(a[2::2,:2],2).tolist()}}
def export():
    roster=read(DATA/'roster.json');eligible=read(DATA/'accepted-pairs.json');out={str(i):[] for i in range(1,9)}
    for path in (DATA/'control-tests').glob('*.json'):
        c=read(path);t=c['token'];r=c['repair']
        if not r or not c.get('curvature_bounded') or t in eligible:continue
        dest=DATA/'control-language-targets'/f'{t}.json'
        if not dest.exists():
            p=Path(c['parent']);data=read(p/'inference.json')['runs']; before={};after={}
            for k,d in data.items():
                raw=np.array(d['submitted_trajectory']);before[k]=snapshots(raw)
                after[k]=snapshots(adjust(raw,r['steering_offset_deg'],r['steering_window'],r['speed_fraction'],r['speed_onset']))
            write(dest,dict(token=t,parent=str(p),parent_text=c['parent_text'],tested_common_control=r,prior=before,desired=after))
        out[str(roster[t]['group'])].append({'token':t,'xy_change_m':r['average_xy_m'],'control':('steering' if r['steering_offset_deg'] else 'speed'),'window':r['steering_window'] if r['steering_offset_deg'] else r['speed_onset'],'parent':c['parent']})
    for g,rows in out.items():
        rows.sort(key=lambda r:r['xy_change_m'])
        write(DATA/'control-priority'/f'{g}.json',rows)
    print({g:len(rows) for g,rows in out.items()})
if __name__=='__main__':export()
