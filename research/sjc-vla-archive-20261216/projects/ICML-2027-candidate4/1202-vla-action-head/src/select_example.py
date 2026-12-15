"""Select a TRAIN example by a fixed median criterion before inspecting any images."""
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from features_data import NAVSIM_INDEX


def main():
    root=Path('manifests/score-clean-4096-512');clean=np.load(root/'TRAIN.npz');bank=np.load(root/'BANK.npz')['poses'];results=Path('results/clean-labels');meta=json.loads((results/'complete.json').read_text());q=np.stack([np.load(results/f'{p}-TRAIN.npy',mmap_mode='r')[...,meta['cohorts'][p+'-TRAIN']['metric_names'].index(name)] for p,name in [('v1','score'),('v2','score_no_ec')]],-1)
    records=[];ids=clean['candidate_ids'];aux=clean['aux'];pairids=clean['pair_id'];X,Y=np.triu_indices(ids.shape[1],1)
    for pair in np.unique(pairids):
        i,j=np.flatnonzero(pairids==pair)
        if not np.array_equal(ids[i],ids[j]):raise ValueError('Probe mismatch')
        ga=q[i,X]-q[i,Y];gb=q[j,X]-q[j,Y];opposite=(ga*gb<0).all(-1)&(ga[:,0]*ga[:,1]>0)&(gb[:,0]*gb[:,1]>0)
        strength=np.minimum(np.abs(ga),np.abs(gb)).min(-1);peak=np.minimum(np.maximum(q[i,X],q[i,Y]),np.maximum(q[j,X],q[j,Y])).min(-1)
        ps=bank[ids[i]];displacement=np.linalg.norm(ps[X,:,:2]-ps[Y,:,:2],axis=-1).mean(1)
        valid=np.flatnonzero(opposite&(strength>=.20)&(peak>=.80)&(displacement>=1.0)&(displacement<=6.0))
        if not len(valid) or abs(float(aux[i,16]-aux[j,16]))>.30:continue
        # One observation pair contributes one candidate contrast, nearest to the median strength in that pair.
        t=int(valid[np.argmin(abs(strength[valid]-np.median(strength[valid])))]);a,b=X[t],Y[t]
        if ga[t,0]<0:a,b=b,a
        records.append((float(strength[t]),int(pair),int(i),int(j),int(a),int(b),float(displacement[t])))
    if not records:raise ValueError('No eligible TRAIN cases')
    records.sort();m,pair,i,j,a,b,dist=records[len(records)//2];rows=json.loads(NAVSIM_INDEX.read_bytes())['rows'];items=[]
    if int(np.__version__.split('.')[0])<2:sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    for index in [i,j]:
        entry=rows[int(clean['indices'][index])];frame=pickle.load(open(entry['raw_path'],'rb'))[entry['frame_index']]
        if frame['token']!=clean['tokens'][index]:raise ValueError('Image and score token mismatch')
        path=Path(entry['sensor_root'])/frame['cams']['CAM_F0']['data_path']
        items.append(dict(token=frame['token'],session=entry['session'],image=str(path),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),speed_mps=float(aux[index,16]),last_yaw_rate_rad_s=float(-2*aux[index,8]),navigation=aux[index,12:16].tolist(),v1=q[index,[a,b],0].tolist(),v2_no_ec=q[index,[a,b],1].tolist()))
    record=dict(split='TRAIN',source='independent 256-medoid action collection',eligible_scene_pairs=len(records),selection='Median across eligible scene pairs of within-pair median min(two-world, two-protocol) material gap, no image inspection',pair_id=pair,minimum_gap=m,mean_xy_distance_m=dist,action_ids=ids[i,[a,b]].tolist(),poses=bank[ids[i,[a,b]]].tolist(),scenes=items)
    Path('records/train-illustration.json').write_text(json.dumps(record,indent=2)+'\n');print(len(records),pair,items[0]['v1'],items[1]['v1'])

if __name__=='__main__':main()
