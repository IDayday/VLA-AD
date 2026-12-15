"""Source-label diagnostic for forward/inverse action remapping under frozen controllers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from pack_labels import atomic_json
from tracking_geometry import bracket, interpolate_poses

ROOT = Path(__file__).resolve().parents[1]
PLANTS = ('slow-steering', 'slow-longitudinal')


def select_geometry(table, vx, ax, ids):
    i,j,u = bracket(table['speed'],vx)
    k,l,v = bracket(table['accel'],ax)
    trajectories = table['tracked']
    lower = interpolate_poses(trajectories[i,k,ids], trajectories[i,l,ids], v)
    upper = interpolate_poses(trajectories[j,k,ids], trajectories[j,l,ids], v)
    poses = interpolate_poses(lower, upper, u).astype(np.float64)
    x,y,yaw = np.moveaxis(poses,-1,0)
    return np.stack([x/4.8,y/2.,np.sin(yaw),np.cos(yaw)],axis=-1).reshape(len(ids),-1)/np.sqrt(8.)


def measures(source, target, prediction, margin=.02):
    i,j = np.triu_indices(source.shape[1],1)
    base_diff=source[:,i]-source[:,j]
    target_diff=target[:,i]-target[:,j]
    pred_diff=prediction[:,i]-prediction[:,j]
    source_sign=np.sign(base_diff); target_sign=np.sign(target_diff)
    strong=(np.abs(base_diff)>margin)&(np.abs(target_diff)>margin)
    flips=strong&(source_sign!=target_sign)
    stable=strong&(source_sign==target_sign)
    correct=(np.sign(pred_diff)==target_sign).astype(np.float32)+.5*(pred_diff==0)
    rows=np.arange(len(source));choice=prediction.argmax(axis=1)
    return {'absolute_error':np.abs(prediction-target).mean(axis=1),'target_value':target[rows,choice],
            'regret':target.max(axis=1)-target[rows,choice], 'changed_choice':(choice!=source.argmax(1)).astype(float),
            'flip_correct':(correct*flips).sum(1),'flip_count':flips.sum(1),
            'stable_correct':(correct*stable).sum(1),'stable_count':stable.sum(1),
            'target_oracle':target.max(1),'pair_count':np.full(len(source),len(i)),
            'delta_mse':((prediction-target)**2).mean(axis=1)}


def load_table(path):
    with np.load(path) as table:
        return {key:table[key] for key in ['tracked','speed','accel']}


def run(args):
    source_dir=ROOT/'cache/clean_bank'/('v2.2-TUNE-dev' if args.split=='TUNE' else 'v2-pilot')
    tokens=np.load(source_dir/'token.npy')[:args.limit]
    ids=np.load(source_dir/'candidate_ids.npy')[:args.limit]
    source=np.load(source_dir/'metrics.npy',mmap_mode='r')[:args.limit]
    corpus=ROOT/'cache/corpus-v1'/args.split
    index={token:i for i,token in enumerate(np.load(corpus/'tokens.npy'))}
    indices=np.array([index[t] for t in tokens]);aux=np.load(corpus/'aux.npy',mmap_mode='r')[indices]
    logs=np.load(corpus/'logs.npy')[indices];sessions=np.array([str(x).rsplit('_',2)[0] for x in logs]);
    source_table=load_table(ROOT/'cache/clean-execution/geometry.npz')
    output=args.out.resolve();output.mkdir(parents=True,exist_ok=True)
    results={}
    for plant in PLANTS:
        root=ROOT/'cache/control_shift'/plant
        target_dir=root/('TUNE-dev' if args.split=='TUNE' else 'TRAIN-pilot')
        if not (target_dir/'complete.json').is_file():raise FileNotFoundError(target_dir)
        target_index={t:i for i,t in enumerate(np.load(target_dir/'token.npy'))};ix=np.array([target_index[t] for t in tokens])
        if not np.array_equal(np.load(target_dir/'candidate_ids.npy')[ix],ids):raise ValueError('Unpaired command menu')
        target=np.load(target_dir/'metrics.npy',mmap_mode='r')[ix];table=load_table(root/'geometry.npz')
        mapped=source.copy();kernel=source.copy();distances=[];neighbor_indices=[]
        for i in range(len(tokens)):
            x=select_geometry(source_table,aux[i,16],aux[i,18],ids[i]);y=select_geometry(table,aux[i,16],aux[i,18],ids[i]);
            dst=cdist(y,x,metric='sqeuclidean');ind=np.argsort(dst,axis=1,kind='stable')[:,:4]
            local=dst[np.arange(len(ids[i]))[:,None],ind];weights=np.exp(-(local-local[:,:1])/(.5**2))
            weights/=weights.sum(1,keepdims=True);mapped[i]=source[i,ind[:,0]];kernel[i]=np.sum(weights[:,:,None]*source[i,ind],axis=1)
            distances.append(local[:,0]**.5);neighbor_indices.append(ind[:,0])
        dist=np.array(distances);neighbor=np.array(neighbor_indices)
        archive={'tokens':tokens,'sessions':sessions,'candidate_ids':ids,'nearest_source_slot':neighbor,'min_distance':dist}
        report={}
        for name,values in [('identity',source),('source_inverse_nearest',mapped),('source_inverse_kernel4',kernel)]:
            metrics=measures(source[:,:,-1],target[:,:,-1],values[:,:,-1]);archive.update({name+'_'+k:v for k,v in metrics.items()})
            report[name]={k:float(v.mean()) for k,v in metrics.items() if not k.endswith(('_count','correct'))}
            for group in ('flip','stable'):
                den=int(metrics[group+'_count'].sum());report[name][group+'_pairs']=den
                report[name][group+'_accuracy']=float(metrics[group+'_correct'].sum()/den) if den else None
            report[name]['component_mae']=np.abs(target-values).mean(axis=(0,1)).tolist()
        np.savez_compressed(output/f'{plant}.npz',**archive)
        report['support']={'nearest_different_fraction':float(np.mean(neighbor!=np.arange(ids.shape[1]))),
                           'distance_p50_p90_p99':np.quantile(dist,[.5,.9,.99]).tolist()}
        results[plant]=report
    atomic_json(output/'summary.json',{'split':args.split,'rows':len(tokens),'sessions':len(np.unique(sessions)),
                'source_actions':ids.shape[1], 'margin':.02,'readout':'native v2.2 one-scene noEC',
                'identity':'source same-token native labels, acquired for a diagnostic only','plants':results})
    print(json.dumps({k:{arm:round(info[arm]['regret'],6) for arm in ['identity','source_inverse_nearest','source_inverse_kernel4']} for k,info in results.items()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['TRAIN','TUNE'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int)
    run(p.parse_args())
