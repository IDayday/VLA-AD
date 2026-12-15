"""Compare true paired source perturbations in one time-aligned physical frame."""

import argparse
import csv
import gzip
from pathlib import Path
import pickle

import numpy as np
import torch

from bc_g2_teacher_evaluate import Actor, FROZEN, MODES, TASK
from bc_g2_teacher_source import BASE, EXPERT, OUT, PLAN, SHIFT, digest, raw, read, recording, verify, write

HOME=OUT/'source-response'
ROLENAMES={'design':'B','confirm':'C'}
MODELS={**MODES,'initial':'initial-three-bc'}
SIDES=('clean','moved')
TIME=np.arange(9,dtype=np.float64)*.5
AUTHORITY=OUT/'official/TEST/complete.json'


def exposure():
    plan=read(PLAN)
    file=OUT/'targets.npz'
    verify(file,plan['teacher_and_recorded_targets'])
    with np.load(file,allow_pickle=False) as p:
        total=set(p['tokens'].astype(str))
        replay=p['replay_indices']
    original=BASE/'fit-rows.npy'
    verify(original,read(BASE/'complete.json')['files_sha256'][original.name])
    fit_index=np.load(original,allow_pickle=False)
    clean=read(EXPERT/'source-roster.json')
    moved=read(SHIFT/'rosters/fit.json')
    tune_tokens=raw('TUNE','token').astype(str)
    fit_tokens=raw('TRAIN','token').astype(str)
    fit_logs=raw('TRAIN','session').astype(str)
    sources={
        'extended-TUNE':(set(tune_tokens),set(raw('TUNE','session').astype(str))),
        'extended-source-clean':({row['token'] for row in clean},{recording(row['raw_path']) for row in clean}),
        'extended-source-offset':({row[key]['token'] for row in moved for key in SIDES}|{row['parent'] for row in moved},
                                 {row['recording'] for row in moved}),
        'extended-A-replay':(set(fit_tokens[replay]),set(fit_logs[replay])),
        'original-three-BC-A':(set(fit_tokens[fit_index]),set(fit_logs[fit_index])),
    }
    if not total.issubset(set.union(*(values[0] for values in sources.values()))):
        raise ValueError('Audit does not cover every actual continuation observation')
    return sources


def held_cache(role):
    location=SHIFT/'captures'/role
    mark=location/'complete.json'
    accepted=read(mark)
    manifest=SHIFT/'rosters'/f'{role}.json'
    roster_stamp=manifest.with_name(f'{role}-accepted.json')
    verify(manifest,accepted['roster'])
    verify(manifest,read(roster_stamp)['roster'])
    cases=read(manifest)
    if (len(cases),accepted['role'],accepted['rows'],len(set(accepted['devices'])))!=(512,role,512,16):
        raise ValueError('Expected the pre-registered actual full source observation capture')
    lock=read(PLAN)
    for name in accepted['parts']:
        sig=read(location/Path(name).with_suffix('.json'))
        if sig['seed']!=20261122 or sig['source']!=lock['g2_checkpoint']['weights_sha256']:
            raise ValueError('Held source expert uses changed weights or sampling seed')
    streams={}
    for k,frozen in accepted['files'].items():
        path=location/f'{k}.npy'
        verify(path,frozen)
        streams[k]=np.load(path,mmap_mode='r',allow_pickle=False)
    known=exposure()
    kept=[]; exclusions={key:{'shared_recordings':set(),'shared_tokens':set(),'pairs_removed_by_source':0}
                         for key in known}
    for j,case in enumerate(cases):
        tok={case['parent'],*(case[k]['token'] for k in SIDES)}
        matched=True
        for source,(tokens,recordings) in known.items():
            shared=tokens&tok
            present=case['recording'] in recordings
            data=exclusions[source]
            data['shared_tokens'].update(shared)
            if present:
                data['shared_recordings'].add(case['recording'])
            if shared or present:
                matched=False
                data['pairs_removed_by_source']+=1
        if matched:
            kept.append(j)
    if not kept:
        raise ValueError('No physical pairs remain after strict continuation and original BC source de-duplication')
    for summary in exclusions.values():
        for key in ('shared_recordings','shared_tokens'):
            summary[key]=sorted(summary[key])
    return cases,streams,np.asarray(kept,dtype=np.int64),exclusions,mark,manifest,roster_stamp


def yaw(quaternion):
    q=np.asarray(quaternion,dtype=np.float64)
    w,x,y,z=q/np.linalg.norm(q)
    # Match features_online.relative_poses, which generated these signed local labels.
    return np.arctan2(2*(w*z-x*y),1-2*(y*y+z*z))


def world(poses,initial):
    angle=yaw(initial['quaternion'])
    c,s=np.cos(angle),np.sin(angle)
    xy=poses[:,:2]@np.array([[c,s],[-s,c]])+np.asarray(initial['ego'][:2])
    return np.column_stack((xy,poses[:,2]+angle))


def synchronize(values,time,common):
    if common[0]<time[0] or common[-1]>time[-1]:
        raise ValueError('Trajectory overlap would require non-physical extrapolation')
    rows=np.column_stack([np.interp(common,time,series) for series in (values[:,0],values[:,1],np.unwrap(values[:,2]))])
    return rows


def traces(cases,ids):
    graph={}
    for k,j in enumerate(ids):
        case=cases[j]
        for side,key in enumerate(SIDES):
            row=case[key]
            graph.setdefault(row['raw_path'],[]).append((k,side,row,case['initial_states'][side]))
    xyz=np.empty((len(ids),2,9,3),dtype=np.float64)
    times=np.empty((len(ids),2,9),dtype=np.int64)
    for path,requested in graph.items():
        with Path(path).open('rb') as f:
            stream=pickle.load(f)
        for i,k,row,initial in requested:
            start=row['frame_index']
            cut=stream[start:start+9]
            if len(cut)!=9 or cut[0]['token']!=row['token'] or int(cut[0]['timestamp'])!=initial['timestamp']:
                raise ValueError('Physical stream cameras and trace no longer share the same anchor')
            for j,frame in enumerate(cut):
                pos=np.asarray(frame['ego2global_translation'][:2],dtype=np.float64)
                xyz[i,k,j]=(*pos,yaw(frame['ego2global_rotation']))
                times[i,k,j]=int(frame['timestamp'])
            if (not np.array_equal(xyz[i,k,0,:2],np.asarray(initial['ego'][:2]))
                    or abs(xyz[i,k,0,2]-yaw(initial['quaternion']))>1e-12):
                raise ValueError('Original logged and captured initial world states changed')
    return xyz,times


@torch.inference_mode()
def actions(data,ids):
    torch.set_num_threads(6)
    frozen=read(FROZEN)
    nav=read(AUTHORITY)
    if nav['frozen']['sha256']!=digest(FROZEN) or not all(nav['eligible'][name]['B_v2'] for name in MODES.values()):
        raise ValueError('The identical frozen NAVSIM actor is required')
    settings={k:frozen['identities'][k] for k in MODES.values()}
    settings[MODELS['initial']]=frozen['original']
    actors={}
    for name,spec in settings.items():
        path=TASK/spec['path']
        verify(path,spec['sha256'])
        actors[name]=Actor(path)
    outputs={key:[] for key in actors}
    for lo in range(0,len(ids),16):
        block=ids[lo:lo+16]
        batch=[torch.from_numpy(np.array(data[k][block])).view(torch.bfloat16).flatten(0,1) for k in ('z','q')]
        aux=torch.from_numpy(np.array(data['aux'][block])).reshape(-1,24)
        for label,actor in actors.items():
            val=actor(*batch,aux).numpy().reshape(len(block),2,8,3)
            if not np.isfinite(val).all():
                raise ValueError('A real source action was not finite')
            outputs[label].append(val)
    return {k:np.concatenate(v) for k,v in outputs.items()},settings


def metrics(pred,expert,recorded):
    px,tx,gx=(values[...,:2] for values in (pred,expert,recorded))
    delta=(px[1]-px[0])-(tx[1]-tx[0])
    expert_ade=np.linalg.norm(px-tx,axis=-1).mean(1)
    recorded_ade=np.linalg.norm(px-gx,axis=-1).mean(1)
    pred_shift=px[1]-px[0]
    expert_shift=tx[1]-tx[0]
    recorded_shift=gx[1]-gx[0]
    yaw_error=(pred[1,:,2]-pred[0,:,2])-(expert[1,:,2]-expert[0,:,2])
    error=np.linalg.norm(delta,axis=-1)
    return {
        'response_error_to_expert_m':error.mean(),
        'response_error_to_expert_endpoint_m':error[-1],
        'response_yaw_error_to_expert_rad':np.abs(np.arctan2(np.sin(yaw_error),np.cos(yaw_error))).mean(),
        'response_error_to_recorded_m':np.linalg.norm(pred_shift-recorded_shift,axis=-1).mean(),
        'response_displacement_m':np.linalg.norm(pred_shift,axis=-1).mean(),
        'expert_response_displacement_m':np.linalg.norm(expert_shift,axis=-1).mean(),
        'recorded_response_displacement_m':np.linalg.norm(recorded_shift,axis=-1).mean(),
        'clean_teacher_ADE_m':expert_ade[0],'moved_teacher_ADE_m':expert_ade[1],
        'clean_recorded_ADE_m':recorded_ade[0],'moved_recorded_ADE_m':recorded_ade[1],
    }


def ci(rows):
    names=list(MODELS.values())
    groups,ids,qty=np.unique([r['recording'] for r in rows],return_inverse=True,return_counts=True)
    count=len(groups)
    bootstrap=np.random.default_rng(271856).multinomial(count,np.full(count,1/count),size=10000)
    sizes=bootstrap@qty
    values={arm:{k:np.asarray([row[arm][k] for row in rows],dtype=np.float64) for k in rows[0][arm]} for arm in names}
    paired={}
    for left,right in ((names[0],names[1]),(names[0],names[2]),(names[1],names[2])):
        tests={}
        for k,x in values[left].items():
            diff=x-values[right][k]
            by_log=np.bincount(ids,weights=diff)
            interval=np.quantile((bootstrap@by_log)/sizes,[.025,.975])
            tests[k]={'delta':float(diff.mean()),'CI95':interval.tolist()}
        paired[f'{left} minus {right}']=tests
    return {'n_source_recordings':count,'per_recording_sizes':dict(zip(groups.tolist(),qty.tolist(),strict=True)),
            'per_arm':{arm:{k:float(x.mean()) for k,x in v.items()} for arm,v in values.items()},'paired':paired}


def run(role):
    cases,cache,ids,exclusions,receipt,roster,registration=held_cache(role)
    truth,clock=traces(cases,ids)
    policies,settings=actions(cache,ids)
    rows=[];max_world_error=0.
    for k,j in enumerate(ids):
        case=cases[j]
        base=clock[k].min()
        measured=(clock[k]-base)/1e6
        nominal=measured[:,:1]+TIME
        shared=measured[:,0].max()+TIME[1:]
        shared[-1]=min(shared[-1],measured[:,-1].min(),nominal[:,-1].min())
        if shared[-1]<shared[-2] or shared[-1]<3.9:
            raise ValueError('The physical response has insufficient common time support')
        initial=case['initial_states']
        for i in (0,1):
            recorded=world(np.vstack((np.zeros((1,3)),cache['gt'][j,i])),initial[i])
            max_world_error=max(max_world_error,np.max(np.abs(recorded[:,:2]-truth[k,i,:,:2])))
        gt=np.stack([synchronize(truth[k,i],measured[i],shared) for i in (0,1)])
        def action(path):
            poses=np.concatenate((np.zeros((2,1,3)),path),axis=1)
            return np.stack([synchronize(world(poses[i],initial[i]),nominal[i],shared) for i in (0,1)])
        teacher=action(cache['expert'][j])
        row={'parent':case['parent'],'recording':case['recording'],'clean_token':case['clean']['token'],
             'moved_token':case['moved']['token'],'anchor_clock_delta_us':case['clock_delta_us'],
             'true_initial_displacement_m':case['offset_m'],
             'common_endpoint_s_after_latest_anchor':float(shared[-1]-measured[:,0].max())}
        for arm,pred in policies.items():
            row[arm]=metrics(action(pred[k]),teacher,gt)
        rows.append(row)
    if max_world_error>5e-5:
        raise ValueError(f'World transform failed direct logged coordinate roundtrip: {max_world_error}')
    HOME.mkdir(exist_ok=True,parents=True)
    native=HOME/f'{ROLENAMES[role]}-rows.csv.gz'
    with gzip.open(native,'wt',newline='') as out:
        keys=list(rows[0])
        fixed=[k for k in keys if k not in MODELS.values()]
        params=[f'{arm}/{k}' for arm in MODELS.values() for k in rows[0][arm]]
        w=csv.DictWriter(out,fieldnames=fixed+params)
        w.writeheader()
        for row in rows:
            x={k:row[k] for k in fixed}
            x.update({f'{arm}/{k}':v for arm in MODELS.values() for k,v in row[arm].items()})
            w.writerow(x)
    data={'role':ROLENAMES[role],'roster_count':len(cases),'used_strictly_new_pairs':len(rows),
          'excluded_from_continuation_or_original_3BC_exposure':exclusions,'physical_rows_sha256':digest(native),
          'max_raw_logged_world_transform_error_m':float(max_world_error),
          'max_abs_anchor_clock_error_us':max(abs(r['anchor_clock_delta_us']) for r in rows),
          'min_4s_endpoint_relative_to_latest_anchor':min(r['common_endpoint_s_after_latest_anchor'] for r in rows),
          'label_pose_frame':'global East/North; linearly aligned on common absolute clock in overlap only',
          'evaluation':'source geometric response from actual clean/moved camera replay; no native scene cache/direct driving score',
          'shared_G2_training_exposure':'This is a split for BC and continuation; shared upstream frozen G2 already learned from source NAVSIM data.',
          'provenance':{str(x):digest(x) for x in (receipt,roster,registration,PLAN,FROZEN,AUTHORITY)},
          'unchanged_actor':settings,'groups':ci(rows)}
    write(HOME/f'{ROLENAMES[role]}-complete.json',data)
    print(role,len(rows),data['groups']['n_source_recordings'],
          {k:(v['response_error_to_expert_m'],v['moved_teacher_ADE_m'],v['moved_recorded_ADE_m'])
           for k,v in data['groups']['per_arm'].items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role',choices=ROLENAMES)
    run(cli.parse_args().role)
