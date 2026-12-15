"""Expand exact source-only moved-state labels and a matched wrong-parent control."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import lzma
import os
import sys
from time import monotonic

import numpy as np
import torch

from gtrs_teacher_source import TASK, read, verify, write

import offset_native_cache as src
from offset_native_action_labels import BANK,BASE,FROZEN,signed

ROOT=src.OUT/'expanded'
PLAN=TASK/'research/edge-external-offset-expanded-labels.md'
SEALED=ROOT/'registered-inputs.json'
ROSTER=ROOT/'early-roster.json'
ROLES=('fit','design','confirm')
COUNTS={'fit':2048,'design':512,'confirm':512}
EARLY={'fit':512,'design':256,'confirm':256}
METRICS=('source_Diagnostic_noEC','drivable_area_compliance','no_at_fault_collisions','ego_progress',
         'time_to_collision_within_bound','driving_direction_compliance','lane_keeping','history_comfort','traffic_light_compliance')
PROGRAM=Path(__file__)


def identity():
    ROOT.mkdir(exist_ok=True,parents=True)
    pre=read(src.ROSTER)
    old=read(FROZEN)
    scopes={}
    logs={}
    for role in ROLES:
        path,rows=src.roster(role)
        if len(rows)!=COUNTS[role] or src.bind(path)!=pre['signed_rosters'][role]:
            raise ValueError('The existing exact source-only pool changed')
        scopes[role]=src.bind(path)
        logs[role]={r['recording'] for r in rows}
    if any(logs[a]&logs[b] for i,a in enumerate(ROLES) for b in ROLES[:i]):
        raise ValueError('Different roles share an original recording')
    prior=src.OUT/'source-offset-actual-action-labels.json'
    x={'setting':src.bind(PLAN),'original_true_offsets':src.bind(src.ROSTER),'exact_existing_pilot':src.bind(prior),
       'presealed_actor_configs':src.bind(FROZEN),'bank':list(BANK),'source_captures':scopes,
       'true_and_false_scores_never_share_pdm_or_history_state':True,'wrong_parent_human_filter_disabled':True,
       'early_sizes':EARLY,'full_sizes':COUNTS,'known_target_log_overlap':pre['target_overlap']}
    if old['bank']!=x['bank'] or old['recording_source']!=x['original_true_offsets']:
        raise ValueError('Different upstream source freeze or same-bound live command')
    if SEALED.exists() and read(SEALED)!=x:
        raise ValueError('This larger true camera/source population was already frozen')
    if not SEALED.is_file():
        write(SEALED,x)


def read_role(role):
    metadata=read(SEALED)
    rowlist,rows=src.roster(role)
    if src.bind(rowlist)!=metadata['source_captures'][role]:
        raise ValueError('Changed exact moved and original capture provenance')
    signed(metadata['presealed_actor_configs'])
    return rows


def grouped_order(rows, indices, ranking, prioritize_group_disagreement=True):
    out=defaultdict(list)
    for i in indices:
        out[rows[i]['recording']].append(i)
    for p in out.values():
        p.sort(key=ranking)
    groups=(sorted(out,key=lambda k:(ranking(out[k][0]),src.rank_seed(k)))
            if prioritize_group_disagreement else sorted(out,key=src.rank_seed))
    return [i for level in range(max(map(len,out.values()))) for name in groups for i in out[name][level:level+1]]


def order(rows):
    return grouped_order(rows,range(len(rows)),lambda i:src.rank_seed(rows[i]['moved']['token']),False)


def num_correct_camera_capture(role):
    archive=src.SOURCE/'captures'/role
    r=archive/'complete.json'
    stamped=read(r)
    if stamped['role']!=role or stamped['rows']!=COUNTS[role] or len(set(stamped['devices']))!=16:
        raise ValueError('The existing causal image archive is incomplete')
    for key in ('z','q','aux'):
        verify(archive/f'{key}.npy',stamped['files'][key])
    return r


def observation_memmap(role):
    path=src.SOURCE/'captures'/role
    return {k:np.load(path/f'{k}.npy',mmap_mode='r',allow_pickle=False) for k in ('z','q','aux')}


def infer_chunk(args):
    role,ids=args
    config=read(FROZEN)
    torch.set_num_threads(1)
    sys.path.insert(0,str(TASK/'src/edge_target_explore'))
    from navhard_selector_actor import load_module, paths
    port=load_module('same_expanded_three_commands',signed(config['drivor_committee']))
    base=signed(config['readout_policies'][BANK[0]])
    committee=port.DrivoRCommittee(read(base)['source'])
    captures=observation_memmap(role)
    expanded=np.empty((len(ids),2,3,8,3),np.float32)
    with torch.inference_mode():
        for j,i in enumerate(ids):
            for side,scope in enumerate(src.SCOPES):
                expanded[j,side]=paths(committee,*src.model_inputs(captures,i,scope))[0]
    if not np.isfinite(expanded).all():
        raise ValueError('Source actual plan has invalid state values')
    return ids,expanded


def geometry(row):
    clean,moved=row['initial_states']
    q=np.asarray([clean['quaternion'],moved['quaternion']],np.float64)
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    headings=np.arctan2(2*(w*z-x*y),1-2*(y*y+z*z))
    heading=headings[0]
    angle=headings[1]-heading
    d=np.asarray(moved['ego'][:2])-clean['ego'][:2]
    c,s=np.cos(heading),np.sin(heading)
    return [float(d[0]*c+d[1]*s),float(-d[0]*s+d[1]*c),float(np.arctan2(np.sin(angle),np.cos(angle)))]


def export(role):
    rows=read_role(role)
    capture=num_correct_camera_capture(role)
    complete=np.full((len(rows),2,3,8,3),np.nan,np.float32)
    retained=np.zeros(len(rows),bool)
    pilot=src.OUT/role/'forecasts.json'
    if pilot.exists():
        d=read(pilot)
        if d['policy_sources']!=src.bind(FROZEN):
            raise ValueError('The earlier pilot used different actual policy inputs')
        with np.load(signed(d['commands']),allow_pickle=False) as prior:
            indices=prior['indices']
            complete[indices]=np.stack([prior[k] for k in BANK],axis=2)
            retained[indices]=True
    indices=np.flatnonzero(~retained)
    n=min(9,len(os.sched_getaffinity(0)))
    args=[(role,p) for p in np.array_split(indices,n) if len(p)]
    if args:
        with ProcessPoolExecutor(max_workers=n,mp_context=multiprocessing.get_context('spawn')) as pool:
            for ids,commands in pool.map(infer_chunk,args):
                complete[ids]=commands
    if not np.isfinite(complete).all():
        raise ValueError('Incomplete clean or shifted actual policy predictions')
    stamp=ROOT/role
    stamp.mkdir(exist_ok=True,parents=True)
    forecast=stamp/'actual-bank.npz'
    with forecast.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f,source_index=np.arange(len(rows)),actual_se2=complete,
                            offset_in_clean_ego=np.array([geometry(r) for r in rows],np.float64))
    forecast.with_suffix('.pending').replace(forecast)
    recorded=[]
    for i,row in enumerate(rows):
        named={side:{**row[side],'causal_feature_axis':j,
                     'original_front_sha256':row['front_sha'][j],
                     'abs_ego_time_us':row['initial_states'][j]['timestamp']}
               for j,side in enumerate(src.SCOPES)}
        recorded.append({'source_index':i,'recording':row['recording'],'named_observation':named,
                         'true_moved_from_clean_in_clean_ego_m_rad':geometry(row),'moved_minus_clean_us':-row['clock_delta_us']})
    write(stamp/'forecast.json',{'role':role,'source_count':len(rows),'same_actor_sources':src.bind(FROZEN),
      'same_actual_labels_proven_before_expansion':int(retained.sum()),'command_bank':list(BANK),'observation_axes':list(src.SCOPES),
      'array':src.bind(forecast),'source_causal_capture':src.bind(capture),'exact_rows':recorded})
    print(role,len(rows),int(retained.sum()),flush=True)


def register_roster():
    existing=read(src.ROSTER)['source_roles']
    out={}
    for role in ROLES:
        root=ROOT/role
        predicted=read(root/'forecast.json')
        planned=read_role(role)
        x=order(planned)
        if x[:len(existing[role])]!=existing[role]:
            raise ValueError('Previously fixed pilot is not represented in the expanded preregistered order')
        if role=='fit':
            with np.load(signed(predicted['array']),allow_pickle=False) as t:
                candidate=t['actual_se2'][:,1,...,:2]
                gap=np.linalg.norm(candidate[:,:,None]-candidate[:,None,:],axis=-1).max((1,2,3))
            ordinary=x[:256]
            enriched=grouped_order(planned,x[256:],lambda i:(-float(gap[i]),src.rank_seed(planned[i]['moved']['token'])))[:256]
            early=[i for pair in zip(ordinary,enriched,strict=True) for i in pair]
            extra={'fixed_representative':ordinary,'geometry_disagreement':enriched,
                   'median_disagreement_m':{'representative':float(np.median(gap[ordinary])),
                                          'enriched':float(np.median(gap[enriched]))}}
        else:
            early=x[:EARLY[role]]
            extra={'fixed_recording_balanced_source_subset':True,'disagreement_or_future_scores_used':False}
        selected=set(early)
        remain=[i for i in x if i not in selected]
        tail_size=512 if role=='fit' else 256
        partitions={'early':early,**{f'tail-{i//tail_size+1}':remain[i:i+tail_size] for i in range(0,len(remain),tail_size)}}
        if len(early)!=EARLY[role] or set(early)&set(remain) or len(early)+len(remain)!=COUNTS[role]:
            raise ValueError('Lost frozen source identity between the early/more batches')
        out[role]={'stages':partitions,'early_recordings':len({planned[i]['recording'] for i in early}),
                   'source_forecast':src.bind(root/'forecast.json'),'selection':extra}
    lock={'full':out,'already_registered_input':src.bind(SEALED),'none_of_the_sources_are_target_scenarios':True,
          'actual_commands_in_numerical_cache_side_do_not_change':True}
    if ROSTER.is_file() and read(ROSTER)!=lock:
        raise ValueError('This enlarged source action label order was already locked')
    if not ROSTER.is_file():
        write(ROSTER,lock)
    print({k:{p:len(i) for p,i in v['stages'].items()} for k,v in out.items()},flush=True)


_WORKER=None


def setup():
    global _WORKER
    _WORKER=src.runtime()(2,navhard=True)


def extract(outcomes):
    return {k:[v['source_Diagnostic_noEC'],*[v['native_components'][t] for t in METRICS[1:]]]
            for k,v in outcomes.items()}


def score_one(args):
    role,row,i,bank,location,kind,authority=args
    token=row['moved']['token']
    dest=location/f'{token}.json'
    hashes={k:src.json_sha(v.tolist()) for k,v in zip(BANK,bank,strict=True)}
    if dest.exists():
        ret=read(dest)
        if ret['source_forecast']!=authority or ret['exact_issued_command_sha256']!=hashes:
            raise ValueError('An earlier valid source result belongs to another policy or wrong mode')
        signed(ret['cache_evidence']['exact_cache'])
        return ret
    old=src.OUT/role/'native-scores'/f'{token}.json'
    evidence=None
    try:
        side='moved' if kind=='true' else 'clean'
        if old.exists():
            existing=read(old)
            if existing['source_index']!=i or existing['recording']!=row['recording']:
                raise ValueError('Attempt to reuse another physical cache')
            evidence=existing['states'][side]
            old_exact=existing['policy_scores']['moved']
            if kind=='true' and all(old_exact[k]['same_local_input_command_sha256']==v for k,v in hashes.items()):
                signed(evidence['exact_cache'])
                results={k:old_exact[k] for k in BANK}
                source_cert=src.bind(old)
            else:
                payload=lzma.decompress(signed(evidence['exact_cache']).read_bytes())
                results={k:src.play(payload,p,_WORKER,kind=='wrong',trace=False) for k,p in zip(BANK,bank,strict=True)}
                source_cert=None
        else:
            payload,evidence=src.build(row,side,_WORKER,location/'cache')
            results={k:src.play(payload,p,_WORKER,kind=='wrong',trace=False) for k,p in zip(BANK,bank,strict=True)}
            source_cert=None
        ret={'status':'MATCHED_SOURCE_LABELS','source_index':i,'recording':row['recording'],'moved_token':token,
             'other_origin_token':row['clean']['token'],'mode':kind,'source_forecast':authority,
             'metric_names':METRICS,'label_bank':extract(results),'exact_issued_command_sha256':hashes,
             'native_rollout_identity':{k:v['actual_ego_states_sha256'] for k,v in results.items()},
             'cache_evidence':evidence,'reused_after_exact_command_verification':source_cert,
             'explicit_no_human_filter':kind=='wrong' or evidence['source_frame_type']=='SYNTHETIC'}
        if not ret['explicit_no_human_filter']:
            raise ValueError('Accidentally scored wrong convenience filter mode for this source comparison')
        write(dest,ret)
        return ret
    except (AssertionError,ValueError,KeyError,AttributeError,IndexError) as e:
        failed={'status':'REJECTED_RAW_SOURCE_VALIDATION','source_index':i,'recording':row['recording'],
                'moved_token':token,'kind':kind,'source_error':str(e),'exception':type(e).__name__}
        write(dest.with_suffix('.rejected.json'),failed)
        return failed


def score(role,part,kind):
    cohort=read(ROSTER)['full'][role]
    rows=read_role(role)
    actual=read(signed(cohort['source_forecast']))
    indices=cohort['stages'][part]
    with np.load(signed(actual['array']),allow_pickle=False) as t:
        values=t['actual_se2'][indices,1]
    out=ROOT/role/part/kind
    out.mkdir(exist_ok=True,parents=True)
    jobs=[(role,rows[i],x,out,kind,cohort['source_forecast']) for i,x in zip(indices,values,strict=True)]
    t=monotonic()
    with ProcessPoolExecutor(max_workers=min(16,len(os.sched_getaffinity(0))),initializer=setup,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        result=list(pool.map(score_one,jobs,chunksize=2))
    ok=[r for r in result if r['status']=='MATCHED_SOURCE_LABELS']
    absent=[r for r in result if r['status']!='MATCHED_SOURCE_LABELS']
    arrays=np.full((len(indices),3,len(METRICS)),np.nan,np.float64)
    coverage=np.asarray([r['status']=='MATCHED_SOURCE_LABELS' for r in result])
    for j,r in zip(np.flatnonzero(coverage),ok,strict=True):
        arrays[j]=np.stack([r['label_bank'][k] for k in BANK])
    path=out/'labels.npz'
    with path.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f,source_index=np.asarray(indices),available=coverage,labels=arrays,
                           metric_names=np.asarray(METRICS),command_keys=np.asarray(BANK))
    path.with_suffix('.pending').replace(path)
    write(out/'complete.json',{'expected':len(indices),'valid':len(ok),'rejected_with_reason':absent,
       'exact_role':role,'part':part,'kind':kind,'forecast':cohort['source_forecast'],'episode_receipts':{
         r['moved_token']:src.bind(out/f"{r['moved_token']}.json") for r in ok},'actual_label_array':src.bind(path),
       'fixed_roster':src.bind(ROSTER),'elapsed_s':monotonic()-t,
       'source_native_IDM':True,'human_penalty_filter_for_this_comparison':False})
    print(role,part,kind,len(ok),len(absent),flush=True)


def collect(mode):
    if mode not in ('early-true','early-matched','full-true'):
        raise ValueError('Unknown training label completion request')
    lock=read(ROSTER)
    table={}
    for role,configuration in lock['full'].items():
        mode_views={}
        parts=configuration['stages'] if mode=='full-true' else {'early':configuration['stages']['early']}
        for part,ids in parts.items():
            base=ROOT/role/part
            doc=read(base/'true/complete.json')
            with np.load(signed(doc['actual_label_array']),allow_pickle=False) as data:
                valid=set(data['source_index'][data['available']].tolist())
            matched=None
            wrong=None
            if mode=='early-matched':
                wrong=read(base/'wrong/complete.json')
                with np.load(signed(wrong['actual_label_array']),allow_pickle=False) as control:
                    matched=valid&set(control['source_index'][control['available']].tolist())
                for offset,stamp in doc['episode_receipts'].items():
                    true=read(signed(stamp))
                    if true['source_index'] not in matched:
                        continue
                    false=read(signed(wrong['episode_receipts'][offset]))
                    if (true['exact_issued_command_sha256']!=false['exact_issued_command_sha256']
                            or true['source_forecast']!=false['source_forecast']):
                        raise ValueError('Matched wrong initial state control changed the actual issued commands')
            mode_views[part]={'native_true':src.bind(base/'true/complete.json'),
              'wrong_if_requested':src.bind(base/'wrong/complete.json') if wrong is not None else None,
              'expected':len(ids),'valid_true':len(valid),'same_valid_pair_indices':[k for k in ids if k in matched] if matched is not None else None}
        table[role]=mode_views
    write(ROOT/f'{mode}-complete.json',{'fixed_plan':src.bind(ROSTER),'condition':mode,'labels':table,
       'must_match_actual_source_index_and_exact_moved_command_in_training_comparison':True,'has_target_or_future_observation_at_deployment':False})
    print(mode,{r:sum(x['valid_true'] for x in p.values()) for r,p in table.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('freeze','export','cohort','score','early-true','early-matched','full-true'))
    p.add_argument('--role',choices=ROLES)
    p.add_argument('--part')
    p.add_argument('--kind',choices=('true','wrong'))
    a=p.parse_args()
    if a.step=='score':
        score(a.role,a.part,a.kind)
    elif a.step=='export':
        export(a.role)
    elif a.step in ('freeze','cohort'):
        {'freeze':identity,'cohort':register_roster}[a.step]()
    else:
        collect(a.step)
