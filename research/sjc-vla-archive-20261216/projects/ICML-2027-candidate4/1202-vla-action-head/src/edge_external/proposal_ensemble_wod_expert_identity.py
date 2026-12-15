"""Audit the original native G2 versus two separately distilled Waymo extension controls."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from bc_g2_teacher_waymo import FREEZE, RUNTIME, bind, inputs, once, read, sha
from score_validation import EXPERT, HEAD, combine, paired_intervals, waypoints

TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-waymo'
BASE=ROOT/'dlc'
B=TASK/'runtime/edge-external/proposal-ensemble-exact-cpu/WOD'
NAME='proposal-ensemble-se2-mean'
STUDENTS={'unprojected_expert_distilled_four_seed_mean':'expert-original',
          'projected_expert_distilled_four_seed_mean':'expert-projected'}
G2_COMMON='native_G2_single_sample_shared_4_to_5'
G2_NATIVE='native_G2_same_single_sample_native_5s'


def signed(signature):
    path=Path(signature['path'])
    if sha(path)!=signature['sha256']:
        raise ValueError(f'Changed original production evidence {path}')
    return read(path)


def canonical_hash(array):
    command=json.dumps(array,allow_nan=False,separators=(',',':')).encode()
    return hashlib.sha256(command).hexdigest()


def audit():
    payload,manifest=inputs()
    f=read(FREEZE)
    base=read(BASE/'accepted.json')
    production=read(BASE/'predictions-complete.json')
    if (base['freeze_sha256']!=sha(FREEZE) or production['freeze_sha256']!=sha(FREEZE)
            or production['frames']!=479 or f['seeds']['expert']!=20261122 or len(production['rank_receipts'])!=16):
        raise ValueError('Expected original one-sample native G2 capture and actual 16-PPU population')
    old=read(B/'complete.json')
    own=signed(old['native_official'])
    if signed(own['predictions'])['paired_feature_manifest']!=bind(payload):
        raise ValueError('Final B was scored on a different causal feature set')
    own_scores=signed(own['row_scores'])['rfs']
    own_raw=signed(own['predictions'])['trajectories']
    rows=signed(base['row_scores'])['rfs']
    scores={G2_COMMON:rows['expert'],G2_NATIVE:rows[base['expert_native_reference']]}
    base_native=base['protobufs']
    expert_sources={
        key:{'rfs_rows':base['row_scores'],'submission_protobuf':base_native[k],
             'source':bind(BASE/'accepted.json'),'seed_reset_per_observation':f['seeds']['expert'],
             'samples_per_observation':1,'source_trajectory_points':64,'source_rate_hz':10,
             'tail':'same 0.5s terminal velocity to 5s' if key==G2_COMMON else '64-point native rollout directly interpolated to 5s'}
        for key,k in ((G2_COMMON,'expert'),(G2_NATIVE,base['expert_native_reference']))}
    seen=[]
    for i,expected in enumerate(production['rank_receipts']):
        path=BASE/f'rank-{i:02}.json'
        if sha(path)!=expected:
            raise ValueError('Original physical rank receipt changed')
        rank=read(path)
        if rank['freeze_sha256']!=sha(FREEZE):
            raise ValueError('Rank used another input and model source')
        seen.extend(rank['frames'])
    if len(set(seen))!=479 or set(seen)!=set(f['targets']):
        raise ValueError('Original true-G2 source has a changed released population')
    for key,ref in expert_sources.items():
        pb=ref['submission_protobuf']
        if sha(pb['path'])!=pb['sha256']:
            raise ValueError(f'The true native expert scored submission changed: {key}')
    command_students={}
    for key,name in STUDENTS.items():
        entry=ROOT/'extensions/heads'/name
        proof=read(entry/'freeze.json')
        student=read(entry/'dlc/accepted.json')
        if student['base_acceptance']!=bind(BASE/'accepted.json') or proof['base_waymo_freeze_sha256']!=sha(FREEZE):
            raise ValueError(f'Wrong native baseline reference fixture at {name}')
        source=signed(proof['weights'])
        weights=source['weights']
        members=sorted(int(Path(p).parent.name.rsplit('-',1)[-1]) for p in weights)
        if members!=[271171,271172,271173,271174] or any(sha(p)!=h for p,h in weights.items()):
            raise ValueError('Distilled source arm is not the four fixed student weights')
        plan=signed(student['predictions'])
        if plan['paired_feature_manifest']!=bind(payload):
            raise ValueError('Student controls did not use the same 479 verified feature anchors')
        shape=source['name']
        if shape not in ('g2-plain-mean','g2-projected-mean') or sha(proof['program']['path'])!=proof['program']['sha256']:
            raise ValueError('Wrong actual frozen direct distilled student')
        if sha(student['protobuf']['path'])!=student['protobuf']['sha256']:
            raise ValueError('Changed completed distilled student protobuf')
        scores[key]=signed(student['row_scores'])['rfs']
        command_students[key]=plan['trajectories']
        expert_sources[key]={'former_task_alias':name,'semantics':'four independently fitted direct heads with an SE(2) mean',
            'trained_name':shape,'member_training_seeds':members,'weights':proof['weights'],'actual_program':proof['program'],
            'origin':proof['proof'],'actual_prediction':student['predictions'],'submission_protobuf':student['protobuf'],
            'rfs_rows':student['row_scores'],'source':bind(entry/'dlc/accepted.json'),'source_trajectory_points':8,
            'source_rate_hz':2,'tail':'same 0.5s terminal velocity to 5s'}
    if any(set(r)!=set(seen) for r in (own_raw,own_scores,*scores.values(),*command_students.values())):
        raise ValueError('Different actual native scoring cohort')
    if set(seen)!=set(manifest['frames']):
        raise ValueError('Original physical G2 and reloaded CPU feature cohorts differ')
    source_file=B/'expert-command-digests.csv'
    columns=('frame','native_G2_raw_64_xyz_sha256','native_G2_common_4s_8_xy_sha256','final_B_8_se2_sha256',
             *[x+'_8_se2_sha256' for x in STUDENTS])
    native_hasher=hashlib.sha256()
    max_xy={key:[] for key in (G2_COMMON,*STUDENTS)}
    with source_file.with_suffix('.pending').open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(columns)
        for key in sorted(seen):
            expected=manifest['frames'][key]['original']
            if Path(expected['path'])!=BASE/'frames'/f'{key}.json':
                raise ValueError('CPU feature manifest was not bound to the original real observation receipt')
            raw=signed(expected)
            if raw['frame_name']!=key or raw['freeze_sha256']!=sha(FREEZE):
                raise ValueError('Native trajectory token or model freeze differs')
            xyz=raw['trajectories']['expert']
            teacher=waypoints(np.asarray(xyz),EXPERT)
            own_path=waypoints(np.asarray(own_raw[key]),HEAD)
            current={G2_COMMON:teacher,**{k:waypoints(np.asarray(v[key]),HEAD) for k,v in command_students.items()}}
            for k,x in current.items():
                max_xy[k].append(float(np.linalg.norm(x-own_path,axis=-1).max()))
            summaries=[canonical_hash(xyz),canonical_hash(teacher.tolist()),canonical_hash(own_raw[key]),
                       *[canonical_hash(command_students[k][key]) for k in STUDENTS]]
            writer.writerow((key,*summaries))
            native_hasher.update((key+' '+summaries[0]+'\n').encode())
    source_file.with_suffix('.pending').replace(source_file)
    ids=BASE/'predictions-complete.json'
    expert_sources[G2_COMMON]['raw_g2_full_capture_manifest']=bind(ids)
    expert_sources[G2_COMMON]['raw_trajectory_table_sha256']=native_hasher.hexdigest()
    expert_sources[G2_NATIVE]['same_raw_trajectory_table_sha256']=native_hasher.hexdigest()
    categories=read(RUNTIME/'labels.json')
    results={}
    for subset in ('paired','complete_history_only'):
        pop=[t for t in f['targets'] if subset=='paired' or t not in f['padding_targets']]
        strata={}
        for token in pop:
            strata.setdefault(categories[token]['category'],[]).append(token)
        own_rfs=combine(own_scores,strata)['rfs_overall']
        if abs(own_rfs-old['official_score'][subset]['service_native_RFS'])>1e-12:
            raise ValueError('Final B native score no longer matches its exact official receipt')
        experiments={}
        for name,rfs in scores.items():
            delta=paired_intervals({'native-soft-mix':own_scores,'original':rfs},strata,True)['original']
            mean=combine(rfs,strata)['rfs_overall']
            if name in (G2_COMMON,G2_NATIVE):
                alias='expert' if name==G2_COMMON else base['expert_native_reference']
                if abs(mean-base['results'][subset]['arms'][alias]['rfs_overall'])>1e-12:
                    raise ValueError('The reconstructed native G2 overall does not match the official scorer')
            experiments[name]={'RFS':mean,'final_B_minus':delta['main_minus_comparator'],'ci95':delta['ci95']}
        results[subset]={'frames':len(pop),'categories':len(strata),'B_RFS':own_rfs,'comparators':experiments}
    once(B/'expert-identity-corrected.json',{'supersedes_only_inaccurate_label':'native_G2_expert_original in WOD/complete.json called a distilled four-seed mean native G2',
      'original_immutable_receipt':bind(B/'complete.json'),'same_current_B_official':old['native_official'],
      'common_official_rfs':'equal-weight mean of the 10 reported category means; jointly resample official scene IDs within each category',
      'whole_signed_input':bind(payload),'original_input_receipts_rehash_count':479,
      'sources':expert_sources,'canonical_command_hashes':bind(source_file),
      'command_geometry_vs_B_4s':{k:{'cases_xy_diff_gt_1cm':int((np.asarray(x)>.01).sum()),
          'max_xy_difference_m':float(np.max(x))} for k,x in max_xy.items()},'official_results':results})
    print(results,flush=True)


if __name__=='__main__':
    audit()
