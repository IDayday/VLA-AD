"""Check rebuilt raw parent metric caches against existing official caches at the exact same frame."""

import lzma
from pathlib import Path
import pickle

import numpy as np
import torch

from gtrs_teacher_source import read, write
import offset_native_cache as source
from proposal_ensemble_actor import load_policy

OUT=source.OUT/'parent-native-rebuild-control'


def selection():
    frozen=read(source.ROSTER)['source_roles']['fit']
    _,records=source.roster('fit')
    conventional={x['token']:x for x in read(source.BINDING)['TRAIN']}
    selected=[]
    covered=set()
    regions=set()
    leftover=[]
    for i in frozen:
        row=records[i]
        mate=row['clean']
        frame=source.raw(mate['raw_path'])[mate['frame_index']]
        cert=conventional.get(mate['token'])
        if not cert or cert['log_name']!=frame['log_name'] or not Path(cert['cache_v2']).is_file():
            continue
        if row['recording'] in covered:
            continue
        item=(i,row,cert,frame['map_location'])
        if frame['map_location'] in regions:
            leftover.append(item)
        else:
            selected.append(item)
            regions.add(frame['map_location'])
            covered.add(row['recording'])
    for item in leftover:
        if len(selected)==6:
            break
        log=item[1]['recording']
        if log not in covered:
            selected.append(item)
            covered.add(log)
    if len(covered)<4:
        raise ValueError('No at least four exact clean recorded native parent-cache controls')
    return selected


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    native=source.runtime()
    settings=native(2,navhard=True)
    actor=load_policy(source.OBS_B)
    torch.set_num_threads(1)
    signature,features=source.capture('fit')
    table={}
    for i,row,cert,region in selection():
        ref=Path(cert['cache_v2'])
        ref_bytes=lzma.decompress(ref.read_bytes())
        actual=pickle.loads(ref_bytes)
        candidates,info=source.build(row,'clean',settings,OUT/'rebuilt-cache')
        regenerated=pickle.loads(candidates)
        if (actual.timepoint.time_us!=info['absolute_t0_us'] or actual.log_name!=regenerated.log_name
                or actual.map_parameters.map_name!=regenerated.map_parameters.map_name
                or not np.array_equal(source.pose(actual.ego_state),source.pose(regenerated.ego_state))
                or actual.scene_type!=regenerated.scene_type):
            raise ValueError('The existing official parent cache is not the same raw time0, pose, log and region')
        label={}
        same_current_track=source.tracks(actual.current_tracked_objects[0])==source.tracks(regenerated.current_tracked_objects[0])
        for origins in source.SCOPES:
            with torch.inference_mode():
                plan=actor(*source.model_inputs(features,i,origins))[0].numpy()
            outcomes={}
            for side,content in (('preexisting_official',ref_bytes),('independently_rebuilt',candidates)):
                outcomes[side]={condition:source.play(content,plan,settings,skip)
                                for condition,skip in (('original_human_filter_config',False),('human_filter_disabled',True))}
            deltas={}
            for condition in outcomes['preexisting_official']:
                base,new=(outcomes[k][condition] for k in ('preexisting_official','independently_rebuilt'))
                measures={x:float(new['native_components'][x]-v) for x,v in base['native_components'].items()}
                measure='source_Diagnostic_noEC'
                deltas[condition]={'noEC_delta':new[measure]-base[measure],
                    'component_delta':measures,'same_ego_LQR_trajectory':new['actual_ego_states_sha256']==base['actual_ego_states_sha256'],
                    'same_IDM_traffic_rollout':new['rendered_or_observed_traffic_track_hashes']==base['rendered_or_observed_traffic_track_hashes']}
            filter_changes={}
            for state,observ in outcomes.items():
                applied=observ['original_human_filter_config']
                skipped=observ['human_filter_disabled']
                filter_changes[state]={k:applied['native_components'][k]-skipped['native_components'][k]
                                       for k in applied['native_components']}
            label[origins]={'physical_command':plan.tolist(),'outcomes':outcomes,'rebuilt_minus_official':deltas,
                            'effect_of_recorded_human_filter':filter_changes}
        one={'recording':row['recording'],'region':region,'token':row['clean']['token'],'existing':source.bind(ref),
             'reconstructed':info,'both_exact_same_current_tracks':same_current_track,
             'same_route_lane_id_set':set(actual.route_lane_ids)==set(regenerated.route_lane_ids),
             'cache_supports_extra_IDM_light_status':{'official':hasattr(actual,'traffic_light_status'),
                                                     'rebuilt':hasattr(regenerated,'traffic_light_status')},
             'actual_same_local_commands':label,'identity_native_selected_camera_capture':i}
        f=OUT/f"{row['clean']['token']}.json"
        write(f,one)
        table[row['clean']['token']]=one
        print(region,row['clean']['token'],[(z,q['rebuilt_minus_official']) for z,q in label.items()],flush=True)
    collapsed=[q['rebuilt_minus_official'][mode] for v in table.values() for q in v['actual_same_local_commands'].values()
               for mode in ('original_human_filter_config','human_filter_disabled')]
    filter_changes=[q for case in table.values() for action in case['actual_same_local_commands'].values() for s in
                    action['effect_of_recorded_human_filter'].values() for q in s.values()]
    write(OUT/'complete.json',{'cases':len(table),'same_native_commands_scored_on_each_cache':2*len(table),
               'same_true_recordings':len(set(r['recording'] for r in table.values())),
               'native_filter_config':bool(settings[2]._config.human_penalty_filter),
               'max_abs_rebuilt_minus_preexisting_noEC':max(abs(x['noEC_delta']) for x in collapsed),
               'max_abs_rebuilt_minus_preexisting_native_metric':max(abs(y) for x in collapsed for y in x['component_delta'].values()),
               'exact_ego_rollout_all':all(x['same_ego_LQR_trajectory'] for x in collapsed),
               'exact_IDM_world_tracks_all':all(x['same_IDM_traffic_rollout'] for x in collapsed),
               'max_impact_of_disabling_human_filter_on_parent':max(map(abs,filter_changes)),
               'exact_native_gate':source.bind(source.OUT/'gate/complete.json'),
               'causal_feature_receipt':source.bind(signature),'rows':{t:source.bind(OUT/f'{t}.json') for t in table}})
    print(f'{len(table)} original primary controls preserved',flush=True)


if __name__=='__main__':
    main()
