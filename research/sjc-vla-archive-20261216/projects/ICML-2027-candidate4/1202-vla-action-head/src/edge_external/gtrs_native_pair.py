"""Pair the four complete GTRS forecasts with both matched source-student controls."""

import numpy as np

from gtrs_native_v1 import MERGED, SOURCE, V2, FORMAL
from gtrs_teacher_source import digest, read, write
from source_clearance_full_pair import load
from source_clearance_screen import recording_bootstrap


def main():
    report = read(MERGED)
    result = {}
    tracks_by_token = {}
    for v in ('v2','v1'):
        first = SOURCE / ('native-'+v)
        alternate = V2 / ('native-'+v)
        cache = {}
        for name in (*report['attempts'], 'source-reference-drivor-ungated', 'source-reference-g2-ungated'):
            home = alternate if name.startswith('gtrs-') else first
            model, per_scene, _ = load(home,name)
            cache[name] = (model,per_scene)
        if v == 'v2':
            _, common = cache['source-reference-drivor-ungated']
            tracks_by_token = {token:row['log_name'].rsplit('_',2)[0] for token,row in common.items()}
        for name in report['attempts']:
            result.setdefault(name,{})[v] = {}
            primary, scenes = cache[name]
            for which in ('drivor','g2'):
                other, prior = cache['source-reference-'+which+'-ungated']
                if scenes.keys() != prior.keys() or scenes.keys() != tracks_by_token.keys() or (v == 'v2' and any(
                    (scenes[t]['log_name'],scenes[t]['start_time']) != (prior[t]['log_name'],prior[t]['start_time']) for t in scenes)):
                    raise ValueError('Native source forecasts did not use the same available NAVTEST inputs')
                ids = sorted(scenes)
                groups = [tracks_by_token[t] for t in ids]
                fields = {}
                for metric in ('score','ego_progress','drivable_area_compliance','no_at_fault_collisions'):
                    y = np.array([100*(float(scenes[t][metric])-float(prior[t][metric])) for t in ids])
                    if metric=='score' and abs(y.mean()-(primary['value']-other['value']))>1e-8:
                        raise ValueError('Unexpected full native aggregation')
                    fields[metric] = {'delta_points':float(y.mean()), **recording_bootstrap(y,groups)}
                result[name][v][which] = fields
    write(FORMAL / 'native-matched-student-comparisons.json', {'scenes':12146,'eligibility_sha256':digest(MERGED),
             'equal_student_exposure':7168,'same_interpolation_for_teacher_identity_comparison':'source-reference-gtrs-ungated',
             'alternate_rows_include_readout_change_vs_reference_students':True,'comparisons':result})


if __name__=='__main__':
    main()
