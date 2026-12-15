"""Pair the completed native NAVTEST v2 clearance mechanism with its exact joint control."""

import csv
import gzip
from pathlib import Path

import numpy as np

from gtrs_teacher_source import TASK, digest, read, verify, write
from source_clearance_composed import NAME, TEST
from source_clearance_screen import recording_bootstrap

OLD = TASK / 'runtime/edge-target-explore/NAVTEST/v2'
NEW = TEST / 'native-v2'
COMPONENTS = ('score','drivable_area_compliance','no_at_fault_collisions','ego_progress','two_frame_extended_comfort')


def load(folder, name):
    doc = read(folder / 'complete.json')
    if doc['scenes'] != 12146 or not doc['full_split_covered'] or doc['per_scene_value_unit'] != '0_to_1':
        raise ValueError('Need the certified complete native test split')
    model = doc['models'][name]
    raw = folder / name / 'per-scene.csv.gz'
    verify(raw, model['files_sha256'][raw.name])
    with gzip.open(raw,'rt',newline='') as stream:
        source = {row['token']:row for row in csv.DictReader(stream)}
    forecast = Path(doc['predictions'][name]['file'])
    verify(forecast, doc['predictions'][name]['sha256'])
    commands = read(forecast)
    if len(source) != 12146 or commands.keys() != source.keys():
        raise ValueError('Mismatch between actions and complete native rows')
    return model, source, commands


def main():
    original, before, actions0 = load(OLD, 'joint-a50')
    current, after, actions1 = load(NEW, NAME)
    if before.keys() != after.keys() or any((before[t]['log_name'], before[t]['start_time']) != (after[t]['log_name'], after[t]['start_time']) for t in before):
        raise ValueError('Different physical inputs in the complete native v2 comparison')
    tokens = sorted(before)
    tracks = np.array([before[t]['log_name'].rsplit('_',2)[0] for t in tokens])
    result = {}
    for metric in COMPONENTS:
        a,b = [np.array([float(rows[t][metric] or 'nan') for t in tokens]) for rows in (after,before)]
        survived = np.isfinite(a)&np.isfinite(b)
        if not np.array_equal(np.isfinite(a),np.isfinite(b)):
            raise ValueError(f'Unmatched native component availability {metric}')
        difference = 100*(a[survived]-b[survived])
        result[metric] = {'scenes':int(survived.sum()),'same_scene_mean_delta_points':float(difference.mean()),
                          **recording_bootstrap(difference,tracks[survived])}
    if abs(result['score']['same_scene_mean_delta_points']-(current['value']-original['value'])) > 1e-8:
        raise ValueError('Native row aggregation changed from official value')
    before_plan = np.array([actions0[k] for k in tokens],dtype=np.float32)
    after_plan = np.array([actions1[k] for k in tokens],dtype=np.float32)
    max_xy = np.linalg.norm(before_plan[...,:2]-after_plan[...,:2],axis=-1).max(axis=-1)
    write(TEST / 'paired-with-joint-a50.json', {'scenes':len(tokens),'values':{'joint-a50':original['value'],NAME:current['value']},
        'components':result, 'paired_xy_changed_more_than_0_01m':int((max_xy>.01).sum()),
        'paired_xy_changed_more_than_0_05m':int((max_xy>.05).sum()), 'primary_native_sha256':digest(NEW/'complete.json'),
        'baseline_native_sha256':digest(OLD/'complete.json')})


if __name__ == '__main__':
    main()
