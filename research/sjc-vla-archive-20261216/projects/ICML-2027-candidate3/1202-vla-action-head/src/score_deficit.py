"""Account for native policy score shortfalls, giving hard gates first priority."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np

from pack_labels import atomic_json

VERSIONS={
    'v1.1': (('no_at_fault_collisions','drivable_area_compliance'),
             {'ego_progress':5,'time_to_collision_within_bound':5,'comfort':2}),
    'v2.2': (('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance'),
             {'ego_progress':5,'time_to_collision_within_bound':5,'history_comfort':2,
              'lane_keeping':2,'two_frame_extended_comfort':2})}


def attribute(path,version):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    if not rows or len({r['token'] for r in rows})!=len(rows):
        raise ValueError('Missing or duplicate observations')
    gates,weights=VERSIONS[version]
    def column(key):
        return np.array([float(r[key]) if r[key] else np.nan for r in rows])
    gate=np.stack([column(key) for key in gates])
    soft=np.stack([column(key) for key in weights])
    enabled=np.array(list(weights.values()))[:,None]*np.isfinite(soft)
    physical_gate=gate.prod(axis=0)
    native=column('score')
    value=physical_gate*(np.nan_to_num(soft)*enabled).sum(axis=0)/enabled.sum(axis=0)
    error=float(np.max(np.abs(value-native)))
    if error>1e-8:
        raise ValueError(f'Subscore composition differs from native by {error} at {path}')
    contributions={key:np.zeros(len(rows)) for key in gates}
    permutations=list(itertools.permutations(range(len(gates))))
    for sequence in permutations:
        previous=np.ones(len(rows))
        for index in sequence:
            next_value=previous*gate[index]
            contributions[gates[index]]+=(previous-next_value)/len(permutations)
            previous=next_value
    for i,key in enumerate(weights):
        contributions[key]=physical_gate*enabled[i]*(1-np.nan_to_num(soft[i],nan=1))/enabled.sum(axis=0)
    sums=np.array(list(contributions.values())).sum(0)
    if np.max(np.abs(sums-(1-native)))>1e-8:
        raise ValueError('Accounting does not exhaust the deficit')
    return {'rows':len(rows),'native_points':float(100*native.mean()),'maximum_native_error':error,
            'point_deficit':{key:float(100*series.mean()) for key,series in contributions.items()},
            'fraction_failing_any_gate':float(np.mean(physical_gate<1)),
            'fraction_zero_gate':float(np.mean(physical_gate==0))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--policies',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    values={name:{version:attribute(a.native/version/(name+'.csv'),version)
                  for version in VERSIONS} for name in a.policies}
    atomic_json(a.out,{'units':'points on a 100-point scale','rule':'allocate 1-product(gates) equally over gate orderings; then condition linear deficits on the observed gate',
                       'interpretation':'exact accounting for submitted decisions; components may change jointly on another decision',
                       'policies':values})
    print(json.dumps(values,indent=1))


if __name__=='__main__':main()
