"""Index mapped junctions and adjacent-lane opportunities along recorded routes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import shapely
from shapely.ops import transform
from shapely.strtree import STRtree

from geometry import NAV, gpkg_geometry, load_log, read_db, road_map, save_json


road_map=lru_cache(maxsize=4)(road_map.__wrapped__)


@lru_cache(maxsize=4)
def junctions(location):
    path=next((NAV/'maps'/location).glob('*/map.gpkg'))
    with read_db(path) as db:
        projection=dict(db.execute('SELECT key,value FROM meta'))['projectedCoordSystem']
        projector=Transformer.from_crs('EPSG:4326',projection,always_xy=True)
        regions=[transform(projector.transform,gpkg_geometry(raw)).buffer(2.) for raw, in
                 db.execute('SELECT geom FROM intersections')]
    return STRtree(regions)


def adjacent_matches(frames, location, xy):
    road=road_map(location)
    w,x,y,z=np.asarray([frame['ego2global_rotation'] for frame in frames]).T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    offset=3.45*np.column_stack((-np.sin(yaw),np.cos(yaw)))
    points=shapely.points(np.concatenate((xy,xy+offset,xy-offset)))
    locations,lanes=road.lane_tree.query(points,predicate='intersects')
    center=defaultdict(set); sides=defaultdict(set); n=len(xy)
    for index,lane in zip(locations,lanes,strict=True):
        row=road.lane_rows[lane]
        (center if index<n else sides)[index%n].add((row.group,row.key))
    return np.asarray([index for index in sorted(center.keys()&sides.keys())
                       if any(group==other and key!=neighbor for group,key in center[index]
                              for other,neighbor in sides[index])],dtype=np.int64)


def scan_log(job):
    log,rows,adjacent=job
    frames=load_log(log)
    xy=np.asarray([f['ego2global_translation'][:2] for f in frames])
    location=rows[0]['map']
    if adjacent:
        matched=adjacent_matches(frames,location,xy)
    else:
        matched=np.unique(junctions(location).query(shapely.points(xy),predicate='intersects')[0])
    starts=np.asarray([row['index'] for row in rows])
    # Keep junctions that are still reachable during the 6.4-second label horizon.
    left=np.searchsorted(matched,starts+2)
    right=np.searchsorted(matched,starts+13,side='right')
    return [row for row,keep in zip(rows,right>left,strict=True) if keep]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,action='append',required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--adjacent-lanes',action='store_true')
    args=parser.parse_args()
    groups=defaultdict(list); seen=set()
    for filename in args.source:
        with filename.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row['token'] not in seen:
                    groups[row['log']].append(row)
                    seen.add(row['token'])
    temporary=args.output.with_suffix('.tmp')
    cities=Counter()
    jobs=((log,rows,args.adjacent_lanes) for log,rows in sorted(groups.items(),key=lambda item:item[1][0]['map']))
    with ProcessPoolExecutor(args.workers) as pool, temporary.open('w') as output:
        for batch in pool.map(scan_log,jobs,chunksize=4):
            for row in batch:
                cities[row['map']]+=1
                output.write(json.dumps(row,separators=(',',':'))+'\n')
    temporary.replace(args.output)
    kind='adjacent_lane_windows' if args.adjacent_lanes else 'junction_windows'
    save_json(args.output.with_suffix('.summary.json'),dict(status='PASS',source_windows=len(seen),
              by_city=cities,**{kind:sum(cities.values())}))
    print(f'{kind.upper()} {sum(cities.values())}/{len(seen)}',flush=True)


if __name__=='__main__':
    main()
