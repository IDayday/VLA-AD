"""Verify exact original camera paths, frame time, and role coverage for the spatial pilot."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle

from capture import CAMERAS, ROOT, bind, prepare, stable


def check(log_and_views):
    log,views=log_and_views
    with Path(log).open('rb') as f:
        history=pickle.load(f)
    evidence=[]
    for row in views:
        i=row['frame_index']
        current=history[i]
        times=[int(v['timestamp']) for v in history[i-3:i+1]]
        if (current['token']!=row['token'] or len(times)!=4 or any(y<=x for x,y in zip(times,times[1:]))):
            raise ValueError('Camera sample and source frame time do not align')
        images={}
        for camera in CAMERAS.values():
            loc=Path(current['cams'][camera]['data_path'])
            if loc.parent.name!=camera or not (Path(row['sensor_root'])/loc).is_file():
                raise ValueError('The corresponding real physical current view is absent')
            provided=[int(current['cams'][camera][k]) for k in ('timestamp','timestamp_us') if k in current['cams'][camera]]
            images[camera]={'current_frame_path':str(loc),'sensor_timestamp_us':provided[0] if provided else None}
        evidence.append({'token':row['token'],'row_time_us':times[-1],'four_raw_frame_time_us':times,'images':images})
    return evidence


def main():
    source=prepare()
    logs=defaultdict(list)
    for row in source['rows']:
        logs[row['raw_path']].append(row)
    with ThreadPoolExecutor(6) as executor:
        per_recording=list(executor.map(check,logs.items()))
    table=sorted([row for one in per_recording for row in one],key=lambda v:v['token'])
    if len({p['token'] for p in table})!=len(source['rows']):
        raise ValueError('Missing true source image exposure in the camera plan')
    captures=sum(v['sensor_timestamp_us'] is not None for row in table for v in row['images'].values())
    stable(ROOT/'camera-binding.json',{'source':bind(ROOT/'roster.json'),'count':len(table),'physical_view_assets':3*len(table),
          'independent_per_camera_microsecond_timestamps':captures,'nominal_native_current_frame_offset_us':0,
          'scope':'Individual camera clock is absent from the published NAVTRAIN calibration; global original frame timestamp and exact real file binding are retained.',
          'rows':table})
    print(len(table),3*len(table),captures,flush=True)


if __name__=='__main__':
    main()
