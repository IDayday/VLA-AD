"""Pure raw metadata, never previous policy trajectories, scores, or hard lists."""
from b22_common_v1 import *
import collections, concurrent.futures, pickle, resource

def one_log(job):
    path,rows=job
    with Path(path).open('rb') as f: frames=pickle.load(f)
    values=[]
    for row in rows:
        frame=frames[row['frame_index']]
        assert frame['token']==row['token']
        values.append((row['global_index'],int(frame['timestamp'])))
    return values

def main():
    begin=time.monotonic();cpu=time.process_time()
    meta=read(ROOT/'manifests/DATA_V2.json');logs=collections.defaultdict(list)
    for r in meta['rows']:logs[r['raw_path']].append(r)
    timestamps={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for j,values in enumerate(ex.map(one_log,sorted(logs.items()))):
            timestamps.update(values)
            if j%32==0:progress(j,len(logs),'b22_raw_neighbor_metadata')
    chains=collections.defaultdict(list)
    for r in meta['rows']:chains[(r['population'],r['log_name'])].append(r['global_index'])
    neighbors=[dict(previous=None,following=None,timestamp_us=timestamps[i]) for i in range(len(meta['rows']))]
    edges=[]
    for key,ids in chains.items():
        ids.sort(key=lambda i:timestamps[i]);assert len({timestamps[i] for i in ids})==len(ids)
        for before,after in zip(ids,ids[1:]):
            dt=(timestamps[after]-timestamps[before])/1e6
            assert dt>0
            if dt<.55:
                neighbors[after]['previous']=before;neighbors[before]['following']=after
                edges.append([before,after,dt])
    panel=read(ROOT/'manifests/LR_TUNE_PANEL_V1.json');selected=set(panel['indices'])
    assert all((a in selected)==(b in selected) for a,b,_ in edges if meta['rows'][a]['population']=='TUNE')
    children=resource.getrusage(resource.RUSAGE_CHILDREN)
    save(ROOT/'manifests/NEIGHBORS_V1.json',dict(status='FROZEN_ORIGINAL_METADATA_NEIGHBORS',time=stamp(),
         source=ref(ROOT/'manifests/DATA_V2.json'),neighbors=neighbors,edges=edges,
         official_gap_seconds=.55,raw_log_files=len(logs),rows=len(neighbors),LR_panel_closed_under_neighbors=True,
         no_policy_or_score_inputs=True,wall_seconds=time.monotonic()-begin,
         actual_CPU_seconds=time.process_time()-cpu+children.ru_utime+children.ru_stime,
         shared_metadata_but_each_route_necessary_cost_disclosed=True))
    progress(len(logs),len(logs),'b22_raw_neighbor_metadata')
    print('B22_ORIGINAL_NEIGHBORS_FROZEN',len(neighbors),len(edges),flush=True)

if __name__=='__main__':main()
