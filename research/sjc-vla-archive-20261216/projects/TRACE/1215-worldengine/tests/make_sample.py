from pathlib import Path
import json,pickle
tests=json.loads(Path('tests/sample.json').read_text());plain=[];cached=[]
for r in tests:
    i=r['frame_index'];path=r['raw_path']
    with open(path,'rb') as f:frames=pickle.load(f)
    x=frames[i];assert x['token']==r['token']
    poses=[[max(1,float(x['ego_dynamic_state'][0]))*j*.5,0,0] for j in range(1,9)]
    row=dict(kind='original',token=r['token'],index=i,metadata=path,poses=poses)
    plain.append(row);cached.append(dict(**row,cache_v1=r['metric_cache'],cache_v2=str(Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/metric_cache_v2')/r['log_name']/'unknown'/r['token']/'metric_cache.pkl')))
for name,data in [('raw',plain),('cached',cached)]:Path(f'tests/{name}.json').write_text(json.dumps(data))
