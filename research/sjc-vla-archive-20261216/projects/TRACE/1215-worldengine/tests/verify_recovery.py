from pathlib import Path
import sys,pickle,json,hashlib
sys.path[:0]=['stage/runtime/geometry','code']
from catalog import write
from PIL import Image
results=json.loads(next(Path('receipts/scenes').glob('c30db4860*.json')).read_text())
errors={row['token'] for f in Path('receipts/diagnoses/navtest-part002-v1').glob('2021.*.json')
        for row in json.loads(f.read_text())['errors']}
recovered={t:r['nuplan_recovered_frames'] for t,r in results['files'].items() if r.get('nuplan_recovered_frames')}
assert errors==recovered.keys() and len(errors)==23 and results['built']==774
unique={r['token'] for items in recovered.values() for r in items}
dts=[]
for t,extra in recovered.items():
    assert all(r['commands_agree'] for r in extra)
    file=Path('work/build/navtest')/results['part']/'chunks'/(t+'.pkl')
    payload=file.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==results['files'][t]['sha256']
    meta=next(iter(pickle.loads(payload).values()))['metadata']
    frames=list(meta['openscene_data_infos_dict'].values())
    assert frames[3]['token']==t and [r['token'] for r in frames]==meta['nuplan_lidar_pc_tokens']
    dts.extend([b['timestamp']-a['timestamp'] for a,b in zip(frames,frames[1:])])
assert min(dts)>450000 and max(dts)<550000
root=Path('work/check-frame-render')
run=json.loads((root/'complete.json').read_text())
frames=pickle.loads(next((root/'openscene_format/meta_datas').glob('*.pkl')).read_bytes())
extra=[f['we_simulation_frame'] for f in frames if 'we_simulation_frame' in f]
assert len(extra)==1 and extra[0]['token'] in unique
for f in frames:
    for r in f['cams'].values():
        with Image.open(root/'openscene_format/sensor_blobs'/r['data_path']) as image:
            image.verify()
counts={v:json.loads(Path('work/check-frame-scores/v'+v+'.json').read_text()) for v in ('1','2')}
assert counts['1']['count']==3 and counts['2']['count']==5 and len(counts['2']['adjacent'])==4
record=dict(recovered_clips=len(errors),missing_frames=sorted(unique),min_dt_us=min(dts),max_dt_us=max(dts),
            replay=run['scene'],extra=extra,images=run['images'],device=run['device'],
            windows={k:v['count'] for k,v in counts.items()},ec_pairs=len(counts['2']['adjacent']))
print(record)
write('receipts/diagnoses/frame-render.json',record)
