import json,pickle,os,numpy as np
from pathlib import Path
root=Path(json.load(open('receipts/staging.json'))['root'])
pack=root/'data/sim_engine/scenarios/original/navtest_failures/all_scenarios.pkl'
catalog=json.load(open('receipts/packs/original--navtest_failures.json'))['ids']
configs=json.load(open('receipts/navtest_failures-configs.json'))
with pack.open('rb') as fp:scenes=pickle.load(fp)
assert set(catalog)==set(scenes)
keys=set();ids=set();errors=[]
for name,item in scenes.items():
    m=item['metadata'];unit=catalog[name]['asset'];token=catalog[name]['anchor']
    if unit not in configs or token not in configs[unit]['tokens']:errors.append((name,'token'));continue
    transforms=np.asarray(m.get('digitaltwin_ego2globals',[]))
    if (len(item['cameras'])!=8 or transforms.ndim!=3 or transforms.shape[1:]!=(4,4)
        or not np.isfinite(transforms).all() or not len(transforms)
        or len(m['openscene_data_infos_dict'])!=item['log_length']):errors.append((name,'inputs'));continue
    keys.add(unit);ids.add(token)
data=dict(records=len(scenes),units=len(keys),tokens=len(ids),errors=errors,unreferenced=sorted(set(configs)-keys))
print(str(data)[:490])
Path('receipts/failure-embedding.json').write_text(json.dumps(data,indent=1))
