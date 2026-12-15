"""A verified asset unit is counted only after complete extraction and readback."""
import datetime,hashlib,json,os,sys
from pathlib import Path
from catalog import ROOT,write
def summarize(selected=None):
    sp={}
    files=json.loads((ROOT/'receipts/selected.json').read_text())
    if selected is not None:
        files=[i for i in files if i['sha256'] in selected]
        if len(files)!=len(selected):raise ValueError('unknown source SHA')
    sources={i['sha256']:i for i in files}
    sources_total=sum(i['size'] for i in files);received=0;archive=0;expanded=0;flags=[];extras={}
    for key in ['navtrain','navtest','navtest_failures']:
        cfg=json.loads((ROOT/'receipts'/f'{key}-configs.json').read_text())
        sp[key]=dict(configs=len(cfg),eligible=sum(len(r['tokens']) for r in cfg.values()),units=set(),mapped=set(),unknown=set(),missing_files=[],parts=0,complete_units=0)
    published=json.loads((ROOT/'receipts/packs/original--navtest_failures.json').read_text())['ids']
    embedded={v['asset']:v['anchor'] for v in published.values()}
    facts=json.loads((ROOT/'receipts/failure-embedding.json').read_text())
    assert len(embedded)==facts['units']==288 and not facts['errors']
    for sha,row in sources.items():
        if not (ROOT/f'receipts/downloads/{sha}.json').exists():continue
        received+=row['size']
        pk=ROOT/f'receipts/extracted/{sha}.json'
        if not pk.exists():continue
        entry=json.loads(pk.read_text());assert entry['verified'] and entry['sha256']==sha
        archive+=row['size'];expanded+=entry['bytes']
        if '/assets/part' not in entry['source']:continue
        split=entry['source'].split('/')[3]
        c=sp[split]
        if split not in extras:extras[split]=json.loads((ROOT/f'receipts/{split}-configs.json').read_text())
        c['parts']+=1
        for unit in entry['units']:
            if unit in c['units']:flags.append((split,unit,'duplicated'))
            c['units'].add(unit)
            if unit not in extras[split]:
                c['unknown'].add(unit);continue
            prefix=f'data/sim_engine/assets/{split}/assets/{unit}/'
            required=[f'background/{unit}.ckpt']
            if split=='navtest_failures':
                required+=['road_height_map/road_height_map.npy','road_height_map/sim2.json','road_height_map/road_height_map_preview.png']
            else:required.append('video_scene_dict.pkl')
            if not all(prefix+suffix in entry['files'] for suffix in required):
                c['missing_files'].append(unit);continue
            c['complete_units']+=1
            if split=='navtest_failures':
                if unit in embedded:c['mapped'].add(embedded[unit])
            else:c['mapped'].update(extras[split][unit]['tokens'])
    for key,c in sp.items():
        c['unknown']=sorted(c['unknown']);c['units']=len(c['units']);c['mapped']=len(c['mapped'])
    return dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),expected_bytes=sources_total,verified_source_bytes=received,staged_source_bytes=archive,expanded_bytes=expanded,coverage=sp,issues=flags)
if __name__=='__main__':
    d=summarize();write(ROOT/'receipts/current.json',d);print(json.dumps(d,indent=1))
