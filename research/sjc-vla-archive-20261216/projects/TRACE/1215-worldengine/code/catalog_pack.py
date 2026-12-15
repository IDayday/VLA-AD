"""Scan only hash-verified releases and write a small scene index with asset links."""
from catalog import ROOT,write
from pathlib import Path
import sys,json,os,pickle,re,collections,hashlib
from fetch import ok,rows,digest
def run(sha,out):
    row=next(r for r in rows if r['sha256']==sha)
    assert row['path'].endswith('all_scenarios.pkl') and ok(row)
    src=ROOT/'original'/row['path']
    assert digest(src)==sha
    section,name=row['path'].split('/')[-3:-1]
    split='navtest_failures' if name=='navtest_failures' else 'navtrain'
    candidates=json.loads((ROOT/'receipts'/f'{split}-configs.json').read_text())
    standard={t:k for k,x in candidates.items() for t in x['tokens']}
    with src.open('rb') as fp:cases=pickle.load(fp)
    ids={};bad=[];matches=collections.Counter()
    for key,scene in cases.items():
        assert scene['id']==key and re.fullmatch('[a-zA-Z0-9_.-]+',key)
        unit=scene['metadata'].get('digitaltwin_asset_id') or re.sub(r'-[0-9]{3}$','',key)
        token=re.sub(r'-[0-9]{3}$','',key).split('-')[-1]
        kind='exact' if unit in candidates else ('via_config' if token in standard else 'missing')
        matches[kind]+=1
        n=scene['log_length'];m=scene['metadata']
        cameras=len(scene.get('cameras',{}))
        missing=sorted({'object_track','metadata','cameras','map_features','dynamic_map_states','map','base_timestamp'}-scene.keys())
        if missing or n<12 or cameras!=8 or kind=='missing' or len(m.get('openscene_data_infos_dict',{}))!=n:
            bad.append(dict(case=key,missing=missing,frames=n,views=cameras,asset=kind,metadata=len(m.get('openscene_data_infos_dict',{}))))
        ids[key]=dict(asset=unit if kind=='exact' else standard.get(token),length=n,cameras=cameras,anchor=token)
    data=dict(source=row['path'],sha256=sha,count=len(cases),matches=dict(matches),issues=bad,ids=ids)
    write(out/(section+'--'+name+'.json'),data)
    print(name,len(cases),dict(matches),'issues',len(bad),bad[:1],flush=True)
if __name__=='__main__':
    run(sys.argv[1],ROOT/'receipts/packs')
