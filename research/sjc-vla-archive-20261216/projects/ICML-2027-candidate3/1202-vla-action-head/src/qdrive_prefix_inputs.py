"""Check and join the existing Qwen-Drive observation roster by NAVSIM token."""

from collections import Counter
import argparse
import json
from pathlib import Path
import sys

from vlm_extract import SPLITS, checked_document, digest, file_digest

TASK=Path(__file__).resolve().parents[1]
PROJECT=Path('/mnt/workspace/Qwen-Drive')
INTEGRATION=PROJECT/'1125-qwen_drive_integration'
BATCH=PROJECT/'1126-batch1-baseline'
VENDOR=INTEGRATION/'vendor/Qwen-Drive-1.0'
WEIGHTS=PROJECT/'weights/Qwen-Drive-1.0-4B'
PYTHON=INTEGRATION/'work/env/bin/python'
QUERIES=BATCH/'resources/nav-queries.json'
WEIGHT_SHA256='b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc'
REVISION='28484089a7cc8c335cf5089fb0745cf7c49b6eaa'
COMMIT='28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0'
SOURCE_MANIFEST=TASK/'cache/vlm-manifests'
STAGED=TASK/'cache/qdrive_prefix-manifests'
COUNTS=dict(TRAIN=85813,TUNE=17475,TEST=12146,NAVHARD=5912)
FIELDS=('token','log_name','raw_path','sensor_root','frame_index','synthetic','history_frame_tokens')


def load(path):
    return json.loads(Path(path).read_text())


def activate():
    paths=(BATCH/'code',INTEGRATION/'code',VENDOR/'src')
    sys.path[:0]=[str(p) for p in paths if str(p) not in sys.path]


def path_identities():
    weight_file=WEIGHTS/'model.safetensors'
    manifest=load(WEIGHTS/'manifest.json')
    row=next(r for r in manifest['files'] if r['path']==weight_file.name)
    recorded=load(BATCH/'resources/weight-check.json')
    if (manifest['revision']!=REVISION or recorded['revision']!=REVISION or row['lfs']['oid']!=WEIGHT_SHA256
        or recorded['sha256'][weight_file.name]!=WEIGHT_SHA256 or weight_file.stat().st_size!=row['size']
        or any(recorded['sha256'][name]!=file_digest(WEIGHTS/name) for name in ('config.json','tokenizer.json'))):
        raise ValueError('Packed VLM differs from previously hash-verified published weights')
    with weight_file.open('rb') as model:
        header=json.loads(model.read(int.from_bytes(model.read(8),'little')))
    names=set(header)-{'__metadata__'}
    if not names or any(not key.startswith('vlm.') for key in names):
        raise ValueError('Expected released VLM tensors only')
    return {'revision':REVISION,'source_commit':COMMIT,'weight_sha256':WEIGHT_SHA256,'weights':str(weight_file),
            'bytes':row['size'],'vlm_tensors':len(names),'weight_check':str(BATCH/'resources/weight-check.json'),
            'source_queries_sha256':file_digest(QUERIES)}


def prepare(output):
    query_data=QUERIES.read_bytes()
    qset=json.loads(query_data)
    by_split={split:{} for split in SPLITS}
    for query,item in qset.items():
        row={k:item[k] for k in FIELDS if k in item}
        for split in item['splits']:
            token=row['token']
            if token in by_split[split]:
                raise ValueError(f'Duplicated {split} token {token}')
            document=dict(row,split=split,query=query)
            if split=='NAVHARD':
                document.setdefault('synthetic',False)
            by_split[split][token]=document
    summary={}
    for split,index in by_split.items():
        old_data=(SOURCE_MANIFEST/f'{split}.json').read_bytes()
        old_rows=json.loads(old_data)['rows']
        if set(index)!={r['token'] for r in old_rows} or len(index)!=COUNTS[split]:
            raise ValueError(f'NAVSIM token population disagrees with Qwen-Drive for {split}')
        selected=[]
        for old in old_rows:
            row=index[old['token']]
            fields=('log_name','raw_path','sensor_root','frame_index') if split!='NAVHARD' else (
                    'log_name','history_frame_tokens','synthetic')
            if any(row[name]!=old[name] for name in fields):
                raise ValueError(f'Inputs conflict for {split}/{old["token"]}')
            selected.append(row)
        doc={'split':split,'rows':selected,'source_queries_sha256':digest(query_data),
             'original_manifest_sha256':digest(old_data)}
        path=output/f'{split}.json'
        summary[split]={'rows':len(selected),'sha256':checked_document(path,doc),
            'population_by_source':dict(Counter('synthetic' if row.get('synthetic') else 'original' for row in selected))}
    if summary['NAVHARD']['population_by_source']!={'original':450,'synthetic':5462}:
        raise ValueError('NAVHARD provenance is incomplete')
    result={'status':'PASS_QWEN_DRIVE_NATIVE_OBSERVATION_ROSTER','weights':path_identities(),'splits':summary,
            'unique_queries':len(qset),'navhard_groups':len(load(BATCH/'resources/navhard-mapping.json'))}
    checked_document(output/'INPUTS.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=STAGED,type=Path)
    prepare(parser.parse_args().output)
