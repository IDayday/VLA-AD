"""Freeze common ReCogDrive and Qwen-Drive experiment panels in existing token order."""

import argparse
from pathlib import Path

from qdrive_prefix_inputs import STAGED,TASK,load
from vlm_extract import checked_document,file_digest

BANK=TASK/'cache/clean_bank'
EVIDENCE=TASK/'evidence/native/tune-panels'
PANELS=TASK/'cache/qdrive_prefix-panels'
SPECS={
    'TRAIN-4k':('TRAIN',4000,BANK/'TRAIN-4k.json'),
    'TRAIN-20k':('TRAIN',20000,BANK/'TRAIN-20k.json'),
    'TUNE-dev':('TUNE',1577,BANK/'TUNE-dev.json'),
    'TUNE-confirmation':('TUNE',15859,BANK/'TUNE-confirmation/panel.json'),
    'TEST':('TEST',12146,None),
    'NAVHARD':('NAVHARD',5912,None),
}


def prepare(output):
    sets={}
    manifests={split:load(STAGED/f'{split}.json') for split in ('TRAIN','TUNE','TEST','NAVHARD')}
    for name,(split,count,source) in SPECS.items():
        manifest=manifests[split]
        map_rows={row['token']:row for row in manifest['rows']}
        old=load(source) if source is not None else {'tokens':list(map_rows),'split':split}
        tokens=old['tokens']
        if old['split']!=split or len(set(tokens))!=count or len(tokens)!=count or set(tokens)-map_rows.keys():
            raise ValueError(f'Incorrect frozen panel {name}')
        sets[name]={'panel':name,'split':split,'tokens':tokens,
                    'qwen_manifest_sha256':file_digest(STAGED/f'{split}.json'),
                    'original_manifest_sha256':manifest['original_manifest_sha256'],
                    'source_panel':str(source) if source is not None else None,
                    'source_panel_sha256':file_digest(source) if source is not None else None,
                    'supervision_files_allowed':split in ('TRAIN','TUNE')}
    if sets['TRAIN-20k']['tokens'][:4000]!=sets['TRAIN-4k']['tokens']:
        raise ValueError('The frozen clean 4k must be the first 4k of 20k')
    dev=load(EVIDENCE/'dev.json')
    conf=load(EVIDENCE/'confirmation.json')
    if (sets['TUNE-dev']['tokens']!=dev['tokens'] or sets['TUNE-confirmation']['tokens']!=conf['tokens'] or
        load(BANK/'TUNE-confirmation/panel.json')['parent_panel_sha256']!=file_digest(EVIDENCE/'confirmation.json')
        or set(dev['tokens'])&set(conf['tokens']) or set(dev['source_recordings'])&set(conf['source_recordings'])):
        raise ValueError('TUNE confirmation is not the frozen independent panel')
    panel_meta={}
    for name,panel in sets.items():
        namepath=output/f'{name}.json'
        panel_meta[name]={'count':len(panel['tokens']),'sha256':checked_document(namepath,panel),
                          'split':panel['split'],'same_token_order':True}
    payload={'status':'PASS_BACKBONE_PAIRED_PANELS','panels':panel_meta,
        'dev_source_recordings':len(dev['source_recordings']),'confirmation_source_recordings':len(conf['source_recordings']),
        'tune_not_in_either':len(manifests['TUNE']['rows'])-len(dev['tokens'])-len(conf['tokens']),
        'tune_panel_overlap':0}
    checked_document(output/'PANELS.json',payload)
    print(payload,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PANELS)
    prepare(p.parse_args().output)
