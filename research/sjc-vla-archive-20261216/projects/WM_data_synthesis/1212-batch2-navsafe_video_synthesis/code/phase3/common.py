"""Task-local paths, fixed quotas and interfaces for the third stage."""
import json,hashlib
from pathlib import Path
from collections import Counter
from geometry import save_json
TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'work/phase3'
REC=TASK/'records/phase3'
OLD=TASK/'work/extension/qualified-7000'
BASE=OLD/'preflight/combined'
SOURCE=BASE/'scenes-for-training.json'
RANK=TASK/'inputs/navsafe-ranking-7000.json'
GROUPS=[s.split() for s in ['R-1 R-2 R-3 R-4 I-2 C-3 V-6 C-1','I-3 C-7 V-8 I-1','C-2 V-2 V-1 C-5 C-4 C-8 V-10 V-9 V-3','C-10 V-11 V-4 C-6 C-9 V-7 V-5']]
GROUP={c:i for i,g in enumerate(GROUPS,1) for c in g}
def read(path):return json.loads(Path(path).read_text())
ORDER=[r['category'] for r in read(RANK)['ranking']]
assert set(ORDER)==GROUP.keys() and len(ORDER)==28
def tier(code):
    i=ORDER.index(code)
    return 0 if i<8 else 1 if i<20 else 2
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lines(path):
    with open(path) as f:
        for line in f:yield json.loads(line)
def emit(path,rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)
def banned():
    return set().union(*read(TASK/'records/source-inventory.json')['forbidden_sessions'].values())
def source_rows():
    seen=set((TASK/'records/rejected-source-tokens.txt').read_text().split())
    block=banned()
    for path in sorted((TASK/'inputs').glob('source-windows*.jsonl')):
        for r in lines(path):
            if r['session'] in block:raise ValueError('Excluded recording in source index')
            if r['token'] not in seen:
                seen.add(r['token'])
                yield r
