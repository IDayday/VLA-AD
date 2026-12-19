from pathlib import Path
import json,gzip,sys
from collections import Counter
def report19(folder):
    a=[json.load(gzip.open(p))for p in sorted(Path(folder).glob('*.json.gz'))]
    print(folder,len(a))
    print('before',Counter(n for r in a for n in set(r['before'])))
    print('after',Counter(n for r in a for n in {l['mode']for l in r['labels']}))
    print('labels',Counter(l['mode'] for r in a for l in r['labels']))
    print('fail',sum((Counter(r.get('why',{})) for r in a),Counter()))
    print('types',Counter(l['btype'] for r in a for l in r['labels']))
    print('maxerr',max((r.get('err',0) for r in a),default=0))
if __name__=='__main__':
    for f in sys.argv[1:]:report19(f)
