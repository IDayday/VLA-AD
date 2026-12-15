import glob,json,os,pickle,sys
from pathlib import Path
import score_stream as scoring
from windows import future
import numpy as np
ver=int(sys.argv[1]);scoring.setup(ver)
top=Path('runs/reference')
scene=next(iter(pickle.loads((Path(os.environ['WORLDENGINE_ROOT'])/'data/sim_engine/scenarios/original/navtrain/chunks/099625c7410d5f29.pkl').read_bytes()).values()))
frames=pickle.load(open(glob.glob(str(top/'openscene_format/meta_datas/*'))[0],'rb'))
ref=json.load(open(f'runs/official-v{ver}/v{ver}.json'))['rows']
plans=json.loads((top/'plans.json').read_text())
tail=list(future(scene))
for i,(a,b) in enumerate(zip(frames,tail)):
 if set(a['anns']['track_tokens'])!=set(b['anns']['track_tokens']):print('mismatch',i)
r=[]
for p in plans[:8]:
 i=p['index']; window=frames[i-3:i+1]+tail[i+1:i+1+(10 if ver==1 else 8)]
 row,cost=scoring.score_one(window,p['poses']);r.append(row);print(i,cost)
rows=scoring.finish(r)
print('diff',[(a['score'],b['score']) for a,b in zip(rows,ref)])
Path(f'checks/lookahead-v{ver}.json').write_text(json.dumps(rows,indent=1))
