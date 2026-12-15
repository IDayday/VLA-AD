from pathlib import Path
import json,pickle,zipfile,cProfile,pstats,time
import score_stream as s
s.setup(2)
with zipfile.ZipFile('runs/final-dsw/02-lanes4/76768687ffad553b/samples.zip') as z:
    d=pickle.loads(z.read('context.pkl'))
ws=d['windows'];traj=d['run']['plans']
for i in range(2):
    print('warm',s.score_one(ws[i],traj[i])[1])
p=cProfile.Profile();p.enable()
for i in range(2,6):print(i,s.score_one(ws[i],traj[i])[1])
p.disable()
pstats.Stats(p).strip_dirs().sort_stats('cumtime').print_stats(40)
