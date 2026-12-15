"""Time CPU lane with recorded driver outputs, without device work or scoring."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import simulation as sim
from pathlib import Path
import pickle, json, cProfile,pstats,io
sim.warm()
ref=Path('runs/reference')
frames=pickle.loads(next((ref/'openscene_format/meta_datas').glob('*.pkl')).read_bytes())
rows=json.loads((ref/'proof.json').read_text())['rows']
class Offline:
 def send(self,msg):
    if msg[0]=='render':
        self.i=getattr(self,'i',-1)+1;self.returned=frames[self.i]['ego2global']
    if msg[0]=='frame' and self.i>=3:self.returned=rows[self.i-3]['track']
 def recv(self):return self.returned
sim.link=Offline();sim.cameras=list(frames[0]['cams'])
profile=cProfile.Profile();profile.enable()
sim.rollout('099625c7410d5f29','navtrain',frames[0]['log_name'],8,20261122,Path('work'),False)
profile.disable();pstats.Stats(profile).strip_dirs().sort_stats('cumtime').print_stats(32)
