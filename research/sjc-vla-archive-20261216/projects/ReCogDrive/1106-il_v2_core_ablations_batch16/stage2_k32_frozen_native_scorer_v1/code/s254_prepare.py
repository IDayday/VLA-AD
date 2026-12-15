from s254_common import *
def main():
 cfg,base,pred,e0=sources();ROOT.joinpath('provenance').mkdir(exist_ok=True)
 checks=[]
 for label,entry in [('A3',base['auxiliary']),('F4',base['scorer']),('config',base['config']),('feedback',base['feedback']),('prediction',pred['result'])]:
  assert sha(entry['path'])==entry['sha256'],label;checks.append(dict(label=label,**entry))
 init=read(Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal/INITIALIZATION.json')
 assert sha(init['native_DrivoR']['path'])==init['native_DrivoR']['sha256']
 atomic(ROOT/'resources/SOURCES.json',dict(status='FROZEN_S254_SAME_A_NATIVE_E0_SOURCES',time=stamp(),config=str(CONFIG),E0=ref(e0),checks=checks,
  initialization=init,prediction=pred,training_updates=0,comparison='same A3 E4, same 33 candidates, change F E4 to native E0 only',raw_scoring_weights=[10,13,6,14,15,2]))
 print('S254_SOURCE_IDENTITY_PASS',flush=True)
if __name__=='__main__':main()
