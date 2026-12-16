"""Identical SGDrive backbone, inputs and DDIM stream. Change only the deployed selector."""
import contextlib,sys
with contextlib.redirect_stdout(sys.stderr):
 import sgdrive_server as base
 from deploy_refiner import Live
 assert sys.argv[1:]==['rl']
 assert base.torch.cuda.device_count()==1
 base.torch.cuda.set_device(0)
 base.predict=Live(base.predict)
 print('SGDriveRefiner ready reward_dual / research_v15/heads.pt',flush=True)
base.main('rl')
