"""Authorize only already-bound production CPU tasks scoped by explicit instance id."""
import os,sys,json,time
from pathlib import Path
from netcheck import verify
from nodes import base
from catalog import ROOT
assert Path.cwd()==ROOT
node=verify()
now=json.loads((base/'nodes'/node/'HELLO.json').read_text())
approved=json.loads((ROOT/'receipts/probe-nodes.json').read_text())
if not any(x['node']==node and x['job']==now['instance_id'] and x['fingerprint']==now['fingerprint'] and x['session']==now['session'] for x in approved):
    raise SystemExit('instance not approved or worker session has changed')
assert sys.argv[1] in ['build','net']
print('CPU',node,os.environ['COMPUTE_POOL_CPU_IDS'],flush=True)
os.environ['CUDA_VISIBLE_DEVICES']=''
if sys.argv[1]=='build':
    os.execv('/bin/bash',['/bin/bash',str(ROOT/'code/build.sh'),*sys.argv[2:]])
else:
    os.execv(sys.executable,[sys.executable,'-u','-B',str(ROOT/'code/ranges.py'),*sys.argv[2:]])
