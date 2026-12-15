from netcheck import verify
from catalog import ROOT
import os,sys,json
node=verify()
assert any(d['node']==node for d in json.loads((ROOT/'receipts/probe-nodes.json').read_text()))
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
from catalog_pack import run
sys.path[:0]=[str(ROOT/'stage/runtime'/p) for p in ['deps','common','geometry','navsim2']]
sys.path.insert(0,str(ROOT/'stage/source/projects/SimEngine'))
run(sys.argv[1],ROOT/'receipts/packs')
