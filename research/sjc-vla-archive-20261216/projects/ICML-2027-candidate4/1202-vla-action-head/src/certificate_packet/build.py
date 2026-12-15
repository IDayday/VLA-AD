"""Assemble the certificate inputs and solver-free verifier for the anonymous supplementary artifact."""
import argparse
import ast
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;SRC=HERE.parent;TASK=SRC.parent
sys.path.insert(0,str(SRC))
from adaptive_metric_data import MENU, embed, load_design
from features_pack import sha
from executable_witness_verify import load_primary
from kinematic_cell_verify import old_proofs, stream
from smooth_choice_physical import load_corpus, observations

ROOT=TASK/'results/physical-certificate-artifact'; PROOFS=TASK/'runtime/kinematic-cell'; EXEC=TASK/'runtime/witness-native-replay/all'

def read(p):return json.loads(p.read_bytes())

def portable_algebra():
    header='import numpy as np\nLD=np.longdouble\nTHRESHOLD=.15\nLOSSES=("all_edge_softplus","hard16_softplus","hard16_regression")\n'
    parts=[]
    for name,want in [('adaptive_metric_data',{'box','edges'}),('smooth_choice_verify',{'Objective','sigmoid'}),('kinematic_cell_verify',{'VEL','physical_system','verified_bound','multipliers','expanded_box'})]:
        source=(SRC/(name+'.py')).read_text();module=ast.parse(source)
        for n in module.body:
            name=(n.targets[0].id if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) else getattr(n,'name',None))
            if name in want:parts.append(ast.get_source_segment(source,n))
    return header+'\n\n'+'\n\n'.join(parts)+'\n'

def compress(p,rows):
    with gzip.open(p,'wt',compresslevel=4) as out:
        for r in rows:out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')

def build(smoke=False):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    ROOT.mkdir(parents=True,exist_ok=True);dst=ROOT/('smoke' if smoke else 'full')
    if dst.exists():raise FileExistsError(dst)
    upper=PROOFS/'upper/panel-2048';f=upper/'verified.jsonl.gz';sp=read(upper/'complete.json')
    if sha(f)!=sp['verified_sha256']:raise ValueError('Changed complete upper witness stream')
    jobs,_=load_design();persist=read(EXEC/'scenes.json');execution=read(EXEC/'complete.json');cmd=read(EXEC/'prepared.json')
    if sha(EXEC/'scenes.json')!=cmd['rows_sha256']:raise ValueError('Execution cohort mismatch')
    docs={r['row']:i for i,r in enumerate(persist)}
    if smoke:
        sample=[next(r['row'] for r in persist if r['protocols'][v]['certified']) for v in ('v1','v2')]+[jobs[0]['row'],jobs[-1]['row']];jobs=[j for j in jobs if j['row'] in sample]
    wanted={j['row'] for j in jobs};older=old_proofs(wanted);upp={r['row']:r for r in stream(f) if r['row'] in wanted};new={}
    for i in range(16):
        folder=PROOFS/'lower/panel-2048'/f'group-{i:02d}';raw=folder/'proofs.jsonl.gz'
        if sha(raw)!=read(folder/'solve.json')['proofs_sha256']:raise ValueError('Changed lower proof')
        new.update({(r['row'],r['protocol']):r for r in stream(raw) if r['row'] in wanted})
    if len(upp)!=len(jobs) or len(new)!=2*len(jobs):raise ValueError('Incomplete physical proofs')
    with np.load(MENU/'BANK.npz') as a:bank=a['poses'];bank_points=embed(bank)
    actor,_=load_primary();corpus,positions,_,_=load_corpus(jobs);hidden=[]
    layer=actor.control[-1][-1];hook=layer.register_forward_pre_hook(lambda mod,args:hidden.append(args[0].detach().numpy()[0].copy()))
    try:
        with torch.inference_mode():
            for pos in positions:actor(*observations(corpus,np.array([pos])))
    finally:hook.remove()
    hidden=np.concatenate([np.asarray(hidden),np.ones((len(jobs),8,1),np.float32)],-1)
    returns=[]
    for vi,(v,field) in enumerate([('v1','score'),('v2','score_no_ec')]):
        p=EXEC/v;receipt=read(p/'complete.json')
        if sha(p/'complete.json')!=execution['native_receipts'][v] or sha(p/'metrics.npy')!=receipt['files_sha256']['metrics.npy']:raise ValueError('Changed native result')
        raw=np.load(p/'metrics.npy')[:,:,receipt['metric_names'].index(field)];indices=[docs[j['row']] for j in jobs];returns.append(raw[indices,4*vi:4*vi+4]*100.)
    raw=np.stack(returns,-1)
    arrays={'tokens':np.asarray([j['token'] for j in jobs]),'recordings':np.asarray([j['session'] for j in jobs]),'ids':np.stack([j['ids'] for j in jobs]),'eligible_menu_poses':bank,
            'bank_points':bank_points,'scores':np.array([[j['scores'][v] for v in ('v1','v2')] for j in jobs]).transpose(0,2,1), 'prelinear':hidden,
            'aux':np.array(corpus['aux'][positions]),'witness_returns':raw[:,[0,2]],'nearest_returns':raw[:,[1,3]]}
    actions=np.load(EXEC/'commands.npz'); arrays['witness_and_nearest_poses']=actions['poses'][[docs[j['row']] for j in jobs]];actions.close()
    sources={f.name:sha(f) for f in (SRC/'kinematic_cell_verify.py',SRC/'kinematic_upper_math.py',SRC/'smooth_choice_verify.py',SRC/'adaptive_metric_data.py')}
    with TemporaryDirectory(dir=ROOT,prefix='.artifact-') as tmp:
        stage=Path(tmp)/'files';stage.mkdir();np.savez_compressed(stage/'inputs.npz',**arrays)
        shutil.copyfile(HERE/'verify.py',stage/'verify.py');shutil.copyfile(SRC/'kinematic_upper_math.py',stage/'interval_witness.py');(stage/'portable_algebra.py').write_text(portable_algebra())
        groups=[[] for _ in range(min(16,len(jobs)))]; shards=[]
        for i,j in enumerate(jobs):
            k=j['row'];u=upp[k]
            if sha_bytes(hidden[i])!=u['rank_certificate']['H_augmented_f32_sha256']:raise ValueError('Stored pre-linear features differ from the signed FP32 model')
            row={'index':i,'rank':u['rank_certificate'],'versions':{}}
            for v in ('v1','v2'):
                low,old=new[k,v],older[k,v];prot=u['protocols'][v];cells={e['index']:e for e in old['high_cells']};hard=low['hard_edges']
                if hard!=prot['hard_edges'] or hard!=old['hard_edges']:raise ValueError('Different actual comparison objective')
                row['versions'][v]={'hard_edges':hard,'cells':[{'index':e['index'],'box':cells.get(e['index'],old['global']),'physical':e} for e in low['cells']],
                                    'upper':prot['Ureal'],'U_logits':prot['U_witness']['logits_u32'],'R_logits':prot['R_witness']['logits_u32']}
            groups[i%len(groups)].append(row)
        for i,group in enumerate(groups):
            name=f'proof-{i:02}.jsonl.gz';compress(stage/name,group);shards.append(name)
        shutil.copyfile(HERE/'README.txt',stage/'README.txt');names=sorted(x.name for x in stage.iterdir());(stage/'manifest.json').write_text(json.dumps({'n':len(jobs),'shards':shards,'sha256':{name:sha(stage/name) for name in names},'original_verifiers_sha256':sources},indent=2)+'\n');stage.rename(dst)
    return dst

def sha_bytes(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f4').tobytes()).hexdigest()

def run(smoke,workers):
    folder=build(smoke); env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    output=subprocess.check_output([sys.executable,'-B',str(folder/'verify.py'),'--workers',str(workers)],env=env);result=json.loads(output)
    if not smoke:
        for v,wide,tight in [('v1',125,384),('v2',78,368)]:
            q=result[v]
            if (q['reachable'],q['coordinate_box_exclusions'],q['physical_exclusions'])!=(2048,wide,tight):raise ValueError('Portable replay disagrees with the original counts')
        z=ROOT/'physical-witnesses-and-verifier.zip'
        with ZipFile(z,'x',ZIP_DEFLATED,compresslevel=3) as arch:
            for f in sorted(folder.iterdir()):arch.write(f,f.name)
        with ZipFile(z) as arch:
            if arch.testzip() is not None:raise ValueError('Corrupt portable zip')
    envelope={'status':'PORTABLE_CERTIFICATE_VERIFIER_REPRODUCED','smoke':smoke,'counts':result,'manifest_sha256':sha(folder/'manifest.json')}
    if not smoke:envelope.update(zip_sha256=sha(z),zip_bytes=z.stat().st_size)
    dest=ROOT/('smoke.json' if smoke else 'complete.json');dest.write_text(json.dumps(envelope,indent=2)+'\n');print(envelope,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=1);a=p.parse_args();run(a.smoke,a.workers)
