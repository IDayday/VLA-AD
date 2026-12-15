"""Official NAVSIM scoring for the frozen Qwen heads with lossless NavHard token publication."""
import argparse
import csv
import gzip
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import infer_policies
import score_navsim as native
import score_policies as official
from features_data import TASK
from features_pack import sha
from qwen_final_evaluation import (BINDING_SHA, ROOT, corpus_identity, frozen, local, read, resource_table,
                                   staged, store, world_binding)


def evaluate_exact(args):
    """Recover original symbols before the registered writer's legacy U16 restriction."""
    declared_inputs=official.inputs; unmodified=official.write_array; runtime=official.native.runtime
    resolved=args.output.resolve(); seen={}
    def exact_inputs(spec,cohort):
        tokens,plans,provenance=declared_inputs(spec,cohort)
        seen['tokens']=tokens
        return tokens,plans,provenance
    def write_array(path,values):
        path=Path(path).resolve()
        if path==resolved/'tokens.npy':
            tokens=seen.get('tokens')
            if not tokens or not np.array_equal(values,np.asarray(tokens,dtype='U16')):
                raise ValueError('Native token writer did not receive the expected ordered prediction roster')
            values=np.asarray(tokens,dtype=str)
        return unmodified(path,values)
    def isolate_runtime(path, version, navhard):
        namespace=f'qwen-final-{args.protocol}-{resolved.parent.name}'
        return runtime(Path(path).with_name(namespace),version,navhard)
    with (patch.object(official,'inputs',exact_inputs),patch.object(official,'write_array',write_array),
          patch.object(official.native,'runtime',isolate_runtime),open(os.devnull,'w') as muted,redirect_stdout(muted)):
        official.evaluate(args)
    if not seen.get('tokens'):
        raise ValueError('The official evaluator never bound the exact native tokens')


def check_output(output,protocol,split,tokens,forecast_meta,*,smoke):
    info=read(output/'complete.json'); seen=np.load(output/'tokens.npy',allow_pickle=False)
    groups=None
    if protocol=='navhard':
        group_count=len(native.load_mapping(native.HARD_MAPPING.read_bytes(),dict.fromkeys(tokens),world_binding(split)))
        groups=1 if smoke else 225
        if group_count!=groups or info['hard_mapping_sha256']!=sha(native.HARD_MAPPING):
            raise ValueError('Exact NavHard two-stage mapping changed')
    if ((info['status'],info['protocol'],info['split'],info['scenes'],info['full_split_count'],info['full_split_covered'],
         info['groups'],info['binding_sha256'],info['source_sha256']) != (
           'smoke' if smoke else 'complete',protocol,split,len(tokens),native.COUNT[split],not smoke,groups,BINDING_SHA,sha(TASK/'src/score_policies.py'))
            or list(seen)!=sorted(tokens) or seen.dtype.kind!='U' or sha(output/'tokens.npy')!=info['tokens_sha256']
            or set(info['predictions'])!=set(forecast_meta) or set(info['models'])!=set(forecast_meta)):
        raise ValueError('Native scorer output altered coverage, model roster or full scene key representation')
    if protocol!='navhard':
        parity=info['singleton_max_error_by_metric']
        if not parity or not info['singleton_verified_scenes'] or max(parity.values())>=1e-6:
            raise ValueError('Missing native per-scene singleton parity proof')
    for path,d in info['dependency_files_sha256'].items():
        if sha(Path(path))!=d: raise ValueError('Official scoring dependency changed')
    for name,item in forecast_meta.items():
        entry=info['predictions'][name]
        if (entry['file'],entry['sha256'],entry['source_scene_count'])!=(item['path'],item['sha256'],len(tokens)):
            raise ValueError('Official score was created for a different set of trajectories')
        p=output/name/'per-scene.csv.gz'; proof=info['models'][name]
        if sha(p)!=proof['files_sha256']['per-scene.csv.gz']:
            raise ValueError('Official scene output was altered')
        with gzip.open(p,'rt',newline='') as stream:
            table=csv.DictReader(stream); scene_keys=[]; counts={key:0 for key in proof['metric_counts']}
            for row in table:
                scene_keys.append(row['token'])
                if not smoke:
                    for key in counts: counts[key]+=bool(row[key])
        if scene_keys!=sorted(tokens) or ('weight' in table.fieldnames)!=(protocol=='navhard'):
            raise ValueError(f'Official {protocol} row keys or second-stage weights are missing')
        if not smoke and counts!=proof['metric_counts']:
            raise ValueError('Native individual metric denominators differ from the retained rows')
        if protocol!='v1':
            path=output/name/'states.npy'; replay=np.load(path,mmap_mode='r',allow_pickle=False)
            if replay.shape[0]!=len(tokens) or replay.ndim!=3 or sha(path)!=proof['files_sha256']['states.npy']:
                raise ValueError('Qwen trajectories are missing matched per-model official simulation states')
    return {'official_receipt_sha256':sha(output/'complete.json'),'native_tokens_sha256':sha(output/'tokens.npy'),
            'protocol':protocol,'split':split,'scenes':len(tokens),'groups':groups,'policies':len(forecast_meta),
            'full_split_covered':not smoke,'key_lengths':{str(n):sum(len(t)==n for t in tokens) for n in sorted(set(map(len,tokens)))},
            'scoring_source_sha256':sha(TASK/'src/score_policies.py'),'write_adapter_sha256':sha(Path(__file__)),
            'singleton_verified_scenes':info['singleton_verified_scenes'],'singleton_max_error_by_metric':info['singleton_max_error_by_metric'],
            'worker_seconds':info['worker_seconds'],'elapsed_s':info['elapsed_s'],'read_qwen_test_values_for_smoke':False}


def run(args):
    root=local(args.root); models,groups=frozen(root); v=args.protocol; split='NAVHARD' if v=='navhard' else 'TEST'
    base=root/'inference'/split; inf=read(base/'complete.json'); official_tokens=sorted(world_binding(split))
    expected={item['name']:item for item in models}
    if ((inf['status'],inf['split'],inf['binding_sha256'],inf['inference_source_sha256'],inf['scenes'],inf['groups']) != (
            'inferred_observation_only',split,BINDING_SHA,sha(TASK/'src/infer_policies.py'),len(official_tokens),groups)
            or set(inf['models'])!=set(expected)):
        raise ValueError('Do not score outputs absent a complete official frozen input receipt')
    forecasts=inf['models']
    for name,item in forecasts.items():
        expected_path=base/'plans'/name/f'{split}-plans.json'
        if (item['path'],item['sha256'],item['state_sha256'],item['count'])!=(str(expected_path),sha(expected_path),expected[name]['sha256'],len(official_tokens)):
            raise ValueError('Qwen plans no longer identify the frozen full input')
    dest=root/'scores'/v
    with staged(dest) as temp:
        opts=SimpleNamespace(protocol=v,split=split,output=temp/'native',smoke=False,panel=None,
                  verify_scenes=4,workers=args.workers,predictions=[f'{name}={p["path"]}' for name,p in forecasts.items()])
        evaluate_exact(opts)
        evidence=check_output(temp/'native',v,split,official_tokens,forecasts,smoke=False)
        store(temp/'complete.json',{'status':'official_qwen_frozen_full',**evidence,'groups_freeze':groups,
            'inference_receipt_sha256':sha(base/'complete.json'),'predictions':forecasts})
    print(f'Accepted scorer identity and complete denominators for {v} ({len(expected)} Qwen heads)',flush=True)


def smoke(args):
    output=local(args.output); rows=[]
    candidates=[('engineering-scratch',TASK/'runtime/qwen_backbone_dsw_scratch_v2/rank-levels-w192-s1/weights.pt'),
                ('engineering-grid',TASK/'runtime/qwen_backbone_dsw_compare_v2/single-level-s1/weights.pt')]
    plans=[{'name':k,'checkpoint':str(path)} for k,path in candidates]
    stages=(('TEST',TASK/'runtime/qwen_backbone_dsw_corpus',TASK/'runtime/qwen_backbone_dsw',('v1','v2')),
            ('NAVHARD',TASK/'runtime/qwen_backbone_finalgate_corpus',TASK/'runtime/qwen_backbone_finalgate',('navhard',)))
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix='qwen_final_tmp_engineering_') as scratch:
        top=Path(scratch); roster=top/'models.json'; store(roster,plans)
        for split,corpus,features,protocols in stages:
            _,tokens,identity=corpus_identity(corpus,split,features,smoke=True,hash_arrays=True)
            work=top/split; (work/'lanes').mkdir(parents=True)
            infer_policies.worker(SimpleNamespace(models=roster,corpus=corpus,split=split,device='cpu',out=work,
                                                   devices=1,rank=0,batch=16))
            with np.load(work/'lanes/000.npz',allow_pickle=False) as lane:
                outcome=lane['plans']; assert np.array_equal(lane['indices'],np.arange(len(tokens)))
            forecasts={}
            for (name,weights),pred in zip(candidates,outcome,strict=True):
                target=work/f'{name}.json'; store(target,dict(zip(tokens,pred.tolist(),strict=True))); resource_table(target,tokens)
                forecasts[name]={'path':str(target),'sha256':sha(target),'checkpoint_sha256':sha(weights)}
            for protocol in protocols:
                opts=SimpleNamespace(protocol=protocol,split=split,output=work/protocol,smoke=True,panel=None,
                                     verify_scenes=2,workers=1,predictions=[f'{k}={p["path"]}' for k,p in forecasts.items()])
                # v1 and v2 vendor Python modules have the same names and must not share a process.
                command=[sys.executable,'-B',str(Path(__file__)),'smoke-worker','--protocol',protocol,'--output',str(opts.output)]
                for item in opts.predictions: command.extend(('--predictions',item))
                subprocess.run(command,check=True,cwd=TASK)
                info=check_output(opts.output,protocol,split,tokens,forecasts,smoke=True)
                rows.append({**info,'features':identity,'actual_head_checkpoint_sha256':{k:v['checkpoint_sha256'] for k,v in forecasts.items()},
                             'actual_head_prediction_sha256':{k:v['sha256'] for k,v in forecasts.items()},
                             'scores_discarded_and_never_reported':True})
    store(output,{'status':'passed_qwen_engineering_official_interface','formal':False,'future_trajectory_loaded':False,'protocols':rows})
    print('Passed actual Qwen engineering forecast domains and native full-group interface; Scores were neither reported nor retained',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); cmd=p.add_subparsers(dest='command',required=True)
    formal=cmd.add_parser('score'); formal.add_argument('--protocol',choices=native.VERSION,required=True)
    formal.add_argument('--root',type=Path,default=ROOT); formal.add_argument('--workers',type=int,default=32)
    sample=cmd.add_parser('smoke'); sample.add_argument('--output',type=Path,required=True)
    detached=cmd.add_parser('smoke-worker'); detached.add_argument('--protocol',choices=native.VERSION,required=True)
    detached.add_argument('--output',type=Path,required=True); detached.add_argument('--predictions',action='append',required=True)
    args=p.parse_args()
    if args.command=='score' and not 1<=args.workers<=len(os.sched_getaffinity(0)):
        raise ValueError('Native scorer needs available declared CPUs')
    if args.command=='smoke-worker':
        if not args.output.resolve().parent.parent.name.startswith('qwen_final_tmp_engineering_'):
            raise ValueError('This worker is only permitted in the isolated technical smoke directory')
        args.split='NAVHARD' if args.protocol=='navhard' else 'TEST'
        args.smoke=True; args.panel=None; args.workers=1; args.verify_scenes=2
        return evaluate_exact(args)
    {'score':run,'smoke':smoke}[args.command](args)


if __name__=='__main__':
    main()
