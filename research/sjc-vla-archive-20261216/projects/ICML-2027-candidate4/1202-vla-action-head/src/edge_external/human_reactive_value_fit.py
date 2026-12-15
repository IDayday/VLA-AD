"""Calibrate only the original v2 output row and score actual end-to-end commands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import sys

import numpy as np
import torch

from gtrs_teacher_source import read, write
import human_reactive_value as src
from offset_native_action_labels import signed
from source_clearance_screen import recording_bootstrap


STRENGTHS = (.05,.15,.35)
PERTURBED = ('shifted_fit','wrong_parent_fit')
_W = _D = _MODES = None


def npz(path,**contents):
    with path.with_suffix('.pending').open('wb') as stream:
        np.savez_compressed(stream,**contents)
    path.with_suffix('.pending').replace(path)


def fit(engineering=False):
    accepted = src.OUT/('fit-engineering' if engineering else 'fit')/'complete.json'
    proof = read(accepted)
    with np.load(signed(proof['data']),allow_pickle=False) as d:
        latent = np.asarray(d['last_value_input'],np.float64)
        original = np.asarray(d['frozen_logits'][...,1],np.float64)
        native = np.asarray(d['native'][...,0],np.float64)
    raw = latent-latent.mean(2,keepdims=True)
    dim = raw.shape[-1]
    slope, intercept, error = [], [], []
    for arm in range(2):
        target = np.log((.01+.98*native[:,arm])/(.99-.98*native[:,arm]))
        residual = target-original
        residual -= residual.mean(2,keepdims=True)
        weights, biases, quality = [], [], []
        for head in range(raw.shape[1]):
            x = raw[:,head].reshape(-1,dim)
            y = residual[:,head].ravel()
            scale = np.sqrt(np.mean(x*x,axis=0)).clip(.05)
            design = x/scale
            penalty = .2*len(x)
            solution = np.linalg.solve(design.T@design+penalty*np.eye(dim), design.T@y)/scale
            weights.append(solution)
            biases.append(-latent[:,head].mean((0,1))@solution)
            quality.append({'before_centered_logit_rmse':float(np.sqrt(np.mean(y*y))),
                            'after_centered_logit_rmse':float(np.sqrt(np.mean((x@solution-y)**2))),
                            'original_weight_units_delta_norm':float(np.linalg.norm(solution))})
        slope.append(weights); intercept.append(biases); error.append(quality)
    destination = src.OUT/('fitted-v2-only-engineering.npz' if engineering else 'fitted-v2-only.npz')
    npz(destination, delta_weight=np.asarray(slope,np.float32), delta_bias=np.asarray(intercept,np.float32))
    write(src.OUT/('fit-engineering-receipt.json' if engineering else 'fit-receipt.json'),
        {'frozen_fit':src.native.bind(accepted),'foldable_only_existing_final_row':1,
        'matched_dimensions':list(np.asarray(slope).shape), 'v1_row':0,'only_v2_slope_and_bias':True,
        'same_labels_interface_and_regularization_both_arms':True,'delta_weights':src.native.bind(destination),
        'fit_values':error})


def set_models(role,strengths,engineering=False):
    global _W,_D,_MODES
    src.setup(role)
    receipt = src.OUT/('fit-engineering-receipt.json' if engineering else 'fit-receipt.json')
    with np.load(signed(read(receipt)['delta_weights']),allow_pickle=False) as d:
        _W,_D = (torch.from_numpy(d[x].copy()) for x in ('delta_weight','delta_bias'))
    _MODES = tuple((arm,s) for s in strengths for arm in range(len(PERTURBED)))


def changed_parameters(head,mode,s,h):
    weight,bias = head.value[-1].weight.detach().clone(), head.value[-1].bias.detach().clone()
    if mode is not None:
        weight[1].add_(_W[mode,h],alpha=s)
        bias[1].add_(_D[mode,h],alpha=s)
    return weight,bias


@torch.inference_mode()
def command_bank(index,side,sanity=False):
    heads, reference = src.candidates(index,side)
    rules = src.RULES
    modes = ((None,0.),*_MODES)
    selected = np.empty((len(modes),len(rules),len(heads),8,3), np.float32)
    exact = 0
    for h,(seed,raw,logits,latent,_) in enumerate(heads):
        head = src._NET.generators[seed]
        combined = np.concatenate((raw[None],reference[:,None]),axis=1)
        matrix = torch.from_numpy(latent[None])
        for a,(mode,strength) in enumerate(modes):
            weight,bias = changed_parameters(head,mode,strength,h)
            actual = torch.nn.functional.linear(matrix,weight,bias)
            if not torch.equal(actual[0,:,0],torch.from_numpy(logits[:,0])):
                raise ValueError('The calibrated scorer must keep the original v1 scores bitwise')
            if sanity and mode is not None:
                before = {k:v.clone() for k,v in head.value[-1].state_dict().items()}
                try:
                    head.value[-1].load_state_dict({'weight':weight,'bias':bias})
                    inputs = src._NET.original.model.observations(*src.native.model_inputs(src._FEATURES,index,side))
                    same, value = head(*inputs)
                    if not torch.equal(same[0],torch.from_numpy(raw)) or not torch.equal(value,actual):
                        raise ValueError('Folding the single row must preserve every candidate and actual logits')
                finally:
                    head.value[-1].load_state_dict(before)
                exact += 1
            probabilities = actual.sigmoid().numpy()
            for c,rule in enumerate(rules):
                selected[a,c,h] = src._NET.original.apply(combined,probabilities,rule)[0]
    together = selected.reshape(-1,len(heads),8,3)
    representative,_ = src._CORE.medoid(together)
    expected = src._CORE.se2_mean(together,representative).reshape(len(modes),len(rules),8,3)
    return expected, exact


def native_one(item):
    i,row,world,sides,verify = item
    modes = ((None,0.),*_MODES)
    forecasts, values, receipts = [], [], []
    for side in sides:
        issued, parity = command_bank(i,side,verify)
        mode = 'true' if side == 'moved' else 'wrong'
        evidence,payload = src.read_world(world[mode],row,i,mode)
        table,actions,count = src.evaluate(issued.reshape(-1,8,3),payload)
        forecasts.append(issued)
        values.append(table.reshape(len(modes),len(src.RULES),len(src.COLS)))
        receipts.append({'side':side,'verified_updated_linear_rows':parity,'unique_actual_native_commands':count,
                         'cache':evidence,'codes_actually_replayed':actions,
                         'local_plan_sha256':src.native.json_sha(issued.tolist())})
    return np.asarray(forecasts),np.asarray(values),{'index':i,'log':row['recording'],'native':receipts}


def interval(delta,recordings):
    if len(set(recordings)) < 2:
        return {'mean':float(delta.mean())}
    return {'mean':float(delta.mean()),**recording_bootstrap(delta,np.asarray(recordings))}


def modes_named(strengths):
    return ['frozen',*[f'{arm}-{strength:g}' for strength in strengths for arm in PERTURBED]]


def sliced_metrics(plans,values,recordings,strengths):
    output = {}
    for j,s in enumerate(strengths):
        yes,no = 1+2*j,2+2*j
        comparisons = {f'{s:g}':{}}
        for v,rule in enumerate(src.RULES):
            lookup = values[:,:,v,0]
            xy = plans[:,:,v,:,:2]
            changed = np.linalg.norm(xy-xy[:,0:1],axis=-1).max(2)>.01
            comparisons[f'{s:g}'][str(rule['epsilon'])] = {'shifted_fit_mean':float(100*lookup[:,yes].mean()),
                   'wrong_parent_fit_mean':float(100*lookup[:,no].mean()), 'frozen_mean':float(100*lookup[:,0].mean()),
                   'shifted_minus_frozen':interval(100*(lookup[:,yes]-lookup[:,0]),recordings),
                   'wrong_minus_frozen':interval(100*(lookup[:,no]-lookup[:,0]),recordings),
                   'shifted_minus_wrong':interval(100*(lookup[:,yes]-lookup[:,no]),recordings),
                   'shifted_changes_gt_1cm':int(changed[:,yes].sum()), 'wrong_changes_gt_1cm':int(changed[:,no].sum()),
                   'NC_shifted_vs_base':interval(100*(values[:,yes,v,1]-values[:,0,v,1]),recordings),
                   'DAC_shifted_vs_base':interval(100*(values[:,yes,v,2]-values[:,0,v,2]),recordings),
                   'progress_shifted_vs_base':interval(100*(values[:,yes,v,3]-values[:,0,v,3]),recordings)}
        output.update(comparisons)
    return output


def ranked(role,strengths):
    full = read(src.OUT/role/'complete.json')
    with np.load(signed(full['data']),allow_pickle=False) as arrays:
        hidden = arrays['last_value_input']
        logits = arrays['frozen_logits'][...,1]
        labels = arrays['native'][:,0,...,0]
    with np.load(signed(read(src.OUT/'fit-receipt.json')['delta_weights']),allow_pickle=False) as d:
        shifts = np.einsum('nhki,ahi->anhk',hidden,d['delta_weight'])+d['delta_bias'][:,None,:,None]
    left,right = np.triu_indices(3,k=1)
    gaps = labels[:,:,left]-labels[:,:,right]
    mask = np.abs(gaps)>.03
    def accuracy(x):
        better = ((x[:,:,left]-x[:,:,right])*gaps)[mask]>0
        return float(better.mean()) if better.size else None
    out = {'pairs_with_over_3pp_separation':int(mask.sum()), 'frozen':accuracy(logits)}
    for s in strengths:
        out[f'{s:g}'] = {k:accuracy(logits+s*shifts[j]) for j,k in enumerate(PERTURBED)}
    return out


def validate(role,limit=None):
    lock = read(src.OUT/'input.json')['source_roles'][role]
    sides = ('moved',) if role == 'design' else ('moved','clean')
    if role == 'confirm':
        select = read(src.OUT/'design-choice.json')
        strengths = (select['selected_strength_only_in_design'],)
    else:
        strengths = STRENGTHS
    src.num_correct_camera_capture(role)
    rows = src.read_role(role)
    worlds = {k:read(signed(v)) for k,v in lock['states'].items()}
    ids = lock['source_index'][:limit]
    items = [(i,rows[i],worlds,sides,j<2) for j,i in enumerate(ids)]
    if limit is None:
        with ProcessPoolExecutor(max_workers=min(12,len(os.sched_getaffinity(0))),initializer=set_models,
                                 initargs=(role,strengths),mp_context=multiprocessing.get_context('spawn')) as pool:
            runs = list(pool.map(native_one,items,chunksize=2))
    else:
        set_models(role,strengths,True)
        runs = list(map(native_one,items))
    poses, values, stamps = zip(*runs,strict=True)
    poses, values = np.stack(poses), np.stack(values)
    groups = [c['log'] for c in stamps]
    d = src.OUT/(f'{role}-final-actions' if limit is None else f'{role}-execution-engineering')
    d.mkdir(exist_ok=True)
    target = d/'actual.npz'
    npz(target, commands=poses,native=values,identity=np.asarray(ids),arms=np.asarray(modes_named(strengths)),sides=np.asarray(sides))
    info = {side:sliced_metrics(poses[:,j],values[:,j],groups,strengths) for j,side in enumerate(sides)}
    if role == 'design' and limit is None:
        score = {s:float(np.mean([row['shifted_minus_frozen']['mean'] for row in by_eps.values()]))
                 for s,by_eps in info['moved'].items()}
        crossing = max(STRENGTHS,key=lambda s:(score[f'{s:g}'],-s))
        write(src.OUT/'design-choice.json',{'selected_strength_only_in_design':crossing,
            'paired_design_execution_improvement_averaged_two_fixed_joint_eps':score,
            'required_tie-break_uses_smallest_strength':True,'confirm_and_clean_held_from_selection':True})
    committed = src.OUT/('fit-receipt.json' if limit is None else 'fit-engineering-receipt.json')
    write(d/'complete.json',{'observations':len(ids),'source_roles':src.native.bind(src.OUT/'input.json'),
          'same_existing_value_layer_fold':src.native.bind(committed),
          'native_labels_and_commands':src.native.bind(target),'rows':stamps,
          'actual_executed_IDM':info,'independent_candidate_ranking':ranked(role,strengths) if limit is None else None})
    for side in sides:
        print(role,side,{s:{eps:x['shifted_minus_wrong'] for eps,x in by_eps.items()}
                        for s,by_eps in info[side].items()},flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation',choices=('fit','design','confirm'))
    cli.add_argument('--limit',type=int)
    args = cli.parse_args()
    if args.operation == 'fit':
        fit(args.limit is not None)
    else:
        validate(args.operation,args.limit)
