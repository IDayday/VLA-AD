"""Verify the complete blind seal, reveal native TRAIN scores, and analyze held-out actions."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from heldout_action import (CELLS, CONDS, RANDOM_SEED, SHUFFLE_SEED, TASK, archive,
                            fold_identity, geometry, local, read, read_label_cells,
                            save, sha, slot_arrays, stable_hash, stage, utc)
from heldout_action_math import BITS, GAP, HIGH, METHODS, SAT, TIE, monotone

DRAWS = 2000
BOOT_SEED = 270897
ORIENTATIONS = ('true_E', 'shuffled_E')
FORCED = ('all_high_forced_bad_n', 'one_high_min_forced_bad_n')
MONO = ('high_n', 'bad_n', *FORCED, 'high_with_any_forced_bad_n',
        'unique_satisfaction_vectors_n', 'bad_equal_satisfaction_to_high_n')


def load_npz(path):
    with np.load(path, allow_pickle=False) as file:
        return {name: file[name] for name in file.files}


def verify_seal(gdir, greceipt, bdir):
    registry_path = bdir/'complete.json'
    registry = read(registry_path)
    if (registry['status']!='ALL_BLIND_D_PROFILES_SEALED_BEFORE_REVEAL'
            or registry['split']!='TRAIN' or set(registry['cells'])!=set(CELLS)
            or registry['prediction_methods']!=list(METHODS)
            or registry['contract_sha256']!=greceipt['contract_sha256']
            or registry['geometry_receipt_sha256']!=sha(gdir/'complete.json')
            or registry['scenes']!=greceipt['scenes']):
        raise ValueError('All eight condition/fold/version predictions must already share the same frozen geometry')
    source = sha(TASK/'src/heldout_action.py')
    math = sha(TASK/'src/heldout_action_math.py')
    paths = {}
    for cell in CELLS:
        erec = bdir/cell/'evidence/complete.json'
        prec = bdir/cell/'prediction/complete.json'
        ehash, phash = sha(erec), sha(prec)
        if registry['cells'][cell]!={'evidence_receipt_sha256':ehash,'prediction_receipt_sha256':phash}:
            raise ValueError(f'Altered receipt after sealing {cell}')
        e, p = read(erec), read(prec)
        efile, pfile = erec.with_name('evidence.npz'), prec.with_name('blind.npz')
        if (e['status']!='E_label_shard_only' or p['status']!='blind_prediction_sealed'
                or e['cell']!=cell or p['cell']!=cell or e['label_files_opened']!=1
                or e['D_label_cells_read'] or p['D_label_cells_read_by_predictor']
                or p['native_score_arrays_opened_by_predictor'] or p['evidence_receipt_sha256']!=ehash
                or e['geometry_receipt_sha256']!=registry['geometry_receipt_sha256']
                or e['scenes']!=greceipt['scenes'] or p['scenes']!=greceipt['scenes']
                or p['D_commands']!=len_expected(greceipt) or e['label_cells_read']!=len_expected(greceipt)
                or p['predictor_source_sha256']!=source or p['math_source_sha256']!=math
                or sha(efile)!=e['evidence_sha256'] or sha(pfile)!=p['blind_sha256']):
            raise ValueError(f'Sealed blindness, completeness or code identity failed for {cell}')
        paths[cell] = (efile, pfile)
    return registry, paths


def len_expected(receipt):
    return receipt['scenes']*32


def normalized_packed_bits(p_a, p_b, dp, scale, sign):
    # Use independently reconstructed hyperplane coefficients. Common squared term cancels.
    values = dp@((p_b-p_a)/scale[:,None]).T + ((p_a*p_a-p_b*p_b).sum(1)/(2*scale))
    sense = values*sign <= SAT
    result = np.packbits(sense, axis=1, bitorder='little')
    return np.pad(result, ((0,0),(0,BITS-result.shape[1])))


def score_cell(cell, g, binding, efile, pfile):
    cond, fold, protocol = cell.split('-')
    fold = int(fold[-1])
    e, p = load_npz(efile), load_npz(pfile)
    u, v = slot_arrays(g,cell)
    r = np.arange(len(u))[:,None]
    q_e = read_label_cells(binding,g['rows'],u)
    q_d = read_label_cells(binding,g['rows'],v)
    n = len(q_e)
    if (not np.array_equal(q_e,e['eq'])
            or not all(np.array_equal(g[key],e[key]) for key in ('rows','pair_id'))
            or not np.array_equal(g['rows'],p['rows'])
            or not all(np.array_equal(g['ids'][r,slot],e[name]) and np.array_equal(e[name],p[name])
                       for slot,name in ((u,'eid'),(v,'did')))
            or not np.array_equal(g['phi'][r,u],e['ep']) or not np.array_equal(g['phi'][r,v],e['dp'])
            or tuple(p['methods'])!=METHODS
            or p['losses'].shape!=(n,len(METHODS),32) or not np.isfinite(p['losses']).all()
            or p['satisfaction'].shape!=(n,2,32,BITS)
            or not np.array_equal(np.sort(np.concatenate((u,v),axis=1),axis=1),
                                  np.broadcast_to(np.arange(64),(n,64)))):
        raise ValueError(f'Geometry, E-only labels, D-only IDs or blind profile mismatch for {cell}')
    ties = p['losses']<=p['losses'].min(axis=2,keepdims=True)+TIE
    idx = ties.argmax(2)
    for j,pair in enumerate(g['pair_id']):
        idx[j,-1] = min(range(32),key=lambda k:(stable_hash(int(pair),cond,fold,RANDOM_SEED,int(p['did'][j,k])),int(p['did'][j,k])))
    if not np.array_equal(ties,p['ties']) or not np.array_equal(idx,p['selected']):
        raise ValueError('The decision has to agree with the pre-score fixed bank-ID decision')
    offsets = p['edge_offsets']
    if (offsets.shape!=(n+1,) or offsets[0]!=0 or np.any(np.diff(offsets)<0)
            or any(p[k].shape!=(offsets[-1],) for k in ('edge_A','edge_B','edge_sign','edge_sign_null'))):
        raise ValueError('Invalid edge endpoints')
    best = q_d.max(1)
    gap = best-q_d.min(1)
    high = q_d>=best[:,None]-HIGH
    forced = np.empty((n,2,32),dtype=bool)
    mono = np.empty((n,2,len(MONO)),dtype=np.int16)
    i,j = np.triu_indices(32,1)
    for s in range(n):
        epos = e['ep'][s]
        contrast = q_e[s,i]-q_e[s,j]
        norm = np.linalg.norm(epos[i]-epos[j],axis=1)
        material = np.abs(contrast)>=GAP
        active = material&(norm>1e-9)
        a, b = i[active],j[active]
        pos_a,pos_b = epos[a],epos[b]
        edge = slice(offsets[s],offsets[s+1])
        sign = np.sign(contrast[active]).astype(np.int8)
        entropy = stable_hash(int(g['pair_id'][s]),cond,fold,protocol,SHUFFLE_SEED)
        null = np.random.default_rng(int.from_bytes(entropy[:8],'big')).permutation(sign)
        if (not np.array_equal(e['eid'][s,a],p['edge_A'][edge])
                or not np.array_equal(e['eid'][s,b],p['edge_B'][edge])
                or not np.array_equal(sign,p['edge_sign'][edge])
                or not np.array_equal(null,p['edge_sign_null'][edge])
                or int((null>0).sum())!=int((sign>0).sum())
                or p['degenerate_edges_removed'][s]!=int((material&~active).sum())):
            raise ValueError('A blind edge used a D endpoint, an undeclared pair or a different orientation')
        for orient,sgn in enumerate((sign,null)):
            packed = normalized_packed_bits(pos_a,pos_b,e['dp'][s],norm[active],sgn)
            if not np.array_equal(packed,p['satisfaction'][s,orient]):
                raise ValueError('Sealed satisfaction bits did not independently recompute at SAT=1e-10')
            m, forced[s,orient] = monotone(packed,high[s])
            if not 0 <= m[FORCED[1]] <= m[FORCED[0]] <= m['bad_n']:
                raise ValueError('Invalid monotone envelope')
            mono[s,orient] = [m[k] for k in MONO]
    fixed = best[:,None]-q_d[r,idx]
    primary = fixed.copy()
    uniform = best-q_d.mean(1)
    primary[:,-1] = uniform
    error = best[:,None]-q_d
    tie_best = np.where(ties,error[:,None,:],np.inf).min(2)
    tie_worst = np.where(ties,error[:,None,:],-np.inf).max(2)
    if np.any((fixed<tie_best)|(fixed>tie_worst)):
        raise ValueError('Fixed D regret left its tie interval')
    best_sel = (q_d[r,idx]==best[:,None]).astype(float)
    high_sel = high[r,idx].astype(float)
    best_sel[:,-1] = (q_d==best[:,None]).mean(1)
    high_sel[:,-1] = high.mean(1)
    return {'rows':g['rows'],'sessions':g['sessions'],'pair_id':g['pair_id'],'tokens':g['tokens'],
            'q_E':q_e,'q_D':q_d,'eid':e['eid'],'did':e['did'],'methods':np.asarray(METHODS),
            'monotone_fields':np.asarray(MONO),'monotone_orientations':np.asarray(ORIENTATIONS),
            'D_max':best,'D_gap':gap,'D_high':high,'D_best_ids':p['did'][np.arange(n),error.argmin(1)],
            'E_edges':np.diff(offsets),'E_degenerate':p['degenerate_edges_removed'],
            'selected_ids':p['did'][r,idx],'tie_n':ties.sum(2),'regret_primary':primary,'regret_fixed':fixed,
            'regret_best_tie':tie_best,'regret_worst_tie':tie_worst,'primary_best_rate':best_sel,
            'primary_high_rate':high_sel,'forced_bad_union':forced,'monotone':mono,
            'projection_ranges':g['projection_ranges']}


def quantile(f):
    return np.quantile(f,[.025,.975],axis=0).T.tolist()


def recording_block(sessions):
    names, codes, counts = np.unique(sessions,return_inverse=True,return_counts=True)
    return names, codes, counts


def to_blocks(x, codes, n):
    result=np.zeros((n,*x.shape[1:]),dtype=np.float64)
    np.add.at(result,codes,x)
    return result


def ratio_interval(numer, denom):
    ok=denom>0
    if not np.any(ok):
        return None
    return quantile(numer[ok]/denom[ok])


def method_table(data, mask, blocks, draws):
    _,codes,counts = blocks
    n = len(counts)
    w = to_blocks(mask.astype(float),codes,n)
    by_rec = to_blocks(data['regret_primary']*mask[:,None],codes,n)
    recall = draws@by_rec
    denom = draws@w
    ci = quantile(recall[denom>0]/denom[denom>0,None])
    centered_u = recall-recall[:,[-1]]
    centered_m = recall-recall[:,[0]]
    reg = by_rec.sum(0)/mask.sum()
    metric_fields = ('regret_fixed','regret_best_tie','regret_worst_tie','tie_n','primary_best_rate','primary_high_rate')
    values = {key:data[key][mask].mean(0) for key in metric_fields}
    paired_u = quantile(centered_u[denom>0]/denom[denom>0,None])
    paired_m = quantile(centered_m[denom>0]/denom[denom>0,None])
    return {name:{'mean_regret':float(reg[j]),'session_bootstrap_95':ci[j],
                   'paired_regret_minus_uniform':float(reg[j]-reg[-1]),'paired_minus_uniform_95':paired_u[j],
                   'paired_regret_minus_minimax':float(reg[j]-reg[0]),'paired_minus_minimax_95':paired_m[j],
                   **{key:float(val[j]) for key,val in values.items()}} for j,name in enumerate(METHODS)}


def monotone_table(data, mask, blocks, draws):
    _,codes,counts = blocks
    d = data['monotone']
    weights = mask.astype(float)
    result = {}
    boot = []
    for j,name in enumerate(ORIENTATIONS):
        rows = d[:,j].astype(float)
        bad = rows[:,MONO.index('bad_n')]
        use = mask&(bad>0)
        total = to_blocks(bad*weights,codes,len(counts))
        denom = draws@total
        report = {f'{key}_sum':int(rows[mask,l].sum()) for l,key in enumerate(MONO)}
        report['scenes_with_bad'] = int(use.sum())
        report['scenes_with_no_bad'] = int(mask.sum()-use.sum())
        report['mean_unique_satisfaction_vectors'] = float(rows[mask,MONO.index('unique_satisfaction_vectors_n')].mean())
        bootstrap = {}
        for key in FORCED:
            count = rows[:,MONO.index(key)]
            sums = draws@to_blocks(count*weights,codes,len(counts))
            ratio = float(count[mask].sum()/bad[mask].sum()) if use.any() else None
            view = np.divide(sums,denom,out=np.zeros_like(sums),where=denom>0)
            bootstrap[key] = (view,denom>0,ratio)
            report[key] = {'micro_bad_fraction':ratio,
                           'macro_bad_fraction':float((count[use]/bad[use]).mean()) if use.any() else None,
                           'micro_bad_fraction_95':ratio_interval(sums,denom),
                           'scenes_with_any_forced_bad':int((count[mask]>0).sum()),
                           'scenes_with_any_forced_bad_fraction_of_all':float((count[mask]>0).mean())}
        result[name] = report
        boot.append(bootstrap)
    result['paired_true_minus_shuffled'] = {}
    for key in FORCED:
        a,cover,point = boot[0][key]
        b,cover_null,point_null = boot[1][key]
        both = cover&cover_null
        result['paired_true_minus_shuffled'][key] = {'micro_bad_fraction':point-point_null if point is not None else None,
                                                    'micro_bad_fraction_95':quantile((a-b)[both]) if both.any() else None}
    return result


def summarize(members):
    fields = ('rows','sessions','pair_id','D_gap','E_edges','E_degenerate','projection_ranges','monotone',
              'regret_primary','regret_fixed','regret_best_tie','regret_worst_tie','tie_n',
              'primary_best_rate','primary_high_rate')
    data = {key:np.concatenate([m[key] for m in members]) for key in fields}
    records, codes, counts = blocks = recording_block(data['sessions'])
    weights = np.full(len(counts),1/len(counts))
    draws = np.random.default_rng(BOOT_SEED).multinomial(len(counts),weights,size=DRAWS).astype(float)
    has = data['D_gap']>=GAP
    flat = data['D_gap']==0.
    d = {'all':np.ones(len(has),dtype=bool),'D_material_gap':has,'D_constant':flat,
         'D_subthreshold_nonconstant':~has&~flat,'E_no_material_edge':data['E_edges']==0}
    result={}
    for name,mask in d.items():
        view = {'scene_folds':int(mask.sum()),'unique_scenes':len(np.unique(data['rows'][mask])),
                'unique_pairs':len(np.unique(data['pair_id'][mask])),
                'recordings':len(np.unique(data['sessions'][mask])),
                'recorders_in_full_bootstrap':len(records)}
        if mask.any():
            view['methods'] = method_table(data,mask,blocks,draws)
            view['monotone_satisfaction'] = monotone_table(data,mask,blocks,draws)
        result[name] = view
    result['input_coverage'] = {'E_edges_min_median_max':np.quantile(data['E_edges'],[0,.5,1]).tolist(),
                                'E_edges_total':int(data['E_edges'].sum()),
                                'E_degenerate_removed':int(data['E_degenerate'].sum()),
                                'D_material_gap_fraction':float(has.mean()),
                                'D_constant_fraction':float(flat.mean()),
                                'D_subthreshold_nonconstant_fraction':float((~has&~flat).mean()),
                                'E_with_edges_fraction':float((data['E_edges']>0).mean()),
                                'projection_range_columns':['minimum','lower_block_max','upper_block_min','maximum'],
                                'projection_range_min_median_max':np.quantile(data['projection_ranges'],[0,.5,1],axis=0).tolist(),
                                'projection_block_gap_min_median_max':np.quantile(np.diff(data['projection_ranges'][:,1:3]).ravel(),[0,.5,1]).tolist()}
    return result


def evaluate(args):
    start = monotonic()
    gdir, grec, g = geometry(args.geometry)
    bdir, dest = local(args.blind), local(args.out)
    registry, paths = verify_seal(gdir,grec,bdir)
    registry_sha = sha(bdir/'complete.json')
    with stage(dest) as work:
        save(work/'reveal.json', {'blind_registry_sha256':registry_sha,
             'registered_cells':list(CELLS),'D_label_reveal_started_utc':utc(),
             'blind_sealed_at_utc':registry['sealed_at_utc'],'status':'all_blind_predictions_verified_before_reading_D'})
        for m in grec['labels_declared_identity'].values():
            if sha(Path(m['file']))!=m['sha256']:
                raise ValueError('Authoritative native TRAIN score matrix changed after release')
        cells, subfiles = {}, {}
        for cell in CELLS:
            protocol = fold_identity(cell)[2]
            cells[cell] = score_cell(cell,g,grec['labels_declared_identity'][protocol],*paths[cell])
            name = f'{cell}.npz'
            archive(work/name,**cells[cell])
            subfiles[name] = sha(work/name)
        grouped, recording = {}, {}
        for cond in CONDS:
            for protocol in grec['labels_declared_identity']:
                keys = [f'{cond}-fold{f}-{protocol}' for f in (0,1)]
                for key, panels in [(k,[cells[k]]) for k in keys]+[(f'{cond}-crossfit-{protocol}',[cells[k] for k in keys])]:
                    grouped[key] = summarize(panels)
                    sessions = np.concatenate([p['sessions'] for p in panels])
                    pairs = np.concatenate([p['pair_id'] for p in panels])
                    regrets = np.concatenate([p['regret_primary'] for p in panels])
                    recording[key] = {str(s):{'scene_folds':int((sessions==s).sum()),
                                               'pairs':len(np.unique(pairs[sessions==s])),
                                               'mean_regret':dict(zip(METHODS,regrets[sessions==s].mean(0).tolist(),strict=True))}
                                      for s in np.unique(sessions)}
        save(work/'by_recording.json', recording)
        save(work/'summary.json', {'split':'TRAIN','test_or_tune_reads':0,'simulator_runs':0,'models_read':0,
            'scenes':grec['scenes'],'pairs':grec['pairs'],'recordings':grec['recordings'],
            'engineered_subset':grec['engineered_subset'],'contract_sha256':grec['contract_sha256'],
            'blind_registry_sha256':registry_sha,'bootstrap_seed':BOOT_SEED,'bootstrap_draws':DRAWS,
            'closure_scope':'oracle audit of fixed-E satisfaction bits; no D labels in decisions',
            'verified_D_endpoint_edges':0,'satisfaction_disagreements':0,'grouped':grouped,
            'wall_s':monotonic()-start})
        for name in ('summary.json','by_recording.json','reveal.json'):
            subfiles[name] = sha(work/name)
        save(work/'complete.json', {'status':'VERIFIED_HELD_OUT_NATIVE_TRAIN_ACTIONS',
              'split':'TRAIN','native_files_sha256':{p:m['sha256'] for p,m in grec['labels_declared_identity'].items()},
              'files_sha256':subfiles,'blind_sha256':registry_sha,'contract_sha256':grec['contract_sha256'],
              'evaluating_source_sha256':sha(Path(__file__)),'created_at_utc':utc()})
    print(f'Verified and revealed all {len(cells)} condition/fold/protocol cells for {grec["scenes"]} TRAIN scenes.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for path in ('geometry','blind','out'):
        parser.add_argument(f'--{path}',type=Path,required=True)
    evaluate(parser.parse_args())


if __name__=='__main__':
    main()
