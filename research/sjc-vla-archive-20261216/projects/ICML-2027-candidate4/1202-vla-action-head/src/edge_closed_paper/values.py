"""Generate the final paper's deployment numbers from full native receipts."""
import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[2]
PAPER = TASK / "runtime/edge-closed-paper/source"
OUT = TASK / "results/evening-scorecard/closed-deployment"
FILES = {}
def load(relative):
    path = TASK / relative
    data = path.read_bytes()
    FILES[str(path.relative_to(TASK))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)

def full_navsafe_score(data, arm):
    if data['main']!=arm or data['scope'] not in {'full','with-b'} or data['scenes']!=280:
        raise ValueError('A full NavSafe score must use the intended deployed actor and all 280 events')
    if 'aggregate' in data:
        if not data['official_navsafe_scorer'] or not data['first_camera_history_and_state_verified_on_each_case']:
            raise ValueError('The native scorer and physical initial input must be verified')
        row=data['aggregate'][arm]
    else:
        row=data['all_arms'][arm]
        if int(data['scored'])!=int(row['scored']) or abs(data['DS']-row['DS'])>1e-8:
            raise ValueError('Native arm and summary disagree about score or covered events')
    if not 0<row['scored']<=280 or not 0<=row['DS']<=100:
        raise ValueError('Unexpected count or native Driving Score')
    return float(row['DS'])


def common_human_values():
    """Bind both role settings to the same numerical assets and final command implementation."""
    root='runtime/edge-target-explore/human-same-anchor-ab'
    program=load('delivery/edge-g2-ab-human/shared-models.json')
    load('delivery/edge-g2-ab-human/shared-evidence.json')
    runs=load(root+'/v1-accepted.json')
    assets=load(root+'/numeric-assets.json')
    learned=load('records/edge-human-reference-provenance.json')
    assert [r['weights']['sha256'] for r in learned['seeds']]==[r['sha256'] for r in assets['human_reference_weights']]
    assert assets['human_reference_weights_only'] and len(assets['six_geometry_and_score_weights'])==6
    role=program['roles']['A']
    label=role.removeprefix('human-six-')
    assert label==runs['first_nomination_solely_by_complete_native_v1'] and program['roles']['B']=='proposal-ensemble-se2-mean'
    config=program['readout']['A']; other=program['readout']['B']
    assert config['score_columns']==['v1'] and other=={'alpha':1/3,'epsilon':.008,'score_columns':['v1','v2']}
    for test,size in [('navtest',12146),('wod',479)]:
        evidence=load('delivery/edge-g2-ab-human/shared-'+test+'-parity.json')
        assert evidence['population']==size and evidence['same_singleton_CPU_forward_for_both_roles']
        assert all(v['bitwise_changed_commands']==0 and v['max_abs_m_or_rad']==0 for v in evidence['roles'].values())
    main=runs['tested'][label]
    v2=load(root+'/selected-transfer/v2-accepted.json')['score']
    assert v2['forecast_sha256']==main['forecast_sha256']
    comp=load(root+'/v1-argmax-control/accepted.json')
    assert comp['A']['forecast_sha256']==main['forecast_sha256']
    delta=comp['paired_A_minus_score_only'];lo,hi=delta['ci95']
    total=runs['actual_slot_use'][label.split('-')[0]]['scenes']
    desc=(f"The same six generators, each taking its v1 argmax, score {comp['score_only']['value']:.3f} PDMS. "
          f"The human reference changes the selected slot in at least one head on {total:,} of 12,146 scenes. "
          rf"The resulting PDMS difference is \({delta['value']:+.3f}\) \([{lo:.3f},{hi:.3f}]\).")
    metrics={'AVone':main['value'],'AVtwo':v2['value'],'AWod':load(root+'/selected-transfer/waymo-accepted.json')['RFS_479'],
             'AHard':r'\textemdash','AHug':r'\textemdash','AHugContrast':'',
             'AHumanRule':rf"v1 alone, $\epsilon={config['epsilon']:.3f}$ and $\alpha={config['alpha']:g}$",
             'AControlText':desc}
    native=root+'/initial/NAVHARD/navhard/complete.json'
    if (TASK/native).is_file():
        n=load(native)
        assert label in n['models'] and n['scenes']==5912 and n['full_split_covered']
        metrics['AHard']=n['models'][label]['value']
    hug_path='runtime/edge-evening/hugsim/corrected_heading_v1/'+role+'/full/complete.json'
    if (TASK/hug_path).is_file():
        live=load(hug_path)
        assert (live['scenes'],live['reconstructions'],live['devices'],live['controller'])==(436,81,16,'corrected_heading_v1')
        metrics['AHug']=live['scores']['hdscore']
        metrics['AHugContrast']=f"Policy A scores {metrics['AHug']:.4f} HD in the same controller. "
    return metrics



def main():
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    b = load("runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/service-exact-complete.json")
    hard=load('runtime/edge-target-explore/ensemble-navhard-exact/accepted.json')
    assert (hard['groups'],hard['requests'],hard['recordings'])==(225,5912,34)
    paired = load("runtime/edge-target-explore/ensemble-hug-exploratory-full/paired-full.json")["matched"]["full"]
    data = load("runtime/edge-target-explore/ensemble-hug-exploratory-full/paired-sensitivity-and-quality.json")
    episodes = load(data['new_arm_episodes']['path'])
    assert len(episodes)==436 and all(v['identity']['controller']=='corrected_heading_v1' for v in episodes.values())
    roots = sorted({v['identity']['reconstruction'] for v in episodes.values()})
    assert len(roots)==81
    blocks = [[v['hd'] for v in episodes.values() if v['identity']['reconstruction']==r] for r in roots]
    sums, counts = np.array([sum(x) for x in blocks]), np.array([len(x) for x in blocks])
    resamples = np.random.default_rng(271639).integers(0,len(roots),size=(10000,len(roots)))
    mean = sums.sum()/counts.sum()
    ci = np.quantile(sums[resamples].sum(1)/counts[resamples].sum(1),[.025,.975]).tolist()
    assert abs(mean-paired['means']['proposal-ensemble-se2-mean']['hdscore'])<1e-12
    wod=load('runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json')['official_results']['paired']
    absolute = {'mean':mean,'recording_percentile_ci95':ci,'reconstructions':len(roots),'episodes':len(episodes),
                'replicates':len(resamples),'seed':271639,'estimand':'equal episode mean, resample whole reconstruction blocks with replacement'}
    (OUT/'absolute-hug.json').write_text(json.dumps(absolute,indent=2)+'\n')
    vals = {'BVone':b['native']['v1']['service_score'],'BVtwo':b['native']['v2']['service_score'],
            'BHard':hard['native_score']['value'],'BWod':wod['B_RFS'],'BHug':mean,'HugLo':ci[0],'HugHi':ci[1]}
    vals.update(common_human_values())
    vals['ANavSafe']=r'\textemdash'
    for macro,name,arm in [('ANavSafe','human-final-a','human-six-e10-a00'),('BNavSafe','ensemble-final-b','proposal-ensemble-se2-mean')]:
        receipt='runtime/edge-external/navsafe/'+name+'/matched-full/complete.json'
        if (TASK/receipt).is_file():
            ns=load(receipt)
            vals[macro]=full_navsafe_score(ns,arm)

    dash = r'\textemdash'
    for k in ('SourceGatedWod','SingleHard','PureHard','SixHardVone','SixHardVtwo','SixHardWod','SixHardHug'):
        vals[k]=dash
    for v,key in (('v1','SixHardVone'),('v2','SixHardVtwo')):
        d=load('runtime/edge-target-explore/six-hard-closure/NAVTEST/'+v+'/complete.json')
        assert d['full_split_covered'] and d['scenes']==12146
        vals[key]=d['models']['six-hard-mean']['value']
    hug_six=load('runtime/edge-target-explore/six-hard-closure/first-full-paired.json')['matched']['full']
    vals['SixHardHug']=hug_six['native']['six-hard-mean']['hdscore']
    nh=load('runtime/edge-target-explore/navhard-b-control-decomposition/accepted.json')
    assert (nh['groups'],nh['rows'],nh['recordings'])==(225,5912,34)
    for key,name in [('PureHard','anchor-bc-mean-pure-control'),('SingleHard','anchor-bc-mean-joint-a33'),('SixHardReactive','six-hard-mean')]:
        vals[key]=nh['immutable_B_and_controls'][name]['reported']['value']
    waymo=load('runtime/edge-target-explore/six-hard-closure/waymo-accepted.json')['scores']['paired']
    assert waymo['frames']==479
    vals['SixHardWod']=waymo['RFS']['six-hard-mean']
    fixed = load('runtime/edge-waymo/extensions/heads/local-nominee/dlc/accepted.json')['results']['paired']
    assert fixed['count']==479
    vals['SourceGatedWod']=fixed['rfs_overall']
    latency=load('runtime/edge-external/proposal-ensemble/policies/proposal-ensemble-se2-mean/real-input-head-latency.json')
    vals['OneMs']=latency['median_ms']['single'];vals['SixMs']=latency['median_ms']['ensemble']
    def fmt(k,v):
        if isinstance(v,str):
            return v
        places = 4 if k in ('AHug','JHug','SixHardHug','HugLo','HugHi') else 2 if k in ('OneMs','SixMs') else 3
        return format(v,f'.{places}f')
    # Historical joint hyperparameters have their own names in the current paper.
    vals={('J'+k[1:] if k in ('BVone','BVtwo','BHard','BWod','BHug','BNavSafe') else k):v for k,v in vals.items()}
    (PAPER/'closed-values.tex').write_text(''.join(r'\newcommand{\%s}{%s}'%(k,fmt(k,v))+'\n' for k,v in vals.items()))
    for support in ('results/evening-scorecard/closed-deployment/six-A-v1-matched.json',
                    'results/evening-scorecard/closed-deployment/one-six-interpolation-interaction.json',
                    'results/evening-scorecard/closed-deployment/six-hard-hug-components.json',
                    'runtime/edge-target-explore/ensemble-b-average-linearity/accepted.json',
                    'runtime/edge-external/executed-readout-cross/official/TEST/cross-complete.json',
                    'runtime/edge-target-explore/native-label-scale/three-seeds/paired-comfort-contrast.json',
                    'runtime/edge-external/navsafe/bc-final-b/matched-full/complete.json',
                    'runtime/edge-target-explore/six-hard-closure/first-full-paired.json',
                    'runtime/edge-external/proposal-ensemble-exact-cpu/WOD/factorial-479.json',
                    'runtime/edge-target-explore/human-same-anchor-ab/selected-transfer/navhard-accepted.json',
                    'runtime/edge-target-explore/human-same-anchor-ab/selected-transfer/waymo-role-pairs.json',
                    'results/evening-scorecard/closed-deployment/human-single-thread-cost.json',
                    'results/evening-scorecard/closed-deployment/human-versus-drivor-v1.json',
                    'results/evening-scorecard/closed-deployment/hug-registered-repeat-effects.json',
                    'results/evening-scorecard/closed-deployment/hug-epdms-matched-motion.json',
                    'results/evening-scorecard/closed-deployment/complete-hug-family.json',
                    'runtime/edge-target-explore/human-v2-reactive-transfer/HUG-hard-accepted.json',
                    'runtime/edge-external/offset-native-IDM/human-reactive-value/study-complete.json',
                    'runtime/edge-target-explore/six-hard-closure/same-hardware/four-runs.json',
                    'runtime/edge-target-explore/human-same-anchor-ab/selected-transfer/hug-accepted.json',
                    'runtime/edge-target-explore/human-anchor-alpha/accepted.json',
                    'runtime/edge-target-explore/human-navhard-columns/paired-34-recordings.json',
                    'runtime/edge-target-explore/human-b-bounded-interpolation/accepted.json',
                    'runtime/edge-target-explore/human-b-bounded-interpolation/fair-score-only.json',
                    'runtime/edge-target-explore/human-v2-reactive-transfer/hard-v2-accepted.json',
                    'results/evening-scorecard/closed-deployment/human-role-contrasts.json',
                    'results/evening-scorecard/closed-deployment/epdms-role-waymo.json',
                    'results/evening-scorecard/closed-deployment/navhard-branch-effects.json',
                    'results/evening-scorecard/closed-deployment/navhard-tracked-endpoints.json',
                    'runtime/edge-target-explore/human-b-endpoint-control/accepted.json',
                    'results/evening-scorecard/closed-deployment/navhard-bounded-branch-effects.json',
                    'results/evening-scorecard/closed-deployment/navhard-bounded-tracked-endpoints.json',
                    'runtime/edge-target-explore/human-b-bounded-interpolation/waymo-accepted.json',
                    'runtime/edge-target-explore/human-v2-reactive-transfer/paired-three-native-protocols.json',
                    'runtime/edge-target-explore/human-v2-reactive-transfer/WOD-hard-accepted.json',
                    'results/evening-scorecard/closed-deployment/navsafe-handoff-plans.json',
                    'runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/native-score-decomposition.json'):
        load(support)
    (OUT/'paper-sources.json').write_text(json.dumps({'files':FILES,'values':vals},indent=2)+'\n')
if __name__=='__main__':
    main()

