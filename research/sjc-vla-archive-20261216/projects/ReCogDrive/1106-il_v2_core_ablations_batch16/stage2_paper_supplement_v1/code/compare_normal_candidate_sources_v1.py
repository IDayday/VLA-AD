"""Paired comparison after both matched current-candidate scorers are accepted."""
from pathlib import Path
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]

def main():
    paths=[ROOT/'accepted/B16_S2_01_ACTUAL_NORMAL_S20261027.json',
           ROOT/'accepted/B16_S202_BASE33_S20261027.json']
    data=[read(path) for path in paths]
    assert all(row['status']=='PASS_B16_S2_OWN_NOISE_F_FULL_POLICY' and row['candidate_count']==33
               and row['reselect_each_noise'] and row['seed']==20261027 for row in data)
    meta=read(ROOT.parent.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    rows=[]
    for population in ['TRAIN','TUNE','TEST']:
        evaluations=[read(row['population_metrics'][population]['source']['path']) for row in data]
        arrays=[np.load(row['result']['path']) for row in evaluations]
        assert np.array_equal(arrays[0]['indices'],arrays[1]['indices'])
        assert np.max(abs(arrays[0]['Base_per_noise']-arrays[1]['Base_per_noise']))<1e-8
        ids=arrays[0]['indices'];difference=(arrays[0]['selected_per_noise']-arrays[1]['selected_per_noise']).mean(1)
        labels=np.asarray([meta['rows'][int(i)]['session'] for i in ids]);unique=np.unique(labels)
        sums=np.asarray([difference[labels==s].sum() for s in unique]);count=np.asarray([(labels==s).sum() for s in unique])
        draws=np.random.default_rng(20261116).integers(0,len(unique),(5000,len(unique)))
        interval=np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist()
        rows.append(dict(population=population,scenes=len(ids),repair_actual_ePDMS=evaluations[0]['ePDMS'],
            Base33_actual_ePDMS=evaluations[1]['ePDMS'],repair_minus_Base33=float(difference.mean()),
            session_paired_95pct=interval,sessions=len(unique),
            per_noise_difference=(arrays[0]['selected_per_noise']-arrays[1]['selected_per_noise']).mean(0).tolist()))
    save(ROOT/'resources/S201_S202_NORMAL_SOURCE_COMPARISON_V1.json',dict(
        status='PASS_MATCHED_CURRENT_CANDIDATE_SOURCE_COMPARISON',sources=list(map(ref,paths)),rows=rows,
        same_candidate_count=33,same_per_execution_decision_frequency=True,
        same_F_architecture_initialization_seed_and_exposure=True,
        actual_raw_costs_reported_separately_not_assumed_equal=True,
        no_Oracle_used_for_selection=True,not_a_training_seed_interval=True))
    print('MATCHED_REPAIR_VS_BASE_CANDIDATE_SOURCES_ACCEPTED',rows,flush=True)

if __name__=='__main__':main()
