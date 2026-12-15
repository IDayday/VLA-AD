"""Real updated actors, projection/chain replay, gradients and own-neighbor v2 gate."""
from b19_common import *
import argparse, concurrent.futures, multiprocessing, fcntl

def main(branch):
    lock = (B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
    print('WAITING_SHARED_DSW_SINGLE_GPU_LOCK', branch, flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    setup('DSW/' + branch)
    import torch, numpy as np
    from b19_model_v1 import Model
    from b19_metric_v1 import initialize, score
    from transformers.feature_extraction_utils import BatchFeature
    from b13_common import seed
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    data = read(branch_root(branch) / 'pairs/CASES.json'); model = Model(branch)
    checked = []
    chosen = data['pilot_cases'][:2]
    for case in chosen:
        info = model.prepare(case)
        delta = torch.nn.Parameter(torch.zeros(384, device='cuda'))
        edited, stat = model.edit(delta, .02)
        assert torch.equal(edited.detach(), model.z)
        prediction = model.predict(edited, case['token'])
        assert torch.equal(prediction.detach(), info['native'])
        loss = torch.nn.functional.smooth_l1_loss(prediction[:, :2] / prediction.new_tensor([40.,10.]),
                                                 model.target[:, :2] / prediction.new_tensor([40.,10.]))
        loss.backward(); assert torch.isfinite(delta.grad).all() and delta.grad.norm() > 0
        grad = float(delta.grad.norm()); del prediction, edited, delta, loss
        reference = read(Path(model.baseline['populations']['TRAIN']['root']) /
                         'generation/cases' / case['token'] / 'COMPLETE.json')
        expected = np.load(reference['array']['path']); plans = []
        with torch.no_grad():
            for noise in range(5):
                plan = model.predict(None, case['token'], noise)
                torch.manual_seed(seed(case['token'], noise)); torch.cuda.manual_seed_all(seed(case['token'], noise))
                native = model.head.get_action(model.h, BatchFeature(data=dict(
                    his_traj=model.aux[:,:12], status_feature=model.aux[:,12:20])), deterministic=False)['pred_traj'][0]
                error = float((plan - native).abs().max())
                historical_error = float(np.max(abs(plan.cpu().numpy() - expected[noise])))
                assert error < 2e-4 and historical_error < 2e-4
                plans.append(plan.cpu().numpy()); checked.append(dict(index=case['global_index'],noise=noise,
                    full_vs_post_chain_error=error,historical_plan_error=historical_error,gradient=grad))
        model.verify()
        with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize,initargs=(branch,)) as pool:
            result = pool.submit(score,dict(case=case,records=[dict(arm='Base',noise=n,trajectory=p)
                                 for n,p in enumerate(plans)])).result(timeout=300)
        assert abs(result[0]['conditional_ePDMS'] - case['baseline_ePDMS_S0']) < 1e-8
        assert max(abs(r['population_marginal_scaled']) for r in result) < 1e-8
    save(branch_root(branch) / 'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json',dict(
        status='PASS_B19_UPDATED_BASE_DSW_CHAIN_GRADIENT_OWN_NEIGHBOR_V2',branch=branch,model=model.identity,
        comparisons=checked,original_parameters_frozen=True,zero_edit_exact=True,
        v2_fixed_neighbors_are_own_updated_Base=True,own_Base_marginal_zero=True,
        actual_single_DSW_GPU=True,not_a_real16_gate=True))
    print('B19_DSW_MODEL_AND_V2_GATE_PASS',branch,flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES)
    main(p.parse_args().branch)
