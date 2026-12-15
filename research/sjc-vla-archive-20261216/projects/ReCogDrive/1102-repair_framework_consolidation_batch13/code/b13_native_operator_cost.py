"""CPU repair-vector kernel cost; explicitly NOT raw-image deployment latency."""
from b13_common import *


def main():
    environment('native_core_space/operator_cost', 'v2'); check_code()
    import numpy as np, torch, pickle, platform
    from b13_il_library import Inputs
    from b13_expert_fit import modules
    from b13_native_core_space import load_sources
    torch.set_num_threads(1)
    _, ops = modules()
    base = ROOT/'stage3d_native_core_space_v1'
    assert read(base/'FINAL_DELIVERY.json')['status'] == 'PASS_B13_NATIVE_CORE_SPACE_INDEPENDENT_FINAL_DELIVERY'
    assets = load_sources(); native = assets['ALLTRAIN']['state']
    panel = read(ROOT/'stage7_deployment/PROTOCOL.json')
    ids = panel['main_indices']; assert len(ids) >= 128
    reader = Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json')
    inputs = {int(i): reader.one(int(i)) for i in ids}
    original = np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy', mmap_mode='r')
    banks = [('FORMAL_NATIVE_D48', native['space']['basis'], native['space']['center'], native['D0'],
              [(r['method'], r['common']['centroid_coefficients'], r['MLP']) for r in assets['native_selected']], None)]
    for name in ['NATIVE_D64', 'NATIVE_FULL384']:
        fit = read(base/f'libraries/{name}/fold-1/COMPLETE.json')
        p = pickle.loads(Path(fit['artifact']['path']).read_bytes())
        methods = read(base/f'feedback/{name}/BANK_SELECTION.json')['families']
        entries = [(method, e['centroid_D0'], e['MLP']) for method, e in zip(methods, p['experts'])]
        truth = np.load(read(base/f'feedback/{name}/merged/COMPLETE.json')['delta_path'], mmap_mode='r')
        banks.append((name, p['basis'], p['center'], p['D0'], entries, truth))
    records = []
    for name, basis, center, D0, entries, truth in banks:
        models = []
        fixed = []
        parameters = 0
        for method, q, saved in entries:
            shift = (2*q)@basis.T
            shift *= min(1., 2*D0/max(float(np.sqrt(np.square(shift).mean())), 1e-20))
            fixed.append((1.5*shift).astype(np.float32))
            model = None
            if method == 'mlp':
                model = ops.old.make_mlp(basis.shape[1], saved['seed'], 'cpu')
                model.load_state_dict(saved['model']); model.eval().requires_grad_(False)
                parameters += sum(v.numel() for v in model.parameters())
            models.append(model)
        def construct(data):
            mean = data['z'][data['mask']].astype(np.float64).mean(0)
            x = (mean-center)@basis
            out = [np.zeros(384, np.float32)]
            for slot, (method, _, saved) in enumerate(entries):
                if method != 'mlp':
                    out.append(fixed[slot]); continue
                value = torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                with torch.no_grad():
                    q = models[slot](value)[0].numpy().astype(np.float64)*saved['D0']
                shift = (2*q)@basis.T
                shift *= min(1., 2*D0/max(float(np.sqrt(np.square(shift).mean())), 1e-20))
                out.append((1.5*shift).astype(np.float32))
            return np.stack(out)
        errors = []
        for i in ids:
            expected = np.asarray(original[i])*np.float32(1.5) if truth is None else np.asarray(truth[i])
            error = float(abs(construct(inputs[i])-expected).max()); assert error < 2e-6
            errors.append(error)
        for j in range(32): construct(inputs[ids[j % len(ids)]])
        elapsed = []
        for repetition in range(5):
            for i in ids:
                begin = time.perf_counter_ns(); construct(inputs[i]); elapsed.append((time.perf_counter_ns()-begin)/1e6)
        records.append(dict(library=name, rank=basis.shape[1], conditional_MLPs=len([m for m in models if m is not None]),
                            conditional_parameters=parameters, calls=len(elapsed), warmup=32,
                            P50_ms=float(np.median(elapsed)), P95_ms=float(np.quantile(elapsed, .95)),
                            maximum_delta_error_vs_accepted_feedback=max(errors)))
    path = base/'ONLINE_REPAIR_KERNEL_COST.json'
    atomic(path, dict(status='PASS_B13_NATIVE_CORE_REPAIR_KERNEL_COST_AND_DELTA_PARITY', time=stamp(),
        CPU=platform.processor(), host=platform.node(), torch_threads=1,
        scenes=len(ids), repetitions=5, same_frozen_panel=ref(ROOT/'stage7_deployment/PROTOCOL.json'), records=records,
        includes='valid original interface Token FP64 pooling, projection, selected two MLPs, RMS cap and nine repair vectors',
        excludes='image preprocessing, VLM, I/O, tensor upload/broadcast, auxiliary model, scoring and original action generation',
        fixed_directions_precomputed_for_all_three_banks=True,
        not_raw_image_end_to_end=True, cannot_add_kernel_P50_to_existing_end_to_end_P50=True,
        no_weights_candidates_or_scores_changed=True), True)
    print('NATIVE_REPAIR_KERNEL_COST_PARITY_PASS', json.dumps(records), flush=True)


if __name__ == '__main__':
    main()
