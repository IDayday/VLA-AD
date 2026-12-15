"""Early raw-runtime smoke using two-update F fixtures, never a model result."""
from vis_common_v1 import *
import argparse
import fcntl
import pickle
import time


def main(mode):
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lock = lockpath.open('a+'); fcntl.flock(lock, fcntl.LOCK_EX)
    setup('raw_runtime_fixture_' + mode)
    import b13_common
    b13_common.environment('visual/raw_fixture/' + mode, 'legacy')
    sys.path[:0] = [str(ROOT / 'code'), str(B16 / 'code'),
        str(W / '1106-il_v2_k32_cross_benchmark_evaluation/frozen/performance_v1')]
    import numpy as np
    import torch
    from b13_v1_core import Data
    from vis_data_v2 import Features
    from vis_model_v1 import proxy
    from vis_deployment_runtime_v1 import Runtime, payload
    from b8s2_model_v1 import KEYS
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    helper = read(ROOT / 'engineering/DEPLOYMENT_AFFINE_HELPER_SOURCE_V1.json')
    assert ref(helper['helper']['path']) == helper['helper']
    base = read(B16 / 'resources/NEW_BASELINE.json')
    cfg = read(base['config']['path']); own = read(ROOT / 'configs' / (mode + '.json'))
    folder = ROOT / 'engineering/raw_runtime_fixture_v2' / mode; folder.mkdir(parents=True, exist_ok=True)
    config = folder / 'DRIVING_CONFIG.json'; save(config, dict(cfg, visual_mode=mode))
    fixed = np.array(np.load(cfg['delta_path'], mmap_mode='r')[0])
    path = folder / 'FIXED_SHIFTS.npy'; assert not path.exists(); np.save(path, fixed)
    entry = dict(config=ref(config), auxiliary=base['auxiliary'],
        scorer=ref(Path(own['workflow_root']) / 'F/DSW_TWO_UPDATES_V2/epoch1/weights.pt'),
        fixed_delta=ref(path), Base_only=False, visual_mode=mode)
    start = time.perf_counter(); cpu = time.process_time()
    runtime = Runtime(entry); data = Data(cfg)
    assert runtime.image_backbone is None
    features = Features(raw_fallback=True) if mode == 'REUSE_RCD' else None
    ego = np.load(B8 / 'cache/native_scene_v1/ego.npy', mmap_mode='r')
    meta = read(NV / 'resources/DATA.json')
    source = read(base['feedback']['path'])
    trajectories = np.load(source['arrays']['trajectories'], mmap_mode='r')
    rows = []
    for index in meta['indices']['TUNE'][:2]:
        row = meta['rows'][index]
        with Path(row['raw_path']).open('rb') as f:
            frames = pickle.load(f)
        j = int(row['frame_index']); assert frames[j]['token'] == row['token']
        states = [{k: np.asarray(frame[k]).tolist() for k in ['ego2global_translation', 'ego2global_rotation', 'ego_dynamic_state', 'driving_command']}
            for frame in frames[j-3:j+1]]
        case = dict(index=index, token=row['token'], session=row['session'], raw_states=states,
            images=[str(Path(row['sensor_root']) / frames[j]['cams']['CAM_F0']['data_path'])])
        result = runtime.run(payload(case), variant='batch_kv_overlap', keep=True)
        actual = runtime.last; cached = data.batch([index])
        assert result['original_visual_calls'] == 1 and result['independent_DINO_calls'] == 0
        assert torch.equal(actual['mask'], cached['mask'])
        errors = dict(z=float((actual['z']-cached['z']).abs().max()),
            aux=float((actual['aux']-cached['aux']).abs().max()),
            delta=float((actual['delta']-cached['delta']).abs().max()))
        assert errors['z'] < 5e-5 and errors['aux'] == 0 and errors['delta'] < 2e-5
        with torch.no_grad():
            scene = torch.zeros((1, 16, 256), device='cuda') if features is None else runtime.scene_adapter(features.one(index)[None].cuda())
            query = actual['q'].cuda(); ee = torch.tensor(np.array(ego[index:index+1]), device='cuda')
            hidden = runtime.parts['attention'](query, scene) + ee
            logits = torch.stack([runtime.parts['heads'][key](hidden).squeeze(-1) for key in KEYS], -1)
            scores = proxy(logits)
        errors.update(scene=float((actual['scene']-scene.cpu()).abs().max()),
            ego=float((actual['ego']-ee.cpu()).abs().max()), scores=float((actual['scores']-scores.cpu()).abs().max()))
        assert errors['scene'] < 2e-4 and errors['ego'] < 2e-5 and errors['scores'] < 2e-4
        assert result['choice'] == int(scores[0].argmax())
        errors['trajectory_S0'] = float(abs(np.asarray(result['trajectory'])-trajectories[index, result['choice'], 0]).max())
        assert errors['trajectory_S0'] < 2e-4, errors
        rows.append(dict(index=index, token=row['token'], choice=result['choice'], errors=errors,
            original_visual_calls=1, independent_DINO_calls=0))
        runtime.last = None
        print('VISUAL_RAW_FIXTURE_CASE_PASS', mode, index, errors, flush=True)
    save(folder / 'COMPLETE.json', dict(status='PASS_VISUAL_RAW_RUNTIME_DSW_ENGINEERING_FIXTURE', time=stamp(),
        mode=mode, entry=entry, rows=rows, no_TEST_used=True, no_model_result_or_formal_latency_claim=True,
        two_update_fixture_F_only=True, no_new_training=True, own_final_F_gate_still_required=True,
        parameter_counts=runtime.parameter_counts, CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.perf_counter()-start, peak_GPU_bytes=torch.cuda.max_memory_allocated()))
    print('VISUAL_RAW_RUNTIME_EARLY_DSW_PASS', mode, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    main(p.parse_args().mode)
