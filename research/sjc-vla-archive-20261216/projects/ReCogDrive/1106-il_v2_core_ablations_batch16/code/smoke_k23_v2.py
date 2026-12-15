"""Serial DSW-only K2/K3 native G, A-update and joint F shape/gradient gates."""
from pathlib import Path
import datetime, fcntl, hashlib, json, os, subprocess, sys

R = Path(__file__).resolve().parents[1]
OUT = R / 'a5_k2_k3_extension_v1'


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def neural_gate(library):
    sys.path.insert(0, str(R / 'frozen/train_v1'))
    import b13_common
    b13_common.environment('k23_dsw_shapes')
    import numpy as np, torch
    from b13_il_library import Inputs
    from b13_v1_core import make_model
    from b8s2_model_v1 import native_parts, KEYS
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    lib = read(library)
    K = lib['K']
    baseline = read(R / 'resources/NEW_BASELINE.json')
    cfg = dict(read(baseline['config']['path']), K=K)
    cfg.pop('engineering_recovery', None)
    folder = R / 'feedback' / lib['branch'] / lib['variant'] / f'K{K}/DSW/cases'
    matches = list(folder.glob('*/COMPLETE.json'))
    assert len(matches) == 1
    proof = read(matches[0])
    pack = np.load(proof['arrays']['path'])
    assert proof['teacher32']
    index = proof['index']
    current = Inputs(cfg['driver_conditions']).one(index)
    probes = np.load(R.parent / '1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy', mmap_mode='r')
    e = {name: torch.tensor(np.array(current[name]), device='cuda')[None] for name in ['z', 'mask', 'aux']}
    e['delta'] = torch.tensor(pack['delta'][0], device='cuda')[None]
    e['probe'] = torch.tensor(np.array(probes[index]), device='cuda')[None]
    e['target'] = torch.tensor(pack['teacher_final'][0], device='cuda')[None]
    model = make_model(cfg).cuda()
    model.set_calls(3)
    params = [p for p in model.bridge.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 33742467
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=1e-4)
    output = model(e)
    assert output['trajectory'].shape == (1, K + 1, 8, 3)
    loss = 16 * (output['endpoints'][:, :, -1] - e['target']).square().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    assert torch.isfinite(loss) and torch.isfinite(norm)
    import navsim.agents
    native_agent_path = '/mnt/yehr_workspace/DrivoR/navsim/agents'
    if native_agent_path not in navsim.agents.__path__:
        navsim.agents.__path__.append(native_agent_path)
    parts, _ = native_parts()
    parts.cuda().eval().requires_grad_(False)
    parts['attention'].requires_grad_(True)
    parts['heads'].requires_grad_(True)
    with torch.no_grad():
        query = parts['position'](output['trajectory'].detach().flatten(-2))
    root8 = R.parent / '1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
    scene = np.load(root8 / 'scene.npy', mmap_mode='r')
    ego = np.load(root8 / 'ego.npy', mmap_mode='r')
    h = parts['attention'](query, torch.tensor(np.array(scene[index, :16]), device='cuda')[None])
    h = h + torch.tensor(np.array(ego[index]), device='cuda')[None]
    logits = torch.stack([parts['heads'][key](h).squeeze(-1) for key in KEYS], -1)
    assert logits.shape == (1, K + 1, 6) and torch.isfinite(logits).all()
    labels = torch.tensor(pack['components'][0].mean(1), device='cuda', dtype=torch.float32)[None]
    nc, dac, ttc, ep, ddc, comfort = torch.nn.functional.logsigmoid(logits).unbind(-1)
    import math
    scores = 10 * nc + 13 * dac + 6 * ddc + torch.logsumexp(torch.stack([
        ttc + math.log(14.), ep + math.log(15.), comfort + math.log(2.)], -1), -1) - math.log(31.)
    marginal = torch.tensor(pack['conditional_marginal'][0].mean(1) / 100, device='cuda')[None]
    left, right = torch.triu_indices(K + 1, K + 1, 1, device='cuda')
    gap = marginal[:, left] - marginal[:, right]
    ranking = (torch.nn.functional.softplus(-(scores[:, left] - scores[:, right]) * gap.sign()) * gap.abs()).sum() / gap.abs().sum().clamp_min(1e-5)
    floss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels) + ranking
    floss.backward()
    assert torch.isfinite(floss)
    fparams = list(parts['attention'].parameters()) + list(parts['heads'].parameters())
    assert sum(p.numel() for p in fparams) == 5800966
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fparams)
    return dict(K=K, index=index, A_loss=float(loss.detach()), A_gradient_norm=float(norm),
        F_loss=float(floss.detach()), A_updated_parameters=33742467, F_updated_parameters=5800966,
        A_shape=list(output['trajectory'].shape), F_shape=list(logits.shape),
        joint_candidate_ranking_pairs=len(left), peak_DSW_GPU_bytes=torch.cuda.max_memory_allocated(),
        engineering_update_discarded=True, actual_native_feedback=ref(matches[0]), library=ref(library))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    lockpath = R / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    lock = lockpath.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    rows = []
    for K in [2, 3]:
        path = R / f'libraries/NEW/A5_K_D48_K{K}_C0/COMPLETE.json'
        lib = read(path)
        assert lib['K'] == K and lib['dose'] == 1. and lib['dimension'] == 48
        folder = R / 'feedback' / lib['branch'] / lib['variant'] / f'K{K}'
        if not (folder / 'DSW_GATE.json').exists():
            logs = OUT / 'logs/dsw_v1'
            logs.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, B16_LIBRARY_PATH=str(path), PYTHONDONTWRITEBYTECODE='1',
                PYTHONPATH=os.pathsep.join([str(R / 'frozen/feedback_v1'), str(R / 'frozen/train_v1')]))
            with (logs / f'K{K}_feedback.log').open('x') as f:
                subprocess.run([sys.executable, '-u', '-B', str(R / 'frozen/feedback_v1/b16_feedback_worker.py'),
                    '--scope', 'DSW', '--rank', '0', '--world', '1'], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        row = neural_gate(path)
        rows.append(row)
        print('K23_DSW_ACTUAL_G_A_F_PASS', K, row, flush=True)
    out = OUT / 'resources/DSW_GATE_V2.json'
    with out.open('x') as f:
        json.dump(dict(status='PASS_K2_K3_NATIVE_G_A_F_DSW', time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            rows=rows, serial_one_DSW_card=True, no_formal_queue_submission=True,
            not_a_real16_acceptance=True), f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
