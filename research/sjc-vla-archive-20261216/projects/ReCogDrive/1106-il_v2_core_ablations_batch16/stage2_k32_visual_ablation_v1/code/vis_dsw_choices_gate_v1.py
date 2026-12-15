"""Formal-batch scorer replay, input isolation, and single-GPU choice fixtures."""
from vis_common_v1 import *
import fcntl
import subprocess


def golden_reference():
    setup('golden_formal_F')
    import numpy as np
    import torch
    from b8s2_model_v1 import native_parts
    from vis_model_v1 import Joint
    torch.set_num_threads(1); torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    base = read(B16 / 'resources/NEW_BASELINE.json')
    sources = read(ROOT / 'manifests/SOURCES_V1.json')
    meta = read(NV / 'resources/DATA.json')
    parts, _ = native_parts(); parts.cuda().eval().requires_grad_(False)
    value = torch.load(base['scorer']['path'], map_location='cpu', weights_only=False, mmap=True)
    model = Joint(parts, 'REF').cuda().eval().requires_grad_(False)
    model.attention.load_state_dict(value['attention']); model.heads.load_state_dict(value['heads'])
    pred = read(sources['behavior_prediction']['path'])
    payload = np.load(pred['result']['path']); plans = payload['trajectories']; payload.close()
    ix = np.asarray(meta['indices']['TUNE'][:256])
    needed = sorted({int(i)//256 for i in ix})
    queries = {}
    with torch.no_grad():
        for chunk in needed:
            q = parts['position'](torch.tensor(plans[chunk*256:(chunk+1)*256], device='cuda').flatten(2))
            for i in ix:
                if int(i)//256 == chunk:
                    queries[int(i)] = q[int(i)%256].detach()
    del plans
    scene = np.load(B8 / 'cache/native_scene_v1/scene.npy', mmap_mode='r')
    ego = np.load(B8 / 'cache/native_scene_v1/ego.npy', mmap_mode='r')
    output = []; logits_out = []
    with torch.no_grad():
        for first in range(0, len(ix), 128):
            ids = ix[first:first+128]
            logits, scores = model(torch.stack([queries[int(i)] for i in ids]),
                torch.tensor(np.array(ego[ids]), device='cuda'),
                torch.tensor(np.array(scene[ids, :16]), device='cuda'))
            output.append(scores.cpu().numpy()); logits_out.append(logits.cpu().numpy())
    gold_path = Path(base['scorer']['path']).parent / 'evaluation/TUNE/COMPLETE.json'
    truth = np.load(read(gold_path)['result']['path'])
    assert np.array_equal(truth['indices'][:256], ix)
    scores = np.concatenate(output); logits = np.concatenate(logits_out)
    score_error = float(abs(scores-truth['scores'][:256]).max())
    logits_error = float(abs(logits-truth['component_logits'][:256]).max())
    assert score_error <= 2e-4 and logits_error <= 2e-4
    assert np.array_equal(scores.argmax(1), truth['choice'][:256])
    save(ROOT / 'engineering/FORMAL_CORE_SCORER_REPLAY_V1.json', dict(status='PASS_FROZEN_FORMAL_K32_SCORER_REPLAY',
        time=stamp(), source_F=base['scorer'], source_result=ref(gold_path), cases=256,
        score_max_error=score_error, logits_max_error=logits_error, all_choices_exact=True,
        original_global_position_batches256_and_F_batches128=True,
        no_training_or_new_model_score_claim=True))
    print('VISUAL_FORMAL_K32_SCORER_GOLDEN_PASS', score_error, logits_error, flush=True)


def main():
    folder = ROOT / 'engineering/DSW_choices_v1'
    folder.mkdir(parents=True, exist_ok=True)
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    lock = lockpath.open('a+'); fcntl.flock(lock, fcntl.LOCK_EX)
    if not (ROOT / 'engineering/FORMAL_CORE_SCORER_REPLAY_V1.json').exists():
        golden_reference()
    for mode in ['NO_DINO', 'REUSE_RCD']:
        proof = folder / (mode + '.json')
        if proof.exists():
            continue
        logpath = folder / (mode + '.log')
        with logpath.open('x') as log:
            subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'code/vis_evaluate_v1.py'), 'rank',
                '--mode', mode, '--population', 'TUNE', '--scope', 'DSW_CHOICES_V1',
                '--weight-scope', 'DSW_TWO_UPDATES_V2', '--world', '1', '--rank', '0',
                '--limit', '2048', '--epochs', '0,1'],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1'),
                stdout=log, stderr=subprocess.STDOUT, check=True)
        cfg = read(ROOT / 'configs' / (mode + '.json'))
        rows = []
        for epoch in [0, 1]:
            source = Path(cfg['workflow_root']) / f'choices/DSW_CHOICES_V1/TUNE/epoch{epoch}/rank00.json'
            assert read(source)['scenes'] == 2048
            rows.append(ref(source))
        save(proof, dict(status='PASS_VISUAL_F_DSW_ORDINARY_CHOICE_FIXTURE', time=stamp(), mode=mode,
            epochs=[0, 1], scenes=2048, batch=128, rows=rows,
            actual16_and_full_formal_evaluation_still_required=True))
        print('VISUAL_DSW_CHOICE_FIXTURE_PASS', mode, flush=True)
    save(folder / 'COMPLETE.json', dict(status='PASS_BOTH_VISUAL_F_DSW_CHOICE_FIXTURES', time=stamp(),
        rows=[ref(folder / (m + '.json')) for m in ['NO_DINO', 'REUSE_RCD']]))


if __name__ == '__main__':
    main()
