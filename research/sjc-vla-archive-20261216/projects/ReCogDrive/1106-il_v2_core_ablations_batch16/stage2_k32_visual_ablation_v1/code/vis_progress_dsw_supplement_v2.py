"""Reuse the accepted 2048 rows; add 128 for a deliberately unequal 16-way gate."""
from vis_common_v1 import *
import fcntl
import subprocess


def main():
    import numpy as np
    lock = (B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    for mode in ['NO_DINO', 'REUSE_RCD']:
        cfg = read(ROOT / 'configs' / (mode + '.json'))
        base = Path(cfg['workflow_root']) / 'choices'
        out = ROOT / 'engineering/progress_dsw_v2' / mode; out.mkdir(parents=True, exist_ok=True)
        log = out / 'last_128.log'
        with log.open('x') as f:
            # These are 17 logical data chunks on ONE DSW card, not 17 devices.
            command = [sys.executable, '-u', '-B', str(ROOT / 'code/vis_evaluate_v2.py'), 'rank',
                '--mode', mode, '--population', 'TUNE', '--scope', 'DSW_LAST128_PROGRESS_V2',
                '--weight-scope', 'DSW_TWO_UPDATES_V2', '--limit', '2176', '--epochs', '0,1',
                '--rank', '16', '--world', '17']
            subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'), stdout=f, stderr=subprocess.STDOUT, check=True)
        rows = []
        for epoch in [0, 1]:
            old = np.load(read(base / f'DSW_CHOICES_V1/TUNE/epoch{epoch}/rank00.json')['result']['path'])
            extra = np.load(read(base / f'DSW_LAST128_PROGRESS_V2/TUNE/epoch{epoch}/rank16.json')['result']['path'])
            assert len(old['indices']) == 2048 and len(extra['indices']) == 128
            values = {key: np.concatenate([old[key], extra[key]]) for key in ['indices', 'scores', 'component_logits', 'choice']}
            assert len(np.unique(values['indices'])) == 2176
            assert np.array_equal(values['indices'], np.asarray(read(NV / 'resources/DATA.json')['indices']['TUNE'][:2176]))
            assert np.array_equal(values['choice'], values['scores'].argmax(1))
            path = out / f'epoch{epoch}_REFERENCE.npz'; assert not path.exists(); np.savez(path, **values)
            rows.append(dict(epoch=epoch, result=ref(path), reused=2048, added_DSW=128))
        save(out / 'COMPLETE.json', dict(status='PASS_DSW_2176_UNEVEN_GATE_REFERENCE', time=stamp(),
            mode=mode, scenes=2176, rows=rows, same_existing_two_update_F=True,
            same_global_position256_and_F128_batches=True, one_DSW_card=True,
            logical_chunk_index16_world17_not_a_multicard_claim=True))
        print('VISUAL_DSW_2176_REFERENCE_PASS', mode, flush=True)
    save(ROOT / 'engineering/progress_dsw_v2/COMPLETE.json', dict(status='PASS_BOTH_DSW_UNEVEN_PROGRESS_REFERENCES', time=stamp()))


if __name__ == '__main__':
    main()
