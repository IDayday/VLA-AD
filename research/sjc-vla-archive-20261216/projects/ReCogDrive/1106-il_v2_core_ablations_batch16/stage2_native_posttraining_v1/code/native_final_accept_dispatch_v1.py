"""Queue final independent acceptance after a TUNE-frozen full evaluation."""
from native_common_v1 import *
import argparse, subprocess


def main(exp):
    pointer = ROOT / f'selection/{exp}/CURRENT_REVIEW.json'
    review_path = Path(read(pointer)['path']) if pointer.exists() else ROOT / f'selection/{exp}/CURVE_REVIEW_V1.json'
    review = read(review_path)
    assert review['status'] == 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
    assert not review['decision_uses_TEST']
    segment = review['selected_segment']
    ident = 'b16_' + exp.lower() + '_selected_final_accept_v1'
    cmd = ['/mnt/workspace/compute-pool/bin/pool', 'submit', '--id', ident,
           '--group', 'b16_native_posttraining_v1', '--gpus', '0',
           '--cpus', '8', '--mem-gb', '96', '--priority', '95', '--cwd', str(W)]
    for pop in ['TRAIN', 'TUNE', 'TEST']:
        cmd += ['--require-status', str(ROOT / f'evaluation/{exp}/segment{segment:02d}/{pop}/COMPLETE.json')
                + '=PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION']
    for code in [ROOT / 'code/native_common_v1.py', review_path]:
        cmd += ['--code', str(code)]
    cmd += ['--', 'python', '-u', '-B', str(ROOT / 'code/native_selected_final_accept_v1.py'), exp]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    save(ROOT / 'resources/submitted' / (ident + '.json'), json.loads(result.stdout))
    save(ROOT / f'selection/{exp}/FINAL_ACCEPTANCE_TASK_V1.json', dict(
        status='NATIVE_FINAL_SCIENTIFIC_ACCEPTANCE_QUEUED', experiment=exp,
        review=ref(review_path), selected_segment=segment, task=ident))
    print('NATIVE_FINAL_SCIENTIFIC_ACCEPTANCE_QUEUED', exp, segment, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment')
    main(parser.parse_args().experiment)
