"""Queue only the ready visual preprocessing, real16 and full F courses.

Full evaluation / deployment are separately appended; this manifest is not a
completion claim. Priorities follow both K23 and B21, ahead of routine CPT eval.
"""
from vis_common_v1 import *
import subprocess

CLI = '/mnt/workspace/compute-pool/bin/pool'


def submit(ident, gpus, cpus, mem, deps, code, args, requires=()):
    proof = ROOT / 'resources/submissions' / (ident + '.json')
    if proof.exists():
        return ident
    argv = [CLI, 'submit', '--id', ident, '--group', GROUP, '--gpus', str(gpus),
        '--cpus', str(cpus), '--mem-gb', str(mem), '--priority', str(40 if gpus else 39),
        '--cwd', str(ROOT), '--stall-seconds', '1800', '--env', 'PYTHONDONTWRITEBYTECODE=1']
    for dep in deps:
        argv += ['--after', dep]
    for path in code:
        argv += ['--code', str(path)]
    for path, expected in requires:
        argv += ['--require-status', str(path) + '=' + expected]
    argv += ['--', '{python}', '-u', '-B'] + list(map(str, args))
    value = json.loads(subprocess.check_output(argv, text=True))
    save(proof, value)
    return ident


def main():
    assert read(ROOT / 'engineering/DSW_training_v2/COMPLETE.json')['status'] == 'PASS_BOTH_VISUAL_F_DSW_TRAINING_GATES'
    assert read(ROOT / 'engineering/RAW_VISION_IDENTITY_DSW_V1.json')['status'] == 'PASS_CURRENT_IL_RAW_VISUAL_AND_PACKED_CPU_GPU_IDENTITY'
    assert read(ROOT / 'cache/pooled_v1/DSW/shard00/COMPLETE.json')['status'] == 'PASS_VISUAL_SPATIAL_SHARD'
    training_code = [ROOT / 'code' / x for x in ['vis_common_v1.py', 'vis_model_v1.py', 'vis_data_v2.py', 'vis_train_v2.py']]
    training_code += [ROOT / 'manifests/SOURCES_V1.json', B16 / 'resources/TRAIN_BUILD.json']
    pack_code = [ROOT / 'code' / x for x in ['vis_common_v1.py', 'vis_model_v1.py', 'vis_pack_v1.py']]
    packs = []
    for shard in range(4):
        packs.append(submit(f'b16_vis_k32_spatial_pack_s{shard:02d}_v1', 0, 4, 96, [], pack_code,
            [ROOT / 'code/vis_pack_v1.py', 'pack', '--shard', shard]))
    merged = submit('b16_vis_k32_spatial_pack_accept_v1', 0, 4, 64, packs, pack_code,
        [ROOT / 'code/vis_pack_v1.py', 'merge'])
    models = []
    for mode, key in [('NO_DINO', 'no_dino'), ('REUSE_RCD', 'reuse_rcd')]:
        config = ROOT / 'configs' / (mode + '.json')
        gate = submit('b16_vis_k32_' + key + '_actual16_v1', 16, 64, 256, [], training_code + [config],
            [ROOT / 'code/vis_launch_train_v1.py', '--mode', mode, '--scope', 'REAL16_TWO_UPDATES_V1', '--steps', '2'])
        accepted = submit('b16_vis_k32_' + key + '_actual16_accept_v1', 0, 8, 48, [gate], [ROOT / 'code/vis_common_v1.py'],
            [ROOT / 'code/vis_accept_real16_v1.py', '--mode', mode])
        requirements = [(ROOT / 'acceptance' / (mode + '_REAL16_V1.json'), 'PASS_VISUAL_F_REAL16_INITIALIZATION_EXPOSURE_AND_UPDATES')]
        dependencies = [accepted] + ([merged] if mode == 'REUSE_RCD' else [])
        train = submit('b16_vis_k32_' + key + '_F_four_epochs_v1', 16, 64, 256, dependencies,
            training_code + [config], [ROOT / 'code/vis_launch_train_v1.py', '--mode', mode], requirements)
        models.append(dict(mode=mode, config=ref(config), real16=gate, real16_accept=accepted, full_F=train))
    save(ROOT / 'resources/PREPARATION_AND_F_TASKS_V1.json', dict(status='SUBMITTED_TWO_VISUAL_REAL16_AND_FULL_F_COURSES',
        time=stamp(), spatial_packs=packs, spatial_pack_merge=merged, models=models,
        GPU_priority=40, CPU_priority=39, no_cross_batch_completion_dependency=True,
        full_evaluation_and_deployment_DAG_to_be_appended=True, no_original_G_A_or_library_retraining=True))
    print('VISUAL_REAL16_AND_F_COURSES_SUBMITTED', flush=True)


if __name__ == '__main__':
    main()
