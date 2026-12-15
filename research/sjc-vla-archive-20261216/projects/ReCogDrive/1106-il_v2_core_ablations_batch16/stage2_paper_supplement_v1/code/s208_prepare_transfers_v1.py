"""Clone accepted transfer engineering, bind the other two TUNE-selected weights."""
from pathlib import Path
import ast
import json
import shutil
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
WORKSPACE = B16.parent
X = WORKSPACE / '1106-il_v2_k32_cross_benchmark_evaluation'


def main():
    binding = read(X / 'resources/FINAL_TRANSFER_BINDING_V3.json')
    source = Path(binding['root'])
    assert ref(source / 'resources/MODEL_FINAL.json') == binding['frozen_transfer_model']
    records = read(X / 'resources/WORKFLOW_ACCEPTANCE_V3.json')
    models = next(group for group in records['groups'] if group['dose'] == 1.)['models']
    prepared = []
    for seed in [20261026, 20261028]:
        model = next(item for item in models if item['seed'] == seed)
        cfg = read(model['config']['path']); assert ref(model['config']['path']) == model['config']
        workflow = Path(cfg['workflow_root'])
        selection = read(workflow / 'scorers' / cfg['name'] / 'formal/SELECTION.json')
        assert not selection['uses_TEST'] and selection['epoch'] == model['epoch']
        auxiliary = workflow / 'runs' / cfg['name'] / 'formal/epoch4/weights.pt'
        scorer = workflow / 'scorers' / cfg['name'] / f'formal/epoch{selection["epoch"]}/weights.pt'
        assert auxiliary.exists() and scorer.exists()
        target = ROOT / f'S208_transfers/S{seed}'
        for name in ['code', 'resources', 'runtime']: (target / name).mkdir(parents=True, exist_ok=False)
        shutil.copytree(source / 'frozen', target / 'frozen', ignore=shutil.ignore_patterns('__pycache__'))
        for file in (target / 'frozen').rglob('*.py'):
            text = file.read_text().replace(str(source), str(target))
            ast.parse(text); file.write_text(text)
        for file in (source / 'code').glob('*.py'):
            text = file.read_text().replace(str(source), str(target))
            ast.parse(text); (target / 'code' / file.name).write_text(text)
        final = dict(name=cfg['name'], K=32, dose=1., seed=seed, epoch=selection['epoch'],
                     config=model['config'], auxiliary=ref(auxiliary), scorer=ref(scorer),
                     score=next(row['ePDMS'] for row in model['rows'] if row['population'] == 'TEST' and row['main']),
                     selection_uses_TEST=False,
                     selection='Predeclared other two K32/lambda1 training seeds; per-seed epoch selected on complete TUNE; no transfer-score selection.',
                     source_main_comparison=ref(B16 / 'resources/NEW_BASELINE.json'))
        save(target / 'resources/FINAL_MODEL.json', final)
        entry = dict(policy='IL_REPAIR', label=cfg['name'], Base_only=False, K=32,
                     dose=1., seed=seed, epoch=selection['epoch'], config=model['config'],
                     auxiliary=ref(auxiliary), scorer=ref(scorer),
                     original_TEST_score=final['score'], selection_uses_TEST=False)
        save(target / 'resources/MODEL_FINAL.json', dict(
            status='FROZEN_K32_CROSS_BENCHMARK_POLICY', policies=[entry],
            selection=ref(target / 'resources/FINAL_MODEL.json')))
        shutil.copy2(source / 'resources/EPISODES.json', target / 'resources/EPISODES.json')
        (target / 'runtime/map_cache').symlink_to(X / 'runtime/map_cache', target_is_directory=True)
        if (source / 'runtime/torch_extensions').exists():
            shutil.copytree(source / 'runtime/torch_extensions', target / 'runtime/torch_extensions')
        files = [ref(file) for directory in ['code', 'frozen'] for file in (target / directory).rglob('*.py')]
        save(target / 'resources/PREPARED_V1.json', dict(
            status='READY_B16_S208_FROZEN_OTHER_SEED_TRANSFER', source_accepted_transfer=binding,
            model=ref(target / 'resources/MODEL_FINAL.json'), files=files,
            no_previous_policy_observations_or_episodes_copied=True,
            existing_models_not_retrained=True, both_controllers_and_five_noises=True))
        prepared.append(dict(seed=seed, root=str(target), model=ref(target / 'resources/MODEL_FINAL.json')))
    save(ROOT / 'resources/S208_TRANSFER_PREPARATION_V1.json', dict(
        status='READY_B16_S208_TWO_OTHER_FROZEN_SEED_TRANSFER_PACKAGES', models=prepared,
        DSW_and_real16_and_full_evaluation_pending=True, primary_main_model_unchanged=True))
    print('S208_TRANSFER_PACKAGES_READY', len(prepared), flush=True)


if __name__ == '__main__':
    main()
