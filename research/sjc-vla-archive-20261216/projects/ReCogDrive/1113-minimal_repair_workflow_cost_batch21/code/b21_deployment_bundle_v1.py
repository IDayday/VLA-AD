"""Own-library deployable manifests and an independent raw-image DSW replay gate."""
from b21_native_setup_v1 import *
import argparse, importlib.util


def entry_for(group):
    cfgpath = ROOT / 'configs' / (group + '.json')
    cfg = read(cfgpath)
    workflow = Path(cfg['workflow_root'])
    frozen = read(workflow / 'F_FROZEN_SELECTION.json')
    assert frozen['status'] == 'FROZEN_B21_F_BY_COMPLETE_TUNE_ONLY'
    assert frozen['all_curves_complete'] and frozen['uses_TEST'] is False
    a = workflow / 'runs' / cfg['name'] / 'formal'
    accepted = read(a / 'B21_COST_AND_COURSE_ACCEPTANCE.json')
    assert accepted['completed_epochs'] == 4 and accepted['world'] == 16
    assert accepted['selected_A_epoch'] == 4 and not accepted['engineering_only']
    assert sha(frozen['weights']['path']) == frozen['weights']['sha256']
    library = ROOT / group / 'library/v1/COMPLETE.json'
    bank = read(library)
    assert bank['group'] == group and bank['TRAIN_only'] and bank['no_CEM']
    return dict(status='FROZEN_B21_OWN_DEPLOYMENT_ENTRY', group=group, time=stamp(),
        config=ref(cfgpath), library=ref(library),
        auxiliary=ref(a / 'epoch4/weights.pt'), scorer=frozen['weights'],
        scorer_freeze=ref(workflow / 'F_FROZEN_SELECTION.json'),
        runtime=ref(ROOT / 'code/b21_deployment_runtime_v1.py'),
        runtime_helper=ref(ROOT / 'code/affine_kv.py'),
        frozen_native_modules=ref(ROOT / 'manifests/DEPLOYMENT_NATIVE_MODULES_V1.json'),
        runtime_derivation=ref(ROOT / 'engineering/DEPLOYMENT_RUNTIME_DERIVATION_V1.json'),
        original_head_source=ref(cfg['native_head_source']),
        pretrained_IL=ref(NV / 'il_baseline/resources/MODEL.json'),
        protocol=dict(current_front_only=True, real_TRAIN_only=True, K=32, D=48,
            native_alpha=2., native_cap_D0=2., dose=1., candidate_order='Base then canonical 32 experts',
            auxiliary_steps=3, original_G_steps=5, A_epoch_fixed=4,
            F_epoch=frozen['epoch'], F_epoch_selected_by_complete_TUNE_only=True,
            choice='S0 information, one fixed expert for S0-S4',
            actual_all_candidate_G_generation_at_inference=False,
            auxiliary_not_a_reusable_original_G_prefix=True),
        no_historical_A_F_loaded=True, own_bank_used_even_for_G2=True,
        original_pretrained_backbones_are_external_read_only_dependencies=True)


def prepare(group):
    folder = ROOT / group / 'deployment/v1'
    path = folder / 'ENTRY.json'
    if path.exists():
        old = read(path)
        for key in ['config', 'library', 'auxiliary', 'scorer', 'runtime', 'runtime_helper', 'frozen_native_modules', 'runtime_derivation']:
            assert sha(old[key]['path']) == old[key]['sha256']
        return path
    entry = entry_for(group)
    save(path, entry)
    readme = folder / 'README.md'
    assert not readme.exists()
    readme.write_text('''# 第21批独立部署入口

`ENTRY.json` 固定本组库、A E4、完整 TUNE 选择的 F 及其 SHA。
原始 IL／DrivoR 公开预训练依赖按清单只读引用，不复制或修改。

在既有研究环境中先调用 `b21_native_setup_v1.native_setup`，再导入
`b21_deployment_runtime_v1.Runtime`，传入 `ENTRY.json` 的 JSON 对象。
使用 `b21_raw_prefix_v3.Cases().one(index)` 取得原图路径与原始车辆状态，
`b21_deployment_runtime_v1.payload(case)` 读取真实 JPEG；
`Runtime.run(payload, variant='batch_kv_overlap', output_noise=n)` 输出轨迹。
评分始终读取 S0 辅助摘要，`n=0..4` 只改变最终原 G 的动作噪声。
九候选／四视角历史接口均不适用于此清单：本组是单前视 33 候选。
每个场景只执行选中的原 G 五步，辅助三步不能作为其前三步复用。

该入口必须通过 `DSW_RAW_REPLAY.json` 后才接受为可部署交付。
单场景 DSW 回放是正确性检查，不是新的正式时延基准。
''')
    return path


def replay(group):
    native_setup('deployment/' + group)
    import numpy as np, torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1, 'DSW one-card replay only'
    path = prepare(group)
    entry = read(path)
    module_path = ROOT / 'code/b21_deployment_runtime_v1.py'
    spec = importlib.util.spec_from_file_location('b21_own_deployment_runtime', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = module.Runtime(entry)
    from b21_raw_prefix_v3 import Cases
    from b13_il_library import Inputs
    cases = Cases()
    cfg = read(entry['config']['path'])
    inputs = Inputs(cfg['driver_conditions'])
    workflow = Path(cfg['workflow_root'])
    frozen = read(entry['scorer_freeze']['path'])
    selected = next(r for r in read(workflow / 'F_choices/TUNE/formal/COMPLETE.json')['rows']
                    if r['epoch'] == frozen['epoch'])
    choices = np.load(selected['result']['path'])
    byindex = {int(i): j for j, i in enumerate(choices['indices'])}
    predicted = read(workflow / 'predictions' / cfg['name'] / 'TRAIN_TUNE/COMPLETE.json')
    summaries = np.load(predicted['result']['path'])
    summary_rows = {int(i): j for j, i in enumerate(summaries['indices'])}
    ids = cases.data['indices']['TUNE']
    ids = [ids[j] for j in [0, 1, 100, 101]]
    bank = np.load(read(entry['library']['path'])['artifact']['path'])['delta']
    from b10_driver_teacher import sample_chain
    rows = []
    for index in ids:
        case = cases.one(index)
        result = runtime.run(module.payload(case), variant='batch_kv_overlap', keep=True)
        current = inputs.one(index)
        assert np.array_equal(runtime.last['mask'].numpy()[0], current['mask'])
        errors = dict(interface=float(abs(runtime.last['z'].numpy()[0] - current['z']).max()),
            aux=float(abs(runtime.last['aux'].numpy()[0] - current['aux']).max()),
            physical_library=float(abs(runtime.last['delta'].numpy()[0] - bank).max()))
        assert errors['interface'] < 2e-4 and errors['aux'] < 1e-6 and errors['physical_library'] == 0
        assert result['choice'] == int(choices['choice'][byindex[index]]), (index, result['choice'])
        errors['scores'] = float(abs(runtime.last['scores'].numpy()[0] - choices['scores'][byindex[index]]).max())
        assert errors['scores'] < 2e-4, errors
        with torch.no_grad():
            qref = runtime.parts['position'](torch.tensor(
                summaries['trajectories'][summary_rows[index]], device='cuda')[None].flatten(-2))
            errors['query'] = float(abs(runtime.last['q'].numpy() - qref.cpu().numpy()).max())
            selected_z = torch.tensor(current['z'], device='cuda')[None]
            selected_z += torch.tensor(current['mask'], device='cuda')[None, :, None] * torch.tensor(
                bank[result['choice']], device='cuda')[None, None]
            aux = torch.tensor(current['aux'], device='cuda')[None]
            _, plan = sample_chain(runtime.head, selected_z, aux, case['token'], noise=0)
        errors['final_original_G_trajectory'] = float(abs(np.asarray(result['trajectory']) - plan.cpu().numpy()).max())
        assert errors['query'] < 2e-4 and errors['final_original_G_trajectory'] < 2e-4, errors
        rows.append(dict(index=index, token=case['token'], choice=result['choice'], maximum_errors=errors))
        print('B21_OWN_DEPLOYMENT_RAW_REPLAY', group, index, errors, flush=True)
    save(path.parent / 'DSW_RAW_REPLAY.json', dict(status='PASS_B21_OWN_DEPLOYMENT_RAW_IMAGE_REPLAY',
        time=stamp(), entry=ref(path), rows=rows, one_DSW_card=True, no_TEST_used=True,
        original_G_trajectory_checked=True, own_bank_verified=True,
        original_runtime_operations_derivation=ref(ROOT / 'engineering/DEPLOYMENT_RUNTIME_DERIVATION_V1.json'),
        not_a_formal_latency_measurement=True, parameter_counts=runtime.parameter_counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'replay'])
    parser.add_argument('--group', required=True, choices=['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY'])
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else replay)(args.group)
