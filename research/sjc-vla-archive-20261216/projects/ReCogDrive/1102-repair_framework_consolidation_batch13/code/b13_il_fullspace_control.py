"""Formal IL/v2 all-fixed K10: same pairs/clusters/scales, omit D48 projection."""
from b13_common import *
import argparse, pickle

BASE = ROOT / 'supplement_20261106_e2e/IL_v2_full384'
FEEDBACK_BASE = BASE / 'feedback'
CONTROL_LIBRARY = BASE / 'CONTROL_LIBRARY_v2.json'
SOURCE_LIBRARY = RUN / 'library_search/v1/K10/BANK_SELECTION_CANONICAL.json'


def prepare():
    check_code(); environment('supplement_IL_full384_fit', 'v2')
    import numpy as np
    selection = read(SOURCE_LIBRARY)
    assert selection['K'] == 10 and selection['families'] == ['centroid_D0'] * 10
    source_path = RUN / 'expert_fitting/v2/K10/fold-1/COMPLETE.json'
    source = read(source_path); assert sha(source['artifact']['path']) == source['artifact']['sha256']
    original = pickle.loads(Path(source['artifact']['path']).read_bytes())
    pair_meta = read(source['source']['path']); assert pair_meta['pairs'] == 2386 and pair_meta['only_TRAIN']
    assert sha(pair_meta['artifact']['path']) == pair_meta['artifact']['sha256']
    z = np.load(pair_meta['artifact']['path']); take = original['fit_indices']
    assert np.array_equal(take, np.arange(2386))
    F, S = z['base'][take], z['teacher'][take]
    rms = np.sqrt(np.square(z['delta'][take]).mean(1)); D0 = float(np.median(rms))
    assert abs(D0 - original['D0']) < 1e-14
    B = original['basis']; labels = original['cluster']['labels']; vectors = [np.zeros(384, np.float32)]; checks = []
    for k in range(10):
        ix = np.flatnonzero(labels == k); assert len(ix) > 0
        old_d = S[ix] @ B - F[ix] @ B
        old_unit = old_d / np.maximum(np.linalg.norm(old_d, axis=1, keepdims=True), 1e-12)
        old_center = old_unit.mean(0)
        reproduced = old_center / max(float(np.linalg.norm(old_center)), 1e-12) * D0 * np.sqrt(384.)
        error = float(abs(reproduced - original['experts'][k]['centroid_D0']).max())
        assert error < 1e-10, (k, error)
        delta = S[ix] - F[ix]; unit = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
        center = unit.mean(0); assert np.linalg.norm(center) > 1e-12
        q = center / np.linalg.norm(center) * D0 * np.sqrt(384.)
        physical = 2 * q
        norm = np.linalg.norm(physical) / np.sqrt(384.)
        physical *= min(1., 2 * D0 / max(float(norm), 1e-20))
        assert abs(np.sqrt(np.square(physical).mean()) - 2 * D0) < 1e-12
        vectors.append(physical.astype(np.float32))
        checks.append(dict(cluster=k, pairs=len(ix), reproduced_D48_max_error=error,
            full384_vector_RMS=float(np.sqrt(np.square(physical).mean()))))
    artifact = npz(BASE / 'FIXED_DIRECTIONS.npz', unit_dose_directions=np.stack(vectors),
        fit_pair_global_indices=z['indices'], cluster_labels=labels)
    copied = dict(K=10, slots=selection['slots'], families=selection['families'],
        full_canonical_to_original_cluster=selection['full_canonical_to_original_cluster'],
        status='FROZEN_SUPPLEMENT_IL_FULL384_SAME_FIXED_CENTERS',
        time=stamp(), source=ref(SOURCE_LIBRARY), omitted_projection=True, rank=384,
        strength=1.5, all_original_pairs_and_clusters=True, same_frozen_centroid_operator_family=True,
        fit_artifact=artifact, D0=D0, checks=checks, source_pairs=ref(source['source']['path']),
        original_D48_fit=ref(source_path), no_TUNE_TEST_fit=True)
    atomic(CONTROL_LIBRARY, copied, True)
    old_manifest = RUN / 'full_feedback/v1/CASES.json'
    cases = read(old_manifest)
    atomic(FEEDBACK_BASE / 'CASES.json', dict(cases, source_manifest=ref(old_manifest),
        doses=[1.5], K_menu=[10], unchanged_teacher_population=True), True)
    atomic(BASE / 'PREPARATION.json', dict(status='PASS_IL_FULL384_MATCHED_FIXED_CENTERS_PREPARED',
        time=stamp(), library=ref(CONTROL_LIBRARY), arrays=artifact, checks=checks,
        original_formula_reproduced_before_fullspace_fit=True), True)
    print('IL_FULL384_FIXED_CENTER_PREPARED', max(x['reproduced_D48_max_error'] for x in checks), flush=True)


class Bank:
    def __init__(self, K, fold):
        import numpy as np
        assert K == 10 and fold == -1
        source = read(CONTROL_LIBRARY)
        assert sha(source['fit_artifact']['path']) == source['fit_artifact']['sha256']
        self.vectors = np.load(source['fit_artifact']['path'])['unit_dose_directions']
        assert self.vectors.shape == (11, 384)

    def shifts(self, mean, dose=1.5):
        import numpy as np
        result = np.float32(dose) * self.vectors
        assert np.isfinite(result).all() and np.array_equal(result[0], np.zeros(384, np.float32))
        return result


def engineering_sources():
    """Specialize accepted kernels to one fixed strength; preserve math and old files."""
    import ast
    source = ROOT / 'frozen_code/r140/b13_il_feedback.py'
    raw = source.read_text(); tree = ast.parse(raw); lines = raw.splitlines(keepends=True)
    wanted = ['baseline_plans', 'root', 'worker', 'pool']
    functions = []
    for name in wanted:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        functions.append(''.join(lines[node.lineno-1:node.end_lineno]))
    text = '\n\n'.join(functions)
    assert text.count('from b13_il_library import Bank,Inputs,head') == 1
    text = text.replace('from b13_il_library import Bank,Inputs,head',
        'from b13_il_fullspace_control import Bank\n from b13_il_library import Inputs,head')
    pointer = "RUN/f'library_search/v1/K{a.K}/BANK_SELECTION_CANONICAL.json'"
    assert text.count(pointer) == 2
    text = text.replace(pointer, 'CONTROL_LIBRARY')
    assert text.count('range(3)') == 3
    text = text.replace('range(3)', 'range(len(DOSES))').replace('np.zeros((3,', 'np.zeros((len(DOSES),')
    text = text.replace('three_doses=True', 'single_dose=True')
    prefix = "from b13_common import *\nfrom b13_il_fullspace_control import FEEDBACK_BASE as BASE,CONTROL_LIBRARY\nimport argparse,collections,concurrent.futures,multiprocessing\nDOSES=[1.5]\n"
    suffix = "\nif __name__=='__main__':\n p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--K',type=int,default=10);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=512);p.add_argument('--pool',type=int,default=0);p.add_argument('--sub',type=int,default=-1);p.add_argument('--fast',action='store_true');a=p.parse_args();worker(a) if a.action=='worker' else pool(a)\n"
    path = ROOT / 'code/b13_il_full384_feedback.py'; assert not path.exists()
    content = prefix + text + suffix; compile(content, str(path), 'exec'); path.write_text(content)
    atomic(BASE / 'GENERATOR_SPECIALIZATION.json', dict(status='PREPARED_SINGLE_DOSE_IL_GENERATOR_SOURCE',
        time=stamp(), source=ref(source), specialized=ref(path), strengths=[1.5],
        changes=['own output paths and fixed Bank', 'leading dose dimension3 to1', 'dose iteration3 tolen(DOSES)',
                 'correct single-dose metadata'], XYZ_dimension_unchanged=True,
        original_sample_chain_and_metric_code_unchanged=True, existing_sources_unchanged=True), True)


def engineering_merge_sources():
    import ast
    source = ROOT / 'frozen_code/r140/b13_il_feedback_merge.py'
    raw = source.read_text(); tree = ast.parse(raw); lines = raw.splitlines(keepends=True)
    chunks = []
    for name in ['ec_table', 'merge', 'mixed_gate']:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        chunks.append(''.join(lines[node.lineno-1:node.end_lineno]))
    content = '\n\n'.join(chunks)
    pointer = "RUN/f'library_search/v1/K{a.K}/BANK_SELECTION_CANONICAL.json'"
    assert content.count(pointer) == 1
    loops = content.count('range(3)'); assert loops == 5
    content = content.replace(pointer, 'CONTROL_LIBRARY').replace('range(3)', 'range(len(DOSES))')
    content = content.replace('np.zeros((3,', 'np.zeros((len(DOSES),').replace('.repeat(3,0)', '.repeat(len(DOSES),0)')
    content = content.replace('three_doses=True', 'single_dose=True').replace('COMPLETE_B13_IL_THREE_DOSE_POLICY_CACHE', 'COMPLETE_SUPPLEMENT_IL_SINGLE_DOSE_POLICY_CACHE')
    prefix = "from b13_common import *\nfrom b13_il_fullspace_control import FEEDBACK_BASE as BASE,CONTROL_LIBRARY\nfrom b13_il_full384_feedback import DOSES,root\nimport argparse,concurrent.futures\n"
    suffix = "\nif __name__=='__main__':\n p=argparse.ArgumentParser();p.add_argument('action',choices=['merge','mixed_gate']);p.add_argument('--K',type=int,default=10);a=p.parse_args();merge(a) if a.action=='merge' else mixed_gate(a)\n"
    path = ROOT / 'code/b13_il_full384_merge.py'; assert not path.exists()
    value = prefix + content + suffix; compile(value, str(path), 'exec'); path.write_text(value)
    atomic(BASE / 'MERGE_SPECIALIZATION.json', dict(status='PREPARED_SINGLE_DOSE_IL_MERGE_SOURCE',
        time=stamp(), source=ref(source), specialized=ref(path), leading_dose_loops_changed=loops,
        XYZ_and_raw_state_dimensions_unchanged=True, exact_EC_and_policy_composition_math_unchanged=True), True)


def feedback_gate():
    check_code(); import numpy as np
    manifest = read(FEEDBACK_BASE / 'CASES.json'); source = read(CONTROL_LIBRARY); records = []
    for i in manifest['teacher32'][:64]:
        case = manifest['cases'][i]
        path = FEEDBACK_BASE / 'K10/real16/cases' / case['token'] / 'COMPLETE.json'
        d = read(path); assert d['K'] == 10 and d['doses'] == [1.5]
        with np.load(d['arrays']['path']) as z:
            assert z['delta'].shape == (1, 11, 384) and z['terms'].shape == (1, 11, 5, 3)
            assert z['states'].dtype == np.float64 and z['teacher_final'].shape == (1, 11, 8, 3)
            assert all(np.isfinite(z[key]).all() for key in z.files)
            assert np.array_equal(z['delta'][0, 0], np.zeros(384, np.float32))
            assert np.max(abs(np.sqrt(np.square(z['delta'][0, 1:].astype(float)).mean(1)) - 3 * source['D0'])) < 1e-6
        records.append(ref(path))
    atomic(FEEDBACK_BASE / 'REAL16_GATE.json', dict(status='PASS_SUPPLEMENT_IL_FULL384_FEEDBACK_REAL16',
        time=stamp(), scenes=64, doses=[1.5], K=10, records=records,
        all16_devices_and64_workers=True, actual_original_IL_G_and_raw_policy_states=True), True)


def dispatch_feedback():
    check_code(); code = Path(__file__).parent; tasks = []
    dsw = read(FEEDBACK_BASE / 'DSW_GATE.json'); assert dsw['single_dose'] and dsw['K'] == 10
    prefix = 'b13_sup_il_full384'
    original = need(ROOT / 'stage10_single_expert_control_v1/REPORT_DELIVERY.json', 'PASS_B13_K1_NATIVE_COMPLETE_REPORT_DELIVERY')
    worker = code / 'b13_il_full384_feedback.py'; merge = code / 'b13_il_full384_merge.py'; control = Path(__file__).resolve()
    tasks.append(submit(prefix + '_real16', worker, ['pool', '--K', 10, '--scope', 'real16', '--world', 64, '--fast'],
        gpu=16, cpu=144, needs=[original], priority=126))
    tasks.append(submit(prefix + '_real16_gate', control, ['feedback_gate'], cpu=24,
        needs=[need(FEEDBACK_BASE / 'K10/real16/pools/00/COMPLETE.json', 'COMPLETE_B13_IL_FULL_FEEDBACK_POOL')], priority=121))
    tasks.append(submit(prefix + '_mixed_policy_gate', merge, ['mixed_gate', '--K', 10], cpu=24,
        needs=[need(FEEDBACK_BASE / 'REAL16_GATE.json', 'PASS_SUPPLEMENT_IL_FULL384_FEEDBACK_REAL16')], priority=121))
    requirements = [need(FEEDBACK_BASE / 'REAL16_GATE.json', 'PASS_SUPPLEMENT_IL_FULL384_FEEDBACK_REAL16'),
        need(FEEDBACK_BASE / 'MIXED_POLICY_GATE.json', 'PASS_B13_IL_NEW_CANDIDATES_OFFICIAL_MIXED_POLICY')]
    for pool in range(8):
        tasks.append(submit(prefix + '_pool' + str(pool), worker, ['pool', '--K', 10, '--scope', 'formal', '--world', 512,
            '--pool', pool, '--fast'], gpu=16, cpu=144, needs=requirements, priority=160))
    tasks.append(submit(prefix + '_merge', merge, ['merge', '--K', 10], cpu=48,
        needs=[need(FEEDBACK_BASE / f'K10/formal/pools/{pool:02d}/COMPLETE.json', 'COMPLETE_B13_IL_FULL_FEEDBACK_POOL')
            for pool in range(8)], priority=122))
    atomic(ROOT / 'resources/submissions/supplement_IL_full384_feedback_v1.json', dict(time=stamp(), tasks=tasks,
        one_strength_only=1.5, first_gate_waits_original_K1_report=True, inference_workers_per_GPU=4,
        fresh_A_and_FH_are_required_after_feedback=True), True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'engineering_sources', 'engineering_merge_sources', 'feedback_gate', 'dispatch_feedback'])
    globals()[p.parse_args().action]()
