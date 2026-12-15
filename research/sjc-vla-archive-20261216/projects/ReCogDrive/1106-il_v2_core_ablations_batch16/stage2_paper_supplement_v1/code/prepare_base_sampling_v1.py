"""Freeze independent Base candidate streams before collecting any new quality."""
from pathlib import Path
import json
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent


def main():
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    folder = ROOT / 'libraries/S202_BASE33'
    folder.mkdir(parents=True, exist_ok=False)
    artifact = folder / 'LIBRARY.npz'
    np.savez(artifact, delta=np.zeros((33, 384), np.float32))
    save(folder / 'COMPLETE.json', dict(
        status='FROZEN_B16_S2_BASE_SAMPLING', branch='S2', variant='S202_BASE33',
        kind='S202_BASE_SAMPLING', K=32, dimension=0, dose=1., D0=baseline['D0'],
        native_alpha=0., native_cap_D0=0., artifact=ref(artifact),
        source_baseline=ref(B16 / 'resources/NEW_BASELINE.json'),
        no_interface_edit=True, no_expert_identity_or_GT_input=True,
        native_Base_candidate0_noise='Original seed(token,n) for n=0..4',
        additional_candidate_noise='seed(token, 1000003 + 32*n + (k-1)), k=1..32, n=0..4',
        seed_implementation='SHA256(f"{token}|20261008|{index}")[:8] converted to uint32',
        no_streams_selected_or_dropped_by_quality=True,
        ordinary_selection='Reselect from current actually generated candidates for each evaluation noise.',
        training='Rotate actual visible noise by deterministic scene-index+epoch modulo5; own-noise component and marginal labels, no cross-noise candidate-index averaging.',
        fixed_index_S0_S4_results_are_protocol_diagnostic_only=True,
        primary_Oracle='Five separate same-noise joint chain DPs then average; fixed-expert-average diagnostic also retained.',
        full_feedback_and_F_training_still_required=True,
        constant_condition_KV_reuse_requires_DSW_uncached_parity=True,
    ))
    source = B16 / 'code/feedback_job.py'
    text = source.read_text()
    text = text.replace("R=Path(__file__).resolve().parents[1];F=R/'frozen/feedback_v1';C=R/'frozen/train_v1'",
                        "R=Path(__file__).resolve().parents[2];F=Path(__file__).resolve().parents[1]/'frozen/feedback_v2';C=R/'frozen/train_v1'")
    text = text.replace("count=128 if a.scope=='real16' else 115434",
                        "count=128 if a.scope=='real16' else lib.get('evaluation_count',115434)")
    script = ROOT / 'code/dynamic_feedback_job_v1.py'
    assert not script.exists(); compile(text, str(script), 'exec'); script.write_text(text)
    save(ROOT / 'resources/DYNAMIC_FEEDBACK_BUILD_V1.json', dict(
        status='FROZEN_B16_S2_DYNAMIC_AND_MULTISAMPLING_FEEDBACK_CODE',
        source_kernel=ref(B16 / 'frozen/feedback_v1/b16_feedback_worker.py'),
        files=[ref(path) for path in sorted((ROOT / 'frozen/feedback_v2').glob('*.py'))] + [ref(script)],
        modifications=['Own per-scene conditional deltas and bounded CAL indices optional.',
                       'Base multi-sampling streams declared before quality; zero edits.',
                       'Reuse constant scene KV within Base sampling, explicitly disable for uncached DSW reference.'],
        original_native_G_and_v2_metric_math_unchanged=True,
    ))
    print('S202_BASE_SAMPLING_AND_DYNAMIC_KERNELS_FROZEN', flush=True)


if __name__ == '__main__':
    main()
