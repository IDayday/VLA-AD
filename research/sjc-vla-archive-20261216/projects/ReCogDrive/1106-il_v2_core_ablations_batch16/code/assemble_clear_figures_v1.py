"""Reuse three final figures and the already reviewed clearer frontend plot."""
from copy import deepcopy
from pathlib import Path
import datetime
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    prior_path = ROOT / 'figures_d4_v3/COMPLETE.json'
    front_path = ROOT / 'figures_frontend_clear_v2/COMPLETE.json'
    prior_review_path = ROOT / 'resources/DIMENSION4_FIGURES_VISUAL_REVIEW_V1.json'
    front_review_path = ROOT / 'resources/NEW_FRONTEND_VISUAL_REVIEW_V1.json'
    prior, front = read(prior_path), read(front_path)
    prior_review, front_review = read(prior_review_path), read(front_review_path)
    assert prior_review['status'] == 'PASS_B16_D4_EXTENDED_FIGURES_ACTUAL_VISUAL_REVIEW'
    assert front_review['status'] == 'PASS_B16_NEW_FRONTEND_ACTUAL_VISUAL_REVIEW'
    assert prior_review['figure_manifest'] == ref(prior_path)
    assert front_review['figure_manifest'] == ref(front_path)
    assert front['same_numeric_data'] and front['baseline'] == prior['baseline']
    assert len(prior['figures']) == 4
    assert set(item['sha256'] for item in front['source_results']) <= set(
        item['sha256'] for item in prior['source_results'])
    target = ROOT / 'figures_clear_v4'
    target.mkdir(exist_ok=True)
    result = deepcopy(prior)
    for item in result['figures']:
        files = front['files'] if item['name'] == 'frontend_all_banks_v1' else item['files']
        for file in files:
            source = Path(file['path'])
            assert ref(source) == file
            dest = target / source.name
            if dest.is_symlink():
                assert dest.resolve() == source.resolve()
            else:
                assert not dest.exists()
                dest.symlink_to(os.path.relpath(source, target))
        item['files'] = files
    result['visual_review_provenance'] = [ref(front_review_path), ref(prior_review_path)]
    result['frontend_only_layout_replaced'] = True
    result['other_three_figures_byte_identical_to_reviewed_final_set'] = True
    manifest = target / 'COMPLETE.json'
    with manifest.open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    review = dict(
        status='PASS_B16_CLEAR_FIGURES_ACTUAL_VISUAL_REVIEW',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        figure_manifest=ref(manifest),
        actual_review_receipts=[ref(front_review_path), ref(prior_review_path)],
        method='Compose prior actual model visual reviews; this script does not claim a new visual inspection.',
        front_reviewed_separately=True, other_three_reused_byte_identically=True,
    )
    with (ROOT / 'resources/CLEAR_FRONTEND_FIGURES_VISUAL_REVIEW_V1.json').open('x') as handle:
        json.dump(review, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print('B16_CLEAR_FOUR_FIGURES_COMPOSED_WITH_ACTUAL_REVIEW_PROVENANCE', flush=True)


if __name__ == '__main__':
    main()
