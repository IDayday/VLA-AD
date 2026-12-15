"""Avoid DSW progress writers racing the queued immutable report/QA pipeline."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    graph = json.loads((ROOT / 'resources/LIBRARY_TASK_GRAPH.json').read_text())
    configs = [model['config']['path'] for model in graph['models']]
    configs.append(str(ROOT / 'configs/NEW/A6_DIRECT.json'))
    names = [json.loads(Path(path).read_text())['name'] for path in configs]
    accepted = sum((ROOT / 'accepted' / (name + '.json')).exists() for name in names)
    # Stop two controls early, so the final receipts cannot arrive during a
    # local check-then-write window. The queued serial pipeline owns all later HTML.
    if accepted >= 16:
        print('PROGRESS_REFRESH_DEFERRED_TO_SERIAL_FORMAL_REPORT_PIPELINE', flush=True)
        return
    assert accepted < 16
    assert not (ROOT / 'resources/FINAL_REPORT_ACCEPTANCE_V5.json').exists()
    subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'code/build_reports_v5.py')], check=True)


if __name__ == '__main__':
    main()
