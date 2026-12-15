"""Use the declared native scorer and publish score-free coverage receipts."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from spatial_vlm_formal import FIXED_POPULATIONS, read_freeze
from vlm_extract import checked_document
from vlm_prefix import TASK


OUTPUTS = {
    'TUNE': TASK/'evidence/native/spatial_vlm-confirmation-v1',
    'TEST': TASK/'evidence/native/spatial_vlm-test-sealed-v1',
    'NAVHARD': TASK/'evidence/native/spatial_vlm-navhard-sealed-v1',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=tuple(OUTPUTS),required=True)
    p.add_argument('--specs',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    a = p.parse_args()
    config, sha = read_freeze(a.specs)
    section = config['populations'][a.split]
    if any(section[key] != value for key,value in FIXED_POPULATIONS[a.split].items()):
        raise ValueError('Native scoring invocation differs from the fixed policy protocol')
    proof = json.loads((a.predictions/'PASS.json').read_text())
    if (proof['status']!='PASS' or proof['split']!=a.split or proof['spec_sha256']!=sha
            or proof['policies']!=16 or proof['rows']!=section['count']):
        raise ValueError('Formal prediction membership changed')
    output = OUTPUTS[a.split]
    command = [sys.executable,'-B','-u',str(TASK/'src/eval_run.py'),'--split',a.split,
               '--predictions',str(a.predictions/'policies.json'),'--out',str(output),
               '--workers','28','--shards','2','--versions',*section['versions']]
    if section['panel']:
        command.extend(('--panel',section['panel']))
    subprocess.run(command,check=True)
    receipt = json.loads((output/'PASS.json').read_text())
    if receipt['status']!='PASS' or set(receipt['versions'])!=set(section['versions']):
        raise ValueError('Incomplete native scorer versions')
    for version in section['versions']:
        if receipt['versions'][version] != {'tokens':section['count'],'policies':16}:
            raise ValueError('Native coverage differs from frozen predictions')
    evidence = {'status':'PASS','split':a.split,'versions':receipt['versions'],'spec_sha256':sha,
                'protocol':section['protocol'],'rows':section['count'],'policies':16,
                'score_access':section['score_access'],'elapsed_seconds':receipt['seconds'],
                'past_regular_controls_seen':section.get('past_regular_controls_seen',False)}
    if a.split=='NAVHARD':
        evidence['required_official_two_stage_groups'] = section['version_groups']
    checked_document(output/'COVERAGE.json',evidence)
    print(json.dumps(evidence),flush=True)


if __name__ == '__main__':
    main()
