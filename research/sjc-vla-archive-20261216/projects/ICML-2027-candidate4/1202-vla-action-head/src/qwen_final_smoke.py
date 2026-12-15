"""Select one whole official NavHard group before any scoring for a Qwen front-view interface gate."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from features_data import TASK
from features_pack import sha
from qwen_backbone_pack import FORMAT, environment, source_rows, write_json
import score_navsim as native


def prepare(output):
    output=output.resolve()
    if not output.is_relative_to(TASK/'runtime') or not output.name.startswith('qwen_backbone_finalgate'):
        raise ValueError('Use a task-local qwen_backbone_finalgate* output')
    cohort=native.load_cohort(native.BINDING.read_bytes(),'NAVHARD')
    mapping=native.load_mapping(native.HARD_MAPPING.read_bytes(),cohort,cohort)
    (a,b),pairs=min(mapping.items(),key=lambda pair:(len(pair[1]),pair[0]))
    tokens={a,b,*(x for pair in pairs for x in pair)}
    rows=[row for chunk in source_rows('NAVHARD') for row in chunk if row['token'] in tokens]
    if {row['token'] for row in rows}!=tokens or {len(x) for x in tokens}!={16,17}:
        raise ValueError('The selected official complete group is not available from the causal manifest')
    identity=TASK/'runtime/qwen_backbone_dsw/NAVHARD/plan.json'
    profile=json.loads(identity.read_bytes()); profile.update(format=FORMAT,count=len(rows),engineering=True,environment=environment())
    dst=output/'NAVHARD'; dst.mkdir(exist_ok=False,parents=True)
    chunk=dst/'chunk00000.json'; write_json(chunk,rows)
    profile['chunks']=[{'name':chunk.stem,'count':len(rows),'sha256':sha(chunk)}]
    write_json(dst/'plan.json',profile)
    write_json(output/'scope.json',{'status':'engineering_no_preference_scores','group':[a,b],'scenes':len(rows),
                                     'tokens':sorted(tokens),'mapping_sha256':sha(native.HARD_MAPPING)})
    print(f'Picked one complete original NavHard group with {len(rows)} scenes, before computing any metrics')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True);prepare(p.parse_args().out)
