"""Rebuild with declared seeds, independent of equivalent NPZ encoding."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from b21_common_v1 import *
import argparse,inspect


def main(a):
    import numpy as np
    import b21_fit_bank_v1 as original
    specification=read(ROOT/'resources/PAIR_NUMERIC_IDENTITIES_AND_CLUSTERING_SEEDS_V2.json')
    item=next(row for row in specification['rows'] if row['group']==a.group)
    pair=read(a.pairs_manifest);arrays=np.load(pair['artifact']['path'])
    for key,expected in item['paired_numeric_content'].items():
        value=arrays[key]
        assert list(value.shape)==expected['shape'] and str(value.dtype)==expected['dtype']
        assert hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()==expected['sha256']
    if a.group=='G2_INITIAL_ONLY':
        assert pair['initial_only'] and len(pair['rows'])==2369
        source=inspect.getsource(original.fit)
        expression="fit_identity=hashlib.sha256((proof['artifact']['sha256']+'|-1').encode()).hexdigest()"
        assert source.count(expression)==1
        source=source.replace(expression,'fit_identity='+repr(item['clustering_fit_identity']))
        scope=dict(original.__dict__);exec(source,scope);function=scope['fit']
    else:function=original.fit
    function(a.group,Path(a.pairs_manifest),Path(a.output))
    new=read(Path(a.output)/'COMPLETE.json');old=read(ROOT/a.group/'library/v1/COMPLETE.json')
    left,right=np.load(new['artifact']['path']),np.load(old['artifact']['path'])
    assert all(np.array_equal(left[key],right[key]) for key in left.files)
    save(Path(a.output)/'NUMERIC_REPLAY_ACCEPTANCE.json',dict(status='PASS_B21_FIXED_DECLARED_BUILD_SEED_NUMERIC_REPLAY',
        time=stamp(),source=ref(ROOT/'resources/PAIR_NUMERIC_IDENTITIES_AND_CLUSTERING_SEEDS_V2.json'),
        all_library_arrays_bit_exact=True,equivalent_container_encoding_not_part_of_scientific_initialization=True,
        original_production_library_not_modified=True))
    print('B21_FIXED_SEED_NUMERIC_LIBRARY_REPLAY_PASS',a.group,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--pairs-manifest',required=True);p.add_argument('--output',required=True);main(p.parse_args())
