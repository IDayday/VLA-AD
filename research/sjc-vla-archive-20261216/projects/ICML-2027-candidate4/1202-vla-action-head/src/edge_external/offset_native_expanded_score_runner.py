"""Bind source indices for the already sealed CPU-only native action-label batches."""

import argparse
from functools import lru_cache
from unittest.mock import patch

import offset_native_expanded as expanded


@lru_cache(maxsize=3)
def physical_index(role):
    source=expanded.read_role(role)
    keys={r['moved']['token']:i for i,r in enumerate(source)}
    if len(keys)!=len(source):
        raise ValueError('Duplicate source-local causal token in a matched role')
    return keys


def perform_with_source_index(item):
    role,row,bank,output,kind,forecast=item
    i=physical_index(role)[row['moved']['token']]
    return original_score_one((role,row,i,bank,output,kind,forecast))


original_score_one=expanded.score_one


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=('score',))
    cli.add_argument('--role',required=True,choices=expanded.ROLES)
    cli.add_argument('--part',required=True)
    cli.add_argument('--kind',required=True,choices=('true','wrong'))
    a=cli.parse_args()
    with patch.object(expanded,'score_one',perform_with_source_index):
        expanded.score(a.role,a.part,a.kind)


if __name__=='__main__':
    main()
