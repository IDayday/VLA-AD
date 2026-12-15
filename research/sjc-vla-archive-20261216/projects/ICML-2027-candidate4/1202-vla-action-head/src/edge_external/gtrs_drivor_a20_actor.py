"""Run the matched DrivoR student with the exact source GTRS .20 readout."""

import json
from pathlib import Path

import torch

from gtrs_teacher_actor import MatchedReadout, TASK, digest, module
from gtrs_teacher_adaptive_actor import READOUT, RULES

NAME = 'drivor-matched-joint-a20'
RULE = RULES['gtrs-joint-a20']


class DrivoRMatched:
    def __init__(self, checkpoint):
        doc=json.loads(Path(checkpoint).read_text())
        if doc['name']!=NAME or doc['rule']!=RULE:
            raise ValueError('Expected exactly the same original GTRS joint readout')
        for path, checksum in doc['sources'].items():
            if digest(TASK/path)!=checksum:
                raise ValueError(f'Changed exact matched comparison input {path}')
        config=TASK/doc['reference']
        name=json.loads(config.read_text())['name']
        if name!='source-reference-drivor-ungated':
            raise ValueError('The only variable is the DrivoR behavior supervision')
        self.reader=MatchedReadout({name:config})
        self.key=name
        self.apply=module('matched_drivor_gtrs_same_readout',READOUT).apply

    @torch.inference_mode()
    def __call__(self,z,q,aux):
        same=self.reader.g2.observations(z,q,aux)
        proposals,logits=self.reader.g2.proposals(*same)
        direct=self.reader.references[self.key](*same)
        menu=torch.cat((proposals,direct[:,None]),dim=1).numpy()
        return torch.from_numpy(self.apply(menu,logits.sigmoid().numpy(),RULE))


def load_policy(checkpoint_path,device=None):
    return DrivoRMatched(checkpoint_path)
