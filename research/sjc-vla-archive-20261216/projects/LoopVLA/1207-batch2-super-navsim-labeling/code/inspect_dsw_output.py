"""Run inside a resident single-card session to retain raw Super responses."""
from pathlib import Path
import json
import torch
from annotate import load_sample
from alpamayo2_super import helper, text_tasks
from prepare import TASK, write_json


def inspect_outputs(model):
    input_dir = TASK / 'work/smoke-input'
    manifest = json.loads((input_dir / 'manifest.json').read_text())
    output = []
    for split in ('TRAIN', 'TUNE'):
        row = next(item for item in manifest if item['split'] == split and item['status'] == 'ready')
        data, _ = load_sample(row, input_dir)
        inputs = text_tasks.prepare_text_generation_inputs(data, model.config, model.tokenizer, task='auto_labeling')
        torch.manual_seed(42)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = text_tasks.generate_text(model, helper.to_device(inputs, 'cuda:0'))
        output.append({'token': row['token'], 'split': split, 'raw_text': result['cot_auto_labeling'][0],
                       'upstream_parse': result['cot_auto_labeling_json'][0]})
        write_json(TASK / 'records/dsw-raw-schema.json', output)
