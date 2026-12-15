"""Trace the official text decoder on the same inputs under selected overlays."""
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LogitsProcessor

from alpamayo2_super import helper, text_tasks
from annotate import load_model, load_sample
from full_navtest import read, utc
from navtest_sft_paired import BASE, OUTPUT
from prepare import write_json
from sft_train import load_overlay


class ProbeBoundary(LogitsProcessor):
    def __init__(self, ids, mode):
        self.ids = ids
        self.mode = mode
        self.calls = 0

    def __call__(self, input_ids, scores):
        del input_ids
        scores[:, [self.ids['future_start'], self.ids['future_end']]] = float('-inf')
        if self.mode == 'force_json_open' and self.calls == 0:
            scores.fill_(float('-inf'))
            scores[:, self.ids['json_open']] = 0
        self.calls += 1
        return scores


def choices(logits, selected, tokenizer):
    values = logits[0].float()
    p = values.softmax(-1)
    return {'selected': {name: {'p': float(p[index]), 'rank': int((values > values[index]).sum()) + 1}
                         for name, index in selected.items()},
            'top': [{'id': i, 'text': tokenizer.decode([i]), 'p': float(p[i])}
                    for i in p.topk(5).indices.tolist()]}


def trace(model, data, row, mode, ids):
    captured = {}
    original_generate = model.vlm.generate
    original_parse = text_tasks.parse_auto_labeling_json

    def generate(**kwargs):
        config = kwargs['generation_config']
        config.output_logits = True
        config.output_scores = True
        if mode != 'official':
            kwargs['logits_processor'].append(ProbeBoundary(ids, mode))
        tokens = kwargs['input_ids']
        result = original_generate(**kwargs)
        prefix = tokens.shape[1]
        generated = result.sequences[0, prefix:].tolist()
        captured.update(prompt_sha256=hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
                        prompt_length=prefix, generated=generated,
                        first_raw=choices(result.logits[0], ids, model.tokenizer),
                        first_processed=choices(result.scores[0], ids, model.tokenizer),
                        first_text=model.tokenizer.decode(generated[:24]),
                        all_text=model.tokenizer.decode(generated))
        if ids['future_start'] in generated:
            first = generated.index(ids['future_start'])
            captured['first_future_start'] = {'offset': first,
                'raw': choices(result.logits[first], ids, model.tokenizer),
                'processed': choices(result.scores[first], ids, model.tokenizer)}
        return result

    def parse(raw):
        captured['official_extracted_text'] = raw
        return original_parse(raw)

    seed = int.from_bytes(hashlib.sha256(row['token'].encode()).digest()[:4], 'big')
    with patch.object(model.vlm, 'generate', generate), patch.object(text_tasks, 'parse_auto_labeling_json', parse):
        torch.manual_seed(seed)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            try:
                result = text_tasks.generate_text(model, data, top_p=0.98, temperature=0.6, max_new_tokens=256)
                captured['parsed'] = result['cot_auto_labeling_json'][0]
                captured['usable'] = bool(captured['parsed']['chain_of_causation'])
            except ValueError as error:
                if not captured:
                    raise
                captured['error'] = str(error)
                captured['usable'] = False
    return captured | {'token': row['token'], 'audit_id': row['audit_id'], 'mode': mode, 'seed': seed}


def main():
    torch.set_num_threads(1)
    folder = OUTPUT / 'root-cause'
    folder.mkdir(exist_ok=True)
    manifest = read(OUTPUT / 'manifest.json')
    rows = [r for r in manifest['rows'] if r['audit_id'] in (7, 35, 40)]
    model = load_model()
    ids = {k: model.config.traj_ids[k] for k in ('future_start', 'future_end')}
    ids['json_open'], = model.tokenizer.encode('{', add_special_tokens=False)
    inputs = []
    for row in rows:
        sample, _ = load_sample(row, BASE / 'input')
        data = text_tasks.prepare_text_generation_inputs(sample, model.config, model.tokenizer, task='auto_labeling')
        inputs.append(helper.to_device(data, 'cuda:0'))
    for state, overlays, modes in (
            ('released', (), ('official',)),
            ('expert_only', ((Path(manifest['expert']), 'expert.'),), ('official',)),
            ('sft', ((Path(manifest['vlm']), 'vlm.'),), ('official', 'mask_boundary', 'force_json_open'))):
        for path, prefix in overlays:
            load_overlay(model, path, prefix)
        for row, data in zip(rows, inputs, strict=True):
            for mode in modes:
                result = trace(model, data, row, mode, ids)
                write_json(folder / f'{state}-{row["audit_id"]:02}-{mode}.json', result)
                print(utc(), state, row['audit_id'], mode, result['usable'], result['first_text'][:100], flush=True)
    write_json(folder / 'receipt.json', {'status': 'PASS', 'time': utc(), 'token_ids': ids,
               'discrete_token_lower_bound': min(model.config.traj_ids[k] for k in ('history_id0', 'future_id0')),
               'discrete_token_count': model.config.traj_vocab_size, 'cap': 256,
               'weights': {'expert': manifest['expert'], 'vlm': manifest['vlm']}})


if __name__ == '__main__':
    main()
