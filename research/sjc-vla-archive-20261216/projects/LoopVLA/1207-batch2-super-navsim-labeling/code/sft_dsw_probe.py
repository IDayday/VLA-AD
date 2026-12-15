"""Check the recipe's trajectory-only mask and real NAVSIM forward on one PPU."""
from types import SimpleNamespace

from alpamayo2_super.config import Alpamayo2SuperConfig
from alpamayo2_super.helper import to_device
import torch

from full_navtest import SEED, read, utc
from plan_probe import model_inputs
from prepare import write_json
from sft_data import RELEASE, SFT, TrainDataset, collator, make_processor
from sft_train import release_model


def main():
    torch.manual_seed(SEED)
    config = Alpamayo2SuperConfig.from_pretrained(RELEASE, vlm_name_or_path=RELEASE, local_files_only=True)
    rows = read(SFT / 'train.json')
    chosen = [next(row for row in rows if row['trajectory_source'] == source) for source in ('navsim_pose', 'nuplan_pose')]
    dataset = TrainDataset(chosen, config)
    processor = make_processor(config).processor
    make_batch = collator(config)
    records = []
    checked = []
    for index, row in enumerate(chosen):
        sample = dataset[index]
        batch = make_batch([sample])
        del batch['case_tokens']
        baseline = model_inputs(SimpleNamespace(config=config), processor, row, device='cpu')
        train_ids = batch['tokenized_data']['input_ids'][0]
        base_ids = baseline['tokenized_data']['input_ids'][0]
        start = int((train_ids == config.traj_ids['future_start']).nonzero().item())
        if not torch.equal(train_ids[:start], base_ids):
            raise ValueError(f"Baseline prompt is not the SFT prefix for {row['token']}: {len(base_ids)} vs {start}")
        mask_tokens = int(batch['labels_mask'].sum())
        if mask_tokens != config.tokens_per_future_traj + 2:
            raise ValueError('Only the trajectory tokens may be supervised')
        checked.append(batch)
        records.append({'token': row['token'], 'source': row['trajectory_source'], 'prefix_tokens': start,
                        'label_tokens': mask_tokens, 'future_poses': sample['ego_future_xyz'].shape[-2]})
    write_json(SFT / 'dsw-input-contract.json', {'status': 'PASS', 'seed': SEED, 'time': utc(), 'samples': records})
    model = release_model('vlm', device_map={'': 'cuda:0'}).eval()
    for stage in ('vlm', 'expert'):
        model.set_training_stage(stage)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for batch, record in zip(checked, records, strict=True):
                out = model(**to_device(batch, 'cuda:0'))
                if not torch.isfinite(out.loss):
                    raise ValueError(f'Nonfinite {stage} loss')
                if stage == 'vlm' and (out.future_traj_ce.item() <= 0 or out.others_ce.item() != 0):
                    raise ValueError('The VLM loss must contain trajectory supervision only')
                record[stage] = {'loss': out.loss.item(), 'logits_shape': list(out.logits.shape)}
                del out
    receipt = {'status': 'PASS', 'seed': SEED, 'time': utc(), 'device': torch.cuda.get_device_name(0),
               'peak_cuda_gib': torch.cuda.max_memory_allocated() / 2**30, 'samples': records}
    write_json(SFT / 'dsw-forward-accepted.json', receipt)
    print(receipt)


if __name__ == '__main__':
    main()
