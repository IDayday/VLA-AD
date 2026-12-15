"""Rescore supplied action sets with the released World4Scorer bank-action path."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from export import ROOT, read, teacher, write_arrays, write_json
from official_selection import V1, V2


OWN = teacher.TASK / 'runtime/edge-own-support'
OUT = OWN / 'teacher-on-student'
REFERENCE = ROOT / 'priority-fit'
ROSTER = teacher.TASK / 'runtime/edge-priority-panel/fit.json'
FORMULA = 'W4S-clover-shared-state-plus-ego-author-v1-v2.1-v1'


class ExternalScorer:
    def __init__(self, device='cuda'):
        self.device = device
        self.loaded = teacher.initialise(device)
        self.agent, self.input_type, _ = self.loaded
        self.model = self.agent._drivor_model
        if ((self.model.num_cams, self.model.num_lidar, self.model.state_size) != (4, 0, 3)
                or self.model.poses_num not in (8, 10)
                or self.model.training):
            raise ValueError('Expected the exact frozen four-camera World4Scorer checkpoint')

    def sensors(self, row):
        return {k: v.to(self.device) for k, v in teacher.assemble([row], self.agent, self.input_type).items()}

    @torch.inference_mode()
    def context(self, inputs):
        model = self.model
        status = inputs['ego_status'].flatten(-2) if model._config.full_history_status else inputs['ego_status'][:, -1]
        ego = model.hist_encoding(status)[:, None]
        queries = model.scene_embeds.repeat(len(status), 1, 1, 1)
        camera = model.image_backbone(inputs['image'], queries)
        scene = torch.cat([camera], dim=1)
        return scene, ego

    @torch.inference_mode()
    def scores(self, actions, ctx):
        model = self.model
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if actions.ndim != 4 or len(actions) != len(ctx[0]) or actions.shape[-1] != 3:
            raise ValueError('Expected supplied actions [B,N,P,3] in native physical coordinates')
        if actions.shape[-2] == 8 and model.poses_num > 8:
            # Exact author bank-action extension from clover_aux_loss, without any future observations.
            step = actions[:, :, -1:, :] - actions[:, :, -2:-1, :]
            indices = torch.arange(1, 3, dtype=actions.dtype, device=actions.device).reshape(1, 1, -1, 1)
            actions = torch.cat([actions, actions[:, :, -1:, :] + step * indices], dim=2)
        elif actions.shape[-2] != model.poses_num:
            raise ValueError('Expected 8 executable poses or the complete native World4Scorer poses')
        embedded = model.pos_embed(actions.reshape(actions.shape[0], actions.shape[1], -1).detach())
        state = model.future_predictor(embedded, ctx[0]) + ctx[1]
        logits = model.scorer(actions, state)[0]
        return torch.stack([logits[k] for k in teacher.KEYS], dim=-1)


def values(logits):
    prob = np.exp(-np.logaddexp(0., -logits.astype(np.float64)))
    nc, dac, direction, ttc, ep, comfort = prob.transpose(2, 0, 1)
    scores = []
    for a, b, c, d, e, f in (V1, V2):
        scores.append(nc**a * dac**b * direction**c * (d * ttc + e * ep + f * comfort) / (d + e + f))
    return np.stack(scores, axis=-1).astype(np.float32)


def compare(expected, actual):
    reference_values = [teacher.rank(expected, w) for w in (V1, V2)]
    new_values = [teacher.rank(actual, w) for w in (V1, V2)]
    full_rank = [torch.equal(torch.argsort(a, descending=True, stable=True), torch.argsort(b, descending=True, stable=True))
                 for a, b in zip(reference_values, new_values, strict=True)]
    top = [bool(torch.equal(a.argmax(-1), b.argmax(-1))) for a, b in zip(reference_values, new_values, strict=True)]
    absolute = (expected - actual).abs()
    expected_ids = [int(a.argmax(-1).item()) for a in reference_values]
    actual_ids = [int(a.argmax(-1).item()) for a in new_values]
    return dict(exact_logits=bool(torch.equal(expected, actual)), max_abs=float(absolute.max()),
                max_abs_by_field=absolute.amax(dim=(0, 1)).cpu().tolist(), full_ranking_equal=full_rank,
                top1_equal=top, reference_top1=expected_ids, observed_top1=actual_ids)


def fixture_rows(count):
    eligible = teacher.source_rows(read(ROSTER)[:64])
    picked = []
    logs = set()
    for row in eligible:
        if row['log_name'] not in logs:
            picked.append(row)
            logs.add(row['log_name'])
            if len(picked) == count:
                return picked
    raise ValueError('Failed to sample diverse real FIT observation sources')


@torch.inference_mode()
def assay(scorer, rows):
    frozen = read(REFERENCE / 'complete.json')
    original = REFERENCE / 'teacher.npz'
    if frozen['status'] != 'accepted' or teacher.sha(original) != frozen['teacher_npz_sha256']:
        raise ValueError('Priority World4Scorer archive is not accepted')
    with np.load(original, allow_pickle=False) as data:
        ref = {t: i for i, t in enumerate(data['tokens'].tolist())}
        indices = [ref[r['token']] for r in rows]
        raw_logged = data['proposals'][indices]
        logits_logged = data['logits'][indices]
    summary, outputs = [], []
    start = monotonic()
    for i, row in enumerate(rows):
        sensors = scorer.sensors(row)
        direct = scorer.agent.forward(sensors)
        native_full = direct['proposals']
        exact = torch.stack([direct['pred_logit'][k] for k in teacher.KEYS], -1)
        np.testing.assert_array_equal(native_full[0, :, :8].cpu().numpy(), raw_logged[i])
        np.testing.assert_array_equal(exact[0].cpu().numpy(), logits_logged[i])
        ctx = scorer.context(sensors)
        external_native = scorer.scores(native_full, ctx)
        external8 = scorer.scores(native_full[:, :, :8], ctx)
        isolated = scorer.scores(native_full[:, :1], ctx)
        result = dict(token=row['token'], log=row['log_name'],
                      native_horizon=compare(exact, external_native), executable_8=compare(exact, external8),
                      slot0_without_other_candidates_max_abs=float((isolated - external_native[:, :1]).abs().max()))
        outputs.append(external_native[0].cpu().numpy())
        summary.append(result)
    return summary, np.stack(outputs), monotonic() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda', choices=['cuda'])
    args = p.parse_args()
    torch.set_num_threads(1)
    scorer = ExternalScorer(args.device)
    rows = fixture_rows(8)
    result, logits, elapsed = assay(scorer, rows)
    root = OUT / 'gate/DSW'
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'native_logits.npz'
    write_arrays(target, dict(tokens=np.asarray([r['token'] for r in rows]), logits=logits))
    all_exact = all(a['native_horizon']['exact_logits'] and all(a['native_horizon']['full_ranking_equal'])
                    and all(a['native_horizon']['top1_equal']) for a in result)
    receipt = dict(status='accepted' if all_exact else 'native-reproduction-differs', adapter=FORMULA,
                   cases=len(rows), native_scoring_horizon=scorer.model.poses_num,
                   device_uuid=str(torch.cuda.get_device_properties(0).uuid),
                   max_native_logit_abs=max(r['native_horizon']['max_abs'] for r in result),
                   max_executable8_logit_abs=max(r['executable_8']['max_abs'] for r in result),
                   max_isolated_candidate_logit_abs=max(r['slot0_without_other_candidates_max_abs'] for r in result),
                   executable8_top1_equal_by_protocol=[sum(r['executable_8']['top1_equal'][i] for r in result) for i in (0, 1)],
                   outputs_sha256=teacher.sha(target), per_token=result, elapsed_s=elapsed,
                   source_sha256=teacher.sha(Path(__file__)))
    write_json(root / 'complete.json', receipt)
    print({k: v for k, v in receipt.items() if k != 'per_token'}, flush=True)
    if not all_exact:
        raise RuntimeError('External replay did not exactly reproduce World4Scorer native full-horizon scoring')


if __name__ == '__main__':
    main()
