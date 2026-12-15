"""DSW-only actual image/GT/gradient/update/resume/native reward checks."""
from cpt_common_v1 import *
import argparse, concurrent.futures, multiprocessing, math, random


def run(a):
    setup('dsw_smoke_' + a.experiment)
    import torch
    import numpy as np
    from cpt_model_v1 import Model, Reader, digest
    from cpt_reward_v1 import reward_init
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    cfg = read(ROOT / 'configs' / (a.experiment + '.json'))
    data = read(ROOT / 'manifests/DATA_V1.json')
    row = data['real'][data['hard_offsets'][0]]
    out = ROOT / 'engineering/dsw' / a.experiment / a.attempt
    assert not (out / 'COMPLETE.json').exists()
    began = time.monotonic()
    reader = Reader()
    item = reader.one(row, language=cfg['kind'] == 'SFT')
    with concurrent.futures.ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn'), initializer=reward_init) as pool:
        model = Model(cfg, pool)
        model.eval()
        with torch.no_grad():
            h = model.hidden(item)
            error = float((h[0] - item['base'].cuda()).abs().max())
            assert error < 1e-4
            initial_plan = model.trajectory(h, item['aux'][None].cuda(), row['token']).cpu()
            # Use original native policy output independently of any expert feedback.
            from cpt_model_v1 import load_head
            from transformers.feature_extraction_utils import BatchFeature
            original = load_head().eval()
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(evaluation_seed(row['token']))
                torch.cuda.manual_seed_all(evaluation_seed(row['token']))
                aux = item['aux'][None].cuda()
                base_plan = original.get_action(item['base'][None].cuda(), BatchFeature(data=dict(his_traj=aux[:, :12], status_feature=aux[:, 12:20])), deterministic=False)['pred_traj'][0].cpu()
            e0_error = float((initial_plan - base_plan).abs().max())
            if cfg['kind'] == 'SFT':
                assert e0_error < 2e-4
            del original
            if cfg['kind'] == 'SFT':
                from vlm_core import raw_features, prepare
                inputs, _ = prepare(model.backbone, raw_features(row))
                raw = model.backbone.model(**inputs).hidden_states[-1].float()
                raw_error = float((raw - h).abs().max())
                assert raw_error == 0
                del raw, inputs
            else:
                raw_error = None
        del h
        save(out / 'E0.json', dict(status='PASS_CPT_NATIVE_E0_AUDIT', token=row['token'], hidden_error=error,
                                  original_IL_versus_native_mode_trajectory_error=e0_error,
                                  raw_image_vs_frozen_prefix_error=raw_error,
                                  reward_mode='v2_conditional_IL_S0_neighbors' if cfg['kind'] == 'GRPO' else None))
        opt = torch.optim.AdamW(model.optimizer_groups(), betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
        scaler = torch.cuda.amp.GradScaler(init_scale=128.)
        model.train()
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        selected = [names[0], next(n for n in names if n.startswith('head.feature_encoder.')), names[-1]]
        language = [n for n in names if n.startswith('backbone.')]
        if language:
            selected += [language[0], language[len(language)//2], language[-1]]
        selected = list(dict.fromkeys(selected))
        before = {n: dict(model.named_parameters())[n].detach().cpu().clone() for n in selected}
        for attempt in range(12):
            torch.manual_seed(SEED + 101)
            torch.cuda.manual_seed_all(SEED + 101)
            opt.zero_grad(set_to_none=True)
            loss = model(item)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=False))
            old = scaler.get_scale()
            if math.isfinite(grad):
                gradients = {n: float(dict(model.named_parameters())[n].grad.float().norm()) for n in selected}
                assert all(math.isfinite(v) and v > 0 for v in gradients.values()), gradients
                scaler.step(opt)
                scaler.update()
                break
            scaler.update(new_scale=old / 2)
        else:
            raise RuntimeError('No finite DSW update after12 scale reductions')
        model.verify(full_reference=True)
        changes = {n: float((dict(model.named_parameters())[n].detach().cpu() - before[n]).abs().max()) for n in selected}
        assert all(v > 0 for v in changes.values()), changes
        details = dict(model.details)
        # Exercise a real complete optimizer+master+scaler+RNG checkpoint round trip.
        out.mkdir(parents=True, exist_ok=True)
        target = out / 'recovery.pt'
        assert not target.exists()
        state = dict(actor=model.actor_state(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), numpy_rng=np.random.get_state(),
                     python_rng=random.getstate(), config=cfg, effective_updates=1, next_data_cursor=1,
                     scheduler_global_update=1)
        torch.save(state, target)
        saved = torch.load(target, map_location='cpu', weights_only=False, mmap=True)
        expected = {n: dict(model.named_parameters())[n].detach().clone() for n in selected}
        with torch.no_grad():
            dict(model.named_parameters())[selected[0]].add_(1)
        model.restore_actor(saved['actor'])
        opt.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        for n in selected:
            assert torch.equal(dict(model.named_parameters())[n].detach(), expected[n])
        assert len(opt.state) == len([p for p in model.parameters() if p.requires_grad])
        model.eval()
        with torch.no_grad():
            after_h = model.hidden(item)
            after_plan = model.trajectory(after_h, item['aux'][None].cuda(), row['token']).cpu()
        assert torch.isfinite(after_plan).all()
        save(out / 'COMPLETE.json', dict(status='PASS_CPT_DSW_GRADIENT_UPDATE_NATIVE_OBJECTIVE_AND_RECOVERY',
                    experiment=a.experiment, config=ref(ROOT / 'configs' / (a.experiment + '.json')),
                    training_seed=SEED, world=1, engineering_only=True, token=row['token'], GT_shape=list(item['gt'].shape),
                    E0=ref(out / 'E0.json'), manifest=model.manifest, gradients=gradients, parameter_changes=changes,
                    loss=float(loss.detach()), gradient=grad, AMP_attempts=attempt + 1, details=details,
                    recovery_state=ref(target), optimizer_state_parameters=len(opt.state), restore_exact=True,
                    trajectory_update_max=float((after_plan-initial_plan).abs().max()),
                    seconds=time.monotonic()-began, peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                    requires_true_16_card_validation=True))
        print('CPT_DSW_PASS', a.experiment, float(loss.detach()), grad, time.monotonic()-began, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', required=True)
    p.add_argument('--attempt', default='v1')
    run(p.parse_args())
