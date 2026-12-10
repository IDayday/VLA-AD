#!/usr/bin/env python3
"""Fixed-G scorer with native real safety and real/recovery off-policy EC."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from tools.qwen_drive_64.inference import FrozenPlanner
from tools.qwen_drive_64.training_data import INPUT_KEYS
from navsim.agents.qwen_drive_64.losses import GeneratorLossConfig, generator_loss
from selected_risk_loss import selected_false_safe_loss
from paired_quality_delta_loss import paired_quality_delta_loss
from matched_ordinary_rank import matched_ordinary_rank_loss
from selected_certified_safe_rank import selected_certified_safe_rank_loss
from branch_pcl_loss import expected_branch_pcl_loss

R = Path(__file__).resolve().parent
P = R / 'paired_recovery_20261208'
REAL = P / 'real_replay_safety'
REAL_EC = P / 'real_temporal_replay'
W = P / 'scorer_warm8k'
B = P / 'systematic_recovery_method'
O = B / 'recovery_full64_temporal'
M = B / 'recovery_temporal_matrix_scale'
IDENTITY = B / 'navhard_branch_diagnostic'
BASE = B / 'matched_ordinary_scorer/evaluation/step_0128'
CK = BASE / 'checkpoint.pt'
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--epochs', type=int, default=3)
parser.add_argument('--batch-size', type=int, default=2)
parser.add_argument('--workers', type=int, default=1)
parser.add_argument('--max-steps', type=int, default=0)
parser.add_argument('--temporal-index', type=Path, default=P / 'future_frame_scale/index_4shards_verified.json')
parser.add_argument('--real-subset', type=Path, help='audited frozen subset of real training/dev tokens for a partial pilot')
parser.add_argument('--ec-rank-weight', type=float, default=0.)
parser.add_argument('--ec-rank-margin', type=float, default=.05)
parser.add_argument('--certified-rank-weight', type=float, default=.5)
parser.add_argument('--cover-temporal', action='store_true', help='iterate through the entire verified recovery temporal pool each epoch')
parser.add_argument('--virtual-ranks', type=int, default=1)
parser.add_argument('--selected-safe-weight', type=float, default=0.)
parser.add_argument('--quality-delta-weight', type=float, default=0.)
parser.add_argument('--generator-weight', type=float, default=1.)
parser.add_argument('--generator-retention-weight', type=float, default=1.)
parser.add_argument('--pair-inventory', type=Path, required=True)
parser.add_argument('--branch-weight', type=float, default=.2)
parser.add_argument('--branch-keep-weight', type=float, default=.1)
parser.add_argument('--pilot-pair', action='store_true', help='only with --max-steps; use the independently audited one-pair pilot')
parser.add_argument('--subset-receipt', type=Path, help='audited train-only subset, permitted only for a bounded early diagnostic')
args = parser.parse_args()
if not args.max_steps or args.generator_weight <= 0 or args.generator_retention_weight < 0 or args.quality_delta_weight < 0 or args.epochs <= 0 or args.batch_size <= 0 or args.workers < 0 or args.ec_rank_weight < 0 or args.ec_rank_margin < 0 or args.certified_rank_weight < 0 or args.virtual_ranks<1 or args.batch_size%args.virtual_ranks or args.selected_safe_weight<0 or args.branch_weight<0 or args.branch_keep_weight<0:
    raise ValueError('invalid training configuration')
real = json.loads((REAL / 'manifest_qualified.json').read_text())
eq = json.loads((REAL / 'generator_equivalence.json').read_text())
wm = json.loads((W / 'manifest.json').read_text())
wq = json.loads((W / 'query_coverage.json').read_text())
temporal = json.loads(args.temporal_index.read_text())
real_temporal = json.loads((REAL_EC / 'pairs.json').read_text())
if real_temporal.get('state') != 'complete':
    raise ValueError('real temporal replay pairs missing')
if not args.max_steps:
    real_ec_coverage = json.loads((REAL_EC / 'ec_labels/coverage.json').read_text())
    if (real_ec_coverage.get('state') != 'passed' or real_ec_coverage.get('pairs') != len(real_temporal['pairs'])
            or not real_ec_coverage.get('all_contexts_verified')
            or not real_ec_coverage.get('candidate_aligned_queries')
            or real_ec_coverage.get('navhard_used_in_training')):
        raise ValueError('verified real temporal EC coverage missing')
if (eq.get('state') != 'passed' or eq.get('changed_non_scorer_tensors')
        or eq.get('new_checkpoint_sha256') != real['source_checkpoint_sha256']
        or eq.get('old_checkpoint_sha256') != wq.get('generator_sha256')
        or eq.get('old_checkpoint_sha256') != temporal.get('checkpoint_sha256')
        or wq.get('state') != 'passed' or wq.get('exact') != 8000
        or temporal.get('state') != 'passed' or not temporal.get('candidate_aligned_queries')):
    raise ValueError('exact source/recovery generator equivalence is missing')
source_sha = real['source_checkpoint_sha256']
old_sha = eq['old_checkpoint_sha256']
h = hashlib.sha256()
with CK.open('rb') as f:
    for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
        h.update(block)
branch_source_sha = h.hexdigest()
identity = json.loads((IDENTITY / 'source_generator_equivalence.json').read_text())
identity_hashes = json.loads((IDENTITY / 'source_generator_hashes.json').read_text())
matrix_manifest = json.loads((M / 'manifest.json').read_text())
matrix_coverage = json.loads((M / 'coverage.json').read_text())
if (identity.get('state') != 'passed' or identity.get('unexpected')
        or identity.get('training_on_evaluation') is not False
        or identity_hashes.get('old_sha256') != source_sha
        or identity_hashes.get('new_sha256') != branch_source_sha
        or matrix_manifest.get('navhard_used_in_training') is not False
        or not matrix_manifest.get('off_policy_next_state')
        or matrix_manifest.get('full_next_frame_pdms_available') is not False
        or matrix_manifest.get('source_checkpoint_sha256') != old_sha
        or matrix_coverage.get('state') != 'passed'
        or not matrix_coverage.get('candidate_aligned_queries')):
    raise ValueError('recovery source or exact generator identity not verified')
if args.pilot_pair:
    if args.subset_receipt or not args.max_steps or json.loads((O / 'independent_pilot_audit.json').read_text()).get('state') != 'passed':
        raise ValueError('pilot pair is permitted only for bounded smoke with an independent audit')
    branch_pairs = [matrix_manifest['pairs'][0]]
    full64_label_root = O / 'pilot'
    if branch_pairs[0]['split'] != 'train':
        raise ValueError('pilot pair must use train split')
elif args.subset_receipt:
    subset = json.loads(args.subset_receipt.read_text())
    if (not args.max_steps or subset.get('state') != 'passed' or subset.get('pairs') != 256
            or subset.get('candidate_pairs') != 256 * 4096 or subset.get('uses_navhard_test_data') is not False
            or subset.get('source_checkpoint_sha256') != old_sha or not subset.get('candidate_aligned_queries')
            or subset.get('full_next_frame_pdms_available') is not False):
        raise ValueError('audited bounded recovery train subset required')
    chosen = set(subset['previous_tokens'])
    branch_pairs = [x for x in matrix_manifest['pairs'] if x['split'] == 'train' and x['previous_token'] in chosen]
    full64_label_root = O / 'labels'
    if len(chosen) != 256 or len(branch_pairs) != 256:
        raise ValueError('subset token coverage mismatch')
else:
    full64 = json.loads((O / 'coverage.json').read_text())
    if (full64.get('state') != 'passed' or full64.get('pairs') != 2304
            or full64.get('candidate_pairs') != 2304 * 4096
            or full64.get('uses_navhard_test_data') is not False
            or full64.get('full_next_frame_pdms_available') is not False
            or not full64.get('candidate_aligned_queries')):
        raise ValueError('full recovery 64x64 audit required')
    branch_pairs = [x for x in matrix_manifest['pairs'] if x['split'] == 'train']
    full64_label_root = O / 'labels'
    if len(branch_pairs) != 2048:
        raise ValueError('incorrect train pair population')
matrix_roots = {shard: json.loads((P / f'future_frame_scale/shard_{shard:02d}/previous_feature_roots.json').read_text())
                for shard in {x['data_shard'] for x in branch_pairs}}
real_train, real_dev = real['real_train'], real['real_dev']
all_real_dev_logs = {x['source_log'] for x in real_dev}
if args.max_steps:
    # Only already complete, real oracle labels can enter the bounded smoke.
    real_train = [x for x in real_train if (REAL / 'labels' / f"{x['token']}.npz").is_file()]
    if len(real_train) < 8:
        raise ValueError('need eight real labeled states for the bounded smoke')
elif args.real_subset:
    subset = json.loads(args.real_subset.read_text())
    if subset.get('state') != 'passed' or subset.get('navhard_used_in_training') is not False:
        raise ValueError('partial real subset receipt missing')
    train_tokens, dev_tokens = set(subset['train_tokens']), set(subset['dev_tokens'])
    if train_tokens & dev_tokens:
        raise ValueError('partial real token overlap')
    real_train = [x for x in real_train if x['token'] in train_tokens]
    real_dev = [x for x in real_dev if x['token'] in dev_tokens]
    if len(real_train) != len(train_tokens) or len(real_dev) != len(dev_tokens) or len(real_train) < 1000 or len(real_dev) < 16:
        raise ValueError('partial real token coverage or minimum unmet')
    if any(not (REAL / 'labels' / f"{x['token']}.npz").is_file() for x in real_train + real_dev):
        raise ValueError('partial real native labels missing')
else:
    receipt = json.loads((REAL / 'labels/coverage.json').read_text())
    if (receipt.get('state') != 'passed' or receipt.get('scene_count') != len(real_train) + len(real_dev)
            or receipt.get('checkpoint_sha256') != source_sha or receipt.get('ec_pair_available') is not False
            or real.get('uses_navhard_training_states')):
        raise ValueError('full official real-label coverage missing')
real_dev_logs = all_real_dev_logs
temporal_dev = [x for x in temporal['pairs'] if x['split'] == 'dev']
temporal_dev_logs = {x['source_log'] for x in temporal_dev}
inventory = json.loads(args.pair_inventory.read_text())
if (inventory.get('state')!='passed' or inventory.get('navhard_used_in_training') is not False or not inventory.get('candidate_query_and_label_verified')
    or inventory.get('source_checkpoint_old_sha256')!=old_sha or inventory.get('source_checkpoint_real_sha256')!=source_sha):
    raise ValueError('paired quality inventory unavailable')
pair_dev_logs={x['source_log'] for x in inventory['items'] if x['split']=='pair_dev'}
paired_train=[x for x in inventory['items'] if x['split']=='pair_train' and any(d<2. for d in x['matching_ade_m'])]
if len(paired_train)<100 or not pair_dev_logs or {x['source_log'] for x in paired_train}&pair_dev_logs:raise ValueError('insufficient isolated paired samples')
excluded = real_dev_logs | temporal_dev_logs | pair_dev_logs
branch_pairs=[x for x in branch_pairs if x['source_log'] not in pair_dev_logs]
if len(branch_pairs)<1800:raise ValueError('insufficient branch data after pair-dev isolation')
if any(x['source_log'] in excluded for x in branch_pairs):
    raise ValueError('recovery pair source overlaps an independent development log')
real_train = [x for x in real_train if x['source_log'] not in excluded]
recovery = [x for x in wm['recovery_train'] if x['source_log'] not in excluded]
temporal_train = [x for x in temporal['pairs'] if x['split'] == 'train' and x['source_log'] not in excluded]
real_ec_train = [x for x in real_temporal['pairs'] if x['split'] == 'train' and x['source_log'] not in excluded]
real_ec_dev = [x for x in real_temporal['pairs'] if x['split'] == 'dev']
if args.max_steps:
    real_ec_train = [x for x in real_ec_train if (REAL_EC / 'ec_labels' / f"{x['previous_token']}.npz").is_file()]
replay = [x for x in wm['replay_train'] if x['source_log'] not in excluded]
if any(x['source_log'] in pair_dev_logs for x in (real_train+recovery+temporal_train+real_ec_train+replay+branch_pairs)):
    raise ValueError('pair-dev log leaks into gradient training pools')
if ({x['source_log'] for x in real_train} & excluded or not real_dev or not temporal_dev
        or len(recovery) < 6000 or len(temporal_train) < 2000 or len(replay) < 10000
        or len(real_train) < (8 if args.max_steps else 1000)
        or len(real_ec_train) < (8 if args.max_steps else 1000) or len(real_ec_dev) < 100
        or ({x['source_log'] for x in real_ec_train} & {x['source_log'] for x in real_ec_dev})):
    raise ValueError('training/validation log isolation or retention pool failed')

dist.init_process_group('nccl')
rank, world = dist.get_rank(), dist.get_world_size()
device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
torch.cuda.set_device(device)
torch.set_num_threads(2)
torch.manual_seed(42 + rank)
planner = FrozenPlanner(CK, device)
model = planner.model
if getattr(model, 'selector', None) != 'v2_factorized':
    raise ValueError('certified preference requires the deployed v2_factorized readout')
model.requires_grad_(False)
model.set_scorer_training()
model.v2_temporal_head.requires_grad_(False)
scorer_names={n for n,p in model.named_parameters() if p.requires_grad}
model.requires_grad_(False)
model.base.base.set_generator_training()
generator_names={n for n,p in model.named_parameters() if p.requires_grad}
if not scorer_names or not generator_names or scorer_names & generator_names:raise ValueError('expected disjoint generator/scorer parameters')
for n,p in model.named_parameters():p.requires_grad_(n in scorer_names or n in generator_names)
model.train()
teacher = FrozenPlanner(CK, device).model.eval().requires_grad_(False)
generator_cfg=GeneratorLossConfig(matching='nearest_wta',anchor_weight=.001,anchor_warmup_steps=2000,selective_proposal_quality_weight=0.)

def features(root, token):
    f = torch.load(root / 'prefix' / f'{token}.pt', map_location='cpu', weights_only=False)
    d = torch.load(root / 'dense' / f'{token}.pt', map_location='cpu', weights_only=False)
    if f['token'] != token or d['token'] != token:
        raise ValueError('cached observation token mismatch')
    return {**{k: f[k] for k in INPUT_KEYS}, 'dense_prefix': d['dense_prefix']}

def digest(t):
    return hashlib.sha256(np.ascontiguousarray(t, dtype=np.float64).tobytes()).hexdigest()

def query(path, token, candidate_sha, generator_sha):
    q = torch.load(path, map_location='cpu', weights_only=False)
    hidden = q['generator_hidden']
    if (q['token'] != token or q['candidate_sha256'] != candidate_sha or q['generator_sha256'] != generator_sha
            or q['max_trajectory_delta'] != 0 or hidden.ndim != 2 or hidden.shape[0] != 64 or not torch.isfinite(hidden).all()):
        raise ValueError('candidate/query provenance mismatch')
    return hidden

def supervised(row, root, generator_sha):
    token = row['token']
    candidate_root = root / ('candidates_native' if root == REAL else '')
    with np.load(candidate_root / 'candidates' / f'{token}.npz', allow_pickle=False) as c:
        traj = c['trajectories'].copy()
        if str(c['token'].item()) != token:
            raise ValueError('candidate token mismatch')
    sha = digest(traj)
    with np.load(root / 'labels' / f'{token}.npz', allow_pickle=False) as lab:
        if (str(lab['token'].item()) != token or str(lab['candidate_sha256'].item()) != sha
                or not lab['v2_component_mask'].all()):
            raise ValueError('single-frame reactive label mismatch')
        weights = lab['v2_weighted_metric_weights']
        values = lab['v2_weighted_metrics']
        components_check = lab['v2_component_values']
        q_check = lab['v2_single_frame_total']
        product = lab['v2_multiplicative_product']
        if (not np.allclose(weights, np.array([5., 5., 2., 2., 2.]), atol=0, rtol=0)
                or not np.allclose(components_check[:, :4].prod(-1), product, atol=1e-6, rtol=0)
                or not np.allclose(14*q_check, product*(values[:, :4]*weights[:, :4]).sum(-1), atol=2e-5, rtol=0)):
            raise ValueError('single-frame labels do not satisfy certified score decomposition')
        truth, components = lab['v2_single_frame_total'].copy(), lab['v2_component_values'].copy()
    if traj.shape != (64, 8, 3) or truth.shape != (64,) or components.shape != (64, 8):
        raise ValueError('invalid real/recovery label shape')
    f = features(Path(row['feature_root']), token)
    f.update(candidate_trajectories=torch.from_numpy(traj), truth=torch.from_numpy(truth),
             components=torch.from_numpy(components),
             generator_hidden=query(candidate_root / 'queries_aligned' / f'{token}.pt', token, sha, generator_sha))
    return f

def temporal_state(row):
    root = P / f"future_frame_scale/shard_{row['shard']:02d}"
    token, old = row['next_token'], row['previous_token']
    with np.load(root / 'predictions/next' / f'{token}.npz', allow_pickle=False) as c:
        traj = c['trajectories'].copy()
        if str(c['token'].item()) != token or str(c['checkpoint_sha256'].item()) != old_sha:
            raise ValueError('temporal candidate identity mismatch')
    sha = digest(traj)
    with np.load(root / 'ec_labels' / f'{old}.npz', allow_pickle=False) as z:
        if (not bool(z['context_verified'].item()) or str(z['next_candidate_sha256'].item()) != sha
                or str(z['split'].item()) != row['split'] or sha != row['candidate_sha256']):
            raise ValueError('temporal label identity mismatch')
        truth = z['ec'].copy()
    f = features(root / 'features', token)
    f.update(candidate_trajectories=torch.from_numpy(traj), truth=torch.from_numpy(truth),
             generator_hidden=query(root / 'predictions/queries' / f'{token}.pt', token, sha, old_sha))
    return f

def real_temporal_state(row):
    token, old = row['next_observation']['token'], row['previous_token']
    with np.load(REAL_EC / 'predictions/next' / f'{token}.npz', allow_pickle=False) as c:
        traj = c['trajectories'].copy()
        if str(c['token'].item()) != token or str(c['checkpoint_sha256'].item()) != source_sha:
            raise ValueError('real temporal candidate identity mismatch')
    sha = digest(traj)
    with np.load(REAL_EC / 'ec_labels' / f'{old}.npz', allow_pickle=False) as z:
        if (not bool(z['context_verified'].item()) or str(z['next_token'].item()) != token
                or str(z['next_candidate_sha256'].item()) != sha or str(z['checkpoint_sha256'].item()) != source_sha
                or str(z['split'].item()) != row['split']):
            raise ValueError('real temporal label identity mismatch')
        truth = z['ec'].copy()
    if traj.shape != (64, 8, 3) or truth.shape != (64,):
        raise ValueError('real temporal candidate/label shape')
    f = features(Path(row['next_observation']['feature_root']), token)
    f.update(candidate_trajectories=torch.from_numpy(traj), truth=torch.from_numpy(truth),
             generator_hidden=query(REAL_EC / 'predictions/queries_next' / f'{token}.pt', token, sha, source_sha))
    return f

def branch_pair(pair):
    shard = pair['data_shard']
    root = P / f'future_frame_scale/shard_{shard:02d}'
    old, new = pair['previous_token'], pair['next_observation']['token']
    with np.load(full64_label_root / f'{old}.npz', allow_pickle=False) as lab:
        if (str(lab['previous_token'].item()) != old or str(lab['next_token'].item()) != new
                or str(lab['checkpoint_sha256'].item()) != old_sha
                or str(lab['split'].item()) != 'train' or not bool(lab['off_policy_next_state'].item())):
            raise ValueError('recovery pair native label provenance mismatch')
        shas = (str(lab['previous_candidate_sha256'].item()), str(lab['next_candidate_sha256'].item()))
        q, product, ec = lab['v2_single_frame_total'].copy(), lab['v2_multiplicative_product'].copy(), lab['ec'].copy()
    states = []
    for token, subdir, feature_root, candidate_sha in (
            (old, 'previous', Path(matrix_roots[shard][old]), shas[0]),
            (new, 'next', root / 'features', shas[1])):
        with np.load(root / 'predictions' / subdir / f'{token}.npz', allow_pickle=False) as c:
            traj = c['trajectories'].copy()
            if str(c['token'].item()) != token or str(c['checkpoint_sha256'].item()) != old_sha or digest(traj) != candidate_sha:
                raise ValueError('recovery temporal candidate mismatch')
        f = features(feature_root, token)
        f.update(candidate_trajectories=torch.from_numpy(traj),
                 generator_hidden=query(root / 'predictions/queries' / f'{token}.pt', token, candidate_sha, old_sha))
        states.append(f)
    target = (14 * q[:, None] + 2 * product[:, None] * ec) / 16
    if target.shape != (64, 64) or not np.isfinite(target).all() or (target < 0).any() or (target > 1.00001).any():
        raise ValueError('invalid observed-recovery pair target')
    return states[0], states[1], torch.from_numpy(target.astype(np.float32))

class Data(Dataset):
    epoch = 0
    def __init__(self, rows, mode):
        self.rows, self.mode = rows, mode
    def __len__(self):
        return len(temporal_train) if self.mode == 'train' and args.cover_temporal else len(self.rows)
    def __getitem__(self, i):
        row = self.rows[(i + self.epoch * 97) % len(self.rows)] if self.mode == 'train' and args.cover_temporal else self.rows[i]
        if self.mode == 'real_dev':
            return supervised(row, REAL, source_sha)
        if self.mode == 'temporal_dev':
            return temporal_state(row)
        if self.mode == 'real_ec_dev':
            return real_temporal_state(row)
        seed_text = f"42:{self.epoch}:{i}:{row['token']}" if args.cover_temporal else f"42:{self.epoch}:{row['token']}"
        key = hashlib.blake2b(seed_text.encode(), digest_size=32).digest()
        rr = recovery[int.from_bytes(key[:8], 'little') % len(recovery)]
        tr = temporal_train[i] if args.cover_temporal else temporal_train[int.from_bytes(key[8:16], 'little') % len(temporal_train)]
        replay_row = replay[int.from_bytes(key[16:], 'little') % len(replay)]
        real_ec_row = real_ec_train[(i + self.epoch * 101) % len(real_ec_train)] if args.cover_temporal else real_ec_train[int.from_bytes(key[24:], 'little') % len(real_ec_train)]
        nav_now, nav_prev, branch_reward = branch_pair(branch_pairs[(i + self.epoch * 97) % len(branch_pairs)])
        pr=paired_train[(i+self.epoch*97)%len(paired_train)]
        paired_real=supervised(pr['real_row'],REAL,source_sha)
        paired_rec=supervised(pr['recovery_row'],Path(pr['recovery_bank']),old_sha)
        paired_real['g_target']=torch.tensor(pr['real_row']['target'],dtype=torch.float32)
        paired_rec['g_target']=torch.tensor(pr['recovery_row']['target'],dtype=torch.float32)
        midx=torch.tensor(pr['recovery_to_real_index'],dtype=torch.long)
        mmask=torch.tensor([d<2. for d in pr['matching_ade_m']],dtype=torch.bool)
        if not mmask.any():raise ValueError('selected pair has no eligible geometric match')
        return (supervised(row, REAL, source_sha), supervised(rr, W, old_sha), temporal_state(tr), real_temporal_state(real_ec_row),
                features(Path(replay_row['feature_root']), replay_row['token']), nav_now, nav_prev, branch_reward,paired_real,paired_rec,midx,mmask)

class Net(torch.nn.Module):
    def __init__(self, scorer, reference):
        super().__init__()
        self.scorer, self.reference = scorer, reference
    def forward(self, real_batch, recovery_batch, temporal_batch, real_ec_batch, replay_batch, nav_now, nav_prev, branch_reward, paired_real, paired_rec, match_indices, match_mask, step):
        targets=torch.cat((paired_rec.pop('g_target'),paired_real.pop('g_target')),0).float()
        gbatch={k:torch.cat((paired_rec[k],paired_real[k]),0) for k in (*INPUT_KEYS,'dense_prefix')}
        gbatch.update(targets=targets[:,None],target_mask=torch.ones((len(targets),1),device=targets.device,dtype=torch.bool),imitation_target_mask=torch.ones((len(targets),1),device=targets.device,dtype=torch.bool))
        generated=self.scorer.generate(gbatch)
        g_loss=generator_loss(generated,gbatch,self.scorer.base.base.heads.anchors,step,generator_cfg)['loss']
        with torch.no_grad():teacher_g=self.reference.generate(gbatch)['trajectories'].float()
        student_g=generated['trajectories'].float();angle=student_g[...,2]-teacher_g[...,2];angle=torch.atan2(angle.sin(),angle.cos())
        g_retention=F.smooth_l1_loss(student_g[...,:2]/10.,teacher_g[...,:2]/10.)+.2*F.smooth_l1_loss(angle,torch.zeros_like(angle))
        def conditional_ec_rank(scores, reference_scores, truth):
            # Only compare candidates in the source scorer's near-best set.
            # This uses predicted quality as a proxy, not a safety guarantee.
            ref = reference_scores.detach().float()
            eligible = ref >= ref.max(-1, keepdim=True).values - args.ec_rank_margin
            good = eligible & (truth >= .5)
            bad = eligible & (truth < .5)
            informative = good.any(-1) & bad.any(-1)
            logits = scores.float() / .05
            all_lse = torch.logsumexp(logits.masked_fill(~eligible, -1e4), dim=-1)
            good_lse = torch.logsumexp(logits.masked_fill(~good, -1e4), dim=-1)
            return ((all_lse - good_lse) * informative.float()).sum() / informative.float().sum().clamp_min(1.)
        def single(batch):
            traj, truth, components = batch.pop('candidate_trajectories'), batch.pop('truth').float(), batch.pop('components').float()
            pred = self.scorer.score_trajectories(batch, traj)
            values = pred['v2_single_logits'].float().sigmoid()
            value = F.smooth_l1_loss(values, truth)
            comp = F.binary_cross_entropy_with_logits(pred['v2_component_logits'].float(), components)
            regret = (truth.max(-1).values - (F.softmax(values / .05, -1) * truth).sum(-1)).mean()
            return traj, truth, components, pred, value, comp, regret
        rt, rv, rc, rp, real_value, real_safety, real_regret = single(real_batch)
        _, rec_truth, rec_components, rec_pred, rec_value, rec_safety, rec_regret = single(recovery_batch)
        certified_rank = (matched_ordinary_rank_loss(rp['scores'], rv, rc)
                          + .5 * matched_ordinary_rank_loss(rec_pred['scores'], rec_truth, rec_components))
        selected_safe_rank,selected_safe_fraction=selected_certified_safe_rank_loss(rec_pred['scores'],rec_truth,rec_components)
        risk = selected_false_safe_loss(rp['scores'], rp['v2_component_logits'], rc)
        with torch.no_grad():
            ref_real = self.reference.score_trajectories(real_batch, rt)
        real_keep = (F.mse_loss(rp['scores'].float(), ref_real['scores'].float())
                     + F.mse_loss(rp['v2_component_logits'].float().sigmoid(), ref_real['v2_component_logits'].float().sigmoid()))
        tt, ec = temporal_batch.pop('candidate_trajectories'), temporal_batch.pop('truth').float()
        tp = self.scorer.score_trajectories(temporal_batch, tt)
        ec_loss = F.binary_cross_entropy_with_logits(tp['v2_comfort_logits'].float(), ec)
        ret, rec_ec = real_ec_batch.pop('candidate_trajectories'), real_ec_batch.pop('truth').float()
        real_ec_pred = self.scorer.score_trajectories(real_ec_batch, ret)
        real_ec_loss = F.binary_cross_entropy_with_logits(real_ec_pred['v2_comfort_logits'].float(), rec_ec)
        with torch.no_grad():
            ref_temporal = self.reference.score_trajectories(temporal_batch, tt)
            ref_real_ec = self.reference.score_trajectories(real_ec_batch, ret) if args.ec_rank_weight else None
        temporal_keep = (F.mse_loss(tp['v2_single_logits'].float().sigmoid(), ref_temporal['v2_single_logits'].float().sigmoid())
                         + F.mse_loss(tp['v2_component_logits'].float().sigmoid(), ref_temporal['v2_component_logits'].float().sigmoid()))
        with torch.no_grad():
            generated = self.reference.generate(replay_batch)
            replay_traj = generated['trajectories']
            replay_batch['generator_hidden'] = generated['generator_hidden']
            ref_replay = self.reference.score_trajectories(replay_batch, replay_traj)
        replay_pred = self.scorer.score_trajectories(replay_batch, replay_traj)
        replay_keep = (F.mse_loss(replay_pred['scores'].float(), ref_replay['scores'].float())
                       + F.mse_loss(replay_pred['v2_component_logits'].float().sigmoid(), ref_replay['v2_component_logits'].float().sigmoid())
                       + F.mse_loss(replay_pred['v2_comfort_logits'].float().sigmoid(), ref_replay['v2_comfort_logits'].float().sigmoid()))
        real_loss = real_value + .5 * real_safety + .3 * real_regret + .25 * risk
        rec_loss = rec_value + .5 * rec_safety + .3 * rec_regret
        rank_loss = (conditional_ec_rank(tp['scores'], ref_temporal['scores'], ec)
                     + conditional_ec_rank(real_ec_pred['scores'], ref_real_ec['scores'], rec_ec)) if args.ec_rank_weight else ec_loss.new_zeros(())
        tn, tp_nav = nav_now.pop('candidate_trajectories'), nav_prev.pop('candidate_trajectories')
        pred_now = self.scorer.score_trajectories(nav_now, tn)['scores']
        pred_prev = self.scorer.score_trajectories(nav_prev, tp_nav)['scores']
        with torch.no_grad():
            ref_now = self.reference.score_trajectories(nav_now, tn)['scores']
            ref_prev = self.reference.score_trajectories(nav_prev, tp_nav)['scores']
        branch_loss, branch_keep, branch_expected = expected_branch_pcl_loss(
            pred_now, pred_prev, branch_reward, ref_now, ref_prev)
        _,pair_real_truth,_,pair_real_pred,_,_,_=single(paired_real)
        _,pair_rec_truth,_,pair_rec_pred,_,_,_=single(paired_rec)
        delta_loss,delta_fraction=paired_quality_delta_loss(pair_real_pred['v2_single_logits'],pair_rec_pred['v2_single_logits'],pair_real_truth,pair_rec_truth,match_indices,match_mask)
        loss = args.generator_weight*(g_loss+args.generator_retention_weight*g_retention) + args.quality_delta_weight*delta_loss + args.branch_weight * branch_loss + args.branch_keep_weight * branch_keep + real_loss + .5 * rec_loss + .25 * ec_loss + .25 * real_ec_loss + args.ec_rank_weight * rank_loss + args.certified_rank_weight * certified_rank + args.selected_safe_weight*selected_safe_rank + 2 * temporal_keep + .5 * real_keep + replay_keep
        return loss, real_loss.detach(), rec_loss.detach(), ec_loss.detach(), real_ec_loss.detach(), rank_loss.detach(), risk.detach(), replay_keep.detach(), certified_rank.detach(), selected_safe_rank.detach(), selected_safe_fraction.detach(), branch_loss.detach(), branch_keep.detach(), branch_expected.detach(), delta_loss.detach(), delta_fraction.detach(), g_loss.detach(), g_retention.detach()

net = DDP(Net(model, teacher), device_ids=[device.index], find_unused_parameters=True, broadcast_buffers=False)
params = [v for v in model.parameters() if v.requires_grad]
if len(params) <= 2:
    raise ValueError('scorer representation is not trainable')
opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01, betas=(.9, .95), fused=True)
data = Data(real_train, 'train')
sampler = DistributedSampler(data, num_replicas=world, rank=rank, shuffle=True, seed=42)
if args.virtual_ranks>1:
    sampler.num_samples=math.ceil(len(data)/(world*args.batch_size))*args.batch_size
    sampler.total_size=sampler.num_samples*world
loader = DataLoader(data, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=True)

def dev_loader(rows, mode):
    dataset = Data(rows, mode)
    # Preserve the original pair grouping while distributing whole batches.
    batches = [list(range(i, min(i+2, len(dataset)))) for i in range(0, len(dataset), 2)]
    indices = [i for batch in batches[rank::world] for i in batch]
    return DataLoader(Subset(dataset, indices), batch_size=2, num_workers=args.workers)

@torch.no_grad()
def evaluate():
    model.eval()
    # Sum over actual selected candidates; reports are per-state, not 64 independent scenes.
    totals = torch.zeros(12, dtype=torch.float64, device=device)
    for batch in dev_loader(real_dev, 'real_dev'):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        traj, truth, components = batch.pop('candidate_trajectories'), batch.pop('truth').float(), batch.pop('components').float()
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            old = teacher.score_trajectories(batch, traj)
            new = model.score_trajectories(batch, traj)
        indices_old, indices_new = old['scores'].argmax(-1), new['scores'].argmax(-1)
        n = truth.shape[0]
        i = torch.arange(n, device=device)
        safety_old = (components[i, indices_old][:, (0, 1, 2, 3, 5)] >= .999).all(-1)
        safety_new = (components[i, indices_new][:, (0, 1, 2, 3, 5)] >= .999).all(-1)
        totals += torch.stack((truth[i, indices_old].double().sum(), truth[i, indices_new].double().sum(),
                               safety_old.double().sum(), safety_new.double().sum(),
                               (indices_old != indices_new).double().sum(),
                               torch.tensor(float(n), device=device, dtype=torch.float64),
                               torch.zeros((), device=device, dtype=torch.float64),
                               torch.zeros((), device=device, dtype=torch.float64),
                               torch.zeros((), device=device, dtype=torch.float64),
                               torch.zeros((), device=device, dtype=torch.float64),
                               torch.zeros((), device=device, dtype=torch.float64),
                               torch.zeros((), device=device, dtype=torch.float64)))
    for batch in dev_loader(temporal_dev, 'temporal_dev'):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        traj, truth = batch.pop('candidate_trajectories'), batch.pop('truth').float()
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model.score_trajectories(batch, traj)['v2_comfort_logits'].float()
        totals[6] += F.binary_cross_entropy_with_logits(logits, truth, reduction='sum').double()
        totals[7] += truth.numel()
    for batch in dev_loader(real_ec_dev, 'real_ec_dev'):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        traj, truth = batch.pop('candidate_trajectories'), batch.pop('truth').float()
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            old = teacher.score_trajectories(batch, traj)
            new = model.score_trajectories(batch, traj)
        i = torch.arange(truth.shape[0], device=device)
        totals[8] += truth[i, old['scores'].argmax(-1)].double().sum()
        totals[9] += truth[i, new['scores'].argmax(-1)].double().sum()
        totals[10] += truth.shape[0]
        totals[11] += F.binary_cross_entropy_with_logits(new['v2_comfort_logits'].float(), truth, reduction='sum').double()
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    old_q, new_q, old_safe, new_safe, changed, count, ec_sum, ec_count, real_ec_old, real_ec_new, real_ec_n, real_ec_bce = totals.tolist()
    model.set_scorer_training()
    model.v2_temporal_head.requires_grad_(False)
    return {'real_states': int(count), 'source_real_quality': old_q/count, 'model_real_quality': new_q/count,
            'source_real_five_gate_safe': int(old_safe), 'model_real_five_gate_safe': int(new_safe),
            'real_changed_choice': int(changed), 'temporal_dev_pairs': len(temporal_dev),
            'temporal_ec_bce': ec_sum/ec_count, 'real_temporal_dev_pairs': int(real_ec_n),
            'source_real_temporal_selected_ec_pass': int(real_ec_old),
            'model_real_temporal_selected_ec_pass': int(real_ec_new),
            'real_temporal_ec_bce': real_ec_bce/(64 * real_ec_n),
            'scope': 'real temporal next observation is off-policy; source previous plan fixed'}

if rank == 0:
    args.out.mkdir(parents=True, exist_ok=True)
    run = {'source_checkpoint_sha256': source_sha, 'recovery_generator_sha256': old_sha,
           'temporal_index': str(args.temporal_index),
           'real_subset': str(args.real_subset) if args.real_subset else None,
           'generator_tensors_exactly_equal': True, 'real_train_states': len(real_train), 'real_dev_states': len(real_dev),
           'recovery_retention_pool': len(recovery), 'temporal_train_pairs': len(temporal_train),
           'temporal_dev_pairs': len(temporal_dev), 'real_replay_pool': len(replay),
           'real_temporal_train_pairs': len(real_ec_train), 'real_temporal_dev_pairs': len(real_ec_dev),
           'real_temporal_ec_weight': .25,
           'conditional_ec_rank_weight': args.ec_rank_weight, 'source_score_margin_proxy': args.ec_rank_margin,
           'certified_rank_weight': args.certified_rank_weight,
           'certified_rank_scope': 'ordinary single-frame ordering with same pair count and loser, near-boundary replacements; not certified and not closed-loop',
           'cover_temporal_each_epoch': args.cover_temporal,
           'source_model_may_have_seen_real_dev_logs': True, 'generator_frozen': False, 'generator_weight':args.generator_weight, 'generator_retention_weight':args.generator_retention_weight, 'scorer_candidate_scope':'cached frozen-source generator candidates and matching query; later adapt to new generator',
           'real_labels': 'official native 64-candidate reactive single-frame with human filter; no adjacent EC',
           'temporal_labels': 'off-policy observed next state, source 47.098 previous plan fixed',
           'navhard_used_in_training': False, 'recovery_full64_train_pairs': len(branch_pairs),
           'full64_pilot_only': args.pilot_pair, 'bounded_subset_receipt': str(args.subset_receipt) if args.subset_receipt else None, 'pair_objective_weight': args.branch_weight,
           'branch_keep_weight': args.branch_keep_weight, 'branch_source_checkpoint_sha256': branch_source_sha,
           'branch_scope': 'recovery-only prior native quality plus all 64x64 real observed-pair EC; next observation is off-policy and its full safety and quality are unavailable',
           'pair_inventory':str(args.pair_inventory), 'quality_delta_weight':args.quality_delta_weight, 'paired_train_count':len(paired_train), 'paired_dev_log_count':len(pair_dev_logs), 'pair_dev_logs_excluded_from_all_gradient_pools':True, 'matching_ade_threshold_m':2., 'batch_size_per_gpu': args.batch_size, 'world_size': world, 'virtual_ranks':args.virtual_ranks,
           'selected_safe_weight':args.selected_safe_weight, 'selected_safe_scope':'currently selected failing 5-gate candidate versus safe >=.8 alternative certified under unknown EC; single-frame labels only',
           'epochs': args.epochs, 'smoke': bool(args.max_steps)}
    (args.out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
dist.barrier()
if not args.max_steps:
    initial = evaluate()
    if rank == 0:
        with (args.out / 'dev_metrics.jsonl').open('a') as f:
            f.write(json.dumps({'step': 0, **initial}) + '\n')
dist.barrier()
step, start, finished = 0, time.time(), False
for epoch in range(args.epochs):
    sampler.set_epoch(epoch)
    data.epoch = epoch
    for rb, rec, temp, real_ec_batch, replay_batch, nav_now, nav_prev, branch_reward, paired_real, paired_rec, match_indices, match_mask in loader:
        rb = {k:v.to(device, non_blocking=True) for k,v in rb.items()}
        rec = {k:v.to(device, non_blocking=True) for k,v in rec.items()}
        temp = {k:v.to(device, non_blocking=True) for k,v in temp.items()}
        real_ec_batch = {k:v.to(device, non_blocking=True) for k,v in real_ec_batch.items()}
        replay_batch = {k:v.to(device, non_blocking=True) for k,v in replay_batch.items()}
        nav_now = {k:v.to(device, non_blocking=True) for k,v in nav_now.items()}
        nav_prev = {k:v.to(device, non_blocking=True) for k,v in nav_prev.items()}
        branch_reward = branch_reward.to(device, non_blocking=True)
        paired_real={k:v.to(device,non_blocking=True) for k,v in paired_real.items()}
        paired_rec={k:v.to(device,non_blocking=True) for k,v in paired_rec.items()}
        match_indices=match_indices.to(device,non_blocking=True);match_mask=match_mask.to(device,non_blocking=True)
        opt.zero_grad(set_to_none=True)
        metrics=None
        for virtual_rank in range(args.virtual_ranks):
            def micro(batch):return {k:v[virtual_rank::args.virtual_ranks] for k,v in batch.items()}
            sync=net.no_sync() if virtual_rank+1<args.virtual_ranks else contextlib.nullcontext()
            with sync,sdpa_kernel(SDPBackend.MATH):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    current=net(micro(rb),micro(rec),micro(temp),micro(real_ec_batch),micro(replay_batch),micro(nav_now),micro(nav_prev),branch_reward[virtual_rank::args.virtual_ranks],micro(paired_real),micro(paired_rec),match_indices[virtual_rank::args.virtual_ranks],match_mask[virtual_rank::args.virtual_ranks],step)
                if not torch.isfinite(current[0]):raise FloatingPointError('nonfinite real/recovery scorer loss')
                (current[0]/args.virtual_ranks).backward()
            detached=[v.detach()/args.virtual_ranks for v in current]
            metrics=detached if metrics is None else [a+b for a,b in zip(metrics,detached)]
        loss, real_loss, rec_loss, ec_loss, real_ec_loss, rank_loss, risk, keep, certified_rank, selected_safe_rank, selected_safe_fraction, branch_loss, branch_keep, branch_expected,delta_loss,delta_fraction,g_loss,g_retention=metrics
        g_norm=torch.nn.utils.clip_grad_norm_([p for n,p in model.named_parameters() if n in generator_names],1.,error_if_nonfinite=True)
        norm=torch.nn.utils.clip_grad_norm_([p for n,p in model.named_parameters() if n in scorer_names],1.,error_if_nonfinite=True)
        opt.step()
        step += 1
        if rank == 0 and (step == 1 or step % 10 == 0 or args.max_steps):
            with (args.out / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps({'step': step, 'loss': loss.item(), 'real_loss': real_loss.item(),
                                    'recovery_loss': rec_loss.item(), 'ec_loss': ec_loss.item(), 'real_ec_loss': real_ec_loss.item(), 'ec_rank_loss': rank_loss.item(), 'risk_loss': risk.item(),
                                    'replay_keep': keep.item(), 'certified_rank': certified_rank.item(), 'selected_safe_rank':selected_safe_rank.item(), 'selected_safe_fraction':selected_safe_fraction.item(), 'branch_loss':branch_loss.item(), 'branch_keep':branch_keep.item(), 'branch_expected':branch_expected.item(), 'quality_delta_loss':delta_loss.item(),'quality_delta_fraction':delta_fraction.item(),'generator_loss':g_loss.item(),'generator_retention':g_retention.item(),'generator_grad_norm':g_norm.item(), 'grad_norm': norm.item(), 'seconds': time.time()-start}) + '\n')
        if step in (128, 256) or (args.max_steps and step >= args.max_steps):
            if rank == 0:
                checkpoint = dict(planner.checkpoint)
                checkpoint['model'] = {k:v.detach().cpu() for k,v in model.state_dict().items()}
                checkpoint['step'] = int(checkpoint['step']) + step
                checkpoint['recipe'] = dict(checkpoint['recipe'], real_recovery_safety_scorer=run)
                checkpoint['uses_navhard_test_data_for_training'] = False
                tmp = args.out / 'checkpoint.tmp'
                torch.save(checkpoint, tmp)
                tmp.replace(args.out / 'checkpoint.pt')
                if not args.max_steps:
                    os.link(args.out / 'checkpoint.pt', args.out / f'checkpoint_{step:04d}.pt')
            dist.barrier()
        if args.max_steps and step >= args.max_steps:
            finished = True
            break
    dist.barrier()
    if not args.max_steps:
        metrics = evaluate()
        if rank == 0:
            with (args.out / 'dev_metrics.jsonl').open('a') as f:
                f.write(json.dumps({'step': step, 'epoch': epoch+1, **metrics}) + '\n')
    dist.barrier()
    if finished:
        break
if rank == 0:
    if not args.max_steps:
        checkpoint = dict(planner.checkpoint)
        checkpoint['model'] = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        checkpoint['step'] = int(checkpoint['step']) + step
        checkpoint['recipe'] = dict(checkpoint['recipe'], real_recovery_safety_scorer=run)
        checkpoint['uses_navhard_test_data_for_training'] = False
        tmp = args.out / 'checkpoint.tmp'
        torch.save(checkpoint, tmp)
        tmp.replace(args.out / 'checkpoint.pt')
    (args.out / 'status.json').write_text(json.dumps({'state': 'smoke_complete' if args.max_steps else 'complete',
                                                     'updates': step, 'training_on_evaluation': False}) + '\n')
dist.barrier()
dist.destroy_process_group()
