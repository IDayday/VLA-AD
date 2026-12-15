"""One inference contract for independent snapshots, ensembles and zero-shot simulators."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from action_head import ActionHead, HeadConfig, utility_labels
from clean_head import CleanConfig, CleanHead
from residual_transport import ResidualTransport

ROOT = Path(__file__).resolve().parents[1]


def verified_path(path, expected):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Changed checkpoint: {path.name}')
    return path


class FrozenPolicy:
    def __init__(self, spec, device):
        self.spec = spec
        self.device = torch.device(device)
        self.kind = spec['kind']
        self.budget = spec['budget']
        self.prior = spec['prior']
        self.heads = []
        self.transports = []
        if not spec['members']:
            raise ValueError('Missing model snapshots')
        for member in spec['members']:
            path = verified_path(member['weights'], member['sha256'])
            state = torch.load(path, map_location='cpu', weights_only=False)
            if self.kind == 'clean':
                head = CleanHead(CleanConfig(**state['config']), spec['geometry_file'], self.device)
            else:
                head = ActionHead(HeadConfig(**state['config']), spec['cells'], spec['table'], self.device)
            head.load_state_dict(state['model'])
            head.eval()
            self.heads.append(head)
            if self.kind == 'transport':
                transport_file = verified_path(member['readout'], member['readout_sha256'])
                correction = torch.load(transport_file, map_location='cpu', weights_only=False)
                transport = ResidualTransport(head, spec['table'], self.device, correction['space'], correction['neighbors'])
                transport.gate.load_state_dict(correction['gate'])
                with torch.no_grad():
                    transport.log_range.copy_(correction['log_range'])
                    transport.log_bandwidth.copy_(correction['log_bandwidth'])
                transport.eval()
                self.transports.append(transport)
        self.commands = self.heads[0].poses if self.kind == 'clean' else self.heads[0].commands
        self.interval = .5 if self.kind == 'clean' else .1
        if self.kind == 'clean' and len(self.heads) > 1 and self.heads[0].cfg.readout == 'shortlist':
            # A shared probe set is required for a meaningful shortlist-only ensemble.
            raise ValueError('Specify single members for the restricted clean shortlist comparator')

    @torch.no_grad()
    def decide(self, prefix, aux):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if len(self.heads) == 1:
                if self.kind == 'clean':
                    ids, _, probes = self.heads[0].decide(prefix, aux, k=self.budget, prior=self.prior)
                elif self.kind == 'transport':
                    ids, probes = self.transports[0].decide(prefix, aux, k=self.budget, prior_weight=self.prior)
                else:
                    ids, probes = self.heads[0].decide(prefix, aux, k=self.budget, prior_weight=self.prior)
                return ids, probes
            if self.kind == 'clean':
                return self._clean_ensemble(prefix, aux)
            return self._public_ensemble(prefix, aux)

    def _clean_ensemble(self, prefix, aux):
        menu = torch.arange(len(self.commands), device=aux.device).expand(len(aux), -1)
        estimates = []
        probes = []
        for head in self.heads:
            value, prior, _, _, indices, _ = head.decode(prefix, aux, menu, self.budget)
            estimates.append(value.mean(-1) + self.prior * F.log_softmax(prior, dim=-1))
            if indices is not None:
                probes.append(indices)
        return torch.stack(estimates).mean(0).argmax(-1), torch.cat(probes, dim=1) if probes else None

    def _public_ensemble(self, prefix, aux):
        contexts = [h.scene(prefix, aux) for h in self.heads]
        coarse_priorities = [h.coarse_value(c, self.prior) for h, (_, _, c) in zip(self.heads, contexts)]
        priority = torch.stack(coarse_priorities).mean(0)
        head0 = self.heads[0]
        if head0.cfg.loss == 'imitation':
            ids = priority.argmax(-1)
            return ids, ids[:, None]
        anchors = head0.shortlist(priority, aux, self.budget)
        prior_logits = torch.stack([F.log_softmax(c[:, :, 0].float(), dim=-1) for _, _, c in contexts]).mean(0)
        if self.kind != 'transport':
            scores = []
            for head, (slots, scene, coarse) in zip(self.heads, contexts):
                values = head.fine_scores(slots, scene, aux, anchors).float().sigmoid()
                fine = utility_labels(values[:, :, :8]) if head.cfg.loss == 'factorized' else values[:, :, 8:]
                base = coarse[:, :, 1:].float().sigmoid().mean(-1).gather(1, anchors)
                scores.append(.75 * fine.mean(-1) + .25 * base)
            value = torch.stack(scores).mean(0) + self.prior * prior_logits.gather(1, anchors)
            return anchors.gather(1, value.argmax(-1, keepdim=True))[:, 0], anchors
        anchor_estimates = [t.anchor_values(slots, scene, aux, coarse, anchors)
                            for t, (slots, scene, coarse) in zip(self.transports, contexts)]
        all_ids = torch.arange(len(self.commands), device=aux.device).expand(len(aux), -1)
        pieces = []
        for target in all_ids.split(512, dim=1):
            vals = []
            for t, (_, scene, coarse), sampled in zip(self.transports, contexts, anchor_estimates):
                estimate = t.corrected(scene, aux, target, anchors, coarse[:, :, 1:].float().sigmoid(), sampled)
                vals.append(estimate.mean(-1))
            pieces.append(torch.stack(vals).mean(0))
        return (torch.cat(pieces, dim=1) + self.prior * prior_logits).argmax(-1), anchors
