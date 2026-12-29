"""Collect all requested samples; optimize local PPO ratios and multi-solution FM.

Returns are the unchanged real V1 PDMS. No winner filtering, inferred rewards,
success-only updates, coordinate repair, or learned trajectory ranking.
"""
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from flow39 import hierarchical_advantages
from multiset39 import actor_objective, draw_requests, proposal
from policy39 import prefill, velocity, decode, native_anchor


@dataclass
class Tape:
    requests: torch.Tensor
    proposal: torch.Tensor
    old_logits: torch.Tensor
    states: torch.Tensor
    logp: torch.Tensor
    reference_means: torch.Tensor | None = None
    reference_logits: torch.Tensor | None = None


@torch.no_grad()
def collect(model, data, witnesses, covariance, generator, *, chunk=8, counter=None):
    context = prefill(model, data, counter)
    probabilities = proposal(context.logits.float().softmax(-1), witnesses[None])
    requests, proposed = draw_requests(probabilities, 16, generator)
    intents = requests.reshape(-1).repeat_interleave(2)
    value = torch.randn((32, 40, 2), device=context.logits.device, generator=generator)
    states, logs = [value], []
    for step in range(10):
        following, scores = [], []
        for first in range(0, 32, chunk):
            sl = slice(first, first + chunk)
            vector = velocity(model, context, value[sl], step / 10, intents[sl], counter)
            law = covariance.law(value[sl], vector, step / 10)
            sample, logp = law.sample(generator)
            following.append(sample)
            scores.append(logp)
        value = torch.cat(following)
        states.append(value)
        logs.append(torch.cat(scores))
    plans = decode(model, context, value)
    anchor = native_anchor(model, context, generator, counter)
    tape = Tape(requests.detach(), proposed.detach(), context.logits.detach(),
                torch.stack(states, dim=1).detach(), torch.stack(logs, dim=1).detach())
    return tape, plans, anchor


@torch.no_grad()
def reference(model, data, tape, covariance, *, chunk=8, counter=None):
    context = prefill(model, data, counter)
    intents = tape.requests.reshape(-1).repeat_interleave(2)
    values = []
    for step in range(10):
        means = []
        for first in range(0, 32, chunk):
            sl = slice(first, first + chunk)
            state = tape.states[sl, step]
            vector = velocity(model, context, state, step / 10, intents[sl], counter)
            means.append(covariance.law(state, vector, step / 10).loc)
        values.append(torch.cat(means))
    tape.reference_means = torch.stack(values, dim=1).detach()
    tape.reference_logits = context.logits.detach()


def replay(model, data, tape, rewards, covariance, teachers, *, chunk=8,
           clip=.2, reference_weight=.01, router_reference_weight=.01, retention_weight=.1, counter=None):
    """One shared VLM graph, checkpointed expert calls, one scene backward.

Time-local PPO ratios form the flow-generation MDP surrogate. Its state visits
and proposal correction are held at collection values; repeated PPO passes do
not claim exact current-policy importance sampling over complete paths.
"""
    context = prefill(model, data, counter)
    conditional, routing = hierarchical_advantages(rewards.reshape(1, 16, 2))
    route_objective, correction = actor_objective(
        context.logits, tape.old_logits, tape.requests, tape.proposal, routing, clip)
    weights = correction.reshape(-1).repeat_interleave(2)
    advantage = conditional.reshape(-1).detach()
    intents = tape.requests.reshape(-1).repeat_interleave(2)
    action_objective = context.logits.sum() * 0.
    reference_penalty = context.logits.sum() * 0.
    for step in range(10):
        for first in range(0, 32, chunk):
            sl = slice(first, first + chunk)
            state = tape.states[sl, step]
            chosen = intents[sl]

            # Bind the intent and time as immutable defaults. Checkpoint's
            # backward runs after this loop, when its loop variables changed.
            def vector_field(x, time=step / 10, request=chosen):
                return velocity(model, context, x, time, request, counter)

            vector = checkpoint(vector_field, state, use_reentrant=False)
            law = covariance.law(state, vector, step / 10)
            logp = law.log_prob(tape.states[sl, step + 1])
            ratio = (logp - tape.logp[sl, step]).exp()
            objective = torch.minimum(ratio * advantage[sl], ratio.clamp(1 - clip, 1 + clip) * advantage[sl])
            # Sum the ten decision terms; average the 32 conditional rollouts.
            action_objective = action_objective + (weights[sl] * objective).sum() / 32
            # Fixed-covariance conditional KL at the same collected states.
            reference_penalty = reference_penalty + (weights[sl] *
                law.reference_kl(tape.reference_means[sl, step])).sum() / (32 * 10)
    probabilities = context.logits.float().softmax(-1)
    logp = context.logits.float().log_softmax(-1)
    reference_logp = tape.reference_logits.float().log_softmax(-1)
    routing_kl = (probabilities * (logp - reference_logp)).sum(-1).mean()
    auxiliary = context.logits.sum() * 0.
    total_weight = sum(float(teacher[2]) for teacher in teachers)
    for action, intent, weight in teachers:
        if not weight:
            continue
        target = model._flow_matching_targets(action[None].float())

        def teacher_vector(x, time=target["timesteps"], request=intent[None]):
            return velocity(model, context, x, time, request, counter)

        prediction = checkpoint(teacher_vector, target["noisy_x"], use_reentrant=False)
        mse = (prediction.float() - (target["x"] - target["noise"])).square().mean()
        auxiliary = auxiliary + weight / max(total_weight, 1.) * mse
    loss = (-route_objective - action_objective + reference_weight * reference_penalty +
            router_reference_weight * routing_kl + retention_weight * auxiliary)
    stats = dict(router_objective=float(route_objective.detach()), action_objective=float(action_objective.detach()),
                 action_reference_kl=float(reference_penalty.detach()), router_reference_kl=float(routing_kl.detach()),
                 conditional_fm=float(auxiliary.detach()), loss=float(loss.detach()))
    return loss, stats
