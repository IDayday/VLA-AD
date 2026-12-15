"""Pack local continuous-expert replay without re-running the frozen VLM."""

import torch
import torch.nn.functional as F

from policies import restore_cache, sde_step, velocity


def pack_mask(records, width, device):
    """Keep the saved expert positions while shifting new tokens past padded KV."""
    masks = []
    for row in records:
        mask = row["mask"]
        prefix = row["prefix"]
        masks.append(F.pad(mask[..., :prefix], (0, width - prefix), value=float("-inf")))
    q = records[0]["pos"].shape[-1]
    k = width + q
    # Some PPU attention backends require an aligned mask stride.
    packed = torch.empty((len(records), 1, q, (k + 15) // 16 * 16),
                         dtype=records[0]["mask"].dtype, device=device)[..., :k]
    packed[..., :width] = torch.cat(masks)
    packed[..., width:] = torch.cat([r["mask"][..., r["prefix"]:] for r in records])
    return packed


def pack_cache_column(tensors, padding, *, pinned=False):
    if not pinned and not any(padding):
        return torch.cat(tensors)
    first = tensors[0]
    width = first.shape[-2] + padding[0]
    shape = (len(tensors), *first.shape[1:-2], width, first.shape[-1])
    if pinned:
        packed = torch.empty(shape, dtype=first.dtype, pin_memory=True)
    else:
        packed = first.new_empty(shape)
    for index, (tensor, pad) in enumerate(zip(tensors, padding, strict=True)):
        expected = (1, *first.shape[1:-2], width - pad, first.shape[-1])
        if tensor.shape != expected or tensor.dtype != first.dtype:
            raise ValueError("Replay cache tensors cannot be packed in one destination")
        row = packed[index:index + 1]
        row[..., :width - pad, :].copy_(tensor)
        if pad:
            row[..., width - pad:, :].zero_()
    return packed


def expert_batch_steps(expert, records, *, direct_pack=False, pinned=False):
    prefixes = [r["prefix"] for r in records]
    width = max(prefixes)
    first = records[0]
    times = first["times"]
    if any(r["times"] != times for r in records):
        raise ValueError("Expert replay used an incompatible diffusion schedule")
    padding = [width - prefix for prefix in prefixes]
    packed = []
    for pairs in zip(*(r["pairs"] for r in records), strict=True):
        columns = zip(*pairs, strict=True)
        if pinned:
            values = tuple(pack_cache_column(column, padding, pinned=True).cuda(non_blocking=True)
                           for column in columns)
        elif direct_pack:
            values = tuple(pack_cache_column(column, padding) for column in columns)
        else:
            values = tuple(torch.cat([
                F.pad(tensor, (0, 0, 0, pad))
                for tensor, pad in zip(column, padding, strict=True)
            ]) for column in columns)
        packed.append(values)
    cache = restore_cache(packed)
    positions = torch.cat([r["pos"] for r in records], dim=1).cuda()
    mask = pack_mask(records, width, positions.device)
    scores = []
    old_scores = []
    for i, t in enumerate(times[:-1]):
        x = torch.cat([r["rows"][i][0] for r in records]).cuda()
        next_actions = torch.cat([r["rows"][i][1] for r in records]).cuda()
        old = torch.cat([r["rows"][i][2] for r in records]).cuda().float()
        tr = x.new_full((len(records), 1, 1), t)
        predicted = velocity(expert, x, tr, cache, positions, mask, width)
        _, lp, _, _ = sde_step(predicted, t, times, x, 0.2, next_sample=next_actions)
        scores.append(lp.float())
        old_scores.append(old)
    return torch.stack(scores), torch.stack(old_scores), x[0].numel()


def expert_batch_logratio(expert, records, *, direct_pack=False, pinned=False):
    """Return one joint denoising likelihood ratio per saved driving decision."""
    new, old, dimensions = expert_batch_steps(expert, records, direct_pack=direct_pack, pinned=pinned)
    deltas = new - old
    return deltas.sum(0) * dimensions, deltas.detach().abs().amax(dim=0)
