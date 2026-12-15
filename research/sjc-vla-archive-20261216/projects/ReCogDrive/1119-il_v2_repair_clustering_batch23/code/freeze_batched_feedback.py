"""Prepare the optional microbatch kernel for scientific-equivalence gating."""
from pathlib import Path

CODE = Path(__file__).resolve().parent


def make(name, dest, mixed):
    t=(CODE/name).read_text()
    t=t.replace("    from common_noise import SceneSampler",
        "    from candidate_batch import CandidateSampler")
    first='            with torch.no_grad():\n                sampler = SceneSampler'
    start=t.index(first)
    end=t.index("            pending.append(",start)
    source="shifts" if mixed else "deltas"
    selected = "changed" if mixed else "list(range(1, k))"
    preserved = "" if mixed else """
                if endpoints is not None or args.mode != "formal":
                    cache.begin(True)
                    try:
                        base_ep, base_plan = sampler.sample(latent, noise=0)
                    finally:
                        cache.end()
                    error = float(np.max(np.abs(base_plan[0].cpu().numpy() - plans[0])))
                    assert error < 2e-4, (idx,error)
                    checked.append(error)
                    if endpoints is not None:
                        endpoints[0] = base_ep[0,2].cpu().numpy()
                    calls += 1
"""
    t=t[:start]+f'''            with torch.no_grad():
                sampler = CandidateSampler(model, latent, aux, case["token"])
                active = {selected}
{preserved}                for start in range(0,len(active),4):
                    slots = active[start:start+4]
                    edited = latent + mask * {source}[slots,None]
                    cache.begin(True)
                    try:
                        endpoint, plan = sampler.sample(edited, noise=0)
                    finally:
                        cache.end()
                    plans[slots] = plan.cpu().numpy()
                    if endpoints is not None:
                        endpoints[slots] = endpoint[:,2].cpu().numpy()
                    calls += len(slots)
'''+t[end:]
    t=t.replace("cache_isolated_per_host_task_rank=True, native_Base_comparisons",
                "candidate_microbatch=4, cache_isolated_per_host_task_rank=True, native_Base_comparisons")
    path=CODE/dest
    assert not path.exists()
    compile(t,str(path),"exec")
    path.write_text(t)


if __name__=="__main__":
    make("s0_feedback_v3.py","s0_feedback_candidate_batch_v1.py",False)
    make("mixed_feedback_v2.py","mixed_feedback_candidate_batch_v1.py",True)
