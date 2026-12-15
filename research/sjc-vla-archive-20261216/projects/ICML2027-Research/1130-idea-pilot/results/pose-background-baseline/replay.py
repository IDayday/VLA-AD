"""One-bit CPU replay under exact shared sampled-pose background nodes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from audit import OUT, FIRST, CONFIRM, confirm_inputs, exact_key, first_inputs, native_replay, load_cases
from qwen_cohort import digest, read, write_local
from world_bit_transport import geometry, geometry_domain, model, policy as original_policy


LOCK = OUT / "replay-lock.json"
MENUS = {"12_mixed26": (FIRST, "mixed26"), "12_qwen5": (FIRST, "qwen5"),
         "8_confirm_qwen5": (CONFIRM, "qwen5")}
ORDERS = ("fixed", "safe_first")


def freeze():
    audit_path = OUT / "audit.json"
    require_frozen = read(audit_path)
    for source, hash_value in require_frozen["source_sha256"].items():
        if digest(Path(source)) != hash_value:
            raise ValueError("A public pose source has changed")
    binding = {"pose_audit_sha256": digest(audit_path), "foreground_source_sha256": digest(OUT.parents[1]/"src/world_bit_transport.py"),
               "geometry_source_sha256": digest(OUT.parents[1]/"src/motion_label_transport.py"),
               "orderings": list(ORDERS), "theta": "Original common foreground theta at the frozen wide-grid resolution",
               "background_models": ["one arbitrary bit per action", "OR of exact repeated post-step pose bits"],
               "oracle": "Common independent native exhaustive per-case event callback, supplies only failed bit or refusal",
               "route_guard": "Require frozen publicly excluded success for all menu actions. Native step reads no time-zero contact.",
               "prior_functions": "Exact geometry-domain constraints of the original teacher; identical fixed or safe-first decision criteria"}
    if LOCK.is_file() and read(LOCK) != binding:
        raise ValueError("The input and replay protocol changed after freeze")
    if not LOCK.is_file():
        write_local(LOCK, binding)
    return require_frozen


def domain_from_outcomes(states, eligible, outcomes, poses=None):
    _, raw_b0, raw_b1 = geometry_domain(states, eligible, outcomes)
    if poses is None:
        allowed = np.all(raw_b0 | raw_b1[:, None], axis=0)
        return allowed, raw_b0 & allowed, raw_b1[:, None] & allowed
    # Observed passes force every sampled pose of that action to zero, independent of theta.
    forced_free = set().union(*(p for p, can_fail in zip(poses, raw_b1, strict=True) if not can_fail))
    available = [p - forced_free for p in poses]
    # If all poses are free for an action, a surviving theta must explain its observed failures as foreground.
    theta = np.all(raw_b0[[not p for p in available]], axis=0)
    may0 = np.empty_like(raw_b0)
    for i, nodes in enumerate(poses):
        # To witness B[i]=0, force all nodes in P_i free too. Every remaining node can be occupied together.
        suppressed = [left <= nodes for left in available]
        may0[i] = theta & np.all(raw_b0[suppressed], axis=0)
    may1 = np.asarray([bool(p) for p in available])[:, None] & theta
    return theta, may0, may1


def one_bit_policy(states, eligible, query, order, poses):
    ordered = [(w,a) for a in range(len(eligible)) for w in range(2)]
    seen, queries, labels = {}, [], {}
    fallback = False
    while True:
        theta, b0, b1 = domain_from_outcomes(states, eligible, seen, poses)
        count = int(theta.sum())
        fallback |= count == 0
        waiting = []
        for w,a in ordered:
            if (w,a) in seen:
                labels[w,a] = seen[w,a]
            elif not eligible[a] or fallback:
                waiting.append(((w,a), -1., -1., False))
            else:
                can_fail = bool(b1[a].any() or np.any(b0[a] & (states[w,a] != geometry.SAFE)))
                can_pass = b0[a] & (states[w,a] != geometry.HIT)
                if bool(can_pass.any()) != can_fail:
                    labels[w,a] = can_fail
                elif not can_pass.any():
                    raise ValueError("A nonempty pose domain offered no feasible bit")
                else:
                    waiting.append(((w,a), float(np.count_nonzero(b0[a] & (states[w,a] == geometry.SAFE))/count),
                                    float(np.count_nonzero(can_pass)/count), not bool(b1[a].any())))
        if not waiting:
            return queries, labels
        chosen = waiting[0] if order == "fixed" or fallback else max(waiting, key=lambda item: item[1:])
        w, a = chosen[0]
        bit = query(w,a)
        if bit is not None and type(bit) is not bool:
            raise ValueError("Replay oracle must expose a single bit or refusal")
        seen[w,a] = bit
        queries.append((w,a))
        fallback |= bit is None


def replay_case(row, menu, base, canonical, audit_case, simulation_case):
    path = base / ("cases" if base == CONFIRM else f"cases/{menu}") / f"{row['id']}.json"
    if not path.is_file():
        return None
    blob = read(path)
    names = [str(a) for a in canonical["names"]]
    if blob['actions'] != names or blob['binding_sha256'] != digest(base/'binding.json') or not all(blob['route_success_excluded']):
        raise ValueError("Native reference and public pose proof disagree")
    # The only data made available to either policy are one Boolean at a time.
    ref = blob['strategies']['exhaustive']['events']
    bits = {(row['world'],row['action']): row['failed'] for row in ref}
    if len(bits) != len(ref) or len(bits) != 2*len(names):
        raise ValueError("Independent exhaustive results have missing or duplicate cells")
    eligible = np.array(blob['route_success_excluded'], dtype=bool)
    pose_data = [native_replay(simulation_case,u)[1:,:3] for u in canonical['controls']]
    poses = [{exact_key(p) for p in action} for action in pose_data]
    states = model(canonical['local_xy_yaw'],canonical['speed'])
    query = lambda w,a: bits[w,a]
    independent = {}
    output = {}
    for order in ORDERS:
        start = perf_counter()
        baseline = original_policy(states,eligible,query,shared=True,ordering=order)
        old_path = [(r['world'],r['action']) for r in baseline['events']]
        old_labels = {(r['world'],r['action']):r['failed'] for r in baseline['labels']}
        baseline_s = perf_counter()-start
        # In scenes where every action has a private pose node the analytic equivalence suffices.
        if not audit_case['actions_without_private_pose']:
            new_path, new_labels = old_path, old_labels
            solved_shared = False
            shared_s = None
        else:
            start = perf_counter()
            new_path,new_labels = one_bit_policy(states,eligible,query,order,poses)
            shared_s = perf_counter()-start
            solved_shared = True
        errors = {key: sum(predicted[q] != y for q,y in bits.items()) for key,predicted in [('independent',old_labels),('sampled_pose_share',new_labels)]}
        if any(errors.values()):
            raise ValueError(f"The predicted {order} labels disagree with independently observed outcomes for {row['id']}: {errors}")
        on_disk = 'shared_fixed' if base == CONFIRM and order == 'fixed' else 'shared_safe_first' if base == FIRST and order == 'safe_first' else None
        if on_disk:
            native_method = blob['strategies'][on_disk]
            if old_path != [(r['world'],r['action']) for r in native_method['events']]:
                raise ValueError("Baseline failed to match the native strategy query order")
        output[order] = {'independent_queries':len(old_path),'shared_queries':len(new_path),'delta_saved':len(old_path)-len(new_path),
                           'same_query_order':old_path == new_path,'independent_first_query_path':old_path,'shared_first_query_path':new_path,
                           'full_target_errors':errors,'independent_offline_s':baseline_s,'shared_offline_s':shared_s,
                           'shared_path_derived_by_equivalence':not solved_shared,'source_baseline_strategy_matched':on_disk}
    return {'id':row['id'],'native_case_receipt_sha256':digest(path),'actions_without_private_pose':audit_case['actions_without_private_pose'],
            'targets':len(bits),'order_comparison':output}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('freeze','run'))
    ap.add_argument('--follow',action='store_true')
    args = ap.parse_args()
    settings = freeze()
    if args.stage == 'freeze':
        print(digest(LOCK),flush=True)
        return
    b0, b1 = read(FIRST/'binding.json'), read(CONFIRM/'binding.json')
    cases = {c['id']:c for c in load_cases([r['id'] for r in b0['sample']+b1['sample']])}
    while True:
        all_ = {}
        for label,(root,menu) in MENUS.items():
            rows = b1['sample'] if root == CONFIRM else b0['sample']
            audit = {r['id']:r for r in settings['menus'][label]['rows']}
            bank = []
            for row in rows:
                tok = row['id']
                d = OUT/'rows'/label/f'{tok}.json'
                if d.is_file():
                    bank.append(read(d))
                    continue
                arrays = confirm_inputs(row) if root == CONFIRM else first_inputs(row,menu)
                v = replay_case(row,menu,root,arrays,audit[tok],cases[tok])
                if v is not None:
                    write_local(d,v)
                    bank.append(v)
            out = {}
            for mode in ORDERS:
                m = [r['order_comparison'][mode] for r in bank]
                out[mode] = {**{k:sum(x[k] for x in m) for k in ('independent_queries','shared_queries','delta_saved')},
                             'same_queries_and_order_cases':sum(x['same_query_order'] for x in m),
                             'cases_with_changed_count':sum(x['delta_saved'] != 0 for x in m),
                             'exact_target_agreement':all(not any(x['full_target_errors'].values()) for x in m)}
            all_[label] = {'ready':len(bank),'expected':len(rows),'targets':sum(r['targets'] for r in bank),
                          'missing':[r['id'] for r in rows if r['id'] not in {x['id'] for x in bank}], 'orders':out}
        table = {'status':'offline_native_bits_only','replay_lock_sha256':digest(LOCK),'menus':all_}
        write_local(OUT/'replay-summary.json',table)
        print({k:(v['ready'],v['expected'],v['orders']['fixed']['delta_saved'],v['orders']['safe_first']['delta_saved']) for k,v in all_.items()},flush=True)
        if not args.follow or all(v['ready']==v['expected'] for v in all_.values()):
            break
        sleep(12)


if __name__ == '__main__':
    main()
