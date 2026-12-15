"""Frozen finite support geometry, prediction, and within-cell controls."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


SALT = "c4-static-mode-1"
BAND = .05
FLOOR = .20
TEMP = .25
NULL_KEYS = tuple(sha256(f"{SALT}|null|{i:02d}".encode()).hexdigest() for i in range(16))
NEAR_XY_METRES = (.10, .50, 1.0)


def digest_array(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def canonical_sites(points):
    """Exact coordinate duplicates share the least original bank ID."""
    _, reps, groups, counts = np.unique(points, axis=0, return_index=True, return_inverse=True, return_counts=True)
    representative = reps[groups]
    return np.sort(reps), representative, [np.flatnonzero(groups == g) for g in np.flatnonzero(counts > 1)]


def partition(ids):
    ranked = sorted(map(int, ids), key=lambda i: (sha256(f"{SALT}|{i}".encode()).digest(), i))
    return {half: np.sort(np.array(ranked[j::2], dtype=np.int64)) for j, half in enumerate(("A", "B"))}


def nearest_neighbors(points, original_ids, k):
    """Enumerate exact squared distances in bounded blocks, including cutoff ties."""
    n = len(points)
    if n <= k:
        raise ValueError("Need at least k+1 independent geometry sites")
    result = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        rows = np.arange(stop-start)
        distances = cdist(points[start:stop], points, "sqeuclidean")
        distances[rows, start+rows] = np.inf
        boundary = np.partition(distances, k-1, axis=1)[:, k-1]
        for i, row in enumerate(distances):
            shortlist = np.flatnonzero(row <= boundary[i])
            order = np.lexsort((original_ids[shortlist], row[shortlist]))[:k]
            result[start+i] = shortlist[order]
    return result


def endpoint_cells(poses):
    endpoints = poses[:, -1, :2]
    edges = np.quantile(endpoints, np.arange(1, 8) / 8., axis=0, method="linear")
    axes = [np.searchsorted(edges[:,i], endpoints[:,i], side="right") for i in range(2)]
    return (8 * axes[0] + axes[1]).astype(np.int8), edges


@dataclass
class Geometry:
    ids: np.ndarray
    points: np.ndarray
    poses: np.ndarray
    neighbors: np.ndarray

    def __post_init__(self):
        n=len(self.ids)
        if (self.points.shape!=(n,32) or self.poses.shape!=(n,8,3) or self.neighbors.ndim!=2
                or len(self.neighbors)!=n or not np.all(np.diff(self.ids)>0)
                or (self.neighbors<0).any() or (self.neighbors>=n).any()
                or (self.neighbors==np.arange(n)[:,None]).any()
                or (np.diff(np.sort(self.neighbors,axis=1),axis=1)==0).any()):
            raise ValueError("Malformed geometry and graph binding")
        left=np.repeat(np.arange(n),self.neighbors.shape[1])
        directed=csr_matrix((np.ones(len(left),dtype=np.uint8),(left,self.neighbors.ravel())),shape=(n,n))
        self.graph=directed.maximum(directed.T).tocsr()
        self.graph.sort_indices()
        self.full_count,self.full_labels=connected_components(self.graph,directed=False)
        self.cells,self.cell_edges=endpoint_cells(self.poses)
        self.cell_positions=[np.flatnonzero(self.cells==i) for i in range(64)]

    def active_labels(self, mask):
        positions = np.flatnonzero(mask)
        labels = np.full(len(mask), -1, dtype=np.int32)
        if not len(positions):
            return labels
        _, labels[positions] = connected_components(self.graph[positions][:,positions], directed=False)
        return labels


def high_masks(scores):
    v=np.asarray(scores,dtype=np.float64)
    if v.ndim!=1 or not np.isfinite(v).all() or v.min()<0 or v.max()>1:
        raise ValueError("Expected frozen single-scene returns in [0,1]")
    best=v.max()
    return v>=best-BAND, v>=best-FLOOR


def endpoint_counts(xy):
    if not len(xy):
        return [0] * len(NEAR_XY_METRES)
    tree = cKDTree(xy)
    return ((tree.count_neighbors(tree, NEAR_XY_METRES)-len(xy))//2).astype(int).tolist()


def physical_shift(geom, first, second):
    a,b=geom.poses[[first,second],:,:2]
    return {"phi_distance":float(np.linalg.norm(geom.points[first]-geom.points[second])),
            "xy_rms_m":float(np.sqrt(np.mean(np.sum((a-b)**2,axis=1)))),
            "endpoint_distance_m":float(np.linalg.norm(a[-1]-b[-1]))}


def representative(geom, high):
    points=geom.points[high]
    square=np.sum((points-points.mean(axis=0))**2,axis=1)
    return high[np.lexsort((geom.ids[high],square))[:3]]


def group_geometry(geom, first, second):
    a,b=first,second
    phi=np.sqrt(cdist(geom.points[a],geom.points[b],"sqeuclidean"))
    xy=geom.poses[:, :, :2]
    rms=cdist(xy[a].reshape(len(a),-1),xy[b].reshape(len(b),-1))/np.sqrt(8.)
    end=cdist(xy[a,-1],xy[b,-1])
    min_pair=np.unravel_index(int(np.argmin(phi)),phi.shape)
    selected=xy[np.r_[a,b],-1]
    return {"min_phi_distance":float(phi.min()),"median_phi_distance":float(np.median(phi)),
            "min_xy_rms_m":float(rms.min()),"median_xy_rms_m":float(np.median(rms)),
            "min_endpoint_distance_m":float(end.min()),"median_endpoint_distance_m":float(np.median(end)),
            "closest_phi_original_ids":[int(geom.ids[a[min_pair[0]]]),int(geom.ids[b[min_pair[1]]])],
            "endpoint_close_thresholds_m":list(NEAR_XY_METRES),"endpoint_close_unordered_pairs":endpoint_counts(selected),
            "cross_group_endpoint_close_pairs":[int(np.count_nonzero(end<=x)) for x in NEAR_XY_METRES]}


def weight_effect(geom, clusters, reps, scores):
    size = np.array([len(c) for c in clusters], dtype=np.float64)
    selected = np.concatenate(clusters)
    t = geom.points[selected]
    kernel = np.exp(-.5 * cdist(t,t,"sqeuclidean") / TEMP)
    ids = geom.ids[selected]
    membership = np.repeat(np.arange(2), size.astype(int))
    tie = np.array([geom.ids[c].min() for c in clusters])
    variants = {
        "original_unit": np.ones(len(ids)),
        "weight_80_20": np.repeat(size.sum()*np.array([.8,.2])/size, size.astype(int)),
        "weight_20_80": np.repeat(size.sum()*np.array([.2,.8])/size, size.astype(int)),
    }
    variants_out={}
    density_winner=[]
    count_winner=[]
    unique_winner=[]
    for name,weights in variants.items():
        mass=np.bincount(membership,weights=weights,minlength=2)
        count=int(np.lexsort((tie,-mass))[0])
        mode=kernel@weights
        at=int(np.lexsort((ids,-mode))[0])
        unique=int(np.lexsort((tie,-size))[0])
        count_id,mode_id,unit_id=int(reps[count][0]),int(selected[at]),int(reps[unique][0])
        variants_out[name]=dict(group_weights=mass.tolist(),count_group=count,count_id=int(geom.ids[count_id]),
                                kde_group=int(membership[at]),kde_id=int(geom.ids[mode_id]),kde_peak=float(mode[at]),
                                unique_group=unique,unique_id=int(geom.ids[unit_id]))
        density_winner.append(mode_id)
        count_winner.append(count_id)
        unique_winner.append(unit_id)
    if count_winner[1]==count_winner[2] or len(set(unique_winner))!=1:
        raise ArithmeticError("The repeated-weight controls failed their construction")
    return dict(variants=variants_out,total_weight=float(size.sum()),geometry_and_scores_retained=True,
                high_scores_sha256=digest_array(scores[selected]),kde_site_flipped=density_winner[1]!=density_winner[2],
                kde_group_flipped=variants_out["weight_80_20"]["kde_group"]!=variants_out["weight_20_80"]["kde_group"],
                flips_physical={k:physical_shift(geom,v[1],v[2]) for k,v in
                                (("ordinary_count",count_winner),("kernel_peak",density_winner),
                                 ("unique_station_count",unique_winner))})


def predict_one(evidence, discovery, scores):
    high, active=high_masks(scores)
    labels=evidence.active_labels(active)
    values=np.flatnonzero(high)
    groups=[]
    for c in np.unique(labels[values]):
        members=values[labels[values]==c]
        if len(members)>=3:
            full=np.unique(evidence.full_labels[members])
            if len(full)!=1:
                raise ArithmeticError("An induced component must lie within one full component")
            groups.append((int(c),int(full[0]),members))
    groups.sort(key=lambda group: (-len(group[2]), int(evidence.ids[group[2]].min())))
    matched=next(((a,b) for a,b in combinations(groups,2) if a[1]==b[1]),None)
    record={"threshold_components":int(len(np.unique(labels[active]))),
            "eligible_groups":len(groups),"eligible_group_sizes":[len(g[2]) for g in groups],
            "has_evidence_pair":matched is not None,"predictions":[]}
    if matched is None:
        return record
    clusters=[g[2] for g in matched]
    reps=[representative(evidence,g) for g in clusters]
    unavailable=np.zeros(len(discovery.ids),dtype=bool)
    physical=[]
    for (component,full,_), h, candidates in zip(matched,clusters,reps,strict=True):
        targets=[]
        for idx in candidates:
            distance=cdist(evidence.points[idx:idx+1],discovery.points,"sqeuclidean")[0]
            distance[unavailable]=np.inf
            j=np.lexsort((discovery.ids,distance))[0]
            if not np.isfinite(distance[j]):
                raise ValueError("Need six independent discovery target sites")
            unavailable[j]=True
            targets.append(dict(evidence_id=int(evidence.ids[idx]),discovery_id=int(discovery.ids[j]),
                                phi_distance=float(np.sqrt(distance[j])),score=float(scores[idx])))
            physical.append(int(discovery.ids[j]))
        record["predictions"].append(dict(evidence_component=component,full_component=full,
                                          component_size=int((labels==component).sum()),high_size=len(h),
                                          high_ids=evidence.ids[h].tolist(),representatives=targets))
    if len(set(physical))!=6 or np.intersect1d(evidence.ids,discovery.ids).size:
        raise ArithmeticError("An action is repeated across the sealed target identities")
    record["separation"]=group_geometry(evidence,*clusters)
    record["repeated_weights"]=weight_effect(evidence,clusters,reps,scores)
    return record


def discovery_positions(prediction, geom):
    if not prediction["has_evidence_pair"]:
        return None
    targets=np.array([[r["discovery_id"] for r in g["representatives"]]
                      for g in prediction["predictions"]],dtype=np.int64)
    if targets.shape!=(2,3) or len(np.unique(targets))!=6:
        raise ValueError("Expected six distinct sealed target action IDs")
    locations=np.searchsorted(geom.ids,targets)
    if (locations>=len(geom.ids)).any() or not np.array_equal(geom.ids[locations],targets):
        raise ValueError("An archived target is outside its disjoint discovery half")
    return locations


def evaluate_targets(discovery, scores, positions, detail=False):
    high, active=high_masks(scores)
    result=dict(both_high_support=False,separated=False,replicated=False)
    if positions is None:
        return result
    counts=high[positions].sum(axis=1)
    result["both_high_support"]=bool((counts>=2).all())
    if detail:
        result.update(support_counts=counts.tolist(),selected_scores=scores[positions].tolist(),half_best=float(scores.max()))
    if not result["both_high_support"]:
        return result
    active_labels=discovery.active_labels(active)
    options=[]
    for group in positions:
        own=group[high[group]]
        considered=[]
        for comp in np.unique(active_labels[own]):
            support=own[active_labels[own]==comp]
            if len(support)>=2:
                member=np.flatnonzero(active_labels==comp)
                full_id=int(discovery.full_labels[support[0]])
                support_ids=sorted(map(int,discovery.ids[support]))
                considered.append((int(discovery.ids[member].min()), int(comp), full_id, support_ids))
        options.append(sorted(considered))
    separated=[(a,b) for a,b in product(*options) if a[1]!=b[1]]
    result["separated"]=bool(separated)
    eligible=[(a,b) for a,b in separated if a[2]==b[2]]
    result["replicated"]=bool(eligible)
    if eligible and detail:
        chosen=eligible[0]
        result["replayed_component_ids"]=[x[0] for x in chosen]
        result["support_ids"]=[x[3] for x in chosen]
        result["common_full_component"]=chosen[0][2]
    return result


def null_order(discovery, direction, token, key):
    combined=sha256(f"{key}|{direction}|{token}".encode()).digest()
    rng=np.random.Generator(np.random.PCG64(int.from_bytes(combined[:16],"big")))
    order=np.arange(len(discovery.ids))
    for own in discovery.cell_positions:
        order[own]=rng.permutation(own)
    if not np.array_equal(discovery.cells,discovery.cells[order]) or len(np.unique(order))!=len(order):
        raise ArithmeticError("The permutation crossed an endpoint cell")
    return order


def score_histogram(discovery, scores):
    return [np.histogram(scores[group],np.linspace(0.,1.,11))[0].astype(int).tolist()
            for group in discovery.cell_positions]


def reveal_one(evidence_half, target_geom, token, prediction, scores):
    direction=evidence_half+"->"+("B" if evidence_half=="A" else "A")
    q= (scores[:,0]+scores[:,1])*np.float32(.5)
    positions=discovery_positions(prediction,target_geom)
    result={"evidence_pair":prediction["has_evidence_pair"],"actual":evaluate_targets(target_geom,q,positions,True),
            "v1_frozen_targets":evaluate_targets(target_geom,scores[:,0],positions,True),
            "v2_proxy_frozen_targets":evaluate_targets(target_geom,scores[:,1],positions,True)}
    null=[]
    histogram=score_histogram(target_geom,q)
    orders=[]
    for key in NULL_KEYS:
        order=null_order(target_geom,direction,token,key)
        shuffled=q[order]
        # A permutation whose indices stay in their own cells preserves both whole score tuples and exact marginals.
        null.append(evaluate_targets(target_geom,shuffled,positions))
        orders.append(digest_array(order.astype("<i4")))
    result.update(null=null,cell_q_histogram=histogram,null_order_sha256=orders)
    return result
