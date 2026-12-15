"""Measure clearance of official v1 corner samples and the original conflict track."""
from functools import lru_cache
import lzma
import pickle

import numpy as np

from paths import case_for


@lru_cache(maxsize=2)
def load_geometry(token):
    import shapely
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
    with lzma.open(case_for(token)["scoring"]["cache_v1"], "rb") as f:
        cache = pickle.load(f)
    road = cache.drivable_area_map
    ids = road.get_indices_of_map_type([L.ROADBLOCK, L.INTERSECTION, L.DRIVABLE_AREA, L.CARPARK_AREA])
    union = shapely.union_all([road._geometries[i] for i in ids])
    return cache, union


def feedback(token, score, scorer, original_targets=None):
    import shapely
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_scorer as pdm
    cache, region = load_geometry(token)
    corners = scorer._ego_coords[1, :, :4]
    points = shapely.points(corners)
    distances = shapely.distance(points, region.boundary)
    margin = np.where(shapely.covers(region, points), distances, -distances)
    offroad = scorer._ego_areas[1, :, pdm.EgoAreaIndex.NON_DRIVABLE_AREA]
    offidx = np.flatnonzero(offroad)
    target = original_targets
    obs = cache.observation
    if target is None:
        target = []
        collision = score["simulated_events"]["at_fault_collision_s"]
        if collision is not None:
            i = round(collision/score["interval_s"])
            occupancy = obs[i]
            for idx in occupancy.query(scorer._ego_polygons[1, i], predicate="intersects"):
                track = occupancy.tokens[idx]
                if track in obs.collided_track_ids or obs.red_light_token in track:
                    continue
                kind = pdm.get_collision_type(scorer._states[1,i], scorer._ego_polygons[1,i],
                                              obs.unique_objects[track], occupancy[track])
                lateral = scorer._ego_areas[1,i,pdm.EgoAreaIndex.MULTIPLE_LANES] or offroad[i]
                if (kind in (pdm.CollisionType.ACTIVE_FRONT_COLLISION,pdm.CollisionType.STOPPED_TRACK_COLLISION)
                        or (lateral and kind == pdm.CollisionType.ACTIVE_LATERAL_COLLISION)):
                    target.append(track)
            assert target, (token, collision)
    tracks = []
    for track in target:
        gaps = [float(poly.distance(obs[i][track])) if track in obs[i].tokens else None
                for i, poly in enumerate(scorer._ego_polygons[1])]
        contacts = [i for i,g in enumerate(gaps) if g is not None and g<=0]
        tracks.append({"track": track, "type": obs.unique_objects[track].tracked_object_type.name,
                       "gaps_m":gaps, "contact_frames":len(contacts),
                       "min_gap_m":min(g for g in gaps if g is not None),
                       "first_contact_s":contacts[0]*score["interval_s"] if contacts else None})
    xy = np.asarray(score["simulated_poses"])[:,:2]
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    speed = np.hypot(scorer._states[1,:,3],scorer._states[1,:,4])
    accel = np.diff(speed)/score["interval_s"]
    start = next((i for i in range(len(accel)-2) if np.all(accel[i:i+3]<-0.2)), None)
    return {"arc_m":arc.tolist(),"speed_mps":speed.tolist(),"brake_onset_s":None if start is None else start*score["interval_s"],
            "corner_margins_m":margin.tolist(),"min_margin_m":float(margin.min()),
            "max_intrusion_m":max(0.,float(-margin.min())),"offroad_frames":len(offidx),
            "first_corner":None if not len(offidx) else ["FL","RL","RR","FR"][margin[offidx[0]].argmin()],
            "initial_conflicts":target, "track_clearance":tracks}
