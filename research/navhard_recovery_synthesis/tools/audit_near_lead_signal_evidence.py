"""Inspect stop-line associations and observed status along a teacher rollout.

Missing connector status remains UNKNOWN. This is source-map/geometry evidence,
not correspondence to a rendered lamp head or a complete traffic-rule proof.
"""
import json
from pathlib import Path

import numpy as np
from joint_world import load_world_checkpoint
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_ego_state

ROOT=Path(__file__).resolve().parents[1]


def main():
    base=ROOT/'operations/navhard_baseline_selection_20261125';snapshot=base/'worldengine_near_lead_snapshot_20261125/results';teacher=base/'worldengine_near_lead_teacher_probe_20261125/results';s=json.loads((teacher/'summary.json').read_text());assert s['teacher_qualified'] and s['test_data_used'] is False
    w=load_world_checkpoint(snapshot/'takeover_world.pkl');states=json.loads((teacher/'teacher_world.json').read_text());parent=json.loads((snapshot/'worlds.json').read_text());mapname=parent['source_row']['map_name'];m=get_maps_api('/mnt/navsim/maps','nuplan-maps-v1.0',mapname)
    lines=[x['id'] for x in s['normalization_reference_scope']['checks']['ego_signal_free_corridor']['relevant_controls'] if x['layer']=='STOP_LINE' and x['signal_controlled']]
    connectors=m._get_vector_map_layer(SemanticMapLayer.LANE_CONNECTOR);results=[]
    for lineid in sorted(set(lines)):
        linked=[]
        for _,row in connectors.iterrows():
            fids=str(row.get('traffic_light_stop_line_fids','')).replace(' ','').split(',')
            if lineid in fids:linked.append(str(row['fid']))
        stop=m.get_map_object(lineid,SemanticMapLayer.STOP_LINE);assert stop is not None
        timeline=[]
        for frame in states:
            step=frame['step'];ego=state_array_to_ego_state(np.asarray(frame['ego_rear_axle_state']),TimePoint(frame['timestamp_us']),w.initial.car_footprint.vehicle_parameters);overlap=bool(ego.car_footprint.geometry.intersects(stop.polygon));status_map={str(token):status.name for status,items in w.traffic_controls[step].items() for token in items}
            timeline.append(dict(step=step,ego_footprint_intersects_stop_line=overlap,ego_polygon_distance_m=float(ego.car_footprint.geometry.distance(stop.polygon)),linked_connector_status={c:status_map.get(c,'UNOBSERVED') for c in linked}))
        results.append(dict(stop_line_id=lineid,linked_connector_ids=linked,timeline=timeline))
    out=dict(status='completed_signal_evidence_audit',test_data_used=False,scope='Map-declared stop-line connector associations and source status at teacher times; no observed-light-image binding, intersection movement semantics or total traffic rule certification.',selected_teacher_grid_index=s['selected_grid_index'],signal_lines=results)
    path=base/'worldengine_near_lead_teacher_probe_20261125/SIGNAL_EVIDENCE_AUDIT.json';assert not path.exists();path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(lines=len(results),linked_counts=[len(x['linked_connector_ids']) for x in results],ego_overlap_frames=[sum(t['ego_footprint_intersects_stop_line'] for t in x['timeline']) for x in results])))


if __name__=='__main__':main()
