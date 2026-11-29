"""Relate teacher footprint to nearby map connectors and cached route lanes."""
import json
from pathlib import Path

import numpy as np
from joint_snapshot_scoring import build_context
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_ego_state

ROOT=Path(__file__).resolve().parents[1]


def main():
    base=ROOT/'operations/navhard_baseline_selection_20261125';snapshot=base/'worldengine_near_lead_snapshot_20261125/results';teacher=base/'worldengine_near_lead_teacher_probe_20261125';evidence=json.loads((teacher/'SIGNAL_EVIDENCE_AUDIT.json').read_text());assert evidence['status']=='completed_signal_evidence_audit';world,scenario,_,cache=build_context(snapshot/'worlds.json',snapshot/'takeover_world.pkl');states=json.loads((teacher/'results/teacher_world.json').read_text());route=set(map(str,cache.route_lane_ids));out=[]
    for line in evidence['signal_lines']:
        stop=scenario.map_api.get_map_object(line['stop_line_id'],SemanticMapLayer.STOP_LINE);connectors={cid:scenario.map_api.get_map_object(cid,SemanticMapLayer.LANE_CONNECTOR) for cid in line['linked_connector_ids']};assert all(x is not None for x in connectors.values())
        intervals=[]
        for f in states:
            ego=state_array_to_ego_state(np.asarray(f['ego_rear_axle_state']),TimePoint(f['timestamp_us']),world.initial.car_footprint.vehicle_parameters);box=ego.car_footprint.geometry
            if not box.intersects(stop.polygon):continue
            controls={str(tok):status.name for status,tokens in world.traffic_controls[f['step']].items() for tok in tokens}
            matches=[]
            for cid,connector in connectors.items():
                if box.intersects(connector.polygon):matches.append(dict(connector_id=cid,in_cached_route=cid in route,source_status=controls.get(cid,'UNOBSERVED'),intersection_area_m2=float(box.intersection(connector.polygon).area)))
            intervals.append(dict(step=f['step'],matching_connector_polygons=matches))
        out.append(dict(stop_line_id=line['stop_line_id'],route_linked_ids=[i for i in line['linked_connector_ids'] if i in route],overlap_frames=intervals))
    result=dict(status='completed_route_geometry_audit',test_data_used=False,scope='Ego footprint/stop-line/connector polygon intersections, cached route and observed source status only. No lane-level physical truth, rendered-lamp association or safety certification.',records=out)
    path=teacher/'SIGNAL_ROUTE_GEOMETRY_AUDIT.json';assert not path.exists();path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(stop_lines=len(out),route_linked=[x['route_linked_ids'] for x in out],frames=[len(x['overlap_frames']) for x in out])))


if __name__=='__main__':main()
