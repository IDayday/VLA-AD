"""Extract speed and static controls from the maps already aligned by AlpaSim."""

import math
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from trajdata.dataset_specific.xodr.parser import parse_xodr
from trajdata.maps.vec_map_elements import MapElementType


_MPS_BY_UNIT = {"mph": 0.44704, "km/h": 1 / 3.6, "m/s": 1.0}
_STOP_SIGNS = {"TRAFFIC_SIGN_REGULATORY_R1_STOP", "206"}
_YIELD_SIGNS = {"TRAFFIC_SIGN_REGULATORY_R1_YIELD", "TRAFFIC_SIGN_GERMAN_TRAFFIC_PRIORITY_YIELD_TO_CROSS_TRAFFIC", "205"}


def speed_mps(value, unit):
    try:
        speed = float(value) * _MPS_BY_UNIT[unit]
    except (TypeError, ValueError, KeyError):
        return None
    # The benchmark maps include placeholder limits of 100–120 mph.
    return speed if math.isfinite(speed) and 0 < speed <= 40 else None


def unique_speed(elements):
    speeds = {speed_mps(e.get("max"), e.get("unit", "m/s")) for e in elements}
    return next(iter(speeds)) if len(speeds) == 1 else None


def lane_speed_limits(artifact, vector_map):
    with ZipFile(artifact.source) as archive:
        if artifact.map_source in {"clipgt", "map_data", "fastmap"}:
            lane_file = f"{artifact.map_source}/lane.parquet"
            if lane_file not in archive.namelist():
                return {}
            table = pq.read_table(pa.BufferReader(archive.read(lane_file)), columns=["key", "lane"])
            return {
                row["key"]["map_id"]: speed
                for row in table.to_pylist()
                if row["key"] and (speed := speed_mps((row["lane"] or {}).get("speed_limit"), "mph")) is not None
            }
        if artifact.map_source != "xodr":
            return {}
        xml = archive.read("map.xodr").decode("utf-8")

    parsed = parse_xodr(xml, resolution=0.5)
    # Trajdata assigns numeric ids in parsed-lane order during map export.
    if list(vector_map.elements[MapElementType.ROAD_LANE]) != [str(i) for i in range(len(parsed.lanes))]:
        raise ValueError(f"OpenDRIVE lane-id order does not match the aligned vector map: {artifact.scene_id}")
    roads = {road.get("id"): road for road in ET.fromstring(xml).findall("road")}
    limits = {}
    for index, lane in enumerate(parsed.lanes.values()):
        road = roads[lane.road_id]
        definitions = [element for element in road.findall("lanes/laneSection/*/lane")
                       if element.get("id") == str(lane.lane_id_xml)]
        lane_limits = [speed for element in definitions for speed in element.findall("speed")]
        elements = lane_limits or road.findall("type/speed")
        if (speed := unique_speed(elements)) is not None:
            limits[str(index)] = speed
    return limits


def static_controls(vector_map, road_lane_ids):
    lines = vector_map.elements.get(MapElementType.WAIT_LINE, {})
    signs = vector_map.elements.get(MapElementType.TRAFFIC_SIGN, {})
    linked = {}
    for lane in vector_map.lanes:
        if lane.id not in road_lane_ids:
            continue
        kinds = {str(signs[tag].sign_type).upper() for tag in (lane.traffic_sign_ids or ()) if tag in signs}
        for line_id in lane.wait_line_ids or ():
            if line_id not in lines:
                continue
            category = str(lines[line_id].wait_line_type).upper()
            if category == "STOP" and kinds & _STOP_SIGNS:
                linked.setdefault((line_id, 2), []).append(road_lane_ids[lane.id])
            elif category == "YIELD" and kinds & _YIELD_SIGNS:
                linked.setdefault((line_id, 3), []).append(road_lane_ids[lane.id])
    controls = []
    for (line_id, kind), lanes in sorted(linked.items()):
        points = lines[line_id].polyline.xyz
        if len(points) < 2 or not np.isfinite(points[[0, -1]]).all():
            continue
        delta = points[-1] - points[0]
        if np.linalg.norm(delta[:2]) < 1e-3:
            continue
        controls.append({
            "id": len(controls), "type": kind,
            "stop_line": points[[0, -1]].ravel().tolist(),
            "heading": float(np.arctan2(delta[1], delta[0])),
            "states": (), "controlled_lanes": tuple(sorted(set(lanes))),
            "junction_id": -1, "phase_idx": -1,
        })
    return controls
