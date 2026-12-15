"""Compare submitted and simulated vehicle footprints to the v1 cache polygons."""
import lzma
import pickle
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import WORK, atomic, case_for, read, write
from nav_run import scoring_runtime


def diagnose(token):
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    case = case_for(token)
    evidence = read(WORK / "evidence" / token / "scene.json")
    with lzma.open(case["scoring"]["cache_v1"], "rb") as stream:
        cache = pickle.load(stream)
    drivable = cache.drivable_area_map
    indices = drivable.get_indices_of_map_type([SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                                               SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA])
    area = [drivable[drivable.tokens[i]] for i in indices]
    anchor = cache.ego_state.rear_axle
    c, s = np.cos(anchor.heading), np.sin(anchor.heading)
    rotation = np.array([[c, -s], [s, c]])
    origin = np.array([anchor.x, anchor.y])
    paths = np.asarray([evidence["reference_poses"], evidence["simulated_poses"]])
    states = np.zeros((*paths.shape[:2], StateIndex.size()))
    states[:, :, :2] = paths[:, :, :2] @ rotation.T + origin
    states[:, :, 2] = paths[:, :, 2] + anchor.heading
    corners = state_array_to_coords_array(states, cache.ego_state.car_footprint.vehicle_parameters)[:, :, :4]
    covered = drivable.points_in_polygons(corners)[indices].any(axis=0)
    local_corners = (corners - origin) @ rotation
    xy = local_corners.reshape(-1, 2)
    extent = np.ptp(xy, axis=0) + 4
    scale = min(570 / extent[0], 720 / extent[1])
    cx, cy = (xy.min(0) + xy.max(0)) / 2
    image = Image.new("RGB", (800, 670), "#f5f7f8")
    draw = ImageDraw.Draw(image)

    def pixel(positions):
        return [(float(400 - scale*(y-cy)), float(327 - scale*(x-cx))) for x, y in positions]

    for polygon in area:
        parts = [polygon] if polygon.geom_type == "Polygon" else polygon.geoms
        for part in parts:
            if part.geom_type == "Polygon":
                draw.polygon(pixel((np.asarray(part.exterior.coords) - origin) @ rotation),
                             fill="#e1eddf", outline="#a0b5a0")
    interval = evidence["interval_s"]
    diagnostics = {}
    for i, (name, color) in enumerate((("reference", "#1d62a8"), ("simulation", "#bf3434"))):
        draw.line(pixel(paths[i, :, :2]), fill=color, width=3)
        invalid = np.flatnonzero(~covered[i].all(axis=1))
        diagnostics[name] = {"offroad_times": (invalid * interval).tolist(),
                             "uncovered_corners": [np.flatnonzero(~covered[i, t]).tolist() for t in invalid]}
        if len(invalid):
            first = invalid[0]
            shape = pixel(local_corners[i, first][[0, 1, 2, 3, 0]])
            draw.line(shape, fill=color, width=2)
            for x, y in pixel(local_corners[i, first][~covered[i, first]]):
                draw.ellipse((x-4, y-4, x+4, y+4), fill=color)
        event = f"{invalid[0]*interval:.1f} s" if len(invalid) else "none"
        draw.rectangle((16, 12+i*23, 300, 34+i*23), fill="white")
        draw.text((22, 17+i*23), f"{name} first off-road: {event}", fill=color)
    draw.rectangle((16, 622, 785, 654), fill="white")
    draw.text((22, 632), f"Evaluator map polygons only | front up, left to the left | {scale:.1f} pixels per meter",
              fill="#243443")
    dst = WORK / "map-diagnostics" / token
    with atomic(dst / "map.png") as temp:
        image.save(temp, format="PNG")
    write(dst / "findings.json", diagnostics)
    return diagnostics


if __name__ == "__main__":
    scoring_runtime(1)
    for token in sys.argv[1:]:
        print(token, {key: (row["offroad_times"] or [None])[0] for key, row in diagnose(token).items()})
