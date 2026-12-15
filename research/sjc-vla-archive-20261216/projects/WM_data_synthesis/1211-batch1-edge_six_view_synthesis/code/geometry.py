"""Read source road geometry and build counterfactual actors in one world frame."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
import json
import pickle
import sqlite3

import numpy as np
from pyproj import Transformer
from scipy.spatial.transform import Rotation
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree


TASK = Path(__file__).resolve().parents[1]
DATA = Path('/mnt/data')
NAV = DATA / 'navsim'
UNZIP = DATA / 'nuplan-full/unzip'
EDGE = Path('/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining')
INDEX = EDGE / 'work/index'
PROTOCOL = Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation')
VIEWS = ('CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_L2', 'CAM_R2')
LABEL_DT = .1
LABEL_TIME = np.arange(65) * LABEL_DT
VIDEO_TIME = np.arange(57) / 8 - 7.0
# Pacifica rear-axle pose and vehicle extents from nuPlan's vehicle parameters.
EGO_FRONT, EGO_REAR, EGO_WIDTH = 4.049, 1.127, 2.297


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def read_db(path):
    return sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)


def rotation(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]]).as_matrix()


def heading(matrix):
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def angle_difference(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def rectangle(center, length, width, yaw):
    u = .5 * length * np.array([np.cos(yaw), np.sin(yaw)])
    v = .5 * width * np.array([-np.sin(yaw), np.cos(yaw)])
    return Polygon([center + u + v, center - u + v, center - u - v, center + u - v])


def ego_rectangle(x, y, yaw):
    point = np.array([x, y]) + (.5 * (EGO_FRONT - EGO_REAR)) * np.array([np.cos(yaw), np.sin(yaw)])
    return rectangle(point, EGO_FRONT + EGO_REAR, EGO_WIDTH, yaw)


def gpkg_geometry(raw):
    envelope = (0, 32, 48, 48, 64)[(raw[3] >> 1) & 7]
    return shapely.from_wkb(raw[8 + envelope:])


@dataclass
class Lane:
    key: str
    group: str
    polygon: Polygon
    center: LineString
    left_border: str
    right_border: str
    limit: float


class RoadMap:
    def __init__(self, location):
        path = next((NAV / 'maps' / location).glob('*/map.gpkg'))
        with read_db(path) as db:
            meta = dict(db.execute('SELECT key, value FROM meta'))
            self.projection = meta['projectedCoordSystem']
            projection = Transformer.from_crs('EPSG:4326', self.projection, always_xy=True)

            def projected(raw):
                return transform(projection.transform, gpkg_geometry(raw))

            centers = {str(fid): projected(raw) for fid, raw in db.execute(
                'SELECT lane_fid,geom FROM baseline_paths WHERE lane_fid IS NOT NULL')}
            self.lanes = {}
            groups = defaultdict(list)
            for row in db.execute('SELECT lane_fid,lane_group_fid,geom,left_boundary_fid,right_boundary_fid,speed_limit_mps FROM lanes_polygons'):
                fid, group, geo, left, right, limit = row
                key = str(fid)
                if key not in centers:
                    continue
                lane = Lane(key, str(group), projected(geo), centers[key], str(left), str(right), float(limit or 13.4))
                self.lanes[key] = lane
                groups[lane.group].append(lane)
            self.groups = dict(groups)
            self.lane_rows = list(self.lanes.values())
            self.lane_tree = STRtree([lane.polygon for lane in self.lane_rows])
            self.crosswalks = [projected(raw) for (raw,) in db.execute('SELECT geom FROM crosswalks WHERE is_marked=1')]
            self.crosswalk_tree = STRtree(self.crosswalks)
            self.connectors = [projected(raw) for (raw,) in db.execute('SELECT geom FROM gen_lane_connectors_scaled_width_polygons')]
            self.connectors_tree = STRtree(self.connectors)
            self.connector_lines = {str(fid): projected(raw) for fid,raw in db.execute('SELECT fid,geom FROM lane_connectors')}

    @staticmethod
    def direction(path, at):
        first = np.asarray(path.interpolate(max(at - .4, 0)).coords[0])
        last = np.asarray(path.interpolate(min(at + .4, path.length)).coords[0])
        u = last - first
        return u / max(np.linalg.norm(u), 1e-8)

    def lane_at(self, point, forward):
        keys = self.lane_tree.query(point.buffer(.5), predicate='intersects')
        candidates = []
        for key in keys:
            lane = self.lane_rows[key]
            if self.direction(lane.center, lane.center.project(point)) @ forward > .88:
                candidates.append(lane)
        return min(candidates, key=lambda lane: lane.center.distance(point), default=None)

    def drivable(self, area):
        lanes = [self.lane_rows[i].polygon for i in self.lane_tree.query(area, predicate='intersects')]
        connectors = [self.connectors[i] for i in self.connectors_tree.query(area, predicate='intersects')]
        return unary_union([shapely.make_valid(p) for p in lanes + connectors])


@lru_cache(maxsize=2)
def road_map(location):
    return RoadMap(location)


def session(log):
    return '_'.join(log.split('_')[:2])


def split_provenance():
    train = json.loads((INDEX / 'TRAIN.json').read_bytes())
    official = json.loads((PROTOCOL / 'resources/DATA.json').read_bytes())
    banned = defaultdict(set)
    for split, indices in official['indices'].items():
        if split.upper() == 'TRAIN':
            continue
        for index in indices:
            banned[split].add(session(official['rows'][index]['log_name']))
    for _, log, _ in json.loads((INDEX / 'TUNE.json').read_bytes()):
        banned['EDGE_TUNE'].add(session(log))
    hard = json.loads((PROTOCOL / 'resources/NAVHARD_CASES.json').read_bytes())
    for row in hard['cases']:
        for filename in row.get('images', []):
            log = Path(filename).parent.parent.name
            if len(log) > 20 and '_veh-' in log:
                banned['NAVHARD'].add(session(log))
    paths = sorted((DATA / 'NavSafe/full_test').glob('*/manifest.json'))
    if len(paths) != 280:
        raise ValueError('Unexpected NAVSAFE exclusion manifest count')
    for path in paths:
        banned['NAVSAFE'].add(session(json.loads(path.read_bytes())['log']))
    return train, banned


def source_paths():
    databases = {p.stem: p for p in (UNZIP / 'data/cache').glob('train*/*.db')}
    camera_dirs = {p.name: p for root in UNZIP.glob('nuplan-v1.1_train_camera_*')
                   for p in root.iterdir() if p.is_dir()}
    return databases, camera_dirs


@lru_cache(maxsize=8)
def load_log(log):
    with (NAV / f'trainval_navsim_logs/trainval/{log}.pkl').open('rb') as stream:
        return pickle.load(stream)


@dataclass
class Scene:
    log: str
    index: int

    @cached_property
    def frames(self):
        return load_log(self.log)

    @cached_property
    def origin(self):
        return self.frames[self.index]

    @cached_property
    def origin_xy(self):
        return np.asarray(self.origin['ego2global_translation'][:2])

    @cached_property
    def yaw(self):
        return heading(rotation(self.origin['ego2global_rotation']))

    @cached_property
    def basis(self):
        cosine, sine = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[cosine, -sine], [sine, cosine]])

    @cached_property
    def time_us(self):
        return int(self.origin['timestamp'])

    @cached_property
    def speed(self):
        return float(self.origin['ego_dynamic_state'][0])

    @cached_property
    def road(self):
        return road_map(self.origin['map_location'])

    def local_xy(self, points):
        return (np.asarray(points) - self.origin_xy) @ self.basis

    def world_xy(self, points):
        return np.asarray(points) @ self.basis.T + self.origin_xy

    def original(self, times):
        window = self.frames[self.index:self.index + 16]
        source_times = (np.array([f['timestamp'] for f in window]) - self.time_us) / 1e6
        xy = self.local_xy([f['ego2global_translation'][:2] for f in window])
        yaw = np.unwrap([angle_difference(heading(rotation(f['ego2global_rotation'])), self.yaw) for f in window])
        return np.stack([np.interp(times, source_times, col) for col in [xy[:, 0], xy[:, 1], yaw]], axis=-1)

    def background(self, times):
        """Interpolate actual same-track states conservatively between 2-Hz labels."""
        tracks = defaultdict(list)
        lookback = max(4, int(np.ceil(-2*np.min(times)))+2)
        for frame in self.frames[max(0, self.index-lookback):self.index+16]:
            time = (frame['timestamp'] - self.time_us) / 1e6
            ego = np.asarray(frame['ego2global_translation'][:2])
            yaw = heading(rotation(frame['ego2global_rotation']))
            c, s = np.cos(yaw), np.sin(yaw)
            xy_basis = np.array([[c, -s], [s, c]])
            boxes = frame['anns']['gt_boxes']
            for key, box, category in zip(frame['anns']['track_tokens'], boxes, frame['anns']['gt_names'], strict=True):
                world = box[:2] @ xy_basis.T + ego
                x, y = self.local_xy(world)
                if -25 < x < 85 and abs(y) < 32:
                    tracks[key].append((time, x, y, yaw + box[6] - self.yaw, box[3], box[4], category))
        output = {}
        for key, values in tracks.items():
            value = np.array([v[:6] for v in values]); t = value[:, 0]
            continuous = np.searchsorted(t, times).clip(1, max(len(t)-1, 1))
            keep = ((times >= t[0]-.25) & (times <= t[-1]+.25))
            if len(t) > 1:
                nearest = np.minimum(abs(times - t[continuous-1]), abs(times - t[continuous]))
                keep &= nearest <= .5
            if not keep.any():
                continue
            columns = [value[:, 1], value[:, 2], np.unwrap(value[:, 3]), value[:, 4], value[:, 5]]
            output[key] = (np.array([np.interp(times, t, col) for col in columns]).T,
                           keep, str(values[0][-1]))
        return output


def actor_pose(spec, times):
    if spec['motion'] == 'crossing':
        y = np.clip(spec['vy'] * (times - spec['center_time']), *spec['y_limits'])
        xs = np.full_like(times, spec['x'])
        yaw = np.full_like(times, np.copysign(np.pi / 2, spec['vy']))
        if 'approach_m' in spec:
            u = np.clip((times + 1.8) / 2.1, 0, 1)
            xs -= spec['approach_m'] * (1 - u*u*(3-2*u))
            initial_y = spec['y_limits'][0 if spec['vy'] > 0 else 1]
            turn_time = spec['center_time'] + initial_y/spec['vy']
            turn_start = max(.3, turn_time - .85)
            u = np.clip((times - turn_start) / max(.4, turn_time - turn_start), 0, 1)
            yaw *= u*u*(3-2*u)
    else:
        xs = np.full_like(times, spec['x']); y = np.full_like(times, spec['y'])
        yaw = np.full_like(times, spec['yaw'])
    return np.column_stack([xs, y, yaw])


def event_actors(scene, event):
    kind = event['kind']
    if kind == 'I-3':
        return [
            dict(id='car_1', motion='static', x=event['distance'], y=-.34, yaw=.27, size=[4.5, 1.85, 1.48], ref='car_1', category='vehicle'),
            dict(id='car_2', motion='static', x=event['distance']+5.5, y=.34, yaw=-.26, size=[4.75, 1.90, 1.68], ref='car_2', category='vehicle'),
        ]
    side = event['side']
    spec = dict(id='robot' if kind == 'R-3' else 'dog', motion='crossing', x=event['distance'],
                vy=-side*(1.5 if kind == 'R-3' else 2.45), center_time=event['center_time'],
                y_limits=event['limits'], size=[.76, .64, .62] if kind == 'R-3' else [1.05, .44, .73],
                ref='robot' if kind == 'R-3' else 'dog', category='pedestrian')
    if kind == 'R-4':
        spec['approach_m'] = 1.6
    return [spec]
