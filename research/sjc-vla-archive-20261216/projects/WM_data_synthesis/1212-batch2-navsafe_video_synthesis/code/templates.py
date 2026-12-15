"""Build map-conditioned edits for each selected NAVSAFE event code."""

from functools import cached_property

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, MultiPoint, Point
from shapely.ops import transform
from shapely.strtree import STRtree

from geometry import LABEL_TIME, NAV, event_actors, gpkg_geometry, read_db, rectangle
from select_scenes import incident_events


VEHICLES = (('car_1', [4.2,1.8,1.5]), ('car_2',[4.9,1.9,1.7]), ('taxi',[4.6,1.8,1.5]))
OBJECTS = {'robot':('pedestrian',[.76,.64,.62]), 'dog':('pedestrian',[1.03,.44,.69]),
           'horse':('pedestrian',[2.20,.82,1.76]), 'pig':('pedestrian',[1.22,.52,.72]),
           'bike':('bicycle',[1.80,.65,1.68]), 'pedestrian':('pedestrian',[.62,.52,1.72]),
           'worker':('pedestrian',[.63,.56,1.74]), 'barrier':('barrier',[1.5,.58,.9]),
           'cone':('traffic_cone',[.44,.44,.75]), 'cargo':('generic_object',[1.8,.9,.31]),
           'no_u_turn':('generic_object',[.45,.65,2.34]), 'no_left_turn':('generic_object',[.45,.65,2.34]),
           'no_right_turn':('generic_object',[.45,.65,2.34])}
EVENT_REVISIONS = {'C-6': 2, 'C-9': 2, 'C-10': 3, 'V-11': 2, 'V-8': 3}


def static(key, asset, xy, yaw=0., size=None):
    category, dimensions = OBJECTS.get(asset, ('vehicle', size))
    return dict(id=key, ref=asset, category=category, size=dimensions, motion='static',
                x=float(xy[0]), y=float(xy[1]), yaw=float(yaw))


def moving(key, asset, times, xy, size=None, yaw=None, action=None):
    category, dimensions = OBJECTS.get(asset, ('vehicle', size))
    if yaw is None:
        derivative = np.gradient(xy, axis=0)
        yaw = np.arctan2(derivative[:,1], derivative[:,0])
    return dict(id=key, ref=asset, category=category, size=dimensions, motion='waypoints',
                waypoints=np.column_stack((times,xy,yaw)).tolist(),
                appearance_action=action or 'moving along the indicated road trajectory')


def on_line(line, distances):
    return np.asarray([line.interpolate(float(np.clip(s,0,line.length))).coords[0] for s in distances])


def on_recorded_route(host, stations, offsets):
    path, angles = [], []
    for station, offset in zip(stations, offsets, strict=True):
        pose, angle = host.at(min(station, host.arc[-1]), offset)
        path.append(pose+max(0.,station-host.arc[-1])*np.array([np.cos(angle),np.sin(angle)]))
        angles.append(angle)
    return np.asarray(path),np.asarray(angles)


def merge_from_adjacent(host, distance, sides):
    scene=host.scene
    center,yaw=host.at(distance)
    forward=np.array([np.cos(yaw),np.sin(yaw)])@scene.basis.T
    ego_lane=scene.road.lane_at(Point(scene.world_xy(center)),forward)
    if ego_lane is None:
        return None
    for sign in sides:
        neighbor,_=host.at(distance,sign*3.45)
        point=Point(scene.world_xy(neighbor))
        lane=scene.road.lane_at(point,forward)
        if lane is None or lane.key==ego_lane.key or lane.group!=ego_lane.group:
            continue
        longitudinal=lane.center.project(point)
        on_lane=scene.local_xy(np.asarray(lane.center.interpolate(longitudinal).coords[0]))
        offset=float((on_lane-center)@np.array([-np.sin(yaw),np.cos(yaw)]))
        if not 2.4<abs(offset)<4.8:
            continue
        t=np.arange(-7.,6.401,.2)
        arrival=host.conflict_time(distance)
        transition=np.clip((t-arrival+2.7)/2.7,0.,1.)
        lateral=offset*(1.-transition**2*(3.-2.*transition))
        speed=float(np.clip(.74*host.speed+1.4,2.6,6.4))
        stations=np.clip(distance+speed*(t-arrival),4.2,host.arc[-1]+12.)
        xy,angles=on_recorded_route(host,stations,lateral)
        angles+=np.arctan2(np.gradient(lateral,.2),speed)
        world=scene.world_xy(xy)
        mapped=scene.road.drivable(LineString(world).buffer(3.3)).buffer(.25)
        if not mapped.covers(MultiPoint(world)):
            continue
        return t,xy,angles
    return None


def approach_extension(road, line):
    start=np.asarray(line.coords[0])
    direction=road.direction(line,0.)
    for distance in (13.,10.,7.,4.):
        point=start-distance*direction
        section=LineString([point,start])
        if road.drivable(section.buffer(2.)).covers(section.buffer(.4)):
            return LineString([point,*line.coords]),distance
    return line,0.


def departure_edge(host, distance, preferred):
    scene=host.scene
    anchor=Point(scene.world_xy(host.at(distance)[0]))
    road=scene.road.drivable(anchor.buffer(8.))
    if not road.covers(anchor):
        return None
    shoulders=[]
    for side in (preferred,-preferred):
        inner=Point(scene.world_xy(host.at(distance,side*1.25)[0]))
        if not road.covers(inner):
            continue
        for offset in (2.50,3.10,3.70,4.30,4.90,5.50,6.10):
            outer=Point(scene.world_xy(host.at(distance,side*offset)[0]))
            if not road.covers(outer):
                shoulders.append((offset,side))
                break
    return min(shoulders,key=lambda option:option[0],default=None)


class Host:
    def __init__(self, scene):
        self.scene=scene
        self.poses=scene.original(LABEL_TIME)
        self.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.poses[:,:2],axis=0),axis=1))]
        self.forward=scene.basis[:,0]
        self.speed=scene.speed
        self.lane=scene.road.lane_at(Point(scene.origin_xy),self.forward)
        self.limit=self.lane.limit if self.lane else 13.4

    @cached_property
    def path(self):
        return LineString(self.scene.world_xy(self.poses[:,:2]))

    @cached_property
    def cross_traffic(self):
        return list(crossing_lanes(self))

    @cached_property
    def merging_lanes(self):
        return list(crossing_lanes(self,joining=True))

    @cached_property
    def turning_conflicts(self):
        return list(crossing_lanes(self,turning=True))

    @cached_property
    def stop_control_stations(self):
        road=self.scene.road
        if not hasattr(road,'event_stop_controls'):
            location=self.scene.origin['map_location']
            path=next((NAV/'maps'/location).glob('*/map.gpkg'))
            projection=Transformer.from_crs('EPSG:4326',road.projection,always_xy=True)
            with read_db(path) as db:
                # nuPlan StopLineType.STOP_SIGN and YIELD.
                polygons=[transform(projection.transform,gpkg_geometry(raw)) for raw, in db.execute(
                    'SELECT geom FROM stop_polygons WHERE stop_polygon_type_fid IN (1,4)')]
            road.event_stop_controls=STRtree(polygons)
        tree=road.event_stop_controls
        return [self.path.project(self.path.intersection(tree.geometries[index]).centroid)
                for index in tree.query(self.path,predicate='intersects')]

    def at(self, distance, offset=0.):
        xy=np.array([np.interp(distance,self.arc,axis) for axis in self.poses[:,:2].T])
        yaw=float(np.interp(distance,self.arc,np.unwrap(self.poses[:,2])))
        return xy+offset*np.array([-np.sin(yaw),np.cos(yaw)]),yaw

    def conflict_time(self, distance):
        return float(np.interp(distance-2.4,self.arc,LABEL_TIME))

    def opposing(self, distance):
        p=Point(self.scene.world_xy(self.at(distance)[0]))
        _,yaw=self.at(distance)
        heading=np.array([np.cos(yaw),np.sin(yaw)])@self.scene.basis.T
        options=[]
        for i in self.scene.road.lane_tree.query(p.buffer(9),predicate='intersects'):
            lane=self.scene.road.lane_rows[i]
            at=lane.center.project(p)
            separation=lane.center.distance(p)
            if 2.3<separation<8.3 and self.scene.road.direction(lane.center,at)@heading<-.83:
                options.append((separation,lane,at))
        return min(options,key=lambda option:option[0])[1:] if options else None

    def crossing_point(self):
        road=self.scene.road
        for i in road.crosswalk_tree.query(self.path,predicate='intersects'):
            hit=self.path.intersection(road.crosswalks[i])
            distance=self.path.project(hit.centroid)
            if 6.<distance<self.arc[-1]-2.:
                return float(distance)
        return None


def crossing_lanes(host, joining=False, *, turning=False):
    road=host.scene.road
    if not hasattr(road,'event_connector_tree'):
        road.event_connector_ids=tuple(road.connector_lines)
        road.event_connector_tree=STRtree([road.connector_lines[key] for key in road.event_connector_ids])
    # Connector baselines and ordinary lane baselines provide approach paths.
    indices=road.event_connector_tree.query(host.path.buffer(1.5),predicate='intersects')
    candidates=[('connector:'+road.event_connector_ids[i],road.connector_lines[road.event_connector_ids[i]]) for i in indices]
    if joining:
        indices=road.lane_tree.query(host.path.buffer(3.5),predicate='intersects')
        candidates.extend((f'lane:{road.lane_rows[i].key}',road.lane_rows[i].center) for i in indices)
    elif not turning:
        nearby=road.lane_tree.query(host.path.buffer(5.2),predicate='intersects')
        for i in nearby:
            lane=road.lane_rows[i]
            line=lane.center
            points=np.asarray(line.coords)
            for index in (0,-1):
                endpoint=Point(points[index])
                s=host.path.project(endpoint)
                if not 7.<s<host.arc[-1]-1. or not .8<host.path.distance(endpoint)<5.2:
                    continue
                direction=road.direction(line,0. if index==0 else line.length)
                if abs(direction@road.direction(host.path,s))>.67:
                    continue
                extra=points[index]+(-1 if index==0 else 1)*direction*10.
                segment=LineString([extra,points[index]])
                section=segment.intersection(host.path.buffer(1.2))
                if section.is_empty or not road.drivable(segment.buffer(2.)).covers(section.buffer(.55)):
                    continue
                extended=np.vstack([extra,points]) if index==0 else np.vstack([points,extra])
                candidates.append((f'approach:{lane.key}',LineString(extended)))
    for key,line in candidates:
        hit=host.path.intersection(line.buffer(.8))
        if hit.is_empty:
            continue
        s=host.path.project(hit.centroid)
        at=line.project(host.path.interpolate(s))
        if not max(7.,host.speed**2/7+4)<s<min(37.,host.arc[-1]-1.) or min(at,line.length-at)<2.:
            continue
        tangent=road.direction(host.path,s)
        direction=road.direction(line,at)
        dot=float(tangent@direction)
        earlier=line.interpolate(max(0.,at-10.))
        if joining:
            if dot<.77 or host.path.distance(earlier)<2.35:
                continue
        elif turning:
            if not .70<abs(dot)<.89:
                continue
        elif abs(dot)>.70:
            continue
        yield key,line,at,float(s)


def host_matches(row, category):
    tags=row['tags']
    speed=row['speed']
    progress=row['progress_m']
    slow_approach=category in {'V-1','V-2','C-2','C-7','C-8'}
    if not (.15 if slow_approach else 1.1)<speed<16.0 or progress<(10.5 if category=='C-2' else 12.):
        return False
    if category in {'C-2','C-5','V-2','V-8','V-1'}:
        cues={
            'C-2': ('intersection','protected_cross','crossed_by_vehicle'),
            'C-5': ('intersection','starting_left_turn','starting_right_turn'),
            'V-2': ('unprotected','all_way_stop','starting_left_turn','starting_right_turn','intersection','stop_sign'),
            'V-8': ('u_turn','starting_left_turn','starting_right_turn','unprotected_cross','intersection'),
            'V-1': ('stopline','traffic_light','stop_sign'),
        }
        tagged=any(x in tag for x in cues[category] for tag in tags)
        if category=='V-1':
            return tagged or row['signal_states']>0
        if category=='V-8':
            return tagged or row['command'] in (0,2)
        # Raw nuPlan windows often have no nearby manual label. The C-2 event
        # constructor still requires an actual cross-traffic approach.
        return tagged or (category in {'C-2','C-5','V-2'} and 2.8<speed<9.5 and 16.<progress<62.)
    if category in {'I-3','R-1','R-3','R-4','C-8','I-2','C-6','C-9'}:
        return speed<9.5 and progress<65
    return True


def incident_pair(host, distance, side, car, size, alternative):
    second, second_size = next(entry for entry in VEHICLES if entry[0] != car)
    lateral = (1.45, 1.65, 1.25)[alternative % 3]
    stagger = (2.7, 1.9, 3.6)[alternative % 3]
    front, heading = host.at(distance, side * lateral)
    back, other_heading = host.at(distance + stagger, -side * lateral)
    actors = [
        static('near_vehicle', car, front, heading - side * .23, size),
        static('far_vehicle', second, back, other_heading + side * .32, second_size),
    ]
    scene = host.scene
    boxes = [rectangle(scene.world_xy((actor['x'], actor['y'])), *actor['size'][:2],
                       scene.yaw + actor['yaw']) for actor in actors]
    if not .12 < boxes[0].distance(boxes[1]) < 1.5:
        return None
    mapped = scene.road.drivable(boxes[0].union(boxes[1]).buffer(2.)).buffer(.2)
    if not all(mapped.covers(box) for box in boxes):
        return None
    for actor in actors:
        actor['appearance_action'] = 'stopped at an angle alongside a second stationary vehicle blocking the road'
    return actors


def make_event(host, row, code, rng, *, alternative=0):
    if code in {'V-7','C-3','V-6','V-9','I-1','C-1','V-5','V-3'}:
        from extension_events import construct
        return construct(host,row,code,rng,alternative)
    scene=host.scene
    side=rng.choice((-1,1))
    distance=max(10.,host.speed**2/6.7+5.5,float(rng.uniform(11,17)))
    if alternative:
        side = (-1, 1)[alternative % 2]
        lower = max(9., host.speed**2 / 6.7 + 6.)
        upper = min(host.arc[-1] - 3.1, max(19., host.speed * 3.9), 32.)
        if upper > lower:
            fraction = (.75, .32, .98, .53, .12, .87)[(alternative - 1) % 6]
            distance = lower + fraction * (upper - lower)
    if code not in {'C-2','V-8'} and (host.arc[-1]<distance+3. or host.conflict_time(distance)>4.8):
        return None
    car, car_size=VEHICLES[int(rng.integers(len(VEHICLES)))]; t=np.arange(-7,6.51,.2)
    structure=dict(kind=code,distance=distance,speed_limit=host.limit,choice='brake',
                   road_feature='urban_lane',clear_after_s=5.0)
    if code in EVENT_REVISIONS:
        structure['template_revision']=EVENT_REVISIONS[code]
    if code=='I-3':
        if host.lane is None or row['nearby'].get('vehicle',0)>12:
            return None
        options=list(incident_events(scene,host.lane))
        if options:
            event=options[int(rng.integers(len(options)))]
            structure.update(event,choice='bypass',road_feature='same_direction_adjacent_lane',
                             speed_limit=host.limit)
            actors=event_actors(scene,event)
        else:
            curve=np.ptp(host.poses[:32,2])
            if (host.speed<8.7 and curve<.38 and row['nearby'].get('vehicle',0)<=7
                    and rng.random()<.42):
                center,yaw=host.at(distance,side*.43)
                structure.update(road_feature='disabled_vehicle_obstructs_lane',clear_after_s=6.6)
                return structure,[dict(static('disabled_vehicle',car,center,yaw+side*.48,car_size),
                                       appearance_action='stopped diagonally across the lane after breaking down')]
            center,yaw=host.at(distance)
            world=Point(scene.world_xy(center))
            adjacent=[]
            for lane in scene.road.groups[host.lane.group]:
                if lane.key==host.lane.key:
                    continue
                shared={lane.left_border,lane.right_border}&{host.lane.left_border,host.lane.right_border}
                offset=lane.center.distance(world)
                along=lane.center.project(world)
                if shared-{'None'} and 2.5<offset<4.9 and scene.road.direction(lane.center,along)@host.forward>.88:
                    adjacent.append(lane.key)
            farther=distance+float(rng.uniform(5.3,7.1))
            single_lane_pause=(not adjacent and host.speed<7.5 and curve<.25
                               and len(scene.road.groups[host.lane.group])<=2)
            if (not adjacent and not single_lane_pause) or farther>=host.arc[-1]-1. or curve>.4:
                return None
            near,near_yaw=host.at(distance,side*float(rng.uniform(.68,1.02)))
            far,far_yaw=host.at(farther,-side*float(rng.uniform(.63,1.01)))
            actors=[static('car_1','car_1',near,near_yaw+side*.32,[4.2,1.8,1.5]),
                    static('car_2','car_2',far,far_yaw-side*.28,[4.9,1.9,1.7])]
            feature='blocked_lane_waiting' if single_lane_pause else 'blocked_lane_adjacent_route'
            structure.update(road_feature=feature,adjacent_lanes=adjacent,clear_after_s=6.6)
        if len(actors)!=2:
            return None
        for actor,i in zip(actors,rng.choice(len(VEHICLES),size=2,replace=False),strict=True):
            actor['ref'],actor['size']=VEHICLES[i]
        if structure['choice']=='bypass':
            actors[0]['y']-=.31
            actors[1]['y']+=.44
        elif rng.random()<.35:
            # Grounded debris lies offset from the disabled vehicle. This is
            # still a general incident and has a different occlusion pattern.
            xy,yaw=host.at(distance-3.4,-side*1.04)
            actors[1]=static('debris','cargo',xy,yaw-side*.32)
            structure.update(road_feature='disabled_vehicle_and_debris',distance=distance-3.4)
        return structure, actors
    if code in {'C-2','V-2','C-5','V-10','C-4'}:
        if (code=='C-4' and alternative and host.lane is not None and
                host.arc[-1] > distance+5. and abs(host.at(distance)[1]) < .48):
            # Place a distinct pair across the driving corridor. Test real
            # footprints before the expensive replay and projection checks.
            pair = incident_pair(host, distance, side, car, car_size, alternative)
            if pair is not None:
                structure.update(road_feature='staggered_two_vehicle_obstruction',clear_after_s=6.6)
                return structure, pair
        if (code=='C-4' and host.lane is not None and host.speed<9.5 and
                0<row['nearby'].get('vehicle',0)<=7 and rng.random()<.6):
            watch=np.arange(0.,3.01,.5)
            for track,(poses,valid,kind) in scene.background(watch).items():
                if kind!='vehicle' or not valid.all():
                    continue
                point=poses[0,:2]
                if not 14.<point[0]<34. or abs(point[1])>4.2 or abs(np.cos(poses[0,2]))<.83:
                    continue
                if np.linalg.norm(poses[-1,:2]-point)>1.5:
                    continue
                world=Point(scene.world_xy(point))
                station=host.path.project(world)
                if not distance+2.5<station<host.arc[-1]-1.8 or host.path.distance(world)>4.2:
                    continue
                parked_at=station-5.5
                parking,heading=host.at(parked_at,-side*.66)
                yaw=heading+side*.29
                shape=rectangle(scene.world_xy(parking),*car_size[:2],yaw+scene.yaw)
                if not scene.road.drivable(shape.buffer(2.)).buffer(.22).covers(shape):
                    continue
                actor=static('incident_vehicle',car,parking,yaw,car_size)
                actor['appearance_action']='stopped diagonally beside the recorded vehicle ahead as a two-vehicle obstruction'
                structure.update(distance=parked_at,road_feature='obstruction_with_recorded_vehicle',
                                 recorded_incident_track=str(track),clear_after_s=6.6)
                return structure,[actor]
        if (code=='C-4' and host.lane is not None and host.speed<10.0 and
                host.arc[-1]>distance+6.5 and row['nearby'].get('vehicle',0)<=6 and
                np.ptp(np.unwrap(host.poses[:,2]))<.36 and rng.random()<.55):
            arrival=host.conflict_time(distance)
            incident,angle=host.at(distance+5.7,side*.84)
            other,other_size=next(vehicle for vehicle in VEHICLES if vehicle[0]!=car)
            incident_yaw=angle+side*.28
            lead_station=np.clip(distance+2.7*(t-arrival),6.8,distance-.5)
            lead_path,lead_yaw=on_recorded_route(host,lead_station,np.full_like(t,-side*.65))
            world=scene.world_xy(np.vstack((lead_path,incident)))
            local_road=scene.road.drivable(LineString(world).buffer(5.)).buffer(.22)
            footprint=rectangle(world[-1],*other_size[:2],incident_yaw+scene.yaw)
            if local_road.covers(footprint):
                waiting=static('incident_vehicle',other,incident,incident_yaw,other_size)
                waiting['appearance_action']='stopped obliquely in the lane, obstructing the approaching vehicle'
                structure.update(road_feature='two_vehicle_chain_obstruction',clear_after_s=6.6)
                return structure,[moving('braking_lead',car,t,lead_path,car_size,lead_yaw,
                                         action='braking in front of the ego lane as it approaches the stopped vehicle'),waiting]
        options=host.merging_lanes if code=='V-10' else host.cross_traffic
        if code=='C-5' and np.ptp(np.unwrap(host.poses[:,2]))<.25:
            options=[route for route in options if route[0].startswith('connector:')]
        diagonal_intersection=code=='C-5' and not options
        if diagonal_intersection:
            options=host.turning_conflicts
        if not options:
            if (code=='V-10' and host.speed<10. and
                    not any('intersection' in tag for tag in row['tags'])):
                adjacent=merge_from_adjacent(host,distance,(side,-side))
                if adjacent is not None:
                    motion_t,xy,angles=adjacent
                    structure.update(road_feature='unsafe_merge_from_adjacent_lane',clear_after_s=6.6)
                    return structure,[moving('merging_vehicle',car,motion_t,xy,car_size,angles,
                                             action='merging from the neighboring same-direction lane into the ego lane')]
            parking_context=any('pickup_dropoff' in tag or 'carpark' in tag for tag in row['tags'])
            if code=='C-4' and host.lane is not None and host.arc[-1]>distance+8.5:
                adjacent=[]
                for sign in (side,-side):
                    point,angle=host.at(distance,sign*3.45)
                    direction=np.array([np.cos(angle),np.sin(angle)])@scene.basis.T
                    lane=scene.road.lane_at(Point(scene.world_xy(point)),direction)
                    if lane is not None and lane.key!=host.lane.key:
                        adjacent.append(sign)
                if adjacent:
                    sign=adjacent[0]
                    arrival=host.conflict_time(distance)
                    blend=np.clip((t-arrival+3.)/3.,0.,1.)
                    offset=sign*3.45*(1.-blend**2*(3.-2.*blend))
                    stations=np.clip(distance+2.2*(t-arrival),7.8,distance+.7)
                    xy,yaw=on_recorded_route(host,stations,offset)
                    yaw+=np.arctan2(np.gradient(offset,.2),2.2)
                    obstruction,angle=host.at(distance+7.4,-.18)
                    other,other_size=next(vehicle for vehicle in VEHICLES if vehicle[0]!=car)
                    structure.update(road_feature='lane_blockage_with_converging_vehicle',clear_after_s=6.6)
                    return structure,[moving('converging_vehicle',car,t,xy,car_size,yaw),
                                      static('incident_vehicle',other,obstruction,angle+.19,other_size)]
            if (code=='C-4' and host.lane is not None and row['nearby'].get('vehicle',0)<=5 and
                    np.ptp(np.unwrap(host.poses[:,2]))<.40):
                first,heading0=host.at(distance-2.5,-side*.72)
                second,heading1=host.at(distance+2.5,side*.71)
                other,other_size=next(vehicle for vehicle in VEHICLES if vehicle[0]!=car)
                a=static('incident_car_near',car,first,heading0+side*.24,car_size)
                b=static('incident_car_far',other,second,heading1-side*.35,other_size)
                footprints=[rectangle(scene.world_xy((actor['x'],actor['y'])),*actor['size'][:2],
                                      actor['yaw']+scene.yaw) for actor in (a,b)]
                shoulder=scene.road.drivable(LineString(scene.world_xy((first,second))).buffer(6.)).buffer(.25)
                if .13<footprints[0].distance(footprints[1])<1.2 and all(shoulder.covers(item) for item in footprints):
                    for actor in (a,b):
                        actor['appearance_action']='stopped at an angle as part of a two-vehicle obstruction'
                    structure.update(road_feature='two_vehicle_aftermath',clear_after_s=6.6)
                    return structure,[a,b]
            if (code=='C-2' and parking_context and host.lane is not None and host.speed<=8.
                    and distance<host.arc[-1]-2.):
                edge=departure_edge(host,distance,int(side))
                if edge is not None:
                    offset,entry_side=edge
                    crossing=host.conflict_time(distance)-.4
                    speed=float(rng.uniform(2.7,4.0))
                    extent=np.clip(speed*(crossing-t),-3.2,offset+1.3)
                    center,heading=host.at(distance)
                    xy=center+np.outer(entry_side*extent,[-np.sin(heading),np.cos(heading)])
                    yaw=np.full_like(t,heading-entry_side*np.pi/2)
                    structure.update(road_feature='curbside_perpendicular_cross_traffic',clear_after_s=6.3)
                    return structure,[moving('cross_traffic',car,t,xy,car_size,yaw,
                                             action='pulling out perpendicular to the roadway across the ego lane')]
            if (code!='V-10' or host.lane is None or host.speed>9. or
                    not parking_context):
                return None
            street, _=host.at(distance,-1.25)
            edge, _=host.at(distance,-3.45)
            inside=Point(scene.world_xy(street))
            outside=Point(scene.world_xy(edge))
            mapped=scene.road.drivable(inside.buffer(8.))
            if not mapped.covers(inside) or mapped.covers(outside):
                return None
            entry=host.conflict_time(distance)
            blend=np.clip((t-entry+3.)/3.,0.,1.)
            offsets=-3.4+3.15*blend**2*(3.-2.*blend)
            stations=np.clip(distance+2.2*(t-entry),7.8,host.arc[-1]+12.)
            xy,yaw=on_recorded_route(host,stations,offsets)
            yaw+=np.arctan2(np.gradient(offsets,.2),2.2)
            structure.update(road_feature='pullout_from_curb_into_ego_lane',clear_after_s=6.6)
            return structure,[moving('merging_vehicle',car,t,xy,car_size,yaw,
                                      action='pulling suddenly out of the curbside area into the travel lane')]
        if alternative:
            options=sorted(options,key=lambda option:abs(option[3]-distance))
            lane_id,line,at,s=options[(alternative-1)%len(options)]
        else:
            lane_id,line,at,s=options[int(rng.integers(len(options)))]
        if code=='C-2' and host.conflict_time(s)>4.8:
            return None
        if code=='V-2':
            mapped_control=any(0.<=s-stop<19. for stop in host.stop_control_stations)
            if not mapped_control and any('protected_cross' in tag and 'unprotected' not in tag for tag in row['tags']):
                return None
            actual_yield_point=any('unprotected' in tag or 'all_way_stop' in tag or 'stop_sign' in tag for tag in row['tags'])
            unsignalized_crossing=row['signal_states']==0 and any('intersection' in tag for tag in row['tags'])
            recorded_turn=(np.ptp(np.unwrap(host.poses[:,2]))>=.31 and
                           any('turn' in tag or 'intersection' in tag for tag in row['tags']))
            if not (mapped_control or actual_yield_point or unsignalized_crossing or recorded_turn):
                return None
            structure['yield_subtype']=('mapped_stop_or_yield' if mapped_control else
                                        'source_yield_approach' if actual_yield_point else 'conflicting_driver_enters_first')
        if code=='V-10' and any('on_intersection'==tag for tag in row['tags']):
            return None
        time=host.conflict_time(s)+({'C-2':0.,'V-2':-.45,'C-5':.15,'V-10':-.35,'C-4':0.}[code])
        speed={'C-2':5.3,'V-2':4.2,'C-5':2.9,'V-10':6.5,'C-4':3.6}[code]
        if code in {'C-2','V-2','V-10'}:
            timing_range=.65 if code=='C-2' else .28
            time+=float(rng.uniform(-timing_range,timing_range))
            speed*=float(rng.uniform(.82,1.17))
        if alternative and code in {'C-4','C-5','V-2','V-10','C-2'}:
            time += (-.4,.3,0.)[alternative%3]
            speed *= (.78,1.12,.92)[alternative%3]
        if code=='C-2' and at<speed*(time+1.15):
            line,extension=approach_extension(scene.road,line)
            at+=extension
        stations=at+speed*(t-time)
        yaw=np.unwrap([np.arctan2(*(scene.road.direction(line,float(np.clip(d,0,line.length))) @ scene.basis)[::-1]) for d in stations])
        actors=[moving('car',car,t,scene.local_xy(on_line(line,stations)),car_size,yaw)]
        if code=='C-4':
            center,angle=host.at(min(s+7,host.arc[-1]-1.),1.0)
            actors.append(static('incident',VEHICLES[(next(i for i,a in enumerate(VEHICLES) if a[0]==car)+1)%len(VEHICLES)][0],center,angle+.35,[4.2,1.8,1.5]))
        road_feature='lane_convergence' if code=='V-10' else 'intersection_conflict'
        if diagonal_intersection:
            road_feature='turning_conflict_on_junction_connector'
        structure.update(distance=s, road_feature=road_feature,
                         conflict_lane=lane_id,clear_after_s=min(6.,time+2.1))
        return structure,actors
    if code in {'R-1','R-3','R-4'}:
        marked=host.crossing_point()
        roadside_pedestrian=False
        if code=='R-1' and marked is None:
            if host.speed>7.2 or np.ptp(np.unwrap(host.poses[:,2]))>.34 or row['nearby'].get('vehicle',0)>6:
                return None
            curb=departure_edge(host,distance,int(side))
            if curb is None:
                return None
            curb_offset,side=curb
            roadside_pedestrian=True
        d=marked if marked is not None and host.conflict_time(marked)>1.8 else distance
        center,heading=host.at(d)
        radius=curb_offset+.35 if roadside_pedestrian else rng.uniform(3.1,4.8)
        time=host.conflict_time(d)
        speed={'R-1':1.6,'R-3':1.4,'R-4':2.3}[code]
        ref={'R-1':'pedestrian','R-3':'robot','R-4':'dog'}[code]
        if code=='R-4' and marked is None and not row['signal_states'] and row['nearby'].get('vehicle',0)<=3:
            animal=rng.random()
            if animal<.18 and 'las-vegas' in row['map']:
                ref,speed='horse',1.7
            elif animal<.43:
                ref,speed='pig',1.8
        lateral=np.clip(-side*speed*(t-time),-radius,radius)
        xy=center+np.outer(lateral,[-np.sin(heading),np.cos(heading)])
        crossing_onset=time-radius/speed
        yaw=np.full_like(t,heading-side*np.pi/2)
        if crossing_onset>-.75 and rng.random()<.55:
            # Reach the crossing from the roadside while preserving when the
            # target enters the ego lane. All samples keep native replay checks.
            approach=np.clip((crossing_onset-t)*min(speed,.95),0.,5.)
            along=np.array([np.cos(heading),np.sin(heading)])
            xy-=np.outer(approach,along)
            delta=np.gradient(xy,axis=0)
            moving_frames=np.linalg.norm(delta,axis=1)>.025
            yaw[moving_frames]=np.arctan2(delta[moving_frames,1],delta[moving_frames,0])
        history_motion=float(np.linalg.norm(np.diff(xy[(t>=-1.55)&(t<=.01)],axis=0),axis=1).sum())
        approach_state='observed_approach' if history_motion>=.6 else 'waiting_at_road_edge'
        road_feature='marked_crosswalk' if d==marked else 'lane_edge_crossing'
        if roadside_pedestrian:
            road_feature='pedestrian_crossing_from_unmarked_road_edge'
        structure.update(distance=d, road_feature=road_feature,
                         clear_after_s=min(6.,time+radius/speed+.3), observed_phase=approach_state)
        action=('approaching the crossing along the indicated road trajectory' if approach_state=='observed_approach'
                else 'waiting at the road edge before crossing')
        return structure,[moving('crossing',ref,t,xy,yaw=yaw,action=action)]
    if code in {'R-2','V-4'}:
        v=2.5 if code=='R-2' else min(max(host.speed-2.4,3.),8.)
        s=np.clip(distance+v*t,6.,host.arc[-1]+20.)
        f=np.clip((t+.9)/2.,0.,1.)
        offsets=np.full_like(t,-.89) if code=='R-2' else side*3.1*(1.-f*f*(3-2*f))
        # Smooth along the recorded line, extending along its terminal tangent beyond the 6.4 s crop.
        points=[]
        for station,offset in zip(s,offsets,strict=True):
            point,yaw=host.at(min(station,host.arc[-1]),offset)
            points.append(point+max(0,station-host.arc[-1])*np.array([np.cos(yaw),np.sin(yaw)]))
        structure.update(road_feature='curb_following' if code=='R-2' else 'abrupt_gap_closure',clear_after_s=6.5)
        return structure,[moving('moving_hazard','bike' if code=='R-2' else car,t,np.asarray(points),car_size)]
    if code in {'C-10','V-11'}:
        turn_span=float(np.ptp(np.unwrap(host.poses[:45,2])))
        if host.lane is None or turn_span>(.86 if code=='V-11' else .52):
            return None
        lane = host.lane
        center, angle = host.at(distance)
        point = Point(scene.world_xy(center))
        if code=='V-11':
            direction=np.array([np.cos(angle),np.sin(angle)])@scene.basis.T
            lane=scene.road.lane_at(point,direction) or lane
        if not lane.polygon.covers(point) or lane.center.distance(point)>1.25:
            return None
        approach=host.conflict_time(distance)
        terminal=distance+(float(rng.uniform(-2.4,2.9)) if code=='V-11' else 2.3)
        speed=float(rng.uniform(3.5,5.5))
        stations=np.clip(distance+speed*(approach-t),terminal,host.arc[-1]+27.)
        if code=='C-10':
            skew=np.clip((terminal+5.5-stations)/5.5,0.,1.)
            xy,angles=on_recorded_route(host,stations,skew*side*.68)
            angles=angles+np.pi+skew*side*.56
            structure.update(road_feature='wrong_way_vehicle_skids_to_stop',clear_after_s=6.6)
            action='driving against the direction of the lane and skidding to a diagonal stop'
        else:
            xy,angles=on_recorded_route(host,stations,np.full_like(stations,.22*side))
            angles=angles+np.pi
            road_feature='wrong_way_around_bend' if turn_span>.28 else 'approaching_against_ego_lane_direction'
            structure.update(road_feature=road_feature,clear_after_s=6.6)
            action='approaching nose-first in this same lane, against the direction of traffic'
        return structure,[moving('wrong_way_driver',car,t,xy,car_size,angles,action)]
    if code=='C-7':
        found=host.opposing(distance)
        if host.lane is None:
            return None
        if found is None or rng.random()<.64:
            if host.speed>8.3 or len(scene.road.groups[host.lane.group])>2:
                return None
            p=Point(scene.world_xy(host.at(distance)[0]))
            if host.lane.polygon.intersection(p.buffer(4.)).area>32.0 or row['nearby'].get('vehicle',0)>8:
                return None
            # A vehicle ahead enters the narrow driving corridor from the
            # opposite direction and stops short of the expert's waiting point.
            approach=host.conflict_time(distance)
            s=np.clip(distance+3.8*(approach-t),distance-2.5,host.arc[-1]+26.)
            path=[]; yaw=[]
            for station in s:
                center,angle=host.at(min(station,host.arc[-1]),side*.10)
                path.append(center+max(0.,station-host.arc[-1])*np.array([np.cos(angle),np.sin(angle)]))
                yaw.append(angle+np.pi)
            structure.update(road_feature='temporary_single_width_meeting',clear_after_s=6.6)
            return structure,[moving('oncoming',car,t,np.asarray(path),car_size,np.asarray(yaw),
                                     'approaching nose-first and slowing in the narrow corridor')]
        opponent,at=found
        obstruction,_=host.at(distance,-.30)
        arc=at+3.8*(t-host.conflict_time(distance))
        path=scene.local_xy(on_line(opponent.center,arc))
        directions=np.asarray([scene.road.direction(opponent.center,float(np.clip(s,0,opponent.center.length)))@scene.basis for s in arc])
        yaw=np.arctan2(directions[:,1],directions[:,0])
        width=host.lane.polygon.intersection(Point(scene.world_xy(obstruction)).buffer(4.)).area
        lateral_distance=opponent.center.distance(Point(scene.world_xy(obstruction)))
        blend=np.exp(-((t-host.conflict_time(distance))/1.25)**2)
        path=path*(1.-.78*blend[:,None])+np.c_[path[:,0],np.zeros(len(t))]*(.78*blend[:,None])
        actors=[moving('oncoming',car,t,path,car_size,yaw)]
        if width>31. or lateral_distance>4.4:
            if lateral_distance>5.8:
                return None
            # On a wider host, the obstacle narrows the opposite lane at the meet point.
            center=scene.local_xy(np.asarray(opponent.center.interpolate(at).coords[0]))
            if abs(center[1])<3.0:
                return None
            actors.append(static('opposite_lane_obstacle','barrier',center,np.pi/2))
        return dict(structure,road_feature='narrow_two_way',opposing_lane=opponent.key),actors
    if code=='C-8':
        parking_context=any('carpark' in tag or 'pickup_dropoff' in tag for tag in row['tags'])
        if (host.lane is None or host.speed>7.2 or
                (not parking_context and (row['signal_states'] or row['nearby'].get('vehicle',0)>4))):
            return None
        edge=departure_edge(host,distance,int(side))
        if edge is None:
            return None
        offset,side=edge
        center,angle=host.at(distance)
        f=np.clip((t-host.conflict_time(distance)+3.)/3.5,0.,1.)
        lateral=side*((offset+1.1)-(offset+1.4)*f)
        path=center+np.outer(lateral,[-np.sin(angle),np.cos(angle)])
        return dict(structure,road_feature='parking_egress'),[moving('reversing',car,t,path,car_size,
            np.full_like(t,angle+side*np.pi/2),action='backing slowly from the curb with the front facing away from the direction of travel')]
    if code=='V-1':
        red={str(fid) for fid,status in scene.origin['traffic_lights'] if status}
        distances=[]
        for fid in red:
            line=scene.road.connector_lines.get(fid)
            if line is not None and host.path.distance(Point(line.coords[0]))<2.2:
                s=host.path.project(Point(line.coords[0]))
                if max(7.,host.speed**2/7.+4.5)<s<host.arc[-1]-2.:
                    distances.append(s)
        if not distances and not any('on_stopline_stop_sign'==x or 'starting_straight_stop_sign' in x for x in row['tags']):
            return None
        d=min(distances,default=distance)
        if alternative and distances:
            d=max(6.,d-float(rng.uniform(.25,1.6)))
        point,yaw=host.at(d-1.7)
        structure.update(distance=d,road_feature='signal_or_stop_control',rule_stop_distance=d-3.0)
        return structure,[static('queue_leader',car,point,yaw,car_size)]
    if code=='V-8':
        angles=np.unwrap(host.poses[:,2])
        turn=float(angles[-1])
        if abs(turn)<.55 or host.lane is None:
            return None
        turning=np.flatnonzero(np.abs(angles)>.24)
        distance=float(host.arc[turning[0]]-.8)
        if not max(5.4,host.speed**2/7+3.6)<distance<host.arc[-1]-2.8:
            return None
        if alternative:
            distance -= min(distance-5.4, .6*(alternative%4))
        division=departure_edge(host,distance,int(side) if alternative else -1)
        offset=-2.8 if division is None else division[0]*division[1]
        sign,angle=host.at(distance,offset)
        direction='U-turn' if abs(turn)>2.25 else ('left turn' if turn>0 else 'right turn')
        ref={'U-turn':'no_u_turn','left turn':'no_left_turn','right turn':'no_right_turn'}[direction]
        sign_actor=static('turn_sign',ref,sign,angle+np.pi)
        structure.update(distance=distance,road_feature='turn_restriction_at_junction',
                         rule_stop_distance=distance-3.4,restricted_turn=direction)
        if rng.random()<.82:
            return structure,[sign_actor]
        start=host.conflict_time(distance)
        stations=np.clip(distance+2.6*(t-start+.7),8.,host.arc[-1]+13.)
        xy,yaw=on_recorded_route(host,stations,np.zeros_like(stations))
        return structure,[sign_actor,
                          moving('prohibited_turn',car,t,xy,car_size,yaw,action=f'making the indicated {direction} despite the restriction')]
    if host.lane is None:
        return None
    if code in {'C-6','C-9'}:
        yaw_change=float(np.unwrap(host.poses[:,2])[-1])
        if code=='C-9' and abs(yaw_change)<.16:
            return None
        out=-1 if code=='C-6' or yaw_change>0 else 1
        terminal=distance+2.3
        if terminal>host.arc[-1]-1.:
            return None
        departure_offset=float(rng.uniform(.95,1.55)) if alternative else 1.25
        if code=='C-6':
            edge=departure_edge(host,terminal,int(side))
            if edge is None or row['nearby'].get('vehicle',0)>11:
                return None
            departure_offset,out=edge
        approach=host.conflict_time(distance)
        duration=float(rng.uniform(2.1,3.3)) if alternative else 2.8
        travel_speed=float(rng.uniform(2.2,3.8)) if alternative else 2.6
        shifts=np.clip((t-approach+duration)/duration,0.,1.)
        stations=np.clip(distance+travel_speed*(t-approach)+2.3,7.5,terminal)
        offsets=out*departure_offset*shifts*shifts
        xy,angles=on_recorded_route(host,stations,offsets)
        angles+=out*(.62 if code=='C-6' else 1.03)*shifts
        feature='vehicle_runs_off_road_edge' if code=='C-6' else 'lone_vehicle_spins_to_stop_on_bend'
        action='leaving the paved lane toward the road edge' if code=='C-6' else 'losing control in the bend and stopping sideways'
        structure.update(road_feature=feature,clear_after_s=6.6)
        return structure,[moving('departing_vehicle',car,t,xy,car_size,angles,action)]
    shoulder=side if alternative else -1
    point,yaw=host.at(distance,-shoulder*.45)
    actors=[static('road_hazard','barrier',point,yaw+.28)]
    if code=='I-2':
        point,yaw=host.at(distance+4.,shoulder*1.0)
        actors.append(static('works_cone','cone',point,yaw))
        point,yaw=host.at(distance+2.8,shoulder*2.5)
        actors.append(static('crew','worker',point,yaw+1.2))
    structure['road_feature']='work_zone_taper'
    return structure,actors
