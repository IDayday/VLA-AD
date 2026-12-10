"""Bound exact GEOS simplification reuse to one training-oracle scene call.

Only the same occupancy ID, input WKB, precision, SRID and tolerance share a result. No
coordinates are rounded, no geometry is dropped, and the native iteration
order and occupancy-map writes are retained. Evaluation processes do not
install this optional training-only context.
"""
from collections import OrderedDict
from shapely import get_precision, get_srid, to_wkb

NATIVE_GEOMETRY_MEMO_VERSION = 'occupancy_owner_WKB_precision_SRID_tolerance_v2'


class NativeGeometryMemo:
    def __init__(self, maximum_entries=65536):
        if maximum_entries < 1:
            raise ValueError('geometry cache must have positive bounded capacity')
        self.maximum_entries = maximum_entries
        self.values = OrderedDict()
        self.stats = dict(calls=0, hits=0, misses=0, evictions=0, peak_entries=0,
                          key_schema=NATIVE_GEOMETRY_MEMO_VERSION,
                          key_serialization='batched_shapely_ufunc')
        self.module = None

    def __enter__(self):
        from navsim.planning.simulation.observation.navsim_idm import navsim_idm_agent_manager
        self.module = navsim_idm_agent_manager
        self.original = self.module.simplify_occupancy_map_geometries
        self.installed = self.simplify_map
        self.module.simplify_occupancy_map_geometries = self.installed
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.module.simplify_occupancy_map_geometries is not self.installed:
                raise RuntimeError('preserve a different owner of the native geometry function')
            self.module.simplify_occupancy_map_geometries = self.original
        finally:
            self.values.clear()

    def simplify_map(self, occupancy_map, tolerance=1e-5):
        self.stats['calls'] += 1
        entries=[]
        for geometry_id in occupancy_map.get_all_ids():
            geom = occupancy_map.get(geometry_id)
            if geom is None:
                continue
            entries.append((geometry_id,geom))
        if not entries:
            return occupancy_map
        geometries=[geom for _,geom in entries]
        # BaseGeometry.wkb calls the same to_wkb ufunc. Batch only the
        # serialization; the owner ID, all key fields, LRU order, native
        # simplification and per-owner map writes stay the same. This map's
        # set() replaces one dictionary entry, and geometries are immutable.
        wkbs=to_wkb(geometries)
        precisions=get_precision(geometries)
        srids=get_srid(geometries)
        for (geometry_id,geom),wkb,precision,srid in zip(entries,wkbs,precisions,srids):
            # STRTreeOccupancyMap resolves query hits through id(geometry).
            # Distinct actors must retain distinct objects even at identical
            # coordinates. Keep the actual hashable ID, without str coercion.
            key = (geometry_id, wkb, float(precision), int(srid), tolerance)
            if key in self.values:
                simplified = self.values.pop(key)
                self.stats['hits'] += 1
            else:
                simplified = geom.simplify(tolerance, preserve_topology=True)
                self.stats['misses'] += 1
            self.values[key] = simplified
            if len(self.values) > self.maximum_entries:
                self.values.popitem(last=False)
                self.stats['evictions'] += 1
            self.stats['peak_entries'] = max(self.stats['peak_entries'], len(self.values))
            occupancy_map.set(geometry_id, simplified)
        return occupancy_map
