from functools import lru_cache
from shapely.ops import transform
from pyproj import Transformer
import shapely
from geometry import NAV,read_db,gpkg_geometry

@lru_cache(4)
def parking(location,projection):
    converter=Transformer.from_crs('EPSG:4326',projection,always_xy=True)
    with read_db(next((NAV/'maps'/location).glob('*/map.gpkg'))) as db:
        return shapely.STRtree([transform(converter.transform,gpkg_geometry(p)) for p, in db.execute('select geom from carpark_areas')])
def road_with_parking(scene,road,area):
    tree=parking(scene.origin['map_location'],scene.road.projection)
    return shapely.union_all([road]+[shapely.make_valid(tree.geometries[k]) for k in tree.query(area,predicate='intersects')])
