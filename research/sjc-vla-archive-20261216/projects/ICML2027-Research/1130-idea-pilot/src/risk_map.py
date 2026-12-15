"""Static nuPlan map geometry without a scene log, route, or scoring cache."""

import argparse
from functools import lru_cache
from pathlib import Path
import sqlite3
import struct

import numpy as np
from numba import njit

TASK = Path(__file__).resolve().parents[1]
MAP_ROOT = Path("/mnt/data/navsim/maps")
RASTER_ROOT = TASK / "results/risk-geometry/maps"
LAYERS = (
    "lane_groups_polygons", "lanes_polygons", "gen_lane_connectors_scaled_width_polygons",
    "intersections", "carpark_areas",
)
CELL_M = 0.5
LIMIT_M = 20.0
FORMAT_VERSION = 1


def _rings(blob):
    """Read two-dimensional polygon WKB from a GeoPackage geometry."""
    if blob[:2] != b"GP" or blob[2] != 0:
        raise ValueError("Invalid GeoPackage geometry header")
    envelope_bytes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]

    def read(offset):
        endian = "<" if blob[offset] == 1 else ">"
        kind, count = struct.unpack_from(endian + "II", blob, offset + 1)
        offset += 9
        polygons = []
        if kind == 3:
            rings = []
            for _ in range(count):
                size = struct.unpack_from(endian + "I", blob, offset)[0]
                offset += 4
                ring = np.frombuffer(blob, dtype=endian + "f8", count=size * 2, offset=offset)
                rings.append(ring.reshape(-1, 2))
                offset += size * 16
            if rings:
                polygons.append(rings)
        elif kind == 6:
            for _ in range(count):
                inner, offset = read(offset)
                polygons.extend(inner)
        else:
            raise ValueError(f"Unexpected polygon WKB kind {kind}")
        return polygons, offset

    if blob[3] & 16:
        return []
    polygons, end = read(8 + envelope_bytes)
    if end != len(blob):
        raise ValueError("Unread GeoPackage geometry data")
    return polygons


def _utm_north(long_lat, zone):
    """Project WGS84 lon/lat to the map's EPSG:326xx grid, in meters."""
    a = 6378137.0
    flattening = 1 / 298.257223563
    e2 = flattening * (2 - flattening)
    ep2 = e2 / (1 - e2)
    k0 = 0.9996
    longitude, latitude = np.radians(long_lat).T
    central_meridian = np.radians(zone * 6 - 183)
    sine, cosine = np.sin(latitude), np.cos(latitude)
    nu = a / np.sqrt(1 - e2 * sine**2)
    tangent2 = np.tan(latitude)**2
    c = ep2 * cosine**2
    d = cosine * (longitude - central_meridian)
    arc = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * latitude
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * latitude)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * latitude)
        - 35 * e2**3 / 3072 * np.sin(6 * latitude)
    )
    east = 500000 + k0 * nu * (
        d + (1 - tangent2 + c) * d**3 / 6
        + (5 - 18 * tangent2 + tangent2**2 + 72 * c - 58 * ep2) * d**5 / 120
    )
    north = k0 * (arc + nu * np.tan(latitude) * (
        d**2 / 2 + (5 - tangent2 + 9 * c + 4 * c**2) * d**4 / 24
        + (61 - 58 * tangent2 + tangent2**2 + 600 * c - 330 * ep2) * d**6 / 720
    ))
    return np.column_stack((east, north))


@njit
def _fill(mask, xy, ring_ends):
    intersections = np.empty(len(xy), dtype=np.float64)
    lowest = max(0, int(np.ceil(np.min(xy[:, 1]) - 0.5)))
    highest = min(mask.shape[0], int(np.ceil(np.max(xy[:, 1]) - 0.5)))
    for row in range(lowest, highest):
        y = row + 0.5
        count = 0
        start = 0
        for end in ring_ends:
            last_x, last_y = xy[end - 1]
            for i in range(start, end):
                x, y_i = xy[i]
                if (y_i > y) != (last_y > y):
                    intersections[count] = x + (y - y_i) * (last_x - x) / (last_y - y_i)
                    count += 1
                last_x, last_y = x, y_i
            start = end
        ordered = np.sort(intersections[:count])
        for i in range(0, count - 1, 2):
            left = max(0, int(np.ceil(ordered[i] - 0.5)))
            right = min(mask.shape[1], int(np.ceil(ordered[i + 1] - 0.5)))
            mask[row, left:right] = True


def _signed_distance(mask):
    """Return capped signed distances in centimeters using overlapping tiles."""
    from scipy.ndimage import distance_transform_edt

    stride = 1024
    halo = int(np.ceil(LIMIT_M / CELL_M)) + 2
    output = np.empty(mask.shape, dtype=np.int16)
    for y in range(0, mask.shape[0], stride):
        for x in range(0, mask.shape[1], stride):
            y1, x1 = min(y + stride, mask.shape[0]), min(x + stride, mask.shape[1])
            start_y, start_x = max(0, y - halo), max(0, x - halo)
            tile = mask[start_y:y1 + halo, start_x:x1 + halo]
            core = np.s_[y - start_y:y1 - start_y, x - start_x:x1 - start_x]
            if tile.any() and not tile.all():
                metres = np.where(
                    tile[core],
                    (distance_transform_edt(tile)[core] - 0.5) * CELL_M,
                    -(distance_transform_edt(~tile)[core] - 0.5) * CELL_M,
                )
                output[y:y1, x:x1] = np.rint(np.clip(metres, -LIMIT_M, LIMIT_M) * 100)
            else:
                output[y:y1, x:x1] = (1 if tile.any() else -1) * round(LIMIT_M * 100)
    return output


def build_raster(path, output):
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        epsg = db.execute(
            "SELECT value FROM meta WHERE key = 'projectedCoordSystem'"
        ).fetchone()[0]
        if not epsg.startswith("epsg:326"):
            raise ValueError(f"Unsupported map CRS {epsg}")
        zone = int(epsg[-2:])
        polygons = []
        for layer in LAYERS:
            for blob, in db.execute(f"SELECT geom FROM {layer} WHERE geom IS NOT NULL"):
                for polygon in _rings(blob):
                    points = _utm_north(np.concatenate(polygon), zone)
                    polygons.append((points, np.cumsum([len(ring) for ring in polygon])))

    lower = np.floor(np.min([np.min(xy, axis=0) for xy, _ in polygons], axis=0)) - LIMIT_M
    upper = np.ceil(np.max([np.max(xy, axis=0) for xy, _ in polygons], axis=0)) + LIMIT_M
    shape = tuple(np.ceil((upper - lower)[::-1] / CELL_M).astype(int))
    mask = np.zeros(shape, dtype=np.bool_)
    for xy, ends in polygons:
        _fill(mask, (xy - lower) / CELL_M, ends)
    distance = _signed_distance(mask)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial")
    stat = path.stat()
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream, signed_cm=distance, lower_xy_m=lower, cell_m=CELL_M,
            source=str(path), source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
            vector_layers=np.asarray(LAYERS), projected_epsg=epsg,
            format_version=FORMAT_VERSION,
        )
    tmp.replace(output)
    print(f"{path.parent.parent.name} {epsg} {len(polygons)} polygons {shape} "
          f"{mask.mean():.3f} drivable -> {output}", flush=True)


@lru_cache(maxsize=4)
def load_raster(location, root=RASTER_ROOT):
    with np.load(Path(root) / f"{location}.npz", allow_pickle=False) as archive:
        if int(archive["format_version"]) != FORMAT_VERSION or float(archive["cell_m"]) != CELL_M:
            raise ValueError(f"Incompatible map raster for {location}")
        return archive["signed_cm"], archive["lower_xy_m"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=MAP_ROOT)
    parser.add_argument("--output", type=Path, default=RASTER_ROOT)
    args = parser.parse_args()
    for path in sorted(args.maps.resolve().glob("*/*/map.gpkg")):
        build_raster(path, args.output / f"{path.parent.parent.name}.npz")


if __name__ == "__main__":
    main()
