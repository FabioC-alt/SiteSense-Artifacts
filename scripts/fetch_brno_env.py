#!/usr/bin/env python
"""
benchmarks/brno_sota/fetch_brno_env.py
======================================
1. Extracts unique Brno sensor positions (291) & gateways (38) from
   exportMessages_2019 LoRaWAN_CRA_1527_with_device_position.json.
2. Fetches terrain elevation ASL (m) from Open-Meteo Elevation API (Copernicus DEM).
3. Fetches 3D building footprints + heights for Brno from Overpass API.
"""

import gc
import json
import os
import urllib.parse
import urllib.request
from shapely.geometry import Polygon, mapping

BASE_DIR = os.path.dirname(__file__)
ARTIFACT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
_BRNO_JSON_NAME = "exportMessages_2019 LoRaWAN_CRA_1527_with_device_position.json"
_CANDIDATES = [
    os.path.join(ARTIFACT_ROOT, "MDPI_Data_Urban_LPWA_Measurement", _BRNO_JSON_NAME),
    os.path.join(ARTIFACT_ROOT, "MDPI_Data_Urban_LPWA_Measurement", "data", _BRNO_JSON_NAME),
    os.path.join(BASE_DIR, _BRNO_JSON_NAME),
]
JSON_PATH = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[0])
ELEV_OUT = os.path.join(BASE_DIR, "brno_elevations.json")
OSM_OUT = os.path.join(BASE_DIR, "brno_buildings_osm.geojson")

MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
]


def parse_height(tags: dict) -> float:
    h = tags.get("height")
    if h is not None:
        try:
            val = float(str(h).lower().replace("m", "").strip().split(";")[0])
            if 1.0 <= val <= 300.0:
                return val
        except ValueError:
            pass
    lv = tags.get("building:levels")
    if lv is not None:
        try:
            val = float(str(lv).strip().split(";")[0]) * 3.2
            if 2.0 <= val <= 300.0:
                return val
        except ValueError:
            pass
    return 10.0


def fetch_elevations(coords):
    """Batch query Open-Meteo Elevation API (Copernicus DEM 90/30m)."""
    elevs = {}
    batch_size = 90
    for i in range(0, len(coords), batch_size):
        batch = coords[i:i + batch_size]
        lats = ",".join(f"{lat:.6f}" for lat, _ in batch)
        lons = ",".join(f"{lon:.6f}" for _, lon in batch)
        url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}"
        req = urllib.request.Request(url, headers={"User-Agent": "GeoLoRA-Research/1.0"})
        data = json.loads(urllib.request.urlopen(req, timeout=30).read())
        vals = data["elevation"]
        for (lat, lon), el in zip(batch, vals):
            elevs[f"{lat:.6f},{lon:.6f}"] = float(el)
    return elevs


def main():
    coords_set = set()
    min_lat_raw, max_lat_raw = 90.0, -90.0
    min_lon_raw, max_lon_raw = 180.0, -180.0
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            la, lo = float(r["device_Lat"]), float(r["device_Lon"])
            coords_set.add((round(la, 6), round(lo, 6)))
            min_lat_raw = min(min_lat_raw, la)
            max_lat_raw = max(max_lat_raw, la)
            min_lon_raw = min(min_lon_raw, lo)
            max_lon_raw = max(max_lon_raw, lo)
            for g in r.get("gws", []):
                gla, glo = float(g["lat"]), float(g["lon"])
                coords_set.add((round(gla, 6), round(glo, 6)))
                min_lat_raw = min(min_lat_raw, gla)
                max_lat_raw = max(max_lat_raw, gla)
                min_lon_raw = min(min_lon_raw, glo)
                max_lon_raw = max(max_lon_raw, glo)

    if not os.path.exists(ELEV_OUT):
        print(f"Fetching DEM elevations for {len(coords_set)} unique Brno coordinates...")
        elevs = fetch_elevations(sorted(coords_set))
        with open(ELEV_OUT, "w", encoding="utf-8") as f:
            json.dump(elevs, f)
        print(f"Saved {len(elevs)} elevations to {ELEV_OUT}")
    else:
        print(f"Already exists: {ELEV_OUT}")

    if not os.path.exists(OSM_OUT):
        pad = 0.015
        min_lat, max_lat = min_lat_raw - pad, max_lat_raw + pad
        min_lon, max_lon = min_lon_raw - pad, max_lon_raw + pad
        print(f"Brno BBox: ({min_lat:.4f}, {min_lon:.4f}, {max_lat:.4f}, {max_lon:.4f}) [3x3 tiled]")

        n_grid = 3
        lat_edges = [min_lat + (max_lat - min_lat) * i / n_grid for i in range(n_grid + 1)]
        lon_edges = [min_lon + (max_lon - min_lon) * j / n_grid for j in range(n_grid + 1)]
        seen_ids = set()
        total_written = 0

        with open(OSM_OUT, "w", encoding="utf-8") as out_f:
            out_f.write('{"type": "FeatureCollection", "features": [\n')
            first_feat = True
            for i in range(n_grid):
                for j in range(n_grid):
                    la0, la1 = lat_edges[i], lat_edges[i + 1]
                    lo0, lo1 = lon_edges[j], lon_edges[j + 1]
                    query = f'[out:json][timeout:180];(way["building"]({la0:.5f},{lo0:.5f},{la1:.5f},{lo1:.5f}););out geom;'
                    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
                    raw = None
                    for url in MIRRORS:
                        try:
                            print(f"Tile ({i+1},{j+1})/({n_grid},{n_grid}) -> {url}...")
                            req = urllib.request.Request(url, data=data, headers={"User-Agent": "GeoLoRA-Research/1.0"})
                            resp = urllib.request.urlopen(req, timeout=190).read()
                            raw = json.loads(resp)
                            del resp
                            break
                        except Exception as e:
                            print(f"Mirror failed ({url}): {e}")
                    if raw is None:
                        raise RuntimeError(f"All Overpass mirrors failed on tile ({i+1},{j+1})")

                    tile_count = 0
                    for el in raw.get("elements", []):
                        oid = el.get("id")
                        if oid in seen_ids:
                            continue
                        geom = el.get("geometry", [])
                        if len(geom) < 3:
                            continue
                        coords = [(pt["lon"], pt["lat"]) for pt in geom]
                        if coords[0] != coords[-1]:
                            coords.append(coords[0])
                        try:
                            poly = Polygon(coords)
                            if not poly.is_valid or poly.area == 0:
                                continue
                        except Exception:
                            continue
                        seen_ids.add(oid)
                        tags = el.get("tags", {})
                        feat = {
                            "type": "Feature",
                            "geometry": mapping(poly),
                            "properties": {"osm_id": oid, "height": parse_height(tags)},
                        }
                        if not first_feat:
                            out_f.write(",\n")
                        out_f.write(json.dumps(feat))
                        first_feat = False
                        total_written += 1
                        tile_count += 1
                    print(f"  +{tile_count} buildings (total {total_written})")
                    del raw
                    gc.collect()
            out_f.write("\n]}\n")
        print(f"Saved {total_written} valid building polygons to {OSM_OUT}")
    else:
        print(f"Already exists: {OSM_OUT}")


if __name__ == "__main__":
    main()
