#!/usr/bin/env python
"""Download 3D building footprints + heights for Bonn from OpenStreetMap Overpass API."""

import json
import os
import urllib.parse
import urllib.request
from shapely.geometry import Polygon, mapping

OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "bonn_buildings_osm.geojson")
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


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    if os.path.exists(OUT_PATH):
        print(f"Already exists: {OUT_PATH}")
        return

    # Bonn bbox covering all 64,294 samples + 8 gateways
    query = '[out:json][timeout:180];(way["building"](50.64,7.01,50.77,7.21););out geom;'
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")

    raw = None
    for url in MIRRORS:
        try:
            print(f"Querying {url}...")
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "GeoLoRA-Research/1.0"})
            resp = urllib.request.urlopen(req, timeout=190).read()
            raw = json.loads(resp)
            print(f"Downloaded {len(raw.get('elements', []))} building ways")
            break
        except Exception as e:
            print(f"Mirror failed ({url}): {e}")

    if raw is None:
        raise RuntimeError("All Overpass mirrors failed")

    features = []
    for el in raw.get("elements", []):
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
        tags = el.get("tags", {})
        h_m = parse_height(tags)
        features.append({
            "type": "Feature",
            "geometry": mapping(poly),
            "properties": {
                "osm_id": el.get("id"),
                "height": h_m,
                "building": tags.get("building", "yes"),
            },
        })

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    print(f"Saved {len(features)} valid building polygons to {OUT_PATH}")


if __name__ == "__main__":
    main()
