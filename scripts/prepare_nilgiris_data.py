"""Extract self-contained Mudumalai-Masinagudi-Gudalur corridor GIS, DEM, and media assets."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np

PREP_ROOT = Path("/Users/parvatapuramrevanth/.gemini/antigravity/scratch/ooty-hacks-prep")
OUT_ROOT = Path("/Users/parvatapuramrevanth/.gemini/antigravity/scratch/corridorpulse")
DATA_DIR = OUT_ROOT / "data"
MEDIA_DIR = DATA_DIR / "media"

# Corridor bounding box covering Gudalur, Thorapalli, Kargudi, Theppakadu, Masinagudi, Mavanalla, Kalhatty
CORRIDOR_BOUNDS = {
    "lat_north": 11.625,
    "lat_south": 11.455,
    "lon_west": 76.470,
    "lon_east": 76.715,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def clip_line_to_box(coords: list[list[float]], bounds: dict) -> list[list[list[float]]]:
    """Split a polyline into contiguous runs inside bounds."""
    runs: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for lon, lat in coords:
        inside = (
            bounds["lat_south"] - 0.005 <= lat <= bounds["lat_north"] + 0.005
            and bounds["lon_west"] - 0.005 <= lon <= bounds["lon_east"] + 0.005
        )
        if inside:
            cur.append([round(lon, 6), round(lat, 6)])
        else:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def stitch_polylines(segments: list[list[list[float]]], start_hint: tuple[float, float]) -> list[list[float]]:
    """Greedily stitch OSM road fragments into an ordered continuous polyline."""
    remaining = [list(seg) for seg in segments if len(seg) >= 2]
    if not remaining:
        return []

    # Pick initial segment closest to start_hint (lon, lat)
    def dist2(pt1: list[float], pt2: tuple[float, float] | list[float]) -> float:
        return (pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2

    best_idx = 0
    best_rev = False
    best_d = float("inf")
    for idx, seg in enumerate(remaining):
        d_start = dist2(seg[0], start_hint)
        d_end = dist2(seg[-1], start_hint)
        if d_start < best_d:
            best_d, best_idx, best_rev = d_start, idx, False
        if d_end < best_d:
            best_d, best_idx, best_rev = d_end, idx, True

    first = remaining.pop(best_idx)
    if best_rev:
        first.reverse()
    chain = list(first)

    while remaining:
        tail = chain[-1]
        best_idx = -1
        best_rev = False
        best_d = float("inf")
        for idx, seg in enumerate(remaining):
            d0 = dist2(seg[0], tail)
            d1 = dist2(seg[-1], tail)
            if d0 < best_d:
                best_d, best_idx, best_rev = d0, idx, False
            if d1 < best_d:
                best_d, best_idx, best_rev = d1, idx, True
        # Stop stitching if gap > ~1.5 km (avoids jumping across disconnected branches)
        if best_idx == -1 or math.sqrt(best_d) > 0.015:
            break
        nxt = remaining.pop(best_idx)
        if best_rev:
            nxt.reverse()
        chain.extend(nxt[1:])
    return chain


def partition_2km_segments(
    polyline: list[list[float]],
    highway_id: str,
    highway_name: str,
    base_speed_kmh: int,
    segment_km: float = 2.0,
) -> list[dict]:
    """Slice a continuous [lon, lat] polyline into ~2 km segments for Highway Mode Shield."""
    if len(polyline) < 2:
        return []

    segments: list[dict] = []
    cur_pts: list[list[float]] = [polyline[0]]
    cum_km = 0.0
    seg_km_acc = 0.0
    seg_idx = 1

    for i in range(1, len(polyline)):
        lon0, lat0 = polyline[i - 1]
        lon1, lat1 = polyline[i]
        d = haversine_km(lat0, lon0, lat1, lon1)
        cur_pts.append([lon1, lat1])
        seg_km_acc += d
        cum_km += d

        if seg_km_acc >= segment_km or i == len(polyline) - 1:
            if seg_km_acc >= 0.45:  # ignore tiny trailing stub
                mid = cur_pts[len(cur_pts) // 2]
                km_start = round(cum_km - seg_km_acc, 1)
                km_end = round(cum_km, 1)
                segments.append(
                    {
                        "id": f"{highway_id}-S{seg_idx:02d}",
                        "highway": highway_id,
                        "name": highway_name,
                        "km_range": f"KM {km_start:.1f}–{km_end:.1f}",
                        "length_km": round(seg_km_acc, 2),
                        "base_speed_kmh": base_speed_kmh,
                        "midpoint": {"lon": mid[0], "lat": mid[1]},
                        "coords": cur_pts,
                    }
                )
                seg_idx += 1
            cur_pts = [[lon1, lat1]]
            seg_km_acc = 0.0

    return segments


def compute_hillshade(elev: np.ndarray, dx_m: float, dy_m: float, azimuth_deg: float = 315.0, altitude_deg: float = 42.0) -> np.ndarray:
    """Compute shaded relief (0-255 uint8) from real elevation raster."""
    gy, gx = np.gradient(elev.astype(np.float32), dy_m, dx_m)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = math.radians(azimuth_deg)
    alt = math.radians(altitude_deg)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0.0, 1.0)
    return (hs * 255).astype(np.uint8)


def rasterize_polyline_mask(shape: tuple[int, int], bounds: dict, polylines: list[list[list[float]]], radius_px: int = 2) -> np.ndarray:
    """Create a distance-decayed mask (0..1) around water bodies / corridor streams."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    lat_n, lat_s = bounds["lat_north"], bounds["lat_south"]
    lon_w, lon_e = bounds["lon_west"], bounds["lon_east"]

    for line in polylines:
        for i in range(len(line) - 1):
            lon0, lat0 = line[i]
            lon1, lat1 = line[i + 1]
            steps = max(4, int(max(abs(lon1 - lon0), abs(lat1 - lat0)) * 2500))
            for s in range(steps + 1):
                t = s / steps
                lon = lon0 + t * (lon1 - lon0)
                lat = lat0 + t * (lat1 - lat0)
                r = int((lat_n - lat) / (lat_n - lat_s) * h)
                c = int((lon - lon_w) / (lon_e - lon_w) * w)
                if 0 <= r < h and 0 <= c < w:
                    r0, r1 = max(0, r - radius_px), min(h, r + radius_px + 1)
                    c0, c1 = max(0, c - radius_px), min(w, c + radius_px + 1)
                    rr, cc = np.ogrid[r0:r1, c0:c1]
                    dist = np.hypot(rr - r, cc - c)
                    val = np.clip(1.0 - dist / (radius_px + 0.5), 0.0, 1.0)
                    mask[r0:r1, c0:c1] = np.maximum(mask[r0:r1, c0:c1], val)
    return mask


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Crop real Nilgiris DEM
    dem_meta = json.loads((PREP_ROOT / "data/nilgiris/dem/dem_meta.json").read_text())
    dem = np.load(PREP_ROOT / "data/nilgiris/dem/nilgiris_dem.npz")
    full_elev = dem["elevation_m"]
    full_slope = dem["slope_deg"]
    full_aspect = dem["aspect_rad"]
    fb = dem_meta["bounds"]
    fh, fw = full_elev.shape

    r_top = max(0, int((fb["lat_north"] - CORRIDOR_BOUNDS["lat_north"]) / (fb["lat_north"] - fb["lat_south"]) * fh))
    r_bot = min(fh, int((fb["lat_north"] - CORRIDOR_BOUNDS["lat_south"]) / (fb["lat_north"] - fb["lat_south"]) * fh))
    c_left = max(0, int((CORRIDOR_BOUNDS["lon_west"] - fb["lon_west"]) / (fb["lon_east"] - fb["lon_west"]) * fw))
    c_right = min(fw, int((CORRIDOR_BOUNDS["lon_east"] - fb["lon_west"]) / (fb["lon_east"] - fb["lon_west"]) * fw))

    elev = full_elev[r_top:r_bot, c_left:c_right].astype(np.float32)
    slope = full_slope[r_top:r_bot, c_left:c_right].astype(np.float32)
    aspect = full_aspect[r_top:r_bot, c_left:c_right].astype(np.float32)

    # Exact snapped geographic bounds for the cropped pixel grid
    exact_bounds = {
        "lat_north": round(fb["lat_north"] - (r_top / fh) * (fb["lat_north"] - fb["lat_south"]), 6),
        "lat_south": round(fb["lat_north"] - (r_bot / fh) * (fb["lat_north"] - fb["lat_south"]), 6),
        "lon_west": round(fb["lon_west"] + (c_left / fw) * (fb["lon_east"] - fb["lon_west"]), 6),
        "lon_east": round(fb["lon_west"] + (c_right / fw) * (fb["lon_east"] - fb["lon_west"]), 6),
    }

    dx_m = float(dem_meta["pixel_size_m"]["dx_m"])
    dy_m = float(dem_meta["pixel_size_m"]["dy_m"])
    hillshade = compute_hillshade(elev, dx_m, dy_m)

    # Known Nilgiri water bodies / river corridors (Moyar River, Sigur/Masinagudi Nullah, Pandiar/Thorapalli Stream)
    waterways = [
        {
            "id": "moyar-river",
            "name": "Moyar River",
            "coords": [
                [76.545, 11.612],
                [76.568, 11.616],
                [76.591, 11.618],
                [76.615, 11.608],
                [76.638, 11.601],
                [76.665, 11.594],
                [76.695, 11.589],
                [76.715, 11.584],
            ],
        },
        {
            "id": "sigur-nullah",
            "name": "Sigur / Masinagudi Stream",
            "coords": [
                [76.678, 11.498],
                [76.668, 11.525],
                [76.652, 11.552],
                [76.639, 11.571],
                [76.632, 11.590],
                [76.638, 11.601],
            ],
        },
        {
            "id": "thorapalli-stream",
            "name": "Mudumalai–Thorapalli Nullah",
            "coords": [
                [76.502, 11.545],
                [76.524, 11.540],
                [76.546, 11.555],
                [76.566, 11.572],
                [76.582, 11.583],
                [76.591, 11.618],
            ],
        },
    ]
    water_mask = rasterize_polyline_mask(elev.shape, exact_bounds, [w["coords"] for w in waterways], radius_px=3)

    # Tea estates & village crop-edge perimeters (anchored on real Nilgiri settlements)
    estates_and_villages = [
        {
            "id": "VE-THORAPALLI",
            "name": "Thorapalli Tea Estate & Village",
            "type": "tea_estate",
            "lat": 11.5335,
            "lon": 76.5246,
            "radius_m": 950,
            "manager": "R. Karthikeyan (Estate Manager)",
            "contact": "+91-94430-XX114",
            "deterrent": "Bioacoustic Beehive + Perimeter Amber Strobe",
        },
        {
            "id": "VE-MASINAGUDI",
            "name": "Masinagudi Village Perimeter",
            "type": "village",
            "lat": 11.5683,
            "lon": 76.6390,
            "radius_m": 1050,
            "manager": "Masinagudi Range Rapid Response",
            "contact": "+91-94430-XX208",
            "deterrent": "Non-Invasive Acoustic Horn + Solar Strobe Grid",
        },
        {
            "id": "VE-MAVANALLA",
            "name": "Mavanalla Crop & Estate Edge",
            "type": "tea_estate",
            "lat": 11.5479,
            "lon": 76.6749,
            "radius_m": 850,
            "manager": "S. Nandakumar (Mavanalla Estate)",
            "contact": "+91-94430-XX319",
            "deterrent": "Directional Ultrasound + LED Strobe Barrier",
        },
        {
            "id": "VE-KARGUDI",
            "name": "Kargudi Forest Checkpost & Hamlet",
            "type": "village",
            "lat": 11.5734,
            "lon": 76.5573,
            "radius_m": 750,
            "manager": "MTR Kargudi Beat Officer",
            "contact": "+91-94430-XX402",
            "deterrent": "Forest Beat Siren + Solar Perimeter Beacons",
        },
        {
            "id": "VE-VAZHAITHOTTAM",
            "name": "Vazhaithottam Plantation Border",
            "type": "tea_estate",
            "lat": 11.5296,
            "lon": 76.6972,
            "radius_m": 850,
            "manager": "P. Venkatesh (Plantation Supervisor)",
            "contact": "+91-94430-XX511",
            "deterrent": "Beehive Acoustic Array + Early Warning SMS",
        },
        {
            "id": "VE-GUDALUR-N",
            "name": "Gudalur North Estate & Town Edge",
            "type": "town",
            "lat": 11.5050,
            "lon": 76.4955,
            "radius_m": 1100,
            "manager": "Gudalur Municipal Control Room",
            "contact": "+91-94430-XX601",
            "deterrent": "Town Edge Geo-Fence Alert + Traffic Marshals",
        },
    ]

    # Crop-edge attractant mask around tea estates / villages
    h_d, w_d = elev.shape
    estate_mask = np.zeros((h_d, w_d), dtype=np.float32)
    yy, xx = np.mgrid[0:h_d, 0:w_d]
    lat_grid = exact_bounds["lat_north"] - (yy / h_d) * (exact_bounds["lat_north"] - exact_bounds["lat_south"])
    lon_grid = exact_bounds["lon_west"] + (xx / w_d) * (exact_bounds["lon_east"] - exact_bounds["lon_west"])
    for ev in estates_and_villages:
        dist_m = np.hypot((lat_grid - ev["lat"]) * 111000.0, (lon_grid - ev["lon"]) * 111000.0 * math.cos(math.radians(ev["lat"])))
        # Ring peak right at the crop-edge boundary (~0.85 * radius_m)
        ring = np.exp(-0.5 * ((dist_m - ev["radius_m"] * 0.9) / 280.0) ** 2)
        estate_mask = np.maximum(estate_mask, ring.astype(np.float32))

    np.savez_compressed(
        DATA_DIR / "corridor_dem.npz",
        elevation_m=elev,
        slope_deg=slope,
        aspect_rad=aspect,
        hillshade=hillshade,
        water_mask=water_mask,
        estate_mask=estate_mask,
    )

    # 2. Extract OSM roads & settlements
    osm_raw = json.loads((PREP_ROOT / "data/nilgiris/osm/nilgiris_features.geojson").read_text())
    roads_out = []
    nh181_frags = []
    mdr700_frags = []
    places_out = []

    for ft in osm_raw["features"]:
        props = ft.get("properties", {})
        geom = ft["geometry"]
        if geom["type"] == "Point":
            lon, lat = geom["coordinates"]
            if (
                exact_bounds["lat_south"] <= lat <= exact_bounds["lat_north"]
                and exact_bounds["lon_west"] <= lon <= exact_bounds["lon_east"]
                and props.get("name")
            ):
                places_out.append(
                    {
                        "name": props["name"],
                        "kind": props.get("place") or props.get("natural") or "place",
                        "lat": round(lat, 6),
                        "lon": round(lon, 6),
                    }
                )
        elif geom["type"] == "LineString":
            hw = props.get("highway")
            if hw not in ("trunk", "trunk_link", "primary", "secondary", "tertiary"):
                continue
            ref = props.get("ref", "")
            name = props.get("name", "")
            runs = clip_line_to_box(geom["coordinates"], exact_bounds)
            for run in runs:
                roads_out.append(
                    {
                        "name": name or ref or hw,
                        "highway": hw,
                        "ref": ref,
                        "coords": run,
                    }
                )
                if ref == "NH181" and "Ooty" not in name:
                    nh181_frags.append(run)
                elif ref == "MDR700":
                    mdr700_frags.append(run)

    # Stitch continuous NH181 (Gudalur -> Thorapalli -> Kargudi -> Theppakadu -> Moyar North)
    nh181_chain = stitch_polylines(nh181_frags, (76.4915, 11.5054))
    # Stitch continuous MDR700 (Theppakadu -> Masinagudi -> Mavanalla -> Kalhatty)
    mdr700_chain = stitch_polylines(mdr700_frags, (76.5830, 11.5804))

    highway_segments = (
        partition_2km_segments(nh181_chain, "NH-181", "NH-181 Gundlupet–Gudalur Hwy", base_speed_kmh=60, segment_km=2.0)
        + partition_2km_segments(mdr700_chain, "MDR-700", "MDR-700 Theppakadu–Masinagudi–Kalhatty Rd", base_speed_kmh=50, segment_km=2.0)
    )

    corridor_osm = {
        "bounds": exact_bounds,
        "dem_shape": [int(elev.shape[0]), int(elev.shape[1])],
        "pixel_size_m": {"dx_m": dx_m, "dy_m": dy_m},
        "elevation_range_m": [round(float(np.min(elev)), 1), round(float(np.max(elev)), 1)],
        "roads": roads_out,
        "highway_segments": highway_segments,
        "waterways": waterways,
        "places": places_out,
        "estates_and_villages": estates_and_villages,
    }
    (DATA_DIR / "corridor_osm.json").write_text(json.dumps(corridor_osm, indent=2))

    # 3. Copy cached real wildlife media assets
    media_files = [
        ("images/nilgiris_mainland_asian_elephant.jpg", "nilgiris_mainland_asian_elephant.jpg"),
        ("images/nilgiris_sloth_bear.jpg", "nilgiris_sloth_bear.jpg"),
        ("images/nilgiris_bonnet_macaque.jpg", "nilgiris_bonnet_macaque.jpg"),
        ("audio/nilgiris_ashy_prinia_370905241.wav", "nilgiris_ashy_prinia_370905241.wav"),
        ("audio/nilgiris_puff_throated_babbler_372601514.wav", "nilgiris_puff_throated_babbler_372601514.wav"),
        ("audio/synth_forest_biophony.wav", "synth_forest_biophony.wav"),
        ("audio/synth_deadzone_and_impulse.wav", "synth_deadzone_and_impulse.wav"),
    ]
    for src_rel, dst_name in media_files:
        src = PREP_ROOT / "data/nilgiris/echoes" / src_rel
        if src.exists():
            shutil.copy2(src, MEDIA_DIR / dst_name)

    print("Extracted DEM shape:", elev.shape, "bounds:", exact_bounds)
    print("Roads:", len(roads_out), "| 2km highway segments:", len(highway_segments), "| Places:", len(places_out))
    for seg in highway_segments:
        print(f"  {seg['id']} ({seg['km_range']}, {seg['length_km']} km) mid=({seg['midpoint']['lat']:.4f}, {seg['midpoint']['lon']:.4f})")


if __name__ == "__main__":
    main()
