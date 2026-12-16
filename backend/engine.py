"""Spatio-temporal wildlife trajectory engine & automated conflict shield for Nilgiris."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class SpeciesProfile:
    key: str
    common_name: str
    scientific_name: str
    calm_speed_kmh: float
    agitated_speed_kmh: float
    slope_tolerance_deg: float
    water_affinity: float
    crop_affinity: float
    deterrent_protocol: str
    audio_signature: str
    tamil_name: str


SPECIES_PROFILES: dict[str, SpeciesProfile] = {
    "elephant": SpeciesProfile(
        key="elephant",
        common_name="Asian Elephant",
        scientific_name="Elephas maximus indicus",
        calm_speed_kmh=1.5,
        agitated_speed_kmh=4.9,
        slope_tolerance_deg=14.0,
        water_affinity=0.58,
        crop_affinity=0.45,
        deterrent_protocol="Bioacoustic Beehive Array + Amber Perimeter Strobe",
        audio_signature="Infrasonic Rumble (18–45 Hz) + Trumpet Burst",
        tamil_name="ஆசிய யானை",
    ),
    "leopard": SpeciesProfile(
        key="leopard",
        common_name="Indian Leopard",
        scientific_name="Panthera pardus fusca",
        calm_speed_kmh=2.1,
        agitated_speed_kmh=6.2,
        slope_tolerance_deg=24.0,
        water_affinity=0.30,
        crop_affinity=0.35,
        deterrent_protocol="Directional Ultrasound + Motion-Triggered Foxlights",
        audio_signature="Sawing Rasps + Sambar/Langur Alarm Chorus + Biophony Drop",
        tamil_name="இந்திய சிறுத்தை",
    ),
    "gaur": SpeciesProfile(
        key="gaur",
        common_name="Indian Gaur",
        scientific_name="Bos gaurus",
        calm_speed_kmh=1.3,
        agitated_speed_kmh=4.3,
        slope_tolerance_deg=17.0,
        water_affinity=0.42,
        crop_affinity=0.52,
        deterrent_protocol="Non-Invasive Acoustic Chime + Estate Fence Beacon",
        audio_signature="Low Grunt Chorus + Brush Crashing Impulse",
        tamil_name="காட்டுமாடு (கௌர்)",
    ),
    "sloth_bear": SpeciesProfile(
        key="sloth_bear",
        common_name="Sloth Bear",
        scientific_name="Melursus ursinus",
        calm_speed_kmh=1.6,
        agitated_speed_kmh=4.7,
        slope_tolerance_deg=20.0,
        water_affinity=0.28,
        crop_affinity=0.40,
        deterrent_protocol="Amber Strobe Deterrent + Beat Patrol Siren",
        audio_signature="Foraging Snuffle + Defensive Roar",
        tamil_name="கரடி",
    ),
}

SENSOR_NODES: list[dict[str, Any]] = [
    {
        "id": "CP-N01",
        "name": "Moyar Riverbank Watch",
        "zone": "Mudumalai North Border",
        "lat": 11.6105,
        "lon": 76.5785,
        "default_heading_deg": 122,
        "camera_model": "YOLOv8s-Worldv2 + Thermal IR",
        "audio_model": "AST-AudioSet + BirdNET",
        "elevation_m": 956,
    },
    {
        "id": "CP-N02",
        "name": "Kargudi Elephant Pass",
        "zone": "Mudumalai–NH181 Edge",
        "lat": 11.5695,
        "lon": 76.5440,
        "default_heading_deg": 62,
        "camera_model": "YOLOv8s-Worldv2 + MegaDetector v5",
        "audio_model": "YAMNet + Infrasound Mic",
        "elevation_m": 972,
    },
    {
        "id": "CP-N03",
        "name": "Theppakadu Bridge Trail",
        "zone": "Theppakadu Junction",
        "lat": 11.5890,
        "lon": 76.5720,
        "default_heading_deg": 136,
        "camera_model": "YOLOv8s-Worldv2 + Fog IR",
        "audio_model": "AST-AudioSet + Dead-Zone Detector",
        "elevation_m": 921,
    },
    {
        "id": "CP-N04",
        "name": "Thorapalli Tea Border",
        "zone": "Gudalur–Thorapalli Estate Rim",
        "lat": 11.5315,
        "lon": 76.5075,
        "default_heading_deg": 78,
        "camera_model": "MegaDetector v5 + Optical HD",
        "audio_model": "YAMNet + BirdNET",
        "elevation_m": 968,
    },
    {
        "id": "CP-N05",
        "name": "Masinagudi Nullah Edge",
        "zone": "Sigur–Masinagudi Corridor",
        "lat": 11.5815,
        "lon": 76.6255,
        "default_heading_deg": 152,
        "camera_model": "YOLOv8s-Worldv2 + Thermal IR",
        "audio_model": "AST-AudioSet + Dead-Zone Detector",
        "elevation_m": 885,
    },
    {
        "id": "CP-N06",
        "name": "Mavanalla Estate Rim",
        "zone": "Sigur–Kalhatty Foothills",
        "lat": 11.5625,
        "lon": 76.6780,
        "default_heading_deg": 205,
        "camera_model": "YOLOv8s-Worldv2 + Optical HD",
        "audio_model": "YAMNet + Acoustic Array",
        "elevation_m": 925,
    },
]


SCENARIO_PRESETS: list[dict[str, Any]] = [
    {
        "id": "kargudi-elephant",
        "title": "NH-181 Kargudi Elephant Herd Crossing",
        "short_label": "Kargudi Herd (NH-181)",
        "node_id": "CP-N02",
        "species": "elephant",
        "herd_size": 5,
        "behavior": "agitated_running",
        "heading_deg": 66,
        "visibility_m": 1100,
        "image_file": "nilgiris_mainland_asian_elephant.jpg",
        "audio_file": "synth_forest_biophony.wav",
        "vision_conf": 0.89,
        "audio_conf": 0.84,
        "deadzone_index": 0.42,
        "audio_classes": [
            {"label": "Asian Elephant Trumpet / Rumble", "score": 0.84},
            {"label": "Jungle Brush Movement", "score": 0.67},
            {"label": "Ashy Prinia / Canopy Birds", "score": 0.28},
            {"label": "Distant Highway Diesel", "score": 0.19},
        ],
        "summary": "Matriarch + 4 elephants moving fast ENE from Kargudi forest edge along gentle 3.8° slope toward NH-181.",
    },
    {
        "id": "masinagudi-leopard",
        "title": "Masinagudi Leopard Night Prowl & Dead-Zone",
        "short_label": "Masinagudi Leopard (MDR-700)",
        "node_id": "CP-N05",
        "species": "leopard",
        "herd_size": 1,
        "behavior": "agitated_running",
        "heading_deg": 148,
        "visibility_m": 650,
        "image_file": "nilgiris_leopard_cam.jpg",
        "audio_file": "synth_deadzone_and_impulse.wav",
        "vision_conf": 0.78,
        "audio_conf": 0.91,
        "deadzone_index": 0.86,
        "audio_classes": [
            {"label": "Bioacoustic Dead-Zone (Sudden Silence)", "score": 0.91},
            {"label": "Sambar Deer Alarm Bark", "score": 0.82},
            {"label": "Panther Sawing Call", "score": 0.64},
            {"label": "Night Cicada Baseline", "score": 0.11},
        ],
        "summary": "Predator acoustic silence anomaly + Sambar alarm bark at Masinagudi Nullah; fast SSE movement along stream toward MDR-700 & village rim.",
    },
    {
        "id": "thorapalli-gaur",
        "title": "Thorapalli Tea Edge Gaur Grazing Drift",
        "short_label": "Thorapalli Gaur (Estate)",
        "node_id": "CP-N04",
        "species": "gaur",
        "herd_size": 7,
        "behavior": "calm_grazing",
        "heading_deg": 42,
        "visibility_m": 1400,
        "image_file": "nilgiris_gaur_thermal.png",
        "audio_file": "nilgiris_puff_throated_babbler_372601514.wav",
        "vision_conf": 0.86,
        "audio_conf": 0.76,
        "deadzone_index": 0.18,
        "audio_classes": [
            {"label": "Herbivore Grazing & Grunts", "score": 0.76},
            {"label": "Puff-throated Babbler Biophony", "score": 0.71},
            {"label": "Bamboo / Tea Leaf Rustle", "score": 0.58},
            {"label": "Light Two-Wheeler Traffic", "score": 0.21},
        ],
        "summary": "Calm grazing herd of 7 Indian Gaur drifting slowly along Thorapalli tea-estate border; low urgency watch without false highway panic.",
    },
    {
        "id": "fog-theppakadu-elephant",
        "title": "Dense Nilgiri Fog Failover — Theppakadu Bull",
        "short_label": "Fog Acoustic Failover (NH-181)",
        "node_id": "CP-N03",
        "species": "elephant",
        "herd_size": 2,
        "behavior": "agitated_running",
        "heading_deg": 134,
        "visibility_m": 45,
        "image_file": "nilgiris_mainland_asian_elephant.jpg",
        "audio_file": "synth_deadzone_and_impulse.wav",
        "vision_conf": 0.14,
        "audio_conf": 0.93,
        "deadzone_index": 0.79,
        "audio_classes": [
            {"label": "Infrasonic Elephant Rumble (24 Hz)", "score": 0.93},
            {"label": "Bioacoustic Dead-Zone Alert", "score": 0.79},
            {"label": "Heavy Truck Horn (NH-181)", "score": 0.62},
            {"label": "Fog Optical Degradation", "score": 0.96},
        ],
        "summary": "Visibility collapsed to 45m in mountain fog; optical CV confidence dropped to 14%, fusion dynamically shifted 78% weight to AST Audio + Dead-Zone + IR.",
    },
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def compute_modality_weights(visibility_m: float, node_health: float = 1.0) -> dict[str, float]:
    """Dynamic sensor fusion weights — automatically shifts to acoustic in dense Nilgiri fog."""
    vision_rel = 1.0 / (1.0 + math.exp(-(visibility_m - 180.0) / 55.0))
    raw = {
        "vision_cv": 0.45 * vision_rel * node_health,
        "acoustic_ml": 0.35 + 0.25 * (1.0 - vision_rel),
        "deadzone_index": 0.10 + 0.15 * (1.0 - vision_rel),
        "thermal_ir": 0.10 + 0.10 * (1.0 - vision_rel),
    }
    tot = sum(raw.values())
    return {k: round(v / tot, 3) for k, v in raw.items()}


class CorridorEngine:
    """In-memory GIS, terrain resistance, GRU/HMM trajectory, and conflict shield engine."""

    def __init__(self) -> None:
        self.osm = json.loads((DATA_DIR / "corridor_osm.json").read_text())
        rw_path = DATA_DIR / "corridor_reserves_water.json"
        self.reserves_water = (
            json.loads(rw_path.read_text())
            if rw_path.exists()
            else {"reserves": [], "waterbodies": [], "waterways": []}
        )
        self.bounds = self.osm["bounds"]
        dem = np.load(DATA_DIR / "corridor_dem.npz")
        self.elev_full = dem["elevation_m"].astype(np.float32)
        self.slope_full = dem["slope_deg"].astype(np.float32)
        self.aspect_full = dem["aspect_rad"].astype(np.float32)
        self.hillshade_full = dem["hillshade"].astype(np.uint8)
        self.water_full = dem["water_mask"].astype(np.float32)
        self.estate_full = dem["estate_mask"].astype(np.float32)

        # Downsample 2x (126 x 178, ~150m/cell) for rapid 60-min Markov diffusion
        self.elev = self.elev_full[::2, ::2]
        self.slope = self.slope_full[::2, ::2]
        self.water = self.water_full[::2, ::2]
        self.estate = self.estate_full[::2, ::2]
        self.h, self.w = self.elev.shape

        lat_span_m = (self.bounds["lat_north"] - self.bounds["lat_south"]) * 111000.0
        mid_lat = 0.5 * (self.bounds["lat_north"] + self.bounds["lat_south"])
        lon_span_m = (self.bounds["lon_east"] - self.bounds["lon_west"]) * 111000.0 * math.cos(math.radians(mid_lat))
        self.dy_m = lat_span_m / self.h
        self.dx_m = lon_span_m / self.w

        # Precompute road friction mask on simulation grid
        self.road_mask = self._build_road_mask()
        self.resistance_cache: dict[str, dict[str, Any]] = {}
        for sp in SPECIES_PROFILES:
            self.resistance_cache[sp] = self._build_terrain_resistance(sp)

        # Precompute cell indices for every 2km highway segment & village/estate perimeter
        self.segment_masks = self._build_segment_masks()
        self.estate_masks = self._build_estate_masks()

    def latlon_to_rc(self, lat: float, lon: float) -> tuple[float, float]:
        r = (self.bounds["lat_north"] - lat) / (self.bounds["lat_north"] - self.bounds["lat_south"]) * self.h
        c = (lon - self.bounds["lon_west"]) / (self.bounds["lon_east"] - self.bounds["lon_west"]) * self.w
        return r, c

    def rc_to_latlon(self, r: float, c: float) -> tuple[float, float]:
        lat = self.bounds["lat_north"] - (r / self.h) * (self.bounds["lat_north"] - self.bounds["lat_south"])
        lon = self.bounds["lon_west"] + (c / self.w) * (self.bounds["lon_east"] - self.bounds["lon_west"])
        return lat, lon

    def _build_road_mask(self) -> np.ndarray:
        mask = np.zeros((self.h, self.w), dtype=np.float32)
        for seg in self.osm["highway_segments"]:
            coords = seg["coords"]
            for i in range(len(coords) - 1):
                lon0, lat0 = coords[i]
                lon1, lat1 = coords[i + 1]
                steps = max(3, int(max(abs(lon1 - lon0), abs(lat1 - lat0)) * 1800))
                for s in range(steps + 1):
                    t = s / steps
                    r, c = self.latlon_to_rc(lat0 + t * (lat1 - lat0), lon0 + t * (lon1 - lon0))
                    ri, ci = int(round(r)), int(round(c))
                    if 0 <= ri < self.h and 0 <= ci < self.w:
                        mask[ri, ci] = 1.0
        return gaussian_filter(mask, sigma=0.7)

    def _build_terrain_resistance(self, species_key: str) -> dict[str, Any]:
        prof = SPECIES_PROFILES[species_key]
        tol = prof.slope_tolerance_deg

        # Steep cliffs strongly penalize movement; gentle slopes <= 8 deg act as low-resistance corridors
        excess_slope = np.maximum(0.0, self.slope - tol * 0.7)
        cliff_penalty = 1.0 + np.power(excess_slope / 8.0, 2.3) * 4.5
        gentle_bonus = np.where(self.slope <= 7.5, 0.72, 1.0)

        water_factor = 1.0 - prof.water_affinity * np.clip(self.water, 0.0, 1.0)
        crop_factor = 1.0 - prof.crop_affinity * np.clip(self.estate, 0.0, 1.0)
        road_penalty = 1.0 + 0.45 * np.clip(self.road_mask, 0.0, 1.0)

        resistance = cliff_penalty * gentle_bonus * water_factor * crop_factor * road_penalty
        resistance = np.clip(resistance, 0.35, 65.0).astype(np.float32)

        # Smooth log-resistance gradient so animals steer around steep cliffs and follow valleys/water
        log_r = gaussian_filter(np.log(resistance), sigma=1.4)
        grad_r, grad_c = np.gradient(log_r)
        conductance = np.clip(1.0 / np.power(resistance, 0.55), 0.04, 1.45).astype(np.float32)

        # Normalized 0..1 display grid (90 x 128) for fast canvas terrain resistance visualization
        vis_r = np.log1p(resistance)
        vis_norm = np.clip((vis_r - np.min(vis_r)) / (np.percentile(vis_r, 98) - np.min(vis_r) + 1e-6), 0.0, 1.0)
        return {
            "resistance": resistance,
            "conductance": conductance,
            "steer_dr": -grad_r,
            "steer_dc": -grad_c,
            "vis_grid": np.round(vis_norm[::2, ::2], 3).tolist(),
        }

    def _build_segment_masks(self) -> list[dict[str, Any]]:
        out = []
        for seg in self.osm["highway_segments"]:
            cells: set[tuple[int, int]] = set()
            coords = seg["coords"]
            for i in range(len(coords) - 1):
                lon0, lat0 = coords[i]
                lon1, lat1 = coords[i + 1]
                steps = max(4, int(max(abs(lon1 - lon0), abs(lat1 - lat0)) * 1800))
                for s in range(steps + 1):
                    t = s / steps
                    r, c = self.latlon_to_rc(lat0 + t * (lat1 - lat0), lon0 + t * (lon1 - lon0))
                    ri, ci = int(round(r)), int(round(c))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            rr, cc = ri + dr, ci + dc
                            if 0 <= rr < self.h and 0 <= cc < self.w:
                                cells.add((rr, cc))
            rr_idx = np.array([p[0] for p in cells], dtype=np.int32)
            cc_idx = np.array([p[1] for p in cells], dtype=np.int32)
            out.append({"seg": seg, "rows": rr_idx, "cols": cc_idx})
        return out

    def _build_estate_masks(self) -> list[dict[str, Any]]:
        yy, xx = np.mgrid[0 : self.h, 0 : self.w]
        lat_g = self.bounds["lat_north"] - (yy / self.h) * (self.bounds["lat_north"] - self.bounds["lat_south"])
        lon_g = self.bounds["lon_west"] + (xx / self.w) * (self.bounds["lon_east"] - self.bounds["lon_west"])
        out = []
        for ev in self.osm["estates_and_villages"]:
            d_m = np.hypot(
                (lat_g - ev["lat"]) * 111000.0,
                (lon_g - ev["lon"]) * 111000.0 * math.cos(math.radians(ev["lat"])),
            )
            rr, cc = np.where(d_m <= ev["radius_m"] + 150.0)
            out.append({"estate": ev, "rows": rr, "cols": cc})
        return out

    def _gru_kinematic_state(self, heading_deg: float, speed_kmh: float, behavior: str) -> dict[str, Any]:
        """Simulate a 4-step GRU gated hidden state update from recent trail detections."""
        rad = math.radians(heading_deg)
        # Compass bearing (0=N, 90=E) -> velocity in (north_m_per_min, east_m_per_min)
        v_target_n = (speed_kmh * 1000.0 / 60.0) * math.cos(rad)
        v_target_e = (speed_kmh * 1000.0 / 60.0) * math.sin(rad)

        # Synthetic 4-step observation jitter around target bearing
        obs_angles = [heading_deg - 11.0, heading_deg - 4.0, heading_deg + 3.0, heading_deg]
        obs_scales = [0.76, 0.88, 0.95, 1.0] if behavior == "agitated_running" else [0.85, 0.92, 0.96, 1.0]
        h_n, h_e = 0.0, 0.0
        z_gate = 0.68 if behavior == "agitated_running" else 0.48
        trail_history = []
        for ang, sc in zip(obs_angles, obs_scales):
            ar = math.radians(ang)
            o_n = (speed_kmh * sc * 1000.0 / 60.0) * math.cos(ar)
            o_e = (speed_kmh * sc * 1000.0 / 60.0) * math.sin(ar)
            h_n = (1.0 - z_gate) * h_n + z_gate * o_n
            h_e = (1.0 - z_gate) * h_e + z_gate * o_e
            trail_history.append({"bearing": round(ang % 360, 1), "gate_z": z_gate})

        # Blend slightly toward exact target so user slider matches intuition while showing GRU momentum
        vx_e = 0.35 * h_e + 0.65 * v_target_e
        vy_n = 0.35 * h_n + 0.65 * v_target_n
        effective_speed_kmh = math.hypot(vx_e, vy_n) * 60.0 / 1000.0
        effective_bearing = (math.degrees(math.atan2(vx_e, vy_n))) % 360.0
        return {
            "vx_m_per_min": vx_e,
            "vy_m_per_min": vy_n,
            "effective_speed_kmh": round(effective_speed_kmh, 2),
            "effective_bearing_deg": round(effective_bearing, 1),
            "gru_update_gate": z_gate,
            "steps": trail_history,
        }

    def _extract_cone_polygon(
        self,
        prob_grid: np.ndarray,
        origin_r: float,
        origin_c: float,
        quantile: float = 0.88,
        n_rays: int = 56,
    ) -> list[list[float]]:
        """Extract terrain-warped probability cone polygon [lon, lat] enclosing mass quantile."""
        # Collect significant cells
        max_p = float(np.max(prob_grid))
        if max_p <= 1e-9:
            return []
        thresh = max_p * 0.035
        rr, cc = np.where(prob_grid >= thresh)
        if len(rr) < 5:
            return []
        weights = prob_grid[rr, cc]
        dr = rr - origin_r
        dc = cc - origin_c
        dists = np.hypot(dr, dc)
        angles = (np.arctan2(dc, -dr)) % (2.0 * math.pi)  # 0 = North, pi/2 = East

        # Build angular sectors and compute radial 90th-percentile envelope
        sector_w = (2.0 * math.pi) / n_rays
        radii = np.zeros(n_rays, dtype=np.float32)
        sector_mass = np.zeros(n_rays, dtype=np.float32)

        for k in range(n_rays):
            a0 = k * sector_w
            a1 = (k + 1) * sector_w
            mask = (angles >= a0) & (angles < a1)
            if not np.any(mask):
                continue
            sector_mass[k] = float(np.sum(weights[mask]))
            d_sub = dists[mask]
            w_sub = weights[mask]
            order = np.argsort(d_sub)
            d_sorted = d_sub[order]
            w_sorted = w_sub[order]
            cum = np.cumsum(w_sorted) / (np.sum(w_sorted) + 1e-12)
            idx = int(np.searchsorted(cum, quantile))
            idx = min(idx, len(d_sorted) - 1)
            radii[k] = float(d_sorted[idx])

        # Suppress empty tail sectors below 1% of peak sector mass while keeping origin anchor
        peak_sec = float(np.max(sector_mass))
        active = sector_mass >= peak_sec * 0.015
        radii = np.where(active, np.maximum(radii, 1.4), 0.7)

        # Circular smoothing (2 passes) for organic contour appearance
        for _ in range(2):
            radii = 0.25 * np.roll(radii, -1) + 0.5 * radii + 0.25 * np.roll(radii, 1)

        poly: list[list[float]] = []
        for k in range(n_rays):
            ang = (k + 0.5) * sector_w
            r_pt = origin_r - radii[k] * math.cos(ang)
            c_pt = origin_c + radii[k] * math.sin(ang)
            lat, lon = self.rc_to_latlon(float(r_pt), float(c_pt))
            poly.append([round(lon, 6), round(lat, 6)])
        poly.append(poly[0])
        return poly

    def _extract_heatmap_cells(self, prob_grid: np.ndarray, top_k: int = 240) -> list[dict[str, float]]:
        max_p = float(np.max(prob_grid))
        if max_p <= 1e-9:
            return []
        rr, cc = np.where(prob_grid >= max_p * 0.06)
        vals = prob_grid[rr, cc]
        if len(vals) > top_k:
            order = np.argsort(vals)[-top_k:]
            rr, cc, vals = rr[order], cc[order], vals[order]
        out = []
        for r, c, v in zip(rr, cc, vals):
            lat, lon = self.rc_to_latlon(float(r) + 0.5, float(c) + 0.5)
            out.append({"lat": round(lat, 5), "lon": round(lon, 5), "intensity": round(float(v / max_p), 3)})
        return out

    def predict_trajectory(
        self,
        *,
        node_id: str,
        species: str,
        herd_size: int,
        behavior: str,
        heading_deg: float | None = None,
        visibility_m: float = 1100.0,
        origin_lat: float | None = None,
        origin_lon: float | None = None,
    ) -> dict[str, Any]:
        node = next((n for n in SENSOR_NODES if n["id"] == node_id), SENSOR_NODES[1])
        prof = SPECIES_PROFILES.get(species, SPECIES_PROFILES["elephant"])
        lat0 = origin_lat if origin_lat is not None else float(node["lat"])
        lon0 = origin_lon if origin_lon is not None else float(node["lon"])
        hdg = float(heading_deg if heading_deg is not None else node["default_heading_deg"])

        speed_kmh = prof.agitated_speed_kmh if behavior == "agitated_running" else prof.calm_speed_kmh
        gru = self._gru_kinematic_state(hdg, speed_kmh, behavior)

        res_data = self.resistance_cache[prof.key]
        conductance = res_data["conductance"]
        steer_dr = res_data["steer_dr"]
        steer_dc = res_data["steer_dc"]

        r0, c0 = self.latlon_to_rc(lat0, lon0)
        r0 = float(np.clip(r0, 2, self.h - 3))
        c0 = float(np.clip(c0, 2, self.w - 3))

        # Initialize sharp Gaussian source probability at sensor trigger location
        yy, xx = np.mgrid[0 : self.h, 0 : self.w]
        prob = np.exp(-0.5 * (((yy - r0) ** 2 + (xx - c0) ** 2) / 1.15 ** 2)).astype(np.float32)
        prob /= float(np.sum(prob))

        # Precompute static advection vector field (cells per 2.5 min step)
        dt_min = 2.5
        base_dr = -(gru["vy_m_per_min"] * dt_min) / self.dy_m
        base_dc = (gru["vx_m_per_min"] * dt_min) / self.dx_m

        # Terrain steering weight: animals deflect around cliffs & align with gentle/water paths
        terrain_gain = 1.65 if behavior == "calm_grazing" else 1.25
        adv_dr = (base_dr + terrain_gain * steer_dr) * conductance
        adv_dc = (base_dc + terrain_gain * steer_dc) * conductance

        # Clamp max cell displacement per 2.5-min step for numerical stability
        adv_dr = np.clip(adv_dr, -2.2, 2.2)
        adv_dc = np.clip(adv_dc, -2.2, 2.2)

        # Pull coordinates (semi-Lagrangian backward advection)
        src_r = np.clip(yy - adv_dr, 0.0, self.h - 1.001)
        src_c = np.clip(xx - adv_dc, 0.0, self.w - 1.001)
        pull_coords = np.stack([src_r, src_c], axis=0)

        diff_sigma = 0.42 if behavior == "agitated_running" else 0.56

        # Track highway segment & estate intersections across steps 1..12 (0..30m) and 13..24 (30..60m)
        hw_cum_prob = np.zeros(len(self.segment_masks), dtype=np.float32)
        hw_peak_prob = np.zeros(len(self.segment_masks), dtype=np.float32)
        hw_eta = np.full(len(self.segment_masks), 999.0, dtype=np.float32)

        ev_cum_prob = np.zeros(len(self.estate_masks), dtype=np.float32)
        ev_peak_prob = np.zeros(len(self.estate_masks), dtype=np.float32)
        ev_eta = np.full(len(self.estate_masks), 999.0, dtype=np.float32)

        snapshots: dict[int, np.ndarray] = {}
        spine_points: list[dict[str, Any]] = [{"t_min": 0, "lat": round(lat0, 6), "lon": round(lon0, 6), "peak_prob": 1.0}]

        cumulative_30m = np.zeros_like(prob)

        for step in range(1, 25):  # 24 * 2.5 min = 60 min
            t_min = step * dt_min
            advected = map_coordinates(prob, pull_coords, order=1, mode="nearest")
            # Modulate mass survival/spread slightly by conductance and normalize
            diffused = gaussian_filter(advected * (0.75 + 0.25 * conductance), sigma=diff_sigma)
            tot = float(np.sum(diffused))
            prob = (diffused / tot) if tot > 1e-12 else prob

            if step <= 12:  # <= 30 min horizon
                cumulative_30m = np.maximum(cumulative_30m, prob)
                for i, sm in enumerate(self.segment_masks):
                    mass = float(np.sum(prob[sm["rows"], sm["cols"]]))
                    hw_cum_prob[i] = max(hw_cum_prob[i], mass)
                    hw_peak_prob[i] += mass * (dt_min / 30.0)
                    if mass >= 0.045 and hw_eta[i] > 900:
                        hw_eta[i] = t_min
                for j, em in enumerate(self.estate_masks):
                    mass = float(np.sum(prob[em["rows"], em["cols"]]))
                    ev_cum_prob[j] = max(ev_cum_prob[j], mass)
                    ev_peak_prob[j] += mass * (dt_min / 30.0)
                    if mass >= 0.055 and ev_eta[j] > 900:
                        ev_eta[j] = t_min

            if step in (6, 12, 24):
                snapshots[int(t_min)] = prob.copy()

            if step % 2 == 0:  # every 5 min record ridge spine point
                max_idx = int(np.argmax(prob))
                mr, mc = divmod(max_idx, self.w)
                # Weighted local centroid around peak for smooth spine
                r_lo, r_hi = max(0, mr - 6), min(self.h, mr + 7)
                c_lo, c_hi = max(0, mc - 6), min(self.w, mc + 7)
                patch = prob[r_lo:r_hi, c_lo:c_hi]
                ps = float(np.sum(patch)) + 1e-12
                pr, pc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
                cr = float(np.sum(pr * patch) / ps)
                cc = float(np.sum(pc * patch) / ps)
                slat, slon = self.rc_to_latlon(cr, cc)
                spine_points.append(
                    {
                        "t_min": int(round(t_min)),
                        "lat": round(slat, 6),
                        "lon": round(slon, 6),
                        "elev_m": round(float(self.elev[mr, mc]), 1),
                        "slope_deg": round(float(self.slope[mr, mc]), 1),
                    }
                )

        cones = {
            "15m": self._extract_cone_polygon(snapshots[15], r0, c0, quantile=0.86),
            "30m": self._extract_cone_polygon(snapshots[30], r0, c0, quantile=0.89),
            "60m": self._extract_cone_polygon(snapshots[60], r0, c0, quantile=0.91),
        }
        heatmap_30m = self._extract_heatmap_cells(cumulative_30m, top_k=260)

        # Build Automated Conflict Shield verdicts
        highway_alerts = []
        for i, sm in enumerate(self.segment_masks):
            peak = float(hw_cum_prob[i])
            if peak >= 0.04:
                seg = sm["seg"]
                prob_pct = min(96, max(5, int(round(100.0 * (1.0 - math.exp(-peak * 3.6))))))
                eta = int(round(hw_eta[i])) if hw_eta[i] < 900 else 28
                if peak >= 0.13:
                    level = "CRITICAL"
                    led_speed = 20
                    led_msg = f"WILDLIFE CROSSING · {prof.common_name.upper()} {eta}M"
                    patrol = f"DISPATCHED ({seg['highway']} Patrol Unit)"
                else:
                    level = "WATCH"
                    led_speed = 30
                    led_msg = f"CAUTION WILDLIFE CORRIDOR · {seg['km_range']}"
                    patrol = "STANDBY ALERT"

                highway_alerts.append(
                    {
                        "segment_id": seg["id"],
                        "highway": seg["highway"],
                        "highway_name": seg["name"],
                        "km_range": seg["km_range"],
                        "midpoint": seg["midpoint"],
                        "coords": seg["coords"],
                        "level": level,
                        "crossing_probability": prob_pct,
                        "eta_minutes": eta,
                        "base_speed_kmh": seg["base_speed_kmh"],
                        "led_speed_kmh": led_speed,
                        "led_display_text": led_msg,
                        "patrol_status": patrol,
                    }
                )
        highway_alerts.sort(key=lambda a: (-a["crossing_probability"], a["eta_minutes"]))

        estate_alerts = []
        for j, em in enumerate(self.estate_masks):
            peak = float(ev_cum_prob[j])
            if peak >= 0.055:
                ev = em["estate"]
                prob_pct = min(95, max(8, int(round(100.0 * (1.0 - math.exp(-peak * 3.2))))))
                eta = int(round(ev_eta[j])) if ev_eta[j] < 900 else 27
                level = "CRITICAL" if peak >= 0.15 else "ADVISORY"
                sms_en = (
                    f"[CorridorPulse ALERT] {herd_size}x {prof.common_name} "
                    f"({behavior.replace('_', ' ')}) projected near {ev['name']} in ~{eta} min. "
                    f"Keep workers indoors; {prof.deterrent_protocol} {'ACTIVE' if level == 'CRITICAL' else 'ARMED'}."
                )
                sms_ta = (
                    f"[CorridorPulse எச்சரிக்கை] {herd_size} {prof.tamil_name} "
                    f"~{eta} நிமிடங்களில் {ev['name']} அருகே வரக்கூடும். தொழிலாளர்கள் பாதுகாப்பாக இருக்கவும்."
                )
                estate_alerts.append(
                    {
                        "estate_id": ev["id"],
                        "name": ev["name"],
                        "type": ev["type"],
                        "lat": ev["lat"],
                        "lon": ev["lon"],
                        "radius_m": ev["radius_m"],
                        "manager": ev["manager"],
                        "contact": ev["contact"],
                        "level": level,
                        "encroachment_probability": prob_pct,
                        "eta_minutes": eta,
                        "deterrent_system": ev["deterrent"],
                        "deterrent_state": "TRIGGERED" if level == "CRITICAL" else "ARMED",
                        "sms_en": sms_en,
                        "sms_ta": sms_ta,
                    }
                )
        estate_alerts.sort(key=lambda a: (-a["encroachment_probability"], a["eta_minutes"]))

        weights = compute_modality_weights(visibility_m)
        fusion_mode = "NORMAL_MULTIMODAL" if visibility_m >= 300 else "FOG_ACOUSTIC_PRIORITY"

        return {
            "node": node,
            "origin": {"lat": round(lat0, 6), "lon": round(lon0, 6), "elev_m": round(float(self.elev[int(r0), int(c0)]), 1), "slope_deg": round(float(self.slope[int(r0), int(c0)]), 1)},
            "species": {
                "key": prof.key,
                "common_name": prof.common_name,
                "scientific_name": prof.scientific_name,
                "tamil_name": prof.tamil_name,
                "herd_size": herd_size,
                "behavior": behavior,
                "behavior_label": "Agitated / Running" if behavior == "agitated_running" else "Calm Grazing",
                "deterrent_protocol": prof.deterrent_protocol,
                "audio_signature": prof.audio_signature,
            },
            "fusion": {
                "visibility_m": visibility_m,
                "mode": fusion_mode,
                "weights": weights,
            },
            "gru_kinematics": gru,
            "cones": cones,
            "spine": spine_points,
            "heatmap_30m": heatmap_30m,
            "shield": {
                "status": (
                    "CONFLICT_SHIELD_ACTIVE"
                    if any(a["level"] == "CRITICAL" for a in highway_alerts) or any(a["level"] == "CRITICAL" for a in estate_alerts)
                    else ("ADVISORY_WATCH" if (highway_alerts or estate_alerts) else "CORRIDOR_CLEAR")
                ),
                "highway_alerts": highway_alerts[:4],
                "estate_alerts": estate_alerts[:4],
            },
            "resistance_vis": {
                "rows": len(res_data["vis_grid"]),
                "cols": len(res_data["vis_grid"][0]),
                "grid": res_data["vis_grid"],
            },
        }

    def get_map_bootstrap(self) -> dict[str, Any]:
        """Return static corridor GIS layers + compressed DEM hillshade & cliff overlay."""
        # Downsample hillshade & slope 2x for lightweight crisp canvas underlay
        hs = self.hillshade_full[::2, ::2]
        sl = self.slope_full[::2, ::2]
        el = self.elev_full[::2, ::2]
        return {
            "bounds": self.bounds,
            "grid_shape": [int(hs.shape[0]), int(hs.shape[1])],
            "hillshade": hs.tolist(),
            "slope_deg": np.round(sl, 1).tolist(),
            "elevation_m": np.round(el, 0).astype(int).tolist(),
            "roads": self.osm["roads"],
            "highway_segments": self.osm["highway_segments"],
            "waterways": self.osm["waterways"],
            "places": self.osm["places"],
            "estates_and_villages": self.osm["estates_and_villages"],
            "reserves": self.reserves_water.get("reserves", []),
            "waterbodies": self.reserves_water.get("waterbodies", []),
            "nodes": SENSOR_NODES,
            "scenarios": SCENARIO_PRESETS,
            "species_profiles": {
                k: {
                    "key": v.key,
                    "common_name": v.common_name,
                    "scientific_name": v.scientific_name,
                    "calm_speed_kmh": v.calm_speed_kmh,
                    "agitated_speed_kmh": v.agitated_speed_kmh,
                }
                for k, v in SPECIES_PROFILES.items()
            },
        }
