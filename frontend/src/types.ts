export interface GeoBounds {
  lat_north: number;
  lat_south: number;
  lon_west: number;
  lon_east: number;
}

export interface RoadFeature {
  name: string;
  highway: string;
  ref: string;
  coords: [number, number][];
}

export interface HighwaySegment {
  id: string;
  highway: string;
  name: string;
  km_range: string;
  length_km: number;
  base_speed_kmh: number;
  midpoint: { lon: number; lat: number };
  coords: [number, number][];
}

export interface Waterway {
  id: string;
  name: string;
  coords: [number, number][];
}

export interface PlacePoint {
  name: string;
  kind: string;
  lat: number;
  lon: number;
}

export interface EstatePerimeter {
  id: string;
  name: string;
  type: string;
  lat: number;
  lon: number;
  radius_m: number;
  manager: string;
  contact: string;
  deterrent: string;
}

export interface SensorNode {
  id: string;
  name: string;
  zone: string;
  lat: number;
  lon: number;
  default_heading_deg: number;
  camera_model: string;
  audio_model: string;
  elevation_m: number;
}

export interface AudioClassItem {
  label: string;
  score: number;
}

export interface ScenarioPreset {
  id: string;
  title: string;
  short_label: string;
  node_id: string;
  species: 'elephant' | 'leopard' | 'gaur' | 'sloth_bear';
  herd_size: number;
  behavior: 'calm_grazing' | 'agitated_running';
  heading_deg: number;
  visibility_m: number;
  image_file: string;
  audio_file: string;
  vision_conf: number;
  audio_conf: number;
  deadzone_index: number;
  audio_classes: AudioClassItem[];
  summary: string;
}

export interface HighwayAlert {
  segment_id: string;
  highway: string;
  highway_name: string;
  km_range: string;
  midpoint: { lon: number; lat: number };
  coords: [number, number][];
  level: 'CRITICAL' | 'WATCH';
  crossing_probability: number;
  eta_minutes: number;
  base_speed_kmh: number;
  led_speed_kmh: number;
  led_display_text: string;
  patrol_status: string;
}

export interface EstateAlert {
  estate_id: string;
  name: string;
  type: string;
  lat: number;
  lon: number;
  radius_m: number;
  manager: string;
  contact: string;
  level: 'CRITICAL' | 'ADVISORY';
  encroachment_probability: number;
  eta_minutes: number;
  deterrent_system: string;
  deterrent_state: 'TRIGGERED' | 'ARMED';
  sms_en: string;
  sms_ta: string;
}

export interface SpinePoint {
  t_min: number;
  lat: number;
  lon: number;
  elev_m?: number;
  slope_deg?: number;
  peak_prob?: number;
}

export interface HeatmapCell {
  lat: number;
  lon: number;
  intensity: number;
}

export interface TrajectoryPrediction {
  node: SensorNode;
  origin: {
    lat: number;
    lon: number;
    elev_m: number;
    slope_deg: number;
  };
  species: {
    key: string;
    common_name: string;
    scientific_name: string;
    tamil_name: string;
    herd_size: number;
    behavior: string;
    behavior_label: string;
    deterrent_protocol: string;
    audio_signature: string;
  };
  fusion: {
    visibility_m: number;
    mode: 'NORMAL_MULTIMODAL' | 'FOG_ACOUSTIC_PRIORITY';
    weights: {
      vision_cv: number;
      acoustic_ml: number;
      deadzone_index: number;
      thermal_ir: number;
    };
  };
  gru_kinematics: {
    vx_m_per_min: number;
    vy_m_per_min: number;
    effective_speed_kmh: number;
    effective_bearing_deg: number;
    gru_update_gate: number;
    steps: { bearing: number; gate_z: number }[];
  };
  cones: {
    '15m': [number, number][];
    '30m': [number, number][];
    '60m': [number, number][];
  };
  spine: SpinePoint[];
  heatmap_30m: HeatmapCell[];
  shield: {
    status: 'CONFLICT_SHIELD_ACTIVE' | 'ADVISORY_WATCH' | 'CORRIDOR_CLEAR';
    highway_alerts: HighwayAlert[];
    estate_alerts: EstateAlert[];
  };
  resistance_vis: {
    rows: number;
    cols: number;
    grid: number[][];
  };
}

export interface GeoPolygonFeature {
  id: string;
  name: string;
  kind: string;
  color?: string;
  rings: [number, number][][];
}

export type CorridorBasemapMode = 'google_topo' | 'google_street' | 'nasa_satellite' | 'dark_relief';

export interface BootstrapPayload {
  bounds: GeoBounds;
  grid_shape: [number, number];
  hillshade: number[][];
  slope_deg: number[][];
  elevation_m: number[][];
  roads: RoadFeature[];
  highway_segments: HighwaySegment[];
  waterways: Waterway[];
  places: PlacePoint[];
  estates_and_villages: EstatePerimeter[];
  reserves?: GeoPolygonFeature[];
  waterbodies?: GeoPolygonFeature[];
  nodes: SensorNode[];
  scenarios: ScenarioPreset[];
  initial_prediction: TrajectoryPrediction;
}

export interface SpectrogramPayload {
  audio_file: string;
  sample_rate: number;
  duration_s: number;
  bins: number;
  cols: number;
  freq_max_hz: number;
  matrix: number[][];
  waveform: number[];
  deadzone: {
    windows: number;
    baseline_biophony: number;
    sustained_min_biophony: number;
    silence_drop_ratio: number;
    deadzone_flagged: boolean;
  };
}

export interface NeuralInferResponse {
  vision: {
    engine: string;
    latency_ms: number;
    boxes: {
      label: string;
      confidence: number;
      bbox_norm: [number, number, number, number];
    }[];
  };
  audio: {
    engine: string;
    latency_ms: number;
    classes: AudioClassItem[];
    deadzone: SpectrogramPayload['deadzone'];
  };
}
