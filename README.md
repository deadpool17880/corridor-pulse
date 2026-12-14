# CorridorPulse (Mission 02: Echoes of the Wild)

Split-screen wildlife corridor telemetry & automated conflict shield for the Nilgiris Biosphere border (Gudalur, Thorapalli, Kargudi, Theppakadu, Masinagudi, and Mavanalla).

## Architecture

- **Step 1 – Multimodal Detection Layer** (`backend/app.py`, `CameraFeedPanel.tsx`, `BioacousticPanel.tsx`):
  - 6 forest-edge sensor nodes (`CP-N01`..`CP-N06`) with live camera-trap feeds (`YOLOv8s-Worldv2` / `MegaDetector`) and bioacoustic FFT spectrograms (`AST-AudioSet` / `YAMNet` / `BirdNET`).
  - Dynamic **Fog-Resilient Multimodal Fusion** reweighting when visibility drops below 300 m, plus real-time **Bioacoustic Dead-Zone** detection (sustained drop in 1.5–7.5 kHz canopy biophony).
- **Step 2 – Spatio-Temporal Trajectory Engine** (`backend/engine.py`, `CorridorMap.tsx`):
  - Real Nilgiris SRTM DEM elevation/slope/hillshade raster (`data/corridor_dem.npz`) combined with species-specific **Terrain Resistance Maps** (steep Kalhatty/Moyar cliffs penalized; gentle slopes, waterways, and tea/crop edges prioritized).
  - Sequential **GRU kinematic estimator + 2D Markov terrain-guided diffusion** producing animated **15, 30, and 60-minute probability cones** and least-cost trajectory spines.
- **Step 3 – Automated Conflict Shield** (`ConflictShieldPanel.tsx`):
  - **Highway Mode**: Automatic intersection checks against 26 real OSM **2 km stretches** along `NH-181` and `MDR-700`, driving simulated **Smart LED Variable Speed-Limit Signs** (`20` / `30` / `60 km/h`) and patrol dispatch.
  - **Village / Estate Mode**: Geo-fenced perimeter alerts with bilingual (`English` / `தமிழ்`) WhatsApp/SMS previews and non-invasive deterrent controls.

## Quick Start

```bash
# 1. Backend environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Build frontend UI
cd frontend
npm install
npm run build
cd ..

# 3. Launch unified command center
chmod +x run.sh
./run.sh
```

Then open `http://127.0.0.1:8020` in your browser (or set `PORT=8080 ./run.sh`).
